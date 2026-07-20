#pragma once

// GLSL source-rewrite passes pulled out of WEEffectPipelineCache.mm: comment out unsupported
// preprocessor directives, and strip fragment varyings that are declared but never used.

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ShaderStringUtils.h"  // isIdentChar / containsIdentifier / replaceAll
#include "PremulAlphaMode.h"    // WE::premulAlphaEnabled (shaderHeader WE_PREMUL define)
#include "WallpaperEngine/Logging/Log.h"  // sLog (balancePreprocessorEndifs)

namespace Metal {

inline void commentOutUnsupportedDirectives(std::string& src) {
    size_t start = 0;
    while (start < src.size()) {
        size_t end = src.find('\n', start);
        if (end == std::string::npos) end = src.size();
        size_t first = start;
        while (first < end && (src[first] == ' ' || src[first] == '\t' || src[first] == '\r')) first++;
        if (first + 8 <= end && src.compare(first, 8, "#require") == 0) {
            src.insert(start, "// ");
            end += 3;
        }
        start = (end >= src.size()) ? src.size() : end + 1;
    }
}

inline void stripUnusedFragmentVaryings(std::string& src) {
    struct Decl {
        size_t lineStart;
        size_t lineEnd;
        std::string name;
    };

    std::vector<Decl> decls;
    decls.reserve(32);

    size_t start = 0;
    while (start < src.size()) {
        size_t end = src.find('\n', start);
        if (end == std::string::npos) end = src.size();
        std::string line = src.substr(start, end - start);

        // Ignore comments.
        const size_t commentPos = line.find("//");
        if (commentPos != std::string::npos) line = line.substr(0, commentPos);

        // Find a top-level `varying ... name;`.
        size_t vpos = line.find("varying");
        if (vpos != std::string::npos) {
            // ensure `varying` is a token
            const bool leftOk = (vpos == 0) || !isIdentChar(line[vpos - 1]);
            const bool rightOk = (vpos + 7 >= line.size()) || !isIdentChar(line[vpos + 7]);
            if (leftOk && rightOk) {
                const size_t semi = line.find(';', vpos);
                if (semi != std::string::npos) {
                    // Extract identifier right before ';'
                    size_t j = semi;
                    while (j > 0 && (line[j - 1] == ' ' || line[j - 1] == '\t')) j--;
                    size_t k = j;
                    while (k > 0 && isIdentChar(line[k - 1])) k--;
                    if (k < j) {
                        std::string name = line.substr(k, j - k);
                        if (!name.empty()) {
                            decls.push_back(Decl{start, end, name});
                        }
                    }
                }
            }
        }

        start = (end >= src.size()) ? src.size() : end + 1;
    }

    if (decls.empty()) return;

    // Remove from end to start to keep indices stable.
    for (auto it = decls.rbegin(); it != decls.rend(); ++it) {
        // Build a view of source without this declaration line.
        std::string without = src;
        const size_t eraseLen = (it->lineEnd < without.size()) ? (it->lineEnd - it->lineStart + 1) : (it->lineEnd - it->lineStart);
        without.erase(it->lineStart, eraseLen);
        if (!containsIdentifier(without, it->name)) {
            src.erase(it->lineStart, eraseLen);
        }
    }
}

inline void moveIncludeBlockAfterUniforms(std::string& src, const std::string& filename) {
    const std::string begin = "// begin include: " + filename;
    const std::string end = "// end include: " + filename;
    size_t b = src.find(begin);
    if (b == std::string::npos) return;
    size_t e = src.find(end, b);
    if (e == std::string::npos) return;
    size_t eol = src.find('\n', e);
    if (eol == std::string::npos) eol = src.size();
    else eol += 1;

    std::string block = src.substr(b, eol - b);
    src.erase(b, eol - b);

    size_t insertPos = std::string::npos;
    size_t gTexPos = src.find("uniform sampler2D g_Texture0");
    if (gTexPos != std::string::npos) {
        size_t gTexLineEnd = src.find('\n', gTexPos);
        insertPos = (gTexLineEnd == std::string::npos) ? src.size() : gTexLineEnd + 1;
    } else {
        size_t lineStart = 0;
        while (lineStart < src.size()) {
            size_t lineEnd = src.find('\n', lineStart);
            if (lineEnd == std::string::npos) lineEnd = src.size();
            std::string line = src.substr(lineStart, lineEnd - lineStart);
            size_t first = line.find_first_not_of(" \t");
            if (first != std::string::npos) {
                if (line.compare(first, 8, "uniform ") == 0) {
                    insertPos = (lineEnd < src.size()) ? (lineEnd + 1) : lineEnd;
                }
            }
            if (lineEnd >= src.size()) break;
            lineStart = lineEnd + 1;
        }
        if (insertPos == std::string::npos) insertPos = 0;
    }

    src.insert(insertPos, block + "\n");
}
inline void balancePreprocessorEndifs(std::string& src) {
    // Pass 1: collect the line ranges of directives and classify them.
    struct Directive {
        size_t lineStart;
        size_t lineEnd;
        int delta;    // +1 for #if*, -1 for #endif, 0 otherwise
    };
    std::vector<Directive> dirs;
    dirs.reserve(128);

    size_t start = 0;
    bool inBlockComment = false;
    while (start < src.size()) {
        size_t end = src.find('\n', start);
        if (end == std::string::npos) end = src.size();
        // Trim leading whitespace.
        size_t first = start;
        while (first < end && (src[first] == ' ' || src[first] == '\t' || src[first] == '\r')) first++;
        // Respect block comments spanning multiple lines.
        if (inBlockComment) {
            const size_t close = src.find("*/", first);
            if (close == std::string::npos || close >= end) {
                // still inside comment
                start = (end >= src.size()) ? src.size() : end + 1;
                continue;
            }
            inBlockComment = false;
            first = close + 2;
        }
        // Re-trim after exiting comment.
        while (first < end && (src[first] == ' ' || src[first] == '\t' || src[first] == '\r')) first++;
        if (first >= end || src[first] != '#') {
            // Not a directive; still check if a block comment starts on this line.
            size_t open = src.find("/*", first);
            if (open != std::string::npos && open < end) {
                const size_t close = src.find("*/", open + 2);
                if (close == std::string::npos || close >= end) inBlockComment = true;
            }
            start = (end >= src.size()) ? src.size() : end + 1;
            continue;
        }
        // Examine the directive keyword.
        size_t kw = first + 1;
        while (kw < end && (src[kw] == ' ' || src[kw] == '\t')) kw++;
        size_t kwEnd = kw;
        while (kwEnd < end && src[kwEnd] != ' ' && src[kwEnd] != '\t' && src[kwEnd] != '\r') kwEnd++;
        const std::string keyword(src, kw, kwEnd - kw);
        int delta = 0;
        if (keyword == "if" || keyword == "ifdef" || keyword == "ifndef") {
            delta = 1;
        } else if (keyword == "endif") {
            delta = -1;
        }
        if (delta != 0) {
            dirs.push_back(Directive{start, end, delta});
        }
        start = (end >= src.size()) ? src.size() : end + 1;
    }

    // Pass 2: walk the stack and identify orphan #endifs.
    // Orphan #endifs are ones where the stack is already empty.
    std::vector<size_t> orphanLineStarts;
    int depth = 0;
    for (const auto& d : dirs) {
        if (d.delta > 0) {
            depth++;
        } else if (d.delta < 0) {
            if (depth == 0) {
                orphanLineStarts.push_back(d.lineStart);
            } else {
                depth--;
            }
        }
    }
    if (orphanLineStarts.empty()) return;

    // Pass 3: comment out orphan #endif lines (from end to start to keep
    // line offsets stable).
    static std::unordered_set<std::string> s_loggedOnce;
    sLog.out("[WE] balancePreprocessorEndifs: neutralized ", orphanLineStarts.size(),
             " orphan #endif directive(s)");
    for (auto it = orphanLineStarts.rbegin(); it != orphanLineStarts.rend(); ++it) {
        src.insert(*it, "// [WE-orphan] ");
    }
}

inline void shadowMutatedVaryingsInFS(std::string& src) {
    struct Varying {
        size_t lineStart = 0;
        size_t lineEnd = 0;
        std::string type;
        std::string name;
    };
    std::vector<Varying> varyings;
    varyings.reserve(16);

    // Pass 1: collect all `varying TYPE NAME;` declarations at top level
    // (outside of any block).  The declarations appear before main().
    {
        size_t start = 0;
        int braceDepth = 0;
        while (start < src.size()) {
            size_t end = src.find('\n', start);
            if (end == std::string::npos) end = src.size();
            // Track brace depth (so we only pick up top-level varyings).
            for (size_t i = start; i < end; ++i) {
                if (src[i] == '{') braceDepth++;
                else if (src[i] == '}' && braceDepth > 0) braceDepth--;
            }
            if (braceDepth > 0) {
                start = (end >= src.size()) ? src.size() : end + 1;
                continue;
            }
            // Skip comments.
            std::string line = src.substr(start, end - start);
            const size_t cpos = line.find("//");
            if (cpos != std::string::npos) line = line.substr(0, cpos);
            // Look for `varying TYPE NAME;`
            const size_t vpos = line.find("varying");
            if (vpos != std::string::npos) {
                const bool leftOk = (vpos == 0) || !isIdentChar(line[vpos - 1]);
                const bool rightOk = (vpos + 7 >= line.size()) || !isIdentChar(line[vpos + 7]);
                if (leftOk && rightOk) {
                    // Extract `TYPE NAME;` after `varying`
                    size_t pos = vpos + 7;
                    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) pos++;
                    // TYPE is first identifier token
                    size_t typeStart = pos;
                    while (pos < line.size() && isIdentChar(line[pos])) pos++;
                    std::string type = line.substr(typeStart, pos - typeStart);
                    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) pos++;
                    // NAME is next identifier token
                    size_t nameStart = pos;
                    while (pos < line.size() && isIdentChar(line[pos])) pos++;
                    std::string name = line.substr(nameStart, pos - nameStart);
                    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) pos++;
                    if (!type.empty() && !name.empty() && pos < line.size() && line[pos] == ';') {
                        varyings.push_back(Varying{start, end, std::move(type), std::move(name)});
                    }
                }
            }
            start = (end >= src.size()) ? src.size() : end + 1;
        }
    }
    if (varyings.empty()) return;

    // Pass 2: for each varying, scan the source for assignments. An
    // assignment looks like `NAME[.xyzw...][[:space:]]*=` where the `=` is
    // NOT part of `==`, `>=`, `<=`, `!=`.
    auto isMutated = [&](const std::string& name) -> bool {
        size_t p = 0;
        while (p < src.size()) {
            size_t found = src.find(name, p);
            if (found == std::string::npos) return false;
            p = found + name.size();
            // Check identifier boundaries.
            const bool leftOk = (found == 0) || !isIdentChar(src[found - 1]);
            const bool rightOk = (p >= src.size()) || !isIdentChar(src[p]);
            if (!leftOk || !rightOk) continue;
            // Skip swizzle: .xyzwrgba
            size_t q = p;
            if (q < src.size() && src[q] == '.') {
                q++;
                while (q < src.size() && isIdentChar(src[q])) q++;
            }
            // Skip whitespace.
            while (q < src.size() && (src[q] == ' ' || src[q] == '\t')) q++;
            // Look for `=` that is not `==` or compound comparison.
            if (q < src.size() && src[q] == '=') {
                const bool nextIsEq = (q + 1 < src.size()) && src[q + 1] == '=';
                // `x =` is assignment; `x ==` is comparison.
                if (!nextIsEq) {
                    // Also ensure prior char isn't !, <, >, == (preceded by space we already skipped)
                    // Since we skipped whitespace, the char before `=` was whitespace or
                    // a swizzle letter, not a comparison operator.
                    return true;
                }
            }
        }
        return false;
    };

    // Filter to mutated varyings.
    std::vector<Varying> mutated;
    for (auto& v : varyings) {
        if (isMutated(v.name)) mutated.push_back(v);
    }
    if (mutated.empty()) return;

    // Pass 3: find the body of main() and rewrite occurrences of each
    // mutated varying name to the mutable local name. The global
    // varying declaration stays unchanged (preserving VS↔FS interface).
    const size_t mainPos = src.find("void main");
    if (mainPos == std::string::npos) return;
    const size_t openBrace = src.find('{', mainPos);
    if (openBrace == std::string::npos) return;
    // Find matching close brace (for main body).
    size_t closeBrace = openBrace + 1;
    int depth = 1;
    while (closeBrace < src.size() && depth > 0) {
        const char c = src[closeBrace];
        if (c == '{') depth++;
        else if (c == '}') depth--;
        if (depth == 0) break;
        closeBrace++;
    }
    if (closeBrace >= src.size()) return;

    const std::string prefix = "_we_mut_";

    // Build the body as a new string, replacing NAME with prefix+NAME.
    // Scan identifiers: at each position, check if we're at a mutated name.
    std::string body(src, openBrace + 1, closeBrace - openBrace - 1);
    std::string newBody;
    newBody.reserve(body.size() + mutated.size() * 32);
    size_t i = 0;
    while (i < body.size()) {
        // Skip line comments
        if (i + 1 < body.size() && body[i] == '/' && body[i + 1] == '/') {
            const size_t eol = body.find('\n', i);
            const size_t until = (eol == std::string::npos) ? body.size() : eol;
            newBody.append(body, i, until - i);
            i = until;
            continue;
        }
        // Skip block comments
        if (i + 1 < body.size() && body[i] == '/' && body[i + 1] == '*') {
            const size_t close = body.find("*/", i + 2);
            const size_t until = (close == std::string::npos) ? body.size() : close + 2;
            newBody.append(body, i, until - i);
            i = until;
            continue;
        }
        // Identifier start?
        if ((body[i] >= 'A' && body[i] <= 'Z') ||
            (body[i] >= 'a' && body[i] <= 'z') ||
            body[i] == '_') {
            size_t j = i + 1;
            while (j < body.size() && isIdentChar(body[j])) j++;
            const std::string token(body, i, j - i);
            bool matched = false;
            for (const auto& v : mutated) {
                if (token == v.name) {
                    newBody += prefix;
                    newBody += v.name;
                    matched = true;
                    break;
                }
            }
            if (!matched) newBody.append(token);
            i = j;
            continue;
        }
        newBody.push_back(body[i]);
        i++;
    }

    // Pass 4: prepend initializations at the start of main() body, then
    // replace the body with the rewritten version.
    std::string injection = "\n";
    for (auto& v : mutated) {
        injection += "    " + v.type + " " + prefix + v.name + " = " + v.name + ";\n";
    }
    std::string replacement = injection + newBody;
    src.replace(openBrace + 1, closeBrace - openBrace - 1, replacement);

    sLog.out("[WE] shadowMutatedVaryingsInFS: shadowed ", mutated.size(), " mutated varying(s)");
}

inline void rewriteVaryingWorkVarDecl(std::string& src,
                                      const std::string& typeName,
                                      const std::string& workName,
                                      const std::string& inputName) {
    std::string out;
    out.reserve(src.size() + 64);

    size_t start = 0;
    while (start < src.size()) {
        size_t end = src.find('\n', start);
        if (end == std::string::npos) end = src.size();
        std::string line = src.substr(start, end - start);
        if (line.find("varying") != std::string::npos &&
            line.find(typeName) != std::string::npos &&
            containsIdentifier(line, workName)) {
            replaceIdentifier(line, workName, inputName);
            out += line;
            out += "\n";
            out += typeName + " " + workName + ";";
        } else {
            out += line;
        }
        if (end < src.size()) out += "\n";
        start = (end >= src.size()) ? src.size() : end + 1;
    }

    src.swap(out);
}

inline void applyShaderWorkarounds(std::string& src, bool isVertex, bool godraysSamplePairingEnabled) {
    // Fix common_blur include order so g_Texture0 is declared before use.
    moveIncludeBlockAfterUniforms(src, "common_blur.h");

    // Fix hue_shift shader mix() type mismatch (vec4 vs vec3).
    replaceAll(src, "mix(albedo, newAlbedo, mask)", "mix(albedo.rgb, newAlbedo, mask)");

    // Fix color_grading.frag scalar<->vector mix() type mismatches.  WE authored
    // these against HLSL lerp() (scalar auto-promotes to the vector operand);
    // strict GLSL needs mix(x,y,a) with x,y the same type, so it fails to compile
    // and the whole color-grading post-process silently no-ops (washed-out sky).
    // TOOLS==2 (Luminance/Saturation/Vibrance) — vibrance():
    replaceAll(src, "mix(luma, color, (1.0 + (u_vibrance",
                    "mix(CAST3(luma), color, (1.0 + (u_vibrance");
    // TOOLS==5 (Split toning) — splitTone():
    replaceAll(src, "mix(0.5, u_shadowTint",    "mix(CAST3(0.5), u_shadowTint");
    replaceAll(src, "mix(0.5, u_highlightTint", "mix(CAST3(0.5), u_highlightTint");

    // Fix vec3 max with scalar literal in some workshop shaders.
    replaceAll(src, "max(0, albedo.rgb)", "max(vec3(0.0), albedo.rgb)");

    // Fix HLSL-style frac/fract aliasing mistakes in custom Workshop shaders.
    // The generated GLSL prefix already maps frac -> fract; a few shaders then
    // add the inverse macro and accidentally turn valid fract() calls back into
    // undefined frac() calls.
    replaceAll(src, "#define fract frac", "#define frac fract");

    // Fix procedural_noise vertex shaders that pass a scalar epsilon with vec2
    // scale values. GLSL requires both max() arguments to have matching types.
    replaceAll(src,
        "max(1e-6, u_scale * g_Texture0Resolution.xy / 3.0)",
        "max(vec2(1e-6), u_scale * g_Texture0Resolution.xy / 3.0)");
    replaceAll(src,
        "max(1e-6, u_scale * 10.0)",
        "max(vec2(1e-6), u_scale * 10.0)");

    // Fix audio effects using float ranges in int loops.
    replaceAll(src, "for (int i = u_MinFreqRange; i < u_MaxFreqRange; i++)",
                    "for (int i = int(u_MinFreqRange); i < int(u_MaxFreqRange); i++)");
    replaceAll(src, "for (int i = u_MinFreqRange; i <= u_MaxFreqRange; i++)",
                    "for (int i = int(u_MinFreqRange); i <= int(u_MaxFreqRange); i++)");

    // Fix vec2 assignment from vec4 varyings.
    replaceAll(src, "vec2 fragPos = v_TexCoord;", "vec2 fragPos = v_TexCoord.xy;");

    // WE's scroll effect uses sign(pow(input, 2)) style authored for HLSL,
    // where negative speeds are expected to square by magnitude and then
    // restore direction via sign(). GLSL/MSL pow/powr with a negative base is
    // undefined, which turns negative scroll speeds into corrupted offsets on
    // Metal. Square the magnitude explicitly before re-applying the sign.
    replaceAll(src,
        "sign(scroll) * pow(vec2(g_ScrollX, g_ScrollY), CAST2(2.0))",
        "sign(scroll) * pow(abs(vec2(g_ScrollX, g_ScrollY)), CAST2(2.0))");

    // Effect-passthrough colorBlend composites expect straight RGB plus a
    // separate alpha/opacity argument.  Our local intermediate RT can already
    // contain premultiplied RGB, especially for soft .tex glow sprites; feeding
    // that directly to ApplyBlending double-applies alpha and visibly darkens
    // glow/background layers.
    if (!isVertex) {
        replaceAll(src,
            "out_FragColor.rgb = ApplyBlending(BLENDMODE, screen.rgb, out_FragColor.rgb, out_FragColor.a);",
            "#if WE_COLORBLEND_STRAIGHTEN\n"
            "\tvec3 weColorBlendRgb = (out_FragColor.a > 1e-5) ? (out_FragColor.rgb / out_FragColor.a) : out_FragColor.rgb;\n"
            "\tout_FragColor.rgb = ApplyBlending(BLENDMODE, screen.rgb, weColorBlendRgb, out_FragColor.a);\n"
            "#else\n"
            "\tout_FragColor.rgb = ApplyBlending(BLENDMODE, screen.rgb, out_FragColor.rgb, out_FragColor.a);\n"
            "#endif");
    }

    // waterflow.frag clamp fix.  The shader computes:
    //   flowMask = (flowColors.rg - vec2(0.498, 0.498)) * 2.0
    //   flowAmount = length(flowMask)
    //   gl_FragColor = mix(albedo, flowAlbedo, flowAmount)
    // For pixels OUTSIDE the wave shape, the flow mask file's RG channels
    // are typically (0, 0) instead of (0.498, 0.498) (no-flow center) —
    // this gives flowMask = (-1, -1), magnitude sqrt(2) ≈ 1.41.  The mix
    // then EXTRAPOLATES beyond `flowAlbedo` (since t > 1) which produces
    // dark/black pixels at the wave overlay's seam with the underlying
    // ocean image.  User-visible as a horizontal dark band across the
    // ocean (long_island wave/coast intersection).
    //
    // Clamp flowAmount to [0, 1] so mix stays within bounds.
    replaceAll(src,
        "float flowAmount = length(flowMask);",
        "float flowAmount = saturate(length(flowMask));");

    // Experimental godrays cast optimization: pair adjacent ray-march taps
    // with one bilinear sample at the weighted midpoint.  This roughly halves
    // texture reads in the heaviest pass, but stays opt-in until visual deltas
    // are proven acceptable across more wallpapers.
    const bool envPairGodraysSamples = []() {
        const char* s = ::getenv("SCENE_GODRAYS_PAIR_SAMPLES");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    const bool kPairGodraysSamples = godraysSamplePairingEnabled || envPairGodraysSamples;
    if (!isVertex && kPairGodraysSamples &&
        src.find("uniform float g_Length") != std::string::npos &&
        src.find("uniform vec3 g_ColorRays") != std::string::npos &&
        src.find("const float sampleDrop = sampleCount - 1;") != std::string::npos) {
        const std::string pairedLoop =
            "\tconst float sampleDrop = sampleCount - 1;\n"
            "\t\n"
            "\tdirection = direction * dist / sampleDrop;\n"
            "\tfor (int i = 0; i < sampleCount; i += 2)\n"
            "\t{\n"
            "\t\tfloat fi = float(i);\n"
            "\t\tfloat w0 = fi / sampleDrop;\n"
            "\t\tfloat w1 = (fi + 1.0) / sampleDrop;\n"
            "\t\tfloat pairWeight = w0 + w1;\n"
            "\t\tvec2 pairCoord = texCoords - direction * (w1 / pairWeight);\n"
            "\t\talbedo += texSample2D(g_Texture0, pairCoord) * pairWeight;\n"
            "\t\ttexCoords -= direction * 2.0;\n"
            "\t}\n";
        replaceAll(src,
            "\tconst float sampleDrop = sampleCount - 1;\n"
            "\t\n"
            "\tdirection = direction * dist / sampleDrop;\n"
            "\tfor (int i = 0; i < sampleCount; ++i)\n"
            "\t{\n"
            "\t\tvec4 sample = texSample2D(g_Texture0, texCoords);\n"
            "\t\ttexCoords -= direction;\n"
            "\t\talbedo += sample * (i / sampleDrop);\n"
            "\t}\n",
            pairedLoop);
        replaceAll(src,
            "\tconst float sampleDrop = sampleCount - 1;\r\n"
            "\t\r\n"
            "\tdirection = direction * dist / sampleDrop;\r\n"
            "\tfor (int i = 0; i < sampleCount; ++i)\r\n"
            "\t{\r\n"
            "\t\tvec4 sample = texSample2D(g_Texture0, texCoords);\r\n"
            "\t\ttexCoords -= direction;\r\n"
            "\t\talbedo += sample * (i / sampleDrop);\r\n"
            "\t}\r\n",
            pairedLoop);
    }

    // Exported waterripple vertex shaders sometimes reference the normal-map
    // resolution when generating mask UVs. Original runtime behavior matches
    // the mask texture dimensions here; without that, large masked backgrounds
    // collapse into flat regions split by the mask.
    if (src.find("v_TexCoordRipple") != std::string::npos &&
        src.find("g_AnimationSpeed") != std::string::npos &&
        src.find("g_Texture2Resolution") != std::string::npos) {
        replaceAll(src, "g_Texture2Resolution.z / g_Texture2Resolution.x",
                        "g_Texture1Resolution.z / g_Texture1Resolution.x");
        replaceAll(src, "g_Texture2Resolution.w / g_Texture2Resolution.y",
                        "g_Texture1Resolution.w / g_Texture1Resolution.y");
    }

    // genericparticle/genericropeparticle refract against
    // _rt_FullFrameBuffer using clip-space screen coordinates authored for
    // GL's bottom-left framebuffer convention.  Metal texture sampling sees
    // row 0 at the top, so without this flip rain-screen droplets sample the
    // vertically opposite part of the scene (sky drops pick forest -> black,
    // forest drops pick sky -> white).
    if (!isVertex &&
        src.find("v_ScreenTangents") != std::string::npos &&
        src.find("\"_rt_FullFrameBuffer\"") != std::string::npos &&
        src.find("color.rgb *= texSample2D(g_Texture3, refractTexCoord).rgb;") != std::string::npos &&
        src.find("refractTexCoord.y = 1.0 - refractTexCoord.y;") == std::string::npos) {
        replaceAll(src,
                   "\tcolor.rgb *= texSample2D(g_Texture3, refractTexCoord).rgb;",
                   "\trefractTexCoord.y = 1.0 - refractTexCoord.y;\n"
                   "\tcolor.rgb *= texSample2D(g_Texture3, refractTexCoord).rgb;");
    }

    // Some workshop auto_sway fragment shaders mutate varyings directly and
    // pass them to inout parameters. Desktop GL drivers often accept this, but
    // glslang/Metal correctly treat fragment inputs as read-only. Preserve the
    // authored behavior by copying those varyings into mutable locals per main().
    if (!isVertex &&
        src.find("calNode(inout vec4 texCoord") != std::string::npos &&
        src.find("g_SpinCenter1") != std::string::npos &&
        src.find("v_reciprocalAspect") != std::string::npos &&
        src.find("v_TexCoord") != std::string::npos) {
        replaceIdentifier(src, "v_TexCoord", "we_v_TexCoord");
        replaceIdentifier(src, "v_QuadMaskCoord", "we_v_QuadMaskCoord");
        rewriteVaryingWorkVarDecl(src, "vec4", "we_v_TexCoord", "v_TexCoord");
        rewriteVaryingWorkVarDecl(src, "vec3", "we_v_QuadMaskCoord", "v_QuadMaskCoord");
        const std::string localDecl =
            "void main() {\n"
            "\twe_v_TexCoord = v_TexCoord;\n"
            "#if QUAD_MASK\n"
            "\twe_v_QuadMaskCoord = v_QuadMaskCoord;\n"
            "#endif\n";
        replaceAll(src, "void main() {\r\n\r\n#if",
                        "void main() {\r\n"
                        "\twe_v_TexCoord = v_TexCoord;\r\n"
                        "#if QUAD_MASK\r\n"
                        "\twe_v_QuadMaskCoord = v_QuadMaskCoord;\r\n"
                        "#endif\r\n\r\n#if");
        replaceAll(src, "void main() {\n\n#if",
                        "void main() {\n"
                        "\twe_v_TexCoord = v_TexCoord;\n"
                        "#if QUAD_MASK\n"
                        "\twe_v_QuadMaskCoord = v_QuadMaskCoord;\n"
                        "#endif\n\n#if");
        replaceAll(src, "void main() {\r\n#if",
                        "void main() {\r\n"
                        "\twe_v_TexCoord = v_TexCoord;\r\n"
                        "#if QUAD_MASK\r\n"
                        "\twe_v_QuadMaskCoord = v_QuadMaskCoord;\r\n"
                        "#endif\r\n#if");
        replaceAll(src, "void main() {\n#if",
                        "void main() {\n"
                        "\twe_v_TexCoord = v_TexCoord;\n"
                        "#if QUAD_MASK\n"
                        "\twe_v_QuadMaskCoord = v_QuadMaskCoord;\n"
                        "#endif\n#if");
        replaceAll(src, "void main() {\r\n",
                        "void main() {\r\n"
                        "\twe_v_TexCoord = v_TexCoord;\r\n"
                        "#if QUAD_MASK\r\n"
                        "\twe_v_QuadMaskCoord = v_QuadMaskCoord;\r\n"
                        "#endif\r\n");
        replaceAll(src, "void main() {\n", localDecl);
    }
}

inline void injectVaryingLocations(std::string& src, const std::map<std::string, uint32_t>& locs) {
    if (locs.empty()) return;

    std::string out;
    out.reserve(src.size() + locs.size() * 24);

    size_t start = 0;
    while (start < src.size()) {
        size_t end = src.find('\n', start);
        if (end == std::string::npos) end = src.size();
        std::string line = src.substr(start, end - start);

        // Skip preprocessor lines.
        size_t nonWs = 0;
        while (nonWs < line.size() && (line[nonWs] == ' ' || line[nonWs] == '\t' || line[nonWs] == '\r')) nonWs++;
        const bool isPreproc = (nonWs < line.size() && line[nonWs] == '#');

        if (!isPreproc) {
            // If line declares a varying, add explicit layout(location=...).
            const size_t vpos = line.find("varying");
            if (vpos != std::string::npos) {
                // Avoid double-applying if layout already present on the same line.
                if (line.find("layout(") == std::string::npos) {
                    const size_t semi = line.find(';', vpos);
                    if (semi != std::string::npos) {
                        size_t j = semi;
                        while (j > 0 && (line[j - 1] == ' ' || line[j - 1] == '\t')) j--;
                        size_t k = j;
                        while (k > 0 && isIdentChar(line[k - 1])) k--;
                        if (k < j) {
                            const std::string name = line.substr(k, j - k);
                            if (auto it = locs.find(name); it != locs.end()) {
                                line.insert(vpos, "layout(location=" + std::to_string(it->second) + ") ");
                            }
                        }
                    }
                }
            }
        }

        out += line;
        if (end < src.size()) out += "\n";
        start = (end >= src.size()) ? src.size() : end + 1;
    }

    src.swap(out);
}
inline void injectComposeParticleFx(std::string& src, bool isVertex) {
    if (isVertex) {
        // Pass a screen-space UV (0..1, top-left origin) for the opacity mask.
        replaceAll(src, "varying vec4 v_Color;",
                   "varying vec4 v_Color;\nvarying vec2 v_ComposeUV;");
        replaceAll(src,
                   "gl_Position = mul(vec4(position, 1.0), g_ModelViewProjectionMatrix);",
                   "gl_Position = mul(vec4(position, 1.0), g_ModelViewProjectionMatrix);\n"
                   "\tvec3 weComposeNdc = gl_Position.xyz / gl_Position.w;\n"
                   "\tv_ComposeUV = vec2(0.5 + 0.5 * weComposeNdc.x, 0.5 - 0.5 * weComposeNdc.y);\n");
        return;
    }
    // Fragment stage: declarations + tint/mask before the final write.
    replaceAll(src, "varying vec4 v_Color;",
               "varying vec4 v_Color;\n"
               "varying vec2 v_ComposeUV;\n"
               "uniform vec4 g_ComposeTint;\n"   // rgb = tintColor*tintAlpha, w = premul flag
               "uniform vec4 g_ComposeMask;\n"   // x = mask enabled, y = userAlpha
               "uniform sampler2D g_Texture6;\n");
    // Additive tint (BLENDMODE 31) must be added + clamped in STRAIGHT space: on
    // premultiplied output, adding to the premultiplied rgb lets an overflowing
    // channel (green + cyan) dominate the additive sum and read green not cyan.
    const std::string composeLogic =
        "\tif (g_ComposeTint.w > 0.5) {\n"
        "\t\tif (color.a > 0.0001) color.rgb = clamp(color.rgb / color.a + g_ComposeTint.rgb, 0.0, 1.0) * color.a;\n"
        "\t} else {\n"
        "\t\tcolor.rgb = clamp(color.rgb + g_ComposeTint.rgb, 0.0, 1.0);\n"
        "\t}\n"
        "\tif (g_ComposeMask.x > 0.5) {\n"
        "\t\tfloat weComposeM = texSample2D(g_Texture6, v_ComposeUV).r * g_ComposeMask.y;\n"
        "\t\tcolor.rgb *= mix(1.0, weComposeM, g_ComposeTint.w);\n"
        "\t\tcolor.a *= weComposeM;\n"
        "\t}\n"
        "\tgl_FragColor = color;";
    replaceFirst(src, "gl_FragColor = color;", composeLogic);
}

struct ParticleAttrEntry {
    const char* name;
    int location;
};

inline void applyAttributeLocationsFromTable(std::string& src,
                                             const ParticleAttrEntry* attrs,
                                             size_t attrCount) {
    std::string out;
    out.reserve(src.size());

    size_t start = 0;
    while (start < src.size()) {
        size_t end = src.find('\n', start);
        if (end == std::string::npos) end = src.size();
        std::string line = src.substr(start, end - start);

        // Strip comments for matching.
        const size_t commentPos = line.find("//");
        const std::string lineNoComment = (commentPos != std::string::npos) ? line.substr(0, commentPos) : line;

        for (size_t i = 0; i < attrCount; ++i) {
            const auto& attr = attrs[i];
            if (!containsIdentifier(lineNoComment, attr.name)) continue;
            if (lineNoComment.find("layout(") != std::string::npos) break;
            const bool hasAttribute = (lineNoComment.find("attribute") != std::string::npos) ||
                                      (lineNoComment.find(" in ") != std::string::npos) ||
                                      (lineNoComment.find("\tin ") != std::string::npos) ||
                                      (lineNoComment.rfind("in ", 0) == 0);
            if (!hasAttribute) break;

            const std::string prefix = "layout(location=" + std::to_string(attr.location) + ") ";
            line = prefix + line;
            break;
        }

        out += line;
        if (end < src.size()) out += "\n";
        start = (end >= src.size()) ? src.size() : end + 1;
    }

    src.swap(out);
}

inline void applyParticleAttributeLocations(std::string& src) {
    static const ParticleAttrEntry kAttrs[] = {
        {"a_Position", 0},
        {"a_TexCoordVec4", 1},
        {"a_Color", 2},
        {"a_TexCoordVec4C1", 3},
        {"a_TexCoordC2", 4},
        {"a_TemporalMotionPixels", 5},
    };
    applyAttributeLocationsFromTable(src, kAttrs, sizeof(kAttrs) / sizeof(kAttrs[0]));
}

// The fixed GLSL preamble prepended to every preprocessed WE shader: #version, the HLSL→GLSL
// compatibility macros (mul/lerp/frac/saturate/CASTn/texSample2D overloads…), the WE_PREMUL /
// WE_FOLD_ALPHA / WE_MIX_OVER premul defines, the combo #defines, and the attribute/varying
// in/out remap. Moved verbatim out of WEEffectPipelineCache.mm (source-generation layer).
inline std::string shaderHeader(bool isVertex, const std::map<std::string, int>& combos) {
    std::string s;
    s += "#version 450\n";
    s += "// WE GLSL preprocessed for Metal (glslang/SPIRV-Cross)\n";
    s += "#define mul(x, y) ((y) * (x))\n";
    s += "#define lerp mix\n";
    s += "#define frac fract\n";
    s += "#define sample sample_\n";
    s += "#define CAST2(x) (vec2(x))\n";
    s += "#define CAST3(x) (vec3(x))\n";
    s += "#define CAST4(x) (vec4(x))\n";
    s += "#define CAST3X3(x) (mat3(x))\n";
    s += "#define saturate(x) (clamp((x), 0.0, 1.0))\n";
    // NOTE: WE shaders assume HLSL lerp() scalar->vector promotion in mix().
    // We do NOT add user mix() overloads here: once a user-declared mix exists,
    // glslang stops applying implicit int->float promotion to the built-in, so
    // common calls like `mix(x, 1, t)` (int literal, e.g. blur_combine) break.
    // Such scalar<->vector mismatches are fixed per-shader in applyShaderWorkarounds.
    // Exported WE shaders were authored against OpenGL texture coordinates.
    // Metal/CoreGraphics resource uploads keep row 0 at the top, so emulate the
    // original sampling convention here instead of baking V flips into every quad.
    s += "vec4 WE_texSample2D(sampler2D t, vec2 uv) { return texture(t, uv); }\n";
    s += "vec4 WE_texSample2DLod(sampler2D t, vec2 uv, float lod) { return textureLod(t, uv, lod); }\n";
    s += "vec4 WE_texSample2DMask(sampler2D t, vec2 uv) { return texture(t, vec2(uv.x, 1.0 - uv.y)); }\n";
    s += "vec4 WE_texSample2DLodMask(sampler2D t, vec2 uv, float lod) { return textureLod(t, vec2(uv.x, 1.0 - uv.y), lod); }\n";
    // Workshop shaders sometimes declare `varying vec4 v_TexCoord;` and call texSample2D(tex,
    // v_TexCoord) without `.xy`. GLSL does NOT implicitly truncate vec4->vec2, so without these
    // overloads the call fails with "no matching overloaded function" (e.g. workshop clipping_mask,
    // the media wallpaper's rounded cover mask). Add vec3/vec4-UV overloads that truncate to .xy.
    s += "vec4 WE_texSample2D(sampler2D t, vec3 uv) { return texture(t, uv.xy); }\n";
    s += "vec4 WE_texSample2D(sampler2D t, vec4 uv) { return texture(t, uv.xy); }\n";
    s += "vec4 WE_texSample2DLod(sampler2D t, vec3 uv, float lod) { return textureLod(t, uv.xy, lod); }\n";
    s += "vec4 WE_texSample2DLod(sampler2D t, vec4 uv, float lod) { return textureLod(t, uv.xy, lod); }\n";
    s += "vec4 WE_texSample2DMask(sampler2D t, vec3 uv) { return texture(t, vec2(uv.x, 1.0 - uv.y)); }\n";
    s += "vec4 WE_texSample2DMask(sampler2D t, vec4 uv) { return texture(t, vec2(uv.x, 1.0 - uv.y)); }\n";
    s += "vec4 WE_texSample2DLodMask(sampler2D t, vec3 uv, float lod) { return textureLod(t, vec2(uv.x, 1.0 - uv.y), lod); }\n";
    s += "vec4 WE_texSample2DLodMask(sampler2D t, vec4 uv, float lod) { return textureLod(t, vec2(uv.x, 1.0 - uv.y), lod); }\n";
    s += "vec4 WE_texSample2DCompare(sampler2DShadow t, vec2 uv, float reference) { return vec4(texture(t, vec3(uv, reference))); }\n";
    s += "#define texSample2D WE_texSample2D\n";
    s += "#define texSample2DLod WE_texSample2DLod\n";
    s += "#define texSample2DCompare WE_texSample2DCompare\n";
    s += "#define atan2 atan\n";
    s += "#define fmod(x, y) ((x)-(y)*trunc((x)/(y)))\n";
    s += "#define ddx dFdx\n";
    s += "#define ddy(x) dFdy(-(x))\n";
    s += "#define GLSL 1\n";
    // WE_PREMUL: when non-zero, shaders should emit premultiplied-alpha output
    // (i.e. `color *= factor` instead of `color.a *= factor`), matching the
    // premul blend factors in applyBlendMode().  Controlled by SCENE_PREMUL_ALPHA.
    const auto forceStraightIt = combos.find("WE_FORCE_STRAIGHT_ALPHA_DOMAIN");
    const bool forceStraightAlphaDomain =
        forceStraightIt != combos.end() && forceStraightIt->second != 0;
    const bool shaderUsesPremul =
        WE::premulAlphaEnabled() && !forceStraightAlphaDomain;
    s += std::string("#define WE_PREMUL ") + (shaderUsesPremul ? "1" : "0") + "\n";
    // WE_FOLD_ALPHA(c, f): alpha fold that respects premul mode.
    //   straight-alpha:  c.a *= f     (only scale alpha channel)
    //   premul-alpha:    c   *= f     (scale whole vec4 to preserve RGB = A*RGB_straight)
    // NOTE: c must be a bare variable name (lvalue), not an expression.
    // Clamp the author-provided opacity factor to [0,1]. WE's common RGBA8 UNORM path hides
    // sloppy scripts that grow opacity constants without an upper bound (media 标题默认:
    // fade_counter reaches ~20 in the stopped branch), while our float16 premul fold would
    // multiply RGB as well and blow content out to white. This is identity for in-range factors;
    // it intentionally clamps the opacity factor at the fold seam rather than relying on a later
    // target-format write clamp.
    s += "#if WE_PREMUL\n";
    s += "#define WE_FOLD_ALPHA(c, f) c *= clamp((f), 0.0, 1.0)\n";
    // WE_MIX_OVER(bg_rgb, fg): composite straight-alpha foreground over bg.
    //   straight: mix(bg_rgb, fg.rgb, fg.a)
    //   premul:   fg.rgb + bg_rgb * (1.0 - fg.a)
    // Used to rewrite shader lines like
    //   albedo.rgb = mix(bg.rgb, albedo.rgb, albedo.a)
    // which break when albedo is already premultiplied.
    s += "#define WE_MIX_OVER(bg_rgb, fg) ((fg).rgb + (bg_rgb) * (1.0 - (fg).a))\n";
    s += "#else\n";
    s += "#define WE_FOLD_ALPHA(c, f) c.a *= clamp((f), 0.0, 1.0)\n";
    s += "#define WE_MIX_OVER(bg_rgb, fg) mix((bg_rgb), (fg).rgb, (fg).a)\n";
    s += "#endif\n\n";

    for (const auto& [k, v] : combos) {
        s += "#define " + k + " " + std::to_string(v) + "\n";
    }

    s += "#ifndef WE_STRAIGHT_EFFECT_SOURCE\n#define WE_STRAIGHT_EFFECT_SOURCE 0\n#endif\n";
    s += "#ifndef WE_SOURCE_TEXTURE_PREMUL\n#define WE_SOURCE_TEXTURE_PREMUL 0\n#endif\n";
    s += "#ifndef WE_PULSE_SOURCE_STRAIGHT\n#define WE_PULSE_SOURCE_STRAIGHT 0\n#endif\n";
    s += "#ifndef INVERT\n#define INVERT 0\n#endif\n";

    if (isVertex) {
        s += "#define attribute in\n";
        s += "#define varying out\n";
    } else {
        s += "out vec4 out_FragColor;\n";
        s += "#define gl_FragColor out_FragColor\n";
        s += "#define varying in\n";
    }

    s += "\n";
    return s;
}

// Feed WE's procedural-noise perspective gizmo its Y-up authored UVs while framebuffer sampling
// stays top-origin. Vertex-only; gated on the magnitude/seed/squareToQuad signature. Moved verbatim
// out of WEEffectPipelineCache.mm.
inline void rewriteProceduralNoisePerspectiveY(std::string& src, bool isVertex) {
    if (!isVertex) return;
    if (src.find("uniform float u_magnitude") == std::string::npos ||
        src.find("uniform float u_seed") == std::string::npos) return;
    if (src.find("squareToQuad(g_Point0, g_Point1, g_Point2, g_Point3)") == std::string::npos) return;

    // The perspective gizmo is authored in WE's bottom-origin effect UVs.
    // Keep framebuffer sampling top-origin, but feed the gizmo the Y-up value.
    replaceAll(src,
               "v_PerspCoord = mul(vec3(a_TexCoord, 1.0), xform) * vec3(v_Scale, 1.0);",
               "v_PerspCoord = mul(vec3(a_TexCoord.x, 1.0 - a_TexCoord.y, 1.0), xform) * vec3(v_Scale, 1.0);");
}

// Wallpaper Engine's generic image shader writes clip-space position into
// v_ScreenPos and flips Y only on its D3D/HLSL path. Metal render targets, like
// D3D textures, use a top-left texture origin, so CLIPPINGUVS variants need the
// same flip before CLIPPINGTARGET samples a screen-space R8 mask. The caller
// deliberately limits this to CLIPPINGUVS: reflection/blend variants sharing
// v_ScreenPos retain their separately validated behavior. Keep the fix in
// tracked source rather than patching gitignored shader assets.
inline void rewriteGenericImageScreenSpaceY(std::string& src, bool isVertex) {
    if (!isVertex || src.find("v_ScreenPos = gl_Position.xyw;") == std::string::npos) {
        return;
    }
    replaceAll(src,
               "#ifdef HLSL\r\n\tv_ScreenPos.y = -v_ScreenPos.y;\r\n#endif",
               "#if defined(HLSL) || defined(GLSL)\r\n\tv_ScreenPos.y = -v_ScreenPos.y;\r\n#endif");
    replaceAll(src,
               "#ifdef HLSL\n\tv_ScreenPos.y = -v_ScreenPos.y;\n#endif",
               "#if defined(HLSL) || defined(GLSL)\n\tv_ScreenPos.y = -v_ScreenPos.y;\n#endif");
}

// A varying declaration's identity plus the number of consecutive
// location slots it consumes.  `slots` is >1 for arrays and matrices:
//   vec4 audioValue[28]  → slots = 28
//   mat4 m               → slots = 4
//   vec2/3/4 v           → slots = 1
// Default is 1 when the type isn't recognised.
struct VaryingDecl {
    std::string name;
    uint32_t slots = 1;
};

// Return how many location slots a given GLSL type consumes per element.
inline uint32_t slotsPerElementForType(const std::string& type) {
    if (type == "mat4" || type == "mat4x4") return 4;
    if (type == "mat3" || type == "mat3x3") return 3;
    if (type == "mat2" || type == "mat2x2") return 2;
    if (type == "mat3x4" || type == "mat3x2") return 3;
    if (type == "mat4x3" || type == "mat4x2") return 4;
    if (type == "mat2x3" || type == "mat2x4") return 2;
    // Scalars, vectors, and unknowns all take one slot.
    return 1;
}

inline std::vector<VaryingDecl> collectVaryingDecls(const std::string& src) {
    std::vector<VaryingDecl> decls;
    decls.reserve(16);

    size_t start = 0;
    while (start < src.size()) {
        size_t end = src.find('\n', start);
        if (end == std::string::npos) end = src.size();

        std::string line = src.substr(start, end - start);
        // Skip preprocessor lines.
        size_t nonWs = 0;
        while (nonWs < line.size() && (line[nonWs] == ' ' || line[nonWs] == '\t' || line[nonWs] == '\r')) nonWs++;
        if (nonWs < line.size() && line[nonWs] == '#') {
            start = (end >= src.size()) ? src.size() : end + 1;
            continue;
        }

        // Strip end-of-line comments.
        const size_t commentPos = line.find("//");
        if (commentPos != std::string::npos) line = line.substr(0, commentPos);

        const size_t vpos = line.find("varying");
        if (vpos != std::string::npos) {
            const bool leftOk = (vpos == 0) || !isIdentChar(line[vpos - 1]);
            const bool rightOk = (vpos + 7 >= line.size()) || !isIdentChar(line[vpos + 7]);
            if (leftOk && rightOk) {
                // Tokenize after `varying`:
                //   TYPE NAME[COUNT];   or   TYPE NAME;
                size_t p = vpos + 7;
                while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) p++;
                // Type token
                const size_t typeStart = p;
                while (p < line.size() && isIdentChar(line[p])) p++;
                std::string type = line.substr(typeStart, p - typeStart);
                while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) p++;
                // Name token
                const size_t nameStart = p;
                while (p < line.size() && isIdentChar(line[p])) p++;
                std::string name = line.substr(nameStart, p - nameStart);
                while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) p++;
                // Optional array size
                uint32_t arraySize = 1;
                if (p < line.size() && line[p] == '[') {
                    p++;
                    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) p++;
                    // Parse integer literal.  Non-numeric sizes (macros)
                    // are rare here and default to 1.
                    if (p < line.size() && line[p] >= '0' && line[p] <= '9') {
                        uint32_t v = 0;
                        while (p < line.size() && line[p] >= '0' && line[p] <= '9') {
                            v = v * 10 + (uint32_t)(line[p] - '0');
                            p++;
                        }
                        if (v > 0) arraySize = v;
                    }
                }
                if (!name.empty()) {
                    VaryingDecl d;
                    d.name = std::move(name);
                    d.slots = arraySize * slotsPerElementForType(type);
                    decls.push_back(std::move(d));
                }
            }
        }

        start = (end >= src.size()) ? src.size() : end + 1;
    }

    return decls;
}

inline std::map<std::string, uint32_t> buildStableVaryingLocationMap(const std::string& vs, const std::string& fs) {
    // Merge VS and FS declarations, keeping max slots per name (they
    // should agree, but the union is safe if one stage declares a
    // smaller array than the other).
    std::map<std::string, uint32_t> slotsPerName;
    auto mergeFrom = [&](const std::vector<VaryingDecl>& decls) {
        for (const auto& d : decls) {
            auto it = slotsPerName.find(d.name);
            if (it == slotsPerName.end()) slotsPerName.emplace(d.name, d.slots);
            else it->second = std::max(it->second, d.slots);
        }
    };
    mergeFrom(collectVaryingDecls(vs));
    mergeFrom(collectVaryingDecls(fs));

    // Assign contiguous locations in stable (alphabetical) order.
    // Array-typed varyings reserve their full slot count so other
    // varyings don't collide with later array elements.  Example:
    // `varying vec4 audioValue[28]` consumes locations 0..27, then
    // `varying vec3 v_PerspCoord` starts at 28.
    std::vector<std::pair<std::string, uint32_t>> sorted(slotsPerName.begin(), slotsPerName.end());
    std::sort(sorted.begin(), sorted.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::map<std::string, uint32_t> out;
    uint32_t loc = 0;
    for (const auto& [n, slots] : sorted) {
        out[n] = loc;
        loc += slots;
    }
    return out;
}

}  // namespace Metal
