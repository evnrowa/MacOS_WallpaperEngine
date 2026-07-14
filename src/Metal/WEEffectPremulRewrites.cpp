#include "WEEffectPremulRewrites.h"

#include <cctype>
#include <vector>

#include "ShaderStringUtils.h"  // replaceAll (shared) — was a byte-identical local copy here
#include "WEEffectAlphaDomainRewrites.h"

namespace Metal {

static bool isIdent(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

static std::string trimCopy(std::string text) {
    while (!text.empty() &&
           std::isspace(static_cast<unsigned char>(text.front())) != 0) {
        text.erase(text.begin());
    }
    while (!text.empty() &&
           std::isspace(static_cast<unsigned char>(text.back())) != 0) {
        text.pop_back();
    }
    return text;
}

static bool isBareIdentifierExpr(const std::string& text) {
    const std::string expr = trimCopy(text);
    if (expr.empty() || std::isdigit(static_cast<unsigned char>(expr.front())) != 0) {
        return false;
    }
    for (char c : expr) {
        if (!isIdent(c)) return false;
    }
    return true;
}

static size_t findMatchingParen(const std::string& src, size_t openPos) {
    if (openPos >= src.size() || src[openPos] != '(') return std::string::npos;
    int depth = 1;
    for (size_t pos = openPos + 1; pos < src.size(); ++pos) {
        if (src[pos] == '(') {
            ++depth;
        } else if (src[pos] == ')') {
            --depth;
            if (depth == 0) return pos;
        }
    }
    return std::string::npos;
}

static std::vector<std::string> splitTopLevelArgs(const std::string& args) {
    std::vector<std::string> out;
    int parenDepth = 0;
    int bracketDepth = 0;
    int braceDepth = 0;
    size_t start = 0;
    for (size_t pos = 0; pos < args.size(); ++pos) {
        const char c = args[pos];
        if (c == '(') ++parenDepth;
        else if (c == ')') --parenDepth;
        else if (c == '[') ++bracketDepth;
        else if (c == ']') --bracketDepth;
        else if (c == '{') ++braceDepth;
        else if (c == '}') --braceDepth;
        else if (c == ',' && parenDepth == 0 && bracketDepth == 0 && braceDepth == 0) {
            out.push_back(trimCopy(args.substr(start, pos - start)));
            start = pos + 1;
        }
    }
    out.push_back(trimCopy(args.substr(start)));
    return out;
}

static bool isInsideComment(const std::string& src, size_t pos) {
    const size_t lineStartMark = src.rfind('\n', pos);
    const size_t lineStart = (lineStartMark == std::string::npos) ? 0 : lineStartMark + 1;
    const size_t lineComment = src.find("//", lineStart);
    if (lineComment != std::string::npos && lineComment < pos) {
        return true;
    }

    const size_t blockOpen = src.rfind("/*", pos);
    if (blockOpen == std::string::npos) {
        return false;
    }
    const size_t blockClose = src.rfind("*/", pos);
    return blockClose == std::string::npos || blockClose < blockOpen;
}

static void rewriteSeparatedRgbAlphaOutputs(std::string& src) {
    static const std::string kNeedle = "gl_FragColor = vec4(";
    std::string out;
    out.reserve(src.size() + 128);

    size_t pos = 0;
    while (pos < src.size()) {
        const size_t hit = src.find(kNeedle, pos);
        if (hit == std::string::npos) {
            out.append(src, pos, std::string::npos);
            break;
        }

        const size_t openPos = hit + kNeedle.size() - 1;
        const size_t closePos = findMatchingParen(src, openPos);
        if (closePos == std::string::npos || isInsideComment(src, hit)) {
            out.append(src, pos, hit + kNeedle.size() - pos);
            pos = hit + kNeedle.size();
            continue;
        }

        size_t semiPos = closePos + 1;
        while (semiPos < src.size() &&
               std::isspace(static_cast<unsigned char>(src[semiPos])) != 0) {
            ++semiPos;
        }
        if (semiPos >= src.size() || src[semiPos] != ';') {
            out.append(src, pos, hit + kNeedle.size() - pos);
            pos = hit + kNeedle.size();
            continue;
        }

        const auto args = splitTopLevelArgs(src.substr(openPos + 1, closePos - openPos - 1));
        if (args.size() != 2 || !isBareIdentifierExpr(args[0])) {
            out.append(src, pos, semiPos + 1 - pos);
            pos = semiPos + 1;
            continue;
        }

        out.append(src, pos, hit - pos);
        out += "#if WE_PREMUL\n";
        out += "\tgl_FragColor = vec4((" + args[0] + ") * (" + args[1] + "), " + args[1] + ");\n";
        out += "#else\n";
        out += "\tgl_FragColor = vec4(" + args[0] + ", " + args[1] + ");\n";
        out += "#endif";
        pos = semiPos + 1;
    }

    src.swap(out);
}

void applyPremulAlphaFoldRewrites(std::string& src) {
    std::string out;
    out.reserve(src.size() + 64);
    size_t pos = 0;
    while (pos < src.size()) {
        size_t hit = src.find(".a", pos);
        if (hit == std::string::npos) {
            out.append(src, pos, std::string::npos);
            break;
        }

        const size_t afterDotA = hit + 2;
        if (afterDotA >= src.size()) {
            out.append(src, pos, std::string::npos);
            break;
        }
        if (isInsideComment(src, hit)) {
            out.append(src, pos, afterDotA - pos);
            pos = afterDotA;
            continue;
        }

        size_t ws = afterDotA;
        while (ws < src.size() && (src[ws] == ' ' || src[ws] == '\t')) ++ws;
        if (ws + 1 >= src.size() || src[ws] != '*' || src[ws + 1] != '=') {
            out.append(src, pos, afterDotA - pos);
            pos = afterDotA;
            continue;
        }

        size_t identEnd = hit;
        size_t identStart = identEnd;
        while (identStart > 0 && isIdent(src[identStart - 1])) --identStart;
        if (identStart == identEnd || (identStart > 0 && src[identStart - 1] == '.')) {
            out.append(src, pos, afterDotA - pos);
            pos = afterDotA;
            continue;
        }

        size_t exprStart = ws + 2;
        while (exprStart < src.size() && (src[exprStart] == ' ' || src[exprStart] == '\t')) ++exprStart;
        size_t semi = src.find(';', exprStart);
        if (semi == std::string::npos) {
            out.append(src, pos, afterDotA - pos);
            pos = afterDotA;
            continue;
        }

        out.append(src, pos, identStart - pos);
        std::string ident = src.substr(identStart, identEnd - identStart);
        std::string expr = src.substr(exprStart, semi - exprStart);
        while (!expr.empty() &&
               (expr.back() == ' ' || expr.back() == '\t' || expr.back() == '\n')) {
            expr.pop_back();
        }
        out += "WE_FOLD_ALPHA(";
        out += ident;
        out += ", ";
        out += expr;
        out += ")";
        pos = semi;
    }
    src.swap(out);
}

static void rewriteStraightAlphaUtilityOutputs(std::string& src) {
    replaceAll(src,
               "gl_FragColor = vec4(g_Color, g_Alpha);",
               "#if WE_PREMUL\n"
               "\tgl_FragColor = vec4(g_Color * g_Alpha, g_Alpha);\n"
               "#else\n"
               "\tgl_FragColor = vec4(g_Color, g_Alpha);\n"
               "#endif");

    replaceAll(src,
               "gl_FragColor = vec4(pix.rgb, alpha);",
               "#if WE_PREMUL\n"
               "\tgl_FragColor = vec4((pix.a > 0.00001) ? pix.rgb * (alpha / pix.a) : vec3(0.0), alpha);\n"
               "#else\n"
               "\tgl_FragColor = vec4(pix.rgb, alpha);\n"
               "#endif");
}

static void rewriteThresholdGlowPremulOutput(std::string& src) {
    if (src.find("uniform vec3 u_InnerColor") == std::string::npos ||
        src.find("uniform vec3 u_OuterColor") == std::string::npos ||
        src.find("uniform float u_Opacity") == std::string::npos) {
        return;
    }

    // Threshold-glow utilities author RGB as a color ramp and alpha as the mask.
    // Premul blend state uses sourceRGB=One, so transparent ramp colors must be
    // folded by alpha before they reach the scene target.
    const char* rgbExpr =
        "mix(u_OuterColor, u_InnerColor, "
        "smoothstep(u_InnerThreshold - u_InnerSoftness, "
        "u_InnerThreshold + u_InnerSoftness, alpha))";
    const char* alphaExpr =
        "smoothstep(u_OuterThreshold - u_OuterSoftness, "
        "u_OuterThreshold, alpha) * u_Opacity";
    const std::string straightWrite =
        std::string("gl_FragColor = vec4(") + rgbExpr + ", " + alphaExpr + ");";
    const std::string premulWrite =
        std::string("{\n") +
        "\tvec3 weThresholdGlowRgb = " + rgbExpr + ";\n" +
        "\tfloat weThresholdGlowAlpha = " + alphaExpr + ";\n" +
        "#if WE_PREMUL\n" +
        "\tgl_FragColor = vec4(weThresholdGlowRgb * weThresholdGlowAlpha, weThresholdGlowAlpha);\n" +
        "#else\n" +
        "\tgl_FragColor = vec4(weThresholdGlowRgb, weThresholdGlowAlpha);\n" +
        "#endif\n" +
        "}";
    replaceAll(src, straightWrite, premulWrite);
}

// blur shaders with BLURALPHA==0 (e.g. blur_precise_gaussian) blur the RGB but restore
// the original sharp alpha via `albedo.a = prev.a;`. With premultiplied input that
// mismatches the edge — the blurred premul RGB (white*alpha, spread) is divided by a
// sharp alpha on composite → a bright edge rim (seen on xy's masked clock backplate).
// Rescale the blurred premul RGB to the preserved alpha first so it stays consistent.
static void rewritePremulPreservedAlphaBlur(std::string& src) {
    // BLURALPHA==0 blurs the RGB but restores the sharp (unblurred) alpha.  WE is
    // straight-alpha, so its composite (src*alpha) hides the mismatch between blurred RGB
    // and sharp alpha at a soft mask edge.  Our premultiplied composite (srcRGB factor =
    // One) cannot — restoring the sharp alpha leaves the blurred premul RGB inconsistent
    // with it, drawing a bright/edge "ring" around frosted panels (xy clock backplate) no
    // matter how the RGB is rescaled (the RGB outside the pill was zeroed by premul, so
    // the blurred RGB near the edge can't be recovered exactly).  Under WE_PREMUL keep the
    // fully-blurred alpha instead: blurred RGB + blurred alpha stay premul-consistent, so
    // the edge is a smooth gradient with NO ring.  Straight builds keep WE's sharp alpha.
    replaceAll(src,
               "\talbedo.a = prev.a;",
               "#if !WE_PREMUL\n"
               "\talbedo.a = prev.a;\n"
               "#endif");
}

// blur_combine runs its composite/mask math in straight-alpha space, then writes
// the straight result. In premul mode, keep the math straight but store premul.
static void rewritePremulBlurCombineOutput(std::string& src) {
    static const std::string kAlbedoSample =
        "\tvec4 albedoOld = texSample2D(g_Texture2, v_TexCoord.xy);";
    if (src.find("blurred = ApplyComposite(albedoOld, vec4(blurred.rgb / div, blurred.a));") == std::string::npos ||
        src.find(kAlbedoSample) == std::string::npos ||
        src.find("gl_FragColor = blurred;") == std::string::npos) {
        return;
    }

    replaceAll(src,
               kAlbedoSample,
               "\tvec4 albedoOld = texSample2D(g_Texture2, v_TexCoord.xy);\n"
               "#if WE_PREMUL\n"
               "\talbedoOld.rgb = (albedoOld.a > 0.00001) ? (albedoOld.rgb / albedoOld.a) : albedoOld.rgb;\n"
               "#endif");

    replaceAll(src,
               "\tblurred = ApplyComposite(albedoOld, vec4(blurred.rgb / div, blurred.a));",
               "\tvec4 blurredStraight = vec4(blurred.rgb / div, blurred.a);\n"
               "#if WE_PREMUL\n"
               "\tblurredStraight.rgb = (blurredStraight.a > 0.00001) ? "
               "(blurredStraight.rgb / blurredStraight.a) : blurredStraight.rgb;\n"
               "#endif\n"
               "\tblurred = ApplyComposite(albedoOld, blurredStraight);");

    replaceAll(src,
               "\tgl_FragColor = blurred;",
               "#if WE_PREMUL\n"
               "\tblurred.rgb *= blurred.a;\n"
               "#endif\n"
               "\tgl_FragColor = blurred;");
}

// LUT colour-grade effects (effects/time_switching and the same family) sample the
// object framebuffer, look the colour up in a day/night LUT, and write
// `gl_FragColor = vec4(ApplyBlending(textureColor.rgb, lut, amount), textureColor.a)` —
// STRAIGHT colour with the *input* alpha preserved. WE composites that with a
// straight-alpha blend, so fully/partly transparent texels (alpha→0) contribute
// graded·alpha = nothing. Our pipeline composites premultiplied (srcRGB factor = One),
// so the non-zero graded RGB at alpha≈0 leaks additively and fills the object's whole
// autosize rectangle with a semi-transparent veil (xy's "时间滤镜" white rectangles).
// The generic `gl_FragColor = vec4(IDENT, a)` premul rewrite above skips this shader
// because the colour arg is a function call, not a bare identifier.
//
// Two surgical edits, both gated on WE_PREMUL so the flag-off path is byte-identical:
//   (1) un-premultiply the sampled framebuffer before the LUT lookup so the grade runs
//       on straight colour (matches WE; only affects 0<alpha<1 edge texels — opaque
//       interiors are unchanged since rgb/1 == rgb), and
//   (2) premultiply the final colour by its preserved alpha, so alpha≈0 texels emit
//       (0,0,0,0) and stop leaking.
// Detection keys on `Lut16TexelSize`, unique to this LUT-grade shader family, so no
// other effect shader is touched.
static void rewritePremulLutColorGrade(std::string& src) {
    if (src.find("Lut16TexelSize") == std::string::npos) return;

    replaceAll(src,
               "\tvec4 textureColor = texSample2D(g_Texture0, v_TexCoord);",
               "\tvec4 textureColor = texSample2D(g_Texture0, v_TexCoord);\n"
               "#if WE_PREMUL\n"
               "\ttextureColor.rgb = (textureColor.a > 0.00001) ? textureColor.rgb / textureColor.a : textureColor.rgb;\n"
               "#endif");

    // Every output branch closes with `, textureColor.a);` (the preserved input alpha);
    // appending the premultiply after the assignment fixes whichever branch ran.
    replaceAll(src,
               ", textureColor.a);",
               ", textureColor.a);\n"
               "#if WE_PREMUL\n"
               "\tgl_FragColor.rgb *= gl_FragColor.a;\n"
               "#endif");
}

void applyPremulUtilityOutputRewrites(std::string& src, bool isVertex) {
    if (isVertex) return;
    rewriteSeparatedRgbAlphaOutputs(src);
    rewriteStraightAlphaUtilityOutputs(src);
    applyEffectAlphaDomainRewrites(src);
    rewriteThresholdGlowPremulOutput(src);
    rewritePremulPreservedAlphaBlur(src);
    rewritePremulBlurCombineOutput(src);
    rewritePremulLutColorGrade(src);
}

void injectFragEndPremul(std::string& src) {
    // Find `void main()` then the matching closing brace.
    size_t mainPos = src.find("void main");
    if (mainPos == std::string::npos) return;
    size_t openBrace = src.find('{', mainPos);
    if (openBrace == std::string::npos) return;
    // Walk to matching close.
    int depth = 1;
    size_t p = openBrace + 1;
    while (p < src.size() && depth > 0) {
        char c = src[p];
        if (c == '{') depth++;
        else if (c == '}') {
            depth--;
            if (depth == 0) break;
        }
        p++;
    }
    if (depth != 0 || p >= src.size()) return;
    const std::string injectActual =
        "#if WE_PREMUL\n"
        "\tout_FragColor.rgb *= out_FragColor.a;\n"
        "#endif\n";
    src.insert(p, injectActual);
}

void rewriteCopyBgPremulOutput(std::string& src, bool copyBgEnabled) {
    if (!copyBgEnabled) return;
    if (src.find("COPYBG") == std::string::npos) return;
    if (src.find("g_Texture2") == std::string::npos) return;
    injectFragEndPremul(src);
}

void rewriteParticleFragPremulOutput(std::string& src) {
    if (src.find("varying vec4 v_Color") == std::string::npos) return;
    // Restrict to PARTICLE shaders — the pattern `varying vec4 v_Color` +
    // `gl_FragColor = color` also matches genericimage3 / genericimage4
    // which use v_Color as a per-vertex modulation attribute, NOT as a
    // per-particle fade.  Injecting frag-end premul there over-dims the
    // α<1 feather edges (e.g. long_island 2-浪-2 dark band).  Particle
    // shaders are uniquely identified by ConvertTexture0Format (they
    // include common_fragment.h for the mask-texture codepath) AND the
    // genericparticle-style `color = v_Color * ...` product.
    if (src.find("ConvertTexture0Format") == std::string::npos) return;
    // This rewrite runs BEFORE the gl_FragColor→out_FragColor replaceAll,
    // so detect the pre-rename form.  The injected text uses
    // out_FragColor directly (stays unchanged by the later replaceAll).
    if (src.find("gl_FragColor = color") == std::string::npos &&
        src.find("gl_FragColor = albedo") == std::string::npos) return;
    // Inject at end of main() via the same void-main-closing-brace walk.
    size_t mainPos = src.find("void main");
    if (mainPos == std::string::npos) return;
    size_t openBrace = src.find('{', mainPos);
    if (openBrace == std::string::npos) return;
    int depth = 1;
    size_t p = openBrace + 1;
    while (p < src.size() && depth > 0) {
        char c = src[p];
        if (c == '{') depth++;
        else if (c == '}') {
            depth--;
            if (depth == 0) break;
        }
        p++;
    }
    if (depth != 0 || p >= src.size()) return;
    const std::string inject =
        "#if WE_PREMUL\n"
        "\tout_FragColor.rgb *= out_FragColor.a;\n"
        "#endif\n";
    src.insert(p, inject);
}

void injectForcedPremulOutput(std::string& src) {
    if (src.find("WE_FORCE_PREMUL_OUTPUT_APPLIED") != std::string::npos) return;

    size_t mainPos = src.find("void main");
    if (mainPos == std::string::npos) return;
    size_t openBrace = src.find('{', mainPos);
    if (openBrace == std::string::npos) return;
    int depth = 1;
    size_t p = openBrace + 1;
    while (p < src.size() && depth > 0) {
        char c = src[p];
        if (c == '{') depth++;
        else if (c == '}') {
            depth--;
            if (depth == 0) break;
        }
        p++;
    }
    if (depth != 0 || p >= src.size()) return;

    const std::string inject =
        "#if WE_PREMUL && WE_FORCE_PREMUL_OUTPUT\n"
        "#define WE_FORCE_PREMUL_OUTPUT_APPLIED 1\n"
        "\tgl_FragColor.rgb *= gl_FragColor.a;\n"
        "#endif\n";
    src.insert(p, inject);
}

void rewritePremultiplyIdioms(std::string& src, bool preserveDiscardedAlphaMultiply) {
    std::string out;
    out.reserve(src.size() + 64);
    size_t pos = 0;
    auto isIdent = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '_';
    };
    while (pos < src.size()) {
        size_t hit = src.find(".rgb", pos);
        if (hit == std::string::npos) { out.append(src, pos, std::string::npos); break; }
        // Walk back to identifier start.
        size_t identEnd = hit;
        size_t identStart = identEnd;
        while (identStart > 0 && isIdent(src[identStart - 1])) --identStart;
        if (identStart == identEnd) {
            out.append(src, pos, hit - pos + 4);
            pos = hit + 4;
            continue;
        }
        if (identStart > 0 && src[identStart - 1] == '.') {
            // Chained (e.g. x.y.rgb) — skip.
            out.append(src, pos, hit - pos + 4);
            pos = hit + 4;
            continue;
        }
        const std::string ident(src, identStart, identEnd - identStart);
        // After ".rgb" expect whitespace then "*=".
        size_t after = hit + 4;
        while (after < src.size() && (src[after] == ' ' || src[after] == '\t')) after++;
        if (after + 1 >= src.size() || src[after] != '*' || src[after + 1] != '=') {
            out.append(src, pos, hit - pos + 4);
            pos = hit + 4;
            continue;
        }
        // Then expect the same identifier with `.a` (possibly with surrounding ws).
        size_t rhs = after + 2;
        while (rhs < src.size() && (src[rhs] == ' ' || src[rhs] == '\t')) rhs++;
        const std::string expected = ident + ".a";
        if (rhs + expected.size() > src.size() ||
            src.compare(rhs, expected.size(), expected) != 0) {
            out.append(src, pos, hit - pos + 4);
            pos = hit + 4;
            continue;
        }
        size_t afterRhs = rhs + expected.size();
        // Allow optional whitespace before ';'.
        while (afterRhs < src.size() && (src[afterRhs] == ' ' || src[afterRhs] == '\t')) afterRhs++;
        if (afterRhs >= src.size() || src[afterRhs] != ';') {
            out.append(src, pos, hit - pos + 4);
            pos = hit + 4;
            continue;
        }
        size_t next = afterRhs + 1;
        while (next < src.size() && (src[next] == ' ' || src[next] == '\t' ||
                                    src[next] == '\r' || src[next] == '\n')) {
            next++;
        }
        const std::string alphaAssign = ident + ".a";
        bool alphaIsImmediatelyDiscarded = false;
        if (next + alphaAssign.size() <= src.size() &&
            src.compare(next, alphaAssign.size(), alphaAssign) == 0) {
            size_t assign = next + alphaAssign.size();
            while (assign < src.size() && (src[assign] == ' ' || src[assign] == '\t')) assign++;
            if (assign < src.size() && src[assign] == '=') {
                size_t value = assign + 1;
                while (value < src.size() && (src[value] == ' ' || src[value] == '\t')) value++;
                if (src.compare(value, 3, "1.0") == 0) {
                    size_t semi = value + 3;
                    while (semi < src.size() && (src[semi] == ' ' || src[semi] == '\t')) semi++;
                    alphaIsImmediatelyDiscarded = semi < src.size() && src[semi] == ';';
                } else if (value < src.size() && src[value] == '1') {
                    size_t semi = value + 1;
                    while (semi < src.size() && (src[semi] == ' ' || src[semi] == '\t')) semi++;
                    alphaIsImmediatelyDiscarded = semi < src.size() && src[semi] == ';';
                }
            }
        }
        if (alphaIsImmediatelyDiscarded && preserveDiscardedAlphaMultiply) {
            size_t lineStart = identStart;
            while (lineStart > 0 && (src[lineStart - 1] == ' ' || src[lineStart - 1] == '\t')) --lineStart;
            out.append(src, pos, lineStart - pos);
            out.append(src, lineStart, identStart - lineStart);
            out += "#if WE_PREMUL\n";
            out.append(src, lineStart, identStart - lineStart);
            out += ident + ".rgb = (" + ident + ".a > 1e-5) ? (" + ident + ".rgb / " + ident + ".a) : vec3(0.0);\n";
            out.append(src, lineStart, identStart - lineStart);
            out += "#endif\n";
            out.append(src, lineStart, (afterRhs + 1) - lineStart);
            pos = afterRhs + 1;
            continue;
        }
        // Backtrack over leading whitespace on the line so the #if wraps cleanly.
        size_t lineStart = identStart;
        while (lineStart > 0 && (src[lineStart - 1] == ' ' || src[lineStart - 1] == '\t')) --lineStart;
        // Emit everything up to lineStart, then guarded replacement.
        out.append(src, pos, lineStart - pos);
        // Keep the original leading whitespace for formatting.
        out.append(src, lineStart, identStart - lineStart);
        out += "#if !WE_PREMUL\n";
        out.append(src, identStart, (afterRhs + 1) - identStart);
        out += "\n#endif";
        pos = afterRhs + 1;
    }
    src.swap(out);
}

void rewriteMixOverPatterns(std::string& src) {
    std::string out;
    out.reserve(src.size() + 64);
    size_t pos = 0;
    auto isIdent = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '_';
    };
    while (pos < src.size()) {
        size_t hit = src.find("mix(", pos);
        if (hit == std::string::npos) { out.append(src, pos, std::string::npos); break; }
        // Must not be part of a longer identifier.
        if (hit > 0 && isIdent(src[hit - 1])) {
            out.append(src, pos, hit - pos + 4);
            pos = hit + 4;
            continue;
        }
        // Parse three comma-separated arguments, respecting paren depth.
        size_t argStart = hit + 4;
        size_t p = argStart;
        int depth = 1;
        std::array<size_t, 3> commas{0, 0, 0};
        size_t commaCount = 0;
        size_t closeParen = std::string::npos;
        while (p < src.size()) {
            char c = src[p];
            if (c == '(') depth++;
            else if (c == ')') {
                depth--;
                if (depth == 0) { closeParen = p; break; }
            } else if (c == ',' && depth == 1) {
                if (commaCount < 3) commas[commaCount++] = p;
            }
            p++;
        }
        if (closeParen == std::string::npos || commaCount != 2) {
            out.append(src, pos, hit - pos + 4);
            pos = hit + 4;
            continue;
        }
        auto trim = [&](size_t a, size_t b) {
            while (a < b && (src[a] == ' ' || src[a] == '\t' || src[a] == '\n')) a++;
            while (b > a && (src[b - 1] == ' ' || src[b - 1] == '\t' || src[b - 1] == '\n')) b--;
            return std::pair<size_t, size_t>{a, b};
        };
        auto [a1s, a1e] = trim(argStart, commas[0]);
        auto [a2s, a2e] = trim(commas[0] + 1, commas[1]);
        auto [a3s, a3e] = trim(commas[1] + 1, closeParen);
        const std::string arg1 = src.substr(a1s, a1e - a1s);
        const std::string arg2 = src.substr(a2s, a2e - a2s);
        const std::string arg3 = src.substr(a3s, a3e - a3s);
        // Arg1 should end with ".rgb", arg2 with ".rgb", arg3 with ".a".
        // Arg2 and arg3 must share the same identifier base.
        auto endsWith = [](const std::string& s, const std::string& suffix) {
            return s.size() >= suffix.size() &&
                   s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
        };
        if (!endsWith(arg1, ".rgb") || !endsWith(arg2, ".rgb") || !endsWith(arg3, ".a")) {
            out.append(src, pos, hit - pos + 4);
            pos = hit + 4;
            continue;
        }
        const std::string base2 = arg2.substr(0, arg2.size() - 4);
        const std::string base3 = arg3.substr(0, arg3.size() - 2);
        if (base2 != base3) {
            out.append(src, pos, hit - pos + 4);
            pos = hit + 4;
            continue;
        }
        // Emit everything up to (and excluding) the `mix(`, then the rewrite.
        out.append(src, pos, hit - pos);
        out += "WE_MIX_OVER(";
        out += arg1;
        out += ", ";
        out += base2;
        out += ")";
        pos = closeParen + 1;
    }
    src.swap(out);
}

} // namespace Metal
