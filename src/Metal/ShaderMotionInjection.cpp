// Shader motion-output injection: rewrites GLSL fragment/vertex source to also emit per-pixel
// motion vectors (and optional coverage) for the temporal/motion compositor. Pure source
// transforms — split out of WEEffectPipelineCache.mm (ShaderPipeline source-rewrite layer).

#include "ShaderMotionInjection.h"

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>

#include "ShaderStringUtils.h"   // containsIdentifier / replaceIdentifier / ...
#include "ShaderBaseClassify.h"  // endsWith / is*ShaderBase / comboValueOr
#include "ShaderSourceScan.h"    // glslSourceContainsIdentifierToken

namespace Metal {

static bool shaderMotionInjectionSupported(const std::string& shaderBase,
                                           const std::map<std::string, int>& combos) {
    if (isParticleReactiveZeroMotionShaderBase(shaderBase)) {
        return true;
    }
    if (comboValueOr(combos, "SKINNING", 0) != 0 &&
        (shaderBase == "genericimage2" ||
         shaderBase == "genericimage3" ||
         shaderBase == "genericimage4")) {
        return true;
    }
    if (isEffectShaderBase(shaderBase, "effects/waterwaves")) {
        // The first runtime injector covers the common UV-domain waterwaves
        // path. Perspective projection has a different texcoord model and gets
        // a zero-motion fallback until it has a dedicated injector.
        return comboValueOr(combos, "PERSPECTIVE", 0) == 0;
    }
    if (isEffectShaderBase(shaderBase, "effects/waterflow")) {
        return true;
    }
    if (isEffectShaderBase(shaderBase, "effects/waterripple")) {
        // Perspective mode reconstructs ripple coordinates from a projected
        // quad. Keep the first injector to the authored UV-domain path.
        return comboValueOr(combos, "PERSPECTIVE", 0) == 0;
    }
    if (isEffectShaderBase(shaderBase, "effects/foliagesway")) {
        // MODE=0 is UV-domain sway in the fragment shader. MODE=1 moves
        // vertices and needs a separate vertex-domain pass.
        return comboValueOr(combos, "MODE", 0) == 0;
    }
    if (isEffectShaderBase(shaderBase, "effects/scroll")) {
        return true;
    }
    if (isEffectShaderBase(shaderBase, "effects/shake")) {
        // Audio-driven shake needs previous audio state to be accurate. Keep
        // it on the zero-motion path until the renderer has a delayed audio
        // history source for shader injection.
        return comboValueOr(combos, "AUDIOPROCESSING", 0) == 0;
    }
    if (isEffectShaderBase(shaderBase, "effects/iris")) {
        return true;
    }
    if (isEffectShaderBase(shaderBase, "effects/pulse")) {
        return true;
    }
    if (isProceduralNoiseShaderBase(shaderBase)) {
        // Color procedural noise synthesizes animated pixels in place. Without
        // an analytical velocity field, mark covered output as reactive zero
        // motion instead of silently reusing stale Temporal history.
        return comboValueOr(combos, "AA_CATEGORY", 0) == 0;
    }
    if (isShineCombineShaderBase(shaderBase)) {
        // The dynamic shine/noise/ray work happens in scratch passes; the final
        // combine is the visible overlay point where Temporal needs guidance.
        return true;
    }
    if (isAudioResponsiveOscilloscopeShaderBase(shaderBase)) {
        // This workshop effect is a color/alpha oscilloscope overlay. Audio
        // changes its line intensity/shape in place rather than advecting a
        // sampled texture, so explicit zero motion is preferable to resetting
        // the whole temporal history every frame.
        return true;
    }
    if (isLightshaftsShaderBase(shaderBase)) {
        // Lightshafts animate procedural ray intensity/noise in place. The
        // temporal input should therefore mark covered pixels with zero motion
        // and rely on the reactive mask for the translucent content changes.
        return true;
    }
    if (isProceduralReactiveZeroMotionShaderBase(shaderBase)) {
        return true;
    }
    if (isAutoSwayShaderBase(shaderBase)) {
        // auto_sway v1.1 (AA_VERSION=2) computes node motion in the vertex
        // shader and mutates UVs in the fragment shader. The injector below
        // replays those fragment-side UV rotations with g_Time - delta. Keep
        // the first support window narrow until the other shader revisions and
        // noise branch have been validated.
        const int timeInterp = comboValueOr(combos, "AUTO_TIMEOFFSET_INTERPOLATION", 0);
        return comboValueOr(combos, "AA_VERSION", 2) == 2 &&
               comboValueOr(combos, "NOISE", 0) == 0 &&
               comboValueOr(combos, "DEBUG", 0) == 0 &&
               comboValueOr(combos, "AUTO_TIMEOFFSET", 1) == 1 &&
               comboValueOr(combos, "EXPONENT", 0) == 0 &&
               timeInterp >= 0 && timeInterp <= 5;
    }
    return false;
}

bool shaderMotionOutputPrefersReactiveMask(const std::string& shaderBase) {
    return isParticleReactiveZeroMotionShaderBase(shaderBase) ||
           isEffectShaderBase(shaderBase, "effects/pulse") ||
           isProceduralNoiseShaderBase(shaderBase) ||
           isShineCombineShaderBase(shaderBase) ||
           isAudioResponsiveOscilloscopeShaderBase(shaderBase) ||
           isLightshaftsShaderBase(shaderBase) ||
           isProceduralReactiveZeroMotionShaderBase(shaderBase);
}

static int choosePreviousMotionTextureBinding(const std::string& fs) {
    for (int binding = 15; binding >= 0; --binding) {
        const std::string needle = "layout(binding=" + std::to_string(binding) + ") uniform sampler";
        if (fs.find(needle) == std::string::npos) return binding;
    }
    return -1;
}

static bool injectMotionOutputDeclaration(std::string& fs,
                                          int previousMotionBinding,
                                          bool includeCoverageOutput,
                                          bool includePreviousMotionInput = true) {
    const std::string headerOut = "out vec4 out_FragColor;\n";
    const std::string motionOut =
        std::string(
        "layout(location = 0) out vec4 out_FragColor;\n"
        "layout(location = 1) out vec2 we_Motion;\n") +
        (includeCoverageOutput ? "layout(location = 2) out float we_MotionCoverage;\n" : "") +
        (includePreviousMotionInput
             ? std::string(
                   "uniform float g_MotionDeltaTime;\n"
                   "uniform vec3 g_Screen;\n") +
                   "layout(binding=" + std::to_string(previousMotionBinding) + ") uniform sampler2D we_PreviousMotionTexture;\n" +
                   "vec2 we_PreviousMotionAt(vec2 uv) {\n"
                   "\treturn texture(we_PreviousMotionTexture, clamp(uv, vec2(0.0), vec2(1.0))).rg;\n"
                   "}\n"
             : std::string());
    if (!replaceFirst(fs, headerOut, motionOut)) return false;
    const std::string init =
        includeCoverageOutput
            ? "void main() {\n\twe_Motion = vec2(0.0);\n\twe_MotionCoverage = 0.0;"
            : "void main() {\n\twe_Motion = vec2(0.0);";
    (void)replaceFirst(fs, "void main() {", init);
    return true;
}

static std::optional<size_t> findMainClosingBrace(const std::string& src) {
    const size_t mainPos = src.find("void main");
    if (mainPos == std::string::npos) return std::nullopt;
    const size_t openBrace = src.find('{', mainPos);
    if (openBrace == std::string::npos) return std::nullopt;

    int depth = 1;
    for (size_t p = openBrace + 1; p < src.size(); ++p) {
        const char c = src[p];
        if (c == '{') {
            depth++;
        } else if (c == '}') {
            depth--;
            if (depth == 0) return p;
        }
    }
    return std::nullopt;
}

static bool injectMotionVisibilityMask(std::string& fs,
                                       bool includeCoverageOutput,
                                       bool forceFullCoverage = false) {
    const auto closeBrace = findMainClosingBrace(fs);
    if (!closeBrace.has_value()) return false;
    const std::string visibilityMask = includeCoverageOutput
        ? (forceFullCoverage
              ? "\n\t{\n"
                "\t\twe_MotionCoverage = 1.0;\n"
                "\t}\n"
              : "\n\t{\n"
                "\t\tfloat weMotionVisibility = clamp(out_FragColor.a, 0.0, 1.0);\n"
                "\t\twe_MotionCoverage = weMotionVisibility;\n"
                "\t}\n")
        : "\n\t{\n"
          "\t\tfloat weMotionVisibility = clamp(out_FragColor.a, 0.0, 1.0);\n"
          "\t\twe_Motion *= weMotionVisibility;\n"
          "\t}\n";
    fs.insert(*closeBrace, visibilityMask);
    return true;
}

static bool particleSparseMotionRequested() {
    const char* value = std::getenv("SCENE_FI_PARTICLE_MOTION");
    return value && value[0] == '1' && value[1] == '\0';
}

// genericparticle already expands every sprite to six vertices on the CPU.
// A second, tightly-packed float2 stream therefore carries one exact
// previous-current pixel displacement per emitted vertex without growing the
// normal particle vertex format. Unsupported/birth vertices contain zero and
// remain covered by the existing reactive footprint for Temporal; the FI
// admission ledger bounds how much of an interval may use that fallback.
static bool injectParticleSparseMotion(std::string& vs, std::string& fs) {
    const std::string positionDecl = "attribute vec3 a_Position;";
    const std::string motionDecl =
        "attribute vec3 a_Position;\n"
        "attribute vec2 a_TemporalMotionPixels;\n"
        "varying vec2 we_ParticleMotionPixels;";
    if (!replaceFirst(vs, positionDecl, motionDecl)) return false;
    if (!replaceFirst(vs,
                      "void main() {",
                      "void main() {\n\twe_ParticleMotionPixels = "
                      "a_TemporalMotionPixels;")) {
        return false;
    }
    if (!replaceFirst(fs,
                      "void main() {",
                      "varying vec2 we_ParticleMotionPixels;\n\nvoid main() {")) {
        return false;
    }
    return replaceFirst(fs,
                        "we_Motion = vec2(0.0);",
                        "we_Motion = we_ParticleMotionPixels;");
}

static bool injectPuppetSkinningMotion(std::string& vs, std::string& fs) {
    const std::string bonesDecl = "uniform mat4x3 g_Bones[BONECOUNT];";
    const std::string bonesInjected =
        "uniform mat4x3 g_Bones[BONECOUNT];\n"
        "uniform mat4x3 g_PreviousBones[BONECOUNT];\n"
        "varying vec2 we_MotionCurNdc;\n"
        "varying vec2 we_MotionPrevNdc;";
    if (!replaceFirst(vs, bonesDecl, bonesInjected)) return false;

    const std::string skinNeedle = "localPos = mul(vec4(localPos, 1.0), g_Bones";
    const size_t skinPos = vs.find(skinNeedle);
    if (skinPos == std::string::npos) return false;
    const size_t blockStart = vs.rfind("#if SKINNING", skinPos);
    if (blockStart == std::string::npos) return false;
    const size_t blockEndNeedle = vs.find("#endif", skinPos);
    if (blockEndNeedle == std::string::npos) return false;
    const size_t blockEnd = blockEndNeedle + std::strlen("#endif");
    const std::string oldBlock = vs.substr(blockStart, blockEnd - blockStart);
    if (oldBlock.find("a_BlendIndices") == std::string::npos ||
        oldBlock.find("a_BlendWeights") == std::string::npos ||
        oldBlock.find("g_Bones") == std::string::npos) {
        return false;
    }

    const std::string currentSkinMatrix =
        "g_Bones[a_BlendIndices.x] * a_BlendWeights.x +\n"
        "\t\t\t\t\tg_Bones[a_BlendIndices.y] * a_BlendWeights.y +\n"
        "\t\t\t\t\tg_Bones[a_BlendIndices.z] * a_BlendWeights.z +\n"
        "\t\t\t\t\tg_Bones[a_BlendIndices.w] * a_BlendWeights.w";
    const std::string previousSkinMatrix =
        "g_PreviousBones[a_BlendIndices.x] * a_BlendWeights.x +\n"
        "\t\t\t\t\tg_PreviousBones[a_BlendIndices.y] * a_BlendWeights.y +\n"
        "\t\t\t\t\tg_PreviousBones[a_BlendIndices.z] * a_BlendWeights.z +\n"
        "\t\t\t\t\tg_PreviousBones[a_BlendIndices.w] * a_BlendWeights.w";
    const std::string newBlock =
        "#if SKINNING\n"
        "\tvec3 we_PreSkinLocalPos = localPos;\n"
        "\tmat4x3 we_CurrentSkinMatrix = " + currentSkinMatrix + ";\n"
        "\tmat4x3 we_PreviousSkinMatrix = " + previousSkinMatrix + ";\n"
        "\tlocalPos = mul(vec4(we_PreSkinLocalPos, 1.0), we_CurrentSkinMatrix);\n"
        "\tvec3 we_PreviousLocalPos = mul(vec4(we_PreSkinLocalPos, 1.0), we_PreviousSkinMatrix);\n"
        "#endif";
    vs.replace(blockStart, blockEnd - blockStart, newBlock);

    const size_t mainPos = vs.find("void main()");
    if (mainPos == std::string::npos) return false;
    const std::string prelightNeedle = "\n#if VERTEXCOLOR";
    size_t prelightPos = vs.find(prelightNeedle, mainPos);
    if (prelightPos == std::string::npos) {
        prelightPos = vs.find("\n#if BLENDMODE", mainPos);
    }
    if (prelightPos == std::string::npos) return false;
    const std::string vertexMotion =
        "\n#if SKINNING\n"
        "\tvec4 we_PreviousClip;\n"
        "#if LIGHTING\n"
        "\twe_PreviousClip = mul(mul(vec4(we_PreviousLocalPos, 1.0), M_MDL), M_VP);\n"
        "#else\n"
        "\twe_PreviousClip = mul(vec4(we_PreviousLocalPos, 1.0), M_MVP);\n"
        "#endif\n"
        "#if PRELIGHTING\n"
        "\twe_PreviousClip = gl_Position;\n"
        "#endif\n"
        "\twe_MotionCurNdc = gl_Position.xy / max(abs(gl_Position.w), 1e-6);\n"
        "\twe_MotionPrevNdc = we_PreviousClip.xy / max(abs(we_PreviousClip.w), 1e-6);\n"
        "#endif\n";
    vs.insert(prelightPos, vertexMotion);

    const std::string varyingDefine = "#define varying in\n";
    const std::string motionVaryings =
        "#define varying in\n"
        "varying vec2 we_MotionCurNdc;\n"
        "varying vec2 we_MotionPrevNdc;\n";
    if (!replaceFirst(fs, varyingDefine, motionVaryings)) return false;
    const std::string zeroNeedle = "\twe_Motion = vec2(0.0);";
    const std::string zeroInjected =
        "\twe_Motion = vec2(0.0);\n"
        "#if SKINNING\n"
        "\twe_Motion = (we_MotionPrevNdc - we_MotionCurNdc) * (0.5 * g_Screen.xy);\n"
        "#endif";
    return replaceFirst(fs, zeroNeedle, zeroInjected);
}

static bool injectWaterwavesMotion(std::string& fs) {
    const std::string needle = "\tout_FragColor = texSample2D(g_Texture0, texCoord);";
    const std::string injected =
        "\tfloat weMotionDistancePrev = distance - max(g_MotionDeltaTime, 0.0) * g_Speed;\n"
        "\tvec2 weMotionOffsetPrev = sin(weMotionDistancePrev) * offset * strength * mask;\n"
        "\tvec2 weMotionOffsetCur = sin(distance) * offset * strength * mask;\n"
        "\twe_Motion = we_PreviousMotionAt(texCoord) + (weMotionOffsetPrev - weMotionOffsetCur) * g_Screen.xy;\n"
        "\tout_FragColor = texSample2D(g_Texture0, texCoord);";
    return replaceFirst(fs, needle, injected);
}

static bool ensureFragmentUniform(std::string& fs, const char* declaration) {
    const std::string decl = declaration;
    const size_t nameStart = decl.rfind(' ', decl.find(';'));
    if (nameStart != std::string::npos) {
        const size_t nameEnd = decl.find(';', nameStart + 1);
        if (nameEnd != std::string::npos) {
            const std::string name = decl.substr(nameStart + 1, nameEnd - nameStart - 1);
            if (glslSourceContainsIdentifierToken(fs, name.c_str())) return true;
        }
    } else if (fs.find(decl) != std::string::npos) {
        return true;
    }
    return replaceFirst(fs, "uniform vec3 g_Screen;\n", "uniform vec3 g_Screen;\n" + decl);
}

static bool injectWaterflowMotion(std::string& fs) {
    const bool usesFeatheredVaryingBlend = fs.find("v_Blend") != std::string::npos;
    if (!ensureFragmentUniform(fs, "uniform float g_Time;\n") ||
        !ensureFragmentUniform(fs, "uniform float g_FlowSpeed;\n")) {
        return false;
    }
    if (usesFeatheredVaryingBlend &&
        !ensureFragmentUniform(fs, "uniform float g_PhaseFeather;\n")) {
        return false;
    }

    const std::string needle = "\tout_FragColor = mix(albedo, flowAlbedo, flowAmount);";
    std::string injected =
        "\tfloat wePrevTime = g_Time - max(g_MotionDeltaTime, 0.0);\n"
        "\tvec4 wePrevCycles = vec4(frac(wePrevTime * g_FlowSpeed),\n"
        "\t\t\t\t\t\t\t\tfrac(wePrevTime * g_FlowSpeed + 0.5),\n"
        "\t\t\t\t\t\t\t\tfrac(0.25 + wePrevTime * g_FlowSpeed),\n"
        "\t\t\t\t\t\t\t\tfrac(0.25 + wePrevTime * g_FlowSpeed + 0.5));\n"
        "\tfloat wePrevBlend = 2.0 * abs(wePrevCycles.x - 0.5);\n"
        "\tfloat wePrevBlend2 = 2.0 * abs(wePrevCycles.z - 0.5);\n";
    if (usesFeatheredVaryingBlend) {
        injected +=
        "\tvec2 weSmoothParams = vec2(0.5 - g_PhaseFeather, 0.5 + g_PhaseFeather);\n"
        "\twePrevBlend = smoothstep(weSmoothParams.x, weSmoothParams.y, wePrevBlend);\n"
        "\twePrevBlend2 = smoothstep(weSmoothParams.x, weSmoothParams.y, wePrevBlend2);\n";
    }
    injected +=
        "\twePrevCycles -= CAST4(0.5);\n"
        "\tvec4 wePrevFlowUVOffset = CAST4(flowMask.xyxy * g_FlowAmp * 0.1) * wePrevCycles.xxyy;\n"
        "\tvec4 wePrevFlowUVOffset2 = CAST4(flowMask.xyxy * g_FlowAmp * 0.1) * wePrevCycles.zzww;\n"
        "\tvec2 weCurBlend = ";
    injected += usesFeatheredVaryingBlend ? "v_Blend" : "vec2(blend, blend2)";
    injected += ";\n"
        "\tvec2 weCurOffsetA = mix(flowUVOffset.xy, flowUVOffset.zw, weCurBlend.x);\n"
        "\tvec2 weCurOffsetB = mix(flowUVOffset2.xy, flowUVOffset2.zw, weCurBlend.y);\n"
        "\tvec2 wePrevOffsetA = mix(wePrevFlowUVOffset.xy, wePrevFlowUVOffset.zw, wePrevBlend);\n"
        "\tvec2 wePrevOffsetB = mix(wePrevFlowUVOffset2.xy, wePrevFlowUVOffset2.zw, wePrevBlend2);\n"
        "\tfloat weFlowPhaseMix = smoothstep(0.2, 0.8, flowPhase);\n"
        "\tvec2 weCurSampleOffset = mix(weCurOffsetA, weCurOffsetB, weFlowPhaseMix) * flowAmount;\n"
        "\tvec2 wePrevSampleOffset = mix(wePrevOffsetA, wePrevOffsetB, weFlowPhaseMix) * flowAmount;\n"
        "\tvec2 weCurSampleCoord = v_TexCoord.xy + weCurSampleOffset;\n"
        "\twe_Motion = we_PreviousMotionAt(weCurSampleCoord) + (wePrevSampleOffset - weCurSampleOffset) * g_Screen.xy;\n"
        "\tout_FragColor = mix(albedo, flowAlbedo, flowAmount);";
    return replaceFirst(fs, needle, injected);
}

static bool injectWaterrippleMotion(std::string& fs) {
    if (!replaceFirst(fs,
                      "uniform vec3 g_Screen;\n",
                      "uniform vec3 g_Screen;\n"
                      "uniform vec4 g_Texture0Resolution;\n"
                      "uniform float g_Time;\n"
                      "uniform float g_AnimationSpeed;\n"
                      "uniform float g_Scale;\n"
                      "uniform float g_ScrollSpeed;\n"
                      "uniform float g_Direction;\n"
                      "uniform float g_Ratio;\n")) {
        return false;
    }

    const std::string needle = "\ttexCoord.xy += normal.xy * g_Strength * g_Strength * mask;";
    const std::string injected =
        "\tfloat wePrevTime = g_Time - max(g_MotionDeltaTime, 0.0);\n"
        "\tvec2 wePrevScroll = rotateVec2(vec2(0, 1), g_Direction) * g_ScrollSpeed * g_ScrollSpeed * wePrevTime;\n"
        "\tvec4 wePrevRippleCoords;\n"
        "\twePrevRippleCoords.xy = v_TexCoord.xy + wePrevTime * g_AnimationSpeed * g_AnimationSpeed + wePrevScroll;\n"
        "\twePrevRippleCoords.zw = v_TexCoord.xy * 1.333 - wePrevTime * g_AnimationSpeed * g_AnimationSpeed + wePrevScroll;\n"
        "\twePrevRippleCoords *= g_Scale;\n"
        "\tfloat weRippleTextureAdjustment = (g_Texture0Resolution.x / g_Texture0Resolution.y);\n"
        "\twePrevRippleCoords.xz *= weRippleTextureAdjustment;\n"
        "\twePrevRippleCoords.yw *= g_Ratio;\n"
        "\tvec3 wePrevN1 = texSample2D(g_Texture2, wePrevRippleCoords.xy).xyz * 2.0 - 1.0;\n"
        "\tvec3 wePrevN2 = texSample2D(g_Texture2, wePrevRippleCoords.zw).xyz * 2.0 - 1.0;\n"
        "\tvec3 wePrevNormal = normalize(vec3(wePrevN1.xy + wePrevN2.xy, wePrevN1.z));\n"
        "\tvec2 weCurRippleOffset = normal.xy * g_Strength * g_Strength * mask;\n"
        "\tvec2 wePrevRippleOffset = wePrevNormal.xy * g_Strength * g_Strength * mask;\n"
        "\tvec2 weCurSampleCoord = texCoord.xy + weCurRippleOffset;\n"
        "\twe_Motion = we_PreviousMotionAt(weCurSampleCoord) + (wePrevRippleOffset - weCurRippleOffset) * g_Screen.xy;\n"
        "\ttexCoord.xy += weCurRippleOffset;";
    return replaceFirst(fs, needle, injected);
}

static bool injectFoliageSwayMotion(std::string& fs) {
    const std::string needle =
        "\tout_FragColor = texSample2D(g_Texture0, texCoordOffset + v_TexCoord.xy);";
    const std::string injected =
        "\tvec4 wePrevSines = phase + g_Speed * (g_Time - max(g_MotionDeltaTime, 0.0)) * vec4(1, -0.16161616, 0.0083333, -0.00019841);\n"
        "\twePrevSines = sin(wePrevSines);\n"
        "\tvec4 wePrevCSines = 0.4 + phase + g_Speed * (g_Time - max(g_MotionDeltaTime, 0.0)) * vec4(-0.5, 0.041666666, -0.0013888889, 0.000024801587);\n"
        "\twePrevCSines = sin(wePrevCSines);\n"
        "\twePrevSines = pow(abs(wePrevSines), CAST4(g_Power)) * sign(wePrevSines);\n"
        "\twePrevCSines = pow(abs(wePrevCSines), CAST4(g_Power)) * sign(wePrevCSines);\n"
        "\tvec2 wePrevTexCoordOffset;\n"
        "\twePrevTexCoordOffset.x = v_TexCoordNoise.z * dot(wePrevSines, CAST4(amp));\n"
        "\twePrevTexCoordOffset.y = v_TexCoordNoise.w * dot(wePrevCSines, CAST4(amp));\n"
        "\tvec2 weCurSampleCoord = texCoordOffset + v_TexCoord.xy;\n"
        "\twe_Motion = we_PreviousMotionAt(weCurSampleCoord) + (wePrevTexCoordOffset - texCoordOffset) * g_Screen.xy;\n"
        "\tout_FragColor = texSample2D(g_Texture0, texCoordOffset + v_TexCoord.xy);";
    return replaceFirst(fs, needle, injected);
}

static bool injectScrollMotion(std::string& fs) {
    if (!replaceFirst(fs,
                      "uniform vec3 g_Screen;\n",
                      "uniform vec3 g_Screen;\n"
                      "uniform float g_ScrollX;\n"
                      "uniform float g_ScrollY;\n")) {
        return false;
    }

    const std::string needle = "\tout_FragColor = texSample2D(g_Texture0, texCoord);";
    const std::string injected =
        "\tvec2 weMotionScroll = vec2(g_ScrollX, g_ScrollY);\n"
        "\tweMotionScroll = sign(weMotionScroll) * weMotionScroll * weMotionScroll;\n"
        "\twe_Motion = we_PreviousMotionAt(texCoord) - weMotionScroll * g_Scale * max(g_MotionDeltaTime, 0.0) * g_Screen.xy;\n"
        "\tout_FragColor = texSample2D(g_Texture0, texCoord);";
    return replaceFirst(fs, needle, injected);
}

static bool injectShakeMotion(std::string& fs, bool includeCoverageOutput) {
    const std::string needle =
        "\tvec2 texCoordOffset = offset * g_Amp * g_Amp * flowMask;";
    const std::string injected =
        "\tfloat wePrevOffset = 0.0;\n"
        "#if NOISE\n"
        "\tvec4 wePrevSines = flowPhase + frac(g_Speed * (g_Time - max(g_MotionDeltaTime, 0.0)) / M_PI_2 * vec4(1, -0.16161616, 0.0083333, -0.00019841)) * M_PI_2;\n"
        "\tvec4 wePrevCSines = cos(wePrevSines);\n"
        "\twePrevSines = sin(wePrevSines);\n"
        "\tvec4 wePrevBase = step(0.0, wePrevCSines);\n"
        "\twePrevSines = wePrevSines * 0.498 + 0.5;\n"
        "\twePrevSines = mix(1.0 - pow(1.0 - wePrevSines, CAST4(g_Friction.x)), pow(wePrevSines, CAST4(g_Friction.y)), wePrevBase);\n"
        "\twePrevOffset = dot(CAST4(0.5), wePrevSines);\n"
        "#else\n"
        "\tfloat wePrevTime = g_Speed * (g_Time - max(g_MotionDeltaTime, 0.0)) + flowPhase;\n"
        "\twePrevOffset = sin(frac(wePrevTime / M_PI_2) * M_PI_2);\n"
        "\twePrevOffset = wePrevOffset * 0.498 + 0.5;\n"
        "\tfloat wePrevBase = step(0.0, cos(wePrevTime));\n"
        "\twePrevOffset = mix(1.0 - pow(1.0 - wePrevOffset, g_Friction.x), pow(wePrevOffset, g_Friction.y), wePrevBase);\n"
        "#endif\n"
        "\twePrevOffset = saturate((wePrevOffset - v_Bounds.x) * v_Bounds.y);\n"
        "#if DIRECTION == 0\n"
        "\twePrevOffset = wePrevOffset * 2.0 - 1.0;\n"
        "#endif\n"
        "#if DIRECTION == 2\n"
        "\twePrevOffset = wePrevOffset - 1.0;\n"
        "#endif\n"
        "\tvec2 wePrevTexCoordOffset = wePrevOffset * g_Amp * g_Amp * flowMask;\n"
        "\tvec2 texCoordOffset = offset * g_Amp * g_Amp * flowMask;\n"
        "\twe_Motion = we_PreviousMotionAt(texCoordOffset + v_TexCoord.xy) + (wePrevTexCoordOffset - texCoordOffset) * g_Screen.xy;";
    if (!replaceFirst(fs, needle, injected)) return false;

    if (!includeCoverageOutput) {
        (void)replaceFirst(fs,
                           "\tfloat mask = texSample2D(g_Texture3, texCoordOffset * v_TexCoordMask.zw + v_TexCoordMask.xy).r;",
                           "\tfloat mask = texSample2D(g_Texture3, texCoordOffset * v_TexCoordMask.zw + v_TexCoordMask.xy).r;\n"
                           "\twe_Motion *= mask;");
    }
    return true;
}

static bool injectIrisMotion(std::string& fs) {
    const size_t uniformPos = fs.find("uniform vec3 g_EyeColor");
    if (uniformPos == std::string::npos) return false;
    const size_t uniformLineEnd = fs.find('\n', uniformPos);
    if (uniformLineEnd == std::string::npos) return false;
    const std::string uniformInjected =
        "uniform float g_Time;\n"
        "uniform vec2 g_Scale;\n"
        "uniform float g_Speed;\n"
        "uniform float g_Rough;\n"
        "uniform float g_NoiseAmount;\n"
        "uniform float g_PhaseOffset;\n";
    fs.insert(uniformLineEnd + 1, uniformInjected);

    const std::string mainNeedle = "void main() {\n";
    const std::string helper =
        "vec2 weIrisOffsetAtTime(float sampleTime) {\n"
        "\tfloat time = (sampleTime * g_Speed) + g_PhaseOffset;\n"
        "\tfloat lowDt = floor(time);\n"
        "\tvec2 motion2 = sin(1.9 * (lowDt + vec2(0.0, 1.0)));\n"
        "\tvec4 motion4 = sin(2.5 * (lowDt + vec4(0.0, 0.0, 1.0, 1.0)) + vec4(1.0, 2.0, 1.0, 2.0));\n"
        "\tvec2 moveStart = motion2.xx + motion4.xy;\n"
        "\tvec2 moveEnd = motion2.yy + motion4.zw;\n"
        "\tfloat t = smoothstep(1.0 - g_Rough, 1.0, cos(fract(time) * 3.14159265358979323846) * -0.5 + 0.5);\n"
        "\tvec2 da = mix(moveStart, moveEnd, t);\n"
        "\tda.x += sin(time) * g_NoiseAmount;\n"
        "\tda.y += cos(time) * g_NoiseAmount;\n"
        "\treturn da * g_Scale * 0.001;\n"
        "}\n\n"
        "void main() {\n";
    if (!replaceFirst(fs, mainNeedle, helper)) return false;

    const std::string motionNeedle = "\tvec4 albedo = texSample2D(g_Texture0, v_TexCoord.xy);";
    const std::string motionInjected =
        "\tvec2 wePrevIrisOffset = weIrisOffsetAtTime(g_Time - max(g_MotionDeltaTime, 0.0));\n"
        "\tvec2 weCurIrisOffset = v_TexCoordIris.xy;\n"
        "\tfloat weIrisMotionMask = 1.0;\n"
        "#if MASK\n"
        "\tweIrisMotionMask *= texSample2D(g_Texture1, v_TexCoord.zw).r;\n"
        "#endif\n"
        "\twe_Motion = we_PreviousMotionAt(v_TexCoord.xy) + (wePrevIrisOffset - weCurIrisOffset) * weIrisMotionMask * g_Screen.xy;\n"
        "\tvec4 albedo = texSample2D(g_Texture0, v_TexCoord.xy);";
    return replaceFirst(fs, motionNeedle, motionInjected);
}

static bool injectAutoSwayMotion(std::string& fs) {
    const size_t blockPos = fs.find("#if AA_VERSION == 2");
    if (blockPos == std::string::npos) return false;
    if (fs.find("void calNode(inout vec4 texCoord", blockPos) == std::string::npos ||
        fs.find("v_MotionRadian1", blockPos) == std::string::npos ||
        fs.find("we_v_TexCoord", blockPos) == std::string::npos) {
        return false;
    }

    const std::string helper =
        "#if AA_VERSION == 2\n"
        "uniform float g_GlobalWindOffset;\n"
        "uniform float g_GlobalTimeOffset;\n"
        "uniform float g_Speed;\n"
        "uniform float g_Inertia;\n"
        "uniform float g_SigmentCount;\n"
        "\n"
        "float weAutoSwayTimeLinear(float nodeNum) {\n"
        "\treturn saturate((nodeNum - 2.0) / (float(NODE_COUNT) - 2.0));\n"
        "}\n"
        "\n"
        "float weAutoSwayTimeCubic(float nodeNum) {\n"
        "\tfloat t = weAutoSwayTimeLinear(nodeNum);\n"
        "\treturn t * t * t;\n"
        "}\n"
        "\n"
        "float weAutoSwayTimeQuart(float nodeNum) {\n"
        "\tfloat t = weAutoSwayTimeLinear(nodeNum);\n"
        "\treturn t * t * t * t;\n"
        "}\n"
        "\n"
        "float weAutoSwayTimeQuint(float nodeNum) {\n"
        "\tfloat t = weAutoSwayTimeLinear(nodeNum);\n"
        "\treturn t * t * t * t * t;\n"
        "}\n"
        "\n"
        "float weAutoSwayTimeCirc(float nodeNum) {\n"
        "\tfloat t = weAutoSwayTimeLinear(nodeNum);\n"
        "\treturn 1.0 - sqrt(max(0.0, 1.0 - t * t));\n"
        "}\n"
        "\n"
        "float weAutoSwayTimeSine(float nodeNum) {\n"
        "\tfloat t = weAutoSwayTimeLinear(nodeNum);\n"
        "\treturn 1.0 - cos(t * M_PI * 0.5);\n"
        "}\n"
        "\n"
        "float weAutoSwayTimeOffset(float nodeNum) {\n"
        "#if AUTO_TIMEOFFSET_INTERPOLATION == LINEAR\n"
        "\treturn weAutoSwayTimeLinear(nodeNum);\n"
        "#endif\n"
        "#if AUTO_TIMEOFFSET_INTERPOLATION == CUBIC\n"
        "\treturn weAutoSwayTimeCubic(nodeNum);\n"
        "#endif\n"
        "#if AUTO_TIMEOFFSET_INTERPOLATION == QUART\n"
        "\treturn weAutoSwayTimeQuart(nodeNum);\n"
        "#endif\n"
        "#if AUTO_TIMEOFFSET_INTERPOLATION == QUINT\n"
        "\treturn weAutoSwayTimeQuint(nodeNum);\n"
        "#endif\n"
        "#if AUTO_TIMEOFFSET_INTERPOLATION == CIRC\n"
        "\treturn weAutoSwayTimeCirc(nodeNum);\n"
        "#endif\n"
        "#if AUTO_TIMEOFFSET_INTERPOLATION == SINE\n"
        "\treturn weAutoSwayTimeSine(nodeNum);\n"
        "#endif\n"
        "\treturn weAutoSwayTimeLinear(nodeNum);\n"
        "}\n"
        "\n"
        "float weAutoSwayMotionRadian(int nodeNum, float thisWindDirection, float nextWindDirection, float inertia, float sampleTime) {\n"
        "\tfloat motionOffset = g_Inertia * g_SigmentCount;\n"
        "\tfloat thisMotionTime = g_GlobalTimeOffset + sampleTime * g_Speed;\n"
        "\tfloat prevMotionTime = thisMotionTime;\n"
        "\tthisMotionTime += motionOffset * weAutoSwayTimeOffset(float(nodeNum));\n"
        "\tprevMotionTime += motionOffset * weAutoSwayTimeOffset(float(nodeNum + 1));\n"
        "\tfloat thisMotionRadian = sin(thisMotionTime * M_PI_D2);\n"
        "\tfloat prevMotionRadian = sin(prevMotionTime * M_PI_D2) * inertia;\n"
        "\tthisMotionRadian += sin(thisWindDirection + M_PI_D2) + sin(g_GlobalWindOffset);\n"
        "\tprevMotionRadian += sin(nextWindDirection + M_PI_D2);\n"
        "\tprevMotionRadian *= step(0.5, float(nodeNum));\n"
        "\treturn thisMotionRadian - prevMotionRadian;\n"
        "}\n"
        "#endif\n"
        "\n";
    fs.insert(blockPos, helper);

    const std::string needle = "\twe_v_TexCoord.xz *= v_reciprocalAspect;";
    const size_t insertedBlockPos = blockPos + helper.size();
    const size_t motionPos = fs.find(needle, insertedBlockPos);
    if (motionPos == std::string::npos) return false;

    const std::string motion =
        "\tvec4 wePrevTexCoord = v_TexCoord;\n"
        "\tfloat wePrevStageWeight = 0.0;\n"
        "\tfloat wePrevAutoMask = 0.0;\n"
        "\tfloat wePrevSampleTime = g_Time - max(g_MotionDeltaTime, 0.0);\n"
        "#if NODE_COUNT >= 2\n"
        "\tcalNode(wePrevTexCoord, v_aspect, g_SpinCenter2, g_Size1, g_Size2, v_Direction1, v_EndpointDirection1, v_Len1, v_EndpointLen1, v_PosX1, v_EndpointPosX1, weAutoSwayMotionRadian(2, g_WindDirection2, g_WindDirection3, g_Inertia, wePrevSampleTime), u_Damping, mask, wePrevAutoMask, wePrevStageWeight);\n"
        "#endif\n"
        "#if NODE_COUNT >= 3\n"
        "\tcalNode(wePrevTexCoord, v_aspect, g_SpinCenter3, g_Size2, g_Size3, v_Direction2, v_EndpointDirection2, v_Len2, v_EndpointLen2, v_PosX2, v_EndpointPosX2, weAutoSwayMotionRadian(3, g_WindDirection3, g_WindDirection4, g_Inertia, wePrevSampleTime), u_Damping, mask, wePrevAutoMask, wePrevStageWeight);\n"
        "#endif\n"
        "#if NODE_COUNT >= 4\n"
        "\tcalNode(wePrevTexCoord, v_aspect, g_SpinCenter4, g_Size3, g_Size4, v_Direction3, v_EndpointDirection3, v_Len3, v_EndpointLen3, v_PosX3, v_EndpointPosX3, weAutoSwayMotionRadian(4, g_WindDirection4, g_WindDirection5, g_Inertia, wePrevSampleTime), u_Damping, mask, wePrevAutoMask, wePrevStageWeight);\n"
        "#endif\n"
        "#if NODE_COUNT >= 5\n"
        "\tcalNode(wePrevTexCoord, v_aspect, g_SpinCenter5, g_Size4, g_Size5, v_Direction4, v_EndpointDirection4, v_Len4, v_EndpointLen4, v_PosX4, v_EndpointPosX4, weAutoSwayMotionRadian(5, g_WindDirection5, g_WindDirection6, g_Inertia, wePrevSampleTime), u_Damping, mask, wePrevAutoMask, wePrevStageWeight);\n"
        "#endif\n"
        "#if NODE_COUNT >= 6\n"
        "\tcalNode(wePrevTexCoord, v_aspect, g_SpinCenter6, g_Size5, g_Size6, v_Direction5, v_EndpointDirection5, v_Len5, v_EndpointLen5, v_PosX5, v_EndpointPosX5, weAutoSwayMotionRadian(6, g_WindDirection6, g_WindDirection7, g_Inertia, wePrevSampleTime), u_Damping, mask, wePrevAutoMask, wePrevStageWeight);\n"
        "#endif\n"
        "#if NODE_COUNT >= 7\n"
        "\tcalNode(wePrevTexCoord, v_aspect, g_SpinCenter7, g_Size6, g_Size7, v_Direction6, v_EndpointDirection6, v_Len6, v_EndpointLen6, v_PosX6, v_EndpointPosX6, weAutoSwayMotionRadian(7, g_WindDirection7, g_WindDirection8, g_Inertia, wePrevSampleTime), u_Damping, mask, wePrevAutoMask, wePrevStageWeight);\n"
        "#endif\n"
        "#if NODE_COUNT >= 8\n"
        "\tcalNode(wePrevTexCoord, v_aspect, g_SpinCenter8, g_Size7, g_Size8, v_Direction7, v_EndpointDirection7, v_Len7, v_EndpointLen7, v_PosX7, v_EndpointPosX7, weAutoSwayMotionRadian(8, g_WindDirection8, g_WindDirection9, g_Inertia, wePrevSampleTime), u_Damping, mask, wePrevAutoMask, wePrevStageWeight);\n"
        "#endif\n"
        "#if NODE_COUNT >= 9\n"
        "\tcalNode(wePrevTexCoord, v_aspect, g_SpinCenter9, g_Size8, g_Size9, v_Direction8, v_EndpointDirection8, v_Len8, v_EndpointLen8, v_PosX8, v_EndpointPosX8, weAutoSwayMotionRadian(9, g_WindDirection9, g_WindDirection10, g_Inertia, wePrevSampleTime), u_Damping, mask, wePrevAutoMask, wePrevStageWeight);\n"
        "#endif\n"
        "#if NODE_COUNT >= 10\n"
        "\tcalNode(wePrevTexCoord, v_aspect, g_SpinCenter10, g_Size9, g_Size10, v_Direction9, v_EndpointDirection9, v_Len9, v_EndpointLen9, v_PosX9, v_EndpointPosX9, weAutoSwayMotionRadian(10, g_WindDirection10, g_WindDirection11, g_Inertia, wePrevSampleTime), u_Damping, mask, wePrevAutoMask, wePrevStageWeight);\n"
        "#endif\n"
        "#if NODE_COUNT >= 11\n"
        "\tcalNode(wePrevTexCoord, v_aspect, g_SpinCenter11, g_Size10, g_Size11, v_Direction10, v_EndpointDirection10, v_Len10, v_EndpointLen10, v_PosX10, v_EndpointPosX10, weAutoSwayMotionRadian(11, g_WindDirection11, M_PI_D2, g_Inertia, wePrevSampleTime), u_Damping, mask, wePrevAutoMask, wePrevStageWeight);\n"
        "#endif\n"
        "\tvec2 wePrevSampleCoord = wePrevTexCoord.xy;\n"
        "\tvec2 weCurSampleCoord = we_v_TexCoord.xy;\n"
        "\twePrevSampleCoord.x *= v_reciprocalAspect;\n"
        "\tweCurSampleCoord.x *= v_reciprocalAspect;\n"
        "\twe_Motion = we_PreviousMotionAt(weCurSampleCoord) + (wePrevSampleCoord - weCurSampleCoord) * g_Screen.xy;\n"
        "\n";
    fs.insert(motionPos, motion);
    return true;
}

bool injectShaderMotionOutput(std::string& vs,
                                     std::string& fs,
                                     const std::string& shaderBase,
                                     const std::map<std::string, int>& combos,
                                     int8_t* previousMotionTextureBinding,
                                     bool includeCoverageOutput) {
    if (previousMotionTextureBinding) *previousMotionTextureBinding = -1;
    if (!shaderMotionInjectionSupported(shaderBase, combos)) return false;
    const bool zeroReactiveMotion =
        shaderMotionOutputPrefersReactiveMask(shaderBase);
    const int previousMotionBinding =
        zeroReactiveMotion ? -1 : choosePreviousMotionTextureBinding(fs);
    if (!zeroReactiveMotion && previousMotionBinding < 0) return false;
    if (!injectMotionOutputDeclaration(fs,
                                       previousMotionBinding,
                                       includeCoverageOutput,
                                       !zeroReactiveMotion)) return false;
    bool injected = false;
    if (isParticleReactiveZeroMotionShaderBase(shaderBase)) {
        injected = shaderBase == "genericparticle" &&
                           particleSparseMotionRequested()
                       ? injectParticleSparseMotion(vs, fs)
                       : true;
    } else if (comboValueOr(combos, "SKINNING", 0) != 0 &&
        (shaderBase == "genericimage2" ||
         shaderBase == "genericimage3" ||
         shaderBase == "genericimage4")) {
        injected = injectPuppetSkinningMotion(vs, fs);
    } else if (isEffectShaderBase(shaderBase, "effects/waterwaves")) {
        injected = injectWaterwavesMotion(fs);
    } else if (isEffectShaderBase(shaderBase, "effects/waterflow")) {
        injected = injectWaterflowMotion(fs);
    } else if (isEffectShaderBase(shaderBase, "effects/waterripple")) {
        injected = injectWaterrippleMotion(fs);
    } else if (isEffectShaderBase(shaderBase, "effects/foliagesway")) {
        injected = injectFoliageSwayMotion(fs);
    } else if (isEffectShaderBase(shaderBase, "effects/scroll")) {
        injected = injectScrollMotion(fs);
    } else if (isEffectShaderBase(shaderBase, "effects/shake")) {
        injected = injectShakeMotion(fs, includeCoverageOutput);
    } else if (isEffectShaderBase(shaderBase, "effects/iris")) {
        injected = injectIrisMotion(fs);
    } else if (isEffectShaderBase(shaderBase, "effects/pulse")) {
        injected = true;
    } else if (isProceduralNoiseShaderBase(shaderBase)) {
        injected = true;
    } else if (isShineCombineShaderBase(shaderBase)) {
        injected = true;
    } else if (isAudioResponsiveOscilloscopeShaderBase(shaderBase)) {
        injected = true;
    } else if (isLightshaftsShaderBase(shaderBase)) {
        injected = true;
    } else if (isProceduralReactiveZeroMotionShaderBase(shaderBase)) {
        injected = true;
    } else if (isAutoSwayShaderBase(shaderBase)) {
        injected = injectAutoSwayMotion(fs);
    }
    if (injected) {
        if (previousMotionTextureBinding) {
            *previousMotionTextureBinding = static_cast<int8_t>(previousMotionBinding);
        }
        (void)injectMotionVisibilityMask(
            fs,
            includeCoverageOutput,
            isParticleReactiveZeroMotionShaderBase(shaderBase));
    }
    return injected;
}

}  // namespace Metal
