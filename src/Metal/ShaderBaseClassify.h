#pragma once

// Shader-base classification predicates (which built-in effect a shader path corresponds to)
// plus the endsWith / comboValueOr leaf helpers they use. Pure string/map logic pulled out of
// WEEffectPipelineCache.mm as part of separating the source-rewrite layer from the backend.

#include <map>
#include <string>

namespace Metal {

inline bool endsWith(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline bool isAutoSwayShaderBase(const std::string& shaderBase) {
    return endsWith(shaderBase, "/effects/auto_sway") ||
           endsWith(shaderBase, "/auto_sway") ||
           shaderBase == "effects/auto_sway";
}

inline bool isAudioResponsiveOscilloscopeShaderBase(const std::string& shaderBase) {
    return endsWith(shaderBase, "/effects/audio_responsive_oscilloscope") ||
           endsWith(shaderBase, "/audio_responsive_oscilloscope") ||
           shaderBase == "effects/audio_responsive_oscilloscope";
}

inline bool isLightshaftsShaderBase(const std::string& shaderBase) {
    return endsWith(shaderBase, "/effects/lightshafts") ||
           endsWith(shaderBase, "/lightshafts") ||
           shaderBase == "effects/lightshafts";
}

inline bool isEffectShaderBase(const std::string& shaderBase,
                               const char* builtinEffectBase) {
    if (shaderBase == builtinEffectBase) return true;
    std::string suffix = "/";
    suffix += builtinEffectBase;
    return endsWith(shaderBase, suffix);
}

inline bool isProceduralNoiseShaderBase(const std::string& shaderBase) {
    return isEffectShaderBase(shaderBase, "effects/procedural_noise");
}

inline bool isShineCombineShaderBase(const std::string& shaderBase) {
    return isEffectShaderBase(shaderBase, "effects/shine_combine");
}

inline bool isProceduralReactiveZeroMotionShaderBase(const std::string& shaderBase) {
    // Exported procedural raymarch effects synthesize pixels from time instead
    // of advecting an input texture. A second previous-time raymarch would be
    // too expensive for the motion pass, so keep history safe with covered
    // zero velocity plus reactive guidance.
    return shaderBase == "effects/333" ||
           endsWith(shaderBase, "/effects/333");
}

inline bool isParticleReactiveZeroMotionShaderBase(
    const std::string& shaderBase) {
    // Particle identities are not stable across births/deaths.  The Temporal
    // particle provider therefore writes zero motion plus a conservative
    // reactive footprint instead of claiming an analytical velocity field.
    return shaderBase == "genericparticle" ||
           shaderBase == "genericropeparticle";
}

inline int comboValueOr(const std::map<std::string, int>& combos,
                        const std::string& key,
                        int fallback) {
    const auto it = combos.find(key);
    return it == combos.end() ? fallback : it->second;
}

}  // namespace Metal
