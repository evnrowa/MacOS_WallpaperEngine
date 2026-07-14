// SceneShaderPassPredicates.cpp — verbatim extraction from
// SceneRendererImageObject.mm (formerly file-scope static helpers, lines ~619-703).
// Behavior is byte-for-byte identical; only the `static` linkage was dropped so the
// definitions match the external declarations in the header.
#include "SceneShaderPassPredicates.h"

#include <cstring>

namespace SceneRuntime {

bool shaderNameHasSuffix(const std::string& shaderName, const char* suffix) {
    const size_t suffixLen = std::strlen(suffix);
    return shaderName.size() >= suffixLen &&
           shaderName.compare(shaderName.size() - suffixLen, suffixLen, suffix) == 0;
}

bool isAutoSwayShaderName(const std::string& shaderName) {
    return shaderName == "effects/auto_sway" ||
           shaderNameHasSuffix(shaderName, "/effects/auto_sway");
}

bool isMotionEffectShaderName(const std::string& shaderName, const char* effectName) {
    if (shaderName == effectName) return true;
    std::string suffix = "/";
    suffix += effectName;
    return shaderNameHasSuffix(shaderName, suffix.c_str());
}

bool isPreciseBlurShaderName(const std::string& shaderName) {
    return shaderName == "effects/blur_precise_gaussian" ||
           shaderName == "workshop/2981960200/effects/blur_precise_gaussian" ||
           shaderNameHasSuffix(shaderName, "/effects/blur_precise_gaussian");
}

bool passComboEnabled(const ScenePass& pass, const char* comboName) {
    if (auto it = pass.overrideCombos.find(comboName); it != pass.overrideCombos.end()) {
        return it->second != 0;
    }
    if (auto it = pass.combos.find(comboName); it != pass.combos.end()) {
        return it->second != 0;
    }
    if (auto it = pass.comboDefaults.find(comboName); it != pass.comboDefaults.end()) {
        return it->second != 0;
    }
    return false;
}

int passComboValue(const ScenePass& pass, const char* comboName, int fallback) {
    if (auto it = pass.overrideCombos.find(comboName); it != pass.overrideCombos.end()) {
        return it->second;
    }
    if (auto it = pass.combos.find(comboName); it != pass.combos.end()) {
        return it->second;
    }
    if (auto it = pass.comboDefaults.find(comboName); it != pass.comboDefaults.end()) {
        return it->second;
    }
    return fallback;
}

bool passLikelyWritesNonReactiveShaderMotion(const ScenePass& pass, bool objectPerspective) {
    if (pass.type == PassType::Swap || pass.target.has_value() || pass.source.has_value()) return false;
    if (isMotionEffectShaderName(pass.shaderName, "effects/waterwaves")) {
        return passComboValue(pass, "PERSPECTIVE", objectPerspective ? 1 : 0) == 0;
    }
    if (isMotionEffectShaderName(pass.shaderName, "effects/waterflow")) {
        return true;
    }
    if (isMotionEffectShaderName(pass.shaderName, "effects/waterripple")) {
        return passComboValue(pass, "PERSPECTIVE", 0) == 0;
    }
    if (isMotionEffectShaderName(pass.shaderName, "effects/foliagesway")) {
        return passComboValue(pass, "MODE", 0) == 0;
    }
    if (isMotionEffectShaderName(pass.shaderName, "effects/scroll")) {
        return true;
    }
    if (isMotionEffectShaderName(pass.shaderName, "effects/shake")) {
        return passComboValue(pass, "AUDIOPROCESSING", 0) == 0;
    }
    if (isMotionEffectShaderName(pass.shaderName, "effects/iris")) {
        return true;
    }
    if (isAutoSwayShaderName(pass.shaderName)) {
        const int timeInterp = passComboValue(pass, "AUTO_TIMEOFFSET_INTERPOLATION", 0);
        return passComboValue(pass, "AA_VERSION", 2) == 2 &&
               passComboValue(pass, "NOISE", 0) == 0 &&
               passComboValue(pass, "DEBUG", 0) == 0 &&
               passComboValue(pass, "AUTO_TIMEOFFSET", 1) == 1 &&
               passComboValue(pass, "EXPONENT", 0) == 0 &&
               timeInterp >= 0 && timeInterp <= 5;
    }
    return false;
}

} // namespace SceneRuntime
