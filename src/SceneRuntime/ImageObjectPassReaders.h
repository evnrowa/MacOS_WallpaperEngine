#pragma once

// Small pure helpers for reading effect/material pass data, hoisted out of
// SceneRenderer::renderImageObjectImpl (they were capture-free `[]` lambdas, so behavior is
// unchanged — only the declaration form changed from a local lambda to a named function):
//   - passReferencesSceneTarget: does the pass read the full-frame scene RT (source/textures/binds)?
//   - readPassFloatConstant / readPassVec2Constant: read a constant by key from a pass, with
//     overrideConstants taking precedence over constants, falling back to a default.

#include <string>

#include <glm/glm.hpp>

#include "ScenePass.h"
#include "UserSettingAccessors.h"  // floatFromSetting / vec2FromSetting

namespace SceneRuntime {

inline bool passReferencesSceneTarget(const ScenePass& pass) {
    auto isSceneTargetName = [](const std::string& name) {
        return name == "_rt_FullFrameBuffer" ||
               name == "_rt_FullFrameBuffer_Copy";
    };
    if (pass.source.has_value() && isSceneTargetName(*pass.source)) {
        return true;
    }
    for (const auto& tb : pass.textures) {
        if (isSceneTargetName(tb.name)) return true;
    }
    for (const auto& [slot, name] : pass.binds) {
        (void)slot;
        if (isSceneTargetName(name)) return true;
    }
    return false;
}

inline float readPassFloatConstant(const ScenePass& pass, const char* key, float fallback) {
    if (auto it = pass.constants.find(key); it != pass.constants.end()) {
        if (auto v = floatFromSetting(it->second)) fallback = *v;
    }
    if (auto it = pass.overrideConstants.find(key); it != pass.overrideConstants.end()) {
        if (auto v = floatFromSetting(it->second)) fallback = *v;
    }
    return fallback;
}

inline glm::vec2 readPassVec2Constant(const ScenePass& pass, const char* key, glm::vec2 fallback) {
    if (auto it = pass.constants.find(key); it != pass.constants.end()) {
        if (auto v = vec2FromSetting(it->second)) fallback = *v;
        else if (auto f = floatFromSetting(it->second)) fallback = glm::vec2(*f);
    }
    if (auto it = pass.overrideConstants.find(key); it != pass.overrideConstants.end()) {
        if (auto v = vec2FromSetting(it->second)) fallback = *v;
        else if (auto f = floatFromSetting(it->second)) fallback = glm::vec2(*f);
    }
    return fallback;
}

// Keys into the per-object localized-effect-target alias map: the primary key binds an
// alias to a specific effect instance, the fallback key matches any instance ("*").
inline std::string localEffectAliasKey(const ScenePass& pass, const std::string& targetName) {
    return targetName + "#effect=" + std::to_string(pass.effectInstanceId.value_or(-1));
}

inline std::string localEffectAliasFallbackKey(const std::string& targetName) {
    return targetName + "#effect=*";
}

}  // namespace SceneRuntime
