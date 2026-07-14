#pragma once

// Pure UserSetting -> optional<scalar/vector/bool> accessors. Metal-free and dependency-light
// so plain .cpp translation units (TransformResolver, SceneLoader, ...) can share one
// definition. Split out of SettingEvalHelpers.h, which keeps the render-side eval helpers
// (evalObjectAlpha / evalAnimated* / writeMaskForAlphaWriting) that need SceneObject + Metal.

#include <optional>

#include <glm/glm.hpp>

#include "WallpaperEngine/Data/Model/UserSetting.h"
#include "WallpaperEngine/Data/Model/DynamicValue.h"

namespace SceneRuntime {

inline std::optional<float> floatFromSetting(const WallpaperEngine::Data::Model::UserSettingUniquePtr& s) {
    if (!s || !s->value) return std::nullopt;
    return s->value->getFloat();
}

inline std::optional<glm::vec2> vec2FromSetting(const WallpaperEngine::Data::Model::UserSettingUniquePtr& s) {
    if (!s || !s->value) return std::nullopt;
    return s->value->getVec2();
}

inline std::optional<glm::vec3> vec3FromSetting(const WallpaperEngine::Data::Model::UserSettingUniquePtr& s) {
    if (!s || !s->value) return std::nullopt;
    return s->value->getVec3();
}

inline std::optional<glm::vec4> vec4FromSetting(const WallpaperEngine::Data::Model::UserSettingUniquePtr& s) {
    if (!s || !s->value) return std::nullopt;
    using WallpaperEngine::Data::Model::DynamicValue;
    const auto t = s->value->getType();
    switch (t) {
        case DynamicValue::UnderlyingType::Vec3: {
            const auto v3 = s->value->getVec3();
            return glm::vec4(v3.x, v3.y, v3.z, 1.0f);
        }
        case DynamicValue::UnderlyingType::IVec3: {
            const auto v3 = s->value->getIVec3();
            return glm::vec4((float)v3.x, (float)v3.y, (float)v3.z, 1.0f);
        }
        case DynamicValue::UnderlyingType::IVec4: {
            const auto v4 = s->value->getIVec4();
            return glm::vec4((float)v4.x, (float)v4.y, (float)v4.z, (float)v4.w);
        }
        default:
            break;
    }
    return s->value->getVec4();
}

inline std::optional<bool> boolFromSetting(const WallpaperEngine::Data::Model::UserSettingUniquePtr& s) {
    if (!s || !s->value) return std::nullopt;
    return s->value->getBool();
}

inline float floatOrDefault(const WallpaperEngine::Data::Model::UserSettingUniquePtr& s, float def) {
    if (!s || !s->value) return def;
    return s->value->getFloat();
}

inline glm::vec3 vec3OrDefault(const WallpaperEngine::Data::Model::UserSettingUniquePtr& s, const glm::vec3& def) {
    if (!s || !s->value) return def;
    return s->value->getVec3();
}

// Normalize an authored constant color setting from 0-255 to 0-1 in place (only for raw Vec3
// constants without a bound property; property-driven values are normalized elsewhere).
inline void normalizeColorSettingIfNeeded(WallpaperEngine::Data::Model::UserSettingUniquePtr& s) {
    using WallpaperEngine::Data::Model::DynamicValue;
    if (!s || !s->value) return;
    if (s->property != nullptr) return;
    if (s->value->getType() != DynamicValue::UnderlyingType::Vec3) return;
    const glm::vec3 v = s->value->getVec3();
    if (v.x > 1.0f || v.y > 1.0f || v.z > 1.0f) {
        s->value->update(v / 255.0f);
    }
}

}  // namespace SceneRuntime
