#pragma once

// Stringify DynamicValue / JSON scalar values for text-layer / property formatting. Pure;
// pulled out of SceneLoader.cpp. Types qualified (header is in namespace SceneRuntime and lacks
// SceneLoader.cpp's using directives).

#include <string>

#include <glm/glm.hpp>

#include "WallpaperEngine/Data/Model/DynamicValue.h"
#include "WallpaperEngine/Data/JSON.h"

namespace SceneRuntime {

inline std::string dynamicValueToString(const WallpaperEngine::Data::Model::DynamicValue& value) {
    using WallpaperEngine::Data::Model::DynamicValue;
    switch (value.getType()) {
        case DynamicValue::String: return value.getString();
        case DynamicValue::Boolean: return value.getBool() ? "true" : "false";
        case DynamicValue::Int: return std::to_string(value.getInt());
        case DynamicValue::Float: return std::to_string(value.getFloat());
        case DynamicValue::Vec2: {
            const glm::vec2 v = value.getVec2();
            return std::to_string(v.x) + " " + std::to_string(v.y);
        }
        case DynamicValue::Vec3: {
            const glm::vec3 v = value.getVec3();
            return std::to_string(v.x) + " " + std::to_string(v.y) + " " + std::to_string(v.z);
        }
        case DynamicValue::Vec4: {
            const glm::vec4 v = value.getVec4();
            return std::to_string(v.x) + " " + std::to_string(v.y) + " " + std::to_string(v.z) + " " + std::to_string(v.w);
        }
        case DynamicValue::IVec2: {
            const glm::ivec2 v = value.getIVec2();
            return std::to_string(v.x) + " " + std::to_string(v.y);
        }
        case DynamicValue::IVec3: {
            const glm::ivec3 v = value.getIVec3();
            return std::to_string(v.x) + " " + std::to_string(v.y) + " " + std::to_string(v.z);
        }
        case DynamicValue::IVec4: {
            const glm::ivec4 v = value.getIVec4();
            return std::to_string(v.x) + " " + std::to_string(v.y) + " " + std::to_string(v.z) + " " + std::to_string(v.w);
        }
        case DynamicValue::Null:
        default:
            return std::string();
    }
}

inline std::string jsonScalarToString(const WallpaperEngine::Data::JSON::JSON& value) {
    if (value.is_string()) return value.get<std::string>();
    if (value.is_boolean()) return value.get<bool>() ? "true" : "false";
    if (value.is_number_integer()) return std::to_string(value.get<int>());
    if (value.is_number_float()) return std::to_string(value.get<float>());
    return std::string();
}

}  // namespace SceneRuntime
