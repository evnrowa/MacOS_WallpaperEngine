#pragma once

// Parse individual scene-object fields from project JSON: alignment mode, light type, and a
// "flexible" float (number | numeric string | {value:...}). Pure; pulled out of SceneLoader.cpp
// as part of the SceneLoading parser split. NB: the project JSON type is
// WallpaperEngine::Data::JSON::JSON (qualified here since this header is in namespace SceneRuntime
// and lacks SceneLoader.cpp's using directives).

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "WallpaperEngine/Data/JSON.h"
#include "SceneObject.h"
#include "SceneLight.h"
#include "SceneParticleObject.h"

namespace SceneRuntime {

inline SceneObject::Alignment parseAlignmentMode(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return (char)std::tolower(c);
    });
    if (value == "top") return SceneObject::Alignment::Top;
    if (value == "topright") return SceneObject::Alignment::TopRight;
    if (value == "right") return SceneObject::Alignment::Right;
    if (value == "bottomright") return SceneObject::Alignment::BottomRight;
    if (value == "bottom") return SceneObject::Alignment::Bottom;
    if (value == "bottomleft") return SceneObject::Alignment::BottomLeft;
    if (value == "left") return SceneObject::Alignment::Left;
    if (value == "topleft") return SceneObject::Alignment::TopLeft;
    return SceneObject::Alignment::Center;
}

inline SceneLight::Type parseLightType(const WallpaperEngine::Data::JSON::JSON& objJson) {
    const auto lightIt = objJson.find("light");
    const std::string type = (lightIt != objJson.end() && lightIt->is_string())
                                 ? lightIt->get<std::string>()
                                 : std::string("lpoint");
    if (type == "lspot") return SceneLight::Type::Spot;
    if (type == "ltube") return SceneLight::Type::Tube;
    if (type == "ldirectional") return SceneLight::Type::Directional;
    return SceneLight::Type::Point;
}

inline float parseFloatFlexible(const WallpaperEngine::Data::JSON::JSON& parent, const char* key, float def) {
    const auto it = parent.find(key);
    if (it == parent.end()) return def;
    if (it->is_number()) return it->get<float>();
    if (it->is_string()) {
        float v = def;
        if (std::sscanf(it->get<std::string>().c_str(), "%f", &v) == 1) return v;
    }
    if (it->is_object()) {
        const auto vit = it->find("value");
        if (vit != it->end()) {
            if (vit->is_number()) return vit->get<float>();
            if (vit->is_string()) {
                float v = def;
                if (std::sscanf(vit->get<std::string>().c_str(), "%f", &v) == 1) return v;
            }
        }
    }
    return def;
}

inline SceneParticleObject::RendererOrientation parseParticleRendererOrientationValue(
    const WallpaperEngine::Data::JSON::JSON& value,
    SceneParticleObject::RendererOrientation def) {
    using Orientation = SceneParticleObject::RendererOrientation;

    if (value.is_number_integer() || value.is_number_unsigned()) {
        return static_cast<Orientation>(value.get<int>());
    }
    if (value.is_string()) {
        std::string name = value.get<std::string>();
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
            return (char)std::tolower(c);
        });
        if (name == "screen") return Orientation::Screen;
        if (name == "upright") return Orientation::Upright;
        if (name == "fixed") return Orientation::Fixed;
        return def;
    }
    if (value.is_object()) {
        const auto valueIt = value.find("value");
        if (valueIt != value.end()) {
            return parseParticleRendererOrientationValue(*valueIt, def);
        }
    }
    return def;
}

inline SceneParticleObject::RendererOrientation parseParticleRendererOrientation(
    const WallpaperEngine::Data::JSON::JSON& parent,
    const char* key,
    SceneParticleObject::RendererOrientation def) {
    const auto it = parent.find(key);
    return it == parent.end() ? def : parseParticleRendererOrientationValue(*it, def);
}

inline std::optional<bool> parseBoolFlexibleOptional(const WallpaperEngine::Data::JSON::JSON& parent, const char* key) {
    const auto it = parent.find(key);
    if (it == parent.end()) return std::nullopt;

    if (it->is_boolean()) return it->get<bool>();
    if (it->is_number()) return it->get<float>() != 0.0f;
    if (it->is_string()) {
        const std::string s = it->get<std::string>();
        if (s == "1" || s == "true" || s == "True" || s == "TRUE") return true;
        if (s == "0" || s == "false" || s == "False" || s == "FALSE") return false;
    }
    if (it->is_object()) {
        const auto vit = it->find("value");
        if (vit != it->end()) {
            if (vit->is_boolean()) return vit->get<bool>();
            if (vit->is_number()) return vit->get<float>() != 0.0f;
            if (vit->is_string()) {
                const std::string s = vit->get<std::string>();
                if (s == "1" || s == "true" || s == "True" || s == "TRUE") return true;
                if (s == "0" || s == "false" || s == "False" || s == "FALSE") return false;
            }
        }
    }

    return std::nullopt;
}

// "Flexible" vec2 parsing: accepts "x y" / "x,y" strings, a bare number (broadcast to both
// components), a 2+ element array, or an object with a nested "value". Used for cropoffset,
// parallaxDepth, and size fields.
inline glm::vec2 parseVec2String(const std::string& s, const glm::vec2& def) {
    float x = def.x, y = def.y;
    if (std::sscanf(s.c_str(), "%f %f", &x, &y) == 2) {
        return glm::vec2(x, y);
    }
    if (std::sscanf(s.c_str(), "%f,%f", &x, &y) == 2) {
        return glm::vec2(x, y);
    }
    return def;
}

inline glm::vec2 parseVec2FlexibleValue(const WallpaperEngine::Data::JSON::JSON& value, const glm::vec2& def) {
    if (value.is_string()) {
        return parseVec2String(value.get<std::string>(), def);
    }
    if (value.is_number()) {
        const float f = value.get<float>();
        return glm::vec2(f, f);
    }
    if (value.is_array() && value.size() >= 2) {
        return glm::vec2(value[0].get<float>(), value[1].get<float>());
    }
    if (value.is_object()) {
        if (const auto vit = value.find("value"); vit != value.end()) {
            return parseVec2FlexibleValue(*vit, def);
        }
    }
    return def;
}

inline glm::vec2 parseVec2Flexible(const WallpaperEngine::Data::JSON::JSON& parent, const char* key, const glm::vec2& def) {
    const auto it = parent.find(key);
    if (it == parent.end()) return def;
    return parseVec2FlexibleValue(*it, def);
}

// "Flexible" vec3 parsing: "x y z" / "x,y,z" strings, a bare number (broadcast), or a 3+ element
// array. parseVec3Flexible reads a named child of `parent`; parseSettingVec3Value resolves a
// setting that may wrap its data in a nested "value" (returning nullopt when absent).
inline glm::vec3 parseVec3String(const std::string& s, const glm::vec3& def) {
    float x = def.x, y = def.y, z = def.z;
    // Accept both space and comma separated.
    if (std::sscanf(s.c_str(), "%f %f %f", &x, &y, &z) == 3) {
        return glm::vec3(x, y, z);
    }
    if (std::sscanf(s.c_str(), "%f,%f,%f", &x, &y, &z) == 3) {
        return glm::vec3(x, y, z);
    }
    return def;
}

inline glm::vec3 parseVec3Flexible(const WallpaperEngine::Data::JSON::JSON& parent, const char* key, const glm::vec3& def) {
    const auto it = parent.find(key);
    if (it == parent.end()) return def;
    if (it->is_string()) {
        return parseVec3String(it->get<std::string>(), def);
    }
    if (it->is_number()) {
        const float f = it->get<float>();
        return glm::vec3(f, f, f);
    }
    if (it->is_array() && it->size() >= 3) {
        return glm::vec3((*it)[0].get<float>(), (*it)[1].get<float>(), (*it)[2].get<float>());
    }
    return def;
}

inline std::optional<glm::vec3> parseSettingVec3Value(const WallpaperEngine::Data::JSON::JSON& setting, const glm::vec3& def) {
    const WallpaperEngine::Data::JSON::JSON* value = &setting;
    if (setting.is_object()) {
        const auto valueIt = setting.find("value");
        if (valueIt == setting.end()) return std::nullopt;
        value = &(*valueIt);
    }

    if (value->is_string()) {
        return parseVec3String(value->get<std::string>(), def);
    }
    if (value->is_number()) {
        const float f = value->get<float>();
        return glm::vec3(f, f, f);
    }
    if (value->is_array() && value->size() >= 3) {
        return glm::vec3((*value)[0].get<float>(), (*value)[1].get<float>(), (*value)[2].get<float>());
    }
    return std::nullopt;
}

// Parse an object's "dependencies" array (sceneIndex ints of objects that must render first).
inline std::vector<int> parseDependencies(const WallpaperEngine::Data::JSON::JSON& parent) {
    const auto it = parent.find("dependencies");
    if (it == parent.end() || !it->is_array()) return {};
    std::vector<int> out;
    for (const auto& cur : *it) {
        if (cur.is_number_integer()) out.push_back(cur.get<int>());
        else if (cur.is_number()) out.push_back(static_cast<int>(cur.get<double>()));
    }
    return out;
}

}  // namespace SceneRuntime
