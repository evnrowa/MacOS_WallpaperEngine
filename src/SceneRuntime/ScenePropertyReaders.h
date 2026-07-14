#pragma once

// Read scalar values out of project JSON settings and user-property maps: "flexible" float/text
// scalars, DynamicValue -> float/bool coercion, and the project/script property lookups that follow
// a setting's {user:...} indirection into the Properties map. Pure; pulled out of SceneLoader.cpp as
// part of the SceneLoading parser split. NB: this header is in namespace SceneRuntime and lacks
// SceneLoader.cpp's `using namespace WallpaperEngine::Data::Model;` + JSON alias, so the JSON /
// Properties / DynamicValue names are introduced via using-declarations below.

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <map>
#include <optional>
#include <string>

#include "WallpaperEngine/Data/JSON.h"
#include "WallpaperEngine/Data/Model/DynamicValue.h"
#include "WallpaperEngine/Data/Model/Types.h"
#include "SceneValueStringify.h"  // dynamicValueToString / jsonScalarToString

namespace SceneRuntime {

using JSON = WallpaperEngine::Data::JSON::JSON;
using WallpaperEngine::Data::Model::DynamicValue;
using WallpaperEngine::Data::Model::Properties;

inline std::optional<float> parseFloatLike(const JSON& value) {
    if (value.is_number()) {
        return value.get<float>();
    }
    if (value.is_string()) {
        float parsed = 0.0f;
        if (std::sscanf(value.get<std::string>().c_str(), "%f", &parsed) == 1) {
            return parsed;
        }
    }
    return std::nullopt;
}

inline std::string parseTextLike(const JSON& value, const Properties& properties) {
    if (value.is_object()) {
        if (const auto userIt = value.find("user");
            userIt != value.end() && userIt->is_string()) {
            if (const auto propIt = properties.find(userIt->get<std::string>());
                propIt != properties.end() && propIt->second) {
                const std::string propValue = dynamicValueToString(*propIt->second);
                if (!propValue.empty()) return propValue;
            }
        }
        if (const auto valueIt = value.find("value"); valueIt != value.end()) {
            return parseTextLike(*valueIt, properties);
        }
        return std::string();
    }
    return jsonScalarToString(value);
}

inline std::map<std::string, std::string> parseTextScriptProperties(const JSON& value,
                                                                    const Properties& properties) {
    std::map<std::string, std::string> result;
    if (!value.is_object()) return result;
    const auto propsIt = value.find("scriptproperties");
    if (propsIt == value.end() || !propsIt->is_object()) return result;
    for (const auto& item : propsIt->items()) {
        result[item.key()] = parseTextLike(item.value(), properties);
    }
    return result;
}

inline std::optional<float> floatFromDynamicValue(const DynamicValue& value) {
    switch (value.getType()) {
        case DynamicValue::Float: return value.getFloat();
        case DynamicValue::Int: return static_cast<float>(value.getInt());
        case DynamicValue::Boolean: return value.getBool() ? 1.0f : 0.0f;
        case DynamicValue::Vec2: return value.getVec2().x;
        case DynamicValue::Vec3: return value.getVec3().x;
        case DynamicValue::Vec4: return value.getVec4().x;
        case DynamicValue::IVec2: return static_cast<float>(value.getIVec2().x);
        case DynamicValue::IVec3: return static_cast<float>(value.getIVec3().x);
        case DynamicValue::IVec4: return static_cast<float>(value.getIVec4().x);
        default: break;
    }
    return std::nullopt;
}

inline std::optional<float> readScriptPropertyFloat(const JSON& value, const Properties& properties) {
    if (value.is_object()) {
        if (const auto userIt = value.find("user");
            userIt != value.end() && userIt->is_string()) {
            if (const auto propIt = properties.find(userIt->get<std::string>());
                propIt != properties.end() && propIt->second) {
                if (auto parsed = floatFromDynamicValue(*propIt->second)) {
                    return parsed;
                }
            }
        }
        if (const auto valueIt = value.find("value");
            valueIt != value.end()) {
            return readScriptPropertyFloat(*valueIt, properties);
        }
        return std::nullopt;
    }
    return parseFloatLike(value);
}

inline std::optional<bool> boolFromDynamicValue(const DynamicValue& value) {
    switch (value.getType()) {
        case DynamicValue::Boolean: return value.getBool();
        case DynamicValue::Int: return value.getInt() != 0;
        case DynamicValue::Float: return value.getFloat() != 0.0f;
        case DynamicValue::String: {
            std::string s = value.getString();
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
                return (char)std::tolower(c);
            });
            if (s == "1" || s == "true") return true;
            if (s == "0" || s == "false") return false;
            break;
        }
        default: break;
    }
    return std::nullopt;
}

inline std::optional<bool> readProjectPropertyBool(const Properties& properties,
                                                   const std::string& name) {
    if (const auto propIt = properties.find(name);
        propIt != properties.end() && propIt->second) {
        return boolFromDynamicValue(*propIt->second);
    }
    return std::nullopt;
}

inline std::optional<float> readProjectPropertyFloat(const Properties& properties,
                                                     const std::string& name) {
    if (const auto propIt = properties.find(name);
        propIt != properties.end() && propIt->second) {
        return floatFromDynamicValue(*propIt->second);
    }
    return std::nullopt;
}

inline std::optional<float> readScriptInitialProgress(const JSON& value) {
    if (!value.is_object()) return std::nullopt;
    const auto propsIt = value.find("scriptproperties");
    if (propsIt == value.end() || !propsIt->is_object()) return std::nullopt;

    // Common WE scripting pattern:
    //   ani.play();
    //   ani.setFrame(ani.frameCount * scriptProperties.percentage)
    // Exported projects store that slider under visible.scriptproperties.
    if (const auto pctIt = propsIt->find("percentage");
        pctIt != propsIt->end()) {
        if (auto progress = parseFloatLike(*pctIt)) {
            return std::clamp(*progress, 0.0f, 1.0f);
        }
    }
    return std::nullopt;
}

inline std::optional<bool> readScriptPropertyBool(const JSON& value, const Properties& properties) {
    if (value.is_object()) {
        if (const auto userIt = value.find("user");
            userIt != value.end() && userIt->is_string()) {
            if (auto parsed = readProjectPropertyBool(properties, userIt->get<std::string>())) {
                return parsed;
            }
        }
        if (const auto valueIt = value.find("value");
            valueIt != value.end()) {
            return readScriptPropertyBool(*valueIt, properties);
        }
        return std::nullopt;
    }
    if (value.is_boolean()) return value.get<bool>();
    if (value.is_number()) return value.get<float>() != 0.0f;
    if (value.is_string()) {
        std::string s = value.get<std::string>();
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
            return (char)std::tolower(c);
        });
        if (s == "1" || s == "true") return true;
        if (s == "0" || s == "false") return false;
    }
    return std::nullopt;
}

}  // namespace SceneRuntime
