#pragma once

// Read text-layer script properties (string / bool / int) off a SceneObject's
// textScriptProperties map, with fallbacks. Pure; pulled out of SceneRendererImageObject.mm.

#include <string>

#include "SceneObject.h"

namespace SceneRuntime {

inline std::string textPropString(const SceneObject& obj,
                                  const std::string& name,
                                  const std::string& fallback = std::string()) {
    const auto it = obj.textScriptProperties.find(name);
    return it != obj.textScriptProperties.end() ? it->second : fallback;
}

inline bool textPropBool(const SceneObject& obj, const std::string& name, bool fallback) {
    const std::string v = textPropString(obj, name);
    if (v.empty()) return fallback;
    return v == "1" || v == "true" || v == "True" || v == "TRUE";
}

inline int textPropInt(const SceneObject& obj, const std::string& name, int fallback) {
    const std::string v = textPropString(obj, name);
    if (v.empty()) return fallback;
    try {
        return std::stoi(v);
    } catch (...) {
        return fallback;
    }
}

}  // namespace SceneRuntime
