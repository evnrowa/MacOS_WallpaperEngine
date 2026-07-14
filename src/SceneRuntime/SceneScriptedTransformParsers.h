#pragma once

// Recognize and evaluate the two WE "scripted transform" idioms at load time so we can bake a static
// origin/position instead of running the JS: (1) thisObject.origin = newVec3(scriptProperties.x/y …)
// absolute/relative origin offsets (with the g_offset_components / g_yoffset component pattern), and
// (2) value.{x,y} = scriptProperties.{x,y} * engine.canvasSize.{x,y} canvas-relative positioning.
// Pure source-pattern matching + property lookups; pulled out of SceneLoader.cpp as part of the
// SceneLoading parser split. NB: this header is in namespace SceneRuntime and lacks SceneLoader.cpp's
// `using namespace WallpaperEngine::Data::Model;` + JSON alias, so JSON / Properties are declared below.

#include <cctype>
#include <cmath>
#include <optional>
#include <string>

#include <glm/glm.hpp>

#include "WallpaperEngine/Data/JSON.h"
#include "WallpaperEngine/Data/Model/Types.h"
#include "SceneFieldParsers.h"       // parseSettingVec3Value
#include "ScenePropertyReaders.h"    // readScriptPropertyFloat / readProjectPropertyBool / readProjectPropertyFloat

namespace SceneRuntime {

using JSON = WallpaperEngine::Data::JSON::JSON;
using WallpaperEngine::Data::Model::Properties;

inline std::string compactScriptForPatternMatch(const std::string& script) {
    std::string out;
    out.reserve(script.size());
    for (char c : script) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            out.push_back(c);
        }
    }
    return out;
}

inline std::optional<glm::vec3> evaluateScriptedOriginProperties(const JSON& setting,
                                                                 const Properties& properties,
                                                                 const glm::vec3& def) {
    if (!setting.is_object()) return std::nullopt;
    const auto scriptIt = setting.find("script");
    if (scriptIt == setting.end() || !scriptIt->is_string()) return std::nullopt;

    const std::string compact = compactScriptForPatternMatch(scriptIt->get<std::string>());
    if (compact.find("thisObject.origin=") == std::string::npos ||
        compact.find("newVec3(") == std::string::npos ||
        compact.find("scriptProperties.x") == std::string::npos ||
        compact.find("scriptProperties.y") == std::string::npos) {
        return std::nullopt;
    }

    const auto propsIt = setting.find("scriptproperties");
    if (propsIt == setting.end() || !propsIt->is_object()) return std::nullopt;
    const auto xIt = propsIt->find("x");
    const auto yIt = propsIt->find("y");
    if (xIt == propsIt->end() || yIt == propsIt->end()) return std::nullopt;

    const auto xValue = readScriptPropertyFloat(*xIt, properties);
    const auto yValue = readScriptPropertyFloat(*yIt, properties);
    if (!xValue || !yValue || !std::isfinite(*xValue) || !std::isfinite(*yValue)) {
        return std::nullopt;
    }

    glm::vec3 out = parseSettingVec3Value(setting, def).value_or(def);
    const bool relativeOrigin =
        compact.find("origPos.x+scriptProperties.x") != std::string::npos &&
        compact.find("origPos.y+scriptProperties.y") != std::string::npos;
    const bool absoluteOrigin =
        compact.find("newVec3(scriptProperties.x,scriptProperties.y") != std::string::npos;

    if (relativeOrigin) {
        out.x += *xValue;
        out.y += *yValue;
        return out;
    }

    if (!absoluteOrigin) return std::nullopt;

    out.x = *xValue;
    out.y = *yValue;

    // Common component-offset pattern:
    //   scriptProperties.y + (engine.userProperties.g_offset_components ? 0
    //                       : engine.userProperties.g_yoffset)
    if (compact.find("engine.userProperties.g_offset_components?0:engine.userProperties.g_yoffset")
        != std::string::npos) {
        const bool offsetComponents =
            readProjectPropertyBool(properties, "g_offset_components").value_or(false);
        if (!offsetComponents) {
            out.y += readProjectPropertyFloat(properties, "g_yoffset").value_or(0.0f);
        }
    }

    return out;
}

inline bool isCanvasPositionScript(const JSON& setting) {
    if (!setting.is_object()) return false;
    const auto scriptIt = setting.find("script");
    if (scriptIt == setting.end() || !scriptIt->is_string()) return false;
    const std::string script = scriptIt->get<std::string>();
    return script.find("value.x") != std::string::npos &&
           script.find("value.y") != std::string::npos &&
           script.find("scriptProperties.x") != std::string::npos &&
           script.find("scriptProperties.y") != std::string::npos &&
           script.find("engine.canvasSize.x") != std::string::npos &&
           script.find("engine.canvasSize.y") != std::string::npos;
}

inline std::optional<glm::vec3> evaluateCanvasPositionScript(const JSON& setting,
                                                             const Properties& properties,
                                                             const glm::vec2& canvasSize,
                                                             const glm::vec3& def) {
    if (!isCanvasPositionScript(setting)) return std::nullopt;

    const auto propsIt = setting.find("scriptproperties");
    if (propsIt == setting.end() || !propsIt->is_object()) return std::nullopt;
    const auto xIt = propsIt->find("x");
    const auto yIt = propsIt->find("y");
    if (xIt == propsIt->end() || yIt == propsIt->end()) return std::nullopt;

    const auto xValue = readScriptPropertyFloat(*xIt, properties);
    const auto yValue = readScriptPropertyFloat(*yIt, properties);
    if (!xValue || !yValue || !std::isfinite(*xValue) || !std::isfinite(*yValue)) {
        return std::nullopt;
    }

    glm::vec3 out = parseSettingVec3Value(setting, def).value_or(def);
    out.x = *xValue * canvasSize.x;
    out.y = *yValue * canvasSize.y;
    return out;
}

}  // namespace SceneRuntime
