#pragma once

// Parse a project's general.properties into the Properties map (PropertyParser per entry) and apply
// SCENE_PROPERTY_<name> / SCENE_USER_PROPERTY_<name> env-var overrides on top (headless property
// forcing). Pulled out of SceneLoader.cpp as part of the SceneLoading parser split. NB: this header is
// in namespace SceneRuntime and lacks SceneLoader.cpp's using directives, so JSON / Properties /
// PropertyParser are introduced via the declarations below.
// 来源：src/WallpaperEngine/Data/Parsers/ProjectParser.cpp::parseProperties

#include <cstdlib>
#include <exception>
#include <string>

#include "WallpaperEngine/Data/JSON.h"
#include "WallpaperEngine/Data/Model/Types.h"
#include "WallpaperEngine/Data/Parsers/PropertyParser.h"
#include "WallpaperEngine/Logging/Log.h"

namespace SceneRuntime {

using JSON = WallpaperEngine::Data::JSON::JSON;
using WallpaperEngine::Data::Model::Properties;
using WallpaperEngine::Data::Parsers::PropertyParser;

inline Properties parseProjectProperties(const JSON& projectJson) {
    const auto general = projectJson.optional("general");
    if (!general.has_value()) return {};

    const auto propertiesJson = general->optional("properties");
    if (!propertiesJson.has_value()) return {};

    Properties out;
    for (const auto& cur : propertiesJson->items()) {
        const auto property = PropertyParser::parse(cur.value(), cur.key());
        if (property == nullptr) continue;
        out.emplace(cur.key(), property);
    }

    return out;
}

inline void applyProjectPropertyEnvOverrides(Properties& properties) {
    for (const auto& [name, property] : properties) {
        if (!property) continue;
        const std::string envName = "SCENE_PROPERTY_" + name;
        const char* value = std::getenv(envName.c_str());
        if (!value) {
            const std::string altEnvName = "SCENE_USER_PROPERTY_" + name;
            value = std::getenv(altEnvName.c_str());
        }
        if (!value) continue;
        try {
            property->update(std::string(value));
        } catch (const std::exception& e) {
            sLog.error("Failed to apply ", envName, "=", value, ": ", e.what());
        } catch (...) {
            sLog.error("Failed to apply ", envName, "=", value);
        }
    }
}

}  // namespace SceneRuntime
