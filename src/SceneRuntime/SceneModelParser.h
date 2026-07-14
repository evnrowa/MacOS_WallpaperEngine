#pragma once

// Parse a Wallpaper Engine model file into ModelInfo: the referenced material plus the layer flags
// (fullscreen / solidlayer / autosize / nopadding / passthrough / projectlayer), the crop offset,
// and an optional puppet reference. Pure load-time parser; pulled out of SceneLoader.cpp as part of
// the SceneLoading parser split. NB: the project JSON type is WallpaperEngine::Data::JSON::JSON
// (aliased to JSON below since this header is in namespace SceneRuntime and lacks SceneLoader.cpp's
// using directives).
// 来源：src/WallpaperEngine/Data/Parsers/ModelParser.cpp::parse

#include <string>

#include <glm/glm.hpp>

#include "WallpaperEngine/Assets/AssetLocator.h"
#include "WallpaperEngine/Data/JSON.h"
#include "SceneFieldParsers.h"  // parseVec2Flexible

namespace SceneRuntime {

using JSON = WallpaperEngine::Data::JSON::JSON;

// ---- helpers: model parsing (material + flags) ----
// 来源：src/WallpaperEngine/Data/Parsers/ModelParser.cpp::parse
struct ModelInfo {
    std::string material;
    bool fullscreen = false;
    bool solidLayer = false;
    bool autosize = false;
    bool nopadding = false;
    bool passthrough = false;
    bool projectLayer = false;
    glm::vec2 cropOffset = glm::vec2(0.0f);
    std::string puppet;
};

inline ModelInfo loadModelInfo(const std::string& modelFilename, WallpaperEngine::Assets::AssetLocator& assets) {
    const auto modelJson = JSON::parse(assets.readString(modelFilename));
    ModelInfo info;
    info.material = modelJson.require<std::string>("material", "Model must have a material");
    info.fullscreen = modelJson.optional("fullscreen", false);
    info.solidLayer = modelJson.optional("solidlayer", false);
    info.autosize = modelJson.optional("autosize", false);
    info.nopadding = modelJson.optional("nopadding", false);
    info.passthrough = modelJson.optional("passthrough", false);
    info.projectLayer = modelJson.optional("projectlayer", false);
    info.cropOffset = parseVec2Flexible(modelJson, "cropoffset", glm::vec2(0.0f));
    info.puppet = modelJson.optional("puppet", std::string(""));
    return info;
}

}  // namespace SceneRuntime
