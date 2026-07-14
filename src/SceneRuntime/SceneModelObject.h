#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "ScenePass.h"
#include "WallpaperEngine/Data/Model/UserSetting.h"

namespace SceneRuntime {

struct SceneModelVertex {
    float px = 0.0f;
    float py = 0.0f;
    float pz = 0.0f;
    float nx = 0.0f;
    float ny = 0.0f;
    float nz = 1.0f;
    float tx = 1.0f;
    float ty = 0.0f;
    float tz = 0.0f;
    float tw = 1.0f;
    float u = 0.0f;
    float v = 0.0f;
};

struct SceneModelMesh {
    std::vector<SceneModelVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<std::string> materialFiles;
    glm::vec3 boundsMin = glm::vec3(0.0f);
    glm::vec3 boundsMax = glm::vec3(0.0f);
    bool valid = false;
};

struct SceneModelObject {
    int id = -1;
    int sceneIndex = -1;
    std::string name;
    std::vector<int> dependencies;
    int parentId = -1;
    std::string attachment;

    std::string modelFile;
    std::string materialFile;
    std::vector<ScenePass> materialPasses;
    // Wallpaper Engine treats an omitted model castshadow field as enabled.
    // The light itself still has to opt into shadow rendering.
    bool castShadow = true;

    WallpaperEngine::Data::Model::UserSettingUniquePtr origin;
    WallpaperEngine::Data::Model::UserSettingUniquePtr scale;
    WallpaperEngine::Data::Model::UserSettingUniquePtr angles;
    WallpaperEngine::Data::Model::UserSettingUniquePtr visible;
    WallpaperEngine::Data::Model::UserSettingUniquePtr alpha;
    WallpaperEngine::Data::Model::UserSettingUniquePtr color;
};

} // namespace SceneRuntime
