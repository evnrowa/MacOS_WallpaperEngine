#pragma once

#include <string>
#include <vector>

#include "WallpaperEngine/Data/Model/UserSetting.h"

namespace SceneRuntime {

struct SceneLight {
    enum class Type {
        Point = 0,
        Spot,
        Tube,
        Directional,
    };

    int id = -1;
    int sceneIndex = -1;
    int parentId = -1;
    int controlPoint = -1;

    std::string name;
    std::vector<int> dependencies;

    WallpaperEngine::Data::Model::UserSettingUniquePtr origin;
    WallpaperEngine::Data::Model::UserSettingUniquePtr scale;
    WallpaperEngine::Data::Model::UserSettingUniquePtr angles;
    WallpaperEngine::Data::Model::UserSettingUniquePtr visible;

    WallpaperEngine::Data::Model::UserSettingUniquePtr color;
    WallpaperEngine::Data::Model::UserSettingUniquePtr intensity;
    WallpaperEngine::Data::Model::UserSettingUniquePtr radius;
    WallpaperEngine::Data::Model::UserSettingUniquePtr exponent;
    WallpaperEngine::Data::Model::UserSettingUniquePtr innerCone;
    WallpaperEngine::Data::Model::UserSettingUniquePtr outerCone;
    WallpaperEngine::Data::Model::UserSettingUniquePtr density;
    WallpaperEngine::Data::Model::UserSettingUniquePtr volumetricsExponent;
    WallpaperEngine::Data::Model::UserSettingUniquePtr cascadeDistance0;
    WallpaperEngine::Data::Model::UserSettingUniquePtr cascadeDistance1;
    WallpaperEngine::Data::Model::UserSettingUniquePtr cascadeDistance2;
    WallpaperEngine::Data::Model::UserSettingUniquePtr lightSourceSize;

    Type type = Type::Point;
    bool castShadow = false;
    bool useCookie = false;
    bool castVolumetrics = false;
};

} // namespace SceneRuntime
