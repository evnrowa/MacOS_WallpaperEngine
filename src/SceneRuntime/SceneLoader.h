#pragma once

#include <string>

#include "SceneRuntime.h"
#include "WallpaperEngine/Assets/AssetLocator.h"

namespace SceneRuntime {

// SceneLoader：新的数据层加载器。
// 行为来源对齐：ProjectParser -> WallpaperParser::parseScene -> ObjectParser::parseImage
SceneRuntime loadScene(const std::string& projectJsonPath, WallpaperEngine::Assets::AssetLocator& assets);

} // namespace SceneRuntime
