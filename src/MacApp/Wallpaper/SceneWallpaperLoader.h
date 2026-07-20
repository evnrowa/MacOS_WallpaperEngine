#pragma once

#import <Foundation/Foundation.h>

#include <filesystem>
#include <memory>
#include <optional>

#include "SceneRuntime/SceneRuntime.h"
#include "WallpaperEngine/Assets/AssetLocator.h"

namespace MacApp::Wallpaper {

enum class WallpaperLoadKind {
    Scene,
    Video,
    Web,
};

struct WallpaperLoadResult {
    WallpaperLoadKind kind = WallpaperLoadKind::Scene;
    std::unique_ptr<WallpaperEngine::Assets::AssetLocator> assets;
    SceneRuntime::SceneRuntime scene;
    std::filesystem::path projectJsonPath;
    std::filesystem::path videoPath;
    std::filesystem::path webPath;
};

std::optional<std::filesystem::path> resolveAssetsDirectory(
    const std::filesystem::path& launchCwd,
    const std::optional<std::filesystem::path>& configuredAssetsDir,
    NSError** error);

bool buildWallpaperForURL(
    NSURL* url,
    const std::filesystem::path& launchCwd,
    const std::optional<std::filesystem::path>& configuredAssetsDir,
    WallpaperLoadResult& out,
    NSError** error);

} // namespace MacApp::Wallpaper
