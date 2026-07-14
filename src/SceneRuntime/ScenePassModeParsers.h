#pragma once

// Parse pass-state mode strings (blend / cull / depthtest / depthwrite) into the
// WallpaperEngine::Assets pass-state enums, logging + defaulting on unknown values. Pure;
// pulled out of SceneLoader.cpp as a first step of the SceneLoading parser split.
// (MaterialParser has its own copies in a different subsystem/namespace — unrelated.)

#include <string>

#include "SceneRuntime/ScenePass.h"
#include "WallpaperEngine/Logging/Log.h"

namespace SceneRuntime {

inline WallpaperEngine::Assets::BlendingMode parseBlendMode(const std::string& mode) {
    using namespace WallpaperEngine::Assets;
    if (mode == "normal") return BlendingMode_Normal;
    if (mode == "additive") return BlendingMode_Additive;
    if (mode == "translucent") return BlendingMode_Translucent;
    sLog.error("Unknown blending mode: ", mode, " defaulting to normal");
    return BlendingMode_Normal;
}

inline WallpaperEngine::Assets::CullingMode parseCullMode(const std::string& mode) {
    using namespace WallpaperEngine::Assets;
    if (mode == "nocull") return CullingMode_Disable;
    if (mode == "normal") return CullingMode_Normal;
    sLog.error("Unknown culling mode: ", mode, " defaulting to nocull");
    return CullingMode_Disable;
}

inline WallpaperEngine::Assets::DepthtestMode parseDepthtestMode(const std::string& mode) {
    using namespace WallpaperEngine::Assets;
    if (mode == "disabled") return DepthtestMode_Disabled;
    if (mode == "enabled") return DepthtestMode_Enabled;
    sLog.error("Unknown depthtest mode: ", mode, " defaulting to disabled");
    return DepthtestMode_Disabled;
}

inline WallpaperEngine::Assets::DepthwriteMode parseDepthwriteMode(const std::string& mode) {
    using namespace WallpaperEngine::Assets;
    if (mode == "disabled") return DepthwriteMode_Disabled;
    if (mode == "enabled") return DepthwriteMode_Enabled;
    sLog.error("Unknown depthwrite mode: ", mode, " defaulting to disabled");
    return DepthwriteMode_Disabled;
}

}  // namespace SceneRuntime
