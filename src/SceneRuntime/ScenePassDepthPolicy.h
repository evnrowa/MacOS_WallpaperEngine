#pragma once

#include <cstdint>

#include "WallpaperEngine/Data/Model/Material.h"

namespace SceneRuntime {

inline WallpaperEngine::Data::Model::DepthwriteMode effectiveScenePassDepthWrite(
    WallpaperEngine::Data::Model::DepthwriteMode authoredDepthWrite,
    uint8_t blendMode,
    bool sceneSpace,
    bool modelDraw) {
    using namespace WallpaperEngine::Data::Model;

    const bool blended =
        blendMode != static_cast<uint8_t>(BlendingMode_Unknown) &&
        blendMode != static_cast<uint8_t>(BlendingMode_Normal);
    // WE's D3D11 scene composites keep depth testing but suppress depth writes
    // for translucent/additive quads, even when the source material says enabled.
    if (sceneSpace && !modelDraw && blended) {
        return DepthwriteMode_Disabled;
    }
    return authoredDepthWrite;
}

} // namespace SceneRuntime
