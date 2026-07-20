#pragma once

#include <string>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace WallpaperEngine::Assets {
class AssetLocator;
}

namespace SceneRuntime {
struct SceneRuntime;
}

namespace SceneRuntime::EffectOptimization {

struct EffectOptimizationMetalPreflightInjection {
    bool shaderCompileFailure = false;
    bool pipelineCreationFailure = false;
    bool resourceAllocationFailure = false;
};

struct EffectOptimizationMetalPreflightResult {
    bool shaderCompileSucceeded = false;
    bool pipelineCreationSucceeded = false;
    bool resourceAllocationSucceeded = false;
    std::string detail;

    [[nodiscard]] bool succeeded() const noexcept {
        return shaderCompileSucceeded && pipelineCreationSucceeded &&
               resourceAllocationSucceeded;
    }
};

#ifdef __OBJC__
[[nodiscard]] EffectOptimizationMetalPreflightResult
preflightFrameUniformLiftCandidate(
    const SceneRuntime& scene,
    WallpaperEngine::Assets::AssetLocator& assets,
    id<MTLDevice> device,
    const EffectOptimizationMetalPreflightInjection& injection = {});
#endif

}  // namespace SceneRuntime::EffectOptimization
