#pragma once

#include <functional>
#include <string>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

#include "EffectOptimizer.h"
#include "SceneRuntime/SceneRuntime.h"

namespace WallpaperEngine::Assets {
class AssetLocator;
}

namespace SceneRuntime::EffectOptimization {

enum class EffectOptimizationLoadFailureStage {
    None,
    Registry,
    RuntimeKey,
    Publish,
    CandidateLoad,
    Apply,
    ShaderCompile,
    PipelineCreation,
    ResourceAllocation,
    SceneChanged,
};

struct EffectOptimizedSceneLoadOptions {
    EffectOptimizerConfiguration optimizer;
    EffectOptimizerRuntimeKey runtime;
    EffectOptimizerActivationInputs activation;
    EffectOptimizerFailureInjection optimizerFailure;
    EffectOptimizationLoadFailureStage failureStage =
        EffectOptimizationLoadFailureStage::None;
    // Called immediately before provisional asset publication and once after
    // Metal preflight. A false result models unload/switch cancellation and
    // commits the already-built baseline instead of the candidate.
    std::function<bool()> sceneStillCurrent;
};

#ifdef __OBJC__
// Stable Metal capability identity used in the exact candidate key. This is
// intentionally independent of the user-facing device name and registryID.
[[nodiscard]] std::string
effectOptimizerGpuCapabilityClass(id<MTLDevice> device);

// Resolves strict bundled/developer registry paths, cache/diagnostics paths,
// GPU/OS/compiler identity and the env/product/candidate activation priority.
[[nodiscard]] EffectOptimizedSceneLoadOptions
defaultEffectOptimizedSceneLoadOptions(id<MTLDevice> device);

// The unique product import boundary. It synchronously constructs the complete
// baseline first, prepares a candidate in an isolated overlay, validates its
// parsed pass plan and Metal resources, and only then commits the candidate.
// Every candidate-side failure clears the overlay and returns the untouched
// baseline SceneRuntime with an immutable diagnostic plan.
[[nodiscard]] SceneRuntime loadSceneWithEffectOptimization(
    const std::string& projectJsonPath,
    WallpaperEngine::Assets::AssetLocator& assets,
    id<MTLDevice> device,
    EffectOptimizedSceneLoadOptions options);

[[nodiscard]] SceneRuntime loadSceneWithEffectOptimization(
    const std::string& projectJsonPath,
    WallpaperEngine::Assets::AssetLocator& assets,
    id<MTLDevice> device);
#endif

}  // namespace SceneRuntime::EffectOptimization
