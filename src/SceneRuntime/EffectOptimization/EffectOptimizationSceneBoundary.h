#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "EffectOptimizer.h"

namespace WallpaperEngine::Assets {
class AssetLocator;
}

namespace SceneRuntime {
struct SceneRuntime;
}

namespace SceneRuntime::EffectOptimization {

struct EffectOptimizationSceneScan {
    std::optional<FrameUniformLiftRequest> loweringRequest;
    FallbackReason reason = FallbackReason::RequestInvalid;
    std::string detail;
    std::string projectSha256;
    std::string sceneSha256;
    std::string logicalExtentBucket;

    [[nodiscard]] explicit operator bool() const noexcept {
        return loweringRequest.has_value();
    }
};

// Unique import boundary: reads immutable project/effect/material/shader assets
// and returns a value-only exact lowering request. It never publishes overlays.
[[nodiscard]] EffectOptimizationSceneScan scanFrameUniformLiftScene(
    std::string_view projectLogicalPath,
    WallpaperEngine::Assets::AssetLocator& assets);

// Atomically publishes the complete payload set into AssetLocator's dedicated
// highest-priority derived namespace. No individual file becomes visible early.
[[nodiscard]] bool publishPreparedEffectAssets(
    const PreparedEffectOptimization& prepared,
    WallpaperEngine::Assets::AssetLocator& assets,
    std::string* error = nullptr);

void rollbackPreparedEffectAssets(
    WallpaperEngine::Assets::AssetLocator& assets) noexcept;

// Applies the product combo only to the isolated candidate SceneRuntime after
// the derived effect was parsed. It also verifies the helper/main adjacency,
// target, same-frame constant source and pass shape before Metal preflight.
[[nodiscard]] bool applyPreparedEffectPlan(
    const PreparedEffectOptimization& prepared,
    SceneRuntime& scene,
    std::string* error = nullptr);

}  // namespace SceneRuntime::EffectOptimization
