#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "ScenePass.h"

namespace WallpaperEngine::Assets {
class AssetLocator;
}

namespace SceneRuntime {

struct SceneObject;
struct SceneRuntime;

enum class EffectSampleReachClass : uint8_t {
    Pointwise = 0,
    FixedLocal,
    PropertyBounded,
    Multirate,
    Global,
    Unknown,
};

[[nodiscard]] const char* effectSampleReachClassName(
    EffectSampleReachClass value) noexcept;

enum class EffectSampleReachReason : uint8_t {
    None = 0,
    Inactive,
    SwapCommand,
    SourceUnavailable,
    SourceShapeMismatch,
    UnsupportedShader,
    DynamicBoundUnknown,
    NonFiniteBound,
    ImplicitLodUnmodeled,
    DerivativeUnmodeled,
    WrapUnmodeled,
    ExternalTarget,
    HistoryFeedback,
    GlobalRead,
    UnsupportedRenderState,
    UnsupportedCommand,
};

[[nodiscard]] const char* effectSampleReachReasonName(
    EffectSampleReachReason value) noexcept;

struct EffectConstantBound {
    std::string key;
    bool found = false;
    bool proven = false;
    bool dynamic = false;
    std::string provenance;
    std::vector<double> current;
    std::vector<double> minimum;
    std::vector<double> maximum;
};

struct EffectPassSampleReach {
    size_t passIndex = 0;
    bool active = false;
    bool supported = false;
    EffectSampleReachClass reachClass = EffectSampleReachClass::Unknown;
    EffectSampleReachReason reason = EffectSampleReachReason::UnsupportedShader;
    std::string detail;
    std::string shaderName;
    std::string vertexSourceSha256;
    std::string fragmentSourceSha256;
    std::string sourceClosureSha256;
    double targetScaleX = 1.0;
    double targetScaleY = 1.0;
    double normalizedReachX = 0.0;
    double normalizedReachY = 0.0;
    double logicalReachX = 0.0;
    double logicalReachY = 0.0;
    uint32_t samplerGuardX = 0;
    uint32_t samplerGuardY = 0;
    bool usesMask = false;
    bool usesNamedTarget = false;
    bool usesLogicalFragmentCoordinate = false;
    bool usesLogicalResolution = false;
    bool usesMip = false;
    bool usesDerivative = false;
    bool usesRepeatOrMirror = false;
    std::vector<std::string> sampledBindings;
    std::vector<std::string> proofAnchors;
    std::vector<EffectConstantBound> constantBounds;
};

struct EffectChainSampleReach {
    bool supported = false;
    EffectSampleReachReason reason = EffectSampleReachReason::None;
    std::string detail;
    uint32_t logicalWidth = 0;
    uint32_t logicalHeight = 0;
    uint32_t cumulativeGuardX = 0;
    uint32_t cumulativeGuardY = 0;
    double cumulativeLogicalReachX = 0.0;
    double cumulativeLogicalReachY = 0.0;
    std::vector<EffectPassSampleReach> passes;
};

struct EffectPassSourceBundle {
    std::string vertex;
    std::string fragment;
    std::map<std::string, std::string> includes;
};

struct EffectSampleReachContext {
    uint32_t logicalWidth = 0;
    uint32_t logicalHeight = 0;
    double targetScaleX = 1.0;
    double targetScaleY = 1.0;
    bool namedTargetsLocal = true;
    bool historyFeedback = false;
    const SceneObject* object = nullptr;
};

// Returns the effective override-wins numeric value used by the renderer.
// The runtime compact-plan gate uses the same extractor as reach analysis so
// property-domain validation cannot silently disagree with PU0.
[[nodiscard]] std::vector<double> effectConstantCurrentValue(
    const ScenePass& pass,
    const std::string& key);

// Pure classifier used by tests and by the asset-backed chain analyzer. A
// supported result is a proof about the provided source bytes, not about a
// shader filename alone.
[[nodiscard]] EffectPassSampleReach analyzeEffectPassSampleReach(
    const ScenePass& pass,
    size_t passIndex,
    const EffectPassSourceBundle& sources,
    const EffectSampleReachContext& context);

[[nodiscard]] EffectChainSampleReach analyzeEffectChainSampleReach(
    const SceneObject& object,
    const SceneRuntime& scene,
    WallpaperEngine::Assets::AssetLocator& assets,
    uint32_t logicalWidth,
    uint32_t logicalHeight);

}  // namespace SceneRuntime
