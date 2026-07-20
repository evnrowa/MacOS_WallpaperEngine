#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "EffectSampleReach.h"
#include "PuppetEffectDependencyPlan.h"
#include "PuppetEffectDomainPlan.h"

namespace WallpaperEngine::Assets {
class AssetLocator;
}

namespace SceneRuntime {

struct SceneObject;
struct SceneRuntime;

inline constexpr uint32_t kPuppetEffectRuntimePlanAbi = 2;
inline constexpr double kPuppetEffectMaxPackedRatio = 0.65;
inline constexpr uint64_t kPuppetEffectMinSavedPixelPasses = 20'000'000;

enum class PuppetEffectRuntimePlanReason : uint8_t {
    None = 0,
    NotPuppet,
    InvalidExtent,
    InvalidMesh,
    SingleFullComponent,
    SampleReachUnsupported,
    DependencyUnsupported,
    NamedTargetDependency,
    PackingFailed,
    FullAreaTooSmall,
    TooFewPasses,
    PackedRatioTooHigh,
    PixelPassRoiTooLow,
    PropertyBoundExceeded,
    PlanIdentityMismatch,
};

[[nodiscard]] const char* puppetEffectRuntimePlanReasonName(
    PuppetEffectRuntimePlanReason value) noexcept;

enum class PuppetEffectPassDomainKind : uint8_t {
    Inactive = 0,
    Swap,
    MainGroups,
    AuxiliaryBranch,
};

[[nodiscard]] const char* puppetEffectPassDomainKindName(
    PuppetEffectPassDomainKind value) noexcept;

struct PuppetEffectPassDomain {
    size_t passIndex = 0;
    PuppetEffectPassDomainKind kind = PuppetEffectPassDomainKind::Inactive;
    std::optional<uint32_t> dependencyStageIndex;
    PuppetEffectPixelRect logicalRect;
    std::vector<uint32_t> groupIndices;
    double targetScaleX = 1.0;
    double targetScaleY = 1.0;
    uint64_t fullPixels = 0;
    uint64_t compactPixels = 0;
};

struct PuppetEffectRuntimePlan {
    bool analyzed = false;
    bool admitted = false;
    PuppetEffectRuntimePlanReason reason =
        PuppetEffectRuntimePlanReason::NotPuppet;
    std::string detail;
    std::string planIdentitySha256;
    uint32_t abiVersion = kPuppetEffectRuntimePlanAbi;
    uint32_t logicalWidth = 0;
    uint32_t logicalHeight = 0;
    size_t activeDrawPassCount = 0;
    uint64_t fullPixelPasses = 0;
    uint64_t compactPixelPasses = 0;
    uint64_t savedPixelPasses = 0;
    PuppetEffectDomainPlan topology;
    EffectChainSampleReach reach;
    PuppetEffectDependencyPlan dependency;
    PuppetEffectDomainPlan compact;
    std::vector<PuppetEffectPassDomain> passDomains;
    std::vector<uint32_t> orderedRunToGroup;
};

struct PuppetEffectRuntimeValidation {
    bool allowed = false;
    PuppetEffectRuntimePlanReason reason =
        PuppetEffectRuntimePlanReason::PlanIdentityMismatch;
    std::string detail;
};

[[nodiscard]] std::shared_ptr<const PuppetEffectRuntimePlan>
buildPuppetEffectRuntimePlan(
    const SceneObject& object,
    const SceneRuntime& scene,
    WallpaperEngine::Assets::AssetLocator& assets);

[[nodiscard]] PuppetEffectRuntimeValidation validatePuppetEffectRuntimePlan(
    const PuppetEffectRuntimePlan& plan,
    const SceneObject& object);

}  // namespace SceneRuntime
