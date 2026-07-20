#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "EffectSampleReach.h"
#include "PuppetEffectDependencyPlan.h"
#include "PuppetEffectDomainPlan.h"

namespace SceneRuntime {

struct SceneObject;

inline constexpr uint32_t kPuppetSparseEffectPlanAbi = 3;

enum PuppetEffectTemporalDependency : uint32_t {
    PuppetEffectTemporalDependencyNone = 0,
    PuppetEffectTemporalDependencyProperty = 1u << 0,
    PuppetEffectTemporalDependencySource = 1u << 1,
    PuppetEffectTemporalDependencyTime = 1u << 2,
    PuppetEffectTemporalDependencyFrameTime = 1u << 3,
    PuppetEffectTemporalDependencyAudio = 1u << 4,
    PuppetEffectTemporalDependencyPointer = 1u << 5,
    PuppetEffectTemporalDependencyHistory = 1u << 6,
    PuppetEffectTemporalDependencyNamedTarget = 1u << 7,
    PuppetEffectTemporalDependencyMedia = 1u << 8,
    PuppetEffectTemporalDependencyVisibility = 1u << 9,
    PuppetEffectTemporalDependencyGlobal = 1u << 10,
    PuppetEffectTemporalDependencyUnknown = 1u << 11,
};

inline constexpr uint32_t kPuppetEffectAlwaysFrameDynamicMask =
    PuppetEffectTemporalDependencyTime |
    PuppetEffectTemporalDependencyFrameTime |
    PuppetEffectTemporalDependencyAudio |
    PuppetEffectTemporalDependencyPointer |
    PuppetEffectTemporalDependencyHistory |
    PuppetEffectTemporalDependencyMedia |
    PuppetEffectTemporalDependencyGlobal |
    PuppetEffectTemporalDependencyUnknown;

[[nodiscard]] const char* puppetEffectTemporalDependencyName(
    uint32_t singleBit) noexcept;
[[nodiscard]] std::vector<std::string> puppetEffectTemporalDependencyNames(
    uint32_t mask);

// The source scanner remains separate from the pure planner. Callers supply
// one ShaderRuntimeDependency mask per authored pass; tests can therefore
// prove the local-program and fail-closed contracts without an AssetLocator.
struct PuppetSparseEffectPlanInputs {
    const SceneObject* object = nullptr;
    const PuppetEffectDomainPlan* domain = nullptr;
    const PuppetEffectDependencyPlan* dependency = nullptr;
    const EffectChainSampleReach* reach = nullptr;
    std::vector<uint32_t> shaderRuntimeDependencyMasks;
};

enum class PuppetSparseEffectPlanReason : uint8_t {
    None = 0,
    MissingObject,
    InvalidDomainPlan,
    DependencyUnsupported,
    ReachMismatch,
    TemporalMaskMismatch,
    DependencyShapeMismatch,
    GroupMappingInvalid,
};

[[nodiscard]] const char* puppetSparseEffectPlanReasonName(
    PuppetSparseEffectPlanReason reason) noexcept;

enum class PuppetSparseEffectPassSupportClass : uint8_t {
    Identity = 0,
    PointwiseActive,
    LocalActive,
    CrossGroupActive,
    GlobalActive,
    Unsupported,
};

[[nodiscard]] const char* puppetSparseEffectPassSupportClassName(
    PuppetSparseEffectPassSupportClass value) noexcept;

struct PuppetSparseEffectPassPlan {
    size_t passIndex = 0;
    bool active = false;
    bool draw = false;
    bool identityOutsideSupportProven = false;
    bool usesAllGroups = true;
    bool logicalV1Supported = false;
    // ownFrameDynamic describes direct pass inputs (time/audio/etc.).
    // outputFrameDynamic additionally includes a dynamic upstream result for
    // at least one supported group.
    bool ownFrameDynamic = false;
    bool outputFrameDynamic = false;
    uint32_t temporalDependencies = PuppetEffectTemporalDependencyNone;
    PuppetSparseEffectPassSupportClass supportClass =
        PuppetSparseEffectPassSupportClass::Unsupported;
    std::string logicalV1FallbackReason;
    std::optional<uint32_t> dependencyStageIndex;
    std::vector<uint32_t> groupIndices;
    double targetScaleX = 1.0;
    double targetScaleY = 1.0;
    uint64_t fullPixels = 0;
    uint64_t localPixels = 0;
};

// A logical execution group is a connected component of overlapping
// dependency-domain source footprints. Logical core/source rectangles retain
// their exact axis-aligned union rather than filling the component bbox gaps.
struct PuppetSparseEffectGroupProgram {
    uint32_t groupIndex = 0;
    PuppetEffectPixelRect logicalCore;
    PuppetEffectPixelRect sourceFootprint;
    uint64_t logicalCorePixels = 0;
    uint64_t sourceFootprintPixels = 0;
    std::vector<uint32_t> memberGroupIndices;
    std::vector<PuppetEffectPixelRect> logicalCoreRects;
    std::vector<PuppetEffectPixelRect> sourceFootprintRects;
    std::vector<uint32_t> islandIndices;
    std::vector<uint32_t> boneIndices;
    std::vector<size_t> passIndices;
    std::vector<size_t> frameDynamicPassIndices;
};

struct PuppetSparseEffectPlan {
    bool analyzed = false;
    bool supported = false;
    PuppetSparseEffectPlanReason reason =
        PuppetSparseEffectPlanReason::MissingObject;
    std::string detail;
    uint32_t abiVersion = kPuppetSparseEffectPlanAbi;
    std::string identitySha256;
    bool wholeResultCacheEligible = false;
    bool logicalSparseProofAvailable = false;
    bool logicalSparsePrefixProofAvailable = false;
    bool logicalSparseEligible = false;
    bool logicalSparsePartialPrefix = false;
    size_t logicalSparsePrefixEndPassIndex = 0;
    size_t logicalSparsePrefixActiveDrawCount = 0;
    size_t logicalSparsePrefixLocalizedDrawCount = 0;
    std::string logicalSparseBoundaryReason;
    size_t activeDrawPassCount = 0;
    size_t localizedDrawPassCount = 0;
    size_t frameDynamicGroupCount = 0;
    uint64_t fullPixelPasses = 0;
    uint64_t localPixelPasses = 0;
    uint64_t savedPixelPasses = 0;
    uint64_t prefixFullPixelPasses = 0;
    uint64_t prefixLocalPixelPasses = 0;
    uint64_t prefixSavedPixelPasses = 0;
    uint64_t frameDynamicLocalPixelPasses = 0;
    std::vector<PuppetSparseEffectPassPlan> passes;
    std::vector<PuppetSparseEffectGroupProgram> groups;
};

// Builds an immutable, audit-safe projection of the global authored pass list
// onto dependency groups. It never changes rendering behavior. Unknown or
// structurally inconsistent inputs produce a rejected plan with a stable
// reason and identity.
[[nodiscard]] PuppetSparseEffectPlan buildPuppetSparseEffectPlan(
    const PuppetSparseEffectPlanInputs& inputs);

}  // namespace SceneRuntime
