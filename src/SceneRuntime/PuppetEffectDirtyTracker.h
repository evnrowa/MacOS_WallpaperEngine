#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "PuppetEffectGenerationState.h"

namespace SceneRuntime {

enum class PuppetEffectDirtyReason : uint8_t {
    None = 0,
    ColdCache,
    PlanMismatch,
    ResourceEpochMismatch,
    SourceChanged,
    PassInputChanged,
    CacheInvalid,
    GenerationShapeMismatch,
};

[[nodiscard]] const char* puppetEffectDirtyReasonName(
    PuppetEffectDirtyReason value) noexcept;

struct PuppetSparseEffectGroupRuntimeState {
    bool cacheValid = false;
    uint64_t publishedGeneration = 0;
    uint64_t resourceEpoch = 0;
    uint64_t sourceGeneration = 0;
    uint64_t inputTuple = 0;
    std::vector<uint64_t> passInputTuples;
};

struct PuppetSparseEffectRuntimeState {
    std::string planIdentitySha256;
    uint64_t resourceEpoch = 0;
    uint64_t publishedGeneration = 0;
    uint64_t wholeResultTuple = 0;
    bool finalCacheValid = false;
    std::vector<PuppetSparseEffectGroupRuntimeState> groups;
};

struct PuppetSparseEffectGroupDirtyDecision {
    uint32_t groupIndex = 0;
    bool dirty = true;
    PuppetEffectDirtyReason reason = PuppetEffectDirtyReason::ColdCache;
    size_t firstChangedLocalStage = 0;
    // V1 keeps only final outputs, so a dirty group executes from base even
    // when the first changed input is later. The separate field makes the
    // checkpoint opportunity measurable without pretending it is active.
    size_t executionStartLocalStage = 0;
    uint64_t modeledPixelPasses = 0;
};

struct PuppetSparseEffectDirtyDecision {
    bool valid = false;
    std::string reason;
    bool wholeResultHit = false;
    uint64_t modeledPixelPasses = 0;
    std::vector<uint32_t> dirtyGroups;
    std::vector<PuppetSparseEffectGroupDirtyDecision> groups;
};

[[nodiscard]] PuppetSparseEffectDirtyDecision evaluatePuppetEffectDirty(
    const PuppetSparseEffectPlan& plan,
    const PuppetEffectGenerationSnapshot& snapshot,
    const PuppetSparseEffectRuntimeState& state);

void commitPuppetEffectDirtyDecision(
    const PuppetSparseEffectPlan& plan,
    const PuppetEffectGenerationSnapshot& snapshot,
    const PuppetSparseEffectDirtyDecision& decision,
    PuppetSparseEffectRuntimeState& state);

void invalidatePuppetSparseEffectRuntimeState(
    PuppetSparseEffectRuntimeState& state) noexcept;

}  // namespace SceneRuntime
