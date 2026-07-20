#include "PuppetEffectDirtyTracker.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace SceneRuntime {
namespace {

uint64_t scaledArea(uint64_t area, double scaleX, double scaleY) {
    const long double value = static_cast<long double>(area) *
                              std::max(0.0, scaleX) *
                              std::max(0.0, scaleY);
    if (!std::isfinite(static_cast<double>(value)) ||
        value >= static_cast<long double>(
                     std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(std::ceil(value));
}

uint64_t addSaturating(uint64_t lhs, uint64_t rhs) {
    return lhs > std::numeric_limits<uint64_t>::max() - rhs
        ? std::numeric_limits<uint64_t>::max()
        : lhs + rhs;
}

}  // namespace

const char* puppetEffectDirtyReasonName(
    PuppetEffectDirtyReason value) noexcept {
    switch (value) {
        case PuppetEffectDirtyReason::None: return "none";
        case PuppetEffectDirtyReason::ColdCache: return "cold_cache";
        case PuppetEffectDirtyReason::PlanMismatch: return "cache_plan_mismatch";
        case PuppetEffectDirtyReason::ResourceEpochMismatch: return "cache_epoch_mismatch";
        case PuppetEffectDirtyReason::SourceChanged: return "source_changed";
        case PuppetEffectDirtyReason::PassInputChanged: return "pass_input_changed";
        case PuppetEffectDirtyReason::CacheInvalid: return "cache_invalid";
        case PuppetEffectDirtyReason::GenerationShapeMismatch: return "generation_shape_mismatch";
    }
    return "generation_shape_mismatch";
}

PuppetSparseEffectDirtyDecision evaluatePuppetEffectDirty(
    const PuppetSparseEffectPlan& plan,
    const PuppetEffectGenerationSnapshot& snapshot,
    const PuppetSparseEffectRuntimeState& state) {
    PuppetSparseEffectDirtyDecision result;
    if (!plan.supported || !plan.logicalSparseEligible) {
        result.reason = "plan_not_eligible";
        return result;
    }
    if (!snapshot.valid || snapshot.planIdentitySha256 != plan.identitySha256 ||
        snapshot.groupInputTuples.size() != plan.groups.size() ||
        snapshot.groupPassInputTuples.size() != plan.groups.size()) {
        result.reason = snapshot.valid
            ? "generation_shape_mismatch"
            : snapshot.reason;
        return result;
    }

    const bool planMismatch =
        state.planIdentitySha256 != snapshot.planIdentitySha256;
    const bool epochMismatch = state.resourceEpoch != snapshot.resourceEpoch;
    const bool stateShapeMismatch = state.groups.size() != plan.groups.size();
    result.groups.reserve(plan.groups.size());
    for (size_t groupPosition = 0; groupPosition < plan.groups.size();
         ++groupPosition) {
        const auto& group = plan.groups[groupPosition];
        PuppetSparseEffectGroupDirtyDecision groupDecision;
        groupDecision.groupIndex = group.groupIndex;
        const PuppetSparseEffectGroupRuntimeState* previous =
            !stateShapeMismatch ? &state.groups[groupPosition] : nullptr;
        if (planMismatch) {
            groupDecision.reason = PuppetEffectDirtyReason::PlanMismatch;
        } else if (epochMismatch) {
            groupDecision.reason = PuppetEffectDirtyReason::ResourceEpochMismatch;
        } else if (!previous) {
            groupDecision.reason = PuppetEffectDirtyReason::GenerationShapeMismatch;
        } else if (!state.finalCacheValid || !previous->cacheValid) {
            groupDecision.reason = previous->publishedGeneration == 0
                ? PuppetEffectDirtyReason::ColdCache
                : PuppetEffectDirtyReason::CacheInvalid;
        } else if (previous->resourceEpoch != snapshot.resourceEpoch) {
            groupDecision.reason = PuppetEffectDirtyReason::ResourceEpochMismatch;
        } else if (previous->sourceGeneration != snapshot.sourceGeneration) {
            groupDecision.reason = PuppetEffectDirtyReason::SourceChanged;
        } else if (previous->inputTuple !=
                   snapshot.groupInputTuples[groupPosition]) {
            groupDecision.reason = PuppetEffectDirtyReason::PassInputChanged;
            const auto& currentPasses =
                snapshot.groupPassInputTuples[groupPosition];
            const size_t common = std::min(
                previous->passInputTuples.size(), currentPasses.size());
            groupDecision.firstChangedLocalStage = common;
            for (size_t localStage = 0; localStage < common; ++localStage) {
                if (previous->passInputTuples[localStage] !=
                    currentPasses[localStage]) {
                    groupDecision.firstChangedLocalStage = localStage;
                    break;
                }
            }
            if (previous->passInputTuples.size() != currentPasses.size() &&
                groupDecision.firstChangedLocalStage == common) {
                groupDecision.firstChangedLocalStage = common;
            }
        } else {
            groupDecision.dirty = false;
            groupDecision.reason = PuppetEffectDirtyReason::None;
        }

        if (groupDecision.dirty) {
            result.dirtyGroups.push_back(group.groupIndex);
            // No checkpoint is published in V1; exact recompute begins at base.
            groupDecision.executionStartLocalStage = 0;
            for (const size_t passIndex : group.passIndices) {
                if (passIndex >= plan.logicalSparsePrefixEndPassIndex) break;
                if (passIndex >= plan.passes.size()) continue;
                groupDecision.modeledPixelPasses = addSaturating(
                    groupDecision.modeledPixelPasses,
                    scaledArea(group.sourceFootprintPixels,
                               plan.passes[passIndex].targetScaleX,
                               plan.passes[passIndex].targetScaleY));
            }
            result.modeledPixelPasses = addSaturating(
                result.modeledPixelPasses,
                groupDecision.modeledPixelPasses);
        }
        result.groups.push_back(std::move(groupDecision));
    }
    result.wholeResultHit = state.finalCacheValid &&
                            result.dirtyGroups.empty() &&
                            !planMismatch && !epochMismatch &&
                            !stateShapeMismatch &&
                            state.wholeResultTuple == snapshot.wholeResultTuple;
    result.valid = true;
    result.reason = result.wholeResultHit
        ? "whole_result_hit"
        : (result.dirtyGroups.empty() ? "cache_tuple_mismatch"
                                      : "dirty_groups");
    return result;
}

void commitPuppetEffectDirtyDecision(
    const PuppetSparseEffectPlan& plan,
    const PuppetEffectGenerationSnapshot& snapshot,
    const PuppetSparseEffectDirtyDecision& decision,
    PuppetSparseEffectRuntimeState& state) {
    if (!decision.valid || !snapshot.valid ||
        snapshot.planIdentitySha256 != plan.identitySha256 ||
        snapshot.groupInputTuples.size() != plan.groups.size() ||
        snapshot.groupPassInputTuples.size() != plan.groups.size()) {
        return;
    }
    if (state.groups.size() != plan.groups.size() ||
        state.planIdentitySha256 != plan.identitySha256 ||
        state.resourceEpoch != snapshot.resourceEpoch) {
        state.groups.assign(plan.groups.size(), {});
    }
    state.planIdentitySha256 = plan.identitySha256;
    state.resourceEpoch = snapshot.resourceEpoch;
    ++state.publishedGeneration;
    if (state.publishedGeneration == 0) ++state.publishedGeneration;
    for (size_t groupPosition = 0; groupPosition < plan.groups.size();
         ++groupPosition) {
        auto& groupState = state.groups[groupPosition];
        const bool wasDirty = std::find(
            decision.dirtyGroups.begin(), decision.dirtyGroups.end(),
            plan.groups[groupPosition].groupIndex) != decision.dirtyGroups.end();
        if (!wasDirty && groupState.cacheValid) continue;
        groupState.cacheValid = true;
        groupState.publishedGeneration = state.publishedGeneration;
        groupState.resourceEpoch = snapshot.resourceEpoch;
        groupState.sourceGeneration = snapshot.sourceGeneration;
        groupState.inputTuple = snapshot.groupInputTuples[groupPosition];
        groupState.passInputTuples =
            snapshot.groupPassInputTuples[groupPosition];
    }
    state.wholeResultTuple = snapshot.wholeResultTuple;
    state.finalCacheValid = true;
}

void invalidatePuppetSparseEffectRuntimeState(
    PuppetSparseEffectRuntimeState& state) noexcept {
    state.finalCacheValid = false;
    state.wholeResultTuple = 0;
    for (auto& group : state.groups) group.cacheValid = false;
}

}  // namespace SceneRuntime
