#include "PuppetSparseEffectScheduler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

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

PuppetSparseEffectSchedule buildPuppetSparseEffectSchedule(
    const PuppetSparseEffectPlan& plan,
    const std::vector<uint32_t>& dirtyGroupIndices) {
    PuppetSparseEffectSchedule result;
    result.planIdentitySha256 = plan.identitySha256;
    if (!plan.supported || !plan.logicalSparseEligible ||
        plan.identitySha256.size() != 64) {
        result.reason = "plan_not_eligible";
        return result;
    }
    std::set<uint32_t> dirty(dirtyGroupIndices.begin(),
                             dirtyGroupIndices.end());
    if (dirty.size() != dirtyGroupIndices.size()) {
        result.reason = "duplicate_dirty_group";
        return result;
    }
    for (const uint32_t groupIndex : dirty) {
        if (groupIndex >= plan.groups.size() ||
            plan.groups[groupIndex].groupIndex != groupIndex) {
            result.reason = "invalid_dirty_group";
            return result;
        }
    }
    result.dirtyGroupIndices.assign(dirty.begin(), dirty.end());
    result.finalBankByGroup.assign(plan.groups.size(), 0);
    for (const uint32_t groupIndex : dirty) {
        result.seedCopies +=
            plan.groups[groupIndex].sourceFootprintRects.size();
        result.patchCopies +=
            plan.groups[groupIndex].logicalCoreRects.size();
    }

    for (size_t passIndex = 0;
         passIndex < plan.logicalSparsePrefixEndPassIndex &&
         passIndex < plan.passes.size();
         ++passIndex) {
        const auto& pass = plan.passes[passIndex];
        if (!pass.draw) continue;
        if (!pass.logicalV1Supported) {
            result.reason = "unsupported_pass_inside_prefix";
            result.waves.clear();
            return result;
        }
        std::vector<uint32_t> bySource[2];
        for (const uint32_t groupIndex : pass.groupIndices) {
            if (!dirty.contains(groupIndex)) continue;
            if (groupIndex >= result.finalBankByGroup.size()) {
                result.reason = "pass_group_out_of_range";
                result.waves.clear();
                return result;
            }
            bySource[result.finalBankByGroup[groupIndex]].push_back(groupIndex);
        }
        for (uint8_t sourceBank = 0; sourceBank < 2; ++sourceBank) {
            if (bySource[sourceBank].empty()) continue;
            PuppetSparseEffectWave wave;
            wave.passIndex = passIndex;
            wave.sourceBank = sourceBank;
            wave.destinationBank = sourceBank ^ 1u;
            wave.groupIndices = std::move(bySource[sourceBank]);
            for (const uint32_t groupIndex : wave.groupIndices) {
                const uint64_t pixels = scaledArea(
                    plan.groups[groupIndex].sourceFootprintPixels,
                    pass.targetScaleX, pass.targetScaleY);
                wave.modeledPixelPasses = addSaturating(
                    wave.modeledPixelPasses, pixels);
                result.modeledPixelPasses = addSaturating(
                    result.modeledPixelPasses, pixels);
                result.finalBankByGroup[groupIndex] = wave.destinationBank;
                ++result.groupDraws;
            }
            result.waves.push_back(std::move(wave));
        }
    }
    result.valid = true;
    result.reason = dirty.empty() ? "no_dirty_groups" : "scheduled";
    return result;
}

}  // namespace SceneRuntime
