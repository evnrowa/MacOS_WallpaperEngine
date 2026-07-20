#include "PuppetEffectCheckpointPolicy.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace SceneRuntime {

PuppetEffectCheckpointPolicy buildPuppetEffectCheckpointPolicy(
    const PuppetSparseEffectPlan& plan,
    const PuppetEffectCheckpointPolicyInputs& inputs) {
    PuppetEffectCheckpointPolicy result;
    if (!plan.supported || inputs.bytesPerPixel == 0 ||
        inputs.expectedStaticPrefixHitRate.size() != plan.groups.size()) {
        result.reason = "invalid_inputs";
        return result;
    }
    std::vector<PuppetEffectCheckpointCandidate> candidates;
    for (const auto& group : plan.groups) {
        const double hitRate = std::clamp(
            inputs.expectedStaticPrefixHitRate[group.groupIndex], 0.0, 1.0);
        uint64_t prefix = 0;
        size_t staticStages = 0;
        for (const size_t passIndex : group.passIndices) {
            if (passIndex >= plan.logicalSparsePrefixEndPassIndex ||
                passIndex >= plan.passes.size()) break;
            if (plan.passes[passIndex].ownFrameDynamic) break;
            const long double scaled =
                static_cast<long double>(group.sourceFootprintPixels) *
                plan.passes[passIndex].targetScaleX *
                plan.passes[passIndex].targetScaleY;
            if (!std::isfinite(static_cast<double>(scaled)) ||
                scaled >= static_cast<long double>(
                              std::numeric_limits<uint64_t>::max())) {
                prefix = std::numeric_limits<uint64_t>::max();
            } else {
                const uint64_t pixels = static_cast<uint64_t>(std::ceil(scaled));
                prefix = prefix > std::numeric_limits<uint64_t>::max() - pixels
                    ? std::numeric_limits<uint64_t>::max()
                    : prefix + pixels;
            }
            ++staticStages;
        }
        if (staticStages == 0 || hitRate <= 0.0) continue;
        if (group.sourceFootprintPixels >
            std::numeric_limits<uint64_t>::max() / inputs.bytesPerPixel) {
            continue;
        }
        const uint64_t bytes =
            group.sourceFootprintPixels * inputs.bytesPerPixel;
        // Dimensionless ranking: expected skipped pixel-pass minus a one-frame
        // store and a persistent-byte penalty expressed in pixel equivalents.
        const double score = static_cast<double>(prefix) * hitRate -
                             static_cast<double>(group.sourceFootprintPixels) -
                             static_cast<double>(bytes) /
                                 static_cast<double>(inputs.bytesPerPixel);
        if (score <= 0.0) continue;
        candidates.push_back({
            .groupIndex = group.groupIndex,
            .afterLocalStage = staticStages,
            .prefixPixelPasses = prefix,
            .persistentBytes = bytes,
            .expectedHitRate = hitRate,
            .netScore = score,
        });
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto& lhs,
                                                       const auto& rhs) {
        if (lhs.netScore != rhs.netScore) return lhs.netScore > rhs.netScore;
        if (lhs.persistentBytes != rhs.persistentBytes) {
            return lhs.persistentBytes < rhs.persistentBytes;
        }
        return lhs.groupIndex < rhs.groupIndex;
    });
    for (const auto& candidate : candidates) {
        if (result.selected.size() >= kPuppetEffectCheckpointMaximum) break;
        if (candidate.persistentBytes >
            inputs.persistentByteBudget -
                std::min(inputs.persistentByteBudget, result.persistentBytes)) {
            continue;
        }
        result.selected.push_back(candidate);
        result.persistentBytes += candidate.persistentBytes;
    }
    result.valid = true;
    result.reason = result.selected.empty()
        ? "retained_no_promotion"
        : "checkpoint_candidates";
    return result;
}

}  // namespace SceneRuntime
