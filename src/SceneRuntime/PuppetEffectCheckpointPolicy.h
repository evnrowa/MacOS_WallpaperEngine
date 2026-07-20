#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "PuppetSparseEffectPlan.h"

namespace SceneRuntime {

inline constexpr uint32_t kPuppetEffectCheckpointPolicyAbi = 1;
inline constexpr size_t kPuppetEffectCheckpointMaximum = 2;

struct PuppetEffectCheckpointCandidate {
    uint32_t groupIndex = 0;
    size_t afterLocalStage = 0;
    uint64_t prefixPixelPasses = 0;
    uint64_t persistentBytes = 0;
    double expectedHitRate = 0.0;
    double netScore = 0.0;
};

struct PuppetEffectCheckpointPolicyInputs {
    uint64_t bytesPerPixel = 4;
    uint64_t persistentByteBudget = 0;
    // Indexed by execution group. Unknown hit rate is zero and therefore
    // cannot manufacture a checkpoint admission.
    std::vector<double> expectedStaticPrefixHitRate;
};

struct PuppetEffectCheckpointPolicy {
    bool valid = false;
    std::string reason;
    uint32_t abiVersion = kPuppetEffectCheckpointPolicyAbi;
    std::vector<PuppetEffectCheckpointCandidate> selected;
    uint64_t persistentBytes = 0;
};

[[nodiscard]] PuppetEffectCheckpointPolicy
buildPuppetEffectCheckpointPolicy(
    const PuppetSparseEffectPlan& plan,
    const PuppetEffectCheckpointPolicyInputs& inputs);

}  // namespace SceneRuntime
