#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "PuppetSparseEffectPlan.h"

namespace SceneRuntime {

inline constexpr uint32_t kPuppetSparseEffectSchedulerAbi = 1;

struct PuppetSparseEffectWave {
    size_t passIndex = 0;
    uint8_t sourceBank = 0;
    uint8_t destinationBank = 1;
    std::vector<uint32_t> groupIndices;
    uint64_t modeledPixelPasses = 0;
};

struct PuppetSparseEffectSchedule {
    bool valid = false;
    std::string reason;
    uint32_t abiVersion = kPuppetSparseEffectSchedulerAbi;
    std::string planIdentitySha256;
    std::vector<uint32_t> dirtyGroupIndices;
    std::vector<PuppetSparseEffectWave> waves;
    // Indexed by logical execution-group position.
    std::vector<uint8_t> finalBankByGroup;
    uint64_t modeledPixelPasses = 0;
    size_t groupDraws = 0;
    size_t seedCopies = 0;
    size_t patchCopies = 0;
};

// Builds O(program waves), never O(groups x global passes) encoders. A pass can
// yield at most two waves (bank0->1 and bank1->0); each wave batches all
// compatible groups with non-overlapping footprint-union geometry.
[[nodiscard]] PuppetSparseEffectSchedule buildPuppetSparseEffectSchedule(
    const PuppetSparseEffectPlan& plan,
    const std::vector<uint32_t>& dirtyGroupIndices);

}  // namespace SceneRuntime
