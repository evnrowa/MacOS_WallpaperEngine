#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "PuppetSparseEffectPlan.h"

namespace SceneRuntime {

inline constexpr uint32_t kPuppetEffectGenerationStateAbi = 1;

struct PuppetEffectPassGenerationInputs {
    uint64_t property = 0;
    uint64_t source = 0;
    uint64_t time = 0;
    uint64_t frameTime = 0;
    uint64_t audio = 0;
    uint64_t pointer = 0;
    uint64_t history = 0;
    uint64_t namedTarget = 0;
    uint64_t media = 0;
    uint64_t visibility = 0;
    uint64_t global = 0;
    uint64_t unknown = 0;
};

struct PuppetEffectGenerationInputs {
    std::string planIdentitySha256;
    uint64_t resourceEpoch = 0;
    // Content generation, not merely the MTLTexture pointer. A renderer that
    // cannot prove source stability supplies a monotonically changing value.
    uint64_t sourceGeneration = 0;
    std::vector<PuppetEffectPassGenerationInputs> passes;
};

struct PuppetEffectGenerationSnapshot {
    bool valid = false;
    std::string reason;
    std::string planIdentitySha256;
    uint32_t abiVersion = kPuppetEffectGenerationStateAbi;
    uint64_t resourceEpoch = 0;
    uint64_t sourceGeneration = 0;
    uint64_t wholeResultTuple = 0;
    std::vector<uint64_t> passInputTuples;
    std::vector<std::vector<uint64_t>> groupPassInputTuples;
    std::vector<uint64_t> groupInputTuples;
};

// Pure structured-generation projection. Bone/object transforms are absent by
// construction: they belong to final skinning and cannot invalidate a
// texture-space effect cache.
[[nodiscard]] PuppetEffectGenerationSnapshot
buildPuppetEffectGenerationSnapshot(
    const PuppetSparseEffectPlan& plan,
    const PuppetEffectGenerationInputs& inputs);

}  // namespace SceneRuntime
