#include "PuppetEffectGenerationState.h"

#include <cstring>

namespace SceneRuntime {
namespace {

class StableHash64 {
  public:
    void bytes(const void* data, size_t size) {
        const auto* value = static_cast<const uint8_t*>(data);
        for (size_t index = 0; index < size; ++index) {
            m_value ^= value[index];
            m_value *= 1099511628211ull;
        }
    }

    template <typename T>
    void value(const T& item) {
        bytes(&item, sizeof(item));
    }

    void string(const std::string& item) {
        const uint64_t size = item.size();
        value(size);
        if (!item.empty()) bytes(item.data(), item.size());
    }

    [[nodiscard]] uint64_t finish() const noexcept { return m_value; }

  private:
    uint64_t m_value = 1469598103934665603ull;
};

uint64_t passTuple(uint32_t mask,
                   const PuppetEffectPassGenerationInputs& input) {
    StableHash64 hash;
    hash.value(mask);
    const auto add = [&](uint32_t bit, uint64_t value) {
        if ((mask & bit) != 0) {
            hash.value(bit);
            hash.value(value);
        }
    };
    add(PuppetEffectTemporalDependencyProperty, input.property);
    add(PuppetEffectTemporalDependencySource, input.source);
    add(PuppetEffectTemporalDependencyTime, input.time);
    add(PuppetEffectTemporalDependencyFrameTime, input.frameTime);
    add(PuppetEffectTemporalDependencyAudio, input.audio);
    add(PuppetEffectTemporalDependencyPointer, input.pointer);
    add(PuppetEffectTemporalDependencyHistory, input.history);
    add(PuppetEffectTemporalDependencyNamedTarget, input.namedTarget);
    add(PuppetEffectTemporalDependencyMedia, input.media);
    add(PuppetEffectTemporalDependencyVisibility, input.visibility);
    add(PuppetEffectTemporalDependencyGlobal, input.global);
    add(PuppetEffectTemporalDependencyUnknown, input.unknown);
    return hash.finish();
}

}  // namespace

PuppetEffectGenerationSnapshot buildPuppetEffectGenerationSnapshot(
    const PuppetSparseEffectPlan& plan,
    const PuppetEffectGenerationInputs& inputs) {
    PuppetEffectGenerationSnapshot result;
    result.planIdentitySha256 = inputs.planIdentitySha256;
    result.resourceEpoch = inputs.resourceEpoch;
    result.sourceGeneration = inputs.sourceGeneration;
    if (!plan.supported || plan.identitySha256.size() != 64) {
        result.reason = "plan_unsupported";
        return result;
    }
    if (inputs.planIdentitySha256 != plan.identitySha256) {
        result.reason = "plan_identity_mismatch";
        return result;
    }
    if (inputs.passes.size() != plan.passes.size()) {
        result.reason = "pass_generation_shape_mismatch";
        return result;
    }

    result.passInputTuples.reserve(plan.passes.size());
    for (size_t passIndex = 0; passIndex < plan.passes.size(); ++passIndex) {
        result.passInputTuples.push_back(passTuple(
            plan.passes[passIndex].temporalDependencies,
            inputs.passes[passIndex]));
    }

    result.groupPassInputTuples.reserve(plan.groups.size());
    result.groupInputTuples.reserve(plan.groups.size());
    StableHash64 whole;
    whole.string(plan.identitySha256);
    whole.value(inputs.resourceEpoch);
    whole.value(inputs.sourceGeneration);
    for (const auto& group : plan.groups) {
        StableHash64 hash;
        hash.string(plan.identitySha256);
        hash.value(inputs.resourceEpoch);
        hash.value(inputs.sourceGeneration);
        hash.value(group.groupIndex);
        std::vector<uint64_t> local;
        for (const size_t passIndex : group.passIndices) {
            if (passIndex >= plan.logicalSparsePrefixEndPassIndex) break;
            if (passIndex >= result.passInputTuples.size()) {
                result.reason = "group_pass_generation_shape_mismatch";
                result.groupPassInputTuples.clear();
                result.groupInputTuples.clear();
                return result;
            }
            local.push_back(result.passInputTuples[passIndex]);
            hash.value(passIndex);
            hash.value(result.passInputTuples[passIndex]);
        }
        const uint64_t tuple = hash.finish();
        result.groupPassInputTuples.push_back(std::move(local));
        result.groupInputTuples.push_back(tuple);
        whole.value(group.groupIndex);
        whole.value(tuple);
    }
    result.wholeResultTuple = whole.finish();
    result.valid = true;
    result.reason = "valid";
    return result;
}

}  // namespace SceneRuntime
