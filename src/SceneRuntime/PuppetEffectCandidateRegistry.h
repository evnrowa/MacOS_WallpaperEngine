#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace SceneRuntime {

enum class PuppetEffectCandidateQuality : uint8_t {
    Exact = 0,
    BoundedQuality,
};

enum class PuppetEffectCandidatePromotion : uint8_t {
    Rejected = 0,
    ExperimentalOptIn,
    Default,
};

struct PuppetEffectCandidate {
    std::string_view id;
    std::string_view planIdentitySha256;
    PuppetEffectCandidateQuality quality =
        PuppetEffectCandidateQuality::Exact;
    PuppetEffectCandidatePromotion promotion =
        PuppetEffectCandidatePromotion::Rejected;
    std::string_view qualityGateVersion;
    std::string_view rollbackId;
    uint32_t runtimePlanAbi = 0;
    uint32_t batchSize = 1;
    int coordinateQuantization = 0;
};

inline constexpr std::string_view kPuppetEffectCandidateRegistrySchema =
    "scene_macos.puppet-effect-candidate-registry.v1";

// Runtime-authoritative checked-in registry.  An entry is intentionally tied
// to the complete immutable plan identity rather than a wallpaper/object name.
// The only v1 production-corpus hit is bounded by one BGRA8 LSB and lacks a
// second-hardware proof, so it never becomes an engine-level Default candidate.
// The macOS app may still admit it through its visible Experimental setting;
// that product policy is intentionally separate from this registry promotion.
inline constexpr std::array<PuppetEffectCandidate, 1>
    kPuppetEffectCandidates = {{
        {
            .id = "puec-elaina-plan-v2-bounded-v1",
            .planIdentitySha256 =
                "4de06edc500274953444edc178ca61069602db75d156cb5ffc796200fc19b886",
            .quality = PuppetEffectCandidateQuality::BoundedQuality,
            .promotion = PuppetEffectCandidatePromotion::ExperimentalOptIn,
            .qualityGateVersion = "PUEC-BGRA8-BOUNDED-v1",
            .rollbackId =
                "unset:SCENE_PUPPET_UV_ISLAND_COMPACTION",
            .runtimePlanAbi = 2,
            .batchSize = 8,
            .coordinateQuantization = 0,
        },
    }};

[[nodiscard]] inline std::optional<PuppetEffectCandidate>
findPuppetEffectCandidate(std::string_view planIdentitySha256) noexcept {
    for (const auto& candidate : kPuppetEffectCandidates) {
        if (candidate.planIdentitySha256 == planIdentitySha256) {
            return candidate;
        }
    }
    return std::nullopt;
}

[[nodiscard]] inline bool puppetEffectCandidateEnabledByDefault(
    const PuppetEffectCandidate& candidate) noexcept {
    return candidate.promotion == PuppetEffectCandidatePromotion::Default &&
           candidate.quality == PuppetEffectCandidateQuality::Exact;
}

}  // namespace SceneRuntime
