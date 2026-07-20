// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

namespace Metal {

// P5b started with an all-particle, topmost slice. P5c generalizes that rule to
// the largest compatible suffix in the authored (sceneIndex,id) painter order.
// An unsafe or interleaved particle stays in the base pass; only particles that
// are provably later than every image and every unsplit particle may move to
// the post-Temporal/FI display pass.
enum class TemporalTransientSplitBlockReason : std::uint8_t {
    None = 0,
    NotRequested,
    RendererUnavailable,
    NoParticles,
    InterleavedWithImageContent,
    ScriptContentPresent,
    VideoContentPresent,
    SceneBloomPresent,
    UnsupportedParticleRendering,
};

inline const char* temporalTransientSplitBlockReasonName(
    TemporalTransientSplitBlockReason reason) {
    switch (reason) {
        case TemporalTransientSplitBlockReason::None: return "none";
        case TemporalTransientSplitBlockReason::NotRequested:
            return "not-requested";
        case TemporalTransientSplitBlockReason::RendererUnavailable:
            return "renderer-unavailable";
        case TemporalTransientSplitBlockReason::NoParticles:
            return "no-particles";
        case TemporalTransientSplitBlockReason::InterleavedWithImageContent:
            return "interleaved-with-image-content";
        case TemporalTransientSplitBlockReason::ScriptContentPresent:
            return "script-content-present";
        case TemporalTransientSplitBlockReason::VideoContentPresent:
            return "video-content-present";
        case TemporalTransientSplitBlockReason::SceneBloomPresent:
            return "scene-bloom-present";
        case TemporalTransientSplitBlockReason::UnsupportedParticleRendering:
            return "unsupported-particle-rendering";
    }
    return "unknown";
}

struct TemporalTransientSplitFacts {
    bool requested = false;
    bool rendererAvailable = false;
    std::uint32_t particleSystems = 0;
    std::uint32_t pointerLinkedParticleSystems = 0;
    int minimumParticleSceneIndex = std::numeric_limits<int>::max();
    int maximumImageSceneIndex = std::numeric_limits<int>::min();
    std::uint32_t modelObjects = 0;
    std::uint32_t composeGroups = 0;
    std::uint32_t capturedScripts = 0;
    std::uint32_t crossLayerRiskScripts = 0;
    std::uint32_t scriptBoundParticleSystems = 0;
    // True only when an authored script can address scene-global/layer
    // topology. Scripts confined to thisObject/thisLayer on an image remain
    // in the base pass and do not globally poison a later particle suffix.
    bool scriptContentPresent = false;
    bool videoContentPresent = false;
    bool sceneBloomPresent = false;
    // First slice rejects paths that would need a scene-color snapshot,
    // depth/camera attachment, lighting state, or compose-local processing.
    std::uint32_t unsupportedParticleSystems = 0;
};

// The runtime exposes cross-layer mutation through thisScene/getLayer and can
// synthesize the same access through global/eval helpers.  Keep this detector
// deliberately lexical and conservative: false means the script can only
// mutate its bound host through the supported authoring surface. A script
// bound directly to a particle is handled separately as a per-particle fact.
[[nodiscard]] inline bool temporalTransientScriptHasCrossLayerRisk(
    std::string_view source) {
    constexpr std::array<std::string_view, 11> kRiskTokens{
        "thisScene",
        "getLayer",
        "enumerateLayers",
        "createLayer",
        "destroyLayer",
        "sortLayer",
        "setCameraTransforms",
        "__makeHost",
        "globalThis",
        "eval",
        "Function",
    };
    return std::any_of(
        kRiskTokens.begin(), kRiskTokens.end(),
        [&](std::string_view token) {
            return source.find(token) != std::string_view::npos;
        });
}

struct TemporalTransientParticleFacts {
    int id = -1;
    int sceneIndex = std::numeric_limits<int>::min();
    bool lateOverlayCompatible = false;
    bool pointerLinked = false;
};

struct TemporalTransientSplitPlan {
    bool requested = false;
    bool active = false;
    TemporalTransientSplitBlockReason blockReason =
        TemporalTransientSplitBlockReason::NotRequested;
    std::uint32_t particleSystems = 0;
    std::uint32_t unsupportedParticleSystems = 0;
    std::uint32_t historyParticleSystems = 0;
    std::uint32_t lateOverlayParticleSystems = 0;
    std::uint32_t lateOverlayPointerLinkedParticleSystems = 0;
    // Sorted by id for allocation-free binary-search membership on every
    // render tick. Authored painter order is reconstructed from SceneRuntime.
    std::vector<int> lateOverlayParticleIds;

    [[nodiscard]] bool hasLateOverlay() const {
        return active && !lateOverlayParticleIds.empty();
    }

    // When true, the base color contains no particle contribution.  The
    // particle source is therefore absent from Temporal/FI history rather than
    // incorrectly described by zero motion.
    [[nodiscard]] bool isolatesParticleHistory() const {
        return hasLateOverlay() && historyParticleSystems == 0;
    }
};

[[nodiscard]] inline TemporalTransientSplitPlan
planTemporalTransientSplit(
    const TemporalTransientSplitFacts& facts,
    std::span<const TemporalTransientParticleFacts> particles) {
    TemporalTransientSplitPlan plan{
        .requested = facts.requested,
        .active = false,
        .blockReason = TemporalTransientSplitBlockReason::NotRequested,
        .particleSystems = facts.particleSystems,
        .unsupportedParticleSystems = facts.unsupportedParticleSystems,
        .historyParticleSystems = facts.particleSystems,
    };
    if (!facts.requested) return plan;
    if (!facts.rendererAvailable) {
        plan.blockReason =
            TemporalTransientSplitBlockReason::RendererUnavailable;
        return plan;
    }
    if (facts.particleSystems == 0) {
        plan.blockReason = TemporalTransientSplitBlockReason::NoParticles;
        return plan;
    }
    // Models render before the 2-D object/particle painter phase, and compose
    // groups occupy image-object slots inside that phase.  A selected particle
    // suffix is strictly later than every image and every retained particle,
    // so the mere presence of either subsystem does not change its painter
    // order.  Particle paths that actually depend on compose-local state,
    // perspective/camera state, lighting, or another particle are rejected by
    // TemporalTransientParticleFacts instead of globally blocking the scene.
    if (facts.scriptContentPresent) {
        plan.blockReason =
            TemporalTransientSplitBlockReason::ScriptContentPresent;
        return plan;
    }
    if (facts.videoContentPresent) {
        plan.blockReason =
            TemporalTransientSplitBlockReason::VideoContentPresent;
        return plan;
    }
    if (facts.sceneBloomPresent) {
        plan.blockReason =
            TemporalTransientSplitBlockReason::SceneBloomPresent;
        return plan;
    }
    std::vector<TemporalTransientParticleFacts> ordered(
        particles.begin(), particles.end());
    std::sort(
        ordered.begin(), ordered.end(),
        [](const auto& lhs, const auto& rhs) {
            if (lhs.sceneIndex != rhs.sceneIndex) {
                return lhs.sceneIndex < rhs.sceneIndex;
            }
            return lhs.id < rhs.id;
        });

    bool suffixBlockedByUnsupportedParticle = false;
    for (auto it = ordered.rbegin(); it != ordered.rend(); ++it) {
        if (it->sceneIndex <= facts.maximumImageSceneIndex) break;
        if (!it->lateOverlayCompatible) {
            suffixBlockedByUnsupportedParticle = true;
            break;
        }
        plan.lateOverlayParticleIds.push_back(it->id);
        if (it->pointerLinked) {
            plan.lateOverlayPointerLinkedParticleSystems =
                plan.lateOverlayPointerLinkedParticleSystems ==
                        std::numeric_limits<std::uint32_t>::max()
                    ? plan.lateOverlayPointerLinkedParticleSystems
                    : plan.lateOverlayPointerLinkedParticleSystems + 1u;
        }
    }
    if (plan.lateOverlayParticleIds.empty()) {
        plan.blockReason = suffixBlockedByUnsupportedParticle
            ? TemporalTransientSplitBlockReason::UnsupportedParticleRendering
            : TemporalTransientSplitBlockReason::InterleavedWithImageContent;
        return plan;
    }

    std::sort(plan.lateOverlayParticleIds.begin(),
              plan.lateOverlayParticleIds.end());
    plan.lateOverlayParticleIds.erase(
        std::unique(plan.lateOverlayParticleIds.begin(),
                    plan.lateOverlayParticleIds.end()),
        plan.lateOverlayParticleIds.end());
    plan.lateOverlayParticleSystems =
        static_cast<std::uint32_t>(std::min<std::size_t>(
            plan.lateOverlayParticleIds.size(),
            std::numeric_limits<std::uint32_t>::max()));
    plan.historyParticleSystems =
        plan.lateOverlayParticleSystems >= plan.particleSystems
            ? 0u
            : plan.particleSystems - plan.lateOverlayParticleSystems;

    plan.active = true;
    plan.blockReason = TemporalTransientSplitBlockReason::None;
    return plan;
}

} // namespace Metal
