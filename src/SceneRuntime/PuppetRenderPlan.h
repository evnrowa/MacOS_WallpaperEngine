#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <vector>

#include "WallpaperEngine/Data/Model/PuppetData.h"

namespace SceneRuntime {

struct PuppetDrawSlice {
    uint32_t submeshIndex = 0;
    uint32_t indexOffset = 0;
    uint32_t indexCount = 0;

    [[nodiscard]] bool empty() const { return indexCount == 0; }
};

inline void appendPuppetDrawSlice(
    std::vector<PuppetDrawSlice>& draws,
    PuppetDrawSlice slice,
    WallpaperEngine::Data::Model::PuppetMesh::PrimitiveTopology topology) {
    if (slice.empty()) return;
    if (topology ==
            WallpaperEngine::Data::Model::PuppetMesh::PrimitiveTopology::TriangleList &&
        !draws.empty()) {
        PuppetDrawSlice& previous = draws.back();
        if (previous.indexOffset + previous.indexCount == slice.indexOffset) {
            // Adjacent palette entries can use one draw from the canonical
            // expanded index stream. Amiya's mask sources 0/1 are the
            // canonical example: 237 + 144 becomes WE's single 381-index
            // source/mask draw (EID772/EID793).
            previous.indexCount += slice.indexCount;
            return;
        }
    }
    draws.push_back(slice);
}

struct PuppetClipPassPlan {
    size_t clipGroupIndex = 0;
    PuppetDrawSlice target;
    std::vector<PuppetDrawSlice> maskSources;
};

// Engine-neutral draw plan derived entirely from parsed MDLV metadata. Metal
// owns execution, but does not reinterpret palette offsets or clipping links.
struct PuppetRenderPlan {
    bool valid = false;
    std::vector<PuppetDrawSlice> visibleMaskSources;
    std::vector<PuppetClipPassPlan> clipPasses;
    std::vector<PuppetDrawSlice> ordinarySubmeshes;
};

// Runtime route selection is a property of the parsed mesh and authored pass
// graph. It must not depend on a wallpaper name, object id, attachment name,
// or a hand-recognized compose-owner shape.
enum class PuppetRenderRoute : uint8_t {
    LegacyFallback = 0,
    DirectSceneSkin,
    TextureSpaceEffectsThenSkin,
    FinalCompositeSkin,
};

inline const char* puppetRenderRouteName(PuppetRenderRoute route) {
    switch (route) {
        case PuppetRenderRoute::DirectSceneSkin:
            return "direct_scene_skin";
        case PuppetRenderRoute::TextureSpaceEffectsThenSkin:
            return "texture_effects_then_skin";
        case PuppetRenderRoute::FinalCompositeSkin:
            return "final_composite_skin";
        case PuppetRenderRoute::LegacyFallback:
        default:
            return "legacy_fallback";
    }
}

struct PuppetRouteFacts {
    bool hasParsedMesh = false;
    bool hasOrdinaryMaterial = false;
    bool hasEffects = false;
    bool insideComposePass = false;
    bool directSceneEligible = false;
};

struct PuppetRouteDecision {
    PuppetRenderRoute route = PuppetRenderRoute::LegacyFallback;

    [[nodiscard]] bool usesFinalSkinning() const {
        return route != PuppetRenderRoute::LegacyFallback;
    }
    [[nodiscard]] bool drawsDirectlyToScene() const {
        return route == PuppetRenderRoute::DirectSceneSkin;
    }
    [[nodiscard]] bool runsTextureSpaceEffects() const {
        return route == PuppetRenderRoute::TextureSpaceEffectsThenSkin;
    }
};

inline PuppetRouteDecision buildPuppetRouteDecision(const PuppetRouteFacts& facts) {
    if (!facts.hasParsedMesh || !facts.hasOrdinaryMaterial) {
        return {};
    }
    if (facts.hasEffects) {
        return {.route = PuppetRenderRoute::TextureSpaceEffectsThenSkin};
    }
    if (!facts.insideComposePass && facts.directSceneEligible) {
        return {.route = PuppetRenderRoute::DirectSceneSkin};
    }
    return {.route = PuppetRenderRoute::FinalCompositeSkin};
}

inline PuppetDrawSlice puppetDrawSlice(
    const WallpaperEngine::Data::Model::PuppetMesh& mesh,
    uint32_t submeshIndex) {
    if (submeshIndex >= mesh.submeshes.size()) return {};
    const auto& submesh = mesh.submeshes[submeshIndex];
    return PuppetDrawSlice{
        .submeshIndex = submeshIndex,
        .indexOffset = submesh.indexOffset,
        .indexCount = submesh.indexCount,
    };
}

inline PuppetRenderPlan buildPuppetRenderPlan(
    const WallpaperEngine::Data::Model::PuppetMesh& mesh) {
    PuppetRenderPlan plan;
    if (!mesh.valid || mesh.vertices.empty() || mesh.indices.empty() ||
        mesh.submeshes.empty()) {
        return plan;
    }

    std::unordered_set<uint32_t> targetIndices;
    std::unordered_set<uint32_t> sourceIndices;
    for (size_t clipIndex = 0; clipIndex < mesh.clipGroups.size(); ++clipIndex) {
        const auto& clip = mesh.clipGroups[clipIndex];
        if (clip.targetSubmeshIndex >= mesh.submeshes.size() ||
            clip.maskSubmeshIndices.empty() ||
            !targetIndices.insert(clip.targetSubmeshIndex).second) {
            return PuppetRenderPlan{};
        }

        PuppetClipPassPlan clipPlan;
        clipPlan.clipGroupIndex = clipIndex;
        clipPlan.target = puppetDrawSlice(mesh, clip.targetSubmeshIndex);
        if (clipPlan.target.empty()) return PuppetRenderPlan{};
        for (uint32_t sourceIndex : clip.maskSubmeshIndices) {
            if (sourceIndex >= mesh.submeshes.size() ||
                sourceIndex == clip.targetSubmeshIndex) {
                return PuppetRenderPlan{};
            }
            const PuppetDrawSlice source = puppetDrawSlice(mesh, sourceIndex);
            if (source.empty()) continue;
            appendPuppetDrawSlice(clipPlan.maskSources, source, mesh.topology);
            sourceIndices.insert(sourceIndex);
        }
        if (clipPlan.maskSources.empty()) return PuppetRenderPlan{};
        plan.clipPasses.push_back(std::move(clipPlan));
    }

    for (uint32_t i = 0; i < mesh.submeshes.size(); ++i) {
        const PuppetDrawSlice slice = puppetDrawSlice(mesh, i);
        if (slice.empty() || targetIndices.contains(i)) continue;
        if (sourceIndices.contains(i)) {
            appendPuppetDrawSlice(plan.visibleMaskSources, slice, mesh.topology);
        } else {
            appendPuppetDrawSlice(plan.ordinarySubmeshes, slice, mesh.topology);
        }
    }

    plan.valid = true;
    return plan;
}

} // namespace SceneRuntime
