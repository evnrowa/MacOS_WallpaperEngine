#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#include "RuntimeEnvOptions.h"
#include "TransformResolver.h"

#include "WallpaperEngine/Logging/Log.h"

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace SceneRuntime {

bool SceneRenderer::dispatchComposeGroupForObjectCtx(
    RenderFrameContext& ctx,
    const SceneObject& obj,
    bool composeFBOEnabled,
    std::unordered_set<int>& handledComposeChildIds,
    std::unordered_set<int>& firedComposeGroups,
    const std::unordered_set<int>& activeNamedObjectAnimationIds) {
    if (!composeFBOEnabled) return false;
    if (handledComposeChildIds.contains(obj.id)) return true;

    auto& scene = *ctx.scene;
    int anchorOwnerId = -1;
    if (obj.composeLayerOwner >= 0 &&
        obj.composeLayerOwner < (int)scene.objects.size()) {
        // Adopted childless passthroughs anchor to their adopter's group
        // (projectlayer container) so they render interleaved inside it.
        anchorOwnerId = scene.objects[obj.composeLayerOwner].id;
    } else if (obj.passthrough) {
        anchorOwnerId = obj.id;
    }
    if (anchorOwnerId < 0) return false;
    if (auto onlyChild = envInt("SCENE_COMPOSELAYER_FBO_ONLY_CHILD");
        onlyChild.has_value() && obj.id != *onlyChild) {
        return false;
    }
    if (firedComposeGroups.contains(anchorOwnerId)) {
        // Anchor already fired; if this object wasn't in the handled set,
        // the group rejected FBO and the object falls through to legacy.
        return false;
    }

    auto groupIt = scene.composeGroupByOwnerId.find(anchorOwnerId);
    if (groupIt == scene.composeGroupByOwnerId.end()) return false;
    const auto& group = scene.composeGroups[groupIt->second];
    firedComposeGroups.insert(anchorOwnerId);

    static const bool kComposeFBOCache =
        envFlag("SCENE_COMPOSELAYER_FBO_CACHE", false);
    static const bool composeFBOCacheTrace =
        envFlag("SCENE_COMPOSELAYER_FBO_CACHE_TRACE", false);
    static const bool composeFBOTrace =
        envFlag("SCENE_COMPOSELAYER_FBO_TRACE", false);
    static const bool composeFBOChildStats =
        envFlag("SCENE_COMPOSELAYER_FBO_CHILD_STATS", false);
    const bool composeFBOCacheEnabled = composeFBOEnabled && kComposeFBOCache;
    const bool composeFBOChildStatsEnabled =
        composeFBOChildStats || composeFBOCacheTrace || composeFBOTrace;

    bool composeCacheEligible = false;
    uint64_t composeCacheHashValue = 0;
    if (composeFBOCacheEnabled) {
        composeCacheHashValue = admitComposeGroupCacheCtx(
            ctx, group, activeNamedObjectAnimationIds);
        composeCacheEligible = composeCacheHashValue != 0;
    }

    auto childHasTemporalInputs = [&](const SceneObject& child) {
        return preparedObjectHasTemporalDynamicInputs(
            scene, child, *ctx.transformResolver);
    };
    std::vector<int> renderedComposeChildIds;
    if (composeFBOCacheTrace || composeFBOTrace) {
        int candidateTemporalChildren = 0;
        int candidateStaticChildren = 0;
        for (int childId : group.childIds) {
            auto childIt = ctx.renderObjectIndexById->find(childId);
            if (childIt == ctx.renderObjectIndexById->end()) continue;
            const SceneObject& child = scene.objects[childIt->second];
            if (childHasTemporalInputs(child)) {
                candidateTemporalChildren++;
            } else {
                candidateStaticChildren++;
            }
        }
        sLog.out("[ComposeGroupFBO] child_dynamics id=", anchorOwnerId,
                 " static=", candidateStaticChildren,
                 " temporal=", candidateTemporalChildren);
    }

    if (!renderComposeGroupCtx(ctx, group, composeCacheEligible,
                               composeCacheHashValue,
                               &renderedComposeChildIds)) {
        return false;
    }

    const bool fullGroupHandled =
        renderedComposeChildIds.empty() ||
        renderedComposeChildIds.size() == group.childIds.size();
    const auto& handledIds = renderedComposeChildIds.empty()
        ? group.childIds
        : renderedComposeChildIds;
    if (composeFBOChildStatsEnabled) {
        int handledTemporalChildren = 0;
        int handledStaticChildren = 0;
        for (int childId : handledIds) {
            auto childIt = ctx.renderObjectIndexById->find(childId);
            if (childIt == ctx.renderObjectIndexById->end()) continue;
            const SceneObject& child = scene.objects[childIt->second];
            if (childHasTemporalInputs(child)) {
                handledTemporalChildren++;
            } else {
                handledStaticChildren++;
            }
        }
        ctx.frameStats.composeTemporalChildren += handledTemporalChildren;
        ctx.frameStats.composeStaticChildren += handledStaticChildren;
    }
    for (int childId : handledIds) {
        handledComposeChildIds.insert(childId);
    }
    if (group.composeOwnerIndex >= 0 &&
        group.composeOwnerIndex < (int)scene.objects.size()) {
        const SceneObject& owner = scene.objects[group.composeOwnerIndex];
        if (fullGroupHandled) handledComposeChildIds.insert(owner.id);
    }
    return true;
}

} // namespace SceneRuntime
