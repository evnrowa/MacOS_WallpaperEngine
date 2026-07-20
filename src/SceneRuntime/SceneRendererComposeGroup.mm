#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#include "Metal/RenderTargetPool.h"
#include "Metal/SignpostScope.h"
#include "PuppetPipeline.h"
#include "SceneCameraMatrices.h"
#include "TransformResolver.h"
#include "SceneRendererHelpers.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace SceneRuntime {

namespace {

static glm::vec2 visibleViewportOriginScene(const RenderFrameContext& ctx) {
    return ::SceneRuntime::visibleViewportOriginScene(ctx.orthoSize, ctx.orthoSafe);
}

static glm::vec2 scenePointToVisibleViewport(const RenderFrameContext& ctx, glm::vec2 p) {
    return ::SceneRuntime::scenePointToVisibleViewport(p, ctx.orthoSize, ctx.orthoSafe);
}

static bool composeFboProfileEnabled() {
    static const bool enabled = envFlag("SCENE_COMPOSELAYER_FBO_PROFILE", false);
    return enabled;
}

static bool rtNameIsLayerCompositeDependency(const std::string& name) {
    static constexpr std::string_view kPrefix = "_rt_imageLayerComposite_";
    return name.size() > kPrefix.size() &&
           std::string_view(name).substr(0, kPrefix.size()) == kPrefix;
}

static bool passUsesLayerCompositeDependency(const ScenePass& pass) {
    if (pass.source.has_value() && rtNameIsLayerCompositeDependency(*pass.source)) {
        return true;
    }
    for (const auto& tex : pass.textures) {
        if (rtNameIsLayerCompositeDependency(tex.name)) return true;
    }
    for (const auto& [slot, name] : pass.binds) {
        (void)slot;
        if (rtNameIsLayerCompositeDependency(name)) return true;
    }
    return false;
}

static bool passIsMaskLikeEffect(const ScenePass& pass) {
    if (pass.type == PassType::Swap) return true;
    return pass.shaderName.find("clipping_mask") != std::string::npos ||
           pass.shaderName.find("opacity") != std::string::npos;
}

} // namespace

struct SceneRenderer::ComposeGroupPlan {
    const SceneRuntime::ComposeGroup* group = nullptr;
    const SceneObject* owner = nullptr;
    std::vector<int>* renderedChildIds = nullptr;
    bool cacheEligible = false;
    uint64_t cacheHash = 0;
    bool handled = false;

    bool composeTrace = false;
    bool ownerEffectsEnabled = false;
    bool ownerPassesAllowed = false;
    bool projectLayerContainerOwner = false;
    bool ownerLocalRt = false;
    bool ownerColorBlendComposite = false;
    bool partialChildFilter = false;
    bool useFullGroupBounds = false;
    std::vector<int> fboChildIds;
    ResolvedTransform composeResolved{};

    glm::vec2 composeSceneTopLeft{0.0f};
    glm::vec2 composeSize{0.0f};
    glm::mat3 ownerLocalRtWorldMatrixYUp{1.0f};
    bool ownerLocalRtWorldMatrixAuthoritative = false;
    std::string primaryName;
    id<MTLTexture> composePrimary = nil;
    id<MTLTexture> composeSecondary = nil;
    int composeTexW = 0;
    int composeTexH = 0;
    float ownerRotRadZ = 0.0f;
    glm::vec2 ownerScaleXY{1.0f};
    bool dumpComposeRt = false;
    int dumpComposeRtIndex = 0;

    id<MTLTexture> composeResult = nil;
    bool composeHasContent = false;
    id<MTLTexture> composeMotionTexture = nil;
    id<MTLTexture> composeMotionCoverageTexture = nil;
    bool composeHasMotionOutput = false;
    bool composeHasMotionCoverage = false;

    void markRenderedSubset() const {
        if (renderedChildIds && partialChildFilter) {
            *renderedChildIds = fboChildIds;
        }
    }
};

// ─── Compose layer FBO (experimental, SCENE_COMPOSELAYER_FBO=1) ─────────────

bool SceneRenderer::evaluatedObjectBoundsCtx(const RenderFrameContext& ctx,
                                             int objectId,
                                             glm::vec2& outTL,
                                             glm::vec2& outBR) const {
    const EvaluatedLayerNode* node = ctx.evaluatedScene->findNode(objectId);
    if (!node) return false;
    const auto& geometry = node->geometry;
    if (geometry.objSize.x <= 0.0f || geometry.objSize.y <= 0.0f) return false;
    const glm::vec2 size = geometry.restoreAutosizeCanvas
        ? geometry.logicalSize
        : geometry.objSize;
    const glm::vec2 scaled(size.x * node->transform.worldScale.x,
                           size.y * node->transform.worldScale.y);
    const glm::vec2 halfAbs(std::abs(scaled.x) * 0.5f,
                            std::abs(scaled.y) * 0.5f);
    outTL = geometry.authoredOriginScreen - halfAbs;
    outBR = geometry.authoredOriginScreen + halfAbs;
    return true;
}

uint64_t SceneRenderer::admitComposeGroupCacheCtx(
    RenderFrameContext& ctx,
    const SceneRuntime::ComposeGroup& group,
    const std::unordered_set<int>& activeNamedObjectAnimationIds) {
    auto& scene = *ctx.scene;
    static const bool composeFBOCacheForce =
        envFlag("SCENE_COMPOSELAYER_FBO_CACHE_FORCE", false);
    static const bool composeFBOCacheTrace =
        envFlag("SCENE_COMPOSELAYER_FBO_CACHE_TRACE", false);
    std::string rejectReason;

    auto computeHash = [&]() -> uint64_t {
        auto reject = [&](const std::string& reason) -> uint64_t {
            rejectReason = reason;
            return 0;
        };
        auto hashCombineBytes = [&](uint64_t& hash, const void* data, size_t len) {
            if (!data || len == 0) return;
            const uint64_t part = fnv1a64(data, len);
            hash ^= part + 0x9e3779b97f4a7c15ull + (hash << 6) + (hash >> 2);
        };
        auto hashCombineString = [&](uint64_t& hash, const std::string& value) {
            hashCombineBytes(hash, value.data(), value.size());
        };
        auto hashPass = [&](uint64_t& hash, const ScenePass& pass) {
            hashCombineString(hash, pass.shaderName);
            hashCombineBytes(hash, &pass.type, sizeof(pass.type));
            hashCombineBytes(hash, &pass.blending, sizeof(pass.blending));
            if (pass.source.has_value()) hashCombineString(hash, *pass.source);
            if (pass.target.has_value()) hashCombineString(hash, *pass.target);
            for (const auto& binding : pass.textures) {
                hashCombineBytes(hash, &binding.index, sizeof(binding.index));
                hashCombineString(hash, binding.name);
                hashCombineString(hash, binding.fallbackName);
            }
            for (const auto& [slot, name] : pass.binds) {
                hashCombineBytes(hash, &slot, sizeof(slot));
                hashCombineString(hash, name);
            }
        };
        auto hashObject = [&](uint64_t& hash, const SceneObject& object) {
            const ResolvedTransform resolved =
                ctx.transformResolver->resolveObjectTransform(object);
            const bool isVisible =
                ctx.transformResolver->resolveObjectVisible(object) ||
                activeNamedObjectAnimationIds.contains(object.id);
            const float alpha = floatFromSetting(object.alpha).value_or(1.0f);
            const glm::vec4 color = evalObjectColor4(object);

            hashCombineBytes(hash, &object.id, sizeof(object.id));
            hashCombineBytes(hash, &object.sceneIndex, sizeof(object.sceneIndex));
            hashCombineString(hash, object.name);
            hashCombineBytes(hash, &isVisible, sizeof(isVisible));
            hashCombineBytes(hash, &resolved.origin, sizeof(resolved.origin));
            hashCombineBytes(hash, &resolved.scale, sizeof(resolved.scale));
            hashCombineBytes(hash, &resolved.anglesDeg, sizeof(resolved.anglesDeg));
            hashCombineBytes(hash, &alpha, sizeof(alpha));
            hashCombineBytes(hash, &color, sizeof(color));
            hashCombineBytes(hash, &object.size, sizeof(object.size));
            hashCombineBytes(hash, &object.cropOffset, sizeof(object.cropOffset));
            hashCombineBytes(hash, &object.fullscreen, sizeof(object.fullscreen));
            hashCombineBytes(hash, &object.solidLayer, sizeof(object.solidLayer));
            hashCombineBytes(hash, &object.autosize, sizeof(object.autosize));
            hashCombineBytes(hash, &object.colorBlendMode, sizeof(object.colorBlendMode));
            hashCombineBytes(hash, &object.textLayer, sizeof(object.textLayer));
            if (object.textLayer) {
                hashCombineString(hash, object.text);
                hashCombineString(hash, object.textFont);
                hashCombineBytes(hash, &object.textPointSize, sizeof(object.textPointSize));
                hashCombineBytes(hash, &object.textPadding, sizeof(object.textPadding));
                hashCombineBytes(hash, &object.textLimitWidth, sizeof(object.textLimitWidth));
                hashCombineBytes(hash, &object.textLimitUseEllipsis,
                                 sizeof(object.textLimitUseEllipsis));
                hashCombineBytes(hash, &object.textBlockAlign, sizeof(object.textBlockAlign));
                hashCombineBytes(hash, &object.textMaxWidth, sizeof(object.textMaxWidth));
                hashCombineBytes(hash, &object.textMaxRows, sizeof(object.textMaxRows));
                hashCombineString(hash, object.textAnchor);
                hashCombineString(hash, object.textHorizontalAlign);
                hashCombineString(hash, object.textVerticalAlign);
                hashCombineString(hash, object.textDepthTest);
                hashCombineBytes(hash, &object.textOpaqueBackground,
                                 sizeof(object.textOpaqueBackground));
                hashCombineBytes(hash, &object.textBackgroundColor,
                                 sizeof(object.textBackgroundColor));
            }
            for (const auto& pass : object.materialPasses) hashPass(hash, pass);
            for (const auto& pass : object.effectPasses) {
                if (!scenePassEffectVisible(pass)) continue;
                hashPass(hash, pass);
            }
        };
        auto hashEvaluatedNode = [&](uint64_t& hash, int objectId) {
            const EvaluatedLayerNode* node = ctx.evaluatedScene->findNode(objectId);
            const bool hasNode = node != nullptr;
            hashCombineBytes(hash, &hasNode, sizeof(hasNode));
            if (!node) return;

            hashCombineBytes(hash, &node->id, sizeof(node->id));
            hashCombineBytes(hash, &node->parentId, sizeof(node->parentId));
            hashCombineBytes(hash, &node->sceneIndex, sizeof(node->sceneIndex));
            hashCombineBytes(hash, &node->kind, sizeof(node->kind));
            hashCombineString(hash, node->name);
            hashCombineBytes(hash, &node->local.origin, sizeof(node->local.origin));
            hashCombineBytes(hash, &node->local.scale, sizeof(node->local.scale));
            hashCombineBytes(hash, &node->local.anglesDeg, sizeof(node->local.anglesDeg));
            hashCombineBytes(hash, &node->local.visible, sizeof(node->local.visible));
            hashCombineBytes(hash, &node->local.alpha, sizeof(node->local.alpha));
            hashCombineBytes(hash, &node->local.color, sizeof(node->local.color));
            hashCombineBytes(hash, &node->transform.authoritative,
                             sizeof(node->transform.authoritative));
            hashCombineBytes(hash, &node->transform.attachmentResolved,
                             sizeof(node->transform.attachmentResolved));
            hashCombineBytes(hash, &node->transform.worldOrigin,
                             sizeof(node->transform.worldOrigin));
            hashCombineBytes(hash, &node->transform.worldScale,
                             sizeof(node->transform.worldScale));
            hashCombineBytes(hash, &node->transform.worldAnglesDeg,
                             sizeof(node->transform.worldAnglesDeg));
            hashCombineBytes(hash, &node->flags.visible, sizeof(node->flags.visible));
            hashCombineBytes(hash, &node->flags.usesAttachmentSpace,
                             sizeof(node->flags.usesAttachmentSpace));
            hashCombineBytes(hash, &node->flags.usesNodeRootedYBasis,
                             sizeof(node->flags.usesNodeRootedYBasis));
            hashCombineBytes(hash, &node->inherited.parallaxDepth,
                             sizeof(node->inherited.parallaxDepth));
            const auto& geometry = node->geometry;
            hashCombineBytes(hash, &geometry.objSize, sizeof(geometry.objSize));
            hashCombineBytes(hash, &geometry.croppedSize, sizeof(geometry.croppedSize));
            hashCombineBytes(hash, &geometry.logicalSize, sizeof(geometry.logicalSize));
            hashCombineBytes(hash, &geometry.visibleOffsetInLogical,
                             sizeof(geometry.visibleOffsetInLogical));
            hashCombineBytes(hash, &geometry.authoredOriginScreen,
                             sizeof(geometry.authoredOriginScreen));
            hashCombineBytes(hash, &geometry.restoreAutosizeCanvas,
                             sizeof(geometry.restoreAutosizeCanvas));
            hashCombineBytes(hash, &geometry.restoreAutosizeFinalQuad,
                             sizeof(geometry.restoreAutosizeFinalQuad));
            hashCombineBytes(hash, &geometry.useAspectFit, sizeof(geometry.useAspectFit));
            hashCombineBytes(hash, &geometry.aspectFitScale,
                             sizeof(geometry.aspectFitScale));
            hashCombineBytes(hash, &geometry.aspectFitOffset,
                             sizeof(geometry.aspectFitOffset));
        };

        if (group.composeOwnerIndex < 0 ||
            group.composeOwnerIndex >= (int)scene.objects.size()) {
            return reject("invalid_owner");
        }
        const SceneObject& owner = scene.objects[group.composeOwnerIndex];
        std::unordered_set<int> groupObjectIds;
        groupObjectIds.reserve(group.childIds.size() + 1);
        groupObjectIds.insert(owner.id);
        for (int childId : group.childIds) groupObjectIds.insert(childId);

        int firstOrderIndex = -1;
        for (size_t i = 0; i < ctx.renderOrder.size(); ++i) {
            if (ctx.renderOrder[i] && groupObjectIds.contains(ctx.renderOrder[i]->id)) {
                firstOrderIndex = (int)i;
                break;
            }
        }
        if (firstOrderIndex < 0) return reject("no_render_order_anchor");

        glm::vec2 groupTL(std::numeric_limits<float>::max());
        glm::vec2 groupBR(std::numeric_limits<float>::lowest());
        int boundedChildCount = 0;
        for (int childId : group.childIds) {
            glm::vec2 childTL(0.0f), childBR(0.0f);
            if (!evaluatedObjectBoundsCtx(ctx, childId, childTL, childBR)) continue;
            groupTL = glm::min(groupTL, childTL);
            groupBR = glm::max(groupBR, childBR);
            boundedChildCount++;
        }
        if (boundedChildCount == 0) return reject("no_bounded_children");
        constexpr float kComposeCacheGuardBand = 16.0f;
        groupTL -= glm::vec2(kComposeCacheGuardBand);
        groupBR += glm::vec2(kComposeCacheGuardBand);

        auto boundsIntersect = [](const glm::vec2& aTL,
                                  const glm::vec2& aBR,
                                  const glm::vec2& bTL,
                                  const glm::vec2& bBR) {
            return aTL.x < bBR.x && aBR.x > bTL.x &&
                   aTL.y < bBR.y && aBR.y > bTL.y;
        };
        auto priorObjectAffectsGroup = [&](const SceneObject& prior) {
            if (prior.passthrough) return !prior.effectPasses.empty();
            glm::vec2 priorTL(0.0f), priorBR(0.0f);
            if (!evaluatedObjectBoundsCtx(ctx, prior.id, priorTL, priorBR)) return true;
            return boundsIntersect(priorTL, priorBR, groupTL, groupBR);
        };

        const int firstGroupSceneIndex = ctx.renderOrder[(size_t)firstOrderIndex]
            ? ctx.renderOrder[(size_t)firstOrderIndex]->sceneIndex
            : std::numeric_limits<int>::min();
        if (ctx.hasVisibleParticles) {
            for (const auto& particle : scene.particles) {
                const bool particleVisible = ctx.transformResolver
                    ? ctx.transformResolver->resolveParticleVisible(particle)
                    : boolFromSetting(particle.visible).value_or(true);
                if (!composeFBOCacheForce && particleVisible &&
                    particle.sceneIndex < firstGroupSceneIndex) {
                    return reject("particle_before_group=" +
                                  std::to_string(particle.sceneIndex));
                }
            }
        }

        for (int i = 0; i < firstOrderIndex; ++i) {
            const SceneObject* prior = ctx.renderOrder[(size_t)i];
            if (prior && !priorObjectAffectsGroup(*prior)) continue;
            if (!composeFBOCacheForce && prior &&
                preparedObjectHasTemporalDynamicInputs(
                    scene, *prior, *ctx.transformResolver)) {
                return reject("temporal_background_obj=" + std::to_string(prior->id));
            }
        }
        for (int childId : group.childIds) {
            auto it = ctx.renderObjectIndexById->find(childId);
            if (it == ctx.renderObjectIndexById->end()) continue;
            const SceneObject& child = scene.objects[it->second];
            if (!composeFBOCacheForce &&
                preparedObjectHasTemporalDynamicInputs(
                    scene, child, *ctx.transformResolver)) {
                return reject("temporal_child=" + std::to_string(child.id));
            }
        }

        uint64_t hash = 0xcbf29ce484222325ull;
        if (composeFBOCacheForce) {
            // Profiling-only upper-bound mode intentionally ignores temporal
            // invalidation; RT dimensions are still checked on the cache hit.
            hashCombineBytes(hash, &ctx.outputSize, sizeof(ctx.outputSize));
            hashCombineBytes(hash, &owner.id, sizeof(owner.id));
            for (int childId : group.childIds) {
                hashCombineBytes(hash, &childId, sizeof(childId));
            }
            return hash == 0 ? 1 : hash;
        }

        hashCombineBytes(hash, &groupTL, sizeof(groupTL));
        hashCombineBytes(hash, &groupBR, sizeof(groupBR));
        hashCombineBytes(hash, &ctx.outputSize, sizeof(ctx.outputSize));
        hashCombineBytes(hash, &ctx.orthoSize, sizeof(ctx.orthoSize));
        hashCombineBytes(hash, &ctx.orthoSafe, sizeof(ctx.orthoSafe));
        hashCombineBytes(hash, &scene.clearColor, sizeof(scene.clearColor));
        hashCombineBytes(hash, &scene.clearEnabled, sizeof(scene.clearEnabled));
        hashCombineBytes(hash, &scene.parallax.enabled, sizeof(scene.parallax.enabled));
        hashCombineBytes(hash, &owner.id, sizeof(owner.id));

        for (int i = 0; i < firstOrderIndex; ++i) {
            if (const SceneObject* prior = ctx.renderOrder[(size_t)i]) {
                if (!priorObjectAffectsGroup(*prior)) continue;
                hashObject(hash, *prior);
                hashEvaluatedNode(hash, prior->id);
            }
        }
        hashObject(hash, owner);
        hashEvaluatedNode(hash, owner.id);
        for (int childId : group.childIds) {
            hashCombineBytes(hash, &childId, sizeof(childId));
            if (auto it = ctx.renderObjectIndexById->find(childId);
                it != ctx.renderObjectIndexById->end()) {
                const SceneObject& child = scene.objects[it->second];
                hashObject(hash, child);
                hashEvaluatedNode(hash, child.id);
            }
        }
        return hash == 0 ? 1 : hash;
    };

    const uint64_t hash = computeHash();
    if (hash == 0) {
        ctx.frameStats.composeCacheBypassed++;
        if (composeFBOCacheTrace) {
            sLog.out("[ComposeGroupFBO] cache_bypass id=", group.composeOwnerId,
                     " reason=", rejectReason);
        }
    }
    return hash;
}

bool SceneRenderer::prepareComposeGroupOwnerCtx(
    RenderFrameContext& ctx,
    ComposeGroupPlan& plan) {
    const auto& group = *plan.group;
    bool cacheEligible = plan.cacheEligible;
    auto& scene = *ctx.scene;
    if (group.composeOwnerIndex < 0 || group.composeOwnerIndex >= (int)scene.objects.size()) {
        return false;
    }
    const SceneObject& composeOwner = scene.objects[group.composeOwnerIndex];
    plan.owner = &composeOwner;
    const bool ownerEffectsEnabled = envFlag("SCENE_COMPOSELAYER_FBO_OWNER_EFFECTS", false);
    const bool projectLayerContainerOwner =
        composeOwner.projectLayer && composeOwner.effectPasses.empty();
    const bool projectLayerOwnerRtEnabled =
        projectLayerContainerOwner &&
        envFlag("SCENE_COMPOSELAYER_FBO_PROJECTLAYER_OWNER_RT", false);
    const bool ownerHasPasses =
        !composeOwner.materialPasses.empty() || !composeOwner.effectPasses.empty();
    const bool hasAttachmentEffectPuppetChild =
        composeGroupHasAttachmentEffectPuppetChild(
            scene,
            group,
            ctx.renderObjectIndexById,
            [&](int childId) {
                const EvaluatedLayerNode* node = ctx.evaluatedScene
                    ? ctx.evaluatedScene->findNode(childId)
                    : nullptr;
                return node != nullptr && node->flags.usesAttachmentSpace;
            });
    const PuppetComposeSchedulingDecision puppetComposeScheduling =
        buildPuppetComposeSchedulingDecision({
            .ownerIsPassthrough = composeOwner.passthrough,
            .ownerHasPasses = ownerHasPasses,
            .ownerUsesAttachmentSpace = [&]() {
                const EvaluatedLayerNode* node = ctx.evaluatedScene
                    ? ctx.evaluatedScene->findNode(composeOwner.id)
                    : nullptr;
                return node != nullptr && node->flags.usesAttachmentSpace;
            }(),
            .hasAttachmentEffectPuppetChild = hasAttachmentEffectPuppetChild,
        });
    const bool ownerPassesAllowedByPuppetGroup =
        envFlag("SCENE_COMPOSELAYER_FBO_PUPPET_OWNER_PASSES", true) &&
        puppetComposeScheduling.allowOwnerPasses;
    const bool ownerPassesAllowed =
        envFlag("SCENE_COMPOSELAYER_FBO_ALLOW_OWNER_PASSES", false) ||
        ownerPassesAllowedByPuppetGroup ||
        projectLayerOwnerRtEnabled;
    bool ownerHasVisibleEffectContent = false;
    bool ownerUsesLayerCompositeDependency = false;
    bool ownerOnlyMasksLayerCompositeDependency = true;
    for (const auto& pass : composeOwner.effectPasses) {
        if (!scenePassEffectVisible(pass)) continue;
        if (pass.type == PassType::Swap) continue;
        ownerHasVisibleEffectContent = true;
        const bool usesLayerComposite = passUsesLayerCompositeDependency(pass);
        ownerUsesLayerCompositeDependency = ownerUsesLayerCompositeDependency || usesLayerComposite;
        if (!passIsMaskLikeEffect(pass)) {
            ownerOnlyMasksLayerCompositeDependency = false;
        }
    }
    ownerOnlyMasksLayerCompositeDependency =
        ownerHasVisibleEffectContent &&
        ownerUsesLayerCompositeDependency &&
        ownerOnlyMasksLayerCompositeDependency;
    const bool ownerHasSelfRenderablePassthroughEffects =
        ownerHasVisibleEffectContent && !ownerOnlyMasksLayerCompositeDependency;
    bool ownerOnlyMaskLikeEffects = ownerHasVisibleEffectContent;
    for (const auto& pass : composeOwner.effectPasses) {
        if (!scenePassEffectVisible(pass)) continue;
        if (!passIsMaskLikeEffect(pass)) {
            ownerOnlyMaskLikeEffects = false;
            break;
        }
    }
    const bool ownerLocalRt =
        ownerHasPasses &&
        ownerPassesAllowed &&
        envFlag("SCENE_COMPOSELAYER_FBO_OWNER_AUTHORED_RT", true);
    const bool ownerColorBlendComposite =
        composeOwner.colorBlendMode > 0 &&
        m_we != nullptr &&
        !ownerLocalRt &&
        composeOwner.effectPasses.empty();
    const bool composeTrace = envFlag("SCENE_COMPOSELAYER_FBO_TRACE", false);
    auto logComposeTrace = [&](const auto&... args) {
        if (composeTrace) sLog.out(args...);
    };
    if (ownerPassesAllowedByPuppetGroup) {
        logComposeTrace("[ComposeGroupFBO] puppet_structural_owner_passes id=", composeOwner.id,
                        " material=", composeOwner.materialPasses.size(),
                        " effect=", composeOwner.effectPasses.size(),
                        " attachmentEffectPuppet=", hasAttachmentEffectPuppetChild ? 1 : 0);
    }
    if (auto onlyOwner = envInt("SCENE_COMPOSELAYER_FBO_ONLY_OWNER");
        onlyOwner.has_value() && composeOwner.id != *onlyOwner) {
        return false;
    }
    if (auto skipOwner = envInt("SCENE_COMPOSELAYER_FBO_SKIP_OWNER");
        skipOwner.has_value() && composeOwner.id == *skipOwner) {
        return false;
    }

    std::vector<int> fboChildIds = group.childIds;
    const auto onlyChild = envInt("SCENE_COMPOSELAYER_FBO_ONLY_CHILD");
    const auto skipChild = envInt("SCENE_COMPOSELAYER_FBO_SKIP_CHILD");
    bool childFilterActive = false;
    if (onlyChild.has_value()) {
        childFilterActive = true;
        if (std::find(fboChildIds.begin(), fboChildIds.end(), *onlyChild) == fboChildIds.end()) {
            return false;
        }
        fboChildIds.assign(1, *onlyChild);
    }
    if (skipChild.has_value()) {
        childFilterActive = true;
        fboChildIds.erase(std::remove(fboChildIds.begin(), fboChildIds.end(), *skipChild),
                          fboChildIds.end());
        if (fboChildIds.empty()) {
            return false;
        }
    }
    const bool partialChildFilter = fboChildIds.size() != group.childIds.size();
    if (fboChildIds.empty() && !childFilterActive && composeOwner.passthrough &&
        !composeOwner.projectLayer && ownerOnlyMasksLayerCompositeDependency) {
        logComposeTrace("[ComposeGroupFBO] fallback id=", composeOwner.id,
                        " reason=layer_composite_mask_passthrough");
        return false;
    }
    // Childless passthrough owners whose composite RT is sampled by another
    // pass (`_rt_imageLayerComposite_<id>_*`, e.g. media's hidden
    // 底部触摸滑块遮挡s snapshot sources) must NOT be swallowed here: the
    // legacy renderImageObjectImpl path is what primes their canonical
    // composite RT from the scene framebuffer at their layer-order slot.
    if (fboChildIds.empty() && !childFilterActive && composeOwner.passthrough &&
        !composeOwner.projectLayer &&
        m_layerCompositeSourceIds.count(composeOwner.id) != 0) {
        logComposeTrace("[ComposeGroupFBO] fallback id=", composeOwner.id,
                        " reason=layer_composite_source_owner");
        return false;
    }
    if (fboChildIds.empty() && !childFilterActive && composeOwner.passthrough &&
        !composeOwner.projectLayer &&
        (!ownerHasSelfRenderablePassthroughEffects ||
         (ownerOnlyMaskLikeEffects && !composeOwner.fullscreen))) {
        logComposeTrace("[ComposeGroupFBO] skip id=", composeOwner.id,
                        " reason=empty_or_mask_only_passthrough_owner");
        plan.handled = true;
        return true;
    }
    if (childFilterActive) {
        cacheEligible = false;
    }
    plan.useFullGroupBounds =
        partialChildFilter &&
        !envFlag("SCENE_COMPOSELAYER_FBO_CHILD_TIGHT_BOUNDS", false);
    // Guard 1: owner must have a valid authored size.
    if (composeOwner.size.x <= 0.0f || composeOwner.size.y <= 0.0f) {
        logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id, " reason=no_size");
        return false;
    }
    // Compose owners with their own material/effect passes are a stricter WE
    // path: children render through the owner's transparent authored RT, then
    // the owner pass chain masks/composites that RT back to the scene. The
    // current FBO implementation is still not faithful enough for these groups
    // (m3 #588 loses the face when forced through ownerLocalRt), so keep them
    // on the legacy renderer by default. Set
    // SCENE_COMPOSELAYER_FBO_ALLOW_OWNER_PASSES=1 for targeted diagnostics.
    // Projectlayer owner RT remains opt-in: media's collapsed-cover control
    // path has FB-fetch/scene-dependent children whose owner-local replay
    // leaves a ghost rectangle.  Keep the legacy path by default until the
    // projectlayer scene backdrop semantics are fully modeled.
    if (ownerHasPasses) {
        if (!ownerColorBlendComposite && !ownerEffectsEnabled && !ownerPassesAllowed) {
            logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id,
                            " reason=owner_has_passes material=", composeOwner.materialPasses.size(),
                            " effect=", composeOwner.effectPasses.size());
            return false;
        }
        if (ownerColorBlendComposite) {
            logComposeTrace("[ComposeGroupFBO] owner_color_blend_container id=", composeOwner.id,
                            " material=", composeOwner.materialPasses.size());
        } else if (ownerEffectsEnabled) {
            logComposeTrace("[ComposeGroupFBO] owner_effects_enabled id=", composeOwner.id,
                            " material_ignored=", composeOwner.materialPasses.size(),
                            " effect=", composeOwner.effectPasses.size());
        } else if (ownerLocalRt) {
            logComposeTrace("[ComposeGroupFBO] owner_authored_rt id=", composeOwner.id,
                            " material=", composeOwner.materialPasses.size(),
                            " effect=", composeOwner.effectPasses.size());
        } else {
            logComposeTrace("[ComposeGroupFBO] warn id=", composeOwner.id,
                            " owner_has_passes_allowed material=", composeOwner.materialPasses.size(),
                            " effect=", composeOwner.effectPasses.size());
        }
    }
    // Guard 3: owner alpha must be 1.0.  Owner colorBlendMode is supported
    // only for the simple child-union path: children render into a transparent
    // local RT, then the finished group is composited as one BLENDMODE unit.
    if (composeOwner.colorBlendMode != 0 && !ownerColorBlendComposite) {
        logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id,
                        " reason=colorBlendMode=", composeOwner.colorBlendMode);
        return false;
    }
    if (ownerColorBlendComposite) {
        logComposeTrace("[ComposeGroupFBO] owner_color_blend id=", composeOwner.id,
                        " mode=", composeOwner.colorBlendMode);
    }
    const float ownerAlpha = floatFromSetting(composeOwner.alpha).value_or(1.0f);
    if (std::abs(ownerAlpha - 1.0f) > 0.001f) {
        logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id,
                        " reason=alpha=", ownerAlpha);
        return false;
    }
    // Compose-owner Z rotation and XY scale are applied when the completed
    // layer is flushed back to the scene.  3D angle components (x, y) remain
    // unsupported and logged when compose tracing is enabled.
    const ResolvedTransform composeResolved = ctx.transformResolver->resolveObjectTransform(composeOwner);
    if (std::abs(composeResolved.anglesDeg.x) > 0.5f ||
        std::abs(composeResolved.anglesDeg.y) > 0.5f) {
        logComposeTrace("[ComposeGroupFBO] warn id=", composeOwner.id,
                        " 3d_tilt_unsupported_yet anglesDeg=",
                        composeResolved.anglesDeg.x, ",", composeResolved.anglesDeg.y);
    }
    plan.ownerEffectsEnabled = ownerEffectsEnabled;
    plan.ownerPassesAllowed = ownerPassesAllowed;
    plan.projectLayerContainerOwner = projectLayerContainerOwner;
    plan.ownerLocalRt = ownerLocalRt;
    plan.ownerColorBlendComposite = ownerColorBlendComposite;
    plan.composeTrace = composeTrace;
    plan.partialChildFilter = partialChildFilter;
    plan.fboChildIds = std::move(fboChildIds);
    plan.composeResolved = composeResolved;
    plan.cacheEligible = cacheEligible;

    if (!validateComposeGroupChildrenCtx(ctx, plan)) {
        return false;
    }
    // Guard 6: no in-flight color-blend batch (those depend on scene FB
    // sampling which is broken inside a compose pass).
    if (!ctx.pendingColorBlendBatch.empty()) {
        flushPendingColorBlendBatchCtx(ctx);
    }

    // Guard 7: owner must be visible.  If invisible, skip the whole group
    // (matches the legacy behavior at SceneRendererImageObject.mm:192-195).
    if (!ctx.transformResolver->resolveObjectVisible(composeOwner)) {
        // Mark children handled so the caller skips them, but nothing drawn.
        plan.markRenderedSubset();
        plan.handled = true;
        return true;
    }
    return true;
}

bool SceneRenderer::validateComposeGroupChildrenCtx(
    RenderFrameContext& ctx,
    const ComposeGroupPlan& plan) {
    auto& scene = *ctx.scene;
    const SceneObject& composeOwner = *plan.owner;
    const auto& fboChildIds = plan.fboChildIds;
    const bool projectLayerContainerOwner = plan.projectLayerContainerOwner;
    auto logComposeTrace = [&](const auto&... args) {
        if (plan.composeTrace) sLog.out(args...);
    };
    // Guard 5: no color-blend children, no nested passthrough, no perspective children.
    for (int childId : fboChildIds) {
        auto it = ctx.renderObjectIndexById->find(childId);
        if (it == ctx.renderObjectIndexById->end()) continue;
        const SceneObject& child = scene.objects[it->second];
        if (child.passthrough) {
            // Projectlayer container groups may carry adopted CHILDLESS
            // passthroughs (snapshot sources / clipping_mask covers).  Those
            // are fully handled by renderImageObjectImpl against the compose
            // RT, preserving their scene-order interleave.  Passthroughs that
            // own children of their own would need recursive group dispatch,
            // so they still reject the FBO path.
            bool childOwnsChildren = false;
            if (auto cgIt = scene.composeGroupByOwnerId.find(child.id);
                cgIt != scene.composeGroupByOwnerId.end()) {
                childOwnsChildren = !scene.composeGroups[cgIt->second].childIds.empty();
            }
            if (!projectLayerContainerOwner || childOwnsChildren) {
                logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id,
                                " reason=nested_compose childId=", child.id);
                return false;
            }
        }
        if (child.colorBlendMode > 0) {
            logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id,
                            " reason=color_blend_child childId=", child.id);
            return false;
        }
        if (child.perspective) {
            logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id,
                            " reason=perspective_child childId=", child.id);
            return false;
        }
    }
    return true;
}

bool SceneRenderer::prepareComposeGroupRenderTargetCtx(
    RenderFrameContext& ctx,
    ComposeGroupPlan& plan) {
    const auto& group = *plan.group;
    const SceneObject& composeOwner = *plan.owner;
    const auto& fboChildIds = plan.fboChildIds;
    const bool partialChildFilter = plan.partialChildFilter;
    const bool ownerLocalRt = plan.ownerLocalRt;
    const ResolvedTransform& composeResolved = plan.composeResolved;
    bool cacheEligible = plan.cacheEligible;
    const uint64_t cacheHash = plan.cacheHash;
    auto& scene = *ctx.scene;
    auto logComposeTrace = [&](const auto&... args) {
        if (plan.composeTrace) sLog.out(args...);
    };
    const std::vector<int>& boundsChildIds =
        plan.useFullGroupBounds ? group.childIds : fboChildIds;
    // --- Compute child-union bounds in scene space ---
    // The compose layer's authored `size` field is NOT a clipping rectangle
    // in Wallpaper Engine — children routinely extend beyond it.  If we
    // used the authored bounds as the FBO size, children outside would be
    // silently clipped (visible cut-off at the rect borders).  Instead,
    // walk all children, union their scene-space quad bounding boxes, and
    // use that union as the compose frame.  This gives a tight-fit FBO
    // that contains every pixel any child actually draws.
    glm::vec2 unionTL(std::numeric_limits<float>::max(),
                      std::numeric_limits<float>::max());
    glm::vec2 unionBR(std::numeric_limits<float>::lowest(),
                      std::numeric_limits<float>::lowest());
    int boundedChildCount = 0;
    for (int childId : boundsChildIds) {
        const EvaluatedLayerNode* cnode = ctx.evaluatedScene->findNode(childId);
        if (!cnode) continue;
        const auto& cg = cnode->geometry;
        if (cg.objSize.x <= 0.0f || cg.objSize.y <= 0.0f) continue;
        const glm::vec2 size = cg.restoreAutosizeCanvas ? cg.logicalSize : cg.objSize;
        const glm::vec2 scaled(size.x * cnode->transform.worldScale.x,
                                size.y * cnode->transform.worldScale.y);
        const glm::vec2 halfAbs(std::abs(scaled.x) * 0.5f, std::abs(scaled.y) * 0.5f);
        const glm::vec2 tl = cg.authoredOriginScreen - halfAbs;
        const glm::vec2 br = cg.authoredOriginScreen + halfAbs;
        unionTL = glm::min(unionTL, tl);
        unionBR = glm::max(unionBR, br);
        boundedChildCount++;
    }
    if (boundedChildCount == 0) {
        logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id,
                        " reason=no_bounded_children");
        return false;
    }
    // Expand child-union groups by a small guard band so children that emit
    // pixels slightly beyond their authored quad (e.g. effect displacement)
    // aren't clipped. Owner-pass groups are different: WE uses the compose
    // owner's authored local RT exactly, so keep those bounds unexpanded.
    glm::vec2 composeSceneTopLeft(0.0f);
    glm::vec2 composeSize(0.0f);
    glm::vec2 ownerLocalRtWorldCenterScreen(0.0f);
    glm::mat3 ownerLocalRtWorldMatrixYUp(1.0f);
    bool ownerLocalRtWorldMatrixAuthoritative = false;
    if (ownerLocalRt) {
        const EvaluatedLayerNode* ownerNode = ctx.evaluatedScene->findNode(composeOwner.id);
        if (!ownerNode) {
            logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id,
                            " reason=no_owner_node");
            return false;
        }
        const auto& og = ownerNode->geometry;
        ownerLocalRtWorldCenterScreen = og.authoredOriginScreen;
        if (ownerNode->transform.hasWorldMatrixYUp) {
            const glm::mat3& ownerWorld = ownerNode->transform.worldMatrixYUp;
            ownerLocalRtWorldMatrixYUp = ownerWorld;
            ownerLocalRtWorldMatrixAuthoritative =
                std::abs(glm::determinant(ownerWorld)) > 1.0e-8f;
            ownerLocalRtWorldCenterScreen = glm::vec2(
                ownerWorld[2][0], ctx.orthoSafe.y - ownerWorld[2][1]);
        }
        const glm::vec2 ownerBaseSize = og.restoreAutosizeCanvas ? og.logicalSize : og.objSize;
        composeSize = glm::abs(ownerBaseSize);
        // Puppet parts deform PAST the owner's authored bounds at runtime —
        // 486's 呆毛 (ahoge) sways above the canvas top and the 发带 (hair
        // ribbon) swings past the right edge, so they get clipped at the owner
        // RT border (user-reported "texture overflows the RT when deforming").
        // WE's owner RT is the authored canvas, before the owner's world TRS.
        // Expand that local canvas by a guard fraction; the world transform is
        // applied exactly once when the completed RT is flushed.
        static const float kOwnerRtPadFrac = []() {
            const char* s = ::getenv("SCENE_COMPOSE_OWNER_RT_PAD_FRAC");
            return s ? std::strtof(s, nullptr) : 0.15f;
        }();
        composeSize += 2.0f * composeSize * kOwnerRtPadFrac;
        composeSceneTopLeft = ownerLocalRtWorldCenterScreen - composeSize * 0.5f;
    } else {
        const float guardBand = 16.0f;
        unionTL.x -= guardBand;
        unionTL.y -= guardBand;
        unionBR.x += guardBand;
        unionBR.y += guardBand;
        composeSceneTopLeft = unionTL;
        composeSize = unionBR - unionTL;
    }
    int composePixelW = std::max(1, (int)composeSize.x);
    int composePixelH = std::max(1, (int)composeSize.y);
    if (!ownerLocalRt && envFlag("SCENE_COMPOSELAYER_FBO_PIXEL_DENSITY", true)) {
        id<MTLTexture> outerSceneTarget = ctx.full ? ctx.full : ctx.fullPrimary;
        if (!outerSceneTarget) {
            logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id,
                            " reason=no_outer_scene_target");
            return false;
        }
        const double outerW = (double)outerSceneTarget.width;
        const double outerH = (double)outerSceneTarget.height;
        const double orthoW = (double)ctx.orthoSafe.x;
        const double orthoH = (double)ctx.orthoSafe.y;
        if (outerW <= 0.0 || outerH <= 0.0 || orthoW <= 0.0 || orthoH <= 0.0) {
            logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id,
                            " reason=invalid_outer_scale");
            return false;
        }

        // Allocate the compose RT at output-pixel density, expanding bounds
        // to pixel edges.  This avoids a hidden downsample in prime/flush; set
        // SCENE_COMPOSELAYER_FBO_PIXEL_DENSITY=0 to compare the old
        // scene-unit-sized RT.
        const double pxScaleX = outerW / orthoW;
        const double pxScaleY = outerH / orthoH;
        const glm::vec2 pixelTL = scenePointToVisibleViewport(ctx, composeSceneTopLeft);
        const glm::vec2 pixelBR = scenePointToVisibleViewport(ctx, composeSceneTopLeft + composeSize);
        const double composePixelLeft = std::floor((double)pixelTL.x * pxScaleX);
        const double composePixelTop = std::floor((double)pixelTL.y * pxScaleY);
        const double composePixelRight = std::ceil((double)pixelBR.x * pxScaleX);
        const double composePixelBottom = std::ceil((double)pixelBR.y * pxScaleY);
        composePixelW = std::max(1, (int)(composePixelRight - composePixelLeft));
        composePixelH = std::max(1, (int)(composePixelBottom - composePixelTop));
        composeSceneTopLeft = glm::vec2(
            (float)(composePixelLeft / pxScaleX),
            (float)(composePixelTop / pxScaleY)) + visibleViewportOriginScene(ctx);
        composeSize = glm::vec2(
            (float)((double)composePixelW / pxScaleX),
            (float)((double)composePixelH / pxScaleY));
    }
    // DEBUG/opt: SCENE_COMPOSELAYER_FBO_SCALE=<0.1..1.0> renders the compose
    // layer's RT at reduced resolution while keeping its scene-unit footprint
    // (composeSize/topLeft) unchanged.  The composite samples the RT stretched
    // back to composeSize, so this is a near-free upsample — ideal for
    // low-frequency animated compose layers (e.g. scrolling clouds) that
    // dominate fill cost.  Default 1.0 = no change (byte-identical when unset).
    {
        static const float kComposeFboScale = []() {
            const char* s = ::getenv("SCENE_COMPOSELAYER_FBO_SCALE");
            const float v = s ? (float)std::atof(s) : 1.0f;
            return (v >= 0.1f && v <= 1.0f) ? v : 1.0f;
        }();
        if (kComposeFboScale < 0.999f) {
            composePixelW = std::max(1, (int)std::lround(composePixelW * (double)kComposeFboScale));
            composePixelH = std::max(1, (int)std::lround(composePixelH * (double)kComposeFboScale));
        }
    }
    const int composeLogicalW = composePixelW;
    const int composeLogicalH = composePixelH;
    static const bool kMetalFXEffectRtScale =
        envFlag("SCENE_METALFX_OBJECT_RT_SCALE", true);
    const bool forceOwnerEffectScale =
        ownerLocalRt &&
        kMetalFXEffectRtScale &&
        ctx.resolution.upscalingActive() &&
        ctx.resolution.upscalePath == UpscalePath::MetalFXSpatial;
    if (forceOwnerEffectScale) {
        composePixelW = std::max(
            1, (int)std::lround((double)composeLogicalW *
                                (double)ctx.resolution.internalScaleX()));
        composePixelH = std::max(
            1, (int)std::lround((double)composeLogicalH *
                                (double)ctx.resolution.internalScaleY()));
    }
    if (composeSize.x <= 0.0f || composeSize.y <= 0.0f) {
        logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id,
                        " reason=empty_union_bounds");
        return false;
    }
    // Sanity cap: reject groups whose union exceeds a huge RT to avoid
    // runaway memory (e.g. a child mistakenly authored at enormous scale).
    constexpr float kMaxComposeDim = 8192.0f;
    if (composeSize.x > kMaxComposeDim || composeSize.y > kMaxComposeDim) {
        logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id,
                        " reason=union_too_large ", composeSize.x, "x", composeSize.y);
        return false;
    }
    // --- Allocate compose primary + secondary RTs ---
    const std::string primaryName = "_rt_ComposeLayer_Primary_" + std::to_string(composeOwner.id);
    const std::string secondaryName = "_rt_ComposeLayer_Secondary_" + std::to_string(composeOwner.id);
    if (forceOwnerEffectScale) {
        const RenderTargetExtent extent{
            .physical = {composePixelW, composePixelH},
            .logical = {composeLogicalW, composeLogicalH},
            .domain = RenderResolutionDomain::ObjectInternal,
            .uniformSemantic = ResolutionUniformSemantic::AuthoredLogical,
            .resolutionEpoch = ctx.resolution.epoch,
        };
        m_rts.configureExtent(primaryName, extent);
        m_rts.configureExtent(secondaryName, extent);
    } else {
        m_rts.setFixedSize(primaryName, composePixelW, composePixelH);
        m_rts.setFixedSize(secondaryName, composePixelW, composePixelH);
    }
    id<MTLTexture> composePrimary = m_rts.getTexture(primaryName);
    id<MTLTexture> composeSecondary = m_rts.getTexture(secondaryName);
    if (!composePrimary || !composeSecondary) {
        logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id,
                        " reason=rt_alloc_failed");
        return false;
    }

    static const std::string kDumpObjectRtFilter = []() {
        const char* s = ::getenv("SCENE_DUMP_OBJECT_RT");
        return std::string(s ? s : "");
    }();
    const bool dumpComposeRt = [&]() {
        if (const auto frame = envInt("SCENE_DUMP_OBJECT_RT_FRAME")) {
            if (*frame < 0 || ctx.frameIndex != (uint64_t)*frame) return false;
        }
        if (kDumpObjectRtFilter.empty()) return false;
        if (kDumpObjectRtFilter == "1" || kDumpObjectRtFilter == "all" ||
            kDumpObjectRtFilter == "*") {
            return true;
        }
        if (kDumpObjectRtFilter == std::to_string(composeOwner.id)) return true;
        return composeOwner.name.find(kDumpObjectRtFilter) != std::string::npos;
    }();
    const float ownerRotRadZ = sceneAngleRadians(composeResolved.anglesDeg.z);
    const glm::vec2 ownerScaleXY(composeResolved.scale.x, composeResolved.scale.y);

    // Owner-pass local RTs can carry dynamic effects and may ping-pong to the
    // secondary compose texture after the owner chain. Keep the static cache on
    // the older scene-primed child-union path for now.
    cacheEligible = cacheEligible && cacheHash != 0 && !ownerLocalRt;
    const int composeTexW = (int)composePrimary.width;
    const int composeTexH = (int)composePrimary.height;
    plan.composeSceneTopLeft = composeSceneTopLeft;
    plan.composeSize = composeSize;
    plan.ownerLocalRtWorldMatrixYUp = ownerLocalRtWorldMatrixYUp;
    plan.ownerLocalRtWorldMatrixAuthoritative =
        ownerLocalRtWorldMatrixAuthoritative;
    plan.primaryName = primaryName;
    plan.composePrimary = composePrimary;
    plan.composeSecondary = composeSecondary;
    plan.composeTexW = composeTexW;
    plan.composeTexH = composeTexH;
    plan.ownerRotRadZ = ownerRotRadZ;
    plan.ownerScaleXY = ownerScaleXY;
    plan.dumpComposeRt = dumpComposeRt;
    plan.dumpComposeRtIndex = 0;
    plan.cacheEligible = cacheEligible;
    return true;
}

bool SceneRenderer::flushCachedComposeGroupIfHitCtx(
    RenderFrameContext& ctx,
    ComposeGroupPlan& plan) {
    const SceneObject& composeOwner = *plan.owner;
    const auto& fboChildIds = plan.fboChildIds;
    const bool cacheEligible = plan.cacheEligible;
    const uint64_t cacheHash = plan.cacheHash;
    const int composeTexW = plan.composeTexW;
    const int composeTexH = plan.composeTexH;
    id<MTLTexture> composePrimary = plan.composePrimary;
    const glm::vec2 composeSceneTopLeft = plan.composeSceneTopLeft;
    const glm::vec2 composeSize = plan.composeSize;
    const float ownerRotRadZ = plan.ownerRotRadZ;
    const glm::vec2 ownerScaleXY = plan.ownerScaleXY;
    const bool ownerColorBlendComposite = plan.ownerColorBlendComposite;
    const bool partialChildFilter = plan.partialChildFilter;
    const bool ownerEffectsEnabled = plan.ownerEffectsEnabled;
    const bool ownerPassesAllowed = plan.ownerPassesAllowed;
    const auto cacheIt = m_composeFboCache.find(composeOwner.id);
    const bool cacheHit =
        cacheEligible &&
        cacheIt != m_composeFboCache.end() &&
        cacheIt->second.valid &&
        cacheIt->second.hash == cacheHash &&
        cacheIt->second.width == composeTexW &&
        cacheIt->second.height == composeTexH;
    if (cacheHit) {
        endSceneEncoderCtx(ctx, EncoderBreakReason::ComposeBoundary);
        ctx.frameStats.composeGroups++;
        ctx.frameStats.composeChildren += (int)fboChildIds.size();
        ctx.frameStats.composeCacheHits++;
        ctx.frameStats.composeCacheSkippedChildren += (int)fboChildIds.size();
        if (envFlag("SCENE_COMPOSELAYER_FBO_CACHE_TRACE", false)) {
            sLog.out("[ComposeGroupFBO] cache_hit id=", composeOwner.id,
                     " size=", composeTexW, "x", composeTexH,
                     " children=", fboChildIds.size());
        }
        {
            Metal::OptionalSignpostScope spFlush(composeFboProfileEnabled() || Metal::signpostProfileEnabled(),
                                                 "compose.flush");
            if (ownerColorBlendComposite) {
                colorBlendComposeLayerToSceneCtx(ctx, composePrimary, composeSceneTopLeft,
                                                 composeSize, ownerRotRadZ, ownerScaleXY,
                                                 composeOwner.colorBlendMode);
            } else {
                flushComposeLayerToSceneCtx(ctx, composePrimary, composeSceneTopLeft,
                                            composeSize, ownerRotRadZ, ownerScaleXY);
            }
        }
        if (!partialChildFilter && ownerEffectsEnabled && !ownerPassesAllowed &&
            !composeOwner.effectPasses.empty()) {
            renderPassthroughOwnerEffectsCtx(ctx, composeOwner);
        }
        plan.markRenderedSubset();
        return true;
    }
    if (cacheEligible) {
        ctx.frameStats.composeCacheMisses++;
        if (envFlag("SCENE_COMPOSELAYER_FBO_CACHE_TRACE", false)) {
            if (cacheIt == m_composeFboCache.end()) {
                sLog.out("[ComposeGroupFBO] cache_miss id=", composeOwner.id,
                         " reason=no_entry hash=", cacheHash);
            } else if (!cacheIt->second.valid) {
                sLog.out("[ComposeGroupFBO] cache_miss id=", composeOwner.id,
                         " reason=invalid oldHash=", cacheIt->second.hash,
                         " newHash=", cacheHash);
            } else if (cacheIt->second.hash != cacheHash) {
                sLog.out("[ComposeGroupFBO] cache_miss id=", composeOwner.id,
                         " reason=hash oldHash=", cacheIt->second.hash,
                         " newHash=", cacheHash);
            } else {
                sLog.out("[ComposeGroupFBO] cache_miss id=", composeOwner.id,
                         " reason=size old=", cacheIt->second.width, "x",
                         cacheIt->second.height, " new=", composeTexW, "x",
                         composeTexH);
            }
        }
    }
    return false;
}

void SceneRenderer::dumpComposeGroupTextureCtx(
    RenderFrameContext& ctx,
    ComposeGroupPlan& plan,
    id<MTLTexture> texture,
    const char* stage) {
    if (!plan.dumpComposeRt || !texture) return;
    endSceneEncoderCtx(ctx, EncoderBreakReason::Debug);
    std::ostringstream label;
    label << "obj" << plan.owner->id << "_"
          << plan.dumpComposeRtIndex++ << "_" << stage;
    scheduleObjectRtDump(ctx.cmd, texture, label.str());
}

bool SceneRenderer::renderComposeGroupChildrenCtx(
    RenderFrameContext& ctx,
    ComposeGroupPlan& plan) {
    auto& scene = *ctx.scene;
    const auto& group = *plan.group;
    const SceneObject& composeOwner = *plan.owner;
    const auto& fboChildIds = plan.fboChildIds;
    const bool partialChildFilter = plan.partialChildFilter;
    const bool ownerLocalRt = plan.ownerLocalRt;
    const bool ownerColorBlendComposite = plan.ownerColorBlendComposite;
    const bool composeTrace = plan.composeTrace;
    const glm::vec2 composeSceneTopLeft = plan.composeSceneTopLeft;
    const glm::vec2 composeSize = plan.composeSize;
    const glm::mat3 ownerLocalRtWorldMatrixYUp =
        plan.ownerLocalRtWorldMatrixYUp;
    const bool ownerLocalRtWorldMatrixAuthoritative =
        plan.ownerLocalRtWorldMatrixAuthoritative;
    const std::string& primaryName = plan.primaryName;
    id<MTLTexture> composePrimary = plan.composePrimary;
    id<MTLTexture> composeSecondary = plan.composeSecondary;
    const bool cacheEligible = plan.cacheEligible;
    const uint64_t cacheHash = plan.cacheHash;
    const int composeTexW = plan.composeTexW;
    const int composeTexH = plan.composeTexH;
    auto logComposeTrace = [&](const auto&... args) {
        if (composeTrace) sLog.out(args...);
    };
    const std::vector<int>& boundsChildIds =
        plan.useFullGroupBounds ? group.childIds : fboChildIds;
    // --- Snapshot ctx target state ---
    endSceneEncoderCtx(ctx, EncoderBreakReason::ComposeBoundary);

    // Capture the active scene FB source we'll prime the compose RT from,
    // BEFORE we overwrite ctx.full with composePrimary.  If the active
    // target is MSAA, prime from the pool's single-sample resolve sibling
    // because Metal cannot sample a multisample color attachment.
    id<MTLTexture> sceneSourceForPriming = nil;
    if (!ownerLocalRt) {
        sceneSourceForPriming = sampleableSceneTextureCtx(ctx, ctx.full, ctx.fullRtName);
        if (!sceneSourceForPriming) {
            logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id,
                            " reason=unsampleable_scene_source rt=", ctx.fullRtName);
            return false;
        }
    }
    struct ComposeTargetSnapshot {
        id<MTLTexture> full;
        id<MTLTexture> fullPrimary;
        id<MTLTexture> fullSecondary;
        bool fullKnownEmpty;
        std::string fullRtName;
        bool fullPingPongDirtyValid;
        std::optional<MTLScissorRect> fullPingPongDirtyRect;
        glm::vec2 orthoSize;
        glm::vec2 orthoSafe;
        glm::mat4 viewProj;
        std::unordered_set<const void*> writtenRTs;
        std::optional<ComposeLayerRenderCtx> activeComposeLayer;
        std::optional<MTLClearColor> finalSceneClear;
    };
    ComposeTargetSnapshot snap{
        ctx.full, ctx.fullPrimary, ctx.fullSecondary,
        ctx.fullKnownEmpty, ctx.fullRtName,
        ctx.fullPingPongDirtyValid, ctx.fullPingPongDirtyRect,
        ctx.orthoSize, ctx.orthoSafe, ctx.viewProj,
        ctx.writtenRTs, ctx.activeComposeLayer,
        ctx.finalSceneClear
    };

    // --- Initialize compose RT before substituting ctx ---
    if (ownerLocalRt || (ownerColorBlendComposite &&
                         composeOwner.copybackgroundSpecified &&
                         !composeOwner.copybackground)) {
        endSceneEncoderCtx(ctx, EncoderBreakReason::ComposeBoundary);
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = composePrimary;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> enc = [ctx.cmd renderCommandEncoderWithDescriptor:rp];
        if (!enc) {
            logComposeTrace("[ComposeGroupFBO] reject id=", composeOwner.id,
                            " reason=clear_encoder_failed");
            return false;
        }
        enc.label = ownerLocalRt ? @"composeLayerOwnerClear" : @"composeLayerColorBlendClear";
        ctx.frameStats.renderEncoders++;
        ctx.frameStats.composePrimeEncoders++;
        ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Compose);
        ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Compose);
        [enc endEncoding];
        ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
    } else {
        // This copies the outer scene FB's rectangle at
        // (composeSceneTopLeft, composeSize) into composePrimary, scaled to
        // the RT's pixel size. We need this for child-union groups because
        // many WE passes have alphaWriting=Disabled, so children write RGB but
        // leave the compose RT alpha untouched. Priming with the existing
        // scene contents gives children a correct background to blend on top
        // of, and the flush can overwrite the scene-FB rectangle entirely with
        // no alpha dependency.
        Metal::OptionalSignpostScope spPrime(composeFboProfileEnabled() || Metal::signpostProfileEnabled(),
                                             "compose.prime");
        primeComposeLayerFromSceneCtx(ctx, sceneSourceForPriming, composePrimary,
                                      composeSceneTopLeft, composeSize);
    }

    // --- Substitute target state for the compose pass ---
    ctx.full = composePrimary;
    ctx.fullPrimary = composePrimary;
    ctx.fullSecondary = composeSecondary;
    // fullKnownEmpty=false signals that compose RT already has content
    // (the primed scene FB rectangle).  This prevents children's first
    // pass from clearing the RT via loadAction=Clear, preserving the
    // primed background for them to blend on top of.
    ctx.fullKnownEmpty = false;
    ctx.fullRtName = primaryName;
    ctx.fullPingPongDirtyValid = false;
    ctx.fullPingPongDirtyRect.reset();
    ctx.orthoSize = composeSize;
    ctx.orthoSafe = glm::vec2(std::max(composeSize.x, 1.0f), std::max(composeSize.y, 1.0f));
    ctx.viewProj = orthographicSceneViewProjection(scene, ctx.orthoSafe,
                                                   ctx.nearZ, ctx.farZ);
    ctx.writtenRTs.clear();
    // Mark compose RT as written so subsequent encoder decisions treat
    // it as a valid render target with existing content.
    ctx.writtenRTs.insert((__bridge const void*)composePrimary);
    // Even though fullKnownEmpty=false means children shouldn't clear,
    // override finalSceneClear to match composePrimary's primed state so
    // any accidental clear path uses the background color instead of the
    // scene's configured clear (which is opaque black for most scenes).
    ctx.finalSceneClear = std::nullopt;

    ComposeLayerRenderCtx composeCtx;
    composeCtx.composeOwnerId = composeOwner.id;
    composeCtx.composeOwnerIndex = group.composeOwnerIndex;
    composeCtx.composeTopLeft = composeSceneTopLeft;
    composeCtx.ownerLocalRt = ownerLocalRt;
    if (ownerLocalRt) {
        composeCtx.ownerWorldMatrixAuthoritative =
            ownerLocalRtWorldMatrixAuthoritative;
        composeCtx.ownerWorldMatrixYUp = ownerLocalRtWorldMatrixYUp;
        if (ownerLocalRtWorldMatrixAuthoritative) {
            composeCtx.ownerWorldInverseYUp =
                glm::inverse(ownerLocalRtWorldMatrixYUp);
        }
        composeCtx.ownerSceneHeight = snap.orthoSafe.y;
        composeCtx.ownerLocalFrameSize = composeSize;
    }
    composeCtx.pendingSceneComposites.reserve(fboChildIds.size());
    ctx.activeComposeLayer = std::move(composeCtx);

    logComposeTrace("[ComposeGroupFBO] enter id=", composeOwner.id,
                    " size=", composeSize.x, "x", composeSize.y,
                    " children=", fboChildIds.size(),
                    " boundsChildren=", boundsChildIds.size(),
                    " rt=", primaryName,
                    " topLeft=", composeSceneTopLeft.x, ",",
                    composeSceneTopLeft.y);
    if (composeTrace && ownerLocalRtWorldMatrixAuthoritative) {
        const glm::mat3& m = ownerLocalRtWorldMatrixYUp;
        const float dot = m[0][0] * m[1][0] + m[0][1] * m[1][1];
        sLog.out("[ComposeGroupFBO]   owner_matrix id=", composeOwner.id,
                 " x=", m[0][0], ",", m[0][1],
                 " y=", m[1][0], ",", m[1][1],
                 " t=", m[2][0], ",", m[2][1],
                 " basisDot=", dot);
    }
    ctx.frameStats.composeGroups++;
    ctx.frameStats.composeChildren += (int)fboChildIds.size();
    if (composeTrace && ctx.activeComposeLayer.has_value()) {
        for (int cid : fboChildIds) {
            const auto* cnode = ctx.evaluatedScene->findNode(cid);
            if (!cnode) continue;
            const glm::vec2 localOrigin =
                ctx.activeComposeLayer->scenePointToComposeLocal(
                    cnode->geometry.authoredOriginScreen);
            sLog.out("[ComposeGroupFBO]   child id=", cid,
                     " scene=", cnode->geometry.authoredOriginScreen.x, ",",
                     cnode->geometry.authoredOriginScreen.y,
                     " local=", localOrigin.x, ",", localOrigin.y,
                     " size=", cnode->geometry.objSize.x, "x",
                     cnode->geometry.objSize.y);
            if (ctx.activeComposeLayer->ownerWorldMatrixAuthoritative &&
                cnode->transform.hasWorldMatrixYUp) {
                const glm::mat3 relative =
                    ctx.activeComposeLayer->childWorldToOwnerLocal(
                        cnode->transform.worldMatrixYUp);
                sLog.out("[ComposeGroupFBO]     relative id=", cid,
                         " x=", relative[0][0], ",", relative[0][1],
                         " y=", relative[1][0], ",", relative[1][1],
                         " t=", relative[2][0], ",", relative[2][1]);
            }
        }
    }

    // --- Render children into compose primary ---
    {
        Metal::OptionalSignpostScope spChildren(composeFboProfileEnabled() || Metal::signpostProfileEnabled(),
                                                "compose.children");
        for (int childId : fboChildIds) {
            auto it = ctx.renderObjectIndexById->find(childId);
            if (it == ctx.renderObjectIndexById->end()) continue;
            const SceneObject& child = scene.objects[it->second];
            renderImageObjectImpl(ctx, child);
        }
    }
    flushComposeDeferredSceneCompositesCtx(ctx);
    flushComposePendingMotionCompositesCtx(ctx);
    // Any pending color-blend batches must be empty here because we rejected
    // color-blend children in Guard 5.  Sanity check:
    if (!ctx.pendingColorBlendBatch.empty()) {
        sLog.error("[ComposeGroupFBO] unexpected color-blend batch inside compose pass; dropping");
        ctx.pendingColorBlendBatch.clear();
        ctx.pendingColorBlendBatchUnionScissor.reset();
    }
    const bool skipOwnerLocalRtEffects =
        envFlag("SCENE_COMPOSELAYER_FBO_SKIP_OWNER_EFFECTS", false);
    if (!partialChildFilter && ownerLocalRt && !composeOwner.effectPasses.empty() &&
        !skipOwnerLocalRtEffects) {
        renderPassthroughOwnerEffectsCtx(ctx, composeOwner);
    } else if (!partialChildFilter && ownerLocalRt && !composeOwner.effectPasses.empty()) {
        logComposeTrace("[ComposeGroupFBO] owner_effects_skipped id=", composeOwner.id);
    }
    endSceneEncoderCtx(ctx, EncoderBreakReason::ComposeBoundary);
    id<MTLTexture> composeResult = ctx.full ? ctx.full : composePrimary;
    dumpComposeGroupTextureCtx(
        ctx, plan, composeResult,
        ownerLocalRt ? "compose_after_owner" : "compose_after_children");

    const bool composeHasContent = !ctx.fullKnownEmpty;
    id<MTLTexture> composeMotionTexture =
        ctx.activeComposeLayer.has_value() ? ctx.activeComposeLayer->motionTexture : nil;
    id<MTLTexture> composeMotionCoverageTexture =
        ctx.activeComposeLayer.has_value() ? ctx.activeComposeLayer->motionCoverageTexture : nil;
    const bool composeHasMotionOutput =
        ctx.activeComposeLayer.has_value() && ctx.activeComposeLayer->hasMotionOutput;
    const bool composeHasMotionCoverage =
        ctx.activeComposeLayer.has_value() && ctx.activeComposeLayer->hasMotionCoverage;
    plan.composeResult = composeResult;
    plan.composeHasContent = composeHasContent;
    plan.composeMotionTexture = composeMotionTexture;
    plan.composeMotionCoverageTexture = composeMotionCoverageTexture;
    plan.composeHasMotionOutput = composeHasMotionOutput;
    plan.composeHasMotionCoverage = composeHasMotionCoverage;

    if (cacheEligible) {
        auto& cache = m_composeFboCache[composeOwner.id];
        cache.hash = cacheHash;
        cache.width = composeTexW;
        cache.height = composeTexH;
        cache.valid = composeHasContent;
        if (envFlag("SCENE_COMPOSELAYER_FBO_CACHE_TRACE", false)) {
            sLog.out("[ComposeGroupFBO] cache_store id=", composeOwner.id,
                     " valid=", cache.valid,
                     " size=", cache.width, "x", cache.height);
        }
    }

    // --- Restore target state ---
    ctx.full = snap.full;
    ctx.fullPrimary = snap.fullPrimary;
    ctx.fullSecondary = snap.fullSecondary;
    ctx.fullKnownEmpty = snap.fullKnownEmpty;
    ctx.fullRtName = snap.fullRtName;
    ctx.fullPingPongDirtyValid = snap.fullPingPongDirtyValid;
    ctx.fullPingPongDirtyRect = snap.fullPingPongDirtyRect;
    ctx.orthoSize = snap.orthoSize;
    ctx.orthoSafe = snap.orthoSafe;
    ctx.viewProj = snap.viewProj;
    ctx.writtenRTs = std::move(snap.writtenRTs);
    ctx.activeComposeLayer = std::move(snap.activeComposeLayer);
    ctx.finalSceneClear = snap.finalSceneClear;
    return true;
}

void SceneRenderer::flushComposeGroupResultCtx(
    RenderFrameContext& ctx,
    ComposeGroupPlan& plan) {
    const SceneObject& composeOwner = *plan.owner;
    const bool partialChildFilter = plan.partialChildFilter;
    const bool ownerEffectsEnabled = plan.ownerEffectsEnabled;
    const bool ownerPassesAllowed = plan.ownerPassesAllowed;
    const bool ownerLocalRt = plan.ownerLocalRt;
    const bool ownerColorBlendComposite = plan.ownerColorBlendComposite;
    const glm::vec2 composeSceneTopLeft = plan.composeSceneTopLeft;
    const glm::vec2 composeSize = plan.composeSize;
    const glm::mat3 ownerLocalRtWorldMatrixYUp =
        plan.ownerLocalRtWorldMatrixYUp;
    const bool ownerLocalRtWorldMatrixAuthoritative =
        plan.ownerLocalRtWorldMatrixAuthoritative;
    const float ownerRotRadZ = plan.ownerRotRadZ;
    const glm::vec2 ownerScaleXY = plan.ownerScaleXY;
    id<MTLTexture> composePrimary = plan.composePrimary;
    id<MTLTexture> composeResult = plan.composeResult;
    const bool composeHasMotionOutput = plan.composeHasMotionOutput;
    const bool composeHasMotionCoverage = plan.composeHasMotionCoverage;
    id<MTLTexture> composeMotionTexture = plan.composeMotionTexture;
    id<MTLTexture> composeMotionCoverageTexture =
        plan.composeMotionCoverageTexture;
    // --- Flush compose result to the outer scene FB ---
    // Feed the compose owner's resolved Z-rotation and XY scale to the flush
    // so the compose RT is drawn as one transformed layer. Owner-pass local RTs
    // are transparent and must alpha-blend back into the scene.
    {
        Metal::OptionalSignpostScope spFlush(composeFboProfileEnabled() || Metal::signpostProfileEnabled(),
                                             "compose.flush");
        if (ownerColorBlendComposite) {
            colorBlendComposeLayerToSceneCtx(ctx, composeResult, composeSceneTopLeft,
                                             composeSize, ownerRotRadZ, ownerScaleXY,
                                             composeOwner.colorBlendMode);
        } else {
            flushComposeLayerToSceneCtx(ctx, composeResult, composeSceneTopLeft,
                                        composeSize, ownerRotRadZ, ownerScaleXY,
                                        ownerLocalRt,
                                        ownerLocalRtWorldMatrixAuthoritative
                                            ? &ownerLocalRtWorldMatrixYUp
                                            : nullptr,
                                        ctx.orthoSafe.y);
        }
    }
    dumpComposeGroupTextureCtx(ctx, plan, ctx.full, "scene_after");
    if (composeHasMotionOutput && composeMotionTexture) {
        id<MTLTexture> composeMotionCoverageSource =
            composeHasMotionCoverage ? composeMotionCoverageTexture : nil;
        if (!composeMotionCoverageSource &&
            envFlag("SCENE_SHADER_MOTION_COMPOSE_COLOR_COVERAGE", false) &&
            composePrimary &&
            composePrimary.sampleCount == 1 &&
            composePrimary.width == composeMotionTexture.width &&
            composePrimary.height == composeMotionTexture.height) {
            composeMotionCoverageSource = composePrimary;
            ctx.frameStats.shaderMotionComposeColorCoverageUses++;
        }
        compositeComposeMotionToTemporalCtx(ctx,
                                            composeMotionTexture,
                                            composeMotionCoverageSource,
                                            composeSceneTopLeft,
                                            composeSize, ownerRotRadZ, ownerScaleXY);
    }
    if (!partialChildFilter && ownerEffectsEnabled && !ownerPassesAllowed &&
        !composeOwner.effectPasses.empty()) {
        renderPassthroughOwnerEffectsCtx(ctx, composeOwner);
    }
}

// renderComposeGroupCtx renders all children of a compose layer into a
// dedicated offscreen RT and then flushes the completed group to the scene.
// false preserves the legacy per-child fallback; true means the group was
// fully handled, including intentional skip and cache-hit paths.
bool SceneRenderer::renderComposeGroupCtx(
    RenderFrameContext& ctx,
    const SceneRuntime::ComposeGroup& group,
    bool cacheEligible,
    uint64_t cacheHash,
    std::vector<int>* renderedChildIds) {
    Metal::OptionalSignpostScope sp(
        composeFboProfileEnabled() || Metal::signpostProfileEnabled(),
        "compose.group");
    if (renderedChildIds) {
        renderedChildIds->clear();
    }

    ComposeGroupPlan plan;
    plan.group = &group;
    plan.renderedChildIds = renderedChildIds;
    plan.cacheEligible = cacheEligible;
    plan.cacheHash = cacheHash;

    if (!prepareComposeGroupOwnerCtx(ctx, plan)) return false;
    if (plan.handled) return true;
    if (!prepareComposeGroupRenderTargetCtx(ctx, plan)) return false;
    if (flushCachedComposeGroupIfHitCtx(ctx, plan)) return true;
    if (!renderComposeGroupChildrenCtx(ctx, plan)) return false;

    if (!plan.composeHasContent) {
        if (plan.composeTrace) {
            sLog.out("[ComposeGroupFBO] skip_flush id=", plan.owner->id,
                     " reason=empty");
        }
        plan.markRenderedSubset();
        return true;
    }

    flushComposeGroupResultCtx(ctx, plan);
    plan.markRenderedSubset();
    return true;
}

} // namespace SceneRuntime
