// SceneRendererImageDirectScene.mm - direct-to-scene image fast-path owner.
#import "SceneRendererImageDirectScene.h"
#import "SceneRendererFrameContext.h"

#include "MetalTextureQuery.h"
#include "PuppetSkinDeltaStats.h"
#include "ScissorViewportUtils.h"
#include "SceneRendererHelpers.h"
#include "TextureBindingResolver.h"
#include "UserTextureBindings.h"
#include "WEQuadGeometry.h"
#include "TemporalJitterProjection.h"
#include "WallpaperEngine/Logging/Log.h"

#include <sstream>
#include <utility>
#include <cmath>
#include <limits>

namespace SceneRuntime {

bool SceneRenderer::registerObjectMotionCoverageCtx(
    RenderFrameContext& ctx,
    int objectId,
    std::size_t geometryIndex,
    id<MTLTexture> coverageTexture,
    const std::array<WEQuadVertex, 6>& coverageQuad,
    float alphaScale,
    SceneObjectMotionCoverageMode coverageMode) {
    if (!ctx.objectMotionGeometryOutputEnabled ||
        ctx.objectMotionGeometries == nullptr ||
        ctx.objectMotionCoverageSources == nullptr ||
        geometryIndex >= ctx.objectMotionGeometries->size() ||
        !coverageTexture || coverageTexture.sampleCount != 1 ||
        coverageTexture.textureType != MTLTextureType2D ||
        !std::isfinite(alphaScale) || alphaScale < 0.0f) {
        return false;
    }
    // MTLTextureUsageUnknown (0) is deliberately accepted: file textures
    // commonly use it and are shader-readable by construction. If a resource
    // declares explicit usages, require ShaderRead rather than discovering an
    // invalid binding only at command-buffer execution time.
    if (coverageTexture.usage != MTLTextureUsageUnknown &&
        (coverageTexture.usage & MTLTextureUsageShaderRead) == 0) {
        return false;
    }

    SceneObjectMotionGeometry& geometry =
        (*ctx.objectMotionGeometries)[geometryIndex];
    if (geometry.objectId != objectId ||
        ctx.objectMotionCoverageSources->size() >=
            static_cast<std::size_t>(
                std::numeric_limits<std::uint32_t>::max())) {
        ctx.invalidateObjectMotionObservation(
            "coverage-registration-mismatch", objectId);
        return false;
    }

    constexpr std::array<std::size_t, 4> kCorners = {0, 1, 2, 5};
    for (std::size_t corner = 0; corner < kCorners.size(); ++corner) {
        const WEQuadVertex& vertex = coverageQuad[kCorners[corner]];
        if (!std::isfinite(vertex.px) || !std::isfinite(vertex.py) ||
            !std::isfinite(vertex.u) || !std::isfinite(vertex.v)) {
            return false;
        }
        if (ctx.objectDepthGeometryOutputEnabled) {
            // Autosize/fullscreen/deferred-final routes may replace the early
            // object quad. Depth is current-frame-only, so take the exact final
            // composite position and remove raster jitter; the host guide pass
            // reapplies the same jitter once.
            const glm::vec2 referenceClip = temporalReferenceClipPosition(
                {vertex.px, vertex.py}, ctx.resolution);
            geometry.clipCorners[corner] = {
                referenceClip.x,
                referenceClip.y,
            };
        }
        geometry.coverageUvCorners[corner] = {vertex.u, vertex.v};
    }

    const std::uint32_t sourceIndex = static_cast<std::uint32_t>(
        ctx.objectMotionCoverageSources->size());
    SceneObjectMotionCoverageSource source;
    source.objectId = objectId;
    source.texture = coverageTexture;
    ctx.objectMotionCoverageSources->push_back(source);

    geometry.coverageTopologyToken =
        kSceneObjectMotionFinalAlphaCoverageTopology;
    geometry.coverageAlphaScale = alphaScale;
    geometry.coverageMode = coverageMode;
    geometry.coverageSourceIndex = sourceIndex;
    m_objectMotionGeometryCache.insert_or_assign(objectId, geometry);
    m_objectMotionCoverageCache.insert_or_assign(objectId, source);
    return true;
}

bool SceneRenderer::registerStandaloneObjectDepthCoverageCtx(
    RenderFrameContext& ctx,
    int objectId,
    int sceneIndex,
    id<MTLTexture> coverageTexture,
    const std::array<WEQuadVertex, 6>& coverageQuad,
    SceneObjectMotionCoverageMode coverageMode) {
    if (!ctx.objectDepthGeometryOutputEnabled || sceneIndex < 0 ||
        !ctx.objectMotionGeometries) {
        return false;
    }

    auto existing = std::find_if(
        ctx.objectMotionGeometries->begin(),
        ctx.objectMotionGeometries->end(),
        [&](const SceneObjectMotionGeometry& geometry) {
            return geometry.objectId == objectId;
        });
    const bool inserted = existing == ctx.objectMotionGeometries->end();
    std::optional<SceneObjectMotionGeometry> previous;
    if (inserted) {
        SceneObjectMotionGeometry geometry;
        geometry.objectId = objectId;
        geometry.sceneIndex = sceneIndex;
        geometry.topologyToken = kSceneObjectMotionStandardQuadTopology;
        geometry.contentWidth = static_cast<float>(coverageTexture.width);
        geometry.contentHeight = static_cast<float>(coverageTexture.height);
        ctx.objectMotionGeometries->push_back(geometry);
        existing = std::prev(ctx.objectMotionGeometries->end());
    } else {
        previous = *existing;
        existing->sceneIndex = sceneIndex;
        existing->topologyToken = kSceneObjectMotionStandardQuadTopology;
        existing->contentWidth = static_cast<float>(coverageTexture.width);
        existing->contentHeight = static_cast<float>(coverageTexture.height);
    }

    const std::size_t geometryIndex = static_cast<std::size_t>(
        std::distance(ctx.objectMotionGeometries->begin(), existing));
    if (!registerObjectMotionCoverageCtx(
            ctx,
            objectId,
            geometryIndex,
            coverageTexture,
            coverageQuad,
            1.0f,
            coverageMode)) {
        if (inserted) {
            ctx.objectMotionGeometries->pop_back();
        } else if (previous.has_value()) {
            (*ctx.objectMotionGeometries)[geometryIndex] = *previous;
        }
        return false;
    }

    // This source is the final full-frame composite coverage. Mark it stronger
    // than an earlier Puppet/local-motion footprint so a later deferred motion
    // batch cannot replace it with pre-effect ownership.
    (*ctx.objectMotionGeometries)[geometryIndex].coverageTopologyToken =
        kSceneObjectMotionFinalAlphaCoverageTopology;
    m_objectMotionGeometryCache.insert_or_assign(
        objectId, (*ctx.objectMotionGeometries)[geometryIndex]);
    return true;
}

static std::string directSceneMediaTextureContext(
    bool enabled,
    const SceneObject& obj,
    const char* stage,
    const ScenePass& pass,
    int slot) {
    if (!enabled) return std::string();
    std::ostringstream os;
    os << "obj=" << obj.id << " name=" << obj.name
       << " stage=" << stage
       << " shader=" << pass.shaderName
       << " slot=" << slot;
    if (pass.effectInstanceId) os << " eff=" << *pass.effectInstanceId;
    if (pass.effectName) os << " effectName=" << *pass.effectName;
    return os.str();
}

std::optional<MTLScissorRect> SceneRenderer::intersectWithViewportScissorCtx(
    const RenderFrameContext& ctx,
    std::optional<MTLScissorRect> scissor,
    id<MTLTexture> target,
    bool enabled,
    float guardPx) const {
    if (!enabled ||
        !ctx.viewportCropActive ||
        ctx.activeComposeLayer.has_value() ||
        !target) {
        return scissor;
    }
    const auto viewportScissor =
        scissorFromUvRect(ctx.viewportVisibleUvRect, target, guardPx);
    if (!viewportScissor.has_value()) return scissor;
    if (!scissor.has_value()) return viewportScissor;
    if (auto clipped = intersectScissorRects(*scissor, *viewportScissor)) {
        return clipped;
    }
    return scissor;
}

bool SceneRenderer::queueComposeSceneCompositeCtx(
    RenderFrameContext& ctx,
    bool deferComposeSceneComposites,
    PendingComposeSceneComposite&& pending) {
    if (!deferComposeSceneComposites ||
        !ctx.activeComposeLayer.has_value() ||
        !pending.dst) {
        return false;
    }
    id<MTLTexture> dst = pending.dst;
    ctx.activeComposeLayer->pendingSceneComposites.push_back(std::move(pending));
    ctx.frameStats.composeDeferredComposites++;
    ctx.full = dst;
    ctx.fullKnownEmpty = false;
    ctx.writtenRTs.insert((__bridge const void*)dst);
    invalidateFullPingPongSyncCtx(ctx);
    return true;
}

bool SceneRenderer::renderImageDirectToSceneCtx(
    RenderFrameContext& ctx,
    const SceneObject& obj,
    ImageObjectRenderCursor& cur,
    PuppetRenderState& pstate,
    const ImageDirectSceneInputs& inputs) {
    id<MTLTexture> fullCompositeTarget = ctx.full ? ctx.full : ctx.fullPrimary;
    const std::optional<MTLColorWriteMask> composeLocalSceneWriteMask =
        (ctx.activeComposeLayer.has_value() && ctx.activeComposeLayer->ownerLocalRt)
            ? std::optional<MTLColorWriteMask>((MTLColorWriteMask)(
                  MTLColorWriteMaskRed |
                  MTLColorWriteMaskGreen |
                  MTLColorWriteMaskBlue |
                  MTLColorWriteMaskAlpha))
            : ctx.finalSceneWriteMask;
    const bool d2sTrace = envFlag("SCENE_D2S_TRACE", false);
    auto scissorLabel = [](const std::optional<MTLScissorRect>& sc) {
        if (!sc.has_value()) return std::string("none");
        std::ostringstream os;
        os << sc->x << "," << sc->y << " " << sc->width << "x" << sc->height;
        return os.str();
    };
    if (!ctx.pendingColorBlendBatch.empty()) {
        flushPendingColorBlendBatchCtx(ctx);
    }

    // Phase 3a: for autosize objects, narrow the padded clipQuad
    // to the visible content subrect so the material shader renders
    // only the cropped texture content at its correct scene position.
    std::array<WEQuadVertex, 6> d2sClipQuad = inputs.clipQuadVertices;
    std::optional<MTLScissorRect> d2sScissor = inputs.fullCompositeScissor;
    if (inputs.restoreAutosizeCanvas &&
        inputs.logicalSize.x > 0.0f && inputs.logicalSize.y > 0.0f) {
        const float uL = inputs.visibleOffsetInLogical.x / inputs.logicalSize.x;
        const float vT = inputs.visibleOffsetInLogical.y / inputs.logicalSize.y;
        const float uR = (inputs.visibleOffsetInLogical.x + inputs.croppedSize.x) / inputs.logicalSize.x;
        const float vB = (inputs.visibleOffsetInLogical.y + inputs.croppedSize.y) / inputs.logicalSize.y;

        // Bilinear interpolation: P(u,v) = (1-u)(1-v)TL + u(1-v)TR + (1-u)v·BL + uv·BR
        const auto& TL = inputs.clipQuadVertices[0]; // uv(0,0)
        const auto& BL = inputs.clipQuadVertices[1]; // uv(0,1)
        const auto& TR = inputs.clipQuadVertices[2]; // uv(1,0)
        const auto& BR = inputs.clipQuadVertices[5]; // uv(1,1)
        auto bilerp = [&](float u, float v) -> glm::vec3 {
            const float a = 1.0f - u, b = 1.0f - v;
            return glm::vec3(
                a*b*TL.px + u*b*TR.px + a*v*BL.px + u*v*BR.px,
                a*b*TL.py + u*b*TR.py + a*v*BL.py + u*v*BR.py,
                a*b*TL.pz + u*b*TR.pz + a*v*BL.pz + u*v*BR.pz);
        };
        const glm::vec3 visTL = bilerp(uL, vT);
        const glm::vec3 visBL = bilerp(uL, vB);
        const glm::vec3 visTR = bilerp(uR, vT);
        const glm::vec3 visBR = bilerp(uR, vB);

        d2sClipQuad = {
            makeWEQuadVertex(visTL, 0.0f, 0.0f),
            makeWEQuadVertex(visBL, 0.0f, inputs.baseTextureUvMax.y),
            makeWEQuadVertex(visTR, inputs.baseTextureUvMax.x, 0.0f),
            makeWEQuadVertex(visTR, inputs.baseTextureUvMax.x, 0.0f),
            makeWEQuadVertex(visBL, 0.0f, inputs.baseTextureUvMax.y),
            makeWEQuadVertex(visBR, inputs.baseTextureUvMax.x, inputs.baseTextureUvMax.y),
        };
        d2sScissor = scissorFromClipQuad(d2sClipQuad, fullCompositeTarget);
        d2sScissor = intersectWithViewportScissorCtx(ctx, d2sScissor,
                                                  fullCompositeTarget,
                                                  ctx.viewportSceneScissorEnabled,
                                                  ctx.viewportSceneScissorGuardPx);
    }
    if (pstate.puppetSkinning.has_value()) {
        // A skinned MDLV, rather than the authored image quad, owns
        // the final draw extent.  Preserve only the global viewport
        // crop; a quad-derived scissor clips bones that animate or
        // assemble atlas islands beyond the source canvas.
        d2sScissor = intersectWithViewportScissorCtx(ctx,
            std::nullopt,
            fullCompositeTarget,
            ctx.viewportSceneScissorEnabled,
            ctx.viewportSceneScissorGuardPx);
    }
    if (d2sTrace) {
        sLog.out("[D2S] obj=", obj.id,
                 " name=", obj.name,
                 " sceneIndex=", obj.sceneIndex,
                 " fullRt=", ctx.fullRtName,
                 " scissor=", scissorLabel(d2sScissor),
                 " deferCompose=", inputs.deferComposeSceneComposites ? 1 : 0);
    }

    const auto& pass = obj.materialPasses[0];

    std::array<id<MTLTexture>, 16> texSlots = {nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
    std::array<std::string, 16> texNames = {"", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""};
    texSlots[0] = cur.current;

    for (const auto& tb : pass.textures) {
        if (tb.index < 0 || tb.index >= 16) continue;
        const std::string tbName = effectiveTextureBindingName(tb, &ctx.scene->properties);
        if (tbName == "previous") {
            texSlots[tb.index] = cur.current;
            texNames[tb.index] = tbName;
            continue;
        }
        const auto t = resolveTextureBinding(m_rts, m_textures, *ctx.assets, tb, &ctx.scene->properties,
                                             ctx.timeSeconds,
                                             directSceneMediaTextureContext(inputs.mediaDebugEnabled, obj, "d2s-material-texture", pass, tb.index));
        if (t) texSlots[tb.index] = t;
        texNames[tb.index] = tbName;
    }
    for (const auto& [slot, name] : pass.binds) {
        if (slot < 0 || slot >= 16) continue;
        if (name == "previous") {
            texSlots[slot] = cur.current;
            texNames[slot] = name;
            continue;
        }
        const auto bound = resolveTextureBinding(m_rts, m_textures, *ctx.assets, name, ctx.timeSeconds, std::string(),
                                                 directSceneMediaTextureContext(inputs.mediaDebugEnabled, obj, "d2s-material-bind", pass, slot));
        if (bound) texSlots[slot] = bound;
        texNames[slot] = name;
    }

    std::map<std::string, int> combos = pass.combos;
    for (const auto& [k, v] : pass.overrideCombos) combos[k] = v;
    applySamplerComboDefaultsCtx(ctx, pass.shaderName, texNames, combos);
    if (!combos.contains("MASK")) {
        const int maskSlot = samplerComboSlotCtx(ctx, pass.shaderName, "MASK", 1);
        combos["MASK"] = (maskSlot >= 0 && maskSlot < 16 && texSlots[maskSlot] != nil) ? 1 : 0;
    }
    applyForceOpaqueAlphaComboCtx(pass, texNames, combos, inputs.objectAlpha);
    applyPuppetCombosCtx(pstate.puppetSkinning, combos);
    const auto samplers = buildSamplerSlotsCtx(texNames);

    // Determine scene composite blend mode (mirrors the normal composite path).
    auto blending = pass.blending;
    std::optional<uint8_t> blendOverride;
    if (blending == WallpaperEngine::Data::Model::BlendingMode_Additive) {
        blendOverride = (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Additive;
    } else if (blending == WallpaperEngine::Data::Model::BlendingMode_Normal) {
        if (inputs.objectAlpha < 0.999f || textureHasAlpha(texSlots[0])) {
            blendOverride = (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent;
        } else {
            blendOverride = (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Normal;
        }
    } else {
        blendOverride = (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent;
    }

    const auto writeMask = effectiveWriteMaskCtx(ctx, pass);
    const auto sceneWriteMask = writeMask.has_value() ? writeMask : composeLocalSceneWriteMask;
    // For fullscreen objects, apply aspect-fit scaling when rendering directly to scene.
    const bool applyPlacement = inputs.useBaseTexturePlacement && (texSlots[0] == pstate.baseTexture);
    const auto commitExactObjectMotionCoverage = [&]() {
        const bool alphaPassthroughMaterial =
            pass.shaderName == "genericimage2" ||
            pass.shaderName == "genericimage4" ||
            pass.shaderName == "flat";
        if (!inputs.objectMotionGeometryIndex.has_value() ||
            !alphaPassthroughMaterial || !texSlots[0]) {
            return false;
        }
        const auto mask = combos.find("MASK");
        if (mask != combos.end() && mask->second != 0) {
            return false;
        }
        const std::string& sourceName =
            !texNames[0].empty() ? texNames[0] : inputs.baseTextureName;
        // The generic material applies an atlas transform after these authored
        // UVs. Until the transient-content provider carries that exact selected
        // cell, leave raw spritesheets Unknown rather than sampling the atlas as
        // one stretched image.
        if (!sourceName.empty() &&
            m_textures.spritesheetInfo(sourceName).has_value()) {
            return false;
        }
        return registerObjectMotionCoverageCtx(
            ctx,
            obj.id,
            *inputs.objectMotionGeometryIndex,
            texSlots[0],
            d2sClipQuad,
            inputs.objectAlpha * inputs.objectColor4.a);
    };

    if (inputs.deferComposeSceneComposites) {
        if (!pstate.puppetSkinning.has_value()) {
            PendingComposeSceneComposite pending;
            pending.pass = &pass;
            pending.dst = ctx.full;
            pending.texSlots = texSlots;
            pending.texNames = texNames;
            pending.samplers = samplers;
            pending.combos = combos;
            pending.blendOverride = blendOverride;
            pending.objectAlpha = inputs.objectAlpha;
            pending.objectColor4 = inputs.objectColor4;
            pending.scissor = d2sScissor;
            pending.clipQuadVertices = d2sClipQuad;
            pending.writeMask = sceneWriteMask;
            if (queueComposeSceneCompositeCtx(
                    ctx, inputs.deferComposeSceneComposites, std::move(pending))) {
                if (d2sTrace) {
                    sLog.out("[D2S] queued obj=", obj.id, " name=", obj.name);
                }
                ctx.frameStats.directToSceneObjects++;
                m_activePuppetSkinning = nullptr;
                (void)commitExactObjectMotionCoverage();
                return true;
            }
        }
        flushComposeDeferredSceneCompositesCtx(ctx);
    }

    // MDLV submesh/clipping path. Wallpaper Engine does not flatten a
    // puppet mesh into one draw: clipping metadata partitions the raw
    // index stream, renders mask-source submeshes into an R8 screen
    // mask, and draws the target submesh with CLIPPINGTARGET. Amiya's
    // right eye is 381 visible-mask + 276 clipped-target + 939 ordinary
    // indices; drawing all 1596 with the base material misplaces its
    // internal iris/highlight layers even though the outer mesh bounds
    // are correct.
    if (inputs.puppetHasClipPasses && inputs.puppetMesh != nullptr) {
        PuppetClipGraphDrawRequest clipRequest;
        clipRequest.plan = inputs.puppetRenderPlan;
        clipRequest.mesh = inputs.puppetMesh;
        clipRequest.skinning = &*pstate.puppetSkinning;
        clipRequest.pass = &pass;
        clipRequest.colorTarget = ctx.full;
        clipRequest.textures = texSlots;
        clipRequest.textureNames = texNames;
        clipRequest.combos = combos;
        clipRequest.blendOverride = blendOverride;
        clipRequest.objectAlpha = inputs.objectAlpha;
        clipRequest.objectColor4 = inputs.objectColor4;
        clipRequest.modelMatrix = inputs.puppetModel;
        clipRequest.modelViewProjMatrix = inputs.puppetMvp;
        clipRequest.scissor = d2sScissor;
        clipRequest.uvScale = applyPlacement
            ? std::optional<vector_float2>(inputs.objectPositionScale) : std::nullopt;
        clipRequest.uvOffset = applyPlacement
            ? std::optional<vector_float2>(inputs.objectPositionOffset) : std::nullopt;
        clipRequest.writeMask = sceneWriteMask;
        clipRequest.preserveColor = !ctx.fullKnownEmpty;
        clipRequest.colorTargetKnownEmpty = ctx.fullKnownEmpty;
        clipRequest.clearColor = ctx.fullKnownEmpty
            ? std::optional<MTLClearColor>(ctx.finalSceneClear) : std::nullopt;
        clipRequest.stage = "direct_scene";
        clipRequest.dumpMasks = inputs.dumpObjectRt;
        clipRequest.dumpIndex = inputs.dumpObjectRtIndex;
        const PuppetClipGraphDrawResult clipResult =
            drawPuppetClipGraphCtx(ctx, obj, clipRequest);
        if (clipResult.colorModified) ctx.fullKnownEmpty = false;
        if (clipResult.success) {
            invalidateFullPingPongSyncCtx(ctx);
            ctx.writtenRTs.insert((__bridge const void*)ctx.full);
            ctx.frameStats.directToSceneObjects++;
            (void)commitExactObjectMotionCoverage();
            return true;
        }
        // A partially executed clipping graph cannot safely fall back
        // to a flattened full-mesh draw: that would double-blend the
        // slices already emitted and recreate the original artifacts.
        if (clipResult.colorModified) return true;
    }

    // Activate puppet skinning for draw calls in this scope.
    m_activePuppetSkinning = pstate.puppetSkinning.has_value() ? &*pstate.puppetSkinning : nullptr;
    if (puppetSkinTraceObjectId() >= 0 && obj.id == puppetSkinTraceObjectId()) {
        sLog.out("[PuppetSkinTrace] frame=", ctx.frameIndex,
                 " obj=", obj.id,
                 " route=d2s skin=", (m_activePuppetSkinning != nullptr) ? 1 : 0,
                 " pass=", pass.shaderName,
                 " cachedMesh=", inputs.hasCachedPuppetMesh ? 1 : 0);
    }

    const Metal::WEPipeline* scenePreflight = nullptr;
    id<MTLRenderCommandEncoder> enc = ensureSceneEncoderCtx(ctx, pass, ctx.full, combos, blendOverride,
                                                         !ctx.fullKnownEmpty, ctx.fullKnownEmpty,
                                                         ctx.fullKnownEmpty ? ctx.finalSceneClear : std::nullopt,
                                                         sceneWriteMask,
                                                         &scenePreflight);
    if (enc) {
        // For puppet skinning: use the standard scene MVP, same as the
        // original WE. The model matrix transforms mesh local coords
        // through the layer hierarchy into world space, then viewProj
        // maps to clip space.
        const bool didDraw = drawWEFullscreenIntoEncoder(enc, *ctx.assets, *ctx.scene, pass, ctx.full,
                                                         texSlots, &texNames, samplers,
                                                         combos, blendOverride, inputs.objectAlpha, inputs.objectColor4,
                                                         pstate.puppetSkinning.has_value() ? std::optional<glm::mat4>(inputs.puppetModel) : std::nullopt,
                                                         std::nullopt,
                                                         pstate.puppetSkinning.has_value() ? std::optional<glm::mat4>(inputs.puppetMvp) : std::nullopt,
                                                         d2sScissor,
                                                         applyPlacement ? std::optional<vector_float2>(inputs.objectPositionScale) : std::nullopt,
                                                         applyPlacement ? std::optional<vector_float2>(inputs.objectPositionOffset) : std::nullopt,
                                                         WEQuadSpace::Scene, pstate.puppetSkinning.has_value() ? std::optional<std::array<WEQuadVertex, 6>>() : d2sClipQuad,
                                                         ctx.timeSeconds, &ctx.sceneBindings,
                                                         sceneWriteMask, -1,
                                                         1.0f, std::nullopt, std::nullopt, 1.0f,
                                                         scenePreflight);
        if (didDraw) {
            if (d2sTrace) {
                sLog.out("[D2S] drew obj=", obj.id, " name=", obj.name);
            }
            if (puppetSkinTraceObjectId() >= 0 && obj.id == puppetSkinTraceObjectId()) {
                sLog.out("[PuppetSkinTrace] frame=", ctx.frameIndex,
                         " obj=", obj.id,
                         " route=d2s_drawn skin=", pstate.puppetSkinning.has_value() ? 1 : 0);
            }
            ctx.fullKnownEmpty = false;
            invalidateFullPingPongSyncCtx(ctx);
            ctx.writtenRTs.insert((__bridge const void*)ctx.full);
            ctx.frameStats.directToSceneObjects++;
            (void)commitExactObjectMotionCoverage();
            return true;
        }
    }
    // Fall through to regular path if draw failed.
    return false;
}

} // namespace SceneRuntime
