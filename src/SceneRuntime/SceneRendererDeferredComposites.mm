#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#include "Metal/SignpostScope.h"
#include "Metal/WEEffectPipelineCache.h"
#include "SceneRendererHelpers.h"
#include "TemporalJitterProjection.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace SceneRuntime {

namespace {

static bool composeFboProfileEnabled() {
    static const bool enabled = envFlag("SCENE_COMPOSELAYER_FBO_PROFILE", false);
    return enabled;
}

static bool retainPendingTemporalDepthOwnership(
    RenderFrameContext& ctx,
    const PendingShaderMotionComposite& item,
    id<MTLTexture> coverage) {
    if (!ctx.objectDepthGeometryOutputEnabled) return true;
    if (!item.depthOwnershipObjectId.has_value() ||
        item.depthOwnershipSceneIndex < 0 ||
        !ctx.objectMotionGeometries ||
        !ctx.objectMotionCoverageSources ||
        !coverage || coverage.sampleCount != 1 ||
        coverage.textureType != MTLTextureType2D ||
        (coverage.usage != MTLTextureUsageUnknown &&
         (coverage.usage & MTLTextureUsageShaderRead) == 0) ||
        ctx.objectMotionCoverageSources->size() >=
            static_cast<std::size_t>(
                std::numeric_limits<std::uint32_t>::max())) {
        return false;
    }

    const int objectId = *item.depthOwnershipObjectId;
    auto existing = std::find_if(
        ctx.objectMotionGeometries->begin(),
        ctx.objectMotionGeometries->end(),
        [&](const SceneObjectMotionGeometry& geometry) {
            return geometry.objectId == objectId;
        });
    if (existing != ctx.objectMotionGeometries->end() &&
        existing->coverageTopologyToken ==
            kSceneObjectMotionFinalAlphaCoverageTopology &&
        existing->coverageSourceIndex !=
            kInvalidSceneObjectMotionCoverageSourceIndex) {
        // The ordinary final-color path already retained an equal or stronger
        // ownership source for this object.
        return true;
    }

    SceneObjectMotionGeometry geometry;
    geometry.objectId = objectId;
    geometry.sceneIndex = item.depthOwnershipSceneIndex;
    geometry.topologyToken = kSceneObjectMotionStandardQuadTopology;
    geometry.contentWidth = static_cast<float>(coverage.width);
    geometry.contentHeight = static_cast<float>(coverage.height);
    geometry.coverageTopologyToken =
        kSceneObjectMotionMotionCompositeCoverageTopology;
    geometry.coverageAlphaScale = 1.0f;
    if (item.params[2] > 1.5f) {
        geometry.coverageMode = SceneObjectMotionCoverageMode::Red;
    } else if (item.params[2] > 0.5f) {
        geometry.coverageMode = SceneObjectMotionCoverageMode::Alpha;
    } else {
        geometry.coverageMode = SceneObjectMotionCoverageMode::Opaque;
    }

    constexpr std::array<std::size_t, 4> kCorners = {0, 1, 2, 5};
    for (std::size_t corner = 0; corner < kCorners.size(); ++corner) {
        const WEQuadVertex& vertex = item.vertices[kCorners[corner]];
        if (!std::isfinite(vertex.px) || !std::isfinite(vertex.py) ||
            !std::isfinite(vertex.u) || !std::isfinite(vertex.v)) {
            return false;
        }
        const glm::vec2 referenceClip = temporalReferenceClipPosition(
            {vertex.px, vertex.py}, ctx.resolution);
        geometry.clipCorners[corner] = {
            referenceClip.x,
            referenceClip.y,
        };
        geometry.coverageUvCorners[corner] = {vertex.u, vertex.v};
    }

    geometry.coverageSourceIndex = static_cast<std::uint32_t>(
        ctx.objectMotionCoverageSources->size());
    SceneObjectMotionCoverageSource source;
    source.objectId = objectId;
    source.texture = coverage;
    ctx.objectMotionCoverageSources->push_back(source);
    if (existing != ctx.objectMotionGeometries->end()) {
        *existing = geometry;
    } else {
        ctx.objectMotionGeometries->push_back(geometry);
    }
    return true;
}

static void traceComposeDeferredSceneComposite(
    const ComposeLayerRenderCtx& composeLayer,
    const PendingComposeSceneComposite& pending,
    const ScenePass& pass) {
    if (envFlag("SCENE_COMPOSE_SCENE_COMPOSITE_TRACE", false)) {
        std::string comboKey;
        for (const auto& [k, v] : pending.combos) {
            comboKey += k;
            comboKey += "=";
            comboKey += std::to_string(v);
            comboKey += ";";
        }
        sLog.out("[ComposeSceneComposite] owner=", composeLayer.composeOwnerId,
                 " obj=", pending.debugObjectId,
                 " name=", pending.debugObjectName,
                 " shader=", pass.shaderName,
                 " alpha=", pending.objectAlpha,
                 " color=", pending.objectColor4.r, ",", pending.objectColor4.g, ",",
                 pending.objectColor4.b, ",", pending.objectColor4.a,
                 " blend=", (int)(pending.blendOverride.has_value()
                                      ? *pending.blendOverride
                                      : (uint8_t)pass.blending),
                 " dst=", (__bridge void*)pending.dst,
                 " dstSize=", (int)pending.dst.width, "x", (int)pending.dst.height,
                 " tex0=", pending.texNames[0],
                 " t0=", (__bridge void*)pending.texSlots[0],
                 " scissor=", pending.scissor.has_value()
                                  ? (std::to_string(pending.scissor->x) + "," +
                                     std::to_string(pending.scissor->y) + " " +
                                     std::to_string(pending.scissor->width) + "x" +
                                     std::to_string(pending.scissor->height))
                                  : std::string("none"),
                 " combos=", comboKey);
    }
}

} // namespace

static id<MTLTexture> ensureShaderMotionTexture(
    id<MTLDevice> device,
    std::unordered_map<std::string, id<MTLTexture>>& cache,
    const std::string& name,
    NSUInteger width,
    NSUInteger height) {
    if (!device || name.empty() || width == 0 || height == 0) return nil;
    if (auto it = cache.find(name); it != cache.end()) {
        id<MTLTexture> tex = it->second;
        if (tex && tex.width == width && tex.height == height &&
            tex.sampleCount == 1 && tex.pixelFormat == MTLPixelFormatRG16Float) {
            return tex;
        }
        cache.erase(it);
    }

    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    if (tex) {
        tex.label = [NSString stringWithUTF8String:name.c_str()];
        cache[name] = tex;
    }
    return tex;
}

static id<MTLTexture> ensureShaderMotionCoverageTexture(
    id<MTLDevice> device,
    std::unordered_map<std::string, id<MTLTexture>>& cache,
    const std::string& name,
    NSUInteger width,
    NSUInteger height) {
    if (!device || name.empty() || width == 0 || height == 0) return nil;
    if (auto it = cache.find(name); it != cache.end()) {
        id<MTLTexture> tex = it->second;
        if (tex && tex.width == width && tex.height == height &&
            tex.sampleCount == 1 && tex.pixelFormat == MTLPixelFormatR8Unorm) {
            return tex;
        }
        cache.erase(it);
    }

    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    if (tex) {
        tex.label = [NSString stringWithUTF8String:name.c_str()];
        cache[name] = tex;
    }
    return tex;
}

static void clearMotionTextureCtx(RenderFrameContext& ctx,
                                  id<MTLTexture> motionTexture,
                                  NSString* label) {
    if (!ctx.cmd || !motionTexture || motionTexture.pixelFormat != MTLPixelFormatRG16Float) {
        return;
    }
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = motionTexture;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    id<MTLRenderCommandEncoder> enc = [ctx.cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) return;
    enc.label = label;
    ctx.frameStats.renderEncoders++;
    ctx.frameStats.otherEncoders++;
    ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Motion);
    ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Motion);
    [enc endEncoding];
    ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Motion);
}

static void clearMotionCoverageTextureCtx(RenderFrameContext& ctx,
                                          id<MTLTexture> coverageTexture,
                                          NSString* label) {
    if (!ctx.cmd || !coverageTexture || coverageTexture.pixelFormat != MTLPixelFormatR8Unorm) {
        return;
    }
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = coverageTexture;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    id<MTLRenderCommandEncoder> enc = [ctx.cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) return;
    enc.label = label;
    ctx.frameStats.renderEncoders++;
    ctx.frameStats.otherEncoders++;
    ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Motion);
    ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Motion);
    [enc endEncoding];
    ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Motion);
}

void SceneRenderer::clearTemporalMotionTextureIfNeededCtx(RenderFrameContext& ctx,
                                                          NSString* label) {
    if (!ctx.temporalMotionTextureNeedsClear) return;
    clearMotionTextureCtx(ctx, ctx.temporalMotionTexture, label);
    ctx.temporalMotionTextureNeedsClear = false;
}

bool SceneRenderer::tryDrawComposeDeferredMotionCompositeCtx(
    RenderFrameContext& ctx,
    ComposeLayerRenderCtx& composeLayer,
    const PendingComposeSceneComposite& pending,
    bool preserveDestination,
    bool destinationKnownEmpty) {
    const ScenePass& pass = *pending.pass;
    const uint8_t blendMode = pending.blendOverride.has_value()
        ? *pending.blendOverride
        : (uint8_t)pass.blending;
    const uint8_t sampleCount =
        (uint8_t)std::max<NSUInteger>(1u, pending.dst.sampleCount);
    const bool composeLocalMotionEnabled =
        ctx.shaderMotionOutputEnabled &&
        ctx.temporalMotionTexture != nil &&
        envFlag("SCENE_SHADER_MOTION_LOCAL_RTS", true);
    const bool composeDeferredMotionEnabled =
        composeLocalMotionEnabled &&
        // Image objects already propagate their local motion into the compose
        // layer before deferred color composites are flushed. Re-rendering
        // those deferred composites into the motion RT double-counts effects
        // and can write full-quad motion outside the layer coverage, so keep it
        // opt-in until a dedicated coverage-aware deferred motion path exists.
        envFlag("SCENE_SHADER_MOTION_COMPOSE_DEFERRED", false);
    if (!composeDeferredMotionEnabled ||
        pending.dst.sampleCount != 1 ||
        pending.framebufferFetchTexSlot >= 0) {
        return false;
    }

    id<MTLTexture> motionDst = nil;
    id<MTLTexture> coverageDst = nil;
    const Metal::WEPipeline* motionPreflight = nullptr;
    bool useMotionOutput = false;
    bool useMotionCoverageOutput = false;
    const bool deferComposeMotionClear =
        envFlag("SCENE_SHADER_MOTION_DEFER_COMPOSE_CLEAR", true);
    const std::string motionName =
        "_rt_shaderMotion_compose_" +
        std::to_string(composeLayer.composeOwnerId);
    motionDst = ensureShaderMotionTexture(m_device,
                                          m_shaderMotionLocalTextures,
                                          motionName,
                                          pending.dst.width,
                                          pending.dst.height);
    if (motionDst) {
        if (composeLayer.motionTexture != motionDst) {
            composeLayer.motionTexture = motionDst;
            composeLayer.motionTextureCleared = false;
            composeLayer.hasMotionOutput = false;
        }
        if (!composeLayer.motionTextureCleared && !deferComposeMotionClear) {
            endSceneEncoderCtx(ctx, EncoderBreakReason::MotionBoundary);
            clearMotionTextureCtx(ctx, motionDst, @"composeShaderMotionClear");
            composeLayer.motionTextureCleared = true;
        }

        const std::string coverageName =
            "_rt_shaderMotionCoverage_compose_" +
            std::to_string(composeLayer.composeOwnerId);
        coverageDst =
            ensureShaderMotionCoverageTexture(m_device,
                                              m_shaderMotionLocalTextures,
                                              coverageName,
                                              pending.dst.width,
                                              pending.dst.height);
        if (coverageDst) {
            if (composeLayer.motionCoverageTexture != coverageDst) {
                composeLayer.motionCoverageTexture = coverageDst;
                composeLayer.motionCoverageTextureCleared = false;
                composeLayer.hasMotionCoverage = false;
            }
            if (!composeLayer.motionCoverageTextureCleared && !deferComposeMotionClear) {
                endSceneEncoderCtx(ctx, EncoderBreakReason::MotionBoundary);
                clearMotionCoverageTextureCtx(ctx, coverageDst,
                                              @"composeShaderMotionCoverageClear");
                composeLayer.motionCoverageTextureCleared = true;
            }
        }

        std::map<std::string, int> motionCombosWithLights;
        const std::map<std::string, int>* motionCombos = &pending.combos;
        const bool hasSceneLightCombos =
            !m_activeSceneLights.pointColor.empty() ||
            !m_activeSceneLights.spotColor.empty() ||
            !m_activeSceneLights.tubeColor.empty() ||
            !m_activeSceneLights.directionalColor.empty();
        if (hasSceneLightCombos) {
            motionCombosWithLights = pending.combos;
            if (!m_activeSceneLights.pointColor.empty()) {
                motionCombosWithLights["LIGHTS_POINT"] =
                    (int)m_activeSceneLights.pointColor.size();
            }
            if (!m_activeSceneLights.spotColor.empty()) {
                motionCombosWithLights["LIGHTS_SPOT"] =
                    (int)m_activeSceneLights.spotColor.size();
            }
            if (!m_activeSceneLights.tubeColor.empty()) {
                motionCombosWithLights["LIGHTS_TUBE"] =
                    (int)m_activeSceneLights.tubeColor.size();
            }
            if (!m_activeSceneLights.directionalColor.empty()) {
                motionCombosWithLights["LIGHTS_DIRECTIONAL"] =
                    (int)m_activeSceneLights.directionalColor.size();
            }
            motionCombos = &motionCombosWithLights;
        }

        motionPreflight =
            m_we->get(pass.shaderName, *motionCombos, *ctx.assets,
                      pending.dst.pixelFormat, blendMode,
                      pending.writeMask, pending.framebufferFetchTexSlot,
                      sampleCount, true, coverageDst != nil);
        useMotionOutput =
            motionPreflight &&
            motionPreflight->ok &&
            motionPreflight->pso &&
            motionPreflight->writesMotionOutput;
        useMotionCoverageOutput =
            useMotionOutput &&
            coverageDst != nil &&
            motionPreflight->writesMotionCoverageOutput;
        if (motionPreflight && motionPreflight->ok &&
            !useMotionOutput &&
            motionPreflight->temporalUnsafeWithoutMotion) {
            ctx.shaderMotionUnsupportedTemporalThisFrame = true;
            static std::unordered_set<std::string> s_loggedComposeTemporalUnsafeMotion;
            if (envFlag("SCENE_SHADER_MOTION_TRACE", false) &&
                s_loggedComposeTemporalUnsafeMotion.insert(pass.shaderName).second) {
                sLog.out("[WE-Motion] temporal_reset_unsupported shader=", pass.shaderName,
                         " stage=compose_deferred");
            }
        }
        if (!useMotionOutput) {
            motionDst = nil;
            coverageDst = nil;
        } else if (!useMotionCoverageOutput) {
            coverageDst = nil;
        }
    }

    bool didDraw = false;
    if (useMotionOutput && motionDst) {
        endSceneEncoderCtx(ctx, EncoderBreakReason::MotionBoundary);
        const bool clearMotionOnThisPass =
            !composeLayer.motionTextureCleared;
        const bool clearCoverageOnThisPass =
            useMotionCoverageOutput &&
            coverageDst &&
            !composeLayer.motionCoverageTextureCleared;

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = pending.dst;
        const bool needsBlendLoad =
            (blendMode == (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent) ||
            (blendMode == (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Additive) ||
            (blendMode == Metal::kWEBlendModeSrcAlphaAdditive);
        const bool fullOverwriteNoDiscard =
            scissorCoversTarget(pending.scissor, pending.dst.width, pending.dst.height) &&
            motionPreflight && !motionPreflight->fragmentMayDiscard;
        rp.colorAttachments[0].loadAction =
            colorLoadActionForDraw(preserveDestination, needsBlendLoad,
                                   destinationKnownEmpty, fullOverwriteNoDiscard);
        rp.colorAttachments[0].clearColor = ctx.finalSceneClear.value_or(
            MTLClearColorMake(0.0, 0.0, 0.0, 0.0));
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[1].texture = motionDst;
        rp.colorAttachments[1].loadAction =
            clearMotionOnThisPass ? MTLLoadActionClear : MTLLoadActionLoad;
        rp.colorAttachments[1].storeAction = MTLStoreActionStore;
        rp.colorAttachments[1].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
        if (useMotionCoverageOutput && coverageDst) {
            rp.colorAttachments[2].texture = coverageDst;
            rp.colorAttachments[2].loadAction =
                clearCoverageOnThisPass ? MTLLoadActionClear : MTLLoadActionLoad;
            rp.colorAttachments[2].storeAction = MTLStoreActionStore;
            rp.colorAttachments[2].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
        }

        id<MTLRenderCommandEncoder> enc =
            [ctx.cmd renderCommandEncoderWithDescriptor:rp];
        if (enc) {
            enc.label = @"composeDeferredSceneCompositeMotion";
            ctx.frameStats.renderEncoders++;
            ctx.frameStats.sceneEncoders++;
            ctx.encoderBoundaryStats.noteLegacyStandalone(
                StandaloneEncoderSource::Compose);
            ctx.encoderBoundaryStats.noteStandaloneOpen(
                StandaloneEncoderSource::Compose);
            EncoderBindings motionBindings;
            motionBindings.reset();
            didDraw = drawWEFullscreenIntoEncoder(
                enc, *ctx.assets, *ctx.scene, pass, pending.dst,
                pending.texSlots, &pending.texNames, pending.samplers,
                pending.combos, pending.blendOverride,
                pending.objectAlpha, pending.objectColor4,
                std::nullopt, std::nullopt, std::nullopt,
                pending.scissor,
                std::nullopt, std::nullopt,
                WEQuadSpace::Scene, pending.clipQuadVertices,
                ctx.timeSeconds, &motionBindings,
                pending.writeMask, pending.framebufferFetchTexSlot,
                pending.textureSpaceStrengthScale,
                pending.textureSpacePositionScale,
                pending.textureSpacePositionOffset,
                pending.textureSpaceScalarScale,
                motionPreflight, true, ctx.dtSeconds);
            [enc endEncoding];
            ctx.encoderBoundaryStats.noteStandaloneClose(
                StandaloneEncoderSource::Compose);
            if (clearMotionOnThisPass) {
                composeLayer.motionTextureCleared = true;
            }
            if (clearCoverageOnThisPass) {
                composeLayer.motionCoverageTextureCleared = true;
            }
            if (didDraw) {
                composeLayer.hasMotionOutput = true;
                if (useMotionCoverageOutput && coverageDst) {
                    composeLayer.hasMotionCoverage = true;
                }
                scheduleMotionVectorDump(
                    ctx.cmd,
                    motionDst,
                    "compose_deferred_owner_" +
                        std::to_string(composeLayer.composeOwnerId) + "_" +
                        pass.shaderName);
                if (useMotionCoverageOutput && coverageDst) {
                    scheduleCoverageDump(
                        ctx.cmd,
                        coverageDst,
                        "compose_deferred_coverage_owner_" +
                            std::to_string(composeLayer.composeOwnerId) + "_" +
                            pass.shaderName);
                }
                if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
                    static std::unordered_set<std::string> s_loggedComposeMotion;
                    std::string comboKey;
                    for (const auto& [k, v] : pending.combos) {
                        comboKey += k;
                        comboKey += "=";
                        comboKey += std::to_string(v);
                        comboKey += ";";
                    }
                    const std::string logKey =
                        std::to_string(composeLayer.composeOwnerId) + ":" +
                        pass.shaderName + ":" + comboKey;
                    if (s_loggedComposeMotion.insert(logKey).second) {
                        sLog.out("[WE-Motion] compose_deferred shader=", pass.shaderName,
                                 " owner=", composeLayer.composeOwnerId,
                                 " motion=", (int)motionDst.width, "x", (int)motionDst.height,
                                 " combos=", comboKey);
                    }
                }
            }
        }
    }
    return didDraw;
}

void SceneRenderer::flushComposeDeferredSceneCompositesCtx(RenderFrameContext& ctx) {
    if (!ctx.activeComposeLayer.has_value() || !m_we) return;

    auto& composeLayer = *ctx.activeComposeLayer;
    auto& pendingComposites = composeLayer.pendingSceneComposites;
    if (pendingComposites.empty()) return;
    Metal::OptionalSignpostScope sp(composeFboProfileEnabled() || Metal::signpostProfileEnabled(),
                                    "compose.deferred_flush");
    ctx.frameStats.composeDeferredFlushes++;

    const bool composeLocalMotionEnabled =
        ctx.shaderMotionOutputEnabled &&
        ctx.temporalMotionTexture != nil &&
        envFlag("SCENE_SHADER_MOTION_LOCAL_RTS", true);
    const bool composeDeferredMotionEnabled =
        composeLocalMotionEnabled &&
        // Image objects already propagate their local motion into the compose
        // layer before deferred color composites are flushed. Re-rendering
        // those deferred composites into the motion RT double-counts effects
        // and can write full-quad motion outside the layer coverage, so keep it
        // opt-in until a dedicated coverage-aware deferred motion path exists.
        envFlag("SCENE_SHADER_MOTION_COMPOSE_DEFERRED", false);
    if (composeLocalMotionEnabled && !composeDeferredMotionEnabled &&
        envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
        static bool s_loggedComposeDeferredMotionDisabled = false;
        if (!s_loggedComposeDeferredMotionDisabled) {
            s_loggedComposeDeferredMotionDisabled = true;
            sLog.out("[WE-Motion] compose_deferred_disabled");
        }
    }
    bool drewAny = false;
    for (const auto& pending : pendingComposites) {
        if (!pending.pass || !pending.dst) continue;
        const ScenePass& pass = *pending.pass;
        traceComposeDeferredSceneComposite(composeLayer, pending, pass);
        const bool preserveDestination = !ctx.fullKnownEmpty || drewAny;
        const bool destinationKnownEmpty = ctx.fullKnownEmpty && !drewAny;

        bool didDraw = tryDrawComposeDeferredMotionCompositeCtx(
            ctx, composeLayer, pending,
            preserveDestination, destinationKnownEmpty);

        if (!didDraw) {
            const Metal::WEPipeline* preflight = nullptr;
            id<MTLRenderCommandEncoder> enc = ensureSceneEncoderCtx(
                ctx, pass, pending.dst, pending.combos, pending.blendOverride,
                preserveDestination,
                destinationKnownEmpty,
                ctx.fullKnownEmpty ? ctx.finalSceneClear : std::nullopt,
                pending.writeMask,
                &preflight);
            didDraw = enc &&
                drawWEFullscreenIntoEncoder(
                    enc, *ctx.assets, *ctx.scene, pass, pending.dst,
                    pending.texSlots, &pending.texNames, pending.samplers,
                    pending.combos, pending.blendOverride,
                    pending.objectAlpha, pending.objectColor4,
                    std::nullopt, std::nullopt, std::nullopt,
                    pending.scissor,
                    std::nullopt, std::nullopt,
                    WEQuadSpace::Scene, pending.clipQuadVertices,
                    ctx.timeSeconds, &ctx.sceneBindings,
                    pending.writeMask, pending.framebufferFetchTexSlot,
                    pending.textureSpaceStrengthScale,
                    pending.textureSpacePositionScale,
                    pending.textureSpacePositionOffset,
                    pending.textureSpaceScalarScale,
                    pending.framebufferFetchTexSlot < 0 ? preflight : nullptr);
        }
        if (!didDraw) continue;

        drewAny = true;
        ctx.full = pending.dst;
        ctx.fullKnownEmpty = false;
        ctx.writtenRTs.insert((__bridge const void*)pending.dst);
        invalidateFullPingPongSyncCtx(ctx);
    }

    pendingComposites.clear();
}

void SceneRenderer::flushComposePendingMotionCompositesCtx(RenderFrameContext& ctx) {
    if (!ctx.activeComposeLayer.has_value()) return;
    auto& composeLayer = *ctx.activeComposeLayer;
    auto& pending = composeLayer.pendingMotionComposites;
    if (pending.empty()) return;

    id<MTLTexture> motionTarget = composeLayer.motionTexture;
    id<MTLTexture> coverageTarget = composeLayer.motionCoverageTexture;
    const bool canWriteCoverage =
        coverageTarget &&
        coverageTarget.sampleCount == 1 &&
        motionTarget &&
        motionTarget.sampleCount == 1 &&
        coverageTarget.width == motionTarget.width &&
        coverageTarget.height == motionTarget.height &&
        coverageTarget.pixelFormat == MTLPixelFormatR8Unorm;
    if (!ctx.cmd || !motionTarget ||
        motionTarget.sampleCount != 1 ||
        motionTarget.pixelFormat != MTLPixelFormatRG16Float ||
        !canWriteCoverage) {
        if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
            sLog.out("[WE-Motion] compose_motion_batch_drop owner=", composeLayer.composeOwnerId,
                     " count=", (int)pending.size());
        }
        pending.clear();
        return;
    }

    id<MTLRenderPipelineState> pso =
        m_pso.pipeline(Metal::ShaderKind::MotionCopyCoverage,
                       0,
                       Metal::BlendMode::Disabled,
                       1);
    if (!pso) {
        pending.clear();
        return;
    }

    endSceneEncoderCtx(ctx, EncoderBreakReason::MotionBoundary);
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = motionTarget;
    const bool clearMotionOnThisPass = !composeLayer.motionTextureCleared;
    const bool clearCoverageOnThisPass = !composeLayer.motionCoverageTextureCleared;
    rp.colorAttachments[0].loadAction =
        clearMotionOnThisPass ? MTLLoadActionClear : MTLLoadActionLoad;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    rp.colorAttachments[1].texture = coverageTarget;
    rp.colorAttachments[1].loadAction =
        clearCoverageOnThisPass ? MTLLoadActionClear : MTLLoadActionLoad;
    rp.colorAttachments[1].storeAction = MTLStoreActionStore;
    rp.colorAttachments[1].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    id<MTLRenderCommandEncoder> enc = [ctx.cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) {
        pending.clear();
        return;
    }

    enc.label = @"shaderMotionCompositeCoverageBatch";
    ctx.frameStats.shaderMotionCompositeBatches++;
    ctx.frameStats.renderEncoders++;
    ctx.frameStats.otherEncoders++;
    ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Motion);
    ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Motion);
    [enc setRenderPipelineState:pso];
    [enc setFragmentSamplerState:m_samplerClamp atIndex:0];

    int draws = 0;
    for (const PendingShaderMotionComposite& item : pending) {
        if (!item.localMotion || !item.localCoverage) continue;
        if (item.localMotion.sampleCount != 1 ||
            item.localCoverage.sampleCount != 1 ||
            item.localMotion.pixelFormat != MTLPixelFormatRG16Float ||
            item.localCoverage.width != item.localMotion.width ||
            item.localCoverage.height != item.localMotion.height) {
            continue;
        }
        if (!item.scissor.has_value() ||
            item.scissor->width == 0 ||
            item.scissor->height == 0) {
            continue;
        }
        bindViewportAndScissor(enc, motionTarget, item.scissor, nullptr);
        [enc setVertexBytes:item.vertices.data()
                     length:sizeof(WEQuadVertex) * item.vertices.size()
                    atIndex:0];
        [enc setFragmentBytes:item.params.data()
                        length:sizeof(float) * item.params.size()
                       atIndex:0];
        [enc setFragmentTexture:item.localMotion atIndex:0];
        [enc setFragmentTexture:item.localCoverage atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        ctx.frameStats.shaderMotionComposites++;
        ctx.frameStats.shaderMotionCoverageMrtComposites++;
        draws++;
    }
    [enc endEncoding];
    ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Motion);
    if (clearMotionOnThisPass) {
        composeLayer.motionTextureCleared = true;
    }
    if (clearCoverageOnThisPass) {
        composeLayer.motionCoverageTextureCleared = true;
    }
    if (draws > 0) {
        composeLayer.hasMotionOutput = true;
        composeLayer.hasMotionCoverage = true;
    }
    if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
        sLog.out("[WE-Motion] compose_motion_batch owner=", composeLayer.composeOwnerId,
                 " draws=", draws,
                 " target=", (int)motionTarget.width, "x", (int)motionTarget.height);
    }
    pending.clear();
}

void SceneRenderer::flushPendingTemporalMotionCompositesCtx(RenderFrameContext& ctx) {
    auto& pending = ctx.pendingTemporalMotionComposites;
    if (pending.empty()) return;

    const auto failPendingDepthOwnership = [&]() {
        if (!ctx.objectDepthGeometryOutputEnabled) return;
        if (std::any_of(
                pending.begin(), pending.end(),
                [](const PendingShaderMotionComposite& item) {
                    return item.depthOwnershipObjectId.has_value();
                })) {
            const auto failed = std::find_if(
                pending.begin(), pending.end(),
                [](const PendingShaderMotionComposite& item) {
                    return item.depthOwnershipObjectId.has_value();
                });
            ctx.invalidateObjectMotionObservation(
                "temporal-motion-batch-unavailable",
                failed != pending.end() &&
                        failed->depthOwnershipObjectId.has_value()
                    ? *failed->depthOwnershipObjectId
                    : -1);
        }
    };

    id<MTLTexture> motionTarget = ctx.temporalMotionTexture;
    if (!ctx.shaderMotionOutputEnabled ||
        !ctx.cmd ||
        !motionTarget ||
        motionTarget.sampleCount != 1 ||
        motionTarget.pixelFormat != MTLPixelFormatRG16Float) {
        if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
            sLog.out("[WE-Motion] temporal_motion_batch_drop count=", (int)pending.size());
        }
        failPendingDepthOwnership();
        pending.clear();
        return;
    }

    id<MTLRenderPipelineState> pso =
        m_pso.pipeline(Metal::ShaderKind::MotionCopy,
                       0,
                       Metal::BlendMode::Disabled,
                       1);
    if (!pso) {
        failPendingDepthOwnership();
        pending.clear();
        return;
    }

    endSceneEncoderCtx(ctx, EncoderBreakReason::MotionBoundary);
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = motionTarget;
    const bool clearTemporalMotionOnThisPass = ctx.temporalMotionTextureNeedsClear;
    rp.colorAttachments[0].loadAction =
        clearTemporalMotionOnThisPass ? MTLLoadActionClear : MTLLoadActionLoad;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    id<MTLRenderCommandEncoder> enc = [ctx.cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) {
        failPendingDepthOwnership();
        pending.clear();
        return;
    }

    enc.label = @"shaderMotionTemporalCompositeBatch";
    ctx.frameStats.shaderMotionTemporalCompositeBatches++;
    ctx.frameStats.renderEncoders++;
    ctx.frameStats.otherEncoders++;
    ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Motion);
    ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Motion);
    [enc setRenderPipelineState:pso];
    [enc setFragmentSamplerState:m_samplerClamp atIndex:0];

    int draws = 0;
    for (const PendingShaderMotionComposite& item : pending) {
        const auto failDepthOwnership = [&]() {
            if (ctx.objectDepthGeometryOutputEnabled &&
                item.depthOwnershipObjectId.has_value()) {
                ctx.invalidateObjectMotionObservation(
                    "temporal-motion-batch-item-invalid",
                    *item.depthOwnershipObjectId);
            }
        };
        if (!item.localMotion) {
            failDepthOwnership();
            continue;
        }
        id<MTLTexture> coverage = item.localCoverage ? item.localCoverage : item.localMotion;
        if (!coverage) {
            failDepthOwnership();
            continue;
        }
        if (item.localMotion.sampleCount != 1 ||
            coverage.sampleCount != 1 ||
            item.localMotion.pixelFormat != MTLPixelFormatRG16Float ||
            coverage.width != item.localMotion.width ||
            coverage.height != item.localMotion.height) {
            failDepthOwnership();
            continue;
        }
        if (!item.scissor.has_value() ||
            item.scissor->width == 0 ||
            item.scissor->height == 0) {
            failDepthOwnership();
            continue;
        }
        bindViewportAndScissor(enc, motionTarget, item.scissor, nullptr);
        [enc setVertexBytes:item.vertices.data()
                     length:sizeof(WEQuadVertex) * item.vertices.size()
                    atIndex:0];
        [enc setFragmentBytes:item.params.data()
                       length:sizeof(float) * item.params.size()
                      atIndex:0];
        [enc setFragmentTexture:item.localMotion atIndex:0];
        [enc setFragmentTexture:coverage atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        if (item.puppetObjectId.has_value()) {
            ctx.puppetMotionEncodedObjectIds.insert(*item.puppetObjectId);
        }
        if (!retainPendingTemporalDepthOwnership(ctx, item, coverage)) {
            failDepthOwnership();
        }
        ctx.frameStats.shaderMotionComposites++;
        draws++;
    }
    [enc endEncoding];
    ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Motion);
    if (clearTemporalMotionOnThisPass) {
        ctx.temporalMotionTextureNeedsClear = false;
    }

    if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
        sLog.out("[WE-Motion] temporal_motion_batch draws=", draws,
                 " target=", (int)motionTarget.width, "x", (int)motionTarget.height);
    }
    scheduleMotionVectorDump(ctx.cmd, motionTarget, "temporal_motion_batch_target");
    pending.clear();
}

} // namespace SceneRuntime
