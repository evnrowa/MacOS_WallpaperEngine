#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#include "Metal/RenderTargetPool.h"
#include "SceneReflectionCapture.h"
#include "SceneRendererHelpers.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>

namespace SceneRuntime {

namespace {

static bool comboEnabled(const std::map<std::string, int>& combos, const char* name) {
    const auto it = combos.find(name);
    return it != combos.end() && it->second != 0;
}

static bool shaderUsesMipMappedReflection(const std::string& shaderName) {
    return shaderName == "genericimage2" ||
           shaderName == "genericimage3" ||
           shaderName == "genericimage4" ||
           shaderName == "generic3" ||
           shaderName == "generic4" ||
           shaderName == "foliage4" ||
           shaderName == "fur4" ||
           shaderName == "chroma4";
}

} // namespace

void SceneRenderer::endSceneEncoderCtx(RenderFrameContext& ctx,
                                       EncoderBreakReason reason) {
    if (ctx.sceneEnc) {
        [ctx.sceneEnc endEncoding];
        ctx.encoderBoundaryStats.noteClose(TrackedEncoderKind::Scene, reason);
        ctx.sceneEnc = nil;
        ctx.sceneEncDst = nil;
        ctx.sceneEncDepth = nil;
        ctx.sceneBindings.reset();
    }
    // The model batching cursor is meaningful only for the currently open
    // shared scene encoder.  Centralizing the reset here prevents a helper
    // that closes/replaces sceneEnc from leaving a stale batch count behind.
    ctx.modelSceneEncoder = nil;
    ctx.modelSceneEncoderDraws = 0;
}

void SceneRenderer::invalidateFullPingPongSyncCtx(RenderFrameContext& ctx) {
    ctx.fullPingPongDirtyValid = false;
    ctx.fullPingPongDirtyRect.reset();
}

id<MTLRenderCommandEncoder> SceneRenderer::ensureSceneEncoderCtx(
    RenderFrameContext& ctx,
    const ScenePass& pass,
    id<MTLTexture> dst,
    const std::map<std::string, int>& combos,
    std::optional<uint8_t> blendModeOverride,
    bool preserveDestination,
    bool destinationKnownEmpty,
    std::optional<MTLClearColor> clearColor,
    std::optional<MTLColorWriteMask> writeMaskOverride,
    const Metal::WEPipeline** outPreflightPipeline,
    const Metal::WEPipeline* preflightPipelineHint) {
    if (outPreflightPipeline) {
        *outPreflightPipeline = nullptr;
    }
    if (!m_we || !dst) return nil;
    const bool reflectionPass = comboEnabled(combos, "REFLECTION") &&
                                shaderUsesMipMappedReflection(pass.shaderName);
    const bool wantsDepth =
        pass.depthtest == WallpaperEngine::Data::Model::DepthtestMode_Enabled ||
        pass.depthwrite == WallpaperEngine::Data::Model::DepthwriteMode_Enabled;
    id<MTLTexture> depthTexture = wantsDepth ? modelDepthTextureForColorTarget(dst) : nil;
    const MTLPixelFormat depthPixelFormat =
        depthTexture ? MTLPixelFormatDepth32Float : MTLPixelFormatInvalid;
    const uint8_t blendMode = blendModeOverride.has_value() ? *blendModeOverride : (uint8_t)pass.blending;
    const uint8_t encSampleCount = (uint8_t)std::max<NSUInteger>(1u, dst.sampleCount);
    const bool hasSceneLightCombos =
        !m_activeSceneLights.pointColor.empty() ||
        !m_activeSceneLights.spotColor.empty() ||
        !m_activeSceneLights.tubeColor.empty() ||
        !m_activeSceneLights.directionalColor.empty();
    std::map<std::string, int> preflightCombosWithLights;
    const std::map<std::string, int>* preflightCombosPtr = &combos;
    if (hasSceneLightCombos) {
        preflightCombosWithLights = combos;
        if (!m_activeSceneLights.pointColor.empty()) {
            preflightCombosWithLights["LIGHTS_POINT"] = (int)m_activeSceneLights.pointColor.size();
        }
        if (!m_activeSceneLights.spotColor.empty()) {
            preflightCombosWithLights["LIGHTS_SPOT"] = (int)m_activeSceneLights.spotColor.size();
        }
        if (!m_activeSceneLights.tubeColor.empty()) {
            preflightCombosWithLights["LIGHTS_TUBE"] = (int)m_activeSceneLights.tubeColor.size();
        }
        if (!m_activeSceneLights.directionalColor.empty()) {
            preflightCombosWithLights["LIGHTS_DIRECTIONAL"] = (int)m_activeSceneLights.directionalColor.size();
        }
        preflightCombosPtr = &preflightCombosWithLights;
    }
    const Metal::WEPipeline* preflight = preflightPipelineHint;
    if (!preflight || !preflight->ok || !preflight->pso ||
        preflight->depthPixelFormat != depthPixelFormat) {
        preflight = m_we->get(pass.shaderName, *preflightCombosPtr, *ctx.assets,
                              dst.pixelFormat, blendMode, writeMaskOverride,
                              -1, encSampleCount, false, false, nullptr,
                              depthPixelFormat);
    }
    if (!preflight || !preflight->ok || !preflight->pso) return nil;
    if (outPreflightPipeline) {
        *outPreflightPipeline = preflight;
    }
    if (ctx.sceneEnc && ctx.sceneEncDst == dst && ctx.sceneEncDepth == depthTexture && !reflectionPass) {
        return ctx.sceneEnc;
    }

    const EncoderBreakReason incompatibleReason = reflectionPass
        ? EncoderBreakReason::ReflectionSnapshot
        : ((ctx.sceneEncDst != dst)
            ? EncoderBreakReason::ColorAttachment
            : ((ctx.sceneEncDepth != depthTexture)
                ? EncoderBreakReason::DepthAttachment
                : EncoderBreakReason::Unknown));
    endSceneEncoderCtx(ctx, incompatibleReason);

    if (reflectionPass && dst == ctx.full) {
        bool preparedReflection = false;
        if (!ctx.fullKnownEmpty) {
            id<MTLTexture> source = sampleableSceneTextureCtx(ctx, ctx.full, ctx.fullRtName);
            preparedReflection = updateMipMappedFrameBuffer(ctx.cmd, m_rts, source);
            if (preparedReflection) {
                ctx.frameStats.blitEncoders++;
            }
        }
        if (!preparedReflection) {
            const MTLClearColor reflectionClear =
                clearColor.value_or(MTLClearColorMake(0.0, 0.0, 0.0, 0.0));
            if (clearMipMappedFrameBuffer(
                    ctx.cmd, m_rts, reflectionClear,
                    &ctx.encoderBoundaryStats)) {
                ctx.frameStats.renderEncoders++;
                ctx.frameStats.blitEncoders++;
                ctx.encoderBoundaryStats.noteLegacyStandalone(
                    StandaloneEncoderSource::Reflection);
            }
        }
    }

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = dst;
    const bool needsBlendLoad = (blendMode == (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent) ||
                                (blendMode == (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Additive) ||
                                (blendMode == Metal::kWEBlendModeSrcAlphaAdditive);
    rp.colorAttachments[0].loadAction = (preserveDestination || (needsBlendLoad && !destinationKnownEmpty)) ? MTLLoadActionLoad : MTLLoadActionClear;
    if (clearColor.has_value()) {
        rp.colorAttachments[0].clearColor = *clearColor;
    } else {
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    }
    // MSAA: when the scene FB is multisample, preserve both the MSAA
    // samples (for subsequent loads continuing the composite) and
    // populate the pool's single-sample resolve texture on endEncoding
    // so BLENDMODE shaders reading _rt_FullFrameBuffer as g_Texture4
    // get an up-to-date resolved copy.  We use
    // StoreAndMultisampleResolve which does both.
    if (encSampleCount > 1) {
        id<MTLTexture> resolveTex = nil;
        if (dst == ctx.fullPrimary) {
            resolveTex = m_rts.getResolveTexture("_rt_FullFrameBuffer");
        } else if (dst == ctx.fullSecondary) {
            resolveTex = m_rts.getResolveTexture("_rt_FullFrameBuffer_Copy");
        }
        if (resolveTex && resolveTex != dst) {
            rp.colorAttachments[0].resolveTexture = resolveTex;
            rp.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
        } else {
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        }
    } else {
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    }
    const bool clearDepth =
        depthTexture && m_modelDepthClearedFrame != ctx.frameIndex;
    if (depthTexture) {
        rp.depthAttachment.texture = depthTexture;
        rp.depthAttachment.loadAction = clearDepth ? MTLLoadActionClear : MTLLoadActionLoad;
        rp.depthAttachment.clearDepth = 1.0;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
    }

    ctx.sceneEnc = [ctx.cmd renderCommandEncoderWithDescriptor:rp];
    if (!ctx.sceneEnc) {
        ctx.sceneEncDst = nil;
        ctx.sceneEncDepth = nil;
        ctx.sceneBindings.reset();
        return nil;
    }
    if (clearDepth) {
        m_modelDepthClearedFrame = ctx.frameIndex;
    }
    ctx.sceneEnc.label = @"sceneEnc";
    ctx.sceneEncDst = dst;
    ctx.sceneEncDepth = depthTexture;
    ctx.sceneBindings.reset();
    ctx.frameStats.renderEncoders++;
    ctx.frameStats.sceneEncoders++;
    ctx.encoderBoundaryStats.noteOpen(TrackedEncoderKind::Scene);
    return ctx.sceneEnc;
}

void SceneRenderer::flushPendingColorBlendBatchCtx(RenderFrameContext& ctx) {
    if (ctx.pendingColorBlendBatch.empty() || !m_we) return;

    ScenePass blendPass;
    blendPass.shaderName = "genericimage3";
    blendPass.type = PassType::Material;
    blendPass.blending = WallpaperEngine::Data::Model::BlendingMode_Normal;

    id<MTLTexture> batchDst = ctx.full ? ctx.full : ctx.fullPrimary;
    if (!batchDst) {
        ctx.pendingColorBlendBatch.clear();
        ctx.pendingColorBlendBatchUnionScissor.reset();
        return;
    }

    const bool useFbFetch = !ctx.fullKnownEmpty && ctx.full;

    id<MTLTexture> screenSnapshot = nil;
    std::string screenSnapshotName;
    if (!useFbFetch) {
        if (ctx.fullKnownEmpty) {
            screenSnapshot = m_textures.transparentTexture();
            screenSnapshotName = "util/transparent";
        } else {
            // When the batchDst (scene FB) is MSAA, the shader cannot
            // directly sample the multisample texture — it must read the
            // pool's single-sample resolve sibling, which is kept in
            // sync via StoreAndMultisampleResolve on each scene-encoder
            // endEncoding.  We always sample the resolve of the OTHER
            // half of the ping-pong (matching the non-MSAA behaviour
            // that samples the opposite partner).
            const bool dstIsPrimary = (batchDst == ctx.fullPrimary);
            const char* snapshotRT = dstIsPrimary ? "_rt_FullFrameBuffer_Copy" : "_rt_FullFrameBuffer";
            if (batchDst.sampleCount > 1) {
                screenSnapshot = m_rts.getResolveTexture(snapshotRT);
            } else {
                if (dstIsPrimary) {
                    screenSnapshot = ctx.fullSecondary ? ctx.fullSecondary : m_rts.getTexture("_rt_FullFrameBuffer_Copy");
                } else {
                    screenSnapshot = ctx.fullPrimary ? ctx.fullPrimary : m_rts.getTexture("_rt_FullFrameBuffer");
                }
            }
            screenSnapshotName = snapshotRT;
        }

        if (!ctx.fullKnownEmpty && (!screenSnapshot || screenSnapshot == batchDst ||
                                    screenSnapshot.width != batchDst.width ||
                                    screenSnapshot.height != batchDst.height)) {
            ctx.pendingColorBlendBatch.clear();
            ctx.pendingColorBlendBatchUnionScissor.reset();
            return;
        }
    }

    endSceneEncoderCtx(ctx, EncoderBreakReason::ColorBlendBatch);

    // MSAA: the resolve texture is already kept in sync by
    // StoreAndMultisampleResolve at each scene-encoder endEncoding, so
    // the blit-copy below is unnecessary (and would anyway be invalid
    // because blit can't cross sampleCount boundaries).  Non-MSAA: keep
    // the existing ping-pong snapshot copy.
    const bool msaaPath = (batchDst.sampleCount > 1);
    if (!useFbFetch && !ctx.fullKnownEmpty && ctx.full && screenSnapshot && !msaaPath) {
        id<MTLBlitCommandEncoder> prefill = [ctx.cmd blitCommandEncoder];
        ctx.frameStats.blitEncoders++;
        if (prefill) {
            const MTLSize size = MTLSizeMake(batchDst.width, batchDst.height, 1);
            [prefill copyFromTexture:ctx.full
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:size
                           toTexture:screenSnapshot
                    destinationSlice:0
                    destinationLevel:0
                   destinationOrigin:MTLOriginMake(0, 0, 0)];
            [prefill endEncoding];
        }
    }

    bool drewAny = false;
    const bool applyAspectFitFinal = false;
    for (const auto& pending : ctx.pendingColorBlendBatch) {
        if (!pending.current) continue;

        const std::map<std::string, int>& combos = colorBlendCombosForMode(pending.colorBlendMode);

        std::array<id<MTLTexture>, 16> texSlots = {nil};
        texSlots[0] = pending.current;
        texSlots[4] = useFbFetch ? nil : screenSnapshot;

        std::array<std::string, 16> texNames = {};
        texNames[4] = useFbFetch ? "" : screenSnapshotName;

        const auto samplers = buildSamplerSlotsCtx(texNames);
        const Metal::WEPipeline* preflight = nullptr;
        id<MTLRenderCommandEncoder> enc = ensureSceneEncoderCtx(ctx, blendPass, batchDst, combos, std::nullopt,
                                                                 !ctx.fullKnownEmpty || drewAny, ctx.fullKnownEmpty && !drewAny,
                                                                 ctx.finalSceneClear, ctx.finalSceneWriteMask,
                                                                 &preflight);
        // objectAlpha was already folded into pending.current during the
        // material pass (via g_Color4.w *= objectAlpha in the uniform writer
        // for shaders without g_UserAlpha, e.g. genericimage4).  Passing
        // pending.objectAlpha here would fold it again, giving effective
        // objectAlpha² opacity — measurably weakening overlay composites.
        // Long Island 图层 17 (colorBlendMode=11, alpha=0.8) went from
        // max Δ=31 to max Δ=39 (≈26% stronger) when passing 1.0 here.
        const float flushAlpha = 1.0f;
        glm::vec4 passthroughColor4 = pending.objectColor4;
        passthroughColor4.r = 1.0f;
        passthroughColor4.g = 1.0f;
        passthroughColor4.b = 1.0f;
        const bool didDrawBlend = enc &&
            drawWEFullscreenIntoEncoder(enc, *ctx.assets, *ctx.scene, blendPass, batchDst, texSlots, &texNames, samplers,
                                        combos, std::nullopt, flushAlpha, passthroughColor4,
                                        std::nullopt, std::nullopt, std::nullopt, pending.scissor,
                                        applyAspectFitFinal ? std::optional<vector_float2>(vector_float2{1.0f, 1.0f}) : std::nullopt,
                                        applyAspectFitFinal ? std::optional<vector_float2>(vector_float2{0.0f, 0.0f}) : std::nullopt,
                                        WEQuadSpace::Scene, pending.clipQuadVertices, ctx.timeSeconds, &ctx.sceneBindings,
                                        ctx.finalSceneWriteMask, useFbFetch ? (int8_t)4 : (int8_t)-1,
                                        1.0f, std::nullopt, std::nullopt, 1.0f,
                                        useFbFetch ? nullptr : preflight);
        drewAny = drewAny || didDrawBlend;
    }

    ctx.pendingColorBlendBatch.clear();
    ctx.pendingColorBlendBatchUnionScissor.reset();
    if (drewAny) {
        ctx.full = batchDst;
        ctx.fullRtName = (batchDst == ctx.fullPrimary) ? "_rt_FullFrameBuffer" : "_rt_FullFrameBuffer_Copy";
        ctx.fullKnownEmpty = false;
        invalidateFullPingPongSyncCtx(ctx);
        ctx.writtenRTs.insert((__bridge const void*)batchDst);
    }
}

} // namespace SceneRuntime
