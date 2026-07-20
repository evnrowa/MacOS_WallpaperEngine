// SceneRendererEffectPassStages.mm - effect-pass execution stages extracted from SceneRendererImageObject.mm.
#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#import <Foundation/Foundation.h>
#import <CoreText/CoreText.h>

#include "Metal/RenderTargetPool.h"
#include "Metal/MetalPipelineCache.h"
#include "Metal/MetalRenderer.h"
#include "Metal/SignpostScope.h"
#include "Metal/WEEffectPipelineCache.h"
#include "Assets/TextureLoader.h"
#include "EvaluatedScene.h"
#include "TransformResolver.h"
#include "PuppetAnimationController.h"
#include "ViewportPlacement.h"
#include "PuppetPipeline.h"
#include "PuppetRenderPlan.h"

#include "WallpaperEngine/Logging/Log.h"
#include "WallpaperEngine/Data/Assets/Texture.h"

#include <unordered_set>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <vector>
#include <unordered_map>
#include <nlohmann/json.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "SceneFakeClock.h"
#include "DeferredFinalRoiMath.h"
#include "HashCombine.h"
#include "TextPropAccessors.h"
#include "TextLayerRasterScale.h"
#include "TextLayerRasterUtils.h"
#include "TextLayerRenderer.h"
#include "ImageObjectPassReaders.h"
#include "ImageObjectEffectPredicates.h"
#include "ImageObjectDeferredFinalGeom.h"
#include "ShaderMotionTextures.h"
#include "PuppetSkinDeltaStats.h"
#include "SceneBillboardProjection.h"
#include "SceneQuadAlignment.h"
#include "SceneRendererHelpers.h"
#include "SceneTextGeometry.h"
#include "SceneCompositeColorPolicy.h"
#include "SceneShaderPassPredicates.h"
#include "SceneShaderMetadata.h"
#include "SceneRendererEffectProfile.h"
#include "EffectInputJndProbe.h"
#include "Script/WEScriptRuntime.h"

namespace SceneRuntime {

// Effect-pass loop sub-phase: refine this pass's scissor (subrect-canvas + viewport-
// effect). Hoisted verbatim from the effect loop; the trace statics move in, the 3
// scissor helpers re-create as thin wrappers over their *Ctx forms, geometry via geom.
void SceneRenderer::applyEffectPassScissorsCtx(
    RenderFrameContext& ctx, const SceneObject& obj, const EffectPassGeometry& geom,
    const ScenePass& pass, size_t effectPassIndex, id<MTLTexture> dst,
    const std::string& dstName, bool useAspectFit, bool kSubrectEffectScissor,
    float kSubrectEffectScissorPadPx, std::optional<MTLScissorRect>& passScissor,
    bool& passUsesSubrectScissor, bool& passUsesViewportScissor) {
    const auto& usesSubrectCanvas = geom.usesSubrectCanvas;
    const auto& croppedSize = geom.croppedSize;
    const auto& effectCanvasSize = geom.effectCanvasSize;
    const auto& visibleOffsetInLogical = geom.visibleOffsetInLogical;
    const auto& effectGuardPadPx = geom.effectGuardPadPx;
    auto subrectEffectScissorForDst = [&](id<MTLTexture> dstRef) {
        return subrectEffectScissorForDstCtx(dstRef, kSubrectEffectScissor, usesSubrectCanvas,
                                             croppedSize, effectCanvasSize, visibleOffsetInLogical,
                                             effectGuardPadPx, kSubrectEffectScissorPadPx);
    };
    auto viewportEffectGuardForDst = [&](id<MTLTexture> dstRef) {
        return viewportEffectGuardForDstCtx(ctx, dstRef);
    };
    auto shineViewportEffectGuardForPass = [&](const ScenePass& p, id<MTLTexture> dstRef) {
        return shineViewportEffectGuardForPassCtx(obj, p, dstRef);
    };
    static const bool kSubrectEffectScissorTrace =
        envFlag("SCENE_EFFECT_SUBRECT_SCISSOR_TRACE", false);
    static std::unordered_set<std::string> s_loggedSubrectEffectScissors;
    static const bool kViewportEffectScissorTrace =
        envFlag("SCENE_VIEWPORT_EFFECT_SCISSOR_TRACE", false);
    static std::unordered_set<std::string> s_loggedViewportEffectScissors;
        if (auto subrectScissor = subrectEffectScissorForDst(dst)) {
            passScissor = passScissor.has_value()
                ? intersectScissorRects(*passScissor, *subrectScissor)
                : subrectScissor;
            passUsesSubrectScissor = passScissor.has_value();
            if (passUsesSubrectScissor && kSubrectEffectScissorTrace) {
                const std::string logKey =
                    std::to_string(obj.id) + ":" +
                    std::to_string(pass.effectInstanceId.value_or((int)effectPassIndex)) + ":" +
                    pass.shaderName + ":" + dstName + "@" +
                    std::to_string((int)dst.width) + "x" + std::to_string((int)dst.height);
                if (s_loggedSubrectEffectScissors.insert(logKey).second) {
                    sLog.out("[EffectSubrectScissor] obj=", obj.id,
                             " name=", obj.name,
                             " shader=", pass.shaderName,
                             " dst=", dstName,
                             " size=", (int)dst.width, "x", (int)dst.height,
                             " visibleOffset=", visibleOffsetInLogical.x + effectGuardPadPx.x,
                             ",", visibleOffsetInLogical.y + effectGuardPadPx.y,
                             " cropped=", croppedSize.x, "x", croppedSize.y,
                             " pad=", kSubrectEffectScissorPadPx,
                             " scissor=", passScissor->x, ",", passScissor->y,
                             " ", passScissor->width, "x", passScissor->height);
                }
            }
        }
        std::optional<float> viewportEffectGuardPx;
        const bool viewportEffectScissorTarget = [&]() {
            if (isShineViewportScissorShader(pass.shaderName)) {
                if (!pass.target.has_value() || !isViewportScaledEffectTargetName(dstName)) {
                    return false;
                }
                viewportEffectGuardPx = shineViewportEffectGuardForPass(pass, dst);
                return viewportEffectGuardPx.has_value();
            }
            if (!viewportScissorSafeForEffectShader(pass.shaderName)) {
                return false;
            }
            if (!(useAspectFit ||
                  (pass.target.has_value() && isViewportScaledEffectTargetName(dstName)))) {
                return false;
            }
            viewportEffectGuardPx = viewportEffectGuardForDst(dst);
            return true;
        }();
        // Text layers are authored in the 16:9 ortho canvas but their glyphs/
        // effects (blur, shine) ARE the visible text composite — clipping them
        // to the viewport-visible UV sub-rect crops the text left/right on
        // non-16:9 displays (e.g. "SATURDAY" -> "ATURDA").  Exempt text from
        // the viewport-effect-scissor; it still scissors to its own text-region
        // bounds (passScissor), just not to the cropped viewport window.
        if (viewportEffectScissorTarget &&
            ctx.viewportEffectScissorEnabled &&
            ctx.viewportCropActive &&
            !obj.textLayer &&
            !ctx.activeComposeLayer.has_value() &&
            dst) {
            const float viewportGuardPx = viewportEffectGuardPx.value_or(viewportEffectGuardForDst(dst));
            if (auto viewportScissor = scissorFromUvRect(ctx.viewportVisibleUvRect,
                                                         dst,
                                                         viewportGuardPx)) {
                if (passScissor.has_value()) {
                    if (auto clipped = intersectScissorRects(*passScissor, *viewportScissor)) {
                        passScissor = clipped;
                        passUsesViewportScissor = true;
                    }
                } else {
                    passScissor = viewportScissor;
                    passUsesViewportScissor = true;
                }
                if (passUsesViewportScissor && kViewportEffectScissorTrace) {
                    const std::string logKey =
                        std::to_string(obj.id) + ":" +
                        std::to_string(pass.effectInstanceId.value_or((int)effectPassIndex)) + ":" +
                        pass.shaderName + ":" + dstName + "@" +
                        std::to_string((int)dst.width) + "x" + std::to_string((int)dst.height);
                    if (s_loggedViewportEffectScissors.insert(logKey).second) {
                        sLog.out("[ViewportEffectScissor] obj=", obj.id,
                                 " name=", obj.name,
                                 " shader=", pass.shaderName,
                                 " dst=", dstName,
                                 " size=", (int)dst.width, "x", (int)dst.height,
                                 " uv=", ctx.viewportVisibleUvRect.x, ",",
                                 ctx.viewportVisibleUvRect.y, "-",
                                 ctx.viewportVisibleUvRect.z, ",",
                                 ctx.viewportVisibleUvRect.w,
                                 " guard=", viewportGuardPx,
                                 " scissor=", passScissor->x, ",", passScissor->y,
                                 " ", passScissor->width, "x", passScissor->height);
                    }
                }
            }
        }
}

// Effect-pass loop sub-phase: precise-blur local-RT destination override (env-gated).
// Hoisted verbatim from the effect loop; the 3 kPreciseBlur* statics move in.
void SceneRenderer::maybeApplyPreciseBlurLocalRTCtx(
    RenderFrameContext& ctx, const SceneObject& obj, ImageObjectRenderCursor& cur,
    const ScenePass& pass, size_t effectPassIndex,
    std::unordered_map<std::string, std::string>& localizedEffectTargetAliases,
    std::string& dstName) {
    auto& scene = *ctx.scene;
    const auto& compSize = ctx.compSize;
    auto& current = cur.current;
    auto& textEffectLocalRTActive = cur.textEffectLocalRTActive;
    static const bool kPreciseBlurLocalRT =
    envFlag("SCENE_BLUR_PRECISE_LOCAL_RT", true);
    static const bool kPreciseBlurLocalRTAuthoredFull =
    envFlag("SCENE_BLUR_PRECISE_LOCAL_RT_AUTHORED_FULL", true);
    static const bool kPreciseBlurLocalRTTrace =
    envFlag("SCENE_BLUR_PRECISE_LOCAL_RT_TRACE", false);
        if (kPreciseBlurLocalRT &&
            pass.target.has_value() &&
            *pass.target == "_rt_FullCompoBuffer1" &&
            isPreciseBlurShaderName(pass.shaderName) &&
            !passComboEnabled(pass, "VERTICAL") &&
            current != nil) {
            const int localW = std::max(1, (int)current.width);
            const int localH = std::max(1, (int)current.height);
            int authoredW = std::max(1, (int)std::lround(compSize.x));
            int authoredH = std::max(1, (int)std::lround(compSize.y));
            if (textEffectLocalRTActive) {
                authoredW = localW;
                authoredH = localH;
                if (const auto authored = m_rts.authoredSizeFor(current)) {
                    authoredW = std::max(1, authored->first);
                    authoredH = std::max(1, authored->second);
                }
            }
            const std::string localName =
                "_rt_localBlurPrecise_" + std::to_string(obj.id) + "_" +
                std::to_string(pass.effectInstanceId.value_or((int)effectPassIndex));
            scene.rts.create(localName);
            const PixelExtent logicalExtent = kPreciseBlurLocalRTAuthoredFull
                ? PixelExtent{authoredW, authoredH}
                : PixelExtent{localW, localH};
            m_rts.configureExtent(
                localName,
                RenderTargetExtent{
                    .physical = {localW, localH},
                    .logical = logicalExtent,
                    .domain = (localW < logicalExtent.width ||
                               localH < logicalExtent.height)
                        ? RenderResolutionDomain::ObjectInternal
                        : RenderResolutionDomain::AuthoredExact,
                    .uniformSemantic = ResolutionUniformSemantic::AuthoredLogical,
                    .resolutionEpoch = ctx.resolution.epoch,
                });
            localizedEffectTargetAliases[localEffectAliasKey(pass, *pass.target)] = localName;
            dstName = localName;
            if (kPreciseBlurLocalRTTrace) {
                static std::unordered_set<std::string> s_loggedPreciseBlurLocalRT;
                const std::string logKey = std::to_string(obj.id) + ":" + dstName;
                if (s_loggedPreciseBlurLocalRT.insert(logKey).second) {
                    sLog.out("[PreciseBlurLocalRT] obj=", obj.id,
                             " name=", obj.name,
                             " target=", *pass.target,
                             " local=", dstName,
                             " size=", localW, "x", localH,
                             " authored=", authoredW, "x", authoredH);
                }
            }
        }
}

// Effect-pass loop sub-phase: shine local-RT destination override (env-gated).
// Hoisted verbatim from the effect loop; kShineLocalRT{,Trace} statics move in,
// effectTargetBaseScaleForName re-creates as a thin wrapper.
void SceneRenderer::maybeApplyShineLocalRTCtx(
    RenderFrameContext& ctx, const SceneObject& obj, ImageObjectRenderCursor& cur,
    const ScenePass& pass, size_t effectPassIndex, float shineRTScale,
    std::unordered_map<std::string, std::string>& localizedEffectTargetAliases,
    std::string& dstName) {
    auto& scene = *ctx.scene;
    const auto& compSize = ctx.compSize;
    auto& current = cur.current;
    auto& textEffectLocalRTActive = cur.textEffectLocalRTActive;
    auto effectTargetBaseScaleForName = [&](const std::string& name) {
        return effectTargetBaseScaleForNameCtx(ctx, name);
    };
    static const bool kShineLocalRT =
    envFlag("SCENE_SHINE_LOCAL_RT", true);
        static const bool kShineLocalRTTrace =
    envFlag("SCENE_SHINE_LOCAL_RT_TRACE", false);
        const bool textShineLocalRT =
            textEffectLocalRTActive &&
            obj.textLayer &&
            current != nil;
        const bool objectShineLocalRT =
            !textShineLocalRT &&
            current != nil &&
            ((int)current.width != std::max(1, (int)std::lround(compSize.x)) ||
             (int)current.height != std::max(1, (int)std::lround(compSize.y)));
        if (kShineLocalRT &&
            (shineRTScale < 0.999f || textShineLocalRT || objectShineLocalRT) &&
            pass.target.has_value() &&
            isShineViewportScissorShader(pass.shaderName) &&
            isShineLocalRtTargetName(*pass.target)) {
            const float baseScale = effectTargetBaseScaleForName(*pass.target);
            const float sourceW = current != nil ? (float)current.width : compSize.x;
            const float sourceH = current != nil ? (float)current.height : compSize.y;
            float logicalSourceW = sourceW;
            float logicalSourceH = sourceH;
            if (current != nil) {
                if (const auto authored = m_rts.authoredSizeFor(current)) {
                    logicalSourceW = (float)std::max(1, authored->first);
                    logicalSourceH = (float)std::max(1, authored->second);
                }
            }
            const auto scaleToPixels = [&](float value) -> int {
                if (textShineLocalRT) {
                    return std::max(1, (int)std::lround(value));
                }
                return std::max(1, (int)std::floor(value + 0.0001f));
            };
            const int authoredW = scaleToPixels(logicalSourceW * baseScale);
            const int authoredH = scaleToPixels(logicalSourceH * baseScale);
            const float qualityScale = textShineLocalRT ? 1.0f : shineRTScale;
            const int localW = scaleToPixels(sourceW * baseScale * qualityScale);
            const int localH = scaleToPixels(sourceH * baseScale * qualityScale);
            const std::string localName = textShineLocalRT
                ? ("_rt_localTextShine_" + std::to_string(obj.id) + "_" +
                   std::to_string(pass.effectInstanceId.value_or((int)effectPassIndex)) +
                   "_" + *pass.target)
                : ("_rt_localShine_" + *pass.target);
            scene.rts.create(localName);
            m_rts.configureExtent(
                localName,
                RenderTargetExtent{
                    .physical = {localW, localH},
                    .logical = {authoredW, authoredH},
                    .domain = (localW < authoredW || localH < authoredH)
                        ? RenderResolutionDomain::ObjectInternal
                        : RenderResolutionDomain::AuthoredExact,
                    .uniformSemantic = ResolutionUniformSemantic::AuthoredLogical,
                    .resolutionEpoch = ctx.resolution.epoch,
                });
            localizedEffectTargetAliases[localEffectAliasKey(pass, *pass.target)] = localName;
            dstName = localName;
            if (kShineLocalRTTrace) {
                static std::unordered_set<std::string> s_loggedShineLocalRT;
                const std::string logKey = std::to_string(obj.id) + ":" +
                                           std::to_string(pass.effectInstanceId.value_or(-1)) + ":" +
                                           *pass.target;
                if (s_loggedShineLocalRT.insert(logKey).second) {
                    sLog.out("[ShineLocalRT] obj=", obj.id,
                             " name=", obj.name,
                             " shader=", pass.shaderName,
                             " target=", *pass.target,
                             " local=", localName,
                             " size=", localW, "x", localH,
                             " source=", (int)sourceW, "x", (int)sourceH,
                             " authored=", authoredW, "x", authoredH,
                             " scale=", shineRTScale);
                }
            }
        }
}

// Effect-pass loop sub-phase: text-effect local-RT destination override (gated by
// the cursor's textEffectLocalRTActive). Hoisted verbatim from the effect loop.
void SceneRenderer::maybeApplyTextEffectLocalRTCtx(
    RenderFrameContext& ctx, const SceneObject& obj, ImageObjectRenderCursor& cur,
    const ScenePass& pass, size_t effectPassIndex,
    std::unordered_map<std::string, std::string>& localizedEffectTargetAliases,
    std::string& dstName) {
    auto& scene = *ctx.scene;
    auto& current = cur.current;
    auto& textEffectLocalRTActive = cur.textEffectLocalRTActive;
        if (textEffectLocalRTActive &&
            pass.target.has_value() &&
            *pass.target == "_rt_FullCompoBuffer1" &&
            current != nil) {
            const int localW = std::max(1, (int)current.width);
            const int localH = std::max(1, (int)current.height);
            int logicalW = localW;
            int logicalH = localH;
            if (const auto authored = m_rts.authoredSizeFor(current)) {
                logicalW = std::max(1, authored->first);
                logicalH = std::max(1, authored->second);
            }
            const std::string localName =
                "_rt_localTextTarget_" + std::to_string(obj.id) + "_" +
                std::to_string(pass.effectInstanceId.value_or((int)effectPassIndex)) +
                "_" + std::to_string(effectPassIndex);
            scene.rts.create(localName);
            m_rts.configureExtent(
                localName,
                RenderTargetExtent{
                    .physical = {localW, localH},
                    .logical = {logicalW, logicalH},
                    .domain = (localW < logicalW || localH < logicalH)
                        ? RenderResolutionDomain::ObjectInternal
                        : RenderResolutionDomain::AuthoredExact,
                    .uniformSemantic = ResolutionUniformSemantic::AuthoredLogical,
                    .resolutionEpoch = ctx.resolution.epoch,
                });
            localizedEffectTargetAliases[localEffectAliasKey(pass, *pass.target)] = localName;
            localizedEffectTargetAliases[localEffectAliasFallbackKey(*pass.target)] = localName;
            dstName = localName;
        }
}

// Effect-pass loop sub-phase: non-WE (Metal-native) fallback effect draw — the copy-
// scissored path + the reused-effectEnc path. Hoisted verbatim from the effect loop;
// effectEnc* re-alias from cur, ctx state (cmd/frameStats/writtenRTs) from ctx.
void SceneRenderer::drawEffectPassFallbackCtx(
    RenderFrameContext& ctx, ImageObjectRenderCursor& cur, bool useCopyScissoredEffectPass,
    Metal::ShaderKind kind, id<MTLTexture> dst, const std::array<id<MTLTexture>, 16>& texSlots,
    Metal::ComboMask mask, const FragmentUniforms& u, bool isFirstDrawPass, uint8_t effectiveBlend,
    const std::optional<MTLScissorRect>& passScissor,
    const std::optional<MTLScissorRect>& effectDrawScissor) {
    auto& cmd = ctx.cmd;
    auto& frameStats = ctx.frameStats;
    auto& writtenRTs = ctx.writtenRTs;
    auto& effectEnc = cur.effectEnc;
    auto& effectEncDst = cur.effectEncDst;
    auto& effectEncMotionDst = cur.effectEncMotionDst;
    auto& effectEncMotionCoverageDst = cur.effectEncMotionCoverageDst;
    auto& effectBindings = cur.effectBindings;
    auto endEffectEncoder = [&](EncoderBreakReason reason) {
        if (!effectEnc) return;
        [effectEnc endEncoding];
        ctx.encoderBoundaryStats.noteClose(TrackedEncoderKind::Effect, reason);
    };
        if (useCopyScissoredEffectPass && kind != Metal::ShaderKind::Copy) {
            if (effectEnc) {
                endEffectEncoder(EncoderBreakReason::ScissorPreserve);
	                effectEnc = nil;
	                effectEncDst = nil;
	                effectEncMotionDst = nil;
	                effectEncMotionCoverageDst = nil;
	            }
            std::array<id<MTLTexture>, 16> copySlots = {texSlots[0], nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};

            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = dst;
            rp.colorAttachments[0].loadAction = colorLoadActionForDraw(
                false, false, true, true);
            rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;

            endSceneEncoderCtx(ctx, EncoderBreakReason::ObjectLocalPasses);
            id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
            enc.label = @"effectScissorEnc";
            frameStats.renderEncoders++;
            frameStats.effectEncoders++;
            ctx.encoderBoundaryStats.noteLegacyStandalone(
                StandaloneEncoderSource::EffectScissor);
            if (enc) {
                ctx.encoderBoundaryStats.noteStandaloneOpen(
                    StandaloneEncoderSource::EffectScissor);
            }
            EncoderBindings scissorBindings;
            scissorBindings.reset();
            drawFullscreenIntoEncoder(enc, dst, copySlots, Metal::ShaderKind::Copy, 0, Metal::BlendMode::Disabled, u, std::nullopt, &scissorBindings);
            const auto bm = (isFirstDrawPass && effectiveBlend == WallpaperEngine::Data::Model::BlendingMode_Normal)
                                ? WallpaperEngine::Data::Model::BlendingMode_Normal
                                : effectiveBlend;
            Metal::BlendMode blend = Metal::BlendMode::Disabled;
            if (bm == WallpaperEngine::Data::Model::BlendingMode_Translucent) blend = Metal::BlendMode::Translucent;
            else if (bm == WallpaperEngine::Data::Model::BlendingMode_Additive) blend = Metal::BlendMode::Additive;
            else if (bm == WallpaperEngine::Data::Model::BlendingMode_Normal) blend = Metal::BlendMode::Normal;
            drawFullscreenIntoEncoder(enc, dst, texSlots, kind, mask, blend, u, passScissor, &scissorBindings);
            [enc endEncoding];
            if (enc) {
                ctx.encoderBoundaryStats.noteStandaloneClose(
                    StandaloneEncoderSource::EffectScissor);
            }
        } else {
            const auto bm = (isFirstDrawPass && effectiveBlend == WallpaperEngine::Data::Model::BlendingMode_Normal)
                                ? WallpaperEngine::Data::Model::BlendingMode_Normal
                                : effectiveBlend;
            Metal::BlendMode blend = Metal::BlendMode::Disabled;
            if (bm == WallpaperEngine::Data::Model::BlendingMode_Translucent) blend = Metal::BlendMode::Translucent;
            else if (bm == WallpaperEngine::Data::Model::BlendingMode_Additive) blend = Metal::BlendMode::Additive;
            else if (bm == WallpaperEngine::Data::Model::BlendingMode_Normal) blend = Metal::BlendMode::Normal;
	            if (!effectEnc ||
	                effectEncDst != dst ||
	                effectEncMotionDst != nil ||
	                effectEncMotionCoverageDst != nil) {
	                if (effectEnc) {
                        const EncoderBreakReason reason = effectEncDst != dst
                            ? EncoderBreakReason::ColorAttachment
                            : EncoderBreakReason::MrtAttachments;
                        endEffectEncoder(reason);
                    }
	                effectEncDst = dst;
	                effectEncMotionDst = nil;
	                effectEncMotionCoverageDst = nil;
                const bool dstWritten = writtenRTs.contains((__bridge const void*)dst);
                MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = dst;
                const bool needsBlendLoad = (blend == Metal::BlendMode::Translucent) ||
                                            (blend == Metal::BlendMode::Additive);
                const bool fullOverwriteNoDiscard =
                    scissorCoversTarget(effectDrawScissor, dst.width, dst.height) &&
                    kind != Metal::ShaderKind::Particles;
                rp.colorAttachments[0].loadAction = colorLoadActionForDraw(
                    dstWritten, needsBlendLoad, !dstWritten, fullOverwriteNoDiscard);
                rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                endSceneEncoderCtx(ctx, EncoderBreakReason::ObjectLocalPasses);
                effectEnc = [cmd renderCommandEncoderWithDescriptor:rp];
                effectEnc.label = @"effectEnc";
                effectBindings.reset();
                frameStats.renderEncoders++;
                frameStats.effectEncoders++;
                if (effectEnc) {
                    ctx.encoderBoundaryStats.noteOpen(TrackedEncoderKind::Effect);
                }
            }
            drawFullscreenIntoEncoder(effectEnc, dst, texSlots, kind, mask, blend, u, effectDrawScissor, &effectBindings);
        }
}

// Effect-pass loop sub-phase: post-draw finalize — debug-mask overlay + writtenRTs +
// the working-cursor advance (current/currentMotion reset + ping toggle + drawPassIndex++).
// Hoisted verbatim from the effect loop; cur& carries the cursor, toggles re-create.
void SceneRenderer::finalizeEffectPassDrawCtx(
    RenderFrameContext& ctx, const SceneObject& obj, ImageObjectRenderCursor& cur,
    const ScenePass& pass, id<MTLTexture> dst, const std::string& dstName,
    const std::array<id<MTLTexture>, 16>& texSlots,
    const std::optional<MTLScissorRect>& passScissor, bool distortionEligible,
    bool useTextEffectLocalPingForPass,
    bool framebufferFetchInPlace,
    const MainPingWritePlan* mainPingWritePlan,
    bool debugEffectMaskGreen) {
    auto& writtenRTs = ctx.writtenRTs;
    auto& current = cur.current;
    auto& currentRtName = cur.currentRtName;
    auto& currentMotion = cur.currentMotion;
    auto& currentMotionCoverage = cur.currentMotionCoverage;
    auto& currentMotionPrefersReactiveMask = cur.currentMotionPrefersReactiveMask;
    auto& effectEnc = cur.effectEnc;
    auto& effectEncDst = cur.effectEncDst;
    auto& effectEncMotionDst = cur.effectEncMotionDst;
    auto& effectEncMotionCoverageDst = cur.effectEncMotionCoverageDst;
    auto& effectBindings = cur.effectBindings;
    auto endEffectEncoder = [&](EncoderBreakReason reason) {
        if (!effectEnc) return;
        [effectEnc endEncoding];
        ctx.encoderBoundaryStats.noteClose(TrackedEncoderKind::Effect, reason);
    };
    auto& nextDistortPing = cur.nextDistortPing;
    auto& distortTexA = cur.distortTexA;
    auto& distortTexB = cur.distortTexB;
    auto& nextTextEffectPing = cur.nextTextEffectPing;
    auto& textEffectPingTexA = cur.textEffectPingTexA;
    auto& textEffectPingTexB = cur.textEffectPingTexB;
    auto& drawPassIndex = cur.drawPassIndex;
    auto drawEffectMaskDebugOverlay = [&](id<MTLTexture> dstRef, const ScenePass& p,
                                          const std::array<id<MTLTexture>, 16>& slots,
                                          const std::map<std::string, int>* combos,
                                          std::optional<MTLScissorRect> scissor) {
        drawEffectMaskDebugOverlayCtx(ctx, debugEffectMaskGreen, dstRef, p, slots, combos, scissor);
    };
    auto toggleNextTextEffectPing = [&]() { nextTextEffectPing = (nextTextEffectPing == textEffectPingTexA) ? textEffectPingTexB : textEffectPingTexA; };
    auto toggleNextDistortPing = [&]() { nextDistortPing = (nextDistortPing == distortTexA) ? distortTexB : distortTexA; };
        if (debugEffectMaskGreen && effectEnc) {
            endEffectEncoder(EncoderBreakReason::Debug);
	            effectEnc = nil;
	            effectEncDst = nil;
	            effectEncMotionDst = nil;
	            effectEncMotionCoverageDst = nil;
	            effectBindings.reset();
        }
        drawEffectMaskDebugOverlay(dst, pass, texSlots, nullptr, passScissor);

        writtenRTs.insert((__bridge const void*)dst);
        // Explicit-target passes write to scratch RTs (e.g. godrays' _rt_HalfCompoBuffer{1,2});
        // they must not update `current`/`currentRtName` because "previous" in later
        // passes means the main image-layer ping-pong state, not the last scratch output.
        if (!pass.target.has_value()) {
            current = dst;
		            currentRtName = dstName;
		            currentMotion = nil;
	            currentMotionCoverage = nil;
	            currentMotionPrefersReactiveMask = false;
            if (!framebufferFetchInPlace) {
                if (distortionEligible) toggleNextDistortPing();
                else if (useTextEffectLocalPingForPass) toggleNextTextEffectPing();
                else if (mainPingWritePlan &&
                         !cur.mainPing.commitImplicitWrite(*mainPingWritePlan)) {
                    sLog.error("[MainPingCursor] invalid fallback commit obj=", obj.id,
                               " shader=", pass.shaderName);
                }
            }
        }
        if (!pass.auxiliary) drawPassIndex++;
}

// Effect-pass loop sub-phase: resolve pass.source/textures/binds into texSlots/texNames
// (+ file-mask alignment, on-demand mask gen, passUsesFileMask). MEDIA-adjacent: the
// resolveTextureBinding calls resolve $media bindings — body is VERBATIM so that path is
// byte-identical (the mediaTextureContext arg is debug-only). // LIVE-VALIDATION PENDING.
void SceneRenderer::resolveEffectPassBindingsCtx(
    RenderFrameContext& ctx, const SceneObject& obj, ImageObjectRenderCursor& cur,
    const EffectPassGeometry& geom, const ScenePass& pass, id<MTLTexture> dst,
    id<MTLTexture> maskSource, bool enableMaskScissor,
    std::unordered_map<std::string, std::string>& localizedEffectTargetAliases,
    std::unordered_set<std::string>& generatedMasks,
    std::unordered_set<std::string>& generatedAlignedMasks,
    std::array<id<MTLTexture>, 16>& texSlots, std::array<std::string, 16>& texNames,
    bool& passUsesFileMask, std::optional<MTLScissorRect>& passScissor) {
    auto& scene = *ctx.scene; (void)scene;
    auto& assets = *ctx.assets;
    auto& cmd = ctx.cmd;
    auto& frameStats = ctx.frameStats;
    const float timeSeconds = ctx.timeSeconds;
    auto& current = cur.current;
    auto& effectEnc = cur.effectEnc;
    auto& effectEncDst = cur.effectEncDst;
    auto& effectEncMotionDst = cur.effectEncMotionDst;
    auto& effectEncMotionCoverageDst = cur.effectEncMotionCoverageDst;
    auto& effectBindings = cur.effectBindings;
    auto prepareMaskGeneratorEncoder = [&]() {
        if (effectEnc) {
            [effectEnc endEncoding];
            ctx.encoderBoundaryStats.noteClose(TrackedEncoderKind::Effect,
                                               EncoderBreakReason::MaskBoundary);
            effectEnc = nil;
            effectEncDst = nil;
            effectEncMotionDst = nil;
            effectEncMotionCoverageDst = nil;
            effectBindings.reset();
        }
        endSceneEncoderCtx(ctx, EncoderBreakReason::MaskBoundary);
    };
    static const bool kMediaDebug = envFlag("SCENE_MEDIA_DEBUG", false);
    auto mediaTextureContext = [&](const char* stage, const ScenePass& p, int slot) -> std::string {
        if (!kMediaDebug) return std::string();
        std::ostringstream os;
        os << "obj=" << obj.id << " name=" << obj.name
           << " stage=" << stage
           << " shader=" << p.shaderName
           << " slot=" << slot;
        if (p.effectInstanceId) os << " eff=" << *p.effectInstanceId;
        if (p.effectName) os << " effectName=" << *p.effectName;
        return os.str();
    };
    auto resolveLocalizedEffectTarget = [&](const ScenePass& p, const std::string& targetName) {
        return resolveLocalizedEffectTargetCtx(p, targetName, localizedEffectTargetAliases);
    };
    auto alignedMaskTextureForObject = [&](const std::string& maskName, id<MTLTexture> fileMask,
                                           id<MTLTexture> dstRef, std::string* outAlignedName = nullptr) {
        return alignedMaskTextureForObjectCtx(ctx, cur, generatedAlignedMasks, geom.usesSubrectCanvas,
                                              geom.croppedSize, geom.effectCanvasSize, geom.visibleOffsetInLogical,
                                              geom.effectGuardPadPx, maskName, fileMask, dstRef, outAlignedName);
    };
    auto applyMaskScissorForBinding = [&](const std::string& maskName, id<MTLTexture> fileMask,
                                          id<MTLTexture> boundMask, id<MTLTexture> dstRef,
                                          std::optional<MTLScissorRect>& outScissor) {
        applyMaskScissorForBindingCtx(maskName, fileMask, boundMask, dstRef, outScissor,
                                      enableMaskScissor, geom.usesSubrectCanvas, geom.effectCanvasSize);
    };
        if (pass.source.has_value()) {
            const std::string sourceName = resolveLocalizedEffectTarget(pass, *pass.source);
            texSlots[0] = m_rts.getTexture(sourceName);
            texNames[0] = sourceName;
        }

        for (const auto& tb : pass.textures) {
            if (tb.index < 0 || tb.index >= 16) continue;
            const std::string tbName = effectiveTextureBindingName(tb, &scene.properties);
            if (tb.index == 0) {
                // Match CPass::setupTextureUniforms(): material/override
                // texture slot 0 is the previous pass input, not an authored
                // texture override. Binds/source may still override slot 0
                // through their dedicated paths below.
                continue;
            }
            if (tbName == "previous") {
                texSlots[tb.index] = current;
                texNames[tb.index] = tbName;
                continue;
            }
            if (tbName.rfind("masks/", 0) == 0) {
                passUsesFileMask = true;
                // B：优先使用导出的真实 mask 贴图（materials/masks/*），不存在时才 runtime 生成。
                if (id<MTLTexture> fileMask = m_textures.tryLoadTexture(tbName, assets)) {
                    std::string alignedName;
                    id<MTLTexture> boundMask = geom.bindsNativeFileMasks
                        ? fileMask
                        : alignedMaskTextureForObject(tbName, fileMask, dst, &alignedName);
                    texSlots[tb.index] = boundMask;
                    texNames[tb.index] = (boundMask == fileMask) ? tbName : alignedName;
                    applyMaskScissorForBinding(tbName, fileMask, boundMask, dst, passScissor);
                    continue;
                }

                // on-demand generate mask RT
                const std::string key = tbName;
                if (!generatedMasks.contains(key)) {
                    id<MTLTexture> dstMask = m_rts.getTexture(tbName);
                    if (!dstMask || !maskSource) {
                        continue;
                    }
                    Metal::ShaderKind mk = pickMaskShaderKind();
                    // drawFullscreen() owns a standalone render pass. Close any
                    // reusable effect/scene pass before asking Metal for it.
                    prepareMaskGeneratorEncoder();
                    std::array<id<MTLTexture>, 16> mslots = {maskSource, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
                    const FragmentUniforms mu{timeSeconds, vector_float2{(float)dstMask.width, (float)dstMask.height}, sceneMaskFlipYDefaultOn(),
                                              vector_float2{1.0f, 1.0f}, vector_float2{0.0f, 0.0f}};
                    const bool generated = drawFullscreen(
                        cmd, dstMask, mslots, mk, 0, Metal::BlendMode::Disabled,
                        mu, std::nullopt, false, false, std::nullopt, "maskGen",
                        &ctx.encoderBoundaryStats, StandaloneEncoderSource::Mask);
                    if (!generated) {
                        continue;
                    }
                    generatedMasks.insert(key);
                    frameStats.renderEncoders++;
                    frameStats.maskEncoders++;
                    ctx.encoderBoundaryStats.noteLegacyStandalone(
                        StandaloneEncoderSource::Mask);
                }

                texSlots[tb.index] = m_rts.getTexture(tbName);
                texNames[tb.index] = tbName;
                continue;
            }

            const std::string resolvedName = resolveLocalizedEffectTarget(pass, tbName);
            const auto t = resolveTextureBinding(m_rts, m_textures, assets, resolvedName, timeSeconds,
                                                 effectiveTextureBindingFallbackName(tb, &scene.properties),
                                                 mediaTextureContext("effect-texture", pass, tb.index));
            if (t) texSlots[tb.index] = t;
            texNames[tb.index] = resolvedName;
        }
        for (const auto& [slot, name] : pass.binds) {
            if (slot < 0 || slot >= 16) continue;
            if (name == "previous") {
                texSlots[slot] = current;
                texNames[slot] = name;
                continue;
            }
            if (name.rfind("masks/", 0) == 0) {
                passUsesFileMask = true;
                if (id<MTLTexture> fileMask = m_textures.tryLoadTexture(name, assets)) {
                    std::string alignedName;
                    id<MTLTexture> boundMask = geom.bindsNativeFileMasks
                        ? fileMask
                        : alignedMaskTextureForObject(name, fileMask, dst, &alignedName);
                    texSlots[slot] = boundMask;
                    texNames[slot] = (boundMask == fileMask) ? name : alignedName;
                    applyMaskScissorForBinding(name, fileMask, boundMask, dst, passScissor);
                    continue;
                }

                const std::string key = name;
                if (!generatedMasks.contains(key)) {
                    id<MTLTexture> dstMask = m_rts.getTexture(name);
                    if (!dstMask || !maskSource) {
                        continue;
                    }
                    Metal::ShaderKind mk = pickMaskShaderKind();
                    prepareMaskGeneratorEncoder();
                    std::array<id<MTLTexture>, 16> mslots = {maskSource, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
                    const FragmentUniforms mu{timeSeconds, vector_float2{(float)dstMask.width, (float)dstMask.height}, sceneMaskFlipYDefaultOn(),
                                              vector_float2{1.0f, 1.0f}, vector_float2{0.0f, 0.0f}};
                    const bool generated = drawFullscreen(
                        cmd, dstMask, mslots, mk, 0, Metal::BlendMode::Disabled,
                        mu, std::nullopt, false, false, std::nullopt, "maskGen",
                        &ctx.encoderBoundaryStats, StandaloneEncoderSource::Mask);
                    if (!generated) {
                        continue;
                    }
                    generatedMasks.insert(key);
                    frameStats.renderEncoders++;
                    frameStats.maskEncoders++;
                    ctx.encoderBoundaryStats.noteLegacyStandalone(
                        StandaloneEncoderSource::Mask);
                }
                texSlots[slot] = m_rts.getTexture(name);
                texNames[slot] = name;
                continue;
            }

            const std::string resolvedName = resolveLocalizedEffectTarget(pass, name);
            const auto bound = resolveTextureBinding(m_rts, m_textures, assets, resolvedName, timeSeconds, std::string(),
                                                     mediaTextureContext("effect-bind", pass, slot));
            if (bound) texSlots[slot] = bound;
            texNames[slot] = resolvedName;
        }
}

} // namespace SceneRuntime
