// SceneRendererEffectGeometry.mm - effect spatial and mask geometry extracted from SceneRendererImageObject.mm.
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

// Shine-effect viewport-guard geometry cluster. Hoisted from the
// renderImageObjectImpl [&] lambdas; inter-lambda calls become direct *Ctx calls.
float SceneRenderer::shineGaussianRadiusPxCtx(const ScenePass& pass) {
    const int kernel = passComboValue(pass, "KERNEL", 0);
    const float kernelRadius =
        (kernel == 1) ? 3.0f :
        (kernel == 2) ? 1.0f :
                        5.2062902f;
    const glm::vec2 scale = readPassVec2Constant(pass, "scale", glm::vec2(1.0f));
    return kernelRadius * std::max(std::abs(scale.x), std::abs(scale.y));
}
float SceneRenderer::shineRayLengthForPassChainCtx(const SceneObject& obj, const ScenePass& pass) {
    float rayLength = readPassFloatConstant(pass, "raylength", -1.0f);
    if (rayLength >= 0.0f) {
        return std::clamp(rayLength, 0.0f, 1.0f);
    }
    for (const auto& chainPass : obj.effectPasses) {
        if (!scenePassEffectVisible(chainPass)) continue;
        if (chainPass.shaderName != "effects/shine_cast") {
            continue;
        }
        rayLength = readPassFloatConstant(chainPass, "raylength", -1.0f);
        if (rayLength >= 0.0f) {
            return std::clamp(rayLength, 0.0f, 1.0f);
        }
    }
    return 0.1f;
}
float SceneRenderer::shineRayRadiusPxCtx(const SceneObject& obj, const ScenePass& pass, id<MTLTexture> dstRef) {
    if (!dstRef) return 0.0f;
    const float rayLength = shineRayLengthForPassChainCtx(obj, pass);
    // shine_cast builds a 0.5-length direction in isotropic pixel space.
    // After the shader's aspect correction, max source dependency is
    // approximately 0.5 * textureWidth * rayLength pixels.
    return 0.5f * (float)dstRef.width * rayLength;
}
std::optional<float> SceneRenderer::shineViewportEffectGuardForPassCtx(
    const SceneObject& obj, const ScenePass& pass, id<MTLTexture> dstRef) {
    static const bool kViewportShineScissor =
        envFlag("SCENE_VIEWPORT_SHINE_SCISSOR", true);
    if (!kViewportShineScissor || !dstRef) {
        return std::nullopt;
    }
    constexpr float kShineEdgePadPx = 16.0f;

    if (pass.shaderName == "effects/shine_downsample2") {
        const float rayGuard = shineRayRadiusPxCtx(obj, pass, dstRef);
        const float blurGuard = shineGaussianRadiusPxCtx(pass);
        return rayGuard + (2.0f * blurGuard) + kShineEdgePadPx;
    }
    if (pass.shaderName == "effects/shine_cast") {
        const float rayGuard = shineRayRadiusPxCtx(obj, pass, dstRef);
        const float blurGuard = shineGaussianRadiusPxCtx(pass);
        return rayGuard + (2.0f * blurGuard) + kShineEdgePadPx;
    }
    if (pass.shaderName == "effects/shine_gaussian") {
        const float rayGuard = shineRayRadiusPxCtx(obj, pass, dstRef);
        const float blurGuard = shineGaussianRadiusPxCtx(pass);
        return passComboEnabled(pass, "VERTICAL")
            ? (rayGuard + kShineEdgePadPx)
            : (rayGuard + blurGuard + kShineEdgePadPx);
    }
    return std::nullopt;
}

// Stable RT name for an object's resolution-aligned mask. Hoisted verbatim from
// the renderImageObjectImpl [&] lambda (captured geometry → params).
std::string SceneRenderer::alignedMaskNameForObjectCtx(
    const std::string& maskName, id<MTLTexture> dstRef, bool usesSubrectCanvas,
    const glm::vec2& croppedSize, const glm::vec2& visibleOffsetInLogical,
    const glm::vec2& effectGuardPadPx) {
    const size_t hash = std::hash<std::string>{}(maskName);
    std::string base = std::string("_rt_alignedMask_") + std::to_string(hash) + "_" +
                       std::to_string((int)dstRef.width) + "x" + std::to_string((int)dstRef.height);
    if (usesSubrectCanvas) {
        base += std::string("_sub_") +
                std::to_string((int)std::lround(visibleOffsetInLogical.x + effectGuardPadPx.x)) + "x" +
                std::to_string((int)std::lround(visibleOffsetInLogical.y + effectGuardPadPx.y)) + "_" +
                std::to_string((int)std::lround(croppedSize.x)) + "x" +
                std::to_string((int)std::lround(croppedSize.y)) + "_pad_" +
                std::to_string((int)std::lround(effectGuardPadPx.x)) + "x" +
                std::to_string((int)std::lround(effectGuardPadPx.y));
    }
    return base;
}

// Effect-mask debug overlay (env-gated SCENE_DEBUG_EFFECT_MASK_GREEN; behavior-
// neutral). Hoisted from the renderImageObjectImpl [&] lambda; samplerComboSlot
// becomes a direct samplerComboSlotCtx call.
void SceneRenderer::drawEffectMaskDebugOverlayCtx(
    RenderFrameContext& ctx, bool debugEffectMaskGreen, id<MTLTexture> dstRef,
    const ScenePass& pass, const std::array<id<MTLTexture>, 16>& slots,
    const std::map<std::string, int>* combos, std::optional<MTLScissorRect> scissor) {
    auto& cmd = ctx.cmd;
    const float timeSeconds = ctx.timeSeconds;
    if (!debugEffectMaskGreen || !dstRef) return;

    const int maskSlot = samplerComboSlotCtx(ctx, pass.shaderName, "MASK", -1);
    if (maskSlot < 0 || maskSlot >= 16) return;

    if (combos) {
        if (auto it = combos->find("MASK"); it != combos->end() && it->second == 0) {
            return;
        }
    }

    id<MTLTexture> maskTex = slots[maskSlot];
    if (!maskTex || maskTex == m_textures.blackTexture()) return;

    std::array<id<MTLTexture>, 16> debugSlots = slots;
    debugSlots[0] = nil;
    debugSlots[1] = maskTex;
    const FragmentUniforms du{timeSeconds, vector_float2{(float)dstRef.width, (float)dstRef.height}, sceneMaskFlipYDefaultOn(),
                              vector_float2{1.0f, 1.0f}, vector_float2{0.0f, 0.0f}};
    drawFullscreen(cmd, dstRef, debugSlots, Metal::ShaderKind::DebugMaskGreen, 0,
                   Metal::BlendMode::Translucent, du, scissor,
                   true, false, std::nullopt, "effectMaskDebug",
                   &ctx.encoderBoundaryStats, StandaloneEncoderSource::Debug);
}

// Mask-scissor cluster (subrect-canvas effect placement). Hoisted from the
// renderImageObjectImpl [&] lambdas; inter-lambda calls become direct *Ctx calls
// and the captured geometry + static env flags become explicit params.
glm::vec2 SceneRenderer::authoredTargetSizeForDstCtx(id<MTLTexture> dstRef) {
    if (!dstRef) return glm::vec2(0.0f);
    if (auto authored = m_rts.authoredSizeFor(dstRef)) {
        return glm::vec2((float)authored->first, (float)authored->second);
    }
    return glm::vec2((float)dstRef.width, (float)dstRef.height);
}
bool SceneRenderer::dstUsesSubrectMaskPlacementCtx(id<MTLTexture> dstRef, bool usesSubrectCanvas,
                                                   const glm::vec2& effectCanvasSize) {
    const glm::vec2 authoredSize = authoredTargetSizeForDstCtx(dstRef);
    return usesSubrectCanvas &&
           dstRef &&
           std::abs(authoredSize.x - effectCanvasSize.x) < 2.0f &&
           std::abs(authoredSize.y - effectCanvasSize.y) < 2.0f;
}
std::optional<MTLScissorRect> SceneRenderer::subrectEffectScissorForDstCtx(
    id<MTLTexture> dstRef, bool kSubrectEffectScissor, bool usesSubrectCanvas,
    const glm::vec2& croppedSize, const glm::vec2& effectCanvasSize,
    const glm::vec2& visibleOffsetInLogical, const glm::vec2& effectGuardPadPx,
    float kSubrectEffectScissorPadPx) {
    if (!kSubrectEffectScissor ||
        !dstUsesSubrectMaskPlacementCtx(dstRef, usesSubrectCanvas, effectCanvasSize) ||
        croppedSize.x <= 0.0f ||
        croppedSize.y <= 0.0f) {
        return std::nullopt;
    }

    const double dstW = (double)dstRef.width;
    const double dstH = (double)dstRef.height;
    const glm::vec2 authoredSize = authoredTargetSizeForDstCtx(dstRef);
    const double authoredW = std::max(1.0, (double)authoredSize.x);
    const double authoredH = std::max(1.0, (double)authoredSize.y);
    const double sx = dstW / authoredW;
    const double sy = dstH / authoredH;
    const double pad = (double)kSubrectEffectScissorPadPx;
    const double left = ((double)(visibleOffsetInLogical.x + effectGuardPadPx.x) - pad) * sx;
    const double top = ((double)(visibleOffsetInLogical.y + effectGuardPadPx.y) - pad) * sy;
    const double right = ((double)(visibleOffsetInLogical.x + effectGuardPadPx.x + croppedSize.x) + pad) * sx;
    const double bottom = ((double)(visibleOffsetInLogical.y + effectGuardPadPx.y + croppedSize.y) + pad) * sy;
    const auto clampDouble = [](double v, double lo, double hi) {
        return std::max(lo, std::min(v, hi));
    };

    const NSUInteger x0 = (NSUInteger)clampDouble(std::floor(left), 0.0, dstW);
    const NSUInteger y0 = (NSUInteger)clampDouble(std::floor(top), 0.0, dstH);
    const NSUInteger x1 = (NSUInteger)clampDouble(std::ceil(right), 0.0, dstW);
    const NSUInteger y1 = (NSUInteger)clampDouble(std::ceil(bottom), 0.0, dstH);
    if (x1 <= x0 || y1 <= y0) return std::nullopt;
    if (x0 == 0 && y0 == 0 && x1 == dstRef.width && y1 == dstRef.height) {
        return std::nullopt;
    }
    return MTLScissorRect{x0, y0, x1 - x0, y1 - y0};
}
void SceneRenderer::applyMaskScissorForBindingCtx(
    const std::string& maskName, id<MTLTexture> fileMask, id<MTLTexture> boundMask,
    id<MTLTexture> dstRef, std::optional<MTLScissorRect>& outScissor,
    bool enableMaskScissor, bool usesSubrectCanvas, const glm::vec2& effectCanvasSize) {
    static std::unordered_set<std::string> s_loggedScissors;
    if (!enableMaskScissor || !dstRef || !fileMask || !boundMask || outScissor.has_value()) return;
    if (boundMask != fileMask && dstUsesSubrectMaskPlacementCtx(dstRef, usesSubrectCanvas, effectCanvasSize)) return;

    if (auto bb = m_textures.maskBounds(maskName)) {
        outScissor = scissorFromMaskBounds(*bb, dstRef);
        const std::string logKey =
            maskName + "@" + std::to_string((int)dstRef.width) + "x" + std::to_string((int)dstRef.height);
        if (outScissor.has_value() && s_loggedScissors.insert(logKey).second) {
            sLog.out("[INFO] mask scissor enabled name=", maskName,
                     " mask=", bb->texWidth, "x", bb->texHeight,
                     " bbox=", bb->minX, ",", bb->minY, "-", bb->maxX, ",", bb->maxY,
                     " scissor=", outScissor->x, ",", outScissor->y, " ", outScissor->width, "x", outScissor->height,
                     " aligned=", (boundMask != fileMask) ? 1 : 0);
        }
    }
}

// Per-dst viewport effect-scissor guard (scales the base guard by the dst's
// resolution ratio). Hoisted verbatim from the renderImageObjectImpl [&] lambda.
float SceneRenderer::viewportEffectGuardForDstCtx(RenderFrameContext& ctx, id<MTLTexture> dstRef) {
    const auto& compSize = ctx.compSize;
    if (!dstRef || compSize.x <= 0.0f || compSize.y <= 0.0f) {
        return ctx.viewportEffectScissorGuardPx;
    }
    const float sx = (float)dstRef.width / compSize.x;
    const float sy = (float)dstRef.height / compSize.y;
    const float scale = std::clamp(std::max(sx, sy), 0.01f, 1.0f);
    return ctx.viewportEffectScissorGuardPx * scale;
}

// Base RT-scale lookup for an effect target name. Hoisted verbatim from the
// renderImageObjectImpl [&] lambda (captured only `scene`).
float SceneRenderer::effectTargetBaseScaleForNameCtx(RenderFrameContext& ctx, const std::string& name) {
    auto& scene = *ctx.scene;
    if (auto spec = scene.rts.getSpec(name)) {
        return std::clamp(spec->scale, 0.01f, 1.0f);
    }
    if (name == "_rt_4FrameBuffer") return 0.25f;
    if (name == "_rt_8FrameBuffer" || name == "_rt_Bloom") return 0.125f;
    return 1.0f;
}

// Resolution-aligned mask RT for an effect/material mask binding (renders the
// file mask into a dst-sized RT, with subrect-canvas placement when needed).
// Hoisted verbatim from the renderImageObjectImpl [&] lambda: ctx state + the
// effectEnc* cursor + the 3 thin wrappers it calls are re-established at the top.
id<MTLTexture> SceneRenderer::alignedMaskTextureForObjectCtx(
    RenderFrameContext& ctx, ImageObjectRenderCursor& cur,
    std::unordered_set<std::string>& generatedAlignedMasks,
    bool usesSubrectCanvas, const glm::vec2& croppedSize, const glm::vec2& effectCanvasSize,
    const glm::vec2& visibleOffsetInLogical, const glm::vec2& effectGuardPadPx,
    const std::string& maskName, id<MTLTexture> fileMask, id<MTLTexture> dstRef,
    std::string* outAlignedName) {
    auto& scene = *ctx.scene;
    auto& cmd = ctx.cmd;
    auto& assets = *ctx.assets;
    const float timeSeconds = ctx.timeSeconds;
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
    auto endSceneEncoder = [&]() {
        endSceneEncoderCtx(ctx, EncoderBreakReason::MaskBoundary);
    };
    auto buildSamplerSlots = [&](const std::array<std::string, 16>& names) {
        return buildSamplerSlotsCtx(names);
    };
    auto alignedMaskNameForObject = [&](const std::string& maskName, id<MTLTexture> dstRef) {
        return alignedMaskNameForObjectCtx(maskName, dstRef, usesSubrectCanvas, croppedSize,
                                           visibleOffsetInLogical, effectGuardPadPx);
    };
        if (!m_we || !fileMask || !dstRef) return fileMask;
        if (fileMask.width == dstRef.width && fileMask.height == dstRef.height) return fileMask;

        const std::string rtName = alignedMaskNameForObject(maskName, dstRef);
        if (outAlignedName) {
            *outAlignedName = rtName;
        }
        const bool readyAlignedMask = m_readyAlignedMasks.contains(rtName);
        if (!readyAlignedMask) {
            ::SceneRuntime::RenderTargetRegistry::RenderTargetSpec maskSpec;
            // Select from the parsed container format, never from the asset
            // name.  Aligned masks preserve exactly the channels consumed by
            // the downstream shader: scalar R8 masks remain R8, while RG88
            // flow/direction maps retain both channels.
            static const bool kNarrowAlignedMaskRT = envFlag("SCENE_NARROW_ALIGNED_MASK_RT", true);
            if (kNarrowAlignedMaskRT) {
                if (const auto format = m_textures.texFormat(maskName)) {
                    if (*format == WallpaperEngine::Data::Assets::TextureFormat_R8) {
                        maskSpec.pixelFormat = ::SceneRuntime::RenderTargetPixelFormat::R8Unorm;
                    } else if (*format == WallpaperEngine::Data::Assets::TextureFormat_RG88) {
                        maskSpec.pixelFormat = ::SceneRuntime::RenderTargetPixelFormat::RG8Unorm;
                    }
                }
            }
            maskSpec.lifetimeClass = ::SceneRuntime::RenderTargetLifetimeClass::Scene;
            maskSpec.clearSemantics = ::SceneRuntime::RenderTargetClearSemantics::ClearTransparent;
            scene.rts.create(rtName, maskSpec);
            int logicalW = (int)dstRef.width;
            int logicalH = (int)dstRef.height;
            if (const auto authored = m_rts.authoredSizeFor(dstRef)) {
                logicalW = std::max(1, authored->first);
                logicalH = std::max(1, authored->second);
            }
            m_rts.configureExtent(
                rtName,
                RenderTargetExtent{
                    .physical = {(int)dstRef.width, (int)dstRef.height},
                    .logical = {logicalW, logicalH},
                    .domain = RenderResolutionDomain::MaskCoverage,
                    .uniformSemantic = ResolutionUniformSemantic::AuthoredLogical,
                    .resolutionEpoch = ctx.resolution.epoch,
                });
        }
        id<MTLTexture> alignedMask = m_rts.getTexture(rtName);
        if (!alignedMask) return fileMask;

        if (!readyAlignedMask && !generatedAlignedMasks.contains(rtName)) {
            if (effectEnc) {
                endEffectEncoder(EncoderBreakReason::MaskBoundary);
	                effectEnc = nil;
	                effectEncDst = nil;
	                effectEncMotionDst = nil;
	                effectEncMotionCoverageDst = nil;
	                effectBindings.reset();
            }
            // Also end sceneEnc — Phase 3b may leave it open.
            endSceneEncoder();

            ScenePass copyPass;
            copyPass.shaderName = "genericimage2";
            copyPass.type = PassType::Material;
            copyPass.blending = WallpaperEngine::Data::Model::BlendingMode_Normal;

            std::array<id<MTLTexture>, 16> maskSlots = {fileMask, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
            std::array<std::string, 16> maskNames = {"", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""};
            maskNames[0] = maskName;
            const auto samplers = buildSamplerSlots(maskNames);
            const std::map<std::string, int> combos;
            const glm::vec4 neutralColor4(1.0f, 1.0f, 1.0f, 1.0f);

            // The source mask may have power-of-2 padding (textureWidth > width).
            // Compute the UV range that covers only the real content.
            float uvMaxU = 1.0f, uvMaxV = 1.0f;
            if (auto tr = m_textures.texResolution(maskName)) {
                if (tr->texWidth > 0.0f)  uvMaxU = std::min(1.0f, tr->realWidth / tr->texWidth);
                if (tr->texHeight > 0.0f) uvMaxV = std::min(1.0f, tr->realHeight / tr->texHeight);
            }

            // Build custom vertices that:
            // (a) sample only the real content area of the source (UV 0..uvMax)
            // (b) for autosize+cropoffset/guarded objects, place into the content subrect
            //     with neutral clear for the surrounding padding
            std::array<WEQuadVertex, 6> copyVerts;
            // Detect whether dstRef is a subrect-canvas-sized per-object RT
            // (autosize/guard placement) or an objSize/content-sized RT
            // (e.g. the puppet albedo RT).  The subrect placement is only
            // correct when the mask is being placed within that canvas.
            const bool dstIsSubrectCanvas =
                usesSubrectCanvas &&
                std::abs((float)dstRef.width - effectCanvasSize.x) < 2.0f &&
                std::abs((float)dstRef.height - effectCanvasSize.y) < 2.0f;
            if (dstIsSubrectCanvas) {
                const float safeW = std::max(effectCanvasSize.x, 1.0f);
                const float safeH = std::max(effectCanvasSize.y, 1.0f);
                const float leftPx = visibleOffsetInLogical.x + effectGuardPadPx.x;
                const float topPx = visibleOffsetInLogical.y + effectGuardPadPx.y;
                const float rightPx = leftPx + croppedSize.x;
                const float bottomPx = topPx + croppedSize.y;
                const float cl = -1.0f + (2.0f * leftPx / safeW);
                const float cr = -1.0f + (2.0f * rightPx / safeW);
                const float ct = 1.0f - (2.0f * topPx / safeH);
                const float cb = 1.0f - (2.0f * bottomPx / safeH);
                copyVerts = {
                    makeWEQuadVertex(glm::vec3(cl, ct, 0.0f), 0.0f, 0.0f),
                    makeWEQuadVertex(glm::vec3(cl, cb, 0.0f), 0.0f, uvMaxV),
                    makeWEQuadVertex(glm::vec3(cr, ct, 0.0f), uvMaxU, 0.0f),
                    makeWEQuadVertex(glm::vec3(cr, ct, 0.0f), uvMaxU, 0.0f),
                    makeWEQuadVertex(glm::vec3(cl, cb, 0.0f), 0.0f, uvMaxV),
                    makeWEQuadVertex(glm::vec3(cr, cb, 0.0f), uvMaxU, uvMaxV),
                };
            } else {
                copyVerts = {
                    makeWEQuadVertex(glm::vec3(-1.0f,  1.0f, 0.0f), 0.0f, 0.0f),
                    makeWEQuadVertex(glm::vec3(-1.0f, -1.0f, 0.0f), 0.0f, uvMaxV),
                    makeWEQuadVertex(glm::vec3( 1.0f,  1.0f, 0.0f), uvMaxU, 0.0f),
                    makeWEQuadVertex(glm::vec3( 1.0f,  1.0f, 0.0f), uvMaxU, 0.0f),
                    makeWEQuadVertex(glm::vec3(-1.0f, -1.0f, 0.0f), 0.0f, uvMaxV),
                    makeWEQuadVertex(glm::vec3( 1.0f, -1.0f, 0.0f), uvMaxU, uvMaxV),
                };
            }
            const std::optional<MTLClearColor> maskClearColor =
                dstIsSubrectCanvas
                    ? std::optional<MTLClearColor>(MTLClearColorMake(0.498, 0.498, 0.498, 0.0))
                    : std::nullopt;
            const bool didAlignMask = drawWEFullscreen(cmd, assets, scene, copyPass, alignedMask, maskSlots, &maskNames, samplers, combos,
                                                       std::optional<uint8_t>((uint8_t)WallpaperEngine::Data::Model::BlendingMode_Normal),
                                                       1.0f, neutralColor4,
                                                       std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                                                       std::nullopt, std::nullopt,
                                                       WEQuadSpace::Copy, copyVerts, false, true, timeSeconds,
                                                       &ctx.encoderBoundaryStats, StandaloneEncoderSource::Mask,
                                                       maskClearColor, std::nullopt);
            if (!didAlignMask) {
                return fileMask;
            }
            generatedAlignedMasks.insert(rtName);
            m_readyAlignedMasks.insert(rtName);
        }

        return m_readyAlignedMasks.contains(rtName) ? alignedMask : fileMask;
}

} // namespace SceneRuntime
