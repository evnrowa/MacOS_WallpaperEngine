// SceneRendererPassthroughDeferredFinal.mm - passthrough deferred-final composition extracted from SceneRendererImageObject.mm.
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

bool SceneRenderer::flushPassthroughObjectDeferredFinalCtx(
    RenderFrameContext& ctx,
    const SceneObject& obj,
    const ScenePass& finalPass,
    id<MTLTexture> objectTexture,
    const std::string& objectTextureName,
    const glm::vec2& sceneTopLeftPx,
    const glm::vec2& composeSizePx,
    float rotRadiansZ) {
    if (!objectTexture || !ctx.full || !ctx.cmd || !m_we) return false;

    auto& scene = *ctx.scene;
    auto& assets = *ctx.assets;
    id<MTLTexture> dst = ctx.full;
    const double dstW = (double)dst.width;
    const double dstH = (double)dst.height;
    if (dstW <= 0.0 || dstH <= 0.0) return false;

    const double orthoW = (double)ctx.orthoSafe.x;
    const double orthoH = (double)ctx.orthoSafe.y;
    if (orthoW <= 0.0 || orthoH <= 0.0) return false;

    const double pxScaleX = dstW / orthoW;
    const double pxScaleY = dstH / orthoH;
    const glm::vec2 viewportTopLeft =
        scenePointToVisibleViewport(sceneTopLeftPx, ctx.orthoSize, ctx.orthoSafe);
    const double composeRectX = (double)viewportTopLeft.x * pxScaleX;
    const double composeRectY = (double)viewportTopLeft.y * pxScaleY;
    const double composeRectW = (double)composeSizePx.x * pxScaleX;
    const double composeRectH = (double)composeSizePx.y * pxScaleY;
    if (composeRectW <= 0.0 || composeRectH <= 0.0) return false;

    const double centerXPx = composeRectX + composeRectW * 0.5;
    const double centerYPx = composeRectY + composeRectH * 0.5;
    const float ndcCenterX = (float)(2.0 * centerXPx / dstW - 1.0);
    const float ndcCenterY = (float)(1.0 - 2.0 * centerYPx / dstH);
    const float ndcHalfX = (float)(composeRectW / dstW);
    const float ndcHalfY = (float)(composeRectH / dstH);
    const float effRot = -rotRadiansZ;
    const float c = std::cos(effRot);
    const float s = std::sin(effRot);
    auto corner = [&](float x, float y) -> glm::vec3 {
        const float sx = x * ndcHalfX;
        const float sy = y * ndcHalfY;
        return glm::vec3(c * sx - s * sy + ndcCenterX,
                         s * sx + c * sy + ndcCenterY,
                         0.0f);
    };

    const glm::vec3 tl = corner(-1.0f, 1.0f);
    const glm::vec3 bl = corner(-1.0f, -1.0f);
    const glm::vec3 tr = corner(1.0f, 1.0f);
    const glm::vec3 br = corner(1.0f, -1.0f);
    std::array<WEQuadVertex, 6> clipQuadVertices = {
        makeWEQuadVertex(tl, 0.0f, 0.0f),
        makeWEQuadVertex(bl, 0.0f, 1.0f),
        makeWEQuadVertex(tr, 1.0f, 0.0f),
        makeWEQuadVertex(tr, 1.0f, 0.0f),
        makeWEQuadVertex(bl, 0.0f, 1.0f),
        makeWEQuadVertex(br, 1.0f, 1.0f),
    };
    std::optional<MTLScissorRect> scissor = scissorFromClipQuad(clipQuadVertices, dst);
    if (ctx.viewportSceneScissorEnabled &&
        ctx.viewportCropActive &&
        !ctx.activeComposeLayer.has_value()) {
        const auto viewportScissor =
            scissorFromUvRect(ctx.viewportVisibleUvRect, dst, ctx.viewportSceneScissorGuardPx);
        if (viewportScissor.has_value()) {
            if (scissor.has_value()) {
                if (auto clipped = intersectScissorRects(*scissor, *viewportScissor)) {
                    scissor = clipped;
                }
            } else {
                scissor = viewportScissor;
            }
        }
    }

    std::array<id<MTLTexture>, 16> texSlots = {};
    std::array<std::string, 16> texNames = {};
    texSlots[0] = objectTexture;
    texNames[0] = objectTextureName;

    const Properties* finalTextureProperties = ctx.scene ? &ctx.scene->properties : nullptr;
    auto bindFinalTexture = [&](const TextureBinding& binding) -> id<MTLTexture> {
        const std::string name = effectiveTextureBindingName(binding, finalTextureProperties);
        if (name == "previous") return objectTexture;
        if (isSceneTextureName(name)) return objectTexture;
        return resolveTextureBinding(m_rts, m_textures, assets, binding, finalTextureProperties,
                                     ctx.timeSeconds, std::string());
    };

    for (const auto& tb : finalPass.textures) {
        if (tb.index < 0 || tb.index >= 16) continue;
        if (tb.index == 0) continue;
        if (id<MTLTexture> tex = bindFinalTexture(tb)) {
            texSlots[tb.index] = tex;
        }
        texNames[tb.index] = effectiveTextureBindingName(tb, finalTextureProperties);
    }
    for (const auto& [slot, name] : finalPass.binds) {
        if (slot < 0 || slot >= 16) continue;
        if (slot == 0) continue;
        if (name == "previous" || isSceneTextureName(name)) {
            texSlots[slot] = objectTexture;
            texNames[slot] = name;
            continue;
        }
        if (id<MTLTexture> tex = resolveTextureBinding(m_rts, m_textures, assets,
                                                       name, ctx.timeSeconds, std::string())) {
            texSlots[slot] = tex;
        }
        texNames[slot] = name;
    }
    applyLegacyMaskRemapCtx(ctx, finalPass.shaderName, texSlots, texNames);

    std::map<std::string, int> combos = finalPass.combos;
    for (const auto& [k, v] : finalPass.overrideCombos) combos[k] = v;
    applySamplerComboDefaultsCtx(ctx, finalPass.shaderName, texNames, combos);
    if (!combos.contains("MASK")) {
        const int maskSlot = samplerComboSlotCtx(ctx, finalPass.shaderName, "MASK", 1);
        combos["MASK"] = (maskSlot >= 0 && maskSlot < 16 && texSlots[maskSlot] != nil) ? 1 : 0;
    }
    const float objectAlpha = evalObjectAlpha(obj, ctx.timeSeconds, ctx.scriptAnimationEvents);
    const glm::vec4 objectColor4 = evalObjectColor4(obj);
    applyForceOpaqueAlphaComboCtx(finalPass, texNames, combos, objectAlpha);
    const auto samplers = buildSamplerSlotsCtx(texNames);

    uint8_t blendMode = (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent;
    if (!obj.materialPasses.empty()) {
        blendMode = (uint8_t)obj.materialPasses.front().blending;
    }
    const bool finalMaskLike =
        finalPass.shaderName.find("opacity") != std::string::npos ||
        finalPass.shaderName.find("clipping_mask") != std::string::npos;
    if (finalMaskLike &&
        blendMode == (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Normal) {
        blendMode = (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent;
    }

    flushPendingColorBlendBatchCtx(ctx);
    endSceneEncoderCtx(ctx, EncoderBreakReason::ReadAfterWrite);
    const Metal::WEPipeline* preflight = nullptr;
    id<MTLRenderCommandEncoder> enc =
        ensureSceneEncoderCtx(ctx,
                              finalPass,
                              dst,
                              combos,
                              blendMode,
                              !ctx.fullKnownEmpty,
                              ctx.fullKnownEmpty,
                              ctx.fullKnownEmpty ? ctx.finalSceneClear : std::nullopt,
                              effectiveWriteMaskCtx(ctx, finalPass),
                              &preflight);
    const bool drew =
        enc &&
        drawWEFullscreenIntoEncoder(enc,
                                    assets,
                                    scene,
                                    finalPass,
                                    dst,
                                    texSlots,
                                    &texNames,
                                    samplers,
                                    combos,
                                    blendMode,
                                    objectAlpha,
                                    objectColor4,
                                    std::nullopt,
                                    std::nullopt,
                                    std::nullopt,
                                    scissor,
                                    std::nullopt,
                                    std::nullopt,
                                    WEQuadSpace::Scene,
                                    clipQuadVertices,
                                    ctx.timeSeconds,
                                    &ctx.sceneBindings,
                                    effectiveWriteMaskCtx(ctx, finalPass),
                                    -1,
                                    1.0f,
                                    std::nullopt,
                                    std::nullopt,
                                    1.0f,
                                    preflight);
    if (!drew) return false;

    ctx.fullKnownEmpty = false;
    invalidateFullPingPongSyncCtx(ctx);
    ctx.writtenRTs.insert((__bridge const void*)dst);
    return true;
}

} // namespace SceneRuntime
