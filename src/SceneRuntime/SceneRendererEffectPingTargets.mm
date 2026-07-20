// SceneRendererEffectPingTargets.mm - effect ping-pong targets extracted from SceneRendererImageObject.mm.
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

// Lazily allocate the text-effect ping-pong RT pair. Hoisted verbatim from the
// renderImageObjectImpl [&] lambda; ping handles now live on the cursor.
bool SceneRenderer::ensureTextEffectPingTargetsCtx(RenderFrameContext& ctx, const SceneObject& obj,
                                                   ImageObjectRenderCursor& cur) {
    auto& scene = *ctx.scene;
    auto& current = cur.current;
    auto& textEffectPingTexA = cur.textEffectPingTexA;
    auto& textEffectPingTexB = cur.textEffectPingTexB;
    auto& nextTextEffectPing = cur.nextTextEffectPing;
    if (textEffectPingTexA && textEffectPingTexB) return true;
    if (!current) return false;
    const int localW = std::max(1, (int)current.width);
    const int localH = std::max(1, (int)current.height);
    int logicalW = localW;
    int logicalH = localH;
    if (const auto authored = m_rts.authoredSizeFor(current)) {
        logicalW = std::max(1, authored->first);
        logicalH = std::max(1, authored->second);
    }
    const std::string textPingA = "_rt_textEffectPing_" + std::to_string(obj.id) + "_a";
    const std::string textPingB = "_rt_textEffectPing_" + std::to_string(obj.id) + "_b";
    scene.rts.create(textPingA);
    scene.rts.create(textPingB);
    const RenderTargetExtent extent{
        .physical = {localW, localH},
        .logical = {logicalW, logicalH},
        .domain = (localW < logicalW || localH < logicalH)
            ? RenderResolutionDomain::ObjectInternal
            : RenderResolutionDomain::AuthoredExact,
        .uniformSemantic = ResolutionUniformSemantic::AuthoredLogical,
        .resolutionEpoch = ctx.resolution.epoch,
    };
    m_rts.configureExtent(textPingA, extent);
    m_rts.configureExtent(textPingB, extent);
    textEffectPingTexA = m_rts.getTexture(textPingA);
    textEffectPingTexB = m_rts.getTexture(textPingB);
    nextTextEffectPing = textEffectPingTexA;
    return textEffectPingTexA && textEffectPingTexB;
}
std::string SceneRenderer::textEffectPingNameForCtx(const SceneObject& obj, id<MTLTexture> tex,
                                                    ImageObjectRenderCursor& cur) {
    auto& textEffectPingTexA = cur.textEffectPingTexA;
    if (tex == textEffectPingTexA) return "_rt_textEffectPing_" + std::to_string(obj.id) + "_a";
    return "_rt_textEffectPing_" + std::to_string(obj.id) + "_b";
}
// Lazily allocate the distort ping-pong RT pair. Hoisted verbatim from the
// renderImageObjectImpl [&] lambda; distort ping handles now live on the cursor.
bool SceneRenderer::ensureDistortPingTargetsCtx(RenderFrameContext& ctx,
                                                ImageObjectRenderCursor& cur,
                                                float distortionScaleX,
                                                float distortionScaleY,
                                                int objW, int objH,
                                                const std::string& distortPingA,
                                                const std::string& distortPingB,
                                                bool resolutionPolicyRequested,
                                                bool maskedObject) {
    auto& distortTexA = cur.distortTexA;
    auto& distortTexB = cur.distortTexB;
    auto& nextDistortPing = cur.nextDistortPing;
    if (distortionScaleX >= 0.999f && distortionScaleY >= 0.999f) return false;
    if (distortTexA && distortTexB) return true;
    const int distortW = std::max(1, (int)std::ceil((float)objW * distortionScaleX));
    const int distortH = std::max(1, (int)std::ceil((float)objH * distortionScaleY));
    const RenderTargetExtent extent{
        .physical = {distortW, distortH},
        .logical = {objW, objH},
        .domain = RenderResolutionDomain::ObjectInternal,
        .uniformSemantic = ResolutionUniformSemantic::AuthoredLogical,
        .resolutionEpoch = ctx.resolution.epoch,
    };
    m_rts.configureExtent(distortPingA, extent);
    m_rts.configureExtent(distortPingB, extent);
    distortTexA = m_rts.getTexture(distortPingA);
    distortTexB = m_rts.getTexture(distortPingB);
    nextDistortPing = distortTexA;
    if (resolutionPolicyRequested && distortTexA && distortTexB) {
        ctx.frameStats.objectInternalRtPairs++;
        ctx.frameStats.objectInternalRtSides += 2;
        ctx.frameStats.objectInternalLogicalPixels +=
            (long long)objW * (long long)objH * 2;
        ctx.frameStats.objectInternalPhysicalPixels +=
            (long long)distortW * (long long)distortH * 2;
        if (distortW < objW || distortH < objH) {
            ctx.frameStats.objectInternalRtScaledPairs++;
            ctx.frameStats.objectInternalRtScaledSides += 2;
        }
        if (maskedObject) {
            ctx.frameStats.objectInternalRtMaskedPairs++;
            ctx.frameStats.objectInternalRtMaskedSides += 2;
        }
    }
    return distortTexA && distortTexB;
}

} // namespace SceneRuntime
