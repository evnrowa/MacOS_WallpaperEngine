// SceneRendererEffectMotion.mm - effect shader-motion helpers extracted from SceneRendererImageObject.mm.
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

// Shader-motion local-RT helpers. Hoisted from the renderImageObjectImpl [&]
// lambdas; captured bools become params, frameStats/assets re-alias from ctx.
id<MTLTexture> SceneRenderer::localMotionTextureForColorTargetCtx(
    RenderFrameContext& ctx, const SceneObject& obj, bool localShaderMotionRtEnabled,
    bool composeLocalShaderMotionEnabled, const std::string& colorRtName,
    id<MTLTexture> colorTarget) {
    auto& frameStats = ctx.frameStats;
    frameStats.shaderMotionLocalMotionRtRequests++;
    if (!localShaderMotionRtEnabled || colorRtName.empty() || !colorTarget) {
        return nil;
    }
    if (colorTarget.sampleCount != 1) return nil;
    const std::string motionName = "_rt_shaderMotion_" + colorRtName;
    id<MTLTexture> motionTexture =
        ensureShaderMotionLocalTexture(m_device,
                                       m_shaderMotionLocalTextures,
                                       motionName,
                                       colorTarget.width,
                                       colorTarget.height);
    if (motionTexture && envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
        static std::unordered_set<std::string> s_loggedLocalMotionRT;
        const std::string key =
            std::to_string(obj.id) + ":" +
            (composeLocalShaderMotionEnabled ? "compose:" : "temporal:") +
            motionName + ":" +
            std::to_string((int)motionTexture.width) + "x" +
            std::to_string((int)motionTexture.height);
        if (s_loggedLocalMotionRT.insert(key).second) {
            sLog.out("[WE-Motion] local_motion_rt obj=", obj.id,
                     " name=", obj.name,
                     " target=", composeLocalShaderMotionEnabled ? "compose" : "temporal",
                     " rt=", motionName,
                     " size=", (int)motionTexture.width, "x", (int)motionTexture.height);
        }
    }
    if (motionTexture) {
        frameStats.shaderMotionLocalMotionRtUses++;
    }
    return motionTexture;
}
id<MTLTexture> SceneRenderer::localMotionCoverageTextureForColorTargetCtx(
    RenderFrameContext& ctx, const SceneObject& obj, bool localShaderMotionRtEnabled,
    bool composeLocalShaderMotionEnabled, bool temporalCoverageRtDisabled,
    const std::string& colorRtName, id<MTLTexture> colorTarget) {
    auto& frameStats = ctx.frameStats;
    frameStats.shaderMotionLocalCoverageRtRequests++;
    if (temporalCoverageRtDisabled) return nil;
    if (!localShaderMotionRtEnabled || colorRtName.empty() || !colorTarget) {
        return nil;
    }
    if (colorTarget.sampleCount != 1) return nil;
    const std::string coverageName = "_rt_shaderMotionCoverage_" + colorRtName;
    id<MTLTexture> coverageTexture =
        ensureShaderMotionCoverageTexture(m_device,
                                          m_shaderMotionLocalTextures,
                                          coverageName,
                                          colorTarget.width,
                                          colorTarget.height);
    if (coverageTexture && envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
        static std::unordered_set<std::string> s_loggedLocalMotionCoverageRT;
        const std::string key =
            std::to_string(obj.id) + ":" +
            (composeLocalShaderMotionEnabled ? "compose:" : "temporal:") +
            coverageName + ":" +
            std::to_string((int)coverageTexture.width) + "x" +
            std::to_string((int)coverageTexture.height);
        if (s_loggedLocalMotionCoverageRT.insert(key).second) {
            sLog.out("[WE-Motion] local_motion_coverage_rt obj=", obj.id,
                     " name=", obj.name,
                     " target=", composeLocalShaderMotionEnabled ? "compose" : "temporal",
                     " rt=", coverageName,
                     " size=", (int)coverageTexture.width, "x", (int)coverageTexture.height);
        }
    }
    if (coverageTexture) {
        frameStats.shaderMotionLocalCoverageRtUses++;
    }
    return coverageTexture;
}
const Metal::WEPipeline* SceneRenderer::preflightMotionPipelineCtx(
    RenderFrameContext& ctx, bool localShaderMotionRtEnabled, bool temporalCoverageRtDisabled,
    const std::string& shaderName, const std::map<std::string, int>& preflightCombos,
    id<MTLTexture> colorTarget, uint8_t blendMode, std::optional<MTLColorWriteMask> writeMask,
    int8_t framebufferFetchTexSlot, uint8_t sampleCount, bool requestCoverage,
    const char* stage, bool requireCoverage) {
    auto& assets = *ctx.assets;
    auto& frameStats = ctx.frameStats;
    if (!localShaderMotionRtEnabled || !m_we || shaderName.empty() || !colorTarget) {
        return nullptr;
    }
    if (colorTarget.sampleCount != 1 || sampleCount != 1) return nullptr;
    frameStats.shaderMotionPreflights++;
    const Metal::WEPipeline* motionPreflight =
        m_we->get(shaderName,
                  preflightCombos,
                  assets,
                  colorTarget.pixelFormat,
                  blendMode,
                  writeMask,
                  framebufferFetchTexSlot,
                  sampleCount,
                  true,
                  false);
    const bool coverageRequested = requestCoverage && !temporalCoverageRtDisabled;
    if (motionPreflight &&
        motionPreflight->ok &&
        motionPreflight->pso &&
        motionPreflight->writesMotionOutput &&
        (motionPreflight->motionOutputPrefersReactiveMask || requireCoverage) &&
        coverageRequested) {
        const Metal::WEPipeline* coveragePreflight =
            m_we->get(shaderName,
                      preflightCombos,
                      assets,
                      colorTarget.pixelFormat,
                      blendMode,
                      writeMask,
                      framebufferFetchTexSlot,
                      sampleCount,
                      true,
                      true);
        if (coveragePreflight &&
            coveragePreflight->ok &&
            coveragePreflight->pso &&
            coveragePreflight->writesMotionOutput) {
            motionPreflight = coveragePreflight;
        }
    }
    if (motionPreflight &&
        motionPreflight->ok &&
        motionPreflight->pso &&
        motionPreflight->writesMotionOutput &&
        (!requireCoverage || motionPreflight->writesMotionCoverageOutput)) {
        frameStats.shaderMotionPreflightHits++;
        return motionPreflight;
    }
    if (requireCoverage && motionPreflight && motionPreflight->ok &&
        motionPreflight->pso && motionPreflight->writesMotionOutput &&
        !motionPreflight->writesMotionCoverageOutput) {
        ctx.shaderMotionUnsupportedTemporalThisFrame = true;
        frameStats.shaderMotionUnsupportedResets++;
        const std::string logKey = shaderName + ":coverage:" + (stage ? stage : "");
        static std::unordered_set<std::string> s_loggedMissingMotionCoverage;
        if (envFlag("SCENE_SHADER_MOTION_TRACE", false) &&
            s_loggedMissingMotionCoverage.insert(logKey).second) {
            sLog.out("[WE-Motion] temporal_reset_unsupported shader=", shaderName,
                     " stage=", stage ? stage : "unknown",
                     " reason=missing_geometry_coverage");
        }
        return nullptr;
    }
    if (motionPreflight && motionPreflight->ok &&
        motionPreflight->temporalUnsafeWithoutMotion) {
        ctx.shaderMotionUnsupportedTemporalThisFrame = true;
        frameStats.shaderMotionUnsupportedResets++;
        static std::unordered_set<std::string> s_loggedTemporalUnsafeMotion;
        const std::string logKey = shaderName + ":" + (stage ? stage : "");
        if (envFlag("SCENE_SHADER_MOTION_TRACE", false) &&
            s_loggedTemporalUnsafeMotion.insert(logKey).second) {
            sLog.out("[WE-Motion] temporal_reset_unsupported shader=", shaderName,
                     " stage=", stage ? stage : "unknown");
        }
    }
    return nullptr;
}

// Does a later main effect pass write non-reactive shader motion? Hoisted verbatim
// from the renderImageObjectImpl [&] lambda (captured obj + deferredFinalSceneEffectIndex).
bool SceneRenderer::nextMainEffectPassWritesNonReactiveMotionCtx(
    const SceneObject& obj, const std::optional<size_t>& deferredFinalSceneEffectIndex,
    size_t effectPassIndex) {
    for (size_t i = effectPassIndex + 1; i < obj.effectPasses.size(); ++i) {
        if (deferredFinalSceneEffectIndex.has_value() &&
            i == *deferredFinalSceneEffectIndex) {
            return false;
        }
        const ScenePass& laterPass = obj.effectPasses[i];
        if (!scenePassEffectVisible(laterPass)) continue;
        if (laterPass.type == PassType::Swap) return false;
        if (laterPass.target.has_value() || laterPass.source.has_value()) return false;
        return passLikelyWritesNonReactiveShaderMotion(laterPass, obj.perspective);
    }
    return false;
}

} // namespace SceneRuntime
