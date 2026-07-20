#import "SceneRenderer.h"

#include "SceneRendererFrameContext.h"
#include "SceneRendererHelpers.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <unordered_map>

namespace SceneRuntime {
namespace {

std::optional<float> frameSetupEnvFloatValue(const char* name) {
    static std::unordered_map<const char*, std::optional<float>> cache;
    auto it = cache.find(name);
    if (it != cache.end()) return it->second;

    const char* value = cachedGetenv(name);
    if (!value || !*value) {
        cache.emplace(name, std::nullopt);
        return std::nullopt;
    }
    char* end = nullptr;
    const float parsed = std::strtof(value, &end);
    if (!end || *end != '\0' || !std::isfinite(parsed)) {
        cache.emplace(name, std::nullopt);
        return std::nullopt;
    }
    cache.emplace(name, parsed);
    return parsed;
}

} // namespace

RenderFrameContext SceneRenderer::makeFrameTargetContext(
    SceneRuntime& scene,
    WallpaperEngine::Assets::AssetLocator& assets,
    id<MTLCommandBuffer> cmd,
    id<MTLTexture> drawableTexture,
    float timeSeconds,
    Metal::OutputScalingMode outputScalingMode,
    bool aggressiveOptimizationEnabled,
    Metal::DynamicDistortionQuality dynamicDistortionQuality,
    bool deferredFinalRoiEnabled,
    bool lazyImagePingRtsEnabled,
    bool puppetEffectCompactionEnabled,
    bool puppetSparseTemporalEffectsEnabled,
    id<MTLTexture> temporalMotionTexture,
    bool shaderMotionOutputEnabled,
    id<MTLTexture> temporalReactiveMaskTexture,
    float textSupersampleScale,
    bool maskBoundaryReconstructionEnabled,
    float maskBoundaryReconstructionScale,
    RenderResolutionContext resolutionContext) {
    RenderFrameContext ctx;
    ctx.scene = &scene;
    ctx.assets = &assets;
    ctx.cmd = cmd;
    ctx.drawableTexture = drawableTexture;
    ctx.timeSeconds = timeSeconds;
    ctx.outputScalingMode = outputScalingMode;
    ctx.aggressiveOptimizationEnabled = aggressiveOptimizationEnabled;
    ctx.dynamicDistortionQuality = dynamicDistortionQuality;
    ctx.deferredFinalRoiEnabled = deferredFinalRoiEnabled;
    ctx.lazyImagePingRtsEnabled = lazyImagePingRtsEnabled;
    ctx.puppetEffectCompactionEnabled = puppetEffectCompactionEnabled;
    ctx.puppetSparseTemporalEffectsEnabled =
        puppetSparseTemporalEffectsEnabled;
    ctx.maskBoundaryReconstructionEnabled = maskBoundaryReconstructionEnabled;
    ctx.maskBoundaryReconstructionScale =
        std::clamp(maskBoundaryReconstructionScale, 0.25f, 0.75f);
    ctx.temporalMotionTexture = temporalMotionTexture;
    ctx.temporalReactiveMaskTexture = temporalReactiveMaskTexture;
    ctx.shaderMotionOutputEnabled = shaderMotionOutputEnabled && temporalMotionTexture != nil;
    ctx.temporalMotionTextureNeedsClear =
        ctx.shaderMotionOutputEnabled &&
        envFlag("SCENE_SHADER_MOTION_DEFER_TEMPORAL_CLEAR", false);
    ctx.textSupersampleScale = std::max(textSupersampleScale, 1.0f);

    static const bool finalQuadDebug = envFlag("SCENE_FINAL_QUAD_DEBUG", false);
    static const std::optional<int> finalQuadDebugObject =
        envInt("SCENE_FINAL_QUAD_OBJECT");
    ctx.finalQuadDebug = finalQuadDebug;
    ctx.finalQuadDebugObject = finalQuadDebugObject;

    ctx.orthoSize = scene.orthoSize;
    const glm::vec2 authoredOrthoSafe(
        std::max(ctx.orthoSize.x, 1.0f),
        std::max(ctx.orthoSize.y, 1.0f));
    ctx.outputSize =
        (drawableTexture && drawableTexture.width > 0 && drawableTexture.height > 0)
            ? glm::vec2((float)drawableTexture.width, (float)drawableTexture.height)
            : authoredOrthoSafe;
    ctx.resolution = resolutionContext.resolvedFor(
        std::max(1, (int)std::lround(ctx.outputSize.x)),
        std::max(1, (int)std::lround(ctx.outputSize.y)));
    m_effectOptimizerDisplayWidth = static_cast<uint32_t>(
        std::max(1, ctx.resolution.displayExtent.width));
    m_effectOptimizerDisplayHeight = static_cast<uint32_t>(
        std::max(1, ctx.resolution.displayExtent.height));

    const ViewportScaleMode viewportScaleMode = viewportScaleModeForOutput(outputScalingMode);
    static const bool viewportOrthoProjection =
        envFlag("SCENE_VIEWPORT_ORTHO_PROJECTION", true);
    const bool useViewportOrthoProjection =
        viewportOrthoProjection && viewportScaleMode == ViewportScaleMode::Cover;
    ctx.orthoSafe = useViewportOrthoProjection
        ? visibleOrthoSizeForOutput(authoredOrthoSafe, ctx.outputSize, viewportScaleMode)
        : authoredOrthoSafe;
    ctx.compSize = useViewportOrthoProjection
        ? safeViewportSize(ctx.outputSize)
        : outputScaledSourceSize(authoredOrthoSafe, ctx.outputSize, viewportScaleMode);

    const ViewportPlacement outputPlacement =
        computeViewportPlacement(safeViewportSize(ctx.compSize),
                                 safeViewportSize(ctx.outputSize),
                                 viewportScaleMode);
    const glm::vec2 visibleUvMin = glm::clamp(
        outputPlacement.uvOffset, glm::vec2(0.0f), glm::vec2(1.0f));
    const glm::vec2 visibleUvMax = glm::clamp(
        outputPlacement.uvOffset + outputPlacement.uvScale,
        glm::vec2(0.0f), glm::vec2(1.0f));
    ctx.viewportCropActive =
        visibleUvMin.x > 0.0001f ||
        visibleUvMin.y > 0.0001f ||
        visibleUvMax.x < 0.9999f ||
        visibleUvMax.y < 0.9999f;
    static const bool viewportSceneScissor =
        envFlag("SCENE_VIEWPORT_SCENE_SCISSOR", true);
    static const bool viewportEffectScissor =
        envFlag("SCENE_VIEWPORT_EFFECT_SCISSOR", true);
    static const float viewportSceneScissorGuardPx = []() {
        return std::max(
            0.0f,
            frameSetupEnvFloatValue("SCENE_VIEWPORT_SCENE_GUARD").value_or(32.0f));
    }();
    static const float viewportEffectScissorGuardPx = []() {
        return std::max(
            0.0f,
            frameSetupEnvFloatValue("SCENE_VIEWPORT_EFFECT_GUARD").value_or(96.0f));
    }();
    ctx.viewportSceneScissorEnabled = viewportSceneScissor;
    ctx.viewportEffectScissorEnabled = viewportEffectScissor;
    ctx.viewportVisibleUvRect = glm::vec4(
        visibleUvMin.x, visibleUvMin.y, visibleUvMax.x, visibleUvMax.y);
    ctx.viewportSceneScissorGuardPx = viewportSceneScissorGuardPx;
    ctx.viewportEffectScissorGuardPx = viewportEffectScissorGuardPx;

    static const bool viewportScissorTrace =
        envFlag("SCENE_VIEWPORT_SCISSOR_TRACE", false);
    if (viewportScissorTrace && ctx.viewportCropActive) {
        static bool loggedViewportScissor = false;
        if (!loggedViewportScissor) {
            loggedViewportScissor = true;
            sLog.out("[ViewportScissor] source=", ctx.compSize.x, "x", ctx.compSize.y,
                     " output=", ctx.outputSize.x, "x", ctx.outputSize.y,
                     " uv=", visibleUvMin.x, ",", visibleUvMin.y,
                     "-", visibleUvMax.x, ",", visibleUvMax.y,
                     " sceneGuard=", viewportSceneScissorGuardPx,
                     " effectGuard=", viewportEffectScissorGuardPx);
        }
    }

    ctx.nearZ = 0.0f;
    ctx.farZ = std::max(scene.cameraFar, 1000.0f);

    m_rts.setBaseSize(std::max(1, (int)std::lround(ctx.compSize.x)),
                      std::max(1, (int)std::lround(ctx.compSize.y)));
    m_rts.setSampleCount("_rt_FullFrameBuffer", m_msaaSampleCount);
    m_rts.setSampleCount("_rt_FullFrameBuffer_Copy", m_msaaSampleCount);
    ctx.fullPrimary = m_rts.fullFramebuffer();
    ctx.fullSecondary = m_rts.getTexture("_rt_FullFrameBuffer_Copy");
    ctx.full = ctx.fullPrimary;
    ctx.finalSceneClear = scene.clearEnabled
        ? std::optional<MTLClearColor>(MTLClearColorMake(
              scene.clearColor.x, scene.clearColor.y, scene.clearColor.z, 1.0))
        : std::nullopt;
    ctx.finalSceneWriteMask = std::optional<MTLColorWriteMask>(
        MTLColorWriteMaskRed | MTLColorWriteMaskGreen | MTLColorWriteMaskBlue);
    return ctx;
}

} // namespace SceneRuntime
