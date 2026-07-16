#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#import <Accelerate/Accelerate.h>
#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreAudio/CoreAudio.h>
#import <Foundation/Foundation.h>

#if __has_include(<CoreAudio/AudioHardwareTapping.h>) && __has_include(<CoreAudio/CATapDescription.h>)
#import <CoreAudio/AudioHardwareTapping.h>
#import <CoreAudio/CATapDescription.h>
#define SCENE_HAVE_COREAUDIO_TAP 1
#else
#define SCENE_HAVE_COREAUDIO_TAP 0
#endif

#include "Metal/RenderTargetPool.h"
#include "Metal/MetalPipelineCache.h"
#include "Metal/MetalRenderer.h"
#include "Metal/SignpostScope.h"
#include "Metal/WEEffectPipelineCache.h"
#include "Assets/TextureLoader.h"
#include "LayerEvaluator.h"
#include "SceneParallaxPolicy.h"
#include "SceneConstantAnimation.h"
#include "NowPlayingState.h"
#include "SystemAudioSpectrum.h"
#include "SceneScriptAnimation.h"
#include "SceneScriptAnimationReadback.h"
#include "SceneScriptSharedState.h"
#include "SceneTimeStage.h"
#include "SceneBillboardProjection.h"
#include "ParticleInstanceScriptBindings.h"
#include "SceneCameraMatrices.h"
#include "SceneReflectionCapture.h"
#include "SceneScriptLayerBindings.h"
#include "SceneScriptPreparedBindings.h"
#include "SceneGraph.h"
#include "TransformResolver.h"
#include "ViewportPlacement.h"
#include "PuppetPipeline.h"
#include "PuppetAnimationController.h"
#include "Script/WEScriptRuntime.h"

#include "WallpaperEngine/Logging/Log.h"

#include <unordered_set>
#include <algorithm>
#include <atomic>
#include <array>
#include <charconv>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string_view>
#include <vector>
#include <unordered_map>
#include <chrono>
#include <glm/gtc/matrix_transform.hpp>

#include "SceneRendererHelpers.h"

namespace SceneRuntime {

static std::atomic<uint64_t> s_nextRendererInstanceId{1};
class LiveSystemAudioSpectrumProvider;
}

namespace SceneRuntime {

// Defined in SceneRendererImageObject.mm / SceneRendererDraw.mm.
void clearImageObjectStaticCaches();
void clearDrawStaticCaches();

void SceneRenderer::clearStaticCaches() {
    clearImageObjectStaticCaches();
    clearDrawStaticCaches();
}

void SceneRenderer::presentDisplayTexture(id<MTLCommandBuffer> cmd,
                                          id<MTLTexture> sourceTexture,
                                          id<MTLTexture> drawableTexture) {
    if (!cmd || !sourceTexture || !drawableTexture) return;
    if (sourceTexture.width != drawableTexture.width ||
        sourceTexture.height != drawableTexture.height) {
        sLog.error("[Present-R7] size mismatch source=", (uint64_t)sourceTexture.width, "x",
                   (uint64_t)sourceTexture.height, " drawable=",
                   (uint64_t)drawableTexture.width, "x", (uint64_t)drawableTexture.height);
        return;
    }

    std::array<id<MTLTexture>, 16> textureSlots = {
        sourceTexture, nil, nil, nil, nil, nil, nil, nil,
        nil, nil, nil, nil, nil, nil, nil, nil
    };
    // Match the normal scene presentation convention. MetalFX preserves the
    // source texture's logical orientation; the fullscreen vertex shader must
    // therefore apply its usual OpenGL-style Y flip here as well.
    const FragmentUniforms uniforms{
        0.0f,
        vector_float2{(float)drawableTexture.width, (float)drawableTexture.height},
        sceneMaskFlipYDefaultOn(),
        vector_float2{1.0f, 1.0f},
        vector_float2{0.0f, 0.0f}
    };
    drawFullscreen(cmd, drawableTexture, textureSlots,
                   Metal::ShaderKind::Copy, 0, Metal::BlendMode::Disabled,
                   uniforms, std::nullopt, false, false, std::nullopt,
                   "framebufferOnlyPresent", nullptr,
                   StandaloneEncoderSource::Present);
}

static const char* kCopilotSceneRendererMarker = "COPILOT_SCENERENDERER_MARKER";

static constexpr std::array<const char*, EncoderBoundaryStats::kKindCount>
    kTrackedEncoderKindNames = {"scene", "material", "effect"};

static constexpr std::array<const char*, EncoderBoundaryStats::kReasonCount>
    kEncoderBreakReasonNames = {
        "scope_complete",
        "color_attachment",
        "depth_attachment",
        "mrt_attachments",
        "object_local_passes",
        "color_blend_batch",
        "color_blend_fetch",
        "compose_boundary",
        "motion_boundary",
        "mask_boundary",
        "reflection_snapshot",
        "scissor_preserve",
        "read_after_write",
        "subsystem_boundary",
        "probe",
        "debug",
        "unknown",
    };

static constexpr std::array<const char*, EncoderBoundaryStats::kFetchRejectCount>
    kFramebufferFetchRejectNames = {
        "current_attachment",
        "source_binding",
        "explicit_target",
        "distortion",
        "mask_boundary",
        "shape_direct",
        "motion_output",
        "blend_mode",
        "shader_ineligible",
    };

static constexpr std::array<
    const char*, EncoderBoundaryStats::kPassthroughSceneFetchRejectCount>
    kPassthroughSceneFetchRejectNames = {
        "deferred_or_reconstruct",
        "pass_shape",
        "pass_contract",
        "compose",
        "attachment",
        "empty_scene",
        "multisample",
        "depth",
        "motion",
        "active_draw_state",
        "scene_lights",
        "gpu_profile",
        "write_mask",
        "shader_ineligible",
        "sampler_default",
        "pipeline",
        "draw",
    };

static constexpr std::array<const char*, EncoderBoundaryStats::kStandaloneSourceCount>
    kStandaloneEncoderSourceNames = {
        "reflection",
        "compose",
        "motion",
        "puppet",
        "mask",
        "text",
        "effect_scissor",
        "passthrough",
        "color_blend",
        "deferred_final",
        "model",
        "shadow",
        "dynamic_layer",
        "particle",
        "bloom",
        "present",
        "clear",
        "debug",
        "fallback",
        "other",
    };

static void logEncoderBoundaryStats(const EncoderBoundaryStats& stats,
                                    int legacyRenderEncoders,
                                    uint64_t rendererInstanceId,
                                    uint64_t frameIndex) {
    if (!stats.enabled) return;

    uint32_t totalOpened = 0;
    uint32_t totalClosed = 0;
    uint32_t totalActive = 0;
    uint32_t totalCloseUnderflows = 0;
    bool trackedCursorBalanced = true;
    bool trackedReasonsBalanced = true;
    bool trackedSingleCursorBalanced = true;
    for (size_t kind = 0; kind < EncoderBoundaryStats::kKindCount; ++kind) {
        totalOpened += stats.opened[kind];
        totalClosed += stats.closed[kind];
        totalActive += stats.activeDepth[kind];
        totalCloseUnderflows += stats.closeUnderflows[kind];
        trackedCursorBalanced =
            trackedCursorBalanced && stats.opened[kind] == stats.closed[kind];
        trackedSingleCursorBalanced =
            trackedSingleCursorBalanced && stats.maxActiveDepth[kind] <= 1;
        uint32_t reasonTotal = 0;
        for (size_t reason = 0;
             reason < EncoderBoundaryStats::kReasonCount;
             ++reason) {
            reasonTotal += stats.breaks[kind][reason];
        }
        trackedReasonsBalanced =
            trackedReasonsBalanced && reasonTotal == stats.closed[kind];
    }
    const bool trackedCountBalanced =
        trackedCursorBalanced && trackedReasonsBalanced;
    const bool trackedLifecycleBalanced =
        trackedCountBalanced && totalActive == 0 && stats.activeTracked == 0 &&
        totalCloseUnderflows == 0 && trackedSingleCursorBalanced &&
        stats.maxActiveTracked <= 1;

    uint32_t standaloneOpened = 0;
    uint32_t standaloneClosed = 0;
    uint32_t standaloneActive = 0;
    uint32_t standaloneCloseUnderflows = 0;
    bool standaloneCursorBalanced = true;
    bool standaloneSingleCursorBalanced = true;
    for (size_t source = 0;
         source < EncoderBoundaryStats::kStandaloneSourceCount;
         ++source) {
        standaloneOpened += stats.standaloneOpenedBySource[source];
        standaloneClosed += stats.standaloneClosedBySource[source];
        standaloneActive += stats.standaloneActiveDepth[source];
        standaloneCloseUnderflows +=
            stats.standaloneCloseUnderflows[source];
        standaloneCursorBalanced =
            standaloneCursorBalanced &&
            stats.standaloneOpenedBySource[source] ==
                stats.standaloneClosedBySource[source];
        standaloneSingleCursorBalanced =
            standaloneSingleCursorBalanced &&
            stats.standaloneMaxActiveDepth[source] <= 1;
    }
    const bool standaloneLifecycleBalanced =
        standaloneCursorBalanced && standaloneActive == 0 &&
        standaloneCloseUnderflows == 0 && standaloneSingleCursorBalanced;
    const uint32_t factoryOpened = totalOpened + standaloneOpened;
    const uint32_t factoryClosed = totalClosed + standaloneClosed;
    const bool lifecycleBalanced =
        trackedLifecycleBalanced && standaloneLifecycleBalanced &&
        factoryOpened == factoryClosed && stats.activeRenderFactory == 0 &&
        stats.maxActiveRenderFactory <= 1;
    // Keep this signed: a negative value is useful evidence that the legacy
    // call-site counter trails the actual encoder cursor accounting.
    // The legacy counters are deliberately coarse and are not a closure
    // invariant; opened/closed and the per-reason totals below are.
    const int legacyDelta = legacyRenderEncoders - (int)totalOpened;
    uint32_t legacyStandaloneTotal = 0;
    for (uint32_t count : stats.legacyStandaloneBySource) {
        legacyStandaloneTotal += count;
    }
    const int legacyAccountingDelta =
        legacyRenderEncoders - (int)totalOpened -
        (int)legacyStandaloneTotal;
    sLog.out("[EncoderBreaks] renderer=", rendererInstanceId,
             " frame=", frameIndex,
             " legacyRender=", legacyRenderEncoders,
             " trackedOpened=", totalOpened,
             " trackedClosed=", totalClosed,
             " standaloneOpened=", standaloneOpened,
             " standaloneClosed=", standaloneClosed,
             " factoryOpened=", factoryOpened,
             " factoryClosed=", factoryClosed,
             " legacyStandalone=", legacyStandaloneTotal,
             " legacyDelta=", legacyDelta,
             " legacyAccountingDelta=", legacyAccountingDelta,
             " balanced=", lifecycleBalanced ? 1 : 0,
             " trackedBalanced=", trackedLifecycleBalanced ? 1 : 0,
             " standaloneBalanced=", standaloneLifecycleBalanced ? 1 : 0,
             " trackedCountBalanced=", trackedCountBalanced ? 1 : 0,
             " active=", totalActive,
             " activeTracked=", stats.activeTracked,
             " maxActiveTracked=", stats.maxActiveTracked,
             " activeStandalone=", standaloneActive,
             " activeFactory=", stats.activeRenderFactory,
             " maxActiveFactory=", stats.maxActiveRenderFactory,
             " closeUnderflow=", totalCloseUnderflows,
             " standaloneCloseUnderflow=", standaloneCloseUnderflows,
             " singleCursorBalanced=", trackedSingleCursorBalanced ? 1 : 0,
             " cursorBalanced=", trackedCursorBalanced ? 1 : 0,
             " reasonsBalanced=", trackedReasonsBalanced ? 1 : 0);

    for (size_t kind = 0; kind < EncoderBoundaryStats::kKindCount; ++kind) {
        std::ostringstream line;
        line << "[EncoderBreaks] renderer=" << rendererInstanceId
             << " frame=" << frameIndex
             << " kind=" << kTrackedEncoderKindNames[kind]
             << " opened=" << stats.opened[kind]
             << " closed=" << stats.closed[kind]
             << " active=" << stats.activeDepth[kind]
             << " maxActive=" << stats.maxActiveDepth[kind]
             << " closeUnderflow=" << stats.closeUnderflows[kind];
        for (size_t reason = 0; reason < EncoderBoundaryStats::kReasonCount; ++reason) {
            line << ' ' << kEncoderBreakReasonNames[reason]
                 << '=' << stats.breaks[kind][reason];
        }
        sLog.out(line.str());
    }

    std::ostringstream standaloneLine;
    standaloneLine << "[EncoderBreaks] renderer=" << rendererInstanceId
                   << " frame=" << frameIndex
                   << " legacy_standalone_sources total="
                   << legacyStandaloneTotal;
    for (size_t source = 0;
         source < EncoderBoundaryStats::kStandaloneSourceCount;
         ++source) {
        standaloneLine << ' ' << kStandaloneEncoderSourceNames[source]
                       << '=' << stats.legacyStandaloneBySource[source];
    }
    sLog.out(standaloneLine.str());

    std::ostringstream factoryStandaloneLine;
    factoryStandaloneLine << "[EncoderBreaks] renderer=" << rendererInstanceId
                          << " frame=" << frameIndex
                          << " factory_standalone_sources opened="
                          << standaloneOpened
                          << " closed=" << standaloneClosed
                          << " active=" << standaloneActive
                          << " format=open/close/active/max/underflow"
                          << " balanced="
                          << (standaloneLifecycleBalanced ? 1 : 0);
    for (size_t source = 0;
         source < EncoderBoundaryStats::kStandaloneSourceCount;
         ++source) {
        factoryStandaloneLine
            << ' ' << kStandaloneEncoderSourceNames[source]
            << '=' << stats.standaloneOpenedBySource[source]
            << '/' << stats.standaloneClosedBySource[source]
            << '/' << stats.standaloneActiveDepth[source]
            << '/' << stats.standaloneMaxActiveDepth[source]
            << '/' << stats.standaloneCloseUnderflows[source];
    }
    sLog.out(factoryStandaloneLine.str());

    std::ostringstream fetchLine;
    uint32_t fetchRejectTotal = 0;
    for (size_t reason = 0;
         reason < EncoderBoundaryStats::kFetchRejectCount;
         ++reason) {
        fetchRejectTotal += stats.framebufferFetchRejects[reason];
    }
    const bool fetchBalanced =
        stats.framebufferFetchOpportunities ==
        stats.framebufferFetchApplied + fetchRejectTotal;
    fetchLine << "[EncoderBreaks] renderer=" << rendererInstanceId
              << " frame=" << frameIndex
              << " framebuffer_fetch opportunities="
              << stats.framebufferFetchOpportunities
              << " applied=" << stats.framebufferFetchApplied
              << " balanced=" << (fetchBalanced ? 1 : 0);
    for (size_t reason = 0;
         reason < EncoderBoundaryStats::kFetchRejectCount;
         ++reason) {
        fetchLine << ' ' << kFramebufferFetchRejectNames[reason]
                  << '=' << stats.framebufferFetchRejects[reason];
    }
    sLog.out(fetchLine.str());

    std::ostringstream passthroughFetchLine;
    uint32_t passthroughFetchRejectTotal = 0;
    for (size_t reason = 0;
         reason < EncoderBoundaryStats::kPassthroughSceneFetchRejectCount;
         ++reason) {
        passthroughFetchRejectTotal +=
            stats.passthroughSceneFetchRejects[reason];
    }
    const bool passthroughFetchBalanced =
        stats.passthroughSceneFetchAttempts ==
        stats.passthroughSceneFetchApplied + passthroughFetchRejectTotal;
    passthroughFetchLine
        << "[EncoderBreaks] renderer=" << rendererInstanceId
        << " frame=" << frameIndex
        << " passthrough_scene_fetch attempts="
        << stats.passthroughSceneFetchAttempts
        << " applied=" << stats.passthroughSceneFetchApplied
        << " rejected=" << passthroughFetchRejectTotal
        << " balanced=" << (passthroughFetchBalanced ? 1 : 0);
    for (size_t reason = 0;
         reason < EncoderBoundaryStats::kPassthroughSceneFetchRejectCount;
         ++reason) {
        passthroughFetchLine
            << ' ' << kPassthroughSceneFetchRejectNames[reason]
            << '=' << stats.passthroughSceneFetchRejects[reason];
    }
    sLog.out(passthroughFetchLine.str());
}

static ViewportScaleMode viewportScaleModeForOutput(Metal::OutputScalingMode mode) {
    switch (mode) {
        case Metal::OutputScalingMode::Stretch:
            return ViewportScaleMode::Stretch;
        case Metal::OutputScalingMode::Contain:
            return ViewportScaleMode::Contain;
        case Metal::OutputScalingMode::Cover:
            return ViewportScaleMode::Cover;
    }
    return ViewportScaleMode::Cover;
}

static vector_float2 vectorFloat2(glm::vec2 v) {
    return vector_float2{v.x, v.y};
}

static glm::vec2 visibleViewportOriginScene(const RenderFrameContext& ctx) {
    return visibleViewportOriginScene(ctx.orthoSize, ctx.orthoSafe);
}

static glm::vec2 scenePointToVisibleViewport(const RenderFrameContext& ctx, glm::vec2 p) {
    return scenePointToVisibleViewport(p, ctx.orthoSize, ctx.orthoSafe);
}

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

static constexpr int kAudioFFTSize = 1024;
static constexpr vDSP_Length kAudioFFTLog2 = 10;

static bool composeFboProfileEnabled() {
    static const bool enabled = envFlag("SCENE_COMPOSELAYER_FBO_PROFILE", false);
    return enabled;
}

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

static void applySceneCameraLayer(SceneRuntime& scene, TransformResolver& transformResolver) {
    if (!scene.cameraLayer || !envFlag("SCENE_CAMERA_LAYER", true)) return;
    const auto resolved = transformResolver.resolveModelSpaceNodeTransform(scene.cameraLayer->id);
    if (!resolved) return;

    glm::vec3 forward = rotatedUnitVector(glm::vec3(0.0f, 0.0f, -1.0f), resolved->anglesDeg);
    if (glm::length(forward) <= 0.00001f) forward = glm::vec3(0.0f, 0.0f, -1.0f);
    forward = glm::normalize(forward);

    glm::vec3 up = rotatedUnitVector(glm::vec3(0.0f, 1.0f, 0.0f), resolved->anglesDeg);
    if (glm::length(up) <= 0.00001f || glm::length(glm::cross(forward, up)) <= 0.00001f) {
        up = glm::vec3(0.0f, 1.0f, 0.0f);
    }
    up = glm::normalize(up);

    scene.cameraEye = resolved->origin;
    scene.cameraCenter = scene.cameraEye + forward;
    scene.cameraUp = up;

    float fov = floatFromSetting(scene.cameraLayer->fov).value_or(scene.cameraFov);
    const float zoom = floatFromSetting(scene.cameraLayer->zoom).value_or(1.0f);
    if (std::isfinite(zoom) && zoom > 0.0001f) {
        fov /= zoom;
    }
    if (std::isfinite(fov) && fov > 1.0f) {
        scene.cameraFov = std::clamp(fov, 1.0f, 179.0f);
    }
}

static ScriptMat4 scriptMat4FromGlm(const glm::mat4& m) {
    ScriptMat4 out{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            out[col * 4 + row] = m[col][row];
        }
    }
    return out;
}

static glm::mat4 glmMat4FromScript(const ScriptMat4& m) {
    glm::mat4 out(1.0f);
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            out[col][row] = static_cast<float>(m[col * 4 + row]);
        }
    }
    return out;
}

static ScriptCameraTransforms scriptPerspectiveCameraTransforms(const SceneRuntime& scene,
                                                               const glm::vec2& targetSize) {
    const ScenePerspectiveCameraMatrices matrices =
        perspectiveCameraMatrices(scene,
                                  std::max(targetSize.x, 1.0f),
                                  std::max(targetSize.y, 1.0f));
    ScriptCameraTransforms out;
    out.view = scriptMat4FromGlm(matrices.view);
    out.projection = scriptMat4FromGlm(matrices.projection);
    out.viewProjection = scriptMat4FromGlm(matrices.viewProjection);
    return out;
}

static void applyScriptCameraTransformOverride(SceneRuntime& scene,
                                               const ScriptCameraTransforms& transforms) {
    scene.cameraViewOverride = glmMat4FromScript(transforms.view);
    scene.cameraProjectionOverride = glmMat4FromScript(transforms.projection);
    scene.cameraViewProjectionOverride = glmMat4FromScript(transforms.viewProjection);
    scene.cameraMatricesOverridden = true;
}

static uint64_t samplerSlotNamesHash(const std::array<std::string, 16>& names) {
    uint64_t h = 1469598103934665603ULL;
    for (const std::string& name : names) {
        h ^= (uint64_t)name.size();
        h *= 1099511628211ULL;
        for (unsigned char c : name) {
            h ^= (uint64_t)c;
            h *= 1099511628211ULL;
        }
        h ^= 0xffU;
        h *= 1099511628211ULL;
    }
    return h;
}

static std::optional<float> envFloatValue(const char* name) {
    static std::unordered_map<const char*, std::optional<float>> s_ptrCache;
    auto it = s_ptrCache.find(name);
    if (it != s_ptrCache.end()) return it->second;

    const char* s = cachedGetenv(name);
    if (!s || !*s) {
        s_ptrCache.emplace(name, std::nullopt);
        return std::nullopt;
    }
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (!end || *end != '\0' || !std::isfinite(v)) {
        s_ptrCache.emplace(name, std::nullopt);
        return std::nullopt;
    }
    s_ptrCache.emplace(name, v);
    return v;
}

static double audioProcessIntervalSeconds() {
    // Re-FFT cadence. A 1024-sample window is ~23ms at 44.1kHz, so a 30ms hop leaves a gap between
    // successive windows → decorrelated, jumpy spectra. Use ~16ms (one frame) so windows OVERLAP
    // (correlated, fresher targets); combined with the EMA smoothing in fillSpectrumMips this gives a
    // smooth waveform instead of the old twitch. Tune with SCENE_AUDIO_PROCESS_MS.
    const float ms = envFloatValue("SCENE_AUDIO_PROCESS_MS").value_or(16.0f);
    return (double)std::clamp(ms, 6.0f, 100.0f) * 0.001;
}

static float audioMagnitudeToWELevel(float mag2, int band) {
    float f1 = 0.0f;
    if (mag2 > 0.0f) {
        f1 = 0.35f * std::log10(mag2);
    }
    const float shaped = f1 * (float)(2.0 - std::exp((1.0 - band / 63.0) - 0.5));
    return std::clamp(shaped, 0.0f, 1.0f);
}

static void fillDest64FromSplitFFT(const DSPSplitComplex& split,
                                   std::array<float, 64>& dest64) {
    for (int band = 0; band < 64; ++band) {
        // WE's frequency 0 is the first bass bucket, not the FFT DC
        // component.  The old band*2 mapping made sourceFrequency=0
        // read DC, so low-band audio-reactive effects barely followed
        // actual music.  Use two real FFT bins per bucket, starting at
        // bin 1, and keep the stronger one to preserve fast bass attacks.
        const int firstBin = band * 2 + 1;
        const int secondBin = firstBin + 1;
        float mag2 = 0.0f;
        if (firstBin < kAudioFFTSize / 2) {
            const float r = split.realp[(size_t)firstBin];
            const float i = split.imagp[(size_t)firstBin];
            mag2 = std::max(mag2, r * r + i * i);
        }
        if (secondBin < kAudioFFTSize / 2) {
            const float r = split.realp[(size_t)secondBin];
            const float i = split.imagp[(size_t)secondBin];
            mag2 = std::max(mag2, r * r + i * i);
        }
        dest64[(size_t)band] = audioMagnitudeToWELevel(mag2, band);
    }
}

static void fillSpectrumMips(SceneRuntime& scene, const std::array<float, 64>& dest64, float dtSeconds) {
    // Temporal smoothing: the raw per-FFT magnitudes are noisy and the FFT only refreshes ~30-60Hz
    // while we render at 60fps, so copying them straight makes the bars twitch/convulse. Apply a
    // per-band EMA with a fast attack and a slower decay (the classic audio-viz "rise quick, settle
    // slow" feel WE uses) toward the latest spectrum. dt-based so it is frame-rate independent.
    // Disable with SCENE_AUDIO_NO_SMOOTH=1; tune with SCENE_AUDIO_ATTACK_MS / SCENE_AUDIO_DECAY_MS.
    static const bool kSmooth = !envFlag("SCENE_AUDIO_NO_SMOOTH", false);
    static const float tauAttack = std::max(0.001f, envFloatValue("SCENE_AUDIO_ATTACK_MS").value_or(50.0f) * 0.001f);
    static const float tauDecay  = std::max(0.001f, envFloatValue("SCENE_AUDIO_DECAY_MS").value_or(190.0f) * 0.001f);
    const float dt = std::clamp(dtSeconds, 0.0f, 0.1f);
    const float aAttack = kSmooth ? std::clamp(1.0f - std::exp(-dt / tauAttack), 0.0f, 1.0f) : 1.0f;
    const float aDecay  = kSmooth ? std::clamp(1.0f - std::exp(-dt / tauDecay),  0.0f, 1.0f) : 1.0f;

    std::array<float, 64> smooth64{};
    for (int i = 0; i < 64; ++i) {
        const float target = std::isfinite(dest64[(size_t)i]) ? dest64[(size_t)i] : 0.0f;
        float cur = scene.audio.spectrum64[(size_t)i];
        if (!std::isfinite(cur)) cur = 0.0f;
        cur += (target - cur) * (target > cur ? aAttack : aDecay);
        smooth64[(size_t)i] = cur;
    }

    std::array<float, 32> dest32{};
    std::array<float, 16> dest16{};
    for (int band = 0; band < 64; ++band) {
        const float f1 = smooth64[(size_t)band];
        dest32[(size_t)(band >> 1)] = std::min(1.0f, f1 * (float)(2.0 - std::exp((1.0 - band / 31.0) - 0.5)));
        dest16[(size_t)(band >> 2)] = std::min(1.0f, f1 * (float)(2.0 - std::exp((1.0 - band / 15.0) - 0.5)));
    }

    float level = 0.0f;
    for (int i = 0; i < 64; ++i) {
        scene.audio.spectrum64[(size_t)i] = smooth64[(size_t)i];
        level = std::max(level, smooth64[(size_t)i]);
        if (i < 32) {
            scene.audio.spectrum32[(size_t)i] = dest32[(size_t)i];
        }
        if (i < 16) {
            scene.audio.spectrum16[(size_t)i] = dest16[(size_t)i];
        }
    }
    scene.audio.level = level;
}

class LiveSystemAudioSpectrumProvider {
  public:
    static LiveSystemAudioSpectrumProvider& shared() {
        static LiveSystemAudioSpectrumProvider provider;
        return provider;
    }

    bool spectrum(std::array<float, 64>& dest64) {
        ensureStarted();

        std::array<float, kAudioFFTSize> samples{};
        const double now = nowSeconds();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_hasSpectrum && (now - m_lastProcessTime) < audioProcessIntervalSeconds()) {
                dest64 = m_processed64;
                return true;
            }
            if (m_sampleCount < kAudioFFTSize) {
                if (m_active) {
                    dest64.fill(0.0f);
                    m_processed64 = dest64;
                    m_hasSpectrum = true;
                    m_lastProcessTime = now;
                    return true;
                }
                return false;
            }
            const double age = now - m_lastSampleTime;
            if (age > 0.75) {
                dest64.fill(0.0f);
                m_processed64 = dest64;
                m_hasSpectrum = true;
                m_lastProcessTime = now;
                return m_active || m_hasSpectrum;
            }

            const size_t start = (m_writeIndex + m_ring.size() - kAudioFFTSize) % m_ring.size();
            for (size_t i = 0; i < kAudioFFTSize; ++i) {
                samples[i] = m_ring[(start + i) % m_ring.size()];
            }
        }

        if (!m_fftSetup) return false;

        {
            std::lock_guard<std::mutex> processLock(m_fftMutex);
            processSamples(samples, dest64);
        }
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_processed64 = dest64;
            m_hasSpectrum = true;
            m_lastProcessTime = now;
        }

        if (envFlag("SCENE_AUDIO_DEBUG", false)) {
            if (now - m_lastDebugLogTime > 1.0) {
                m_lastDebugLogTime = now;
                float maxBand = 0.0f;
                for (float v : dest64) maxBand = std::max(maxBand, v);
                sLog.out("[Audio/Live] system spectrum max=", maxBand,
                         " samples=", (int)m_sampleCount);
            }
        }
        return true;
    }

    bool stereoSpectrum(std::array<float, 64>& left64,
                        std::array<float, 64>& right64) {
        ensureStarted();

        std::array<float, kAudioFFTSize> leftSamples{};
        std::array<float, kAudioFFTSize> rightSamples{};
        const double now = nowSeconds();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_hasStereoSpectrum &&
                (now - m_lastStereoProcessTime) < audioProcessIntervalSeconds()) {
                left64 = m_processedLeft64;
                right64 = m_processedRight64;
                return true;
            }
            if (m_sampleCount < kAudioFFTSize) {
                if (m_active) {
                    left64.fill(0.0f);
                    right64.fill(0.0f);
                    m_processedLeft64 = left64;
                    m_processedRight64 = right64;
                    m_hasStereoSpectrum = true;
                    m_lastStereoProcessTime = now;
                    return true;
                }
                return false;
            }
            const double age = now - m_lastSampleTime;
            if (age > 0.75) {
                left64.fill(0.0f);
                right64.fill(0.0f);
                m_processedLeft64 = left64;
                m_processedRight64 = right64;
                m_hasStereoSpectrum = true;
                m_lastStereoProcessTime = now;
                return m_active || m_hasStereoSpectrum;
            }

            const size_t start =
                (m_writeIndex + m_ring.size() - kAudioFFTSize) % m_ring.size();
            for (size_t i = 0; i < kAudioFFTSize; ++i) {
                const size_t index = (start + i) % m_ring.size();
                leftSamples[i] = m_leftRing[index];
                rightSamples[i] = m_rightRing[index];
            }
        }

        if (!m_fftSetup) return false;
        {
            // vDSP FFT setups may be reused, but not concurrently. Scene and
            // Web previews can query the shared provider from different queues.
            std::lock_guard<std::mutex> processLock(m_fftMutex);
            processSamples(leftSamples, left64);
            processSamples(rightSamples, right64);
        }
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_processedLeft64 = left64;
            m_processedRight64 = right64;
            m_hasStereoSpectrum = true;
            m_lastStereoProcessTime = now;
        }
        return true;
    }

    void handleAudioBufferList(const AudioBufferList* audioList) {
        if (!audioList || audioList->mNumberBuffers == 0) return;

        std::unique_lock<std::mutex> lock(m_mutex, std::try_to_lock);
        if (!lock.owns_lock()) return;

        const AudioStreamBasicDescription asbd = m_tapFormat;
        if (asbd.mFormatID != kAudioFormatLinearPCM) return;

        const UInt32 bits = asbd.mBitsPerChannel ? asbd.mBitsPerChannel : 32;
        const UInt32 bytesPerSample = std::max<UInt32>(1, bits / 8);
        const UInt32 channelsPerFrame = std::max<UInt32>(1, asbd.mChannelsPerFrame);
        const bool isFloat = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0;
        const bool isSignedInteger = (asbd.mFormatFlags & kAudioFormatFlagIsSignedInteger) != 0;
        const bool isNonInterleaved = (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0;

        auto readSample = [&](const void* data, size_t index) -> float {
            if (!data) return 0.0f;
            if (isFloat && bits == 32) {
                return std::clamp(reinterpret_cast<const float*>(data)[index], -1.0f, 1.0f);
            }
            if (isFloat && bits == 64) {
                return std::clamp((float)reinterpret_cast<const double*>(data)[index], -1.0f, 1.0f);
            }
            if (isSignedInteger && bits == 16) {
                return (float)reinterpret_cast<const int16_t*>(data)[index] / 32768.0f;
            }
            if (isSignedInteger && bits == 32) {
                return (float)((double)reinterpret_cast<const int32_t*>(data)[index] / 2147483648.0);
            }
            if (!isSignedInteger && bits == 8) {
                return ((float)reinterpret_cast<const uint8_t*>(data)[index] - 128.0f) / 128.0f;
            }
            return 0.0f;
        };

        auto appendLocked = [&](float mono, float left, float right) {
            m_ring[m_writeIndex] = std::clamp(mono, -1.0f, 1.0f);
            m_leftRing[m_writeIndex] = std::clamp(left, -1.0f, 1.0f);
            m_rightRing[m_writeIndex] = std::clamp(right, -1.0f, 1.0f);
            m_writeIndex = (m_writeIndex + 1) % m_ring.size();
            m_sampleCount = std::min(m_sampleCount + 1, m_ring.size());
        };

        size_t appended = 0;
        if (isNonInterleaved) {
            size_t frames = SIZE_MAX;
            for (UInt32 b = 0; b < audioList->mNumberBuffers; ++b) {
                const AudioBuffer& buffer = audioList->mBuffers[b];
                frames = std::min(frames, (size_t)buffer.mDataByteSize / bytesPerSample);
            }
            if (frames == SIZE_MAX) frames = 0;

            for (size_t frame = 0; frame < frames; ++frame) {
                float sum = 0.0f;
                float left = 0.0f;
                float right = 0.0f;
                UInt32 count = 0;
                for (UInt32 b = 0; b < audioList->mNumberBuffers; ++b) {
                    const AudioBuffer& buffer = audioList->mBuffers[b];
                    const UInt32 channelCount = std::max<UInt32>(1, buffer.mNumberChannels);
                    for (UInt32 ch = 0; ch < channelCount; ++ch) {
                        const float sample = readSample(buffer.mData, frame * channelCount + ch);
                        if (count == 0) left = sample;
                        if (count == 1) right = sample;
                        sum += sample;
                        ++count;
                    }
                }
                if (count < 2) right = left;
                appendLocked(sum / (float)std::max<UInt32>(1, count), left, right);
                ++appended;
            }
        } else {
            const AudioBuffer& buffer = audioList->mBuffers[0];
            const UInt32 channelCount = std::max<UInt32>(1, buffer.mNumberChannels ? buffer.mNumberChannels : channelsPerFrame);
            const size_t frames = (size_t)buffer.mDataByteSize / (bytesPerSample * channelCount);
            for (size_t frame = 0; frame < frames; ++frame) {
                float sum = 0.0f;
                for (UInt32 ch = 0; ch < channelCount; ++ch) {
                    sum += readSample(buffer.mData, frame * channelCount + ch);
                }
                const float left = readSample(buffer.mData, frame * channelCount);
                const float right = channelCount > 1
                    ? readSample(buffer.mData, frame * channelCount + 1)
                    : left;
                appendLocked(sum / (float)channelCount, left, right);
                ++appended;
            }
        }

        if (appended > 0) {
            m_lastSampleTime = nowSeconds();
        }
    }

  private:
    LiveSystemAudioSpectrumProvider()
        : m_ring(48000, 0.0f),
          m_leftRing(48000, 0.0f),
          m_rightRing(48000, 0.0f) {
        m_fftSetup = vDSP_create_fftsetup(kAudioFFTLog2, kFFTRadix2);
        vDSP_hann_window(m_window.data(), kAudioFFTSize, vDSP_HANN_NORM);
    }

    ~LiveSystemAudioSpectrumProvider() {
        stopCapture();
        if (m_fftSetup) {
            vDSP_destroy_fftsetup(m_fftSetup);
            m_fftSetup = nullptr;
        }
    }

    static double nowSeconds() {
        using clock = std::chrono::steady_clock;
        return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
    }

    void processSamples(std::array<float, kAudioFFTSize>& samples,
                        std::array<float, 64>& destination) {
        float mean = 0.0f;
        vDSP_meanv(samples.data(), 1, &mean, kAudioFFTSize);
        const float negMean = -mean;
        vDSP_vsadd(samples.data(), 1, &negMean, samples.data(), 1, kAudioFFTSize);
        vDSP_vmul(samples.data(), 1, m_window.data(), 1, samples.data(), 1, kAudioFFTSize);

        std::array<float, kAudioFFTSize / 2> real{};
        std::array<float, kAudioFFTSize / 2> imag{};
        DSPSplitComplex split{real.data(), imag.data()};
        vDSP_ctoz(reinterpret_cast<const DSPComplex*>(samples.data()), 2,
                  &split, 1, kAudioFFTSize / 2);
        vDSP_fft_zrip(m_fftSetup, &split, 1, kAudioFFTLog2, FFT_FORWARD);
        fillDest64FromSplitFFT(split, destination);
    }

    void failOnce(const char* message, NSError* error = nil) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_failed = true;
        if (!m_failureLogged) {
            m_failureLogged = true;
            sLog.error("[Audio/Live] ", message,
                       error ? ": " : "",
                       error ? [[error localizedDescription] UTF8String] : "");
        }
    }

    void retryableFailStatus(const char* message, OSStatus status) {
        [[NSUserDefaults standardUserDefaults] setBool:NO
                                                forKey:@"scene_macos.systemAudioCaptureAuthorizedHint"];
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_failureLogged) {
            m_failureLogged = true;
            sLog.error("[Audio/Live] ", message, " (OSStatus=", (int)status, ")",
                       " — audio visualization needs System Audio Recording permission "
                       "(System Settings > Privacy & Security > Screen & System Audio Recording); "
                       "retrying every ", (int)kCaptureRetrySeconds, "s.");
        }
    }

#if SCENE_HAVE_COREAUDIO_TAP
    static AudioObjectPropertyAddress propertyAddress(AudioObjectPropertySelector selector,
                                                      AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal) {
        return AudioObjectPropertyAddress{selector, scope, kAudioObjectPropertyElementMain};
    }

    static OSStatus audioTapIOProc(AudioObjectID inDevice,
                                   const AudioTimeStamp* inNow,
                                   const AudioBufferList* inInputData,
                                   const AudioTimeStamp* inInputTime,
                                   AudioBufferList* outOutputData,
                                   const AudioTimeStamp* inOutputTime,
                                   void* inClientData) {
        (void)inDevice;
        (void)inNow;
        (void)inInputTime;
        (void)outOutputData;
        (void)inOutputTime;
        auto* provider = static_cast<LiveSystemAudioSpectrumProvider*>(inClientData);
        if (provider) {
            provider->handleAudioBufferList(inInputData);
        }
        return noErr;
    }

    bool startCoreAudioTap() {
        if (@available(macOS 14.2, *)) {
            @autoreleasepool {
                CATapDescription* tapDescription =
                    [[CATapDescription alloc] initStereoGlobalTapButExcludeProcesses:@[]];
                tapDescription.name = @"scene_macos System Audio";
                tapDescription.privateTap = YES;
                tapDescription.muteBehavior = CATapUnmuted;
                tapDescription.UUID = [NSUUID UUID];

                AudioObjectID tapID = kAudioObjectUnknown;
                OSStatus status = AudioHardwareCreateProcessTap(tapDescription, &tapID);
                if (status != noErr || tapID == kAudioObjectUnknown) {
                    retryableFailStatus("failed to create Core Audio process tap", status);
                    return false;
                }

                auto cleanupTap = [&]() {
                    if (tapID != kAudioObjectUnknown) {
                        AudioHardwareDestroyProcessTap(tapID);
                        tapID = kAudioObjectUnknown;
                    }
                };

                CFStringRef tapUID = nullptr;
                auto address = propertyAddress(kAudioTapPropertyUID);
                UInt32 propertySize = sizeof(tapUID);
                status = AudioObjectGetPropertyData(tapID, &address, 0, nullptr, &propertySize, &tapUID);
                if (status != noErr || !tapUID) {
                    retryableFailStatus("failed to read Core Audio tap UID", status);
                    cleanupTap();
                    return false;
                }

                AudioStreamBasicDescription tapFormat{};
                address = propertyAddress(kAudioTapPropertyFormat);
                propertySize = sizeof(tapFormat);
                status = AudioObjectGetPropertyData(tapID, &address, 0, nullptr, &propertySize, &tapFormat);
                if (status != noErr) {
                    retryableFailStatus("failed to read Core Audio tap format", status);
                    CFRelease(tapUID);
                    cleanupTap();
                    return false;
                }

                NSString* aggregateUID =
                    [NSString stringWithFormat:@"io.scene-macos.system-audio.%@",
                                               tapDescription.UUID.UUIDString];
                NSDictionary* tapEntry = @{
                    @(kAudioSubTapUIDKey): (__bridge NSString*)tapUID,
                };
                NSDictionary* aggregateDescription = @{
                    @(kAudioAggregateDeviceNameKey): @"scene_macos System Audio",
                    @(kAudioAggregateDeviceUIDKey): aggregateUID,
                    @(kAudioAggregateDeviceIsPrivateKey): @YES,
                    @(kAudioAggregateDeviceTapListKey): @[tapEntry],
                };

                AudioObjectID aggregateID = kAudioObjectUnknown;
                status = AudioHardwareCreateAggregateDevice((__bridge CFDictionaryRef)aggregateDescription, &aggregateID);
                CFRelease(tapUID);
                if (status != noErr || aggregateID == kAudioObjectUnknown) {
                    retryableFailStatus("failed to create Core Audio aggregate tap device", status);
                    cleanupTap();
                    return false;
                }

                auto cleanupAggregate = [&]() {
                    if (aggregateID != kAudioObjectUnknown) {
                        AudioHardwareDestroyAggregateDevice(aggregateID);
                        aggregateID = kAudioObjectUnknown;
                    }
                };

                AudioDeviceIOProcID ioProcID = nullptr;
                status = AudioDeviceCreateIOProcID(aggregateID, audioTapIOProc, this, &ioProcID);
                if (status != noErr || !ioProcID) {
                    retryableFailStatus("failed to create Core Audio tap IOProc", status);
                    cleanupAggregate();
                    cleanupTap();
                    return false;
                }

                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    m_tapFormat = tapFormat;
                }

                status = AudioDeviceStart(aggregateID, ioProcID);
                if (status != noErr) {
                    retryableFailStatus("failed to start Core Audio system-audio capture", status);
                    AudioDeviceDestroyIOProcID(aggregateID, ioProcID);
                    cleanupAggregate();
                    cleanupTap();
                    return false;
                }

                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    m_tapID = tapID;
                    m_aggregateID = aggregateID;
                    m_ioProcID = ioProcID;
                    m_active = true;
                    m_failureLogged = false;
                }

                [[NSUserDefaults standardUserDefaults] setBool:YES
                                                        forKey:@"scene_macos.systemAudioCaptureAuthorizedHint"];
                if (envFlag("SCENE_AUDIO_DEBUG", false)) {
                    sLog.out("[Audio/Live] Core Audio system-audio tap started");
                }
                return true;
            }
        }
        failOnce("Core Audio system-audio capture requires macOS 14.2+");
        return false;
    }

    void stopCapture() {
        if (@available(macOS 14.2, *)) {
            AudioObjectID tapID = kAudioObjectUnknown;
            AudioObjectID aggregateID = kAudioObjectUnknown;
            AudioDeviceIOProcID ioProcID = nullptr;
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                tapID = m_tapID;
                aggregateID = m_aggregateID;
                ioProcID = m_ioProcID;
                m_tapID = kAudioObjectUnknown;
                m_aggregateID = kAudioObjectUnknown;
                m_ioProcID = nullptr;
                m_active = false;
            }

            if (aggregateID != kAudioObjectUnknown && ioProcID) {
                AudioDeviceStop(aggregateID, ioProcID);
                AudioDeviceDestroyIOProcID(aggregateID, ioProcID);
            }
            if (aggregateID != kAudioObjectUnknown) {
                AudioHardwareDestroyAggregateDevice(aggregateID);
            }
            if (tapID != kAudioObjectUnknown) {
                AudioHardwareDestroyProcessTap(tapID);
            }
        }
    }
#else
    bool startCoreAudioTap() {
        failOnce("Core Audio system-audio capture API is not available in this SDK");
        return false;
    }

    void stopCapture() {}
#endif

    void ensureStarted() {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_failed || m_active) return;
            const double now = nowSeconds();
            if (m_startAttempted && now < m_nextRetryTime) return;
            m_startAttempted = true;
            m_nextRetryTime = now + kCaptureRetrySeconds;
        }

        (void)startCoreAudioTap();
    }

    std::mutex m_mutex;
    std::mutex m_fftMutex;
    std::vector<float> m_ring;
    std::vector<float> m_leftRing;
    std::vector<float> m_rightRing;
    size_t m_writeIndex = 0;
    size_t m_sampleCount = 0;
    double m_lastSampleTime = -1000.0;
    double m_lastProcessTime = -1000.0;
    double m_lastStereoProcessTime = -1000.0;
    double m_lastDebugLogTime = -1000.0;
    std::array<float, 64> m_processed64{};
    std::array<float, 64> m_processedLeft64{};
    std::array<float, 64> m_processedRight64{};
    std::array<float, kAudioFFTSize> m_window{};
    FFTSetup m_fftSetup = nullptr;
    static constexpr double kCaptureRetrySeconds = 8.0;
    double m_nextRetryTime = 0.0;
    bool m_startAttempted = false;
    bool m_active = false;
    bool m_hasSpectrum = false;
    bool m_hasStereoSpectrum = false;
    bool m_failed = false;
    bool m_failureLogged = false;
    AudioStreamBasicDescription m_tapFormat{};

#if SCENE_HAVE_COREAUDIO_TAP
    AudioObjectID m_tapID = kAudioObjectUnknown;
    AudioObjectID m_aggregateID = kAudioObjectUnknown;
    AudioDeviceIOProcID m_ioProcID = nullptr;
#endif
};

} // namespace SceneRuntime

namespace SceneRuntime {

bool liveSystemAudioSpectrum(std::array<float, 64>& dest64) {
    const char* mode = std::getenv("SCENE_AUDIO_SOURCE");
    if (mode && std::string_view(mode) == "file") return false;
    if (!envFlag("SCENE_AUDIO_LIVE", true)) return false;
    return LiveSystemAudioSpectrumProvider::shared().spectrum(dest64);
}

bool liveSystemAudioSpectrumStereo(std::array<float, 64>& left,
                                   std::array<float, 64>& right) {
    const char* mode = std::getenv("SCENE_AUDIO_SOURCE");
    if (mode && std::string_view(mode) == "file") return false;
    if (!envFlag("SCENE_AUDIO_LIVE", true)) return false;
    return LiveSystemAudioSpectrumProvider::shared().stereoSpectrum(left, right);
}

class VDSPSoundSpectrumAnalyzer {
  public:
    explicit VDSPSoundSpectrumAnalyzer(const std::string& physicalPath) {
        @autoreleasepool {
            NSString* path = [NSString stringWithUTF8String:physicalPath.c_str()];
            NSURL* url = [NSURL fileURLWithPath:path];
            NSError* error = nil;
            m_file = [[AVAudioFile alloc] initForReading:url error:&error];
            if (!m_file) {
                sLog.error("[Audio/vDSP] cannot open ", physicalPath, ": ",
                           error ? [[error localizedDescription] UTF8String] : "unknown error");
                return;
            }
            m_format = [m_file processingFormat];
            m_sampleRate = std::max(1.0, [m_format sampleRate]);
            m_channels = std::max<AVAudioChannelCount>(1, [m_format channelCount]);
            m_length = std::max<AVAudioFramePosition>(0, [m_file length]);
            m_fftSetup = vDSP_create_fftsetup(kAudioFFTLog2, kFFTRadix2);
            m_ok = (m_length > 0 && m_fftSetup != nullptr);
        }
    }

    ~VDSPSoundSpectrumAnalyzer() {
        if (m_fftSetup) {
            vDSP_destroy_fftsetup(m_fftSetup);
            m_fftSetup = nullptr;
        }
    }

    double durationSeconds() const {
        return m_sampleRate > 0.0 ? (double)m_length / m_sampleRate : 0.0;
    }

    bool ok() const { return m_ok; }

    bool spectrumAt(double timeSeconds, std::array<float, 64>& dest64) {
        if (!m_ok || !m_file || !m_format || m_length <= 0 || !m_fftSetup) return false;

        @autoreleasepool {
            const double duration = (double)m_length / m_sampleRate;
            const double wrappedTime = duration > 0.0 ? std::fmod(std::max(0.0, timeSeconds), duration) : 0.0;
            AVAudioFramePosition framePos = (AVAudioFramePosition)std::llround(wrappedTime * m_sampleRate);
            framePos = std::clamp<AVAudioFramePosition>(framePos, 0, std::max<AVAudioFramePosition>(0, m_length - 1));
            [m_file setFramePosition:framePos];

            AVAudioPCMBuffer* buffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:m_format
                                                                     frameCapacity:kAudioFFTSize];
            if (!buffer) return false;

            NSError* error = nil;
            const BOOL readOk = [m_file readIntoBuffer:buffer frameCount:kAudioFFTSize error:&error];
            if (!readOk || [buffer frameLength] == 0) return false;

            float* const* channels = [buffer floatChannelData];
            if (!channels) return false;

            std::array<float, kAudioFFTSize> samples{};
            const AVAudioFrameCount frameLength = std::min<AVAudioFrameCount>([buffer frameLength], kAudioFFTSize);
            const AVAudioChannelCount channelCount = std::min<AVAudioChannelCount>(m_channels, [buffer format].channelCount);
            for (AVAudioFrameCount i = 0; i < frameLength; ++i) {
                float mono = 0.0f;
                for (AVAudioChannelCount c = 0; c < channelCount; ++c) {
                    mono += channels[c][i];
                }
                samples[(size_t)i] = mono / (float)std::max<AVAudioChannelCount>(1, channelCount);
            }

            std::array<float, kAudioFFTSize / 2> real{};
            std::array<float, kAudioFFTSize / 2> imag{};
            for (int i = 0; i < kAudioFFTSize / 2; ++i) {
                real[(size_t)i] = samples[(size_t)(i * 2)];
                imag[(size_t)i] = samples[(size_t)(i * 2 + 1)];
            }

            DSPSplitComplex split{real.data(), imag.data()};
            vDSP_fft_zrip(m_fftSetup, &split, 1, kAudioFFTLog2, FFT_FORWARD);
            fillDest64FromSplitFFT(split, dest64);
            return true;
        }
    }

  private:
    __strong AVAudioFile* m_file = nil;
    __strong AVAudioFormat* m_format = nil;
    double m_sampleRate = 44100.0;
    AVAudioFramePosition m_length = 0;
    AVAudioChannelCount m_channels = 1;
    FFTSetup m_fftSetup = nullptr;
    bool m_ok = false;
};

static VDSPSoundSpectrumAnalyzer* analyzerForSound(WallpaperEngine::Assets::AssetLocator& assets,
                                                   const std::string& soundFile) {
    static std::mutex s_audioAnalyzerMutex;
    static std::unordered_map<std::string, std::unique_ptr<VDSPSoundSpectrumAnalyzer>> s_audioAnalyzers;

    std::filesystem::path physical;
    try {
        physical = assets.physicalPath(soundFile);
    } catch (...) {
        return nullptr;
    }

    const std::string key = physical.string();
    std::lock_guard<std::mutex> lock(s_audioAnalyzerMutex);
    auto it = s_audioAnalyzers.find(key);
    if (it == s_audioAnalyzers.end()) {
        auto analyzer = std::make_unique<VDSPSoundSpectrumAnalyzer>(key);
        it = s_audioAnalyzers.emplace(key, std::move(analyzer)).first;
    }
    return it->second && it->second->ok() ? it->second.get() : nullptr;
}

static void updateAudioReactiveScales(SceneRuntime& scene, float dtSeconds) {
    if (!envFlag("SCENE_AUDIO_SCALE", true)) return;
    auto eval = [&](AudioReactiveScaleConfig& cfg) -> glm::vec3 {
        const int frequency = std::clamp(cfg.frequency, 0, 15);
        const float sample = scene.audio.spectrum16[(size_t)frequency];
        const float audioDelta = sample - cfg.smoothValue;
        cfg.smoothValue += audioDelta * std::min(1.0f, dtSeconds * cfg.smoothing);
        cfg.smoothValue = std::clamp(cfg.smoothValue, 0.0f, 1.0f);
        const float factor = cfg.smoothValue * (cfg.maxValue - cfg.minValue) + cfg.minValue;
        const float scalar = cfg.baseScale.x * factor;
        return glm::vec3(scalar, scalar, scalar);
    };

    // Sample one band from whichever spectrum mip the script asked for.
    auto sampleBand = [&](const AudioReactiveAnglesZ& cfg) -> float {
        const int res = cfg.frequencyResolution;
        const int band = std::clamp(cfg.frequency, 0, res - 1);
        switch (res) {
            case 64: return scene.audio.spectrum64[(size_t)band];
            case 32: return scene.audio.spectrum32[(size_t)band];
            case 16:
            default: return scene.audio.spectrum16[(size_t)band];
        }
    };

    auto evalAnglesZ = [&](AudioReactiveAnglesZ& cfg) -> float {
        const float sample = sampleBand(cfg);
        const float audioDelta = sample - cfg.smoothValue;
        // Match mumu/WE-preset script:
        //   smoothValue += audioDelta * frametime * smoothingRate
        // (no extra std::min(1, …) clamp — the script doesn't have one and
        // it would suppress fast attacks at low frame rates).
        cfg.smoothValue += audioDelta * dtSeconds * cfg.smoothing;
        cfg.smoothValue = std::clamp(cfg.smoothValue, cfg.smoothMin, cfg.smoothMax);
        return cfg.baseAngleZ + cfg.multiplier * cfg.smoothValue;
    };

    for (auto& [id, node] : scene.nodeTransforms) {
        (void)id;
        if (node.audioScale) {
            node.scale = eval(*node.audioScale);
        }
    }
    auto evalScalar = [&](AudioReactiveScalar& cfg) -> float {
        const int res = cfg.frequencyResolution;
        const int band = std::clamp(cfg.frequency, 0, res - 1);
        float sample = 0.0f;
        switch (res) {
            case 64: sample = scene.audio.spectrum64[(size_t)band]; break;
            case 32: sample = scene.audio.spectrum32[(size_t)band]; break;
            case 16:
            default: sample = scene.audio.spectrum16[(size_t)band]; break;
        }
        const float delta = sample - cfg.smoothValue;
        cfg.smoothValue += delta * dtSeconds * cfg.smoothing;
        cfg.smoothValue = std::clamp(cfg.smoothValue, cfg.smoothMin, cfg.smoothMax);
        return cfg.multiplier * cfg.smoothValue;
    };

    for (auto& obj : scene.objects) {
        if (obj.audioScale && obj.scale && obj.scale->value) {
            obj.scale->value->update(eval(*obj.audioScale));
        }
        if (obj.audioAnglesZ && obj.angles && obj.angles->value) {
            glm::vec3 a = obj.angles->value->getVec3();
            a.z = evalAnglesZ(*obj.audioAnglesZ);
            obj.angles->value->update(a);
        }
        if (envFlag("SCENE_AUDIO_CONST", true))
        for (auto& binding : obj.audioConstantBindings) {
            if (binding.passIndex < 0 || binding.passIndex >= (int)obj.effectPasses.size()) continue;
            auto& constants = obj.effectPasses[(size_t)binding.passIndex].overrideConstants;
            auto cit = constants.find(binding.constantName);
            if (cit == constants.end()) {
                // Material-pass entries don't always carry the override; some
                // scenes set the script value on the base `constants` map.
                auto& baseConstants = obj.effectPasses[(size_t)binding.passIndex].constants;
                cit = baseConstants.find(binding.constantName);
                if (cit == baseConstants.end()) continue;
            }
            if (!cit->second || !cit->second->value) continue;
            const float scalar = evalScalar(binding.cfg);
            cit->second->value->update(scalar);
        }
    }
}

static void updateSceneAudio(SceneRuntime& scene,
                             WallpaperEngine::Assets::AssetLocator& assets,
                             float timeSeconds,
                             float dtSeconds) {
    std::array<float, 64> dest64{};

    if (!envFlag("SCENE_AUDIO_DISABLE", false)) {
        bool haveInput = false;

        if (auto fixedLevel = envFloatValue("SCENE_AUDIO_LEVEL")) {
            const float level = std::clamp(*fixedLevel, 0.0f, 1.0f);
            for (int i = 0; i < 64; ++i) {
                const float norm = (float)i / 63.0f;
                dest64[(size_t)i] = std::clamp(level * std::pow(1.0f - norm * 0.65f, 1.25f), 0.0f, 1.0f);
            }
            haveInput = true;
        }

        if (!haveInput && scene.audio.enabled && liveSystemAudioSpectrum(dest64)) {
            haveInput = true;
        }

        if (!haveInput && scene.audio.enabled) {
            // Scenes often attach multiple `sound:[]` objects: click-played
            // voice clips (silent until clicked) AND a continuously playing
            // BGM track.  This is only a fallback for headless tests or
            // systems where live capture is unavailable: real Wallpaper Engine
            // audio scripts follow the currently playing output stream, not a
            // scene-file clock guessed from renderer time.  We can't see the
            // WE editor "Start silent" /
            // "Loop" flags from scene.json reliably, but the BGM is almost
            // always far longer than the voice clips (mumu: BGM is 3.4MB /
            // ~3min, voice clips are 18-58KB / ~3-10s).  Pick the longest
            // file as the spectrum source.  Env override
            // `SCENE_AUDIO_SOURCE_HINT=<substring>` skips the duration
            // sort and picks the first file whose path contains the
            // substring (case-sensitive), to break ties or force a
            // specific clip during debugging.
            const char* hint = std::getenv("SCENE_AUDIO_SOURCE_HINT");
            VDSPSoundSpectrumAnalyzer* chosen = nullptr;
            double chosenDuration = -1.0;
            for (const auto& soundFile : scene.audio.soundFiles) {
                VDSPSoundSpectrumAnalyzer* analyzer = analyzerForSound(assets, soundFile);
                if (!analyzer) continue;
                if (hint && hint[0] && soundFile.find(hint) != std::string::npos) {
                    chosen = analyzer;
                    chosenDuration = analyzer->durationSeconds();
                    break;
                }
                const double dur = analyzer->durationSeconds();
                if (dur > chosenDuration) {
                    chosen = analyzer;
                    chosenDuration = dur;
                }
            }
            if (chosen) {
                if (const char* dbg = std::getenv("SCENE_AUDIO_DEBUG"); dbg && dbg[0] == '1') {
                    static bool sLogged = false;
                    if (!sLogged) {
                        sLog.out("[Audio/vDSP] picked source duration=", chosenDuration, "s");
                        sLogged = true;
                    }
                }
                if (chosen->spectrumAt(timeSeconds, dest64)) {
                    haveInput = true;
                }
            }
        }

        if (!haveInput && scene.audio.enabled && envFlag("SCENE_AUDIO_SYNTH", false)) {
            const float gain = envFloatValue("SCENE_AUDIO_GAIN").value_or(1.0f);
            for (int i = 0; i < 64; ++i) {
                const float norm = (float)i / 63.0f;
                const float bass = 0.5f + 0.5f * std::sin(timeSeconds * 3.4f + norm * 2.1f);
                const float treble = 0.5f + 0.5f * std::sin(timeSeconds * 9.7f + norm * 17.0f);
                const float falloff = std::pow(std::max(0.0f, 1.0f - norm), 1.35f);
                dest64[(size_t)i] = std::clamp(gain * (0.55f * bass * falloff + 0.16f * treble * (1.0f - falloff)), 0.0f, 1.0f);
            }
            haveInput = true;
        }
    }

    fillSpectrumMips(scene, dest64, dtSeconds);
    if (scene.audio.enabled) {
        updateAudioReactiveScales(scene, dtSeconds);
    }
}

template <typename Animation>
static bool hasAuthoredKeyframeEvents(const Animation& animation) {
    return !animation.x.events.empty() ||
           !animation.y.events.empty() ||
           !animation.z.events.empty();
}

template <typename Animation>
static bool hasStartPausedTrack(const Animation& animation) {
    return animation.x.startPaused ||
           animation.y.startPaused ||
           animation.z.startPaused;
}

static double keyframeTrackLength(const KeyframeTrack1D& track) {
    return track.keys.empty() ? 0.0 : static_cast<double>(track.length);
}

static double keyframeAnimationLength(const KeyframeTrack1D& track) {
    return keyframeTrackLength(track);
}

template <typename Animation>
static double keyframeAnimationLength(const Animation& animation) {
    return std::max({keyframeTrackLength(animation.x),
                     keyframeTrackLength(animation.y),
                     keyframeTrackLength(animation.z)});
}

template <typename Fn>
static void forEachKeyframeAnimationName(const KeyframeTrack1D& track, Fn&& fn) {
    if (!track.animationName.empty()) fn(track.animationName);
}

template <typename Animation, typename Fn>
static void forEachKeyframeAnimationName(const Animation& animation, Fn&& fn) {
    const std::array<const std::string*, 3> names{{&animation.x.animationName,
                                                   &animation.y.animationName,
                                                   &animation.z.animationName}};
    for (size_t i = 0; i < names.size(); ++i) {
        const std::string& name = *names[i];
        if (name.empty()) continue;
        bool duplicate = false;
        for (size_t j = 0; j < i; ++j) {
            if (*names[j] == name) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) fn(name);
    }
}

static std::optional<float> scriptFrameForAnyAxis(
    const SceneObject::OriginKeyframeAnimation& animation,
    const ScriptAnimationEventState& scriptAnimationEvents) {
    if (const auto frame = resolveScriptAnimationFrame(animation.x, scriptAnimationEvents)) return frame;
    if (const auto frame = resolveScriptAnimationFrame(animation.y, scriptAnimationEvents)) return frame;
    if (const auto frame = resolveScriptAnimationFrame(animation.z, scriptAnimationEvents)) return frame;
    return std::nullopt;
}

static std::optional<float> scriptFrameForAnyAxis(
    const SceneObject::ScaleKeyframeAnimation& animation,
    const ScriptAnimationEventState& scriptAnimationEvents) {
    if (const auto frame = resolveScriptAnimationFrame(animation.x, scriptAnimationEvents)) return frame;
    if (const auto frame = resolveScriptAnimationFrame(animation.y, scriptAnimationEvents)) return frame;
    if (const auto frame = resolveScriptAnimationFrame(animation.z, scriptAnimationEvents)) return frame;
    return std::nullopt;
}

static float sampleTrackWithOptionalScriptFrame(const KeyframeTrack1D& track,
                                               float timeSeconds,
                                               const ScriptAnimationEventState* scriptAnimationEvents) {
    if (scriptAnimationEvents) {
        if (const auto frame = resolveScriptAnimationFrame(track, *scriptAnimationEvents)) {
            return sampleKeyframeTrackAtFrame(track, *frame);
        }
    }
    return sampleKeyframeTrack1D(track, timeSeconds);
}

static glm::vec3 evalAnimatedOriginWithScriptEvents(
    const SceneObject::OriginKeyframeAnimation& a,
    float timeSeconds,
    const ScriptAnimationEventState* scriptAnimationEvents) {
    glm::vec3 r = a.base;
    if (!a.x.keys.empty()) {
        const float s = sampleTrackWithOptionalScriptFrame(a.x, timeSeconds, scriptAnimationEvents);
        r.x = a.relative ? a.base.x + s : s;
    }
    if (!a.y.keys.empty()) {
        const float s = sampleTrackWithOptionalScriptFrame(a.y, timeSeconds, scriptAnimationEvents);
        r.y = a.relative ? a.base.y + s : s;
    }
    if (!a.z.keys.empty()) {
        const float s = sampleTrackWithOptionalScriptFrame(a.z, timeSeconds, scriptAnimationEvents);
        r.z = a.relative ? a.base.z + s : s;
    }
    return r;
}

static glm::vec3 evalAnimatedScaleWithScriptEvents(
    const SceneObject::ScaleKeyframeAnimation& a,
    float timeSeconds,
    const ScriptAnimationEventState* scriptAnimationEvents) {
    glm::vec3 r = a.base;
    if (!a.x.keys.empty()) {
        const float s = sampleTrackWithOptionalScriptFrame(a.x, timeSeconds, scriptAnimationEvents);
        r.x = a.relative ? a.base.x + s : s;
    }
    if (!a.y.keys.empty()) {
        const float s = sampleTrackWithOptionalScriptFrame(a.y, timeSeconds, scriptAnimationEvents);
        r.y = a.relative ? a.base.y + s : s;
    }
    if (!a.z.keys.empty()) {
        const float s = sampleTrackWithOptionalScriptFrame(a.z, timeSeconds, scriptAnimationEvents);
        r.z = a.relative ? a.base.z + s : s;
    }
    return r;
}

// Apply origin (position) keyframe animation each frame: sample the c0/c1/c2 tracks
// at the current scene time and write base+offset back into obj.origin->value, so the
// per-frame evaluateScene + TransformResolver read the animated position.  WE's exported
// scenes drive scrolling objects this way (e.g. over_seas' 4 "Train D/G" sprites whose
// base origin sits off-screen and animate across the visible area).  No-op for objects
// without an originAnimation, so unaffected scenes stay byte-identical.
static void updateOriginAnimations(SceneRuntime& scene,
                                   float timeSeconds,
                                   const ScriptAnimationEventState* scriptAnimationEvents) {
    for (auto& [id, node] : scene.nodeTransforms) {
        (void)id;
        if (!node.originAnimation.has_value()) continue;
        if (hasAuthoredKeyframeEvents(*node.originAnimation)) {
            if (scriptAnimationEvents &&
                scriptFrameForAnyAxis(*node.originAnimation, *scriptAnimationEvents).has_value()) {
                node.origin = evalAnimatedOriginWithScriptEvents(*node.originAnimation,
                                                                 timeSeconds,
                                                                 scriptAnimationEvents);
            } else if (hasStartPausedTrack(*node.originAnimation)) {
                node.origin = evalAnimatedOriginWithScriptEvents(*node.originAnimation,
                                                                 timeSeconds,
                                                                 nullptr);
            }
            // Pure transform nodes with named animation events are owned by
            // WE's script scheduler (CAniClass/AnimationTaskList).  Sampling
            // them by global time creates invalid intermediate component states.
            // However, startpaused tracks still define the scheduler's initial
            // pose before any event fires; keep that frame instead of the raw
            // exported value so component children do not split from their
            // hidden/initial background state.
            continue;
        }
        node.origin = evalAnimatedOriginWithScriptEvents(*node.originAnimation, timeSeconds, scriptAnimationEvents);
    }
    for (auto& obj : scene.objects) {
        if (!obj.originAnimation.has_value() || !obj.origin || !obj.origin->value) continue;
        const glm::vec3 sampled = evalAnimatedOriginWithScriptEvents(*obj.originAnimation,
                                                                     timeSeconds,
                                                                     scriptAnimationEvents);
        obj.origin->value->update(sampled);
        if (std::getenv("SCENE_ORIGIN_ANIM_TRACE") && obj.name.find("封面") != std::string::npos) {
            sLog.out("[OriginAnimTrace] t=", timeSeconds, " obj=", obj.id, " '", obj.name,
                     "' nativeSampled=(", sampled.x, ",", sampled.y, ",", sampled.z, ")");
        }
    }
}

static void updateScaleAnimations(SceneRuntime& scene,
                                  float timeSeconds,
                                  const ScriptAnimationEventState* scriptAnimationEvents) {
    for (auto& [id, node] : scene.nodeTransforms) {
        (void)id;
        if (!node.scaleAnimation.has_value()) continue;
        if (hasAuthoredKeyframeEvents(*node.scaleAnimation)) {
            if (scriptAnimationEvents &&
                scriptFrameForAnyAxis(*node.scaleAnimation, *scriptAnimationEvents).has_value()) {
                node.scale = evalAnimatedScaleWithScriptEvents(*node.scaleAnimation,
                                                               timeSeconds,
                                                               scriptAnimationEvents);
            } else if (hasStartPausedTrack(*node.scaleAnimation)) {
                node.scale = evalAnimatedScaleWithScriptEvents(*node.scaleAnimation,
                                                               timeSeconds,
                                                               nullptr);
            }
            // See origin path above: event-authored transform nodes need
            // script-event playheads, not scene-time sampling.
            continue;
        }
        if (node.audioScale) continue;
        node.scale = evalAnimatedScaleWithScriptEvents(*node.scaleAnimation, timeSeconds, scriptAnimationEvents);
    }
    for (auto& obj : scene.objects) {
        if (!obj.scaleAnimation.has_value() || !obj.scale || !obj.scale->value) continue;
        if (obj.audioScale) continue;
        obj.scale->value->update(evalAnimatedScaleWithScriptEvents(*obj.scaleAnimation,
                                                                   timeSeconds,
                                                                   scriptAnimationEvents));
    }
}

SceneRenderer::SceneRenderer(id<MTLDevice> device, Metal::RenderTargetPool& rts, Metal::MetalPipelineCache& pso, Assets::TextureLoader& textures)
    : m_device(device), m_rts(rts), m_pso(pso), m_textures(textures), m_we(nullptr), m_fullscreenVB(nil), m_sampler(nil), m_samplerClamp(nil), m_samplerBloom(nil), m_samplerRepeat(nil), m_samplerParticle(nil), m_depthNoWrite(nil) {

    m_rendererInstanceId =
        s_nextRendererInstanceId.fetch_add(1, std::memory_order_relaxed);

    sLog.out("[MARKER] COPILOT_SCENERENDERER_MARKER");

    {
        const char* rawDbg = ::getenv("SCENE_PARTICLE_DEBUG");
        const char* rawBurst = ::getenv("SCENE_PARTICLE_FORCE_BURST");
        if (rawDbg || rawBurst) {
            sLog.out("[Particle] SceneRenderer ctor rawDebug=", rawDbg ? rawDbg : "(null)",
                     " rawBurst=", rawBurst ? rawBurst : "(null)");
        }
    }
    {
        const char* slotDebug = ::getenv("SCENE_WE_SLOT_DEBUG");
        if (slotDebug) {
            sLog.out("[WE] env SCENE_WE_SLOT_DEBUG=", slotDebug);
        }
    }
    {
        const char* dpProbe = ::getenv("SCENE_PROOF_DEPTHPARALLAX");
        if (dpProbe) {
            sLog.out("[WE] env SCENE_PROOF_DEPTHPARALLAX=", dpProbe);
        }
    }

    // Fullscreen quad for WE-compiled shaders (a_Position/a_TexCoord attributes).
    // Keep UVs in Metal's top-left texture space; OpenGL-style texture sampling
    // compatibility is handled in WEEffectPipelineCache::shaderHeader().
    struct V { float px, py, pz; float u, v; };
    const V verts[6] = {
        {-1.f, -1.f, 0.f, 0.f, 1.f},
        { 1.f, -1.f, 0.f, 1.f, 1.f},
        {-1.f,  1.f, 0.f, 0.f, 0.f},
        { 1.f, -1.f, 0.f, 1.f, 1.f},
        { 1.f,  1.f, 0.f, 1.f, 0.f},
        {-1.f,  1.f, 0.f, 0.f, 0.f},
    };
    m_fullscreenVB = [m_device newBufferWithBytes:verts length:sizeof(verts) options:MTLResourceStorageModeShared];

    // Uniform/vertex ring buffer for large (>4KB inline limit) UBO and skin
    // vertex data.  4 MB per slot × 2 in-flight = 8 MB total.  Slot rotation
    // gated by m_inflightSemaphore + commandBuffer.addCompletedHandler.
    m_uniformRing = std::make_unique<Metal::UniformRing>(m_device, 4u * 1024u * 1024u, kInflightFrames);
    m_inflightSemaphore = dispatch_semaphore_create(kInflightFrames);

    const bool enableWE = []() {
        const char* s = ::getenv("SCENE_USE_OUTPUT_WE_SHADERS");
        if (!s) return true; // default ON in our macOS-only tool
        return s[0] == '1' && s[1] == '\0';
    }();
    if (enableWE) {
        // Each SceneRenderer owns its own WEEffectPipelineCache so that
        // destroying a renderer fully releases all compiled pipelines and
        // shader sources from the old wallpaper — no cross-renderer
        // accumulation via the former device-keyed singleton.
        m_we = std::make_shared<Metal::WEEffectPipelineCache>(m_device);
        if (cacheDebugEnabled() && m_we) {
            sLog.out("[CacheDebug] SceneRenderer ctor ownedWE pipelines=", m_we->pipelineCount());
        }
    }

    MTLSamplerDescriptor* sampDesc = [[MTLSamplerDescriptor alloc] init];
    sampDesc.minFilter = MTLSamplerMinMagFilterLinear;
    sampDesc.magFilter = MTLSamplerMinMagFilterLinear;
    sampDesc.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sampDesc.tAddressMode = MTLSamplerAddressModeClampToEdge;
    m_samplerClamp = [m_device newSamplerStateWithDescriptor:sampDesc];

    MTLSamplerDescriptor* sampBloom = [[MTLSamplerDescriptor alloc] init];
    sampBloom.minFilter = MTLSamplerMinMagFilterLinear;
    sampBloom.magFilter = MTLSamplerMinMagFilterLinear;
    sampBloom.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sampBloom.tAddressMode = MTLSamplerAddressModeClampToEdge;
    m_samplerBloom = [m_device newSamplerStateWithDescriptor:sampBloom];

    MTLSamplerDescriptor* sampText = [[MTLSamplerDescriptor alloc] init];
    sampText.minFilter = MTLSamplerMinMagFilterLinear;
    sampText.magFilter = MTLSamplerMinMagFilterLinear;
    sampText.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sampText.tAddressMode = MTLSamplerAddressModeClampToEdge;
    m_samplerText = [m_device newSamplerStateWithDescriptor:sampText];

    // Particle-only sampler: also linear on MINIFICATION.  Rope ribbons emit
    // sub-quads at ~1 screen pixel per sub-quad while sampling a brush V
    // slice spanning multiple texels — the default Nearest minFilter
    // point-samples ONE brush texel per fragment, so high-frequency alpha
    // noise in the brush (transparent/opaque alternations every few rows)
    // shows up as alternating visible/invisible sub-quads (the "材质不
    // 连续" pattern in long_island vapor).  Linear minification averages
    // 2x2 texels per fragment → smooths the noise → continuous ribbon.
    //
    // Scoped to particles so non-particle textures keep their original
    // minification behavior (preserves chill_ocean md5 baseline + avoids
    // changing image / effect rendering).
    MTLSamplerDescriptor* sampParticle = [[MTLSamplerDescriptor alloc] init];
    sampParticle.minFilter = MTLSamplerMinMagFilterLinear;
    sampParticle.magFilter = MTLSamplerMinMagFilterLinear;
    // Trilinear mip filtering: when the ribbon minifies the brush
    // (sub-quad covers many texels per fragment), the sampler picks a
    // downsampled mip level so 1 fragment averages MANY brush texels
    // instead of 4.  Without this, an 11x cross-ribbon minification
    // (350-px brush onto 30-px ribbon) only averages 2x2 texels = 80%
    // of brush texels missed → U-direction aliasing → inter-particle
    // gaps in long_island vapor.  TextureLoader only generates mip
    // chains for "particle/" prefix — other textures don't have mips
    // so this filter is a no-op for them.
    sampParticle.mipFilter = MTLSamplerMipFilterLinear;
    sampParticle.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sampParticle.tAddressMode = MTLSamplerAddressModeClampToEdge;
    m_samplerParticle = [m_device newSamplerStateWithDescriptor:sampParticle];

    MTLSamplerDescriptor* sampRepeat = [[MTLSamplerDescriptor alloc] init];
    sampRepeat.minFilter = MTLSamplerMinMagFilterLinear;
    sampRepeat.magFilter = MTLSamplerMinMagFilterLinear;
    sampRepeat.sAddressMode = MTLSamplerAddressModeRepeat;
    sampRepeat.tAddressMode = MTLSamplerAddressModeRepeat;
    m_samplerRepeat = [m_device newSamplerStateWithDescriptor:sampRepeat];

    // Direct 3-D models commonly view large authored textures at steep,
    // continuously changing angles. Preserve their TEX mip chains with
    // trilinear minification, and keep anisotropy independently tunable so
    // image/effect quads retain their established sampling contract.
    const NSUInteger modelAnisotropy = []() -> NSUInteger {
        const char* raw = ::getenv("SCENE_MODEL_ANISOTROPY");
        if (!raw || !raw[0]) return 1u;
        return (NSUInteger)std::clamp(std::atoi(raw), 1, 16);
    }();
    auto makeModelSampler = [&](MTLSamplerAddressMode addressMode) {
        MTLSamplerDescriptor* descriptor = [[MTLSamplerDescriptor alloc] init];
        descriptor.minFilter = MTLSamplerMinMagFilterLinear;
        descriptor.magFilter = MTLSamplerMinMagFilterLinear;
        descriptor.mipFilter = MTLSamplerMipFilterLinear;
        descriptor.maxAnisotropy = modelAnisotropy;
        descriptor.sAddressMode = addressMode;
        descriptor.tAddressMode = addressMode;
        return [m_device newSamplerStateWithDescriptor:descriptor];
    };
    m_samplerModelClamp = makeModelSampler(MTLSamplerAddressModeClampToEdge);
    m_samplerModelRepeat = makeModelSampler(MTLSamplerAddressModeRepeat);

    m_sampler = m_samplerClamp;

    MTLDepthStencilDescriptor* depthDesc = [[MTLDepthStencilDescriptor alloc] init];
    depthDesc.depthWriteEnabled = NO;
    depthDesc.depthCompareFunction = MTLCompareFunctionAlways;
    m_depthNoWrite = [m_device newDepthStencilStateWithDescriptor:depthDesc];
}

SceneRenderer::~SceneRenderer() {
    @autoreleasepool {
        // Drain any in-flight frames before tearing down the uniform ring.
        // Borrow every permit so pending command-buffer completion handlers
        // must have returned their slots, then restore the permits before
        // releasing the dispatch semaphore. libdispatch traps if a semaphore
        // is deallocated with current value below its original value.
        if (m_inflightSemaphore) {
            for (int i = 0; i < kInflightFrames; ++i) {
                dispatch_semaphore_wait(m_inflightSemaphore, DISPATCH_TIME_FOREVER);
            }
            for (int i = 0; i < kInflightFrames; ++i) {
                dispatch_semaphore_signal(m_inflightSemaphore);
            }
        }
        m_uniformRing.reset();
        m_inflightSemaphore = nil;

        // Clear file-scope static caches that accumulate shader data across wallpapers.
        clearStaticCaches();

        // Clear WE pipeline cache (compiled MTLLibrary + MTLRenderPipelineState
        // objects from the old wallpaper).
        if (m_we) {
            m_we->clearCaches();
            m_we.reset();
        }

        // Release particle instance buffers.
        m_particleSystems.clear();
        m_textTextureCache.clear();
        m_imageLayerRtNames.clear();
        m_shaderMotionLocalTextures.clear();
        m_puppetSkinVertexCache.clear();
        m_modelMeshCache.clear();
        m_directionalShadow.reset();
        m_modelDepthTexture = nil;
        m_modelDepthWidth = 0;
        m_modelDepthHeight = 0;
        m_modelDepthSampleCount = 1;
        m_modelDepthClearedFrame = UINT64_MAX;
        m_composeFboCache.clear();
        m_materialPrepassCache.clear();
        m_sceneGraphCache.graph.reset();

        // Release Metal state objects.
        m_dsCache.clear();
        m_samplerSlotCache.clear();
        m_fullscreenVB = nil;
        m_sampler = nil;
        m_samplerClamp = nil;
        m_samplerBloom = nil;
        m_samplerRepeat = nil;
        m_samplerParticle = nil;
        m_depthNoWrite = nil;
        m_device = nil;
    }
}

const SceneGraph& SceneRenderer::sceneGraphForFrame(const SceneRuntime& scene) {
    const SceneObject* objectsData = scene.objects.empty() ? nullptr : scene.objects.data();
    const SceneModelObject* modelsData = scene.models.empty() ? nullptr : scene.models.data();
    const SceneParticleObject* particlesData = scene.particles.empty() ? nullptr : scene.particles.data();
    const SceneLight* lightsData = scene.lights.empty() ? nullptr : scene.lights.data();

    const bool cacheValid =
        m_sceneGraphCache.graph &&
        m_sceneGraphCache.scene == &scene &&
        m_sceneGraphCache.objectsData == objectsData &&
        m_sceneGraphCache.objectsSize == scene.objects.size() &&
        m_sceneGraphCache.modelsData == modelsData &&
        m_sceneGraphCache.modelsSize == scene.models.size() &&
        m_sceneGraphCache.particlesData == particlesData &&
        m_sceneGraphCache.particlesSize == scene.particles.size() &&
        m_sceneGraphCache.lightsData == lightsData &&
        m_sceneGraphCache.lightsSize == scene.lights.size() &&
        m_sceneGraphCache.nodeTransformSize == scene.nodeTransforms.size();
    if (!cacheValid) {
        m_sceneGraphCache.graph = std::make_unique<SceneGraph>(buildSceneGraph(scene));
        m_sceneGraphCache.scene = &scene;
        m_sceneGraphCache.objectsData = objectsData;
        m_sceneGraphCache.objectsSize = scene.objects.size();
        m_sceneGraphCache.modelsData = modelsData;
        m_sceneGraphCache.modelsSize = scene.models.size();
        m_sceneGraphCache.particlesData = particlesData;
        m_sceneGraphCache.particlesSize = scene.particles.size();
        m_sceneGraphCache.lightsData = lightsData;
        m_sceneGraphCache.lightsSize = scene.lights.size();
        m_sceneGraphCache.nodeTransformSize = scene.nodeTransforms.size();
    }
    return *m_sceneGraphCache.graph;
}

SceneRenderer::PreparedRenderPlanCache&
SceneRenderer::preparedRenderPlanForFrame(const SceneRuntime& scene) {
    static const bool kPreparedRenderPlan =
        envFlag("SCENE_PREPARED_RENDER_PLAN", true);
    const SceneObject* objectsData = scene.objects.empty() ? nullptr : scene.objects.data();
    const SceneModelObject* modelsData = scene.models.empty() ? nullptr : scene.models.data();
    const bool cacheValid = kPreparedRenderPlan &&
        m_preparedRenderPlan.valid &&
        m_preparedRenderPlan.scene == &scene &&
        m_preparedRenderPlan.objectsData == objectsData &&
        m_preparedRenderPlan.objectsSize == scene.objects.size() &&
        m_preparedRenderPlan.modelsData == modelsData &&
        m_preparedRenderPlan.modelsSize == scene.models.size();
    if (cacheValid) return m_preparedRenderPlan;

    auto& plan = m_preparedRenderPlan;
    plan.scene = &scene;
    plan.objectsData = objectsData;
    plan.objectsSize = scene.objects.size();
    plan.modelsData = modelsData;
    plan.modelsSize = scene.models.size();
    plan.dynamicFactsValid = false;
    plan.objectDynamicFacts.clear();
    plan.objectIndexById.clear();
    plan.objectIndexById.reserve(scene.objects.size());
    for (size_t i = 0; i < scene.objects.size(); ++i) {
        plan.objectIndexById.emplace(scene.objects[i].id, i);
    }

    plan.renderOrder.clear();
    plan.renderOrder.reserve(scene.objects.size());
    std::unordered_set<int> renderedIds;
    renderedIds.reserve(scene.objects.size());
    std::function<void(const SceneObject&)> addToRenderOrder;
    addToRenderOrder = [&](const SceneObject& obj) {
        for (const int dependencyId : obj.dependencies) {
            if (dependencyId == obj.id) continue;
            if (auto it = plan.objectIndexById.find(dependencyId);
                it != plan.objectIndexById.end()) {
                addToRenderOrder(scene.objects[it->second]);
            }
        }
        if (renderedIds.insert(obj.id).second) {
            plan.renderOrder.push_back(&obj);
        }
    };
    for (const auto& obj : scene.objects) addToRenderOrder(obj);

    static constexpr std::string_view kLayerCompositePrefix =
        "_rt_imageLayerComposite_";
    auto sourceObjectId = [](const std::string& name) -> std::optional<int> {
        if (name.size() <= kLayerCompositePrefix.size() ||
            name.compare(0, kLayerCompositePrefix.size(), kLayerCompositePrefix) != 0) {
            return std::nullopt;
        }
        const char* begin = name.data() + kLayerCompositePrefix.size();
        const char* end = std::find(begin, name.data() + name.size(), '_');
        if (end == name.data() + name.size() || end == begin) return std::nullopt;
        int objectId = -1;
        const auto parsed = std::from_chars(begin, end, objectId);
        if (parsed.ec != std::errc{} || parsed.ptr != end || objectId < 0) {
            return std::nullopt;
        }
        return objectId;
    };
    auto scanPasses = [&](const std::vector<ScenePass>& passes,
                          auto&& appendObjectId) {
        for (const auto& pass : passes) {
            for (const auto& binding : pass.textures) {
                if (auto objectId = sourceObjectId(binding.name)) appendObjectId(*objectId);
            }
            for (const auto& [slot, name] : pass.binds) {
                (void)slot;
                if (auto objectId = sourceObjectId(name)) appendObjectId(*objectId);
            }
        }
    };

    plan.imageLayerCompositeSourceIds.clear();
    for (const auto& obj : scene.objects) {
        auto append = [&](int objectId) {
            plan.imageLayerCompositeSourceIds.insert(objectId);
        };
        scanPasses(obj.materialPasses, append);
        scanPasses(obj.effectPasses, append);
    }

    plan.modelLayerCompositeSourceIds.clear();
    plan.modelLayerCompositeSourceIds.resize(scene.models.size());
    for (size_t i = 0; i < scene.models.size(); ++i) {
        std::unordered_set<int> uniqueIds;
        scanPasses(scene.models[i].materialPasses,
                   [&](int objectId) { uniqueIds.insert(objectId); });
        auto& ids = plan.modelLayerCompositeSourceIds[i];
        ids.assign(uniqueIds.begin(), uniqueIds.end());
        std::sort(ids.begin(), ids.end());
    }

    plan.valid = true;
    return plan;
}

const SceneRenderer::PreparedObjectFacts*
SceneRenderer::preparedObjectFactsFor(const SceneObject& obj) const {
    const auto it = m_preparedRenderPlan.objectIndexById.find(obj.id);
    if (it == m_preparedRenderPlan.objectIndexById.end() ||
        it->second >= m_preparedRenderPlan.objectDynamicFacts.size()) {
        return nullptr;
    }
    return &m_preparedRenderPlan.objectDynamicFacts[it->second];
}

void SceneRenderer::flushPipelineArchive() {
    if (m_we) {
        m_we->flushBinaryArchive();
    }
}

void SceneRenderer::setGodraysSamplePairingEnabled(bool enabled) {
    if (m_we) {
        m_we->setGodraysSamplePairingEnabled(enabled);
    }
}

void SceneRenderer::setShaderMotionInjectionEnabled(bool enabled) {
    if (m_we) {
        m_we->setShaderMotionInjectionEnabled(enabled);
    }
}

void SceneRenderer::setVideoPlaybackPaused(bool paused) {
    m_videoPlaybackPausedOverride = paused;
    m_textures.setGlobalPaused(paused);
}

void SceneRenderer::beginCommandBuffer(id<MTLCommandBuffer> cmd) {
    if (!m_uniformRing || !m_inflightSemaphore || cmd == nil) return;
    static const bool serializeEffectGpuProfile = []() {
        const char* s = ::getenv("SCENE_EFFECT_GPU_PROFILE");
        return s && s[0] && !(s[0] == '0' && s[1] == '\0');
    }();
    if (serializeEffectGpuProfile) {
        // Per-pass timestamp spans are only useful as work estimates when a
        // neighboring in-flight frame cannot overlap the sampled fragment
        // stage. Drain the normal three-deep queue only for the explicit R8
        // profiling mode, then restore its semaphore count before reserving
        // this frame's usual slot below.
        for (int i = 0; i < kInflightFrames; ++i) {
            dispatch_semaphore_wait(m_inflightSemaphore, DISPATCH_TIME_FOREVER);
        }
        for (int i = 0; i < kInflightFrames; ++i) {
            dispatch_semaphore_signal(m_inflightSemaphore);
        }
    }
    dispatch_semaphore_wait(m_inflightSemaphore, DISPATCH_TIME_FOREVER);
    m_uniformRing->beginFrame();
    dispatch_semaphore_t sema = m_inflightSemaphore;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
        dispatch_semaphore_signal(sema);
    }];
}

// ─── Utility Ctx methods (operate on per-frame context) ──────────────────────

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
        const uint8_t blendMode = pending.blendOverride.has_value()
            ? *pending.blendOverride
            : (uint8_t)pass.blending;
        const uint8_t sampleCount =
            (uint8_t)std::max<NSUInteger>(1u, pending.dst.sampleCount);
        const bool preserveDestination = !ctx.fullKnownEmpty || drewAny;
        const bool destinationKnownEmpty = ctx.fullKnownEmpty && !drewAny;

        id<MTLTexture> motionDst = nil;
        id<MTLTexture> coverageDst = nil;
        const Metal::WEPipeline* motionPreflight = nullptr;
        bool useMotionOutput = false;
        bool useMotionCoverageOutput = false;
        if (composeDeferredMotionEnabled &&
            pending.dst.sampleCount == 1 &&
            pending.framebufferFetchTexSlot < 0) {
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

    id<MTLTexture> motionTarget = ctx.temporalMotionTexture;
    if (!ctx.shaderMotionOutputEnabled ||
        !ctx.cmd ||
        !motionTarget ||
        motionTarget.sampleCount != 1 ||
        motionTarget.pixelFormat != MTLPixelFormatRG16Float) {
        if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
            sLog.out("[WE-Motion] temporal_motion_batch_drop count=", (int)pending.size());
        }
        pending.clear();
        return;
    }

    id<MTLRenderPipelineState> pso =
        m_pso.pipeline(Metal::ShaderKind::MotionCopy,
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
    const bool clearTemporalMotionOnThisPass = ctx.temporalMotionTextureNeedsClear;
    rp.colorAttachments[0].loadAction =
        clearTemporalMotionOnThisPass ? MTLLoadActionClear : MTLLoadActionLoad;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    id<MTLRenderCommandEncoder> enc = [ctx.cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) {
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
        if (!item.localMotion) continue;
        id<MTLTexture> coverage = item.localCoverage ? item.localCoverage : item.localMotion;
        if (!coverage) continue;
        if (item.localMotion.sampleCount != 1 ||
            coverage.sampleCount != 1 ||
            item.localMotion.pixelFormat != MTLPixelFormatRG16Float ||
            coverage.width != item.localMotion.width ||
            coverage.height != item.localMotion.height) {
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
        [enc setFragmentTexture:coverage atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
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

std::array<id<MTLSamplerState>, 16> SceneRenderer::buildSamplerSlotsCtx(
    const std::array<std::string, 16>& names) {
    bool allEmpty = true;
    for (const std::string& name : names) {
        if (!name.empty()) {
            allEmpty = false;
            break;
        }
    }
    if (allEmpty) {
        std::array<id<MTLSamplerState>, 16> samplers;
        samplers.fill(m_samplerClamp);
        return samplers;
    }

    const uint64_t hash = samplerSlotNamesHash(names);
    if (auto it = m_samplerSlotCache.find(hash);
        it != m_samplerSlotCache.end() && it->second.names == names) {
        return it->second.samplers;
    }

    std::array<id<MTLSamplerState>, 16> samplers;
    for (int i = 0; i < 16; ++i) {
        const bool textRt =
            names[i].rfind("_text_", 0) == 0 ||
            names[i].rfind("_rt_textEffect", 0) == 0 ||
            names[i].rfind("_rt_localText", 0) == 0;
        if (textRt) {
            samplers[i] = m_samplerText ? m_samplerText : m_samplerClamp;
            continue;
        }
        bool clamp = true;
        if (!names[i].empty()) {
            if (auto c = m_textures.clampUVs(names[i])) clamp = *c;
        }
        samplers[i] = clamp ? m_samplerClamp : m_samplerRepeat;
    }

    static constexpr size_t kMaxSamplerSlotCacheEntries = 2048;
    if (m_samplerSlotCache.size() >= kMaxSamplerSlotCacheEntries) {
        m_samplerSlotCache.clear();
    }
    m_samplerSlotCache.insert_or_assign(hash, SamplerSlotCacheEntry{hash, names, samplers});
    return samplers;
}

id<MTLTexture> SceneRenderer::sampleableSceneTextureCtx(
    RenderFrameContext& ctx,
    id<MTLTexture> texture,
    const std::string& textureName) {
    if (!texture) return nil;
    if (texture.sampleCount <= 1) return texture;

    if (texture == ctx.fullPrimary || textureName == "_rt_FullFrameBuffer") {
        return m_rts.getResolveTexture("_rt_FullFrameBuffer");
    }
    if (texture == ctx.fullSecondary || textureName == "_rt_FullFrameBuffer_Copy") {
        return m_rts.getResolveTexture("_rt_FullFrameBuffer_Copy");
    }
    return nil;
}

// ─── Compose layer FBO (experimental, SCENE_COMPOSELAYER_FBO=1) ─────────────
//
// renderComposeGroupCtx renders all children of a compose layer into a
// dedicated offscreen RT (the compose "primary") using compose-local
// coordinates, then flushes that RT to the main scene framebuffer via
// flushComposeLayerToSceneCtx.  Guards keep the path limited to groups whose
// legacy ordering and blending semantics can be preserved.  Returns true when
// the FBO path was taken; false means the group was rejected and the caller
// should render each child via the legacy path.

bool SceneRenderer::renderComposeGroupCtx(
    RenderFrameContext& ctx,
    const SceneRuntime::ComposeGroup& group,
    bool cacheEligible,
    uint64_t cacheHash,
    std::vector<int>* renderedChildIds)
{
    Metal::OptionalSignpostScope sp(composeFboProfileEnabled() || Metal::signpostProfileEnabled(),
                                    "compose.group");
    if (renderedChildIds) {
        renderedChildIds->clear();
    }

    auto& scene = *ctx.scene;
    if (group.composeOwnerIndex < 0 || group.composeOwnerIndex >= (int)scene.objects.size()) {
        return false;
    }
    const SceneObject& composeOwner = scene.objects[group.composeOwnerIndex];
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
    auto rtNameIsLayerCompositeDependency = [](const std::string& name) {
        static constexpr std::string_view kPrefix = "_rt_imageLayerComposite_";
        return name.size() > kPrefix.size() &&
               std::string_view(name).substr(0, kPrefix.size()) == kPrefix;
    };
    auto passUsesLayerCompositeDependency = [&](const ScenePass& pass) {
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
    };
    auto passIsMaskLikeEffect = [&](const ScenePass& pass) {
        if (pass.type == PassType::Swap) return true;
        const bool maskShader =
            pass.shaderName.find("clipping_mask") != std::string::npos ||
            pass.shaderName.find("opacity") != std::string::npos;
        return maskShader;
    };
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
        return true;
    }
    if (childFilterActive) {
        cacheEligible = false;
    }
    auto markRenderedSubset = [&]() {
        if (renderedChildIds && partialChildFilter) {
            *renderedChildIds = fboChildIds;
        }
    };
    const std::vector<int>& boundsChildIds =
        (partialChildFilter && !envFlag("SCENE_COMPOSELAYER_FBO_CHILD_TIGHT_BOUNDS", false))
            ? group.childIds
            : fboChildIds;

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
    // Guard 6: no in-flight color-blend batch (those depend on scene FB
    // sampling which is broken inside a compose pass).
    if (!ctx.pendingColorBlendBatch.empty()) {
        flushPendingColorBlendBatchCtx(ctx);
    }

    // Guard 7: owner must be visible.  If invisible, skip the whole group
    // (matches the legacy behavior at SceneRendererImageObject.mm:192-195).
    if (!ctx.transformResolver->resolveObjectVisible(composeOwner)) {
        // Mark children handled so the caller skips them, but nothing drawn.
        markRenderedSubset();
        return true;
    }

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
    int dumpComposeRtIndex = 0;
    auto dumpComposeRtTexture = [&](id<MTLTexture> tex, const std::string& stage) {
        if (!dumpComposeRt || !tex) return;
        endSceneEncoderCtx(ctx, EncoderBreakReason::Debug);
        std::ostringstream label;
        label << "obj" << composeOwner.id << "_" << dumpComposeRtIndex++ << "_" << stage;
        scheduleObjectRtDump(ctx.cmd, tex, label.str());
    };

    const float ownerRotRadZ = sceneAngleRadians(composeResolved.anglesDeg.z);
    const glm::vec2 ownerScaleXY(composeResolved.scale.x, composeResolved.scale.y);

    // Owner-pass local RTs can carry dynamic effects and may ping-pong to the
    // secondary compose texture after the owner chain. Keep the static cache on
    // the older scene-primed child-union path for now.
    cacheEligible = cacheEligible && cacheHash != 0 && !ownerLocalRt;
    const int composeTexW = (int)composePrimary.width;
    const int composeTexH = (int)composePrimary.height;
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
        markRenderedSubset();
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
    dumpComposeRtTexture(composeResult, ownerLocalRt ? "compose_after_owner" : "compose_after_children");

    const bool composeHasContent = !ctx.fullKnownEmpty;
    id<MTLTexture> composeMotionTexture =
        ctx.activeComposeLayer.has_value() ? ctx.activeComposeLayer->motionTexture : nil;
    id<MTLTexture> composeMotionCoverageTexture =
        ctx.activeComposeLayer.has_value() ? ctx.activeComposeLayer->motionCoverageTexture : nil;
    const bool composeHasMotionOutput =
        ctx.activeComposeLayer.has_value() && ctx.activeComposeLayer->hasMotionOutput;
    const bool composeHasMotionCoverage =
        ctx.activeComposeLayer.has_value() && ctx.activeComposeLayer->hasMotionCoverage;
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

    if (!composeHasContent) {
        logComposeTrace("[ComposeGroupFBO] skip_flush id=", composeOwner.id, " reason=empty");
        markRenderedSubset();
        return true;
    }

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
    dumpComposeRtTexture(ctx.full, "scene_after");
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

    markRenderedSubset();
    return true;
}

id<MTLRenderCommandEncoder> SceneRenderer::primeComposeLayerFromSceneCtx(
    RenderFrameContext& ctx,
    id<MTLTexture> sceneSource,
    id<MTLTexture> composeRT,
    const glm::vec2& sceneTopLeftPx,
    const glm::vec2& composeSizePx,
    std::optional<glm::vec4> sourceUvRect,
    bool zeroAlpha,
    bool keepEncoderOpen)
{
    if (!sceneSource || !composeRT || !ctx.cmd) return nil;
    // Copy/CopyRGBAlphaZero declare a regular texture2d source.  Every
    // caller should resolve an MSAA scene attachment first; retain this
    // fail-closed guard so a missed call site cannot bind texture2d_ms and
    // trip Metal validation (or silently render undefined data).
    if (sceneSource.sampleCount > 1) {
        sLog.error("[ComposeGroupFBO] prime: multisample source was not resolved");
        return nil;
    }
    endSceneEncoderCtx(ctx, EncoderBreakReason::ComposeBoundary);

    const double srcW = (double)sceneSource.width;
    const double srcH = (double)sceneSource.height;
    const double dstW = (double)composeRT.width;
    const double dstH = (double)composeRT.height;
    if (srcW <= 0.0 || srcH <= 0.0 || dstW <= 0.0 || dstH <= 0.0) return nil;

    const double orthoW = (double)ctx.orthoSafe.x;
    const double orthoH = (double)ctx.orthoSafe.y;
    if (orthoW <= 0.0 || orthoH <= 0.0) return nil;

    // Compose rect in scene source (drawable) pixels, unclamped.
    const double pxScaleX = srcW / orthoW;
    const double pxScaleY = srcH / orthoH;
    const glm::vec2 viewportTopLeft = scenePointToVisibleViewport(ctx, sceneTopLeftPx);
    const double cX = (double)viewportTopLeft.x * pxScaleX;
    const double cY = (double)viewportTopLeft.y * pxScaleY;
    const double cW = (double)composeSizePx.x * pxScaleX;
    const double cH = (double)composeSizePx.y * pxScaleY;
    if (cW <= 0.0 || cH <= 0.0) return nil;

    if (!sourceUvRect.has_value() &&
        !zeroAlpha &&
        envFlag("SCENE_COMPOSELAYER_FBO_BLIT_PRIME", false) &&
        sceneSource.sampleCount <= 1 && composeRT.sampleCount <= 1) {
        const int rectX = (int)std::llround(cX);
        const int rectY = (int)std::llround(cY);
        const int rectW = (int)std::llround(cW);
        const int rectH = (int)std::llround(cH);
        const bool pixelAligned =
            std::abs(cX - (double)rectX) < 0.01 &&
            std::abs(cY - (double)rectY) < 0.01 &&
            std::abs(cW - (double)rectW) < 0.01 &&
            std::abs(cH - (double)rectH) < 0.01 &&
            rectW == (int)composeRT.width &&
            rectH == (int)composeRT.height;
        const bool fullyInsideSource =
            rectX >= 0 &&
            rectY >= 0 &&
            rectX + rectW <= (int)srcW &&
            rectY + rectH <= (int)srcH;
        if (pixelAligned && fullyInsideSource && rectW > 0 && rectH > 0) {
            id<MTLBlitCommandEncoder> blit = [ctx.cmd blitCommandEncoder];
            if (blit) {
                blit.label = @"composeLayerPrimeBlit";
                ctx.frameStats.blitEncoders++;
                ctx.frameStats.composePrimeEncoders++;
                m_rts.noteTextureRead(sceneSource, "compose.prime.blit");
                m_rts.noteTextureWrite(composeRT, "compose.prime.blit");
                [blit copyFromTexture:sceneSource
                           sourceSlice:0
                           sourceLevel:0
                          sourceOrigin:MTLOriginMake((NSUInteger)rectX, (NSUInteger)rectY, 0)
                            sourceSize:MTLSizeMake((NSUInteger)rectW, (NSUInteger)rectH, 1)
                             toTexture:composeRT
                      destinationSlice:0
                      destinationLevel:0
                     destinationOrigin:MTLOriginMake(0, 0, 0)];
                [blit endEncoding];
                return nil;
            }
        }
    }

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = composeRT;
    // DontCare: the fullscreen triangle covers the entire RT, so every
    // fragment is written by the prime shader — no load needed.
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [ctx.cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) return nil;
    enc.label = @"composeLayerPrime";
    ctx.frameStats.renderEncoders++;
    ctx.frameStats.composePrimeEncoders++;
    ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Compose);
    ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Compose);

    const MTLViewport viewport{0.0, 0.0, dstW, dstH, 0.0, 1.0};
    [enc setViewport:viewport];
    // No scissor — we want to fill the whole compose RT.

    const Metal::ShaderKind primeKind =
        zeroAlpha ? Metal::ShaderKind::CopyRGBAlphaZero : Metal::ShaderKind::Copy;
    id<MTLRenderPipelineState> pso = m_pso.pipeline(
        primeKind, 0, Metal::BlendMode::Disabled);
    if (!pso) {
        sLog.error("[ComposeGroupFBO] prime: no Copy pipeline");
        [enc endEncoding];
        ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
        return nil;
    }
    [enc setRenderPipelineState:pso];
    m_rts.noteTextureRead(sceneSource, "compose.prime.draw");
    m_rts.noteTextureWrite(composeRT, "compose.prime.draw");

    // UV remap: for a fullscreen triangle covering the RT, raw_uv at
    // compose RT pixel (rx, ry) is (rx/rtW, ry/rtH).  We want that to
    // sample the scene source at (cX + rx*cW/rtW, cY + ry*cH/rtH) in
    // scene pixels, i.e. scene UV ((cX + raw_uv_x*cW)/srcW, ...).
    // Expressed as raw_uv * uvScale + uvOffset:
    //   uvScale = cW / srcW   (and cH / srcH for Y)
    //   uvOffset = cX / srcW  (and cY / srcH)
    // Negative cY (compose rect above scene top) lets the sampler clamp
    // to the top row; the same for extending below.
    double uvScaleX = cW / srcW;
    double uvScaleY = cH / srcH;
    double uvOffsetX = cX / srcW;
    double uvOffsetY = cY / srcH;
    if (sourceUvRect.has_value()) {
        uvOffsetX = (double)sourceUvRect->x;
        uvOffsetY = (double)sourceUvRect->y;
        uvScaleX = (double)sourceUvRect->z - uvOffsetX;
        uvScaleY = (double)sourceUvRect->w - uvOffsetY;
    }

    FragmentUniforms u{
        ctx.timeSeconds,
        vector_float2{(float)dstW, (float)dstH},
        0.0f, // maskFlipY
        vector_float2{(float)uvScaleX, (float)uvScaleY}, // uvScale
        vector_float2{(float)uvOffsetX, (float)uvOffsetY}, // uvOffset
        vector_float2{1.0f, 1.0f}, // posScale
        vector_float2{0.0f, 0.0f}  // posOffset
    };
    [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [enc setFragmentTexture:sceneSource atIndex:0];
    [enc setFragmentSamplerState:m_samplerClamp atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    if (keepEncoderOpen) {
        return enc;
    }
    [enc endEncoding];
    ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
    return nil;
}

void SceneRenderer::flushComposeLayerToSceneCtx(
    RenderFrameContext& ctx,
    id<MTLTexture> composeRT,
    const glm::vec2& sceneTopLeftPx,
    const glm::vec2& composeSizePx,
    float rotRadiansZ,
    glm::vec2 scaleXY,
    bool alphaBlend,
    const glm::mat3* exactWorldMatrixYUp,
    float exactSceneHeight)
{
    if (!composeRT || !ctx.full || !ctx.cmd) return;
    endSceneEncoderCtx(ctx, EncoderBreakReason::ComposeBoundary);

    id<MTLTexture> dst = ctx.full;
    const double dstW = (double)dst.width;
    const double dstH = (double)dst.height;
    if (dstW <= 0.0 || dstH <= 0.0) return;

    // Compose layer coordinates are in ORTHO space; convert to drawable.
    const double orthoW = (double)ctx.orthoSafe.x;
    const double orthoH = (double)ctx.orthoSafe.y;
    if (orthoW <= 0.0 || orthoH <= 0.0) return;
    const double pxScaleX = dstW / orthoW;
    const double pxScaleY = dstH / orthoH;
    const glm::vec2 viewportTopLeft = scenePointToVisibleViewport(ctx, sceneTopLeftPx);
    const double composeRectX = (double)viewportTopLeft.x * pxScaleX;
    const double composeRectY = (double)viewportTopLeft.y * pxScaleY;
    const double composeRectW = (double)composeSizePx.x * pxScaleX;
    const double composeRectH = (double)composeSizePx.y * pxScaleY;
    if (composeRectW <= 0.0 || composeRectH <= 0.0) return;

    // Decide fast path vs. xform-quad path.  Identity transform keeps
    // the original scissor + fullscreen-blit so the v0.1 byte semantics
    // are preserved for compose owners with no puppet rotation/scale.
    const bool exactAffineTransform =
        exactWorldMatrixYUp != nullptr && exactSceneHeight > 0.0f;
    const bool identityTransform =
        !exactAffineTransform &&
        std::abs(rotRadiansZ) < 1e-5f &&
        std::abs(scaleXY.x - 1.0f) < 1e-4f &&
        std::abs(scaleXY.y - 1.0f) < 1e-4f;

    if (!alphaBlend &&
        envFlag("SCENE_COMPOSELAYER_FBO_BLIT_FLUSH", true) &&
        identityTransform && dst.sampleCount <= 1 && composeRT.sampleCount <= 1) {
        const int rectX = (int)std::llround(composeRectX);
        const int rectY = (int)std::llround(composeRectY);
        const int rectW = (int)std::llround(composeRectW);
        const int rectH = (int)std::llround(composeRectH);
        const bool pixelAligned =
            std::abs(composeRectX - (double)rectX) < 0.01 &&
            std::abs(composeRectY - (double)rectY) < 0.01 &&
            std::abs(composeRectW - (double)rectW) < 0.01 &&
            std::abs(composeRectH - (double)rectH) < 0.01 &&
            rectW == (int)composeRT.width &&
            rectH == (int)composeRT.height;
        if (pixelAligned) {
            const int scX = std::clamp(rectX, 0, (int)dstW);
            const int scY = std::clamp(rectY, 0, (int)dstH);
            const int scRight = std::clamp(rectX + rectW, 0, (int)dstW);
            const int scBottom = std::clamp(rectY + rectH, 0, (int)dstH);
            const int scW = scRight - scX;
            const int scH = scBottom - scY;
            if (scW <= 0 || scH <= 0) return;

            const int srcX = scX - rectX;
            const int srcY = scY - rectY;
            if (srcX >= 0 && srcY >= 0 &&
                srcX + scW <= (int)composeRT.width &&
                srcY + scH <= (int)composeRT.height) {
                id<MTLBlitCommandEncoder> blit = [ctx.cmd blitCommandEncoder];
                if (blit) {
                    blit.label = @"composeLayerFlushBlit";
                    ctx.frameStats.blitEncoders++;
                    ctx.frameStats.composeFlushEncoders++;
                    m_rts.noteTextureRead(composeRT, "compose.flush.blit");
                    m_rts.noteTextureWrite(dst, "compose.flush.blit");
                    [blit copyFromTexture:composeRT
                               sourceSlice:0
                               sourceLevel:0
                              sourceOrigin:MTLOriginMake((NSUInteger)srcX, (NSUInteger)srcY, 0)
                                sourceSize:MTLSizeMake((NSUInteger)scW, (NSUInteger)scH, 1)
                                 toTexture:dst
                          destinationSlice:0
                          destinationLevel:0
                         destinationOrigin:MTLOriginMake((NSUInteger)scX, (NSUInteger)scY, 0)];
                    [blit endEncoding];
                    ctx.fullKnownEmpty = false;
                    invalidateFullPingPongSyncCtx(ctx);
                    ctx.writtenRTs.insert((__bridge const void*)dst);
                    return;
                }
            }
        }
    }

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = dst;
    // A compose group can be the first writer to the scene RT this frame
    // (media's top-level projectlayer is one example). Loading in that case
    // reuses the previous frame as the blend destination, causing trails and
    // repeated translucent/premul accumulation.
    rp.colorAttachments[0].loadAction =
        ctx.fullKnownEmpty ? MTLLoadActionClear : MTLLoadActionLoad;
    rp.colorAttachments[0].clearColor = ctx.finalSceneClear.value_or(
        MTLClearColorMake(0.0, 0.0, 0.0, 0.0));
    if (dst.sampleCount > 1) {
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
    id<MTLRenderCommandEncoder> enc = [ctx.cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) return;
    enc.label = @"composeLayerFlush";
    ctx.frameStats.renderEncoders++;
    ctx.frameStats.composeFlushEncoders++;
    ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Compose);
    ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Compose);

    const MTLViewport viewport{0.0, 0.0, dstW, dstH, 0.0, 1.0};
    [enc setViewport:viewport];

    const uint8_t encSamples = (uint8_t)std::max<NSUInteger>(1u, dst.sampleCount);

    if (identityTransform) {
        // Fast path: scissor + fullscreen tri (v0.1 semantics preserved).
        const int scX = std::clamp((int)std::floor(composeRectX), 0, (int)dstW);
        const int scY = std::clamp((int)std::floor(composeRectY), 0, (int)dstH);
        const int scRight = std::clamp((int)std::ceil(composeRectX + composeRectW), 0, (int)dstW);
        const int scBottom = std::clamp((int)std::ceil(composeRectY + composeRectH), 0, (int)dstH);
        const int scW = scRight - scX;
        const int scH = scBottom - scY;
        if (scW <= 0 || scH <= 0) {
            [enc endEncoding];
            ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
            return;
        }
        const MTLScissorRect sc{(NSUInteger)scX, (NSUInteger)scY,
                                 (NSUInteger)scW, (NSUInteger)scH};
        [enc setScissorRect:sc];

        // Disabled blend = full overwrite.  Compose RT was primed with
        // scene FB so this overwrite is byte-correct for compose groups.
        // Local passthrough alpha masks request alphaBlend so transparent
        // regions preserve the scene instead of being copied over as black.
        id<MTLRenderPipelineState> pso = m_pso.pipeline(
            Metal::ShaderKind::Copy, 0,
            alphaBlend ? Metal::BlendMode::Translucent : Metal::BlendMode::Disabled,
            encSamples);
        if (!pso) {
            sLog.error("[ComposeGroupFBO] flush: no Copy pipeline");
            [enc endEncoding];
            ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
            return;
        }
        [enc setRenderPipelineState:pso];
        const double S_x = dstW / composeRectW;
        const double O_x = -composeRectX / composeRectW;
        const double S_y = dstH / composeRectH;
        const double O_y = -composeRectY / composeRectH;
        FragmentUniforms u{
            ctx.timeSeconds,
            vector_float2{(float)dstW, (float)dstH},
            0.0f,
            vector_float2{(float)S_x, (float)S_y},
            vector_float2{(float)O_x, (float)O_y},
            vector_float2{1.0f, 1.0f},
            vector_float2{0.0f, 0.0f},
            vector_float2{1.0f, 0.0f},
        };
        [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentTexture:composeRT atIndex:0];
        [enc setFragmentSamplerState:m_samplerClamp atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    } else {
        // Render a transformed quad centered at the compose rect center in
        // NDC. Owner-local passes can supply WE's exact Y-up affine matrix;
        // other compose groups retain the historical decomposed TRS path.
        const double centerXPx = composeRectX + composeRectW * 0.5;
        const double centerYPx = composeRectY + composeRectH * 0.5;
        const float ndcCenterX = (float)(2.0 * centerXPx / dstW - 1.0);
        // Drawable Y down → NDC Y up: flip by `1 - 2*y/h`.
        const float ndcCenterY = (float)(1.0 - 2.0 * centerYPx / dstH);
        // NDC half-extents (drawable px → NDC by dividing by half-size).
        const float ndcHalfX = (float)(composeRectW / dstW * (double)scaleXY.x);
        const float ndcHalfY = (float)(composeRectH / dstH * (double)scaleXY.y);
        // Y-flip: a CCW rotation in scene coords (positive Z) is a CW
        // rotation in NDC due to the Y axis flip — negate the angle.
        const float effRot = -rotRadiansZ;
        const float c = std::cos(effRot);
        const float s = std::sin(effRot);
        // No scissor for the xform-quad path: the rotated rect AABB is
        // larger than the original rect, so clipping it would crop the
        // rotated content.  Since we're using an explicit 6-vertex quad
        // (not an over-extended fullscreen tri), there's nothing to clip
        // outside the quad anyway.

        // Use Translucent (premul) blend so children's compositing onto
        // the primed scene-FB-equivalent compose RT preserves the rest
        // of the scene FB outside the rotated rect.  Because the
        // compose RT was primed with scene FB content under the
        // *original* axis-aligned rect, rotating to a new orientation
        // means areas of the scene now uncovered by the rotated quad
        // keep their existing scene FB pixels (we don't repaint them).
        // Areas now newly covered get the compose RT content composited
        // with translucent blend; the RT's alpha is 1 in regions
        // children painted (they wrote over the primed bg) and the
        // primed bg alpha elsewhere — so the visual result is "rotate
        // the compose layer's contribution as a unit."
        id<MTLRenderPipelineState> pso = m_pso.pipeline(
            Metal::ShaderKind::Copy, 0, Metal::BlendMode::Translucent,
            encSamples, /*hasMotionOutput*/ false,
            /*useXformQuadVS*/ true);
        if (!pso) {
            sLog.error("[ComposeGroupFBO] flush: no xform-quad Copy pipeline");
            [enc endEncoding];
            ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
            return;
        }
        [enc setRenderPipelineState:pso];
        FragmentUniforms u{
            ctx.timeSeconds,
            vector_float2{(float)dstW, (float)dstH},
            0.0f,
            vector_float2{1.0f, 1.0f},   // uvScale (full RT)
            vector_float2{0.0f, 0.0f},   // uvOffset
            vector_float2{ndcHalfX, ndcHalfY}, // posScale = NDC half-extents
            vector_float2{ndcCenterX, ndcCenterY}, // posOffset = NDC center
            vector_float2{c, s},
        };
        if (exactAffineTransform) {
            const auto localToClip = [&](const glm::vec2& localYUp) {
                const glm::vec3 world =
                    (*exactWorldMatrixYUp) * glm::vec3(localYUp, 1.0f);
                const glm::vec2 sceneScreen(world.x,
                                            exactSceneHeight - world.y);
                const glm::vec2 viewport =
                    scenePointToVisibleViewport(ctx, sceneScreen);
                return glm::vec2(
                    2.0f * viewport.x / (float)orthoW - 1.0f,
                    1.0f - 2.0f * viewport.y / (float)orthoH);
            };
            const glm::vec2 centerClip = localToClip(glm::vec2(0.0f));
            const glm::vec2 basisX =
                localToClip(glm::vec2(composeSizePx.x * 0.5f, 0.0f)) -
                centerClip;
            const glm::vec2 basisY =
                localToClip(glm::vec2(0.0f, composeSizePx.y * 0.5f)) -
                centerClip;
            u.posOffset = vector_float2{centerClip.x, centerClip.y};
            u.posAffineBasis = vector_float4{
                basisX.x, basisX.y, basisY.x, basisY.y};
        }
        [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentTexture:composeRT atIndex:0];
        [enc setFragmentSamplerState:m_samplerClamp atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    }

    [enc endEncoding];
    ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
    ctx.fullKnownEmpty = false;
    invalidateFullPingPongSyncCtx(ctx);
    ctx.writtenRTs.insert((__bridge const void*)dst);
}

bool SceneRenderer::flushMaskedEffectCompositeToSceneCtx(
    RenderFrameContext& ctx,
    const MaskBoundaryCompositeSource& source,
    const glm::vec2& sceneTopLeftPx,
    const glm::vec2& composeSizePx,
    float rotRadiansZ,
    glm::vec2 scaleXY)
{
    if (!source.baseTexture || !source.effectTexture || !source.maskTexture ||
        !ctx.full || !ctx.cmd) {
        return false;
    }
    endSceneEncoderCtx(ctx, EncoderBreakReason::MaskBoundary);

    id<MTLTexture> dst = ctx.full;
    const double dstW = (double)dst.width;
    const double dstH = (double)dst.height;
    const double orthoW = (double)ctx.orthoSafe.x;
    const double orthoH = (double)ctx.orthoSafe.y;
    if (dstW <= 0.0 || dstH <= 0.0 || orthoW <= 0.0 || orthoH <= 0.0) {
        return false;
    }

    const double pxScaleX = dstW / orthoW;
    const double pxScaleY = dstH / orthoH;
    const glm::vec2 viewportTopLeft =
        scenePointToVisibleViewport(ctx, sceneTopLeftPx);
    const double composeRectX = (double)viewportTopLeft.x * pxScaleX;
    const double composeRectY = (double)viewportTopLeft.y * pxScaleY;
    const double composeRectW = (double)composeSizePx.x * pxScaleX;
    const double composeRectH = (double)composeSizePx.y * pxScaleY;
    if (composeRectW <= 0.0 || composeRectH <= 0.0) return false;

    const bool identityTransform =
        std::abs(rotRadiansZ) < 1e-5f &&
        std::abs(scaleXY.x - 1.0f) < 1e-4f &&
        std::abs(scaleXY.y - 1.0f) < 1e-4f;

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = dst;
    rp.colorAttachments[0].loadAction =
        ctx.fullKnownEmpty ? MTLLoadActionClear : MTLLoadActionLoad;
    rp.colorAttachments[0].clearColor = ctx.finalSceneClear.value_or(
        MTLClearColorMake(0.0, 0.0, 0.0, 0.0));
    if (dst.sampleCount > 1) {
        id<MTLTexture> resolveTex = nil;
        if (dst == ctx.fullPrimary) {
            resolveTex = m_rts.getResolveTexture("_rt_FullFrameBuffer");
        } else if (dst == ctx.fullSecondary) {
            resolveTex = m_rts.getResolveTexture("_rt_FullFrameBuffer_Copy");
        }
        if (resolveTex && resolveTex != dst) {
            rp.colorAttachments[0].resolveTexture = resolveTex;
            rp.colorAttachments[0].storeAction =
                MTLStoreActionStoreAndMultisampleResolve;
        } else {
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        }
    } else {
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    }

    id<MTLRenderCommandEncoder> enc =
        [ctx.cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) return false;
    ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Compose);
    enc.label = @"maskedEffectBoundaryReconstructFlush";
    [enc setViewport:MTLViewport{0.0, 0.0, dstW, dstH, 0.0, 1.0}];

    const uint8_t encSamples =
        (uint8_t)std::max<NSUInteger>(1u, dst.sampleCount);
    id<MTLRenderPipelineState> pso = m_pso.pipeline(
        Metal::ShaderKind::MaskedEffectReconstruct, 0,
        Metal::BlendMode::Translucent, encSamples,
        /*hasMotionOutput*/ false,
        /*useXformQuadVS*/ !identityTransform);
    if (!pso) {
        sLog.error("[MaskBoundaryReconstructPassthrough] no fused flush pipeline");
        [enc endEncoding];
        ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
        return false;
    }
    [enc setRenderPipelineState:pso];

    FragmentUniforms u{
        ctx.timeSeconds,
        vector_float2{(float)dstW, (float)dstH},
        0.0f,
        vector_float2{1.0f, 1.0f},
        vector_float2{0.0f, 0.0f},
    };
    u.bloomParams0.z = source.maskUvMax.x;
    u.bloomParams0.w = source.maskUvMax.y;

    NSUInteger vertexCount = 3;
    if (identityTransform) {
        const int scX =
            std::clamp((int)std::floor(composeRectX), 0, (int)dstW);
        const int scY =
            std::clamp((int)std::floor(composeRectY), 0, (int)dstH);
        const int scRight = std::clamp(
            (int)std::ceil(composeRectX + composeRectW), 0, (int)dstW);
        const int scBottom = std::clamp(
            (int)std::ceil(composeRectY + composeRectH), 0, (int)dstH);
        const int scW = scRight - scX;
        const int scH = scBottom - scY;
        if (scW <= 0 || scH <= 0) {
            [enc endEncoding];
            ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
            return false;
        }
        [enc setScissorRect:MTLScissorRect{
            (NSUInteger)scX, (NSUInteger)scY,
            (NSUInteger)scW, (NSUInteger)scH}];
        u.uvScale = vector_float2{
            (float)(dstW / composeRectW),
            (float)(dstH / composeRectH)};
        u.uvOffset = vector_float2{
            (float)(-composeRectX / composeRectW),
            (float)(-composeRectY / composeRectH)};
    } else {
        const double centerXPx = composeRectX + composeRectW * 0.5;
        const double centerYPx = composeRectY + composeRectH * 0.5;
        const float effRot = -rotRadiansZ;
        u.posScale = vector_float2{
            (float)(composeRectW / dstW * (double)scaleXY.x),
            (float)(composeRectH / dstH * (double)scaleXY.y)};
        u.posOffset = vector_float2{
            (float)(2.0 * centerXPx / dstW - 1.0),
            (float)(1.0 - 2.0 * centerYPx / dstH)};
        u.posRotCS = vector_float2{std::cos(effRot), std::sin(effRot)};
        vertexCount = 6;
    }

    [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [enc setFragmentTexture:source.baseTexture atIndex:0];
    [enc setFragmentTexture:source.effectTexture atIndex:1];
    [enc setFragmentTexture:source.maskTexture atIndex:2];
    [enc setFragmentSamplerState:m_samplerClamp atIndex:0];
    m_rts.noteTextureRead(source.baseTexture, "compose.masked_reconstruct.base");
    m_rts.noteTextureRead(source.effectTexture, "compose.masked_reconstruct.effect");
    m_rts.noteTextureRead(source.maskTexture, "compose.masked_reconstruct.mask");
    m_rts.noteTextureWrite(dst, "compose.masked_reconstruct.flush");
    [enc drawPrimitives:MTLPrimitiveTypeTriangle
            vertexStart:0
            vertexCount:vertexCount];
    [enc endEncoding];
    ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);

    ctx.frameStats.renderEncoders++;
    ctx.frameStats.effectEncoders++;
    ctx.frameStats.composeFlushEncoders++;
    ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Compose);
    ctx.fullKnownEmpty = false;
    invalidateFullPingPongSyncCtx(ctx);
    ctx.writtenRTs.insert((__bridge const void*)dst);
    return true;
}

void SceneRenderer::colorBlendComposeLayerToSceneCtx(
    RenderFrameContext& ctx,
    id<MTLTexture> composeRT,
    const glm::vec2& sceneTopLeftPx,
    const glm::vec2& composeSizePx,
    float rotRadiansZ,
    glm::vec2 scaleXY,
    int colorBlendMode)
{
    if (!composeRT || !ctx.full || !ctx.cmd || !m_we || colorBlendMode <= 0) return;

    id<MTLTexture> dst = ctx.full;
    const double dstW = (double)dst.width;
    const double dstH = (double)dst.height;
    if (dstW <= 0.0 || dstH <= 0.0) return;

    const double orthoW = (double)ctx.orthoSafe.x;
    const double orthoH = (double)ctx.orthoSafe.y;
    if (orthoW <= 0.0 || orthoH <= 0.0) return;

    const double pxScaleX = dstW / orthoW;
    const double pxScaleY = dstH / orthoH;
    const glm::vec2 viewportTopLeft = scenePointToVisibleViewport(ctx, sceneTopLeftPx);
    const double composeRectX = (double)viewportTopLeft.x * pxScaleX;
    const double composeRectY = (double)viewportTopLeft.y * pxScaleY;
    const double composeRectW = (double)composeSizePx.x * pxScaleX;
    const double composeRectH = (double)composeSizePx.y * pxScaleY;
    if (composeRectW <= 0.0 || composeRectH <= 0.0) return;

    const double centerXPx = composeRectX + composeRectW * 0.5;
    const double centerYPx = composeRectY + composeRectH * 0.5;
    const float ndcCenterX = (float)(2.0 * centerXPx / dstW - 1.0);
    const float ndcCenterY = (float)(1.0 - 2.0 * centerYPx / dstH);
    const float ndcHalfX = (float)(composeRectW / dstW * (double)scaleXY.x);
    const float ndcHalfY = (float)(composeRectH / dstH * (double)scaleXY.y);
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

    flushPendingColorBlendBatchCtx(ctx);

    PendingColorBlendComposite pending;
    pending.current = composeRT;
    pending.objectAlpha = 1.0f;
    pending.objectColor4 = glm::vec4(1.0f);
    pending.clipQuadVertices = clipQuadVertices;
    pending.scissor = scissor;
    pending.colorBlendMode = colorBlendMode;
    ctx.pendingColorBlendBatch.push_back(std::move(pending));
    ctx.pendingColorBlendBatchUnionScissor = scissor;
    flushPendingColorBlendBatchCtx(ctx);
}

void SceneRenderer::compositeComposeMotionToTemporalCtx(
    RenderFrameContext& ctx,
    id<MTLTexture> composeMotion,
    id<MTLTexture> composeCoverage,
    const glm::vec2& sceneTopLeftPx,
    const glm::vec2& composeSizePx,
    float rotRadiansZ,
    glm::vec2 scaleXY)
{
    id<MTLTexture> motionTarget = ctx.temporalMotionTexture;
    if (!ctx.shaderMotionOutputEnabled || !composeMotion || !motionTarget || !ctx.cmd) return;
    if (composeMotion.sampleCount != 1 || motionTarget.sampleCount != 1) return;
    if (composeMotion.pixelFormat != MTLPixelFormatRG16Float ||
        motionTarget.pixelFormat != MTLPixelFormatRG16Float) {
        return;
    }
    const bool useCoverageMask =
        composeCoverage &&
        composeCoverage.sampleCount == 1 &&
        composeCoverage.width == composeMotion.width &&
        composeCoverage.height == composeMotion.height;
    const float coverageMode =
        useCoverageMask
            ? (composeCoverage.pixelFormat == MTLPixelFormatR8Unorm ? 2.0f : 1.0f)
            : 0.0f;
    if (!envFlag("SCENE_SHADER_MOTION_COMPOSE_COPY", true)) {
        if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
            static bool s_loggedComposeMotionCopyDisabled = false;
            if (!s_loggedComposeMotionCopyDisabled) {
                s_loggedComposeMotionCopyDisabled = true;
                sLog.out("[WE-Motion] compose_motion_copy_disabled");
            }
        }
        return;
    }

    const bool identityTransform =
        std::abs(rotRadiansZ) < 1e-5f &&
        std::abs(scaleXY.x - 1.0f) < 1e-4f &&
        std::abs(scaleXY.y - 1.0f) < 1e-4f;
    if (!identityTransform) {
        ctx.shaderMotionUnsupportedTemporalThisFrame = true;
        if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
            static std::unordered_set<int> s_loggedTransformReset;
            const int ownerId = ctx.activeComposeLayer.has_value()
                ? ctx.activeComposeLayer->composeOwnerId
                : -1;
            if (s_loggedTransformReset.insert(ownerId).second) {
                sLog.out("[WE-Motion] compose_motion_transform_reset owner=", ownerId);
            }
        }
        return;
    }

    const double targetW = (double)motionTarget.width;
    const double targetH = (double)motionTarget.height;
    const double orthoW = (double)ctx.orthoSafe.x;
    const double orthoH = (double)ctx.orthoSafe.y;
    if (targetW <= 0.0 || targetH <= 0.0 || orthoW <= 0.0 || orthoH <= 0.0) return;

    const double pxScaleX = targetW / orthoW;
    const double pxScaleY = targetH / orthoH;
    const glm::vec2 viewportTopLeft = scenePointToVisibleViewport(ctx, sceneTopLeftPx);
    const double rectX = (double)viewportTopLeft.x * pxScaleX;
    const double rectY = (double)viewportTopLeft.y * pxScaleY;
    const double rectW = (double)composeSizePx.x * pxScaleX;
    const double rectH = (double)composeSizePx.y * pxScaleY;
    if (rectW <= 0.0 || rectH <= 0.0) return;

    const auto vertices = makeWEPassSubrectVertices(
        glm::vec2((float)targetW, (float)targetH),
        glm::vec2((float)rectX, (float)rectY),
        glm::vec2((float)rectW, (float)rectH));
    std::optional<MTLScissorRect> motionScissor =
        scissorFromClipQuad(vertices, motionTarget);
    if (!motionScissor.has_value() ||
        motionScissor->width == 0 || motionScissor->height == 0) {
        return;
    }

    const bool forceMotionCopy =
        envFlag("SCENE_SHADER_MOTION_COPY_FORCE", false);
    const bool debugMotionCopyUv =
        envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_UV", false);
    const bool debugMotionCopySource =
        envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_SOURCE", false);
    const bool debugMotionCopySourceRead =
        envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_SOURCE_READ", false);
    const bool debugMotionCopyTexSize =
        envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_TEXSIZE", false);
    const bool debugMotionCopyOccupancy =
        envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_OCCUPANCY", false);
	    const bool noMotionCopyDiscard =
	        envFlag("SCENE_SHADER_MOTION_COPY_NO_DISCARD", false);
	    const bool forceCoveredZeroDiscard =
	        envFlag("SCENE_SHADER_MOTION_COPY_DISCARD_COVERED_ZERO", false);
	    const bool discardZeroMotion =
	        !noMotionCopyDiscard &&
	        (!useCoverageMask || forceCoveredZeroDiscard);
	    std::array<float, 4> motionParams{{
	        (float)(rectW / std::max(1.0, (double)composeMotion.width)),
	        (float)(rectH / std::max(1.0, (double)composeMotion.height)),
	        coverageMode,
	        discardZeroMotion ? 1.0f : 0.0f,
	    }};
    if (debugMotionCopySourceRead) {
        motionParams = {{256.0f, 256.0f, 0.0f, -6.0f}};
    } else if (debugMotionCopyOccupancy) {
        motionParams = {{1.0e-8f, 0.0f, 0.0f, -5.0f}};
    } else if (debugMotionCopyTexSize) {
        motionParams = {{2048.0f, 2048.0f, 0.0f, -4.0f}};
    } else if (debugMotionCopySource) {
        motionParams = {{256.0f, 256.0f, 0.0f, -3.0f}};
    } else if (debugMotionCopyUv) {
        motionParams = {{1.0f, 1.0f, 0.0f, -2.0f}};
    } else if (forceMotionCopy) {
        motionParams = {{32.0f, 16.0f, 0.0f, -1.0f}};
    }
    const bool emitComposeReactiveMask =
        useCoverageMask &&
        ctx.temporalReactiveMaskTexture &&
        ctx.temporalReactiveMaskTexture.sampleCount == 1 &&
        ctx.temporalReactiveMaskTexture.pixelFormat == MTLPixelFormatR8Unorm &&
        envFlag("SCENE_METALFX_REACTIVE_MASK_FROM_COMPOSE_COVERAGE", false);
    const bool motionDumpActive = envFlag("SCENE_SHADER_MOTION_DUMP", false);
    const bool motionCopyDebugActive =
        (motionDumpActive &&
         !envFlag("SCENE_SHADER_MOTION_DUMP_ALLOW_BATCH", false)) ||
        forceMotionCopy ||
        debugMotionCopyUv ||
        debugMotionCopySource ||
        debugMotionCopySourceRead ||
        debugMotionCopyTexSize ||
        debugMotionCopyOccupancy;
    const bool queueTemporalMotionCopy =
        envFlag("SCENE_SHADER_MOTION_DEFER_TEMPORAL_COPIES", false) &&
        !emitComposeReactiveMask &&
        !motionCopyDebugActive;
    if (queueTemporalMotionCopy) {
        PendingShaderMotionComposite pending;
        pending.localMotion = composeMotion;
        pending.localCoverage = useCoverageMask ? composeCoverage : composeMotion;
        pending.vertices = vertices;
        pending.scissor = motionScissor;
        pending.params = motionParams;
        ctx.pendingTemporalMotionComposites.push_back(std::move(pending));
        ctx.frameStats.shaderMotionTemporalQueuedComposites++;
        if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
            static std::unordered_set<std::string> s_loggedQueuedComposeMotionComposite;
            const std::string key =
                std::to_string((int)composeMotion.width) + "x" +
                std::to_string((int)composeMotion.height) + "->" +
                std::to_string((int)motionTarget.width) + "x" +
                std::to_string((int)motionTarget.height);
            if (s_loggedQueuedComposeMotionComposite.insert(key).second) {
                sLog.out("[WE-Motion] compose_motion_composite_queued local=",
                         (int)composeMotion.width, "x", (int)composeMotion.height,
                         " target=", (int)motionTarget.width, "x", (int)motionTarget.height,
                         " coverage=", useCoverageMask ? 1 : 0,
                         " coverage_mode=", coverageMode,
                         " discard_zero=", discardZeroMotion ? 1 : 0,
                         " rect=", (int)std::lround(rectX), ",", (int)std::lround(rectY),
                         " ", (int)std::lround(rectW), "x", (int)std::lround(rectH),
                         " scissor=", motionScissor->x, ",", motionScissor->y,
                         " ", motionScissor->width, "x", motionScissor->height);
            }
        }
        return;
    }

    id<MTLRenderPipelineState> pso =
        m_pso.pipeline(Metal::ShaderKind::MotionCopy,
                       0,
                       Metal::BlendMode::Disabled,
                       1);
    if (!pso) return;

    endSceneEncoderCtx(ctx, EncoderBreakReason::MotionBoundary);
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = motionTarget;
    const bool clearTemporalMotionOnThisPass = ctx.temporalMotionTextureNeedsClear;
    rp.colorAttachments[0].loadAction =
        clearTemporalMotionOnThisPass ? MTLLoadActionClear : MTLLoadActionLoad;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    id<MTLRenderCommandEncoder> enc = [ctx.cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) return;
    enc.label = @"composeShaderMotionComposite";
    ctx.frameStats.renderEncoders++;
    ctx.frameStats.otherEncoders++;
    ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Motion);
    ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Motion);
    bindViewportAndScissor(enc, motionTarget, motionScissor, nullptr);
    [enc setRenderPipelineState:pso];
    [enc setVertexBytes:vertices.data()
                 length:sizeof(WEQuadVertex) * vertices.size()
                atIndex:0];
    [enc setFragmentBytes:motionParams.data()
                    length:sizeof(float) * motionParams.size()
                   atIndex:0];
    [enc setFragmentTexture:composeMotion atIndex:0];
    [enc setFragmentTexture:(useCoverageMask ? composeCoverage : composeMotion) atIndex:1];
    [enc setFragmentSamplerState:m_samplerClamp atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    [enc endEncoding];
    ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Motion);
    if (clearTemporalMotionOnThisPass) {
        ctx.temporalMotionTextureNeedsClear = false;
    }
    if (emitComposeReactiveMask) {
        id<MTLRenderPipelineState> coveragePso =
            m_pso.pipeline(Metal::ShaderKind::MotionCoverage,
                           0,
                           Metal::BlendMode::Maximum,
                           1);
        if (coveragePso) {
            MTLRenderPassDescriptor* rrp = [MTLRenderPassDescriptor renderPassDescriptor];
            rrp.colorAttachments[0].texture = ctx.temporalReactiveMaskTexture;
            rrp.colorAttachments[0].loadAction = MTLLoadActionLoad;
            rrp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> renc = [ctx.cmd renderCommandEncoderWithDescriptor:rrp];
            if (renc) {
                renc.label = @"composeShaderMotionReactiveComposite";
                ctx.frameStats.renderEncoders++;
                ctx.frameStats.otherEncoders++;
                ctx.encoderBoundaryStats.noteLegacyStandalone(
                    StandaloneEncoderSource::Motion);
                ctx.encoderBoundaryStats.noteStandaloneOpen(
                    StandaloneEncoderSource::Motion);
                bindViewportAndScissor(renc, ctx.temporalReactiveMaskTexture, motionScissor, nullptr);
                [renc setRenderPipelineState:coveragePso];
                [renc setVertexBytes:vertices.data()
                               length:sizeof(WEQuadVertex) * vertices.size()
                              atIndex:0];
                std::array<float, 4> coverageParams{{1.0f, 1.0f, coverageMode, 0.0f}};
                [renc setFragmentBytes:coverageParams.data()
                                 length:sizeof(float) * coverageParams.size()
                                atIndex:0];
                [renc setFragmentTexture:composeCoverage atIndex:0];
                [renc setFragmentSamplerState:m_samplerClamp atIndex:0];
                [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                [renc endEncoding];
                ctx.encoderBoundaryStats.noteStandaloneClose(
                    StandaloneEncoderSource::Motion);
            }
        }
    }
    const std::string composeMotionLabel =
        composeMotion.label ? std::string([composeMotion.label UTF8String]) : std::string("compose_motion");
    scheduleMotionVectorDump(ctx.cmd, composeMotion,
                             "compose_copy_source_" + composeMotionLabel);
    if (useCoverageMask) {
        scheduleCoverageDump(ctx.cmd, composeCoverage,
                             "compose_copy_coverage_" + composeMotionLabel);
    }
    scheduleMotionVectorDump(ctx.cmd, motionTarget,
                             "compose_copy_target_" + composeMotionLabel);
    if (emitComposeReactiveMask) {
        scheduleCoverageDump(ctx.cmd, ctx.temporalReactiveMaskTexture,
                             "compose_copy_reactive_" + composeMotionLabel);
    }

    if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
        static std::unordered_set<std::string> s_loggedComposeMotionComposite;
        const std::string key =
            std::to_string((int)composeMotion.width) + "x" +
            std::to_string((int)composeMotion.height) + "->" +
            std::to_string((int)motionTarget.width) + "x" +
            std::to_string((int)motionTarget.height);
        if (s_loggedComposeMotionComposite.insert(key).second) {
	            sLog.out("[WE-Motion] compose_motion_composite local=",
	                     (int)composeMotion.width, "x", (int)composeMotion.height,
	                     " target=", (int)motionTarget.width, "x", (int)motionTarget.height,
	                     " coverage=", useCoverageMask ? 1 : 0,
	                     " coverage_mode=", coverageMode,
	                     " discard_zero=", discardZeroMotion ? 1 : 0,
	                     " rect=", (int)std::lround(rectX), ",", (int)std::lround(rectY),
                     " ", (int)std::lround(rectW), "x", (int)std::lround(rectH),
                     " scissor=", motionScissor->x, ",", motionScissor->y,
                     " ", motionScissor->width, "x", motionScissor->height);
        }
    }
}

// --- effect-pass read-back helpers (SCENE_JS_RUNTIME=1) ---
// A constantshadervalues script transforms its constant via init/update(value)->value.
// We round-trip Float/Int/Vec2/Vec3 constants (Bool/Vec4 remain on the legacy skip path).
namespace {
using WEDynamicValue = WallpaperEngine::Data::Model::DynamicValue;

ScriptValue dynamicToScriptValue(const WEDynamicValue& d) {
    using K = ScriptValue::Kind;
    ScriptValue sv;
    switch (d.getType()) {
        case WEDynamicValue::Float: sv.kind = K::Number; sv.number = d.getFloat(); break;
        case WEDynamicValue::Int:   sv.kind = K::Number; sv.number = d.getInt(); break;
        case WEDynamicValue::Boolean: sv.kind = K::Bool; sv.boolean = d.getBool(); break;
        case WEDynamicValue::Vec2: { auto v = d.getVec2(); sv.kind = K::Vec3; sv.vec = {v.x, v.y, 0.0}; } break;
        case WEDynamicValue::Vec3: { auto v = d.getVec3(); sv.kind = K::Vec3; sv.vec = {v.x, v.y, v.z}; } break;
        default: sv.kind = K::Number; sv.number = 0.0; break;
    }
    return sv;
}
void scriptValueToDynamic(WEDynamicValue& d, const ScriptValue& sv) {
    const bool isVec = sv.kind == ScriptValue::Kind::Vec3;
    switch (d.getType()) {
        case WEDynamicValue::Float:
        case WEDynamicValue::Int:  d.update(static_cast<float>(isVec ? sv.vec.x : sv.number)); break;
        case WEDynamicValue::Boolean:
            d.update(sv.kind == ScriptValue::Kind::Bool ? sv.boolean :
                     (isVec ? sv.vec.x != 0.0 : sv.number != 0.0));
            break;
        case WEDynamicValue::Vec2: d.update(glm::vec2(sv.vec.x, sv.vec.y)); break;
        case WEDynamicValue::Vec3: d.update(glm::vec3(sv.vec.x, sv.vec.y, sv.vec.z)); break;
        default: break;
    }
}

// Resolve each constant-bound script to its live pass DynamicValue and invoke
// fn(runtimeObjId, effectInstanceId, constantName, dynamicValue) for the types we round-trip.
// Effect constants must be matched by effect instance, not just constant name: WE scenes commonly
// have several effects named "Radius"/"Area" on one object, and conflating them makes JS read-back
// clobber the wrong mask/visibility pass.
template <typename F>
void forEachConstantScript(SceneRuntime& scene, F&& fn) {
    if (scriptPreparedBindingsEnabled()) {
        const PreparedScriptBindingPlan& plan = preparedScriptBindingPlan(scene);
        for (const PreparedScriptConstantBinding& binding : plan.constants) {
            if (!binding.value) continue;
            fn(binding.runtimeObjectId,
               binding.effectInstanceId,
               binding.propertyName,
               *binding.value);
        }
        return;
    }
    for (const auto& cs : scene.capturedScripts) {
        if (cs.propertyPath.find("constantshadervalues") == std::string::npos) continue;
        auto rit = scene.jsRuntimeObjId.find(cs.objId);
        if (rit == scene.jsRuntimeObjId.end()) continue;
        SceneObject* obj = nullptr;
        for (auto& o : scene.objects) if (o.id == cs.objId) { obj = &o; break; }
        if (!obj) continue;
        // Skip constants that codex's SceneTimeStage owns (the time filter `stage`): xy binds a JS
        // `stage` script to every time_switching effect, but in our bridge that script returns 0
        // and its read-back would clobber the C++-computed time-of-day every frame — freezing the
        // time filter once JS went default-on. Let SceneTimeStage drive these; the JS push/read-back
        // must not touch them.
        auto passMatchesScript = [&](const ScenePass& p) {
            return cs.effectInstanceId < 0 || p.effectInstanceId.value_or(-1) == cs.effectInstanceId;
        };
        auto ownedByTimeStage = [&](const std::vector<ScenePass>& passes) {
            for (const auto& p : passes) {
                if (!passMatchesScript(p)) continue;
                if (std::find(p.timeStageConstantNames.begin(), p.timeStageConstantNames.end(),
                              cs.boundProperty) != p.timeStageConstantNames.end()) return true;
            }
            return false;
        };
        if (ownedByTimeStage(obj->effectPasses) || ownedByTimeStage(obj->materialPasses)) continue;
        auto scan = [&](std::vector<ScenePass>& passes) -> WEDynamicValue* {
            for (auto& p : passes) {
                if (!passMatchesScript(p)) continue;
                if (auto it = p.overrideConstants.find(cs.boundProperty); it != p.overrideConstants.end() && it->second && it->second->value) return it->second->value.get();
                if (auto it = p.constants.find(cs.boundProperty); it != p.constants.end() && it->second && it->second->value) return it->second->value.get();
            }
            return nullptr;
        };
        WEDynamicValue* dv = scan(obj->effectPasses);
        if (!dv) dv = scan(obj->materialPasses);
        if (!dv) continue;
        const auto t = dv->getType();
        if (t != WEDynamicValue::Float && t != WEDynamicValue::Int && t != WEDynamicValue::Vec2 && t != WEDynamicValue::Vec3) continue;
        fn(rit->second, cs.effectInstanceId, cs.boundProperty, *dv);
    }
}

template <typename F>
void forEachEffectVisibleScript(SceneRuntime& scene, F&& fn) {
    if (scriptPreparedBindingsEnabled()) {
        const PreparedScriptBindingPlan& plan = preparedScriptBindingPlan(scene);
        for (const PreparedScriptEffectVisibleBinding& binding : plan.effectVisibility) {
            if (!binding.value) continue;
            fn(binding.runtimeObjectId, binding.effectInstanceId, *binding.value);
        }
        return;
    }
    for (const auto& cs : scene.capturedScripts) {
        if (cs.effectInstanceId < 0) continue;
        if (cs.boundProperty != "visible") continue;
        if (cs.propertyPath.find("effects[") == std::string::npos) continue;
        auto rit = scene.jsRuntimeObjId.find(cs.objId);
        if (rit == scene.jsRuntimeObjId.end()) continue;
        for (auto& obj : scene.objects) {
            if (obj.id != cs.objId) continue;
            for (auto& pass : obj.effectPasses) {
                if (pass.effectInstanceId.value_or(-1) != cs.effectInstanceId) continue;
                if (!pass.effectVisible || !pass.effectVisible->value) continue;
                fn(rit->second, cs.effectInstanceId, *pass.effectVisible->value);
            }
            break;
        }
    }
}

template <typename F>
void forEachPuppetLayerPropertyScript(SceneRuntime& scene, F&& fn) {
    if (scriptPreparedBindingsEnabled()) {
        const PreparedScriptBindingPlan& plan = preparedScriptBindingPlan(scene);
        for (const PreparedScriptPuppetLayerBinding& binding : plan.puppetLayers) {
            if (!binding.object ||
                binding.layerIndex >= binding.object->puppetAnimationLayers.size()) {
                continue;
            }
            fn(binding.runtimeObjectId,
               binding.bindingInstanceId,
               binding.propertyName,
               binding.object->puppetAnimationLayers[binding.layerIndex]);
        }
        return;
    }

    for (const CapturedScript& script : scene.capturedScripts) {
        if (script.animationLayerIndex < 0) continue;
        if (script.boundProperty != "rate" &&
            script.boundProperty != "blend" &&
            script.boundProperty != "visible") {
            continue;
        }
        const auto runtimeIt = scene.jsRuntimeObjId.find(script.objId);
        if (runtimeIt == scene.jsRuntimeObjId.end()) continue;
        for (SceneObject& object : scene.objects) {
            if (object.id != script.objId ||
                script.animationLayerIndex >=
                    static_cast<int>(object.puppetAnimationLayers.size())) {
                continue;
            }
            fn(runtimeIt->second,
               script.bindingInstanceId,
               script.boundProperty,
               object.puppetAnimationLayers[
                   static_cast<size_t>(script.animationLayerIndex)]);
            break;
        }
    }
}

void pushPuppetLayerPropertyScriptValues(SceneRuntime& scene, WEScriptRuntime& runtime) {
    forEachPuppetLayerPropertyScript(
        scene,
        [&](int runtimeObjectId,
            int bindingInstanceId,
            const std::string& property,
            const SceneObject::PuppetAnimationLayer& layer) {
            ScriptValue value;
            if (property == "visible") {
                value.kind = ScriptValue::Kind::Bool;
                value.boolean = layer.visible;
            } else {
                value.kind = ScriptValue::Kind::Number;
                value.number = property == "rate" ? layer.rate : layer.blend;
            }
            runtime.setBoundValue(
                runtimeObjectId, property, value, bindingInstanceId);
        });
}

void pullPuppetLayerPropertyScriptValues(SceneRuntime& scene, WEScriptRuntime& runtime) {
    forEachPuppetLayerPropertyScript(
        scene,
        [&](int runtimeObjectId,
            int bindingInstanceId,
            const std::string& property,
            SceneObject::PuppetAnimationLayer& layer) {
            ScriptValue value;
            if (!runtime.getReturnValue(
                    runtimeObjectId, property, &value, bindingInstanceId)) {
                return;
            }
            const double scalar = value.kind == ScriptValue::Kind::Bool
                ? (value.boolean ? 1.0 : 0.0)
                : (value.kind == ScriptValue::Kind::Vec3
                    ? value.vec.x
                    : value.number);
            if (property == "rate") {
                if (std::isfinite(scalar)) layer.rate = static_cast<float>(scalar);
            } else if (property == "blend") {
                if (std::isfinite(scalar)) layer.blend = static_cast<float>(scalar);
            } else if (property == "visible") {
                layer.visible = scalar != 0.0;
            }
        });
}

void synchronizeScriptPuppetLayerRates(
    SceneRuntime& scene,
    WEScriptRuntime& runtime,
    double elapsedSeconds) {
    for (const SceneObject& object : scene.objects) {
        const auto runtimeIt = scene.jsRuntimeObjId.find(object.id);
        if (runtimeIt == scene.jsRuntimeObjId.end()) continue;
        for (size_t layerIndex = 0;
             layerIndex < object.puppetAnimationLayers.size();
             ++layerIndex) {
            runtime.synchronizePuppetAnimationLayerRate(
                runtimeIt->second,
                layerIndex,
                object.puppetAnimationLayers[layerIndex].rate,
                elapsedSeconds);
        }
    }
}
} // namespace

// SCENE_JS_RUNTIME=1: run the wallpaper's own object scripts under JavaScriptCore and
// (Phase 2b) write the computed per-object state back into the scene. The runtime is
// built once, then ticked each frame; afterwards any thisObject/thisLayer field a script
// wrote is applied to the matching SceneObject (visible/alpha/origin/scale/parallaxDepth).
// Build now-playing media state from live NowPlaying / SCENE_MEDIA_* and deliver it to the JS scripts as
// mediaPropertiesChanged / mediaPlaybackChanged / mediaThumbnailChanged — only when the state
// changes (tracked via scene.lastMediaSignature). This drives the author's media UI (cover
// panel expand, clock reposition, theme color). Order matters: properties, then playback, then thumbnail LAST — the
// cover placeholder's show() fires from mediaThumbnailChanged once state is already PLAYING.
static std::string artworkFileSignature(const std::string& path) {
    if (path.empty()) return {};
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return path;
    const std::string statKey = std::to_string((long long)st.st_mtimespec.tv_sec) + ":" +
                                std::to_string((long long)st.st_mtimespec.tv_nsec) + ":" +
                                std::to_string((long long)st.st_size);
    struct CachedSignature {
        std::string statKey;
        std::string signature;
    };
    static std::mutex mtx;
    static std::unordered_map<std::string, CachedSignature> cache;
    {
        std::lock_guard<std::mutex> lk(mtx);
        auto it = cache.find(path);
        if (it != cache.end() && it->second.statKey == statKey) {
            return it->second.signature;
        }
    }

    std::string signature = path + ":" + statKey;
    @autoreleasepool {
        NSString* nsPath = [NSString stringWithUTF8String:path.c_str()];
        NSData* data = nsPath ? [NSData dataWithContentsOfFile:nsPath
                                                       options:NSDataReadingMappedIfSafe
                                                         error:nil] : nil;
        if (data) {
            const uint8_t* bytes = static_cast<const uint8_t*>(data.bytes);
            const size_t len = static_cast<size_t>(data.length);
            uint64_t hash = 1469598103934665603ULL;
            for (size_t i = 0; i < len; ++i) {
                hash ^= bytes[i];
                hash *= 1099511628211ULL;
            }
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%016llx",
                          static_cast<unsigned long long>(hash));
            signature = path + ":" + std::to_string((long long)st.st_size) + ":" + buf;
        }
    }
    {
        std::lock_guard<std::mutex> lk(mtx);
        cache[path] = CachedSignature{statKey, signature};
    }
    return signature;
}

static ScriptSharedColorInputs resolveArtworkColorInputsFromPath(const std::string& path,
                                                                 const char* debugLabel) {
    if (path.empty() || path[0] != '/') return {};
    const std::string key = artworkFileSignature(path);
    if (key.empty() || key == path) return {};
    struct CachedPalette {
        bool ok = false;
        ScriptSharedColorInputs colors;
    };
    static std::mutex mtx;
    static std::unordered_map<std::string, CachedPalette> cache;
    {
        std::lock_guard<std::mutex> lk(mtx);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second.ok ? it->second.colors : ScriptSharedColorInputs{};
    }

    glm::vec3 primary(1.0f), secondary(0.0f), tertiary(1.0f);
    CachedPalette result;
    result.ok = extractExternalArtworkColors(path, primary, secondary, tertiary);
    if (result.ok) {
        result.colors.primary = primary;
        result.colors.secondary = secondary;
        result.colors.tertiary = tertiary;
    }
    {
        std::lock_guard<std::mutex> lk(mtx);
        cache[key] = result;
    }
    if (envFlag("SCENE_MEDIA_DEBUG", false)) {
        static std::string lastLogKey;
        const std::string logKey = std::string(debugLabel ? debugLabel : "art") + "|" + key;
        if (logKey != lastLogKey) {
            lastLogKey = logKey;
            sLog.out("[MediaDbg] colors ", debugLabel ? debugLabel : "art", "=", path,
                     " ok=", result.ok ? 1 : 0,
                     result.ok ? " primary=" : "",
                     result.ok ? std::to_string(primary.r) + "," + std::to_string(primary.g) + "," + std::to_string(primary.b) : "");
        }
    }
    return result.ok ? result.colors : ScriptSharedColorInputs{};
}

static ScriptSharedColorInputs resolveEnvMediaArtworkColorInputs() {
    auto envStr = [](const char* k) -> std::string { const char* v = std::getenv(k); return v ? std::string(v) : std::string(); };
    if (!playbackStateExpandsMediaUi(envStr("SCENE_MEDIA_PLAYBACK"))) return {};
    if (!envStr("SCENE_MEDIA_PRIMARY_COLOR").empty()) return {};
    return resolveArtworkColorInputsFromPath(envStr("SCENE_MEDIA_THUMBNAIL"), "envThumb");
}

static ScriptSharedColorInputs resolveLiveMediaArtworkColorInputs(const NowPlayingSnapshot& np) {
    if (!nowPlayingMediaUiActive(np) || np.thumbnailPath.empty()) return {};
    return resolveArtworkColorInputsFromPath(np.thumbnailPath, "liveThumb");
}

static ScriptSharedColorInputs resolveNativeMediaArtworkColorInputs() {
    const NowPlayingSnapshot np = nowPlaying().get();
    if (nowPlayingMediaUiActive(np) && !np.hasColors) {
        if (const auto live = resolveLiveMediaArtworkColorInputs(np); live.primary) return live;
    }
    return resolveEnvMediaArtworkColorInputs();
}

// Debug-only: drive the live now-playing (np) code path from headless so the media UI can be
// validated without a real Apple Music/Spotify poll. Mirrors what MacApp's NPPollOnce publishes
// (active + thumbnail + main.mm-equivalent extracted colors). Default OFF; like SCENE_FAKE_CLOCK.
static void maybeInjectFakeNowPlaying(float sceneTimeSeconds) {
    static const bool kFake = envFlag("SCENE_FAKE_NOWPLAYING", false);
    if (!kFake) return;
    auto envStr = [](const char* k) -> std::string { const char* v = std::getenv(k); return v ? std::string(v) : std::string(); };
    // SCENE_FAKE_NOWPLAYING_START_AT=<sec>: keep the player absent until this scene time so the
    // mid-session play edge (user presses play while the wallpaper is already running — the live
    // entry-animation scenario) can be exercised headlessly, like STOP_AT for the pause edge.
    static const float startAt = envFloatValue("SCENE_FAKE_NOWPLAYING_START_AT").value_or(-1.0f);
    if (startAt >= 0.0f && sceneTimeSeconds < startAt) {
        // Inject an ACTIVE but stopped player (not an absent snapshot): np.active must be true
        // or the SCENE_MEDIA_* env vars used to describe the upcoming track would open the
        // env-media fallback path and expand the UI before the start edge.
        NowPlayingSnapshot stopped;
        stopped.active = true;
        stopped.playback = "stopped";
        nowPlaying().set(stopped);
        return;
    }
    NowPlayingSnapshot snap;
    snap.active = true;
    const std::string pb = envStr("SCENE_MEDIA_PLAYBACK");
    snap.playback = pb.empty() ? std::string("playing") : pb;
    // SCENE_FAKE_NOWPLAYING_STOP_AT=<sec>: flip to paused after this scene time so the stop/collapse
    // transition can be exercised headlessly (reveal completes, then the reverse animation collapses).
    static const float stopAt = envFloatValue("SCENE_FAKE_NOWPLAYING_STOP_AT").value_or(-1.0f);
    if (stopAt >= 0.0f && sceneTimeSeconds >= stopAt) snap.playback = "paused";
    // SCENE_FAKE_NOWPLAYING_RESTART_AT=<sec>: resume playing after STOP_AT so the
    // play -> pause -> REPLAY cycle (the user's everyday toggle) can be exercised headlessly.
    static const float restartAt = envFloatValue("SCENE_FAKE_NOWPLAYING_RESTART_AT").value_or(-1.0f);
    if (restartAt >= 0.0f && sceneTimeSeconds >= restartAt) snap.playback = pb.empty() ? "playing" : pb;
    // SCENE_FAKE_NOWPLAYING_STOPPED_AT=<sec>: playback STOPS (player still running, nothing
    // playing) so the instant default-cover swap on STOP can be exercised, distinct from the
    // paused edge. Injects ACTIVE+stopped — an inactive snapshot would hand control back to the
    // SCENE_MEDIA_* env fallback used to describe the track (the cont.45 START_AT lesson).
    static const float stoppedAt = envFloatValue("SCENE_FAKE_NOWPLAYING_STOPPED_AT").value_or(-1.0f);
    if (stoppedAt >= 0.0f && sceneTimeSeconds >= stoppedAt) {
        NowPlayingSnapshot stopped;
        stopped.active = true;
        stopped.playback = "stopped";
        nowPlaying().set(stopped);
        return;
    }
    snap.title = envStr("SCENE_MEDIA_TITLE");
    snap.artist = envStr("SCENE_MEDIA_ARTIST");
    snap.album = envStr("SCENE_MEDIA_ALBUM");
    snap.durationSeconds = std::max(0.0f, envFloatValue("SCENE_MEDIA_DURATION").value_or(0.0f));
    const float defaultPosition = std::max(0.0f, sceneTimeSeconds - std::max(0.0f, startAt));
    snap.positionSeconds = std::max(0.0f, envFloatValue("SCENE_MEDIA_POSITION").value_or(defaultPosition));
    if (snap.durationSeconds > 0.0) {
        snap.positionSeconds = std::min(snap.positionSeconds, snap.durationSeconds);
    }
    // Prefer the fake-specific artwork var: it lets the inactive phases (START_AT pre-phase,
    // STOPPED_AT player-quit) stay clean of the SCENE_MEDIA_* env fallback paths entirely.
    std::string thumb = envStr("SCENE_FAKE_NOWPLAYING_THUMBNAIL");
    if (thumb.empty()) thumb = envStr("SCENE_MEDIA_THUMBNAIL");
    if (!thumb.empty()) {
        snap.hasThumbnail = true;
        snap.thumbnailPath = thumb;
        glm::vec3 p(1.0f), s(0.0f), t(1.0f);
        if (extractExternalArtworkColors(thumb, p, s, t)) {
            snap.hasColors = true;
            snap.primaryColor[0] = p.x; snap.primaryColor[1] = p.y; snap.primaryColor[2] = p.z;
            snap.secondaryColor[0] = s.x; snap.secondaryColor[1] = s.y; snap.secondaryColor[2] = s.z;
            snap.tertiaryColor[0] = t.x; snap.tertiaryColor[1] = t.y; snap.tertiaryColor[2] = t.z;
        }
    }
    nowPlaying().set(snap);
}

static std::string mediaColorSignature(const MediaEventData& d) {
    if (!d.hasColors) return "colors=0";
    char buf[192];
    std::snprintf(buf, sizeof(buf),
                  "colors=1:%.4f,%.4f,%.4f:%.4f,%.4f,%.4f:%.4f,%.4f,%.4f",
                  d.primaryColor.x, d.primaryColor.y, d.primaryColor.z,
                  d.secondaryColor.x, d.secondaryColor.y, d.secondaryColor.z,
                  d.tertiaryColor.x, d.tertiaryColor.y, d.tertiaryColor.z);
    return std::string(buf);
}

static std::string mediaTimelineSignature(const MediaEventData& d) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "timeline=%d:%.3f:%.3f",
                  d.timelineEnabled ? 1 : 0,
                  d.timelinePosition,
                  d.timelineDuration);
    return std::string(buf);
}

static std::string scriptSharedColorDebugSnapshot(WEScriptRuntime* rt) {
    if (!rt) return {};
    return rt->evalScript(
        "(function(){"
        "function f(v){return v&&typeof v==='object'?"
        "[Number(v.x).toFixed(3),Number(v.y).toFixed(3),Number(v.z).toFixed(3)].join(','):'nil';}"
        "if(!globalThis.shared)return 'shared=nil';"
        "return 'mText='+f(shared.mTextColor)+' textAni='+f(shared.textColorAni)+"
        "' mMixed='+f(shared.mMixedColor)+' mixedAni='+f(shared.mixedColorAni)+"
        "' mBg='+f(shared.mBgColor)+' bgAni='+f(shared.bgColorAni)+"
        "' b='+shared.b+' c='+shared.c+' mafeia='+shared.mafeia+' mafeib='+shared.mafeib;"
        "})()");
}

static void fillFallbackMediaEventColors(const ScriptSharedState& sharedState, MediaEventData& d) {
    if (!d.hasThumbnail || d.hasColors) return;
    if (sharedState.active) {
        d.primaryColor = ScriptVec3(sharedState.textColor.x, sharedState.textColor.y, sharedState.textColor.z);
        d.secondaryColor = ScriptVec3(sharedState.mixedColor.x, sharedState.mixedColor.y, sharedState.mixedColor.z);
        d.tertiaryColor = ScriptVec3(sharedState.backgroundColor.x, sharedState.backgroundColor.y, sharedState.backgroundColor.z);
    } else {
        d.primaryColor = ScriptVec3(0.85, 0.85, 0.85);
        d.secondaryColor = ScriptVec3(0.65, 0.65, 0.65);
        d.tertiaryColor = ScriptVec3(0.75, 0.75, 0.75);
    }
    d.hasColors = true;
}

static double mediaEventLuminance(const ScriptVec3& c) {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

static void fillMediaEventReadableColors(const ScriptSharedState& sharedState, MediaEventData& d) {
    if (sharedState.active) {
        d.textColor = ScriptVec3(sharedState.textColor.x, sharedState.textColor.y, sharedState.textColor.z);
    } else if (d.hasColors) {
        const double bgLum = mediaEventLuminance(d.primaryColor);
        d.textColor = (bgLum < 0.5) ? ScriptVec3(1.0, 1.0, 1.0) : ScriptVec3(0.0, 0.0, 0.0);
    } else {
        d.textColor = ScriptVec3(1.0, 1.0, 1.0);
    }
    const double contrastLum = mediaEventLuminance(d.hasColors ? d.primaryColor : d.textColor);
    d.highContrastColor = (contrastLum < 0.5) ? "white" : "black";
}

static void dispatchMediaEventsFromEnv(SceneRuntime& scene, const ScriptSharedState& sharedState,
                                       float timeSeconds) {
    if (!scene.scriptRuntime) return;
    auto envStr = [](const char* k) -> std::string { const char* v = std::getenv(k); return v ? std::string(v) : std::string(); };
    auto envMediaThumbnailPresent = [&]() -> bool {
        std::string ht = envStr("SCENE_MEDIA_HAS_THUMBNAIL");
        std::transform(ht.begin(), ht.end(), ht.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return ht == "1" || ht == "true" || ht == "yes" || ht == "on" ||
               !envStr("SCENE_MEDIA_THUMBNAIL").empty() ||
               !envStr("SCENE_MEDIA_THUMBNAIL_TEXTURE").empty() ||
               !envStr("SCENE_MEDIA_PREVIOUS_THUMBNAIL_TEXTURE").empty();
    };
    // Prefer the live now-playing state (AppleScript poll); fall back to SCENE_MEDIA_* for tests.
    const NowPlayingSnapshot np = nowPlaying().get();
    const std::string envPlayback = envStr("SCENE_MEDIA_PLAYBACK");
    const bool hasEnvPlayback = !envPlayback.empty();
    const bool liveMediaActive = nowPlayingMediaActive(np);
    const bool envMediaActive = !np.active && envMediaThumbnailPresent() &&
                                playbackStateHasCurrentMedia(envPlayback);
    const bool liveMediaUiActive = nowPlayingMediaUiActive(np);
    const bool envMediaUiActive = !np.active && envMediaThumbnailPresent() &&
                                  playbackStateExpandsMediaUi(envPlayback);
    std::string playback = normalizedPlaybackState(np.active ? np.playback : envPlayback);
    if (playback.empty() && (liveMediaActive || envMediaActive)) {
        playback = "playing";
    }
    const bool liveMediaUiInactive = np.active && !liveMediaUiActive;
    const bool envMediaUiInactive = !np.active && hasEnvPlayback && !envMediaUiActive;
    if ((liveMediaUiInactive || envMediaUiInactive) && scene.lastMediaSignature.empty()) {
        // If the wallpaper starts while the player is already paused/stopped, Wallpaper Engine
        // leaves author defaults intact. Sending an initial thumbnail(false) event would hide
        // media's default background via the scene's mediaThumbnailChanged handlers. Once the
        // wallpaper has seen a playing event, paused must still be delivered as PAUSED below
        // instead of being rewritten into STOPPED at the host layer.
        return;
    }
    if ((liveMediaUiInactive || envMediaUiInactive) &&
        !playbackStateHasCurrentMedia(playback)) {
        playback = "stopped";
    } else if (!np.active && !hasEnvPlayback && !envMediaUiActive && !scene.lastMediaSignature.empty()) {
        // A live player disappeared/stopped after having driven the UI; send one stopped
        // transition so the author's hide() path can run instead of leaving the panel open.
        playback = "stopped";
    }
    if (playback.empty()) return;  // no media source active → leave scripts in their no-media state
    MediaEventData d;
    if (playback == "playing" || playback == "1") d.playbackState = 1;
    else if (playback == "paused") d.playbackState = 2;
    else d.playbackState = 0;  // stopped / unknown
    const bool liveMediaDataActive = np.active && nowPlayingMediaActive(np) &&
                                     playbackStateHasCurrentMedia(playback);
    const bool envMediaDataActive = !np.active && envMediaThumbnailPresent() &&
                                    playbackStateHasCurrentMedia(envPlayback);
    // WE keeps hasThumbnail TRUE while paused (artwork persists; user-confirmed: pause keeps
    // the album cover, only STOP swaps to the default cover instantly). Follow the DATA
    // predicate, not the UI predicate, so the paused edge produces no thumbnail event.
    if (np.active) {
        d.hasThumbnail = liveMediaDataActive;
        if (liveMediaDataActive) {
            d.title = np.title; d.artist = np.artist; d.album = np.album;
            d.timelineDuration = std::max(0.0, np.durationSeconds);
            d.timelinePosition = std::max(0.0, np.positionSeconds);
        }
    } else {
        d.hasThumbnail = envMediaDataActive;
        if (envMediaDataActive) {
            d.title = envStr("SCENE_MEDIA_TITLE");
            d.artist = envStr("SCENE_MEDIA_ARTIST");
            d.album = envStr("SCENE_MEDIA_ALBUM");
            d.timelineDuration = std::max(0.0f, envFloatValue("SCENE_MEDIA_DURATION").value_or(0.0f));
            d.timelinePosition = std::max(0.0f, envFloatValue("SCENE_MEDIA_POSITION").value_or(0.0f));
        }
    }
    d.timelineEnabled = liveMediaDataActive || envMediaDataActive;
    if (d.timelineDuration > 0.0) {
        d.timelinePosition = std::min(d.timelinePosition, d.timelineDuration);
    }
    auto parseVec3 = [](const std::string& s, ScriptVec3& out) -> bool {
        return !s.empty() && std::sscanf(s.c_str(), "%lf %lf %lf", &out.x, &out.y, &out.z) == 3;
    };
    d.hasColors = envMediaUiActive && parseVec3(envStr("SCENE_MEDIA_PRIMARY_COLOR"), d.primaryColor);
    if (envMediaUiActive) parseVec3(envStr("SCENE_MEDIA_SECONDARY_COLOR"), d.secondaryColor);
    if (envMediaUiActive) parseVec3(envStr("SCENE_MEDIA_TERTIARY_COLOR"), d.tertiaryColor);
    if (!d.hasColors && envMediaUiActive) {
        const ScriptSharedColorInputs colors = resolveEnvMediaArtworkColorInputs();
        if (colors.primary) {
            const glm::vec3 p = *colors.primary;
            const glm::vec3 s = colors.secondary.value_or(p);
            const glm::vec3 t = colors.tertiary.value_or(s);
            d.primaryColor = ScriptVec3(p.x, p.y, p.z);
            d.secondaryColor = ScriptVec3(s.x, s.y, s.z);
            d.tertiaryColor = ScriptVec3(t.x, t.y, t.z);
            d.hasColors = true;
        }
    }
    if (!d.hasColors && liveMediaUiActive && np.hasColors) {
        d.primaryColor = ScriptVec3(np.primaryColor[0], np.primaryColor[1], np.primaryColor[2]);
        d.secondaryColor = ScriptVec3(np.secondaryColor[0], np.secondaryColor[1], np.secondaryColor[2]);
        d.tertiaryColor = ScriptVec3(np.tertiaryColor[0], np.tertiaryColor[1], np.tertiaryColor[2]);
        d.hasColors = true;
    }
    if (!d.hasColors && liveMediaUiActive) {
        const ScriptSharedColorInputs colors = resolveLiveMediaArtworkColorInputs(np);
        if (colors.primary) {
            const glm::vec3 p = *colors.primary;
            const glm::vec3 s = colors.secondary.value_or(p);
            const glm::vec3 t = colors.tertiary.value_or(s);
            d.primaryColor = ScriptVec3(p.x, p.y, p.z);
            d.secondaryColor = ScriptVec3(s.x, s.y, s.z);
            d.tertiaryColor = ScriptVec3(t.x, t.y, t.z);
            d.hasColors = true;
        }
    }
    fillFallbackMediaEventColors(sharedState, d);
    fillMediaEventReadableColors(sharedState, d);
    const std::string thumbSig = np.active ? artworkFileSignature(np.thumbnailPath) :
                                 artworkFileSignature(envStr("SCENE_MEDIA_THUMBNAIL"));
    const std::string playbackSig = playback;
    const std::string propertiesSig = d.title + "|" + d.artist + "|" + d.album;
    const std::string thumbnailSig = std::string(d.hasThumbnail ? "1" : "0") + "|" +
                                     thumbSig + "|" + mediaColorSignature(d);
    const std::string timelineSig = mediaTimelineSignature(d);
    const std::string statusSig = d.timelineEnabled ? "enabled=1" : "enabled=0";
    const std::string sig = playbackSig + "|" + (d.hasThumbnail ? "1" : "0") + "|" +
                            propertiesSig + "|" + thumbSig + "|" + mediaColorSignature(d) + "|" +
                            timelineSig + "|" + statusSig;
    if (sig == scene.lastMediaSignature) return;
    const bool firstMediaDispatch = scene.lastMediaSignature.empty();
    const bool playbackChanged = firstMediaDispatch ||
                                 playbackSig != scene.lastMediaPlaybackSignature;
    const bool propertiesChanged = firstMediaDispatch ||
                                   propertiesSig != scene.lastMediaPropertiesSignature;
    const bool timelineChanged = d.timelineEnabled && d.timelineDuration > 0.0 &&
                                 (firstMediaDispatch ||
                                  timelineSig != scene.lastMediaTimelineSignature);
    const bool statusChanged = firstMediaDispatch ||
                               statusSig != scene.lastMediaStatusSignature;
    auto artworkIdentityFromThumbnailSignature = [](const std::string& sig) -> std::string {
        const size_t first = sig.find('|');
        if (first == std::string::npos) return {};
        const size_t second = sig.find('|', first + 1);
        if (second == std::string::npos || second <= first + 1) return {};
        return sig.substr(first + 1, second - first - 1);
    };
    const bool thumbnailChangedRaw = firstMediaDispatch ||
                                     thumbnailSig != scene.lastMediaThumbnailSignature;
    // Legacy A/B hook for the old pause-as-thumbnail(false) bridge. The current WE-faithful
    // semantics keep artwork data on pause and swap only on STOP.
    const bool suppressThumbnailChangedForUiCollapse =
        envFlag("SCENE_MEDIA_SUPPRESS_PAUSED_THUMB", false) &&
        thumbnailChangedRaw &&
        !firstMediaDispatch &&
        !d.hasThumbnail &&
        playbackStateHasCurrentMedia(playback) &&
        !thumbSig.empty() &&
        thumbSig == artworkIdentityFromThumbnailSignature(scene.lastMediaThumbnailSignature);
    // Pausing the same current track keeps the artwork, so it must not dispatch
    // mediaThumbnailChanged. `thumbnailSig` includes colors; pause intentionally swaps the
    // folded capsule back to the authored/default palette via setBasicColor() below, and that
    // color-signature change alone must not re-enter xy's mediaThumbnailChanged handler. If it
    // does, xy runs hide() from mediaPlaybackChanged(paused) and immediately show() from
    // mediaThumbnailChanged(hasThumbnail=true), leaving stale frame-60 slots for replay.
    const bool pausedEdgeWithMediaData =
        playbackChanged && d.playbackState == 2 && d.hasThumbnail;
    const bool pausedEdgeSameArtwork =
        pausedEdgeWithMediaData &&
        !thumbSig.empty() &&
        thumbSig == artworkIdentityFromThumbnailSignature(scene.lastMediaThumbnailSignature);
    const bool suppressThumbnailChangedForPausedData =
        thumbnailChangedRaw &&
        !firstMediaDispatch &&
        pausedEdgeSameArtwork;
    // REPLAY edge with the SAME artwork: the paused edge suppressed the same-artwork
    // mediaThumbnailChanged(hasThumbnail=true) edge and kept the signature, so resuming the same
    // track produces no thumbnail edge at all. But the paused path ran the author's
    // setBasicColor() (default palette), and the album palette only re-applies through the
    // palette script's mediaThumbnailChanged -> mTextColorUpdate ->
    // mPlayTextUpdateAni wipe chain. Without a forced edge here the clock/date stay at the
    // default color on every second+ playback (user-reported). Title/artist survive because
    // their constants read the shared color globals continuously; the clock applies color only
    // at the wipe animation event.
    const bool forceThumbnailReplayOnResume =
        playbackChanged &&
        d.playbackState == 1 &&
        d.hasThumbnail &&
        !thumbnailChangedRaw &&
        scene.mediaScriptAnimationHadPlayback;
    const bool thumbnailChanged =
        (thumbnailChangedRaw &&
         !suppressThumbnailChangedForUiCollapse &&
         !suppressThumbnailChangedForPausedData) ||
        forceThumbnailReplayOnResume;
    scene.lastMediaSignature = sig;
    scene.lastMediaPlaybackSignature = playbackSig;
    scene.lastMediaPropertiesSignature = propertiesSig;
    scene.lastMediaTimelineSignature = timelineSig;
    scene.lastMediaStatusSignature = statusSig;
    if (!suppressThumbnailChangedForUiCollapse &&
        !suppressThumbnailChangedForPausedData) {
        scene.lastMediaThumbnailSignature = thumbnailSig;
    }
    if (playbackChanged) {
        // Primary media-edge owner: JS dispatch sees normalized live/env signatures first.
        // appendMediaScriptAnimationRoots() has a matching fallback for legacy native-root
        // paths that observe playback state without a fresh JS media event.
        if (d.playbackState == 1 && d.hasThumbnail) {
            if (!scene.mediaScriptAnimationPlaying) {
                scene.mediaScriptAnimationPlaying = true;
                scene.mediaScriptAnimationStartTime = std::max(0.0f, timeSeconds);
            }
            scene.mediaScriptAnimationHadPlayback = true;
        } else if (scene.mediaScriptAnimationPlaying || scene.mediaScriptAnimationHadPlayback) {
            scene.mediaScriptAnimationPlaying = false;
            scene.mediaScriptAnimationStopTime = std::max(0.0f, timeSeconds);
        }
    }
    int n1 = 0;
    int n2 = 0;
    int n3 = 0;
    int n4 = 0;
    int n5 = 0;
    // Keep the initial WE-observed ordering, but do not replay thumbnail-driven cover/text
    // transitions for later playback-only or title-only changes.
    if (propertiesChanged) n1 = scene.scriptRuntime->dispatchMediaEvent("mediaPropertiesChanged", d);
    if (playbackChanged) n2 = scene.scriptRuntime->dispatchMediaEvent("mediaPlaybackChanged", d);
    if (timelineChanged) n4 = scene.scriptRuntime->dispatchMediaEvent("mediaTimelineChanged", d);
    if (statusChanged) n5 = scene.scriptRuntime->dispatchMediaEvent("mediaStatusChanged", d);
    if (thumbnailChanged) n3 = scene.scriptRuntime->dispatchMediaEvent("mediaThumbnailChanged", d);
    if (thumbnailChanged && d.hasThumbnail) {
        // Epoch for restartOnMediaThumbnail constant animations (cover crossfade replay).
        scene.lastMediaThumbnailEventTime = timeSeconds;
    }
    // Paused edge with media data persisting (no thumbnail event fires by design): xy's folded
    // capsule returns to the author's default palette via shared.setBasicColor() (user-approved
    // cont.36-42 behavior; in WE the close chain restores it). The resume edge re-applies the
    // album palette through forceThumbnailReplayOnResume. No-op for wallpapers that do not
    // define setBasicColor (media).
    if (suppressThumbnailChangedForUiCollapse || pausedEdgeWithMediaData) {
        scene.scriptRuntime->evalScript(
            "try{if(globalThis.shared&&typeof shared.setBasicColor==='function')"
            "shared.setBasicColor();}catch(e){}");
    }
    if (n3 > 0 && d.hasThumbnail && d.hasColors) {
        scene.scriptRuntime->evalScript(
            "try{if(globalThis.shared&&shared.eventDispatcher&&shared.Event)"
            "shared.eventDispatcher.dispatchEventToAll(new shared.Event('mRefreshTextColor'));}"
            "catch(e){}");
    }
    if (std::getenv("SCENE_JS_ANIM_DEBUG")) {
        sLog.out("[media] dispatched sig='", sig, "' handlers props=", n1, " playback=", n2, " timeline=", n4,
                 " status=", n5, " thumb=", n3,
                 " changed props=", propertiesChanged ? 1 : 0,
                 " playback=", playbackChanged ? 1 : 0,
                 " timeline=", timelineChanged ? 1 : 0,
                 " status=", statusChanged ? 1 : 0,
                 " thumb=", thumbnailChanged ? 1 : 0,
                 " suppressThumbCollapse=", suppressThumbnailChangedForUiCollapse ? 1 : 0,
                 " suppressThumbPaused=", suppressThumbnailChangedForPausedData ? 1 : 0,
                 " state=", d.playbackState, " hasThumb=", (int)d.hasThumbnail,
                 " timelineEnabled=", d.timelineEnabled ? 1 : 0,
                 " position=", d.timelinePosition, " duration=", d.timelineDuration,
                 " hasColors=", (int)d.hasColors);
        sLog.out("[media] shared after dispatch ", scriptSharedColorDebugSnapshot(scene.scriptRuntime.get()));
        const auto& errs = scene.scriptRuntime->errors();
        const size_t begin = errs.size() > 6 ? errs.size() - 6 : 0;
        for (size_t i = begin; i < errs.size(); ++i) sLog.out("[media] recent script error ", errs[i]);
    }
}

static void pushSharedColorsToRuntime(SceneRuntime& scene, const ScriptSharedState& sharedState) {
    if (!scene.scriptRuntime || !sharedState.active) return;
    scene.scriptRuntime->setSharedColors(
        ScriptVec3(sharedState.backgroundColor.x, sharedState.backgroundColor.y, sharedState.backgroundColor.z),
        ScriptVec3(sharedState.borderColor.x, sharedState.borderColor.y, sharedState.borderColor.z),
        ScriptVec3(sharedState.textColor.x, sharedState.textColor.y, sharedState.textColor.z),
        ScriptVec3(sharedState.mixedColor.x, sharedState.mixedColor.y, sharedState.mixedColor.z));
}

static std::optional<bool> envFlagOverride(const char* name) {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return std::nullopt;
    std::string v(raw);
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return v == "1" || v == "true" || v == "yes" || v == "on";
}

static bool sceneHasMediaRevealScripts(const SceneRuntime& scene) {
    for (const auto& cs : scene.capturedScripts) {
        const std::string& s = cs.source;
        if (s.find("mediaThumbnailChanged") != std::string::npos ||
            s.find("mediaPlaybackChanged") != std::string::npos ||
            s.find("mediaPropertiesChanged") != std::string::npos ||
            s.find("mPlayTextUpdateAni") != std::string::npos) {
            return true;
        }
    }
    return false;
}

static bool sceneHasMediaScriptAnimationRoots(const SceneRuntime& scene) {
    // Static capability check for the author's media scheduler scripts. This deliberately
    // does not inspect live NowPlaying / SCENE_MEDIA_* state: slot priority must not change
    // merely because music is playing in the background while a non-media scene renders.
    if (auto override = envFlagOverride("SCENE_JS_COVER_REVEAL"); override && !*override) {
        return false;
    }
    return sceneHasMediaRevealScripts(scene);
}

static bool sceneJsCoverRevealActive(const SceneRuntime& scene) {
    if (auto override = envFlagOverride("SCENE_JS_COVER_REVEAL")) {
        return *override;
    }
    return sceneHasMediaRevealScripts(scene);
}

static bool mediaNativeRootsEnabledForScene(const SceneRuntime& scene) {
    const bool jsOwnsMediaReveal = sceneJsCoverRevealActive(scene);
    if (auto override = envFlagOverride("SCENE_MEDIA_NATIVE_ROOTS")) {
        return jsOwnsMediaReveal ? *override : true;
    }
    // xy's captured CAniClass scheduler owns the real mStart/mStartB media reveal chain.
    // Rebuilding those roots natively in parallel can sample the close root immediately on
    // pause, making the clock/date snap to the collapsed center before the JS close runs.
    return !jsOwnsMediaReveal;
}

static bool rendererMediaIntegrationActive() {
    const NowPlayingSnapshot np = nowPlaying().get();
    return mediaUiActiveFromNowPlayingOrEnv(np);
}

static bool rendererMediaSignatureStopped(const SceneRuntime& scene) {
    return scene.lastMediaSignature.rfind("stopped|", 0) == 0;
}

static void appendMediaScriptAnimationRoots(SceneRuntime& scene,
                                            std::vector<ScriptAnimationRootEvent>& roots,
                                            float timeSeconds) {
    const bool playing = rendererMediaIntegrationActive();
    // This mirrors dispatchMediaEventsFromEnv()'s playback-edge bookkeeping for legacy/no-event
    // paths that still rely on native mStart/mStartB roots. The event dispatcher remains the
    // precise owner for live media signatures; this fallback keeps collapse windows and native
    // roots coherent when no JS media event fires on the current frame.
    if (playing && !scene.mediaScriptAnimationPlaying) {
        scene.mediaScriptAnimationPlaying = true;
        scene.mediaScriptAnimationHadPlayback = true;
        scene.mediaScriptAnimationStartTime = std::max(0.0f, timeSeconds);
    } else if (!playing && scene.mediaScriptAnimationPlaying) {
        scene.mediaScriptAnimationPlaying = false;
        scene.mediaScriptAnimationStopTime = std::max(0.0f, timeSeconds);
    }

    if (!mediaNativeRootsEnabledForScene(scene)) {
        return;
    }

    auto append = [&](const char* name, float t, bool truthyData = false) {
        roots.push_back(ScriptAnimationRootEvent{name, t, truthyData});
    };

    if (scene.mediaScriptAnimationPlaying) {
        const float t = scene.mediaScriptAnimationStartTime;
        append("mStart", t);
        // When the captured JavaScript media scheduler is active, real media callbacks are
        // dispatched by dispatchMediaEventsFromEnv() on signature changes. Re-inserting those
        // callback names into the static animation graph every frame keeps xy's eventDispatcher
        // update-wipe constants alive even while the JS timeline owns the same passes.
        if (!sceneJsCoverRevealActive(scene)) {
            // Legacy/no-JS path: keep the payload-bearing roots so dispatchEventToAll chains
            // parsed from the callbacks can drive color/text update wipes from the playback edge.
            append("mediaThumbnailChanged", t, true);
            append("mediaPropertiesChanged", t, true);
        }
    } else if (scene.mediaScriptAnimationHadPlayback) {
        append("mStartB", scene.mediaScriptAnimationStopTime);
    }
}

// Read-back can be A/B'd via SCENE_JS_RUNTIME_APPLY=0. With the flag OFF the whole thing
// is a no-op (capturedScripts is empty for scenes without scripts).
static double puppetLayerFrameCount(const SceneObject& obj,
                                    const SceneObject::PuppetAnimationLayer& layer) {
    if (!obj.puppetController || layer.animation < 0) return 0.0;
    return static_cast<double>(obj.puppetController->animationFrameCount(layer.animation));
}

static void seedScriptPuppetAnimationLayers(SceneRuntime& scene, WEScriptRuntime& runtime) {
    for (const auto& obj : scene.objects) {
        if (obj.puppetAnimationLayers.empty()) continue;
        auto rit = scene.jsRuntimeObjId.find(obj.id);
        if (rit == scene.jsRuntimeObjId.end()) continue;
        std::vector<ScriptPuppetAnimationLayerState> layers;
        layers.reserve(obj.puppetAnimationLayers.size());
        for (const auto& layer : obj.puppetAnimationLayers) {
            ScriptPuppetAnimationLayerState state;
            state.id = layer.id;
            state.name = layer.name;
            state.frameCount = puppetLayerFrameCount(obj, layer);
            state.fps = obj.puppetController
                ? obj.puppetController->animationFPS(layer.animation)
                : 0.0;
            state.duration = obj.puppetController
                ? obj.puppetController->animationDuration(layer.animation)
                : 0.0;
            state.frame = std::clamp((double)layer.initialProgress, 0.0, 1.0) * state.frameCount;
            state.rate = layer.rate;
            state.blend = layer.blend;
            state.visible = layer.visible;
            const auto playbackMode = obj.puppetController
                ? obj.puppetController->animationPlaybackMode(layer.animation)
                : WallpaperEngine::Data::Model::PuppetPlaybackMode::Loop;
            if (playbackMode == WallpaperEngine::Data::Model::PuppetPlaybackMode::PingPong) {
                state.playbackMode = ScriptPuppetAnimationLayerState::PlaybackMode::Mirror;
            } else if (playbackMode == WallpaperEngine::Data::Model::PuppetPlaybackMode::Once) {
                state.playbackMode = ScriptPuppetAnimationLayerState::PlaybackMode::Single;
            }
            layers.push_back(std::move(state));
        }
        runtime.seedPuppetAnimationLayers(rit->second, layers);
    }
}

static void applyScriptPuppetAnimationLayerReadback(SceneRuntime& scene) {
    if (!scene.scriptRuntime) return;
    for (auto& obj : scene.objects) {
        if (obj.puppetAnimationLayers.empty()) continue;
        auto rit = scene.jsRuntimeObjId.find(obj.id);
        if (rit == scene.jsRuntimeObjId.end()) continue;
        const ScriptObjectState& state = scene.scriptRuntime->objectState(rit->second);
        const size_t n = std::min(obj.puppetAnimationLayers.size(), state.puppetLayers.size());
        bool consumedFrameDirty = false;
        for (size_t i = 0; i < n; ++i) {
            const auto& src = state.puppetLayers[i];
            auto& dst = obj.puppetAnimationLayers[i];
            // Once a JS runtime exists it owns the AnimationLayer clock, so
            // getFrame(), setFrame(), play/pause/stop and the renderer all
            // observe the same bounded clock. The controller consumes the
            // exact frame-domain value without advancing a second time.
            dst.externallyDrivenClock = true;
            dst.requestedFrame = src.frame;
            ++dst.seekRevision;
            dst.seekDiscontinuous = src.frameDirty;
            if ((src.writeMask & ScriptPuppetAnimationLayerState::kWriteVisible) != 0) {
                dst.visible = src.visible;
            }
            if ((src.writeMask & ScriptPuppetAnimationLayerState::kWriteBlend) != 0) {
                dst.blend = (float)src.blend;
            }
            if ((src.writeMask & (ScriptPuppetAnimationLayerState::kWriteRate |
                                  ScriptPuppetAnimationLayerState::kWritePlayback)) != 0) {
                dst.rate = src.playing ? (float)src.rate : 0.0f;
            }
            if (src.frameDirty) {
                consumedFrameDirty = true;
            }
        }
        if (consumedFrameDirty) {
            scene.scriptRuntime->clearPuppetAnimationLayerFrameDirty(rit->second);
        }
    }
}

static void updatePuppetControllers(SceneRuntime& scene, float dtSeconds) {
    for (auto& obj : scene.objects) {
        if (obj.puppetController != nullptr) {
            obj.puppetController->setAnimationLayers(obj.puppetAnimationLayers);
            obj.puppetController->update(dtSeconds);
        }
    }
}

static void updatePuppetPhysics(SceneRuntime& scene,
                                const EvaluatedScene& evaluatedScene,
                                float dtSeconds) {
    for (auto& obj : scene.objects) {
        if (obj.puppetController == nullptr ||
            !obj.puppetController->usesBonePhysics()) {
            continue;
        }
        const EvaluatedLayerNode* node = evaluatedScene.findNode(obj.id);
        if (!node) continue;
        glm::mat3 objectWorld = node->transform.worldMatrixYUp;
        if (!node->transform.hasWorldMatrixYUp) {
            const float angle = sceneAngleRadians(
                node->transform.worldAnglesDeg.z);
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            objectWorld = glm::mat3(1.0f);
            objectWorld[0][0] = node->transform.worldScale.x * c;
            objectWorld[0][1] = node->transform.worldScale.x * s;
            objectWorld[1][0] = -node->transform.worldScale.y * s;
            objectWorld[1][1] = node->transform.worldScale.y * c;
            objectWorld[2][0] = node->transform.worldOrigin.x;
            objectWorld[2][1] = node->transform.worldOrigin.y;
        }
        obj.puppetController->updatePhysics(
            dtSeconds, objectWorld);
    }
}

static void updateScriptRuntime(SceneRuntime& scene, float timeSeconds, float dtSeconds,
                                const ScriptSharedState& sharedState,
                                const ScriptAnimationEventState* scriptAnimationEvents,
                                const glm::vec2& cursorViewportOrthoSize) {
    if (scene.capturedScripts.empty()) return;
    const bool debug = envFlag("SCENE_JS_RUNTIME_DEBUG", false);
    // SCENE_JS_COVER_REVEAL (explicit override) / media-auto reveal: off => legacy per-object getAnimation timelines
    // (frameCount keyed by bound property; readback drives origin/scale from the per-object
    // animFrame) == 5cc0ade. On => per-effect-pass keying for the media cover reveal.
    const bool kCoverReveal = sceneJsCoverRevealActive(scene);
    const bool preferActiveScriptSlotOverEvents =
        kCoverReveal ||
        sceneHasMediaScriptAnimationRoots(scene);
    // mediaScriptAnimationHadPlayback remains a one-way transition ratchet for appending mStartB
    // and for the stopped-media collapse window. It must not affect slot priority here; otherwise
    // the readback path would stay in media mode forever after one playback edge.
    if (!scene.scriptRuntime) {
        auto rt = std::make_shared<WEScriptRuntime>(kCoverReveal, kCoverReveal);
        if (!scene.userPropertiesJson.empty()) rt->setUserProperties(scene.userPropertiesJson);
        scene.jsRuntimeObjId.clear();
        auto ensureRuntimeObject = [&](int sceneId, const std::string& name) -> int {
            if (sceneId < 0) return -1;
            if (auto it = scene.jsRuntimeObjId.find(sceneId); it != scene.jsRuntimeObjId.end())
                return it->second;
            const int rObj = rt->registerObject(name);
            scene.jsRuntimeObjId.emplace(sceneId, rObj);
            return rObj;
        };
        for (const auto& obj : scene.objects) {
            ensureRuntimeObject(obj.id, obj.name);
        }
        for (const auto& model : scene.models) {
            ensureRuntimeObject(model.id, model.name);
        }
        for (const auto& pobj : scene.particles) {
            ensureRuntimeObject(pobj.id, pobj.name);
        }
        std::vector<int> nodeIds;
        nodeIds.reserve(scene.nodeTransforms.size());
        for (const auto& [nodeId, node] : scene.nodeTransforms) {
            (void)node;
            nodeIds.push_back(nodeId);
        }
        std::sort(nodeIds.begin(), nodeIds.end());
        for (int nodeId : nodeIds) {
            const auto nit = scene.nodeTransforms.find(nodeId);
            if (nit == scene.nodeTransforms.end()) continue;
            ensureRuntimeObject(nodeId, nit->second.name);
        }
        auto setRuntimeParent = [&](int sceneId, int parentSceneId) {
            auto it = scene.jsRuntimeObjId.find(sceneId);
            if (it == scene.jsRuntimeObjId.end()) return;
            int parentRuntimeId = -1;
            if (parentSceneId >= 0) {
                auto pit = scene.jsRuntimeObjId.find(parentSceneId);
                if (pit != scene.jsRuntimeObjId.end()) parentRuntimeId = pit->second;
            }
            rt->setObjectParent(it->second, parentRuntimeId);
        };
        auto& concreteScriptIds = scene.jsConcreteObjectIds;
        concreteScriptIds.clear();
        concreteScriptIds.reserve(scene.objects.size() + scene.models.size() + scene.particles.size());
        for (const auto& obj : scene.objects) {
            concreteScriptIds.insert(obj.id);
            setRuntimeParent(obj.id, obj.parentId);
        }
        for (const auto& model : scene.models) {
            concreteScriptIds.insert(model.id);
            setRuntimeParent(model.id, model.parentId);
        }
        for (const auto& pobj : scene.particles) {
            concreteScriptIds.insert(pobj.id);
            setRuntimeParent(pobj.id, pobj.parentId);
        }
        for (const auto& [nodeId, node] : scene.nodeTransforms) {
            if (concreteScriptIds.count(nodeId)) continue;
            setRuntimeParent(nodeId, node.parentId);
        }
        for (const auto& cs : scene.capturedScripts) {
            const int rObj = ensureRuntimeObject(cs.objId, cs.objectName);
            if (rObj < 0) continue;
            std::string err;
            rt->loadObjectScript(rObj, cs.propertyPath, cs.boundProperty, cs.bindingInstanceId,
                                 cs.source, cs.scriptPropertiesJson, &err);
        }
        // Seed each scripted object's initial typed state (origin/scale/alpha/visible) from
        // its authored scene values so a property script's init(value)/applyUserProperties
        // sees the real authored value, not the ScriptObjectState defaults. Without this,
        // xy's clock origin script captures origPos=value=0 then writes origin=origPos+0=0,
        // collapsing the clock onto the scene origin. Must run before callInit.
        seedScriptLayerState(scene, *rt, ScriptLayerSeedPhase::Initial);
        // getAnimation() frame span PER SCRIPT: a script bound to scale must report the scale
        // track's length, not the origin's — the author's CAniClass validates that an event is
        // bound to frame==frameCount (the cover has separate origin/scale animations of length
        // 60 vs 50/120; one frameCount per object made the scale script throw). Keyed by
        // (objId, boundProperty); the runtime selects by the currently-running script.
        {
            // Length of an effect/material-pass constant animation = its longest keyframe channel,
            // looked up by (effectInstanceId, constantName). The cover's two visible_area `Area`
            // passes are 60 (reveal) and 120 (startpaused title-wipe); each CAniClass needs its OWN
            // length, so we must NOT collapse both to the object's origin-track length (the old bug).
            auto constLen = [](const SceneObject& o, int eff, const std::string& name) -> double {
                double best = 0.0;
                auto scan = [&](const std::vector<ScenePass>& passes) {
                    for (const auto& p : passes) {
                        if (p.effectInstanceId.value_or(-1) != eff) continue;
                        for (const auto& a : p.constantAnimations) {
                            if (a.constantName != name) continue;
                            for (const auto& ch : a.channels)
                                if (!ch.keys.empty()) best = std::max(best, (double)ch.length);
                        }
                    }
                };
                scan(o.materialPasses); scan(o.effectPasses);
                return best;
            };
            std::unordered_map<int, const SceneObject*> byId;
            for (const auto& o : scene.objects) byId[o.id] = &o;
            auto registerNamedAnimationFrames = [&](int sceneId, const auto& animation) {
                auto rit = scene.jsRuntimeObjId.find(sceneId);
                if (rit == scene.jsRuntimeObjId.end()) return;
                const double fc = keyframeAnimationLength(animation);
                if (fc <= 0.0) return;
                forEachKeyframeAnimationName(animation, [&](const std::string& name) {
                    const std::string animKey = namedScriptAnimKey(name);
                    rt->setScriptAnimationFrameCount(rit->second, animKey, fc);
                    if (std::getenv("SCENE_JS_ANIM_DEBUG"))
                        sLog.out("[animFC] sceneId=", sceneId, " animKey='", animKey, "' fc=", fc);
                });
            };
            for (const auto& o : scene.objects) {
                if (o.alphaAnimation) registerNamedAnimationFrames(o.id, *o.alphaAnimation);
                if (o.originAnimation) registerNamedAnimationFrames(o.id, *o.originAnimation);
                if (o.scaleAnimation) registerNamedAnimationFrames(o.id, *o.scaleAnimation);
            }
            for (const auto& [nodeId, node] : scene.nodeTransforms) {
                if (node.originAnimation) registerNamedAnimationFrames(nodeId, *node.originAnimation);
                if (node.scaleAnimation) registerNamedAnimationFrames(nodeId, *node.scaleAnimation);
            }
            for (const auto& cs : scene.capturedScripts) {
                auto rit = scene.jsRuntimeObjId.find(cs.objId);
                auto oit = byId.find(cs.objId);
                auto nit = scene.nodeTransforms.find(cs.objId);
                if (rit == scene.jsRuntimeObjId.end()) continue;
                const std::string& bp = cs.boundProperty;
                double fc = 0.0;
                // COVER_REVEAL on: effect/material-pass constants use their OWN track length (eff387
                // gets 120, not the object's origin length). Off: legacy 5cc0ade fc = object's
                // origin/scale/alpha track, keyed by bound property alone.
                if (oit != byId.end()) {
                    const SceneObject& o = *oit->second;
                    if (kCoverReveal && cs.effectInstanceId >= 0)
                        fc = constLen(o, cs.effectInstanceId, bp);
                    else if (bp.find("scale") != std::string::npos && o.scaleAnimation)
                        fc = keyframeAnimationLength(*o.scaleAnimation);
                    else if (bp.find("alpha") != std::string::npos && o.alphaAnimation)
                        fc = o.alphaAnimation->keys.empty() ? 0.0 : (double)o.alphaAnimation->length;
                    else if (o.originAnimation)  // origin (or any other) prefers the origin track
                        fc = keyframeAnimationLength(*o.originAnimation);
                    else if (o.scaleAnimation)
                        fc = keyframeAnimationLength(*o.scaleAnimation);
                } else if (nit != scene.nodeTransforms.end()) {
                    const auto& n = nit->second;
                    if (bp.find("scale") != std::string::npos && n.scaleAnimation)
                        fc = keyframeAnimationLength(*n.scaleAnimation);
                    else if (n.originAnimation)
                        fc = keyframeAnimationLength(*n.originAnimation);
                    else if (n.scaleAnimation)
                        fc = keyframeAnimationLength(*n.scaleAnimation);
                } else {
                    continue;
                }
                const std::string animKey = kCoverReveal ? scriptAnimKey(cs.effectInstanceId, bp) : bp;
                rt->setScriptAnimationFrameCount(rit->second, animKey, fc);
                if (std::getenv("SCENE_JS_ANIM_DEBUG") && fc > 0.0)
                    sLog.out("[animFC] obj='", cs.objectName, "' id=", cs.objId, " animKey='", animKey, "' fc=", fc);
            }
        }
        // Mark WE media-cover crossfade constants: the constant's bound script restarts its
        // keyframe track via getAnimation().play() on each mediaThumbnailChanged (the standard
        // blend/blendgradient cover template, media + mumu). Native evaluation then replays the
        // track from scene.lastMediaThumbnailEventTime (see applyConstantAnimations) so the
        // previous→current crossfade shows on every track change, not just at scene start.
        for (const auto& cs : scene.capturedScripts) {
            if (cs.effectInstanceId < 0) continue;
            if (cs.source.find("mediaThumbnailChanged") == std::string::npos ||
                cs.source.find("getAnimation") == std::string::npos)
                continue;
            for (auto& obj : scene.objects) {
                if (obj.id != cs.objId) continue;
                auto markPasses = [&](std::vector<ScenePass>& passes) {
                    for (auto& p : passes) {
                        if (p.effectInstanceId.value_or(-1) != cs.effectInstanceId) continue;
                        for (auto& a : p.constantAnimations) {
                            if (a.constantName == cs.boundProperty) {
                                a.restartOnMediaThumbnail = true;
                                if (std::getenv("SCENE_JS_ANIM_DEBUG"))
                                    sLog.out("[mediaAnim] restart-on-thumbnail obj=", obj.id,
                                             " '", obj.name, "' eff=", cs.effectInstanceId,
                                             " const=", a.constantName);
                            }
                        }
                    }
                };
                markPasses(obj.materialPasses);
                markPasses(obj.effectPasses);
                break;
            }
        }
        // Seed constant-bound scripts with the authored constant value so init(value) is valid.
        forEachConstantScript(scene, [&](int rObj, int eff, const std::string& n, WEDynamicValue& dv) {
            rt->setBoundValue(rObj, n, dynamicToScriptValue(dv), eff); });
        forEachEffectVisibleScript(scene, [&](int rObj, int eff, WEDynamicValue& dv) {
            rt->setBoundValue(rObj, "visible", dynamicToScriptValue(dv), eff); });
        pushPuppetLayerPropertyScriptValues(scene, *rt);
        pushParticleInstanceScriptValues(scene, *rt);
        if (std::getenv("SCENE_JS_ANIM_DEBUG"))
            rt->evalScript(
                "globalThis.__caniLog=[];"
                "if(typeof shared!=='undefined'){"
                "if(shared.testAniList&&shared.testAniList.start){var __S=shared.testAniList.start;"
                "shared.testAniList.start=function(e){__caniLog.push('start('+e+')');return __S.call(this,e);};}"
                "if(shared.testAniList&&shared.testAniList.backward){var __B=shared.testAniList.backward;"
                "shared.testAniList.backward=function(e){__caniLog.push('backward('+e+')');return __B.call(this,e);};}"
                "}");
        // engine.canvasSize/screenResolution: inject the authored ortho size BEFORE init()
        // so layout scripts (slider * canvasSize → layer origin) compute real coordinates.
        rt->evalScript("globalThis.__canvasW=" + std::to_string(scene.orthoSize.x) +
                       ";globalThis.__canvasH=" + std::to_string(scene.orthoSize.y) + ";");
        rt->setCameraTransforms(scriptPerspectiveCameraTransforms(scene, scene.orthoSize));
        seedScriptPuppetAnimationLayers(scene, *rt);
        rt->callInit();
        if (std::getenv("SCENE_JS_ANIM_DEBUG"))
            sLog.out("[probe] m_exp_on_update=", rt->evalScript("''+(engine.userProperties&&engine.userProperties.m_exp_on_update)"),
                     " media=", rt->evalScript("''+(engine.userProperties&&engine.userProperties.media)"),
                     " c=", rt->evalScript("''+(engine.userProperties&&engine.userProperties.c)"),
                     " testAniList=", rt->evalScript("''+(typeof shared!=='undefined'&&!!shared.testAniList)"));
        if (!scene.userPropertiesJson.empty()) rt->applyUserProperties(scene.userPropertiesJson);
        forEachConstantScript(scene, [&](int rObj, int eff, const std::string& n, WEDynamicValue& dv) {
            ScriptValue sv; if (rt->getReturnValue(rObj, n, &sv, eff)) scriptValueToDynamic(dv, sv); });
        forEachEffectVisibleScript(scene, [&](int rObj, int eff, WEDynamicValue& dv) {
            ScriptValue sv; if (rt->getReturnValue(rObj, "visible", &sv, eff)) scriptValueToDynamic(dv, sv); });
        pullPuppetLayerPropertyScriptValues(scene, *rt);
        synchronizeScriptPuppetLayerRates(scene, *rt, 0.0);
        pullParticleInstanceScriptValues(scene, *rt);
        scene.scriptRuntime = rt;
        if (debug) {
            sLog.out("[JsRuntime] built: objects=", rt->objectCount(),
                     " scripts=", (int)scene.capturedScripts.size(),
                     " loaded=", rt->loadedScriptCount(),
                     " parseErr=", rt->parseErrorCount(),
                     " runErr=", rt->runErrorCount());
            const auto& errs = rt->errors();
            static const size_t kErrDump = []{ const char* s=::getenv("SCENE_JS_ERR_DUMP"); return (s&&s[0])?(size_t)std::max(0,atoi(s)):(size_t)10; }();
            for (size_t i = 0; i < errs.size() && i < kErrDump; i++) sLog.out("  [JsRuntime] ", errs[i]);
        }
    }
    // Seed shared palette globals before media events. xy's mediaThumbnailChanged() dispatches
    // m*ColorUpdate listeners immediately, and #77's mixed-color listener reads shared.mTextColor /
    // shared.mMixedColor instead of event.data.
    {
        Metal::OptionalSignpostScope sp(
            Metal::signpostProfileEnabled(), "script.live_seed");
        pushSharedColorsToRuntime(scene, sharedState);
        // Property-bound update(value) scripts expect `value` to be the live property value from the
        // previous frame, not the one-time authored seed. Push the renderer's current object/node state
        // into JSC before events and update(); seedObjectState deliberately leaves writeMask untouched.
        seedScriptLayerState(scene, *scene.scriptRuntime, ScriptLayerSeedPhase::Live);
    }

    // Deliver now-playing media events (cover/clock expand UI). Runs every frame but only
    // dispatches on an actual state change. Independent of read-back APPLY — the scheduler
    // must react regardless; its computed values are then read back below when apply is on.
    {
        Metal::OptionalSignpostScope sp(
            Metal::signpostProfileEnabled(), "script.media_events");
        dispatchMediaEventsFromEnv(scene, sharedState, (float)timeSeconds);
        if (std::getenv("SCENE_JS_ANIM_DEBUG")) {
            std::string log = scene.scriptRuntime->evalScript("var s=(__caniLog||[]).join(' | ');__caniLog=[];s");
            if (!log.empty()) sLog.out("[CAniTrace] ", log);
        }
    }

    const bool apply = envFlag("SCENE_JS_RUNTIME_APPLY", true);
    // Push live effect-pass constant values so each constant script's update(value) sees them.
    {
        Metal::OptionalSignpostScope sp(
            Metal::signpostProfileEnabled(), "script.binding_push");
        if (apply) {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_push.constants");
            forEachConstantScript(scene, [&](int rObj, int eff, const std::string& n, WEDynamicValue& dv) {
                scene.scriptRuntime->setBoundValue(rObj, n, dynamicToScriptValue(dv), eff); });
        }
        if (apply) {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_push.visibility");
            forEachEffectVisibleScript(scene, [&](int rObj, int eff, WEDynamicValue& dv) {
                scene.scriptRuntime->setBoundValue(rObj, "visible", dynamicToScriptValue(dv), eff); });
        }
        if (apply) {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_push.particles");
            pushParticleInstanceScriptValues(scene, *scene.scriptRuntime);
        }
        if (apply) {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_push.puppet_layers");
            pushPuppetLayerPropertyScriptValues(scene, *scene.scriptRuntime);
        }
    }

    // Feed this frame's FFT spectrum to the JS audio buffers (engine.registerAudioBuffers) so the
    // audio-viz waveform and the cover's reactive border respond to the music.
    {
        Metal::OptionalSignpostScope sp(
            Metal::signpostProfileEnabled(), "script.input_push");
        scene.scriptRuntime->setAudioSpectrum(scene.audio.spectrum16.data(), (int)scene.audio.spectrum16.size(),
                                              scene.audio.spectrum32.data(), (int)scene.audio.spectrum32.size());
        scene.scriptRuntime->setCameraTransforms(scriptPerspectiveCameraTransforms(scene, scene.orthoSize));
        const glm::vec2 cursor01 = scene.mousePos01.value_or(glm::vec2(0.5f, 0.5f));
        const double nx = std::clamp(static_cast<double>(cursor01.x), 0.0, 1.0);
        const double ny = std::clamp(static_cast<double>(cursor01.y), 0.0, 1.0);
        const glm::vec2 cursorWorldXY = cursorWorldPositionFromViewport01(
            glm::vec2(static_cast<float>(nx), static_cast<float>(ny)),
            scene.orthoSize,
            cursorViewportOrthoSize);
        const ScriptVec3 cursorWorld{
            static_cast<double>(cursorWorldXY.x),
            static_cast<double>(cursorWorldXY.y),
            0.0,
        };
        scene.scriptRuntime->setInputCursor(cursorWorld, nx, ny, scene.pointerButtonDown);
    }

    {
        Metal::OptionalSignpostScope sp(
            Metal::signpostProfileEnabled(), "script.call_update");
        scene.scriptRuntime->callUpdate(dtSeconds, timeSeconds);
    }
    if (std::getenv("SCENE_JS_ANIM_DEBUG"))
        sLog.out("[media] shared after update ", scriptSharedColorDebugSnapshot(scene.scriptRuntime.get()));

    if (auto cameraOverride = scene.scriptRuntime->cameraTransformOverride()) {
        applyScriptCameraTransformOverride(scene, *cameraOverride);
    } else {
        scene.cameraMatricesOverridden = false;
    }

    if (!apply) return;
    // Write transformed effect-pass constants back into the passes.
    {
        Metal::OptionalSignpostScope sp(
            Metal::signpostProfileEnabled(), "script.binding_pull");
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_pull.constants");
            forEachConstantScript(scene, [&](int rObj, int eff, const std::string& n, WEDynamicValue& dv) {
                ScriptValue sv; if (scene.scriptRuntime->getReturnValue(rObj, n, &sv, eff)) scriptValueToDynamic(dv, sv); });
        }
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_pull.visibility");
            forEachEffectVisibleScript(scene, [&](int rObj, int eff, WEDynamicValue& dv) {
                ScriptValue sv; if (scene.scriptRuntime->getReturnValue(rObj, "visible", &sv, eff)) scriptValueToDynamic(dv, sv); });
        }
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_pull.particles");
            pullParticleInstanceScriptValues(scene, *scene.scriptRuntime);
        }
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_pull.puppet_layers");
            pullPuppetLayerPropertyScriptValues(scene, *scene.scriptRuntime);
            synchronizeScriptPuppetLayerRates(
                scene, *scene.scriptRuntime, dtSeconds);
        }
    }

    // Make the artwork color reach the title/artist text, the cover translucent fill, and the cover's
    // circular audio bars. Those listeners apply their color ONLY on the one-shot mRefreshTextColor;
    // the album auto-pick path animates via mPlayTextUpdateAni (which they do NOT subscribe to), so in
    // the live now-playing path they get stuck at the default-path color (m_text_color light blue /
    // authored near-black 'Bg color' / the audio-viz default red) — the JS read-back above then writes
    // that stale default into the pass constants. The clock recovers (it reads shared.textColorAni each
    // frame); the bound color constants do not. applyScriptSharedState() (run before the JS update)
    // already computed the album color for exactly these parsed color-role bindings, so re-apply it
    // AFTER the read-back to let the artwork color WIN over the JS default for those constants only.
    // Uses the STABLE C++ album colors (state.textColor/mixedColor/…), not the animated *ColorAni, so
    // it does not feed the author's transition interpolator back into itself. Scoped to media color
    // roles + gated on sharedState.active (no media → no-op → non-media scenes byte-identical).
    // Toggle with SCENE_MEDIA_COLOR_WINS.
    {
        Metal::OptionalSignpostScope sp(
            Metal::signpostProfileEnabled(), "script.post_readback");
        auto scriptValueToString = [](const ScriptValue& sv) -> std::string {
            switch (sv.kind) {
                case ScriptValue::Kind::String: return sv.str;
                case ScriptValue::Kind::Bool: return sv.boolean ? "true" : "false";
                case ScriptValue::Kind::Number: return std::to_string(sv.number);
                case ScriptValue::Kind::Vec3:
                    return std::to_string(sv.vec.x) + "," +
                           std::to_string(sv.vec.y) + "," +
                           std::to_string(sv.vec.z);
            }
            return {};
        };
        std::unordered_set<int> mediaTextObjectIds;
        bool clearMediaText = false;
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.post.media_state");
            static const bool kMediaColorWins = envFlag("SCENE_MEDIA_COLOR_WINS", true);
            if (kMediaColorWins && sharedState.active && !rendererMediaSignatureStopped(scene))
                applyScriptSharedState(scene, sharedState);
            // Paused keeps current media (WE semantics): song title/artist text must survive the
            // paused state and clear only when there is truly no current media (stop/quit).
            const bool mediaTextDataPresent = [] {
                const NowPlayingSnapshot np = nowPlaying().get();
                if (np.active) {
                    return nowPlayingHasThumbnail(np) && playbackStateHasCurrentMedia(np.playback);
                }
                const char* pb = std::getenv("SCENE_MEDIA_PLAYBACK");
                return sceneMediaEnvHasThumbnail() &&
                       playbackStateHasCurrentMedia(pb ? std::string(pb) : std::string());
            }();
            clearMediaText = rendererMediaSignatureStopped(scene) ||
                             (!rendererMediaIntegrationActive() && !mediaTextDataPresent);
            for (const auto& cs : scene.capturedScripts) {
                if (cs.boundProperty != "text") continue;
                if (cs.source.find("mediaPropertiesChanged") == std::string::npos) continue;
                mediaTextObjectIds.insert(cs.objId);
                auto rit = scene.jsRuntimeObjId.find(cs.objId);
                if (rit == scene.jsRuntimeObjId.end()) continue;
                for (auto& obj : scene.objects) {
                    if (obj.id == cs.objId) {
                        if (clearMediaText) {
                            obj.text.clear();
                            break;
                        }
                        ScriptValue sv;
                        if (scene.scriptRuntime->getReturnValue(rit->second, "text", &sv))
                            obj.text = scriptValueToString(sv);
                        break;
                    }
                }
            }
        }
        const uint32_t readbackAllow = scriptReadbackMaskFromEnv();
        const bool dumpReadback = scriptReadbackDumpEnabled();
        static const bool kMediaDebugReadback = envFlag("SCENE_MEDIA_DEBUG", false);
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.post.text");
            applyScriptLayerTextReadback(scene, dumpReadback, timeSeconds);
        }
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.post.basic");
            applyScriptLayerBasicReadback(scene, readbackAllow, dumpReadback, timeSeconds);
        }

        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.post.media_host_text");
            for (auto& obj : scene.objects) {
                auto it = scene.jsRuntimeObjId.find(obj.id);
                if (it == scene.jsRuntimeObjId.end()) continue;
                const ScriptObjectState& s = scene.scriptRuntime->objectState(it->second);
                if (!clearMediaText &&
                    (scriptHostWriteMaskForReadback(s) & ScriptObjectState::kText) &&
                    obj.textLayer && mediaTextObjectIds.count(obj.id))
                    obj.text = s.text;
            }
        }
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.post.animation");
            applyScriptAnimationReadback(scene,
                                         readbackAllow,
                                         scriptAnimationEvents,
                                         kCoverReveal,
                                         preferActiveScriptSlotOverEvents,
                                         kMediaDebugReadback);
        }
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.post.clear_dirty");
            scene.scriptRuntime->clearFrameWriteMasks();
        }
    }
}

// ─── render() ────────────────────────────────────────────────────────────────

void SceneRenderer::render(SceneRuntime& scene,
                           WallpaperEngine::Assets::AssetLocator& assets,
                           id<MTLCommandBuffer> cmd,
                           id<MTLTexture> drawableTexture,
                           float timeSeconds,
                           Metal::OutputScalingMode outputScalingMode,
                           bool aggressiveOptimizationEnabled,
                           Metal::DynamicDistortionQuality dynamicDistortionQuality,
                           int msaaSampleCount,
                           bool deferredFinalRoiEnabled,
                           bool lazyImagePingRtsEnabled,
                           id<MTLTexture> temporalMotionTexture,
	                           bool shaderMotionOutputEnabled,
	                           id<MTLTexture> temporalReactiveMaskTexture,
	                           float playbackTimeScale,
	                           float textSupersampleScale,
	                           bool maskBoundaryReconstructionEnabled,
	                           float maskBoundaryReconstructionScale,
	                           RenderResolutionContext resolutionContext) {
	    Metal::OptionalSignpostScope sp_render(Metal::signpostProfileEnabled(), "frame.scene_render");
	    m_shaderMotionUnsupportedTemporalThisFrame = false;
    // Stash MSAA option so downstream per-object rendering can request
    // MSAA-enabled render targets where appropriate (currently: puppet
    // albedo RTs — see SceneRendererImageObject.mm).
    m_msaaSampleCount = (msaaSampleCount > 1) ? msaaSampleCount : 1;
    // Frame-level encoder statistics for performance tracking.
    FrameEncoderStats frameStats;

    static const bool kFinalQuadDebug = envFlag("SCENE_FINAL_QUAD_DEBUG", false);
    static const std::optional<int> kFinalQuadDebugObject = envInt("SCENE_FINAL_QUAD_OBJECT");
    const bool finalQuadDebug = kFinalQuadDebug;
    const std::optional<int> finalQuadDebugObject = kFinalQuadDebugObject;
    // Experimental compose-layer FBO path.  When enabled, passthrough
    // objects route through renderComposeGroupCtx which allocates a
    // per-layer RT, re-evaluates children in compose-local space, and
    // flushes the layer to the scene FB as a positioned quad.
    static const bool kComposeFBOEnabled = envFlag("SCENE_COMPOSELAYER_FBO", true);
    const bool composeFBOEnabled = kComposeFBOEnabled;

    // Apply external video playback controls (if provided by windowserver or host).
    if (!scene.videoControls.empty()) {
        for (const auto& [name, ctrl] : scene.videoControls) {
            Assets::TextureLoader::VideoControl vc;
            vc.play = ctrl.play;
            vc.loop = ctrl.loop;
            vc.rate = ctrl.rate;
            vc.start = ctrl.start;
            vc.end = ctrl.end;
            vc.hideWhenPaused = ctrl.hideWhenPaused;
            vc.hideWhenStopped = ctrl.hideWhenStopped;
            m_textures.setVideoControl(name, vc);
        }
    }
    m_textures.setGlobalPlaybackState(
        m_videoPlaybackPausedOverride.value_or(scene.paused),
        playbackTimeScale);

    // Declare source-alpha requirements before any object resolves a file
    // texture. Wallpaper Engine preserves packaged source texels, including
    // RGB under zero alpha. FreeImage payloads use a straight-RGBA decoder;
    // block-compressed payloads remain in their authored domain. A puppet
    // effect chain can sample that hidden RGB, so premultiplying at load time
    // would destroy authored data. Keep this selection structural and
    // independent of wallpaper names/object ids.
    for (const auto& obj : scene.objects) {
        const bool textureSpaceEffectPuppetSource =
            obj.puppetController != nullptr &&
            obj.puppetController->isValid() &&
            obj.colorBlendMode == 0 &&
            !obj.effectPasses.empty() &&
            obj.materialPasses.size() == 1 &&
            !obj.materialPasses.front().target.has_value();
        if (!textureSpaceEffectPuppetSource) continue;
        const ScenePass& sourcePass = obj.materialPasses.front();
        for (const auto& binding : sourcePass.textures) {
            if (binding.index != 0) continue;
            const std::string name = effectiveTextureBindingName(binding, &scene.properties);
            if (!name.empty() && !isRtName(name)) {
                m_textures.requestAuthoredStraightAlpha(name);
            }
            break;
        }
    }

    // Optional: batch prewarm all WE shaders referenced by the scene.
    if (m_we && !m_wePrewarmed && prewarmWEEnabled()) {
        m_wePrewarmed = true;
        const bool prewarmMotionVariants = envFlag("SCENE_SHADER_MOTION_PREWARM", false);
        size_t requested = 0;
        size_t motionRequested = 0;
        for (const auto& obj : scene.objects) {
            auto prewarmPass = [&](const ScenePass& pass) {
                if (pass.shaderName.empty()) return;
                if (pass.type == PassType::Copy) return;

                std::map<std::string, int> combos = pass.combos;
                for (const auto& [k, v] : pass.overrideCombos) combos[k] = v;
                auto passHasBoundTextureSlot = [&](int slot) {
                    for (const auto& tb : pass.textures) {
                        if (tb.index == slot && !tb.name.empty()) return true;
                    }
                    for (const auto& [boundSlot, name] : pass.binds) {
                        if (boundSlot == slot && !name.empty()) return true;
                    }
                    return false;
                };
                if (!combos.contains("MASK")) combos["MASK"] = passHasBoundTextureSlot(1) ? 1 : 0;
                if (pass.shaderName == "effects/foliagesway" && !combos.contains("MODE")) combos["MODE"] = 0;
                if (pass.shaderName == "effects/waterwaves" && !combos.contains("TIMEOFFSET")) combos["TIMEOFFSET"] = passHasBoundTextureSlot(2) ? 1 : 0;
                if (pass.shaderName == "effects/waterwaves" && !combos.contains("PERSPECTIVE")) combos["PERSPECTIVE"] = obj.perspective ? 1 : 0;

                (void)m_we->get(pass.shaderName, combos, assets, MTLPixelFormatBGRA8Unorm, /*blendMode*/ 1);
                if (prewarmMotionVariants) {
                    (void)m_we->get(pass.shaderName, combos, assets,
                                    MTLPixelFormatBGRA8Unorm, /*blendMode*/ 1,
                                    std::nullopt, -1, 1, true);
                    motionRequested++;
                }
                requested++;
            };

            for (const auto& p : obj.materialPasses) prewarmPass(p);
            for (const auto& p : obj.effectPasses) prewarmPass(p);
        }
        sLog.out("[WE] prewarm done passes=", requested,
                 " motionVariants=", motionRequested);
    }




    // Avoid creating a clear-only render encoder (Metal validation warns about empty encoders).
    // Instead, clear on the first composite into `full` via loadAction=Clear.
    bool fullKnownEmpty = true;

    // Track which render targets have been written this frame so we don't
    // accidentally clear them when targeting the same RT again.
    std::unordered_set<const void*> writtenRTs;

    const glm::vec2 orthoSize = scene.orthoSize;
    const glm::vec2 authoredOrthoSafe(std::max(orthoSize.x, 1.0f), std::max(orthoSize.y, 1.0f));
    const glm::vec2 outputSize = (drawableTexture && drawableTexture.width > 0 && drawableTexture.height > 0)
                                     ? glm::vec2((float)drawableTexture.width, (float)drawableTexture.height)
                                     : authoredOrthoSafe;
    const RenderResolutionContext activeResolution = resolutionContext.resolvedFor(
        std::max(1, (int)std::lround(outputSize.x)),
        std::max(1, (int)std::lround(outputSize.y)));
    const ViewportScaleMode viewportScaleMode = viewportScaleModeForOutput(outputScalingMode);
    static const bool kViewportOrthoProjection =
        envFlag("SCENE_VIEWPORT_ORTHO_PROJECTION", true);
    const bool viewportOrthoProjection =
        kViewportOrthoProjection && viewportScaleMode == ViewportScaleMode::Cover;
    const glm::vec2 orthoSafe = viewportOrthoProjection
        ? visibleOrthoSizeForOutput(authoredOrthoSafe, outputSize, viewportScaleMode)
        : authoredOrthoSafe;
    const glm::vec2 sceneTargetSize = viewportOrthoProjection
        ? safeViewportSize(outputSize)
        : outputScaledSourceSize(authoredOrthoSafe, outputSize, viewportScaleMode);
    const glm::vec2 compSize = sceneTargetSize;
    const ViewportPlacement outputPlacement =
        computeViewportPlacement(safeViewportSize(sceneTargetSize),
                                 safeViewportSize(outputSize),
                                 viewportScaleMode);
    const glm::vec2 visibleUvMin = glm::clamp(outputPlacement.uvOffset,
                                              glm::vec2(0.0f),
                                              glm::vec2(1.0f));
    const glm::vec2 visibleUvMax = glm::clamp(outputPlacement.uvOffset + outputPlacement.uvScale,
                                              glm::vec2(0.0f),
                                              glm::vec2(1.0f));
    const bool viewportCropActive =
        visibleUvMin.x > 0.0001f ||
        visibleUvMin.y > 0.0001f ||
        visibleUvMax.x < 0.9999f ||
        visibleUvMax.y < 0.9999f;
    static const bool kViewportSceneScissor =
        envFlag("SCENE_VIEWPORT_SCENE_SCISSOR", true);
    static const bool kViewportEffectScissor =
        envFlag("SCENE_VIEWPORT_EFFECT_SCISSOR", true);
    static const float kViewportSceneScissorGuardPx = []() {
        return std::max(0.0f, envFloatValue("SCENE_VIEWPORT_SCENE_GUARD").value_or(32.0f));
    }();
    static const float kViewportEffectScissorGuardPx = []() {
        return std::max(0.0f, envFloatValue("SCENE_VIEWPORT_EFFECT_GUARD").value_or(96.0f));
    }();
    static const bool kViewportScissorTrace =
        envFlag("SCENE_VIEWPORT_SCISSOR_TRACE", false);
    if (kViewportScissorTrace && viewportCropActive) {
        static bool sLoggedViewportScissor = false;
        if (!sLoggedViewportScissor) {
            sLoggedViewportScissor = true;
            sLog.out("[ViewportScissor] source=", sceneTargetSize.x, "x", sceneTargetSize.y,
                     " output=", outputSize.x, "x", outputSize.y,
                     " uv=", visibleUvMin.x, ",", visibleUvMin.y,
                     "-", visibleUvMax.x, ",", visibleUvMax.y,
                     " sceneGuard=", kViewportSceneScissorGuardPx,
                     " effectGuard=", kViewportEffectScissorGuardPx);
        }
    }
    // Match Linux orthographic projection: near=0 so z=0 layers aren't clipped.
    const float nearZ = 0.0f;
    const float farZ = std::max(scene.cameraFar, 1000.0f);

    // Keep authored ortho/project coordinates separate from the actual
    // framebuffer size.  For "fit" and "cover" we render the scene FBO at the
    // authored aspect ratio, then the final present pass letterboxes or crops.
    m_rts.setBaseSize(std::max(1, (int)std::lround(sceneTargetSize.x)),
                      std::max(1, (int)std::lround(sceneTargetSize.y)));
    // Apply user-selected MSAA to both scene FB primaries.  Must be set
    // before the textures materialize so they get the multisample type.
    // If the option changes between frames, setSampleCount drops the
    // existing textures so getTexture rebuilds them with the new count.
    m_rts.setSampleCount("_rt_FullFrameBuffer", m_msaaSampleCount);
    m_rts.setSampleCount("_rt_FullFrameBuffer_Copy", m_msaaSampleCount);
    id<MTLTexture> fullPrimary = m_rts.fullFramebuffer();
    id<MTLTexture> fullSecondary = m_rts.getTexture("_rt_FullFrameBuffer_Copy");
    id<MTLTexture> full = fullPrimary;
    std::string fullRtName = "_rt_FullFrameBuffer";
    bool fullPingPongDirtyValid = false;
    std::optional<MTLScissorRect> fullPingPongDirtyRect;
    const std::optional<MTLClearColor> finalSceneClear = scene.clearEnabled
        ? std::optional<MTLClearColor>(MTLClearColorMake(scene.clearColor.x, scene.clearColor.y, scene.clearColor.z, 1.0))
        : std::nullopt;
    const std::optional<MTLColorWriteMask> finalSceneWriteMask =
        std::optional<MTLColorWriteMask>(MTLColorWriteMaskRed |
                                         MTLColorWriteMaskGreen |
                                         MTLColorWriteMaskBlue);
    id<MTLRenderCommandEncoder> sceneEnc = nil;
    id<MTLTexture> sceneEncDst = nil;
    EncoderBindings sceneBindings;

    std::vector<PendingColorBlendComposite> pendingColorBlendBatch;
    std::optional<MTLScissorRect> pendingColorBlendBatchUnionScissor;






    if (!scene.mousePos01.has_value()) {
        scene.mousePos01 = glm::vec2(0.5f, 0.5f);
    }
    // Debug: force mouse position for headless parallax testing
    static const char* kForceMouseX = cachedGetenv("SCENE_FORCE_MOUSE_X");
    static const char* kForceMouseY = cachedGetenv("SCENE_FORCE_MOUSE_Y");
    static const char* kForceMouseXEnd = cachedGetenv("SCENE_FORCE_MOUSE_X_END");
    static const char* kForceMouseYEnd = cachedGetenv("SCENE_FORCE_MOUSE_Y_END");
    static const int kForceMouseSweepFrames = []() {
        const char* s = ::getenv("SCENE_FORCE_MOUSE_SWEEP_FRAMES");
        return std::max(1, s && *s ? std::atoi(s) : 60);
    }();
    if (const char* mx = kForceMouseX; mx && *mx) {
        glm::vec2 pos = *scene.mousePos01;
        pos.x = std::strtof(mx, nullptr);
        if (const char* my = kForceMouseY; my && *my) {
            pos.y = std::strtof(my, nullptr);
        }
        // Optional deterministic A->B sweep for cursor-follow/trail regression
        // captures. Ordinary SCENE_FORCE_MOUSE_X/Y remains a fixed coordinate.
        const float sweepT = std::clamp(
            static_cast<float>(m_frameCounter) /
                static_cast<float>(kForceMouseSweepFrames),
            0.0f, 1.0f);
        if (const char* ex = kForceMouseXEnd; ex && *ex) {
            pos.x = lerp1(pos.x, std::strtof(ex, nullptr), sweepT);
        }
        if (const char* ey = kForceMouseYEnd; ey && *ey) {
            pos.y = lerp1(pos.y, std::strtof(ey, nullptr), sweepT);
        }
        scene.mousePos01 = pos;
        scene.mouseInputActive = true;
    }
    if (envFlag("SCENE_FORCE_POINTER_DOWN", false)) {
        scene.pointerButtonDown = true;
        scene.mouseInputActive = true;
    }
    if (!scene.mousePos01Last.has_value()) {
        scene.mousePos01Last = scene.mousePos01;
    }
    scene.pointerClickPulse = 0.0f;

    float rawDtSeconds = (m_lastTimeSeconds >= 0.0f) ? std::max(0.0f, timeSeconds - m_lastTimeSeconds) : m_smoothedDeltaTime;
    // Upper bound guards against bursts after stalls.  The lower bound is
    // normally 1/240s so a duplicate/stalled timestamp can't freeze motion —
    // but when the host is ramping playback (pause/resume, scale < 1) we let
    // the simulation dt fall all the way to 0 so a paused wallpaper truly
    // stops (puppets + particles included) instead of crawling at the floor.
    // Normal play and the headless md5 path pass scale 1.0 → unchanged.
    const float dtFloor = (playbackTimeScale < 0.999f) ? 0.0f : (1.0f / 240.0f);
    rawDtSeconds = std::clamp(rawDtSeconds, dtFloor, 1.0f / 15.0f);
    if (playbackTimeScale < 0.999f) {
        // A smoothed dt retains momentum after its source clock reaches zero:
        // the first resumed zero-rate frame would then advance particles and
        // puppets even though timeSeconds is unchanged. During a playback
        // transition, use the already-scaled clock delta directly. This makes
        // the stopped frame and the first resumed frame identical for visual
        // simulation while ordinary full-speed rendering keeps its established
        // smoothing behavior. Text is intentionally not special-cased.
        m_smoothedDeltaTime = rawDtSeconds;
    } else {
        m_smoothedDeltaTime = lerp1(m_smoothedDeltaTime, rawDtSeconds, 0.15f);
    }
    const float dtSeconds = m_smoothedDeltaTime;
    m_lastTimeSeconds = timeSeconds;

    std::vector<ScriptAnimationRootEvent> scriptAnimationRoots = scriptAnimationRootEventsFromEnvironment();
    appendMediaScriptAnimationRoots(scene, scriptAnimationRoots, timeSeconds);
    const ScriptAnimationEventState scriptAnimationEvents =
        resolveScriptAnimationEvents(scene, scriptAnimationRoots, timeSeconds);
    const ScriptAnimationEventState* scriptAnimationEventState =
        scriptAnimationRoots.empty() ? nullptr : &scriptAnimationEvents;

    updateAndApplyTimeStage(scene, timeSeconds);
    updateShaderConstantAnimations(scene, timeSeconds, scriptAnimationEventState);
    // Media reveal gate. OFF: the per-object JS-timeline constant driving runs HERE (before
    // updateScriptRuntime), byte-identical to 5cc0ade. ON: the per-pass cover-reveal path runs
    // AFTER updateScriptRuntime instead (see below) so it sees this frame's freshly advanced
    // getAnimation timeline AND wins over the constant-script return readback (which would otherwise
    // write the cover Area reveal's stale init() frame-0 value and re-collapse it).
    const bool kCoverReveal = sceneJsCoverRevealActive(scene);
    if (!kCoverReveal && scene.scriptRuntime) {
        applyScriptTimelineConstantAnimationsLegacy(scene, [&scene](int objId) -> std::optional<float> {
            auto it = scene.jsRuntimeObjId.find(objId);
            if (it == scene.jsRuntimeObjId.end()) return std::nullopt;
            const ScriptObjectState& s = scene.scriptRuntime->objectState(it->second);
            if (s.animTouched && (s.animPlaying || s.animFrame > 0.01)) return (float)s.animFrame;
            return std::nullopt;
        });
    }
    maybeInjectFakeNowPlaying(timeSeconds);
    const ScriptSharedColorInputs nativeColorInputs = resolveNativeMediaArtworkColorInputs();
    const ScriptSharedState scriptSharedState = resolveScriptSharedState(scene, nativeColorInputs);
    applyScriptSharedState(scene, scriptSharedState);
    updateSceneAudio(scene, assets, timeSeconds, dtSeconds);

    if (scene.parallax.enabled) {
        // Match real-WE's camera-parallax solver (IDA sub_140161910) with
        // our port's y-down-centered world convention (which is what
        // screenToCentered produces for authored object origins):
        //   u = clamp(mouse01.x, 0, 1)        // top-left normalized
        //   v = clamp(mouse01.y, 0, 1)        // stay in y-down
        //   targetShift = ((u,v) - 0.5) * m   // y-down-centered, +/-0.5*m
        //   alpha = clamp((1 - delay/3) * 10 * dt, 0, 1)
        //   displacement += (target - displacement) * alpha
        //
        // IDA semantically does `v = 1 - y_in` to flip to y-up.  Our port
        // keeps y-down throughout so we skip the flip; consumers handle
        // the cameraEye Y sign separately (see SceneRendererImageObject.mm).
        const glm::vec2 mousePos = scene.mousePos01.value_or(glm::vec2(0.5f));
        const float u = std::clamp(mousePos.x, 0.0f, 1.0f);
        const float v = std::clamp(mousePos.y, 0.0f, 1.0f);
        const float m = scene.parallax.mouseInfluence;
        const glm::vec2 targetShift((u - 0.5f) * m, (v - 0.5f) * m);
        const float delayCfg = scene.parallax.delay;
        if (delayCfg <= 0.0f) {
            scene.parallaxDisplacement = targetShift;
        } else {
            const float alpha = std::clamp((1.0f - delayCfg / 3.0f) * 10.0f * dtSeconds, 0.0f, 1.0f);
            scene.parallaxDisplacement += (targetShift - scene.parallaxDisplacement) * alpha;
        }
        // Debug: force parallaxDisplacement directly (bypasses smoothing)
        static const char* kForceDispX = cachedGetenv("SCENE_FORCE_DISP_X");
        static const char* kForceDispY = cachedGetenv("SCENE_FORCE_DISP_Y");
        if (const char* dx = kForceDispX; dx && *dx) {
            float fx = std::strtof(dx, nullptr);
            float fy = scene.parallaxDisplacement.y;
            if (const char* dy = kForceDispY; dy && *dy) {
                fy = std::strtof(dy, nullptr);
            }
            scene.parallaxDisplacement = glm::vec2(fx, fy);
        }
    }

    // Apply origin (position) keyframe animation before evaluation so the evaluated
    // geometry (authoredOriginScreen) and TransformResolver both see the animated
    // position (e.g. over_seas scrolling trains move from off-screen into view).
    updateOriginAnimations(scene, timeSeconds, scriptAnimationEventState);
    updateScaleAnimations(scene, timeSeconds, scriptAnimationEventState);

    // SCENE_JS_RUNTIME=1: tick the wallpaper's JavaScript (no-op when the flag is off).
    {
        Metal::OptionalSignpostScope spScriptRuntime(
            Metal::signpostProfileEnabled(), "frame.script_runtime");
        updateScriptRuntime(scene, timeSeconds, dtSeconds, scriptSharedState,
                            scriptAnimationEventState, orthoSafe);
    }

    // Bridge the engine's keyframe named-events into the JS runtime: dispatch each newly
    // active event (activation edge) to scripts' animationEvent (the author's scheduler
    // routes them). Additive — codex's C++ animation driving is untouched.
    if (scene.scriptRuntime && scriptAnimationEventState && !kCoverReveal) {
        for (const auto& name : scriptAnimationEvents.activeEvents) {
            if (!scene.prevScriptAnimEvents.count(name))
                scene.scriptRuntime->dispatchAnimationEvent(name);
        }
        scene.prevScriptAnimEvents = scriptAnimationEvents.activeEvents;
    } else if (kCoverReveal) {
        scene.prevScriptAnimEvents.clear();
    }

    // SCENE_JS_COVER_REVEAL ON: per-pass JS-timeline constant driving (the media cover's two
    // visible_area `Area` passes) from the getAnimation timelines the scheduler just advanced in
    // updateScriptRuntime. Runs AFTER updateScriptRuntime so it (a) reads this frame's timeline
    // frame and (b) WINS over the constant-script return readback. OFF: handled by the legacy
    // per-object call above (before updateScriptRuntime), byte-identical to 5cc0ade.
    if (kCoverReveal && scene.scriptRuntime) {
        applyScriptTimelineConstantAnimations(scene,
            [&scene](int objId, int eff, const std::string& cname) -> std::optional<ScriptTimelineSlot> {
                auto it = scene.jsRuntimeObjId.find(objId);
                if (it == scene.jsRuntimeObjId.end()) return std::nullopt;
                const ScriptAnimSlot sl = scene.scriptRuntime->animSlot(it->second, scriptAnimKey(eff, cname));
                if (sl.touched)
                    return ScriptTimelineSlot{(float)sl.frame, (float)sl.frameCount, sl.playing, sl.touched, sl.ended};
                return std::nullopt;  // never played → constAnim rests startpaused anims at frame 0
            },
            scriptAnimationEventState);
    }

    applyScriptPuppetAnimationLayerReadback(scene);
    updatePuppetControllers(scene, dtSeconds);

    std::unordered_set<int> activeNamedObjectAnimationIds;
    if (scene.scriptRuntime) {
        activeNamedObjectAnimationIds.reserve(scene.objects.size());
        for (const auto& obj : scene.objects) {
            auto it = scene.jsRuntimeObjId.find(obj.id);
            if (it == scene.jsRuntimeObjId.end()) continue;
            if (objectHasActiveNamedScriptAnimation(*scene.scriptRuntime, it->second, obj)) {
                activeNamedObjectAnimationIds.insert(obj.id);
            }
        }
    }

    // Reuse the structural scene graph across frames; evaluation still reads
    // current per-object values through the graph's stable object pointers.
    const SceneGraph& sceneGraph = [&]() -> const SceneGraph& {
        Metal::OptionalSignpostScope sp(Metal::signpostProfileEnabled(), "frame.evaluate");
        return sceneGraphForFrame(scene);
    }();
    EvaluatedScene evaluatedScene = [&]() {
        Metal::OptionalSignpostScope sp(Metal::signpostProfileEnabled(), "frame.evaluate.layers");
        return evaluateScene(scene, sceneGraph);
    }();

    // MDLS bone constraints are evaluated in scene/world space so physics-only
    // puppets react to motion of their image layer and parent hierarchy.  This
    // runs after layer evaluation (which provides the object matrix) and before
    // any render-path requests the final skin matrices.
    updatePuppetPhysics(scene, evaluatedScene, dtSeconds);

    // Object rendering uses local ping-pong RTs, then composites back into the scene
    // with the authored scene-space transform.

    TransformResolver transformResolver(scene, evaluatedScene);
    applySceneCameraLayer(scene, transformResolver);
    if (scene.scriptRuntime) {
        scene.scriptRuntime->setCameraTransforms(scriptPerspectiveCameraTransforms(scene, sceneTargetSize));
    }
    PreparedRenderPlanCache& preparedPlan = preparedRenderPlanForFrame(scene);
    const auto& renderObjectIndexById = preparedPlan.objectIndexById;
    const auto& renderOrder = preparedPlan.renderOrder;
    auto resolveTransform = [&](const SceneObject& obj) -> ResolvedTransform {
        return transformResolver.resolveObjectTransform(obj);
    };
    auto hasActiveNamedObjectAnimation = [&](const SceneObject& obj) -> bool {
        return activeNamedObjectAnimationIds.find(obj.id) != activeNamedObjectAnimationIds.end();
    };
    auto resolveObjectVisible = [&](const SceneObject& obj) -> bool {
        return transformResolver.resolveObjectVisible(obj) || hasActiveNamedObjectAnimation(obj);
    };
    auto resolveObjectParallaxDepth = [&](const SceneObject& obj) -> glm::vec2 {
        return transformResolver.resolveObjectParallaxDepth(obj);
    };

    auto isPureTransformNode = [&](const SceneObject& candidate) -> bool {
        return candidate.materialPasses.empty() &&
               candidate.effectPasses.empty() &&
               candidate.size.x <= 0.0f &&
               candidate.size.y <= 0.0f &&
               !candidate.fullscreen &&
               !candidate.solidLayer &&
               !candidate.autosize;
    };
    auto resolveLightTransform = [&](const SceneLight& light) -> ResolvedTransform {
        return transformResolver.resolveLightTransform(light);
    };
    auto resolveLightVisible = [&](const SceneLight& light) -> bool {
        return transformResolver.resolveLightVisible(light);
    };

    m_activeSceneLights.clear();
    constexpr size_t kMaxSceneLightsPerType = 16;
    for (const auto& light : scene.lights) {
        if (!resolveLightVisible(light)) continue;

        const ResolvedTransform resolvedLight = resolveLightTransform(light);
        const glm::vec3 lightOrigin = resolvedLight.origin;
        const glm::vec3 lightScale = resolvedLight.scale;
        const glm::vec3 lightAngles = resolvedLight.anglesDeg;
        const glm::vec3 lightColor = normalizeAuthoredColor(vec3FromSetting(light.color).value_or(glm::vec3(1.0f)));
        const float lightIntensity = std::max(0.0f, floatFromSetting(light.intensity).value_or(1.0f));
        const float lightRadius = std::max(0.0f, floatFromSetting(light.radius).value_or(1000.0f)) *
                                  std::max(std::max(std::abs(lightScale.x), std::abs(lightScale.y)), std::abs(lightScale.z));
        if (lightIntensity <= 0.0f) continue;

        const glm::vec4 packedColor(lightColor, lightIntensity);
        const glm::vec3 emitDir = rotatedUnitVector(glm::vec3(0.0f, 0.0f, -1.0f), lightAngles);

        bool addedLegacyLight = false;
        auto tryAddLegacyLight = [&](const glm::vec3& legacyPos) {
            if (m_activeSceneLights.legacyCount >= 4) return;
            const size_t idx = m_activeSceneLights.legacyCount++;
            m_activeSceneLights.legacyPositions[idx] = legacyPos;
            m_activeSceneLights.legacyColorRadius[idx] = glm::vec4(lightColor * lightIntensity * lightIntensity, lightRadius);
            if (idx < 3) {
                m_activeSceneLights.legacyColorPremultiplied[idx] = glm::vec4(lightColor * lightIntensity * lightIntensity, 0.0f);
            } else {
                m_activeSceneLights.legacyColorPremultiplied[0].w = lightColor.r * lightIntensity * lightIntensity;
                m_activeSceneLights.legacyColorPremultiplied[1].w = lightColor.g * lightIntensity * lightIntensity;
                m_activeSceneLights.legacyColorPremultiplied[2].w = lightColor.b * lightIntensity * lightIntensity;
            }
            addedLegacyLight = true;
        };

        switch (light.type) {
            case SceneLight::Type::Point: {
                if (m_activeSceneLights.pointColor.size() >= kMaxSceneLightsPerType) break;
                m_activeSceneLights.pointColor.push_back(packedColor);
                m_activeSceneLights.pointOrigin.push_back(glm::vec4(lightOrigin, lightRadius));
                tryAddLegacyLight(lightOrigin);
            } break;
            case SceneLight::Type::Spot: {
                if (m_activeSceneLights.spotColor.size() >= kMaxSceneLightsPerType) break;
                const float outerCone = floatFromSetting(light.outerCone).value_or(45.0f);
                m_activeSceneLights.spotColor.push_back(packedColor);
                m_activeSceneLights.spotOrigin.push_back(glm::vec4(lightOrigin, lightRadius));
                m_activeSceneLights.spotDirection.push_back(glm::vec4(emitDir, coneCosineFromDegrees(outerCone)));
                tryAddLegacyLight(lightOrigin);
            } break;
            case SceneLight::Type::Tube: {
                if (m_activeSceneLights.tubeColor.size() >= kMaxSceneLightsPerType) break;
                const float sourceSize = std::max(0.0f, floatFromSetting(light.lightSourceSize).value_or(lightRadius));
                const glm::vec3 axis = rotatedUnitVector(glm::vec3(1.0f, 0.0f, 0.0f), lightAngles);
                const glm::vec3 halfSpan = axis * (sourceSize * 0.5f);
                const glm::vec3 originA = lightOrigin - halfSpan;
                const glm::vec3 originB = lightOrigin + halfSpan;
                m_activeSceneLights.tubeColor.push_back(packedColor);
                m_activeSceneLights.tubeOriginA.push_back(glm::vec4(originA, lightRadius));
                m_activeSceneLights.tubeOriginB.push_back(glm::vec4(originB, lightRadius));
                tryAddLegacyLight(0.5f * (originA + originB));
            } break;
            case SceneLight::Type::Directional: {
                if (m_activeSceneLights.directionalColor.size() >= kMaxSceneLightsPerType) break;
                // WE directional lights use local -X as the direction from a
                // shaded surface toward the light.  Spot lights use the -Z
                // emitter axis, so sharing `emitDir` here rotates the sun by
                // 90 degrees (Saturn RDC EID428: -0.996719,0,0.080936).
                const glm::vec3 worldToLight =
                    rotatedUnitVector(glm::vec3(-1.0f, 0.0f, 0.0f), lightAngles);
                const glm::vec4 directionalColor(lightColor * lightIntensity, 1.0f);
                m_activeSceneLights.directionalColor.push_back(directionalColor);
                m_activeSceneLights.directionalDirection.push_back(glm::vec4(worldToLight, 0.0f));
                if (envFlag("SCENE_LIGHT_TRACE", false)) {
                    sLog.out("[SceneLightTrace] id=", light.id,
                             " type=directional angles=", lightAngles.x, ",",
                             lightAngles.y, ",", lightAngles.z,
                             " color=", directionalColor.x, ",", directionalColor.y, ",",
                             directionalColor.z, ",", directionalColor.w,
                             " direction=", worldToLight.x, ",",
                             worldToLight.y, ",", worldToLight.z);
                }
            } break;
        }

        (void)addedLegacyLight;
    }

    // Collect object ids that other passes sample as `_rt_imageLayerComposite_<id>_*`
    // texture sources (e.g. lost_cat's Clouds LAYER2 g_Texture3 reads the invisible
    // 4x4 "(necessary for layered clouds)" object's composite RT).  Such objects must
    // run their local material/effect chain to populate that RT even when invisible,
    // so they are exempt from the blanket invisible-object early-out in
    // renderImageObjectImpl.  Narrow allow-list (NOT all invisible objects) so the
    // m3 invisible-object perf guard is preserved.
    m_layerCompositeSourceIds = preparedPlan.imageLayerCompositeSourceIds;
    {
        for (size_t i = 0; i < scene.models.size(); ++i) {
            if (transformResolver.resolveModelVisible(scene.models[i])) {
                for (int objectId : preparedPlan.modelLayerCompositeSourceIds[i]) {
                    m_layerCompositeSourceIds.insert(objectId);
                }
            }
        }
        if (envFlag("SCENE_LAYER_COMPOSITE_SOURCE_TRACE", false)) {
            std::vector<int> ids(m_layerCompositeSourceIds.begin(), m_layerCompositeSourceIds.end());
            std::sort(ids.begin(), ids.end());
            std::ostringstream oss;
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i) oss << ',';
                oss << ids[i];
            }
            sLog.out("[LayerCompositeSource] scanned ids=", oss.str());
        }
    }

    // DEBUG: SCENE_DUMP_OBJECTS=1 — one-time dump of the resolved draw order
    // (name / size / pass counts) to plan per-layer GPU-time A/B isolation.
    {
        static bool sDumpedObjects = false;
        const char* dumpEnv = ::getenv("SCENE_DUMP_OBJECTS");
        if (!sDumpedObjects && dumpEnv && dumpEnv[0] == '1') {
            sDumpedObjects = true;
            sLog.out("[ObjDump] === render order: ", renderOrder.size(), " image objects ===");
            for (size_t i = 0; i < renderOrder.size(); ++i) {
                const SceneObject& o = *renderOrder[i];
                sLog.out("[ObjDump] #", (int)i, " sceneIdx=", o.sceneIndex, " id=", o.id,
                         " size=", (int)o.size.x, "x", (int)o.size.y,
                         " mat=", (int)o.materialPasses.size(), " eff=", (int)o.effectPasses.size(),
                         " text=", o.textLayer ? 1 : 0, " name=\"", o.name, "\"");
                auto readsScene = [](const auto& ep) {
                    auto isScene = [](const std::string& n) {
                        return n == "previous" || n == "_rt_FullFrameBuffer" ||
                               n == "_rt_FullFrameBuffer_Copy";
                    };
                    for (const auto& tb : ep.textures) if (isScene(tb.name)) return true;
                    for (const auto& b : ep.binds) if (isScene(b.second)) return true;
                    return false;
                };
                for (size_t p = 0; p < o.effectPasses.size(); ++p) {
                    const auto& ep = o.effectPasses[p];
                    sLog.out("[ObjDump]      eff#", (int)p, " shader=", ep.shaderName,
                             " target=", ep.target.value_or("(pingpong)"),
                             " readsScene=", readsScene(ep) ? 1 : 0);
                }
            }
        }
    }

    int maxVisibleParticleSceneIndex = std::numeric_limits<int>::min();
    bool hasVisibleParticles = false;
    for (const auto& pobj : scene.particles) {
        const bool particleVisible = transformResolver.resolveParticleVisible(pobj);
        if (!particleVisible) continue;
        hasVisibleParticles = true;
        maxVisibleParticleSceneIndex = std::max(maxVisibleParticleSceneIndex, pobj.sceneIndex);
    }
    std::vector<const SceneObject*> overlayAfterParticles;
    std::unordered_set<int> overlayAfterParticleIds;
    if (hasVisibleParticles) {
        for (const auto* objPtr : renderOrder) {
            if (objPtr->sceneIndex > maxVisibleParticleSceneIndex) {
                overlayAfterParticles.push_back(objPtr);
                overlayAfterParticleIds.insert(objPtr->id);
            }
        }
    }

    auto shaderUsesDynamicInputs = [&](const std::string& shaderName) -> bool {
        if (shaderName.empty()) return false;
        if (auto it = m_shaderDynamicCache.find(shaderName); it != m_shaderDynamicCache.end()) {
            return it->second;
        }

        auto containsDynamicToken = [](const std::string& source) -> bool {
            static constexpr const char* kTokens[] = {
                "g_Time",
                "g_AudioSpectrum",
                "AUDIOPROCESSING",
                "g_Mouse",
                "g_Cursor",
                "linkMouse",
                "lockToPointer",
            };
            for (const char* token : kTokens) {
                if (source.find(token) != std::string::npos) return true;
            }
            return false;
        };

        bool dynamic = false;
        try {
            dynamic = dynamic || containsDynamicToken(assets.vertexShader(shaderName));
        } catch (...) {
        }
        try {
            dynamic = dynamic || containsDynamicToken(assets.fragmentShader(shaderName));
        } catch (...) {
        }
        m_shaderDynamicCache[shaderName] = dynamic;
        return dynamic;
    };

    auto textureBindingIsDynamic = [&](const std::string& name) -> bool {
        if (name.empty()) return false;
        if (name == "previous") return true;
        if (name == "$mediaPreviousThumbnail" || name == "$mediaThumbnail") return true;
        if (scene.videoControls.find(name) != scene.videoControls.end()) return true;
        return false;
    };

    auto shaderHasTemporalInputs = [&](const std::string& shaderName) -> bool {
        if (shaderName == "genericimage2" ||
            shaderName == "genericimage3" ||
            shaderName == "genericimage4") {
            return false;
        }
        return shaderUsesDynamicInputs(shaderName);
    };

    auto passHasDynamicInputs = [&](const ScenePass& pass) -> bool {
        if (pass.effectVisible && pass.effectVisible->property != nullptr) return true;
        if (shaderUsesDynamicInputs(pass.shaderName)) return true;
        if (pass.source.has_value() && textureBindingIsDynamic(*pass.source)) return true;
        if (pass.target.has_value() && textureBindingIsDynamic(*pass.target)) return true;
        for (const auto& tb : pass.textures) {
            if (textureBindingIsDynamic(tb.name)) return true;
        }
        for (const auto& [_, boundName] : pass.binds) {
            if (textureBindingIsDynamic(boundName)) return true;
        }
        return false;
    };

    auto passHasTemporalInputs = [&](const ScenePass& pass) -> bool {
        if (pass.effectVisible && pass.effectVisible->property != nullptr) return true;
        if (shaderHasTemporalInputs(pass.shaderName)) return true;
        if (pass.source.has_value() && textureBindingIsDynamic(*pass.source)) return true;
        if (pass.target.has_value() && textureBindingIsDynamic(*pass.target)) return true;
        for (const auto& tb : pass.textures) {
            if (textureBindingIsDynamic(tb.name)) return true;
        }
        for (const auto& [_, boundName] : pass.binds) {
            if (textureBindingIsDynamic(boundName)) return true;
        }
        return false;
    };

    // R4 Prepared Render Plan v2. Shader-source inspection and pass-binding
    // classification are scene-static. Keep only the two truly live checks
    // (resolved parallax depth and user-controlled effect visibility) on the
    // per-frame path.
    if (!preparedPlan.dynamicFactsValid) {
        preparedPlan.objectDynamicFacts.clear();
        preparedPlan.objectDynamicFacts.resize(scene.objects.size());
        for (size_t objectIndex = 0; objectIndex < scene.objects.size(); ++objectIndex) {
            const SceneObject& obj = scene.objects[objectIndex];
            auto& facts = preparedPlan.objectDynamicFacts[objectIndex];
            facts.parallaxCandidate =
                imageRootAcceptsCameraParallax(obj.fullscreen, obj.autosize);
            facts.baseDynamic =
                obj.puppetController != nullptr ||
                (obj.textLayer && !obj.textScript.empty()) ||
                obj.alphaAnimation.has_value() ||
                obj.colorBlendMode > 0;
            facts.baseTemporalDynamic =
                obj.puppetController != nullptr ||
                (obj.textLayer && !obj.textScript.empty()) ||
                obj.alphaAnimation.has_value();

            for (const auto& pass : obj.materialPasses) {
                if (pass.blending != WallpaperEngine::Data::Model::BlendingMode_Normal) {
                    facts.baseDynamic = true;
                }
                if (passHasDynamicInputs(pass)) facts.baseDynamic = true;
                if (passHasTemporalInputs(pass)) facts.baseTemporalDynamic = true;
            }
            for (size_t passIndex = 0; passIndex < obj.effectPasses.size(); ++passIndex) {
                const ScenePass& pass = obj.effectPasses[passIndex];
                if (pass.effectVisible && pass.effectVisible->property != nullptr) {
                    // A user property can toggle this pass at any time, so the
                    // object is dynamic even while the pass is currently hidden.
                    facts.baseDynamic = true;
                    facts.baseTemporalDynamic = true;
                    continue;
                }
                if (passHasDynamicInputs(pass)) {
                    facts.dynamicEffectPassIndices.push_back(passIndex);
                }
                if (passHasTemporalInputs(pass)) {
                    facts.temporalEffectPassIndices.push_back(passIndex);
                }
            }

            if (obj.materialPasses.size() == 1) {
                const ScenePass& pass = obj.materialPasses.front();
                facts.materialPrepassFactsValid = true;
                facts.materialBindingsStableExceptSpritesheets =
                    !pass.source.has_value() && !pass.target.has_value();
                auto classifyFixedBinding = [&](const std::string& name) {
                    if (name.empty()) return;
                    if (name == "previous" ||
                        name == "$mediaPreviousThumbnail" ||
                        name == "$mediaThumbnail" ||
                        isRtName(name) ||
                        scene.videoControls.find(name) != scene.videoControls.end()) {
                        facts.materialBindingsStableExceptSpritesheets = false;
                        return;
                    }
                    // TextureLoader learns spritesheet metadata lazily, after a
                    // texture has loaded. Preserve that live check, but avoid all
                    // other string/property classification on subsequent frames.
                    facts.materialSpritesheetCandidateNames.push_back(name);
                };
                for (const auto& binding : pass.textures) {
                    if (!binding.userTexturePropertyName.empty()) {
                        facts.materialBindingsNeedRuntimeResolution = true;
                        continue;
                    }
                    classifyFixedBinding(binding.name);
                }
                for (const auto& [slot, name] : pass.binds) {
                    (void)slot;
                    classifyFixedBinding(name);
                }
                facts.materialShaderCacheable =
                    pass.shaderName.empty() ||
                    pass.shaderName == "flat" ||
                    pass.shaderName == "genericimage2" ||
                    pass.shaderName == "genericimage3" ||
                    pass.shaderName == "genericimage4";
                facts.materialBlendCacheable =
                    pass.blending == WallpaperEngine::Data::Model::BlendingMode_Normal ||
                    pass.blending == WallpaperEngine::Data::Model::BlendingMode_Translucent ||
                    pass.blending == WallpaperEngine::Data::Model::BlendingMode_Additive;
            }
        }
        preparedPlan.dynamicFactsValid = true;
    }

    auto objectIsDynamic = [&](const SceneObject& obj) -> bool {
        const PreparedObjectFacts* facts = preparedObjectFactsFor(obj);
        if (!facts || facts->baseDynamic) return true;
        const glm::vec2 effectiveParallaxDepth = resolveObjectParallaxDepth(obj);
        if (scene.parallax.enabled && facts->parallaxCandidate &&
            (std::abs(effectiveParallaxDepth.x) > 0.0001f || std::abs(effectiveParallaxDepth.y) > 0.0001f)) {
            return true;
        }
        for (const size_t passIndex : facts->dynamicEffectPassIndices) {
            if (passIndex < obj.effectPasses.size() &&
                scenePassEffectVisible(obj.effectPasses[passIndex])) {
                return true;
            }
        }
        return false;
    };

    auto objectHasTemporalDynamicInputs = [&](const SceneObject& obj) -> bool {
        const PreparedObjectFacts* facts = preparedObjectFactsFor(obj);
        if (!facts || facts->baseTemporalDynamic) return true;
        const glm::vec2 effectiveParallaxDepth = resolveObjectParallaxDepth(obj);
        if (scene.parallax.enabled && facts->parallaxCandidate &&
            (std::abs(effectiveParallaxDepth.x) > 0.0001f ||
             std::abs(effectiveParallaxDepth.y) > 0.0001f)) {
            return true;
        }
        for (const size_t passIndex : facts->temporalEffectPassIndices) {
            if (passIndex < obj.effectPasses.size() &&
                scenePassEffectVisible(obj.effectPasses[passIndex])) {
                return true;
            }
        }
        return false;
    };
    auto objectHasTemporalDynamicInputsPrepared = [&](const SceneObject& obj) -> bool {
        return objectHasTemporalDynamicInputs(obj);
    };

    // [renderImageObject lambda removed — now renderImageObjectImpl()]
    // ── Create per-frame context for extracted methods ──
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
    ctx.maskBoundaryReconstructionEnabled = maskBoundaryReconstructionEnabled;
    ctx.maskBoundaryReconstructionScale =
        std::clamp(maskBoundaryReconstructionScale, 0.25f, 0.75f);
    ctx.resolution = activeResolution;
    ctx.temporalMotionTexture = temporalMotionTexture;
    ctx.temporalReactiveMaskTexture = temporalReactiveMaskTexture;
    ctx.shaderMotionOutputEnabled = shaderMotionOutputEnabled && temporalMotionTexture != nil;
    ctx.temporalMotionTextureNeedsClear =
        ctx.shaderMotionOutputEnabled &&
        envFlag("SCENE_SHADER_MOTION_DEFER_TEMPORAL_CLEAR", false);
    ctx.textSupersampleScale = std::max(textSupersampleScale, 1.0f);
    ctx.scriptAnimationEvents = scriptAnimationEventState;
    ctx.frameIndex = m_frameCounter++;
    m_rts.beginFrame(ctx.frameIndex);
    ctx.frameStats = frameStats;
    static const bool encoderBreakStatsEnabled =
        envFlag("SCENE_ENCODER_BREAK_STATS", false);
    ctx.encoderBoundaryStats.enabled = encoderBreakStatsEnabled;
    ctx.finalQuadDebug = finalQuadDebug;
    ctx.finalQuadDebugObject = finalQuadDebugObject;
    ctx.fullKnownEmpty = fullKnownEmpty;
    ctx.writtenRTs = std::move(writtenRTs);
    ctx.orthoSize = orthoSize;
    ctx.orthoSafe = orthoSafe;
    ctx.outputSize = outputSize;
    ctx.compSize = compSize;
    ctx.viewportCropActive = viewportCropActive;
    ctx.viewportSceneScissorEnabled = kViewportSceneScissor;
    ctx.viewportEffectScissorEnabled = kViewportEffectScissor;
    ctx.viewportVisibleUvRect = glm::vec4(visibleUvMin.x, visibleUvMin.y,
                                          visibleUvMax.x, visibleUvMax.y);
    ctx.viewportSceneScissorGuardPx = kViewportSceneScissorGuardPx;
    ctx.viewportEffectScissorGuardPx = kViewportEffectScissorGuardPx;
    ctx.nearZ = nearZ;
    ctx.farZ = farZ;
    ctx.viewProj = orthographicSceneViewProjection(scene, ctx.orthoSafe,
                                                   ctx.nearZ, ctx.farZ);
    ctx.fullPrimary = fullPrimary;
    ctx.fullSecondary = fullSecondary;
    ctx.full = full;
    ctx.fullRtName = fullRtName;
    ctx.fullPingPongDirtyValid = fullPingPongDirtyValid;
    ctx.fullPingPongDirtyRect = fullPingPongDirtyRect;
    ctx.finalSceneClear = finalSceneClear;
    ctx.finalSceneWriteMask = finalSceneWriteMask;
    ctx.dtSeconds = dtSeconds;
    ctx.evaluatedScene = &evaluatedScene;
    ctx.sceneGraph = &sceneGraph;
    ctx.transformResolver = &transformResolver;
    ctx.renderObjectIndexById = &preparedPlan.objectIndexById;
    ctx.renderOrder = std::span<const SceneObject* const>(
        preparedPlan.renderOrder.data(), preparedPlan.renderOrder.size());
    ctx.maxVisibleParticleSceneIndex = maxVisibleParticleSceneIndex;
    ctx.hasVisibleParticles = hasVisibleParticles;
    ctx.overlayAfterParticles = std::move(overlayAfterParticles);
    ctx.overlayAfterParticleIds = std::move(overlayAfterParticleIds);

    renderDirectionalShadowPhase(ctx);
    renderModelPhase(ctx);

    // Compose-layer FBO dispatch state (experimental path).
    // handledComposeChildIds: children that have already been drawn as part
    // of their compose group's FBO pass — subsequent appearances in
    // renderOrder are skipped.  firedComposeGroups: deduplicates calls to
    // renderComposeGroupCtx when the passthrough anchor reappears (e.g. in
    // the aggressive static+dynamic split).
    std::unordered_set<int> handledComposeChildIds;
    std::unordered_set<int> firedComposeGroups;
    static const bool kComposeFBOCache = envFlag("SCENE_COMPOSELAYER_FBO_CACHE", false);
    const bool composeFBOCacheEnabled = composeFBOEnabled && kComposeFBOCache;
    // Profiling-only upper-bound mode: intentionally ignores temporal
    // invalidation so we can measure CPU/encoder savings from skipping
    // compose children.  Visual correctness is not guaranteed when time,
    // audio, video, mouse, or script-driven inputs are active.
    static const bool kComposeFBOCacheForce = envFlag("SCENE_COMPOSELAYER_FBO_CACHE_FORCE", false);
    const bool composeFBOCacheForce = composeFBOCacheEnabled && kComposeFBOCacheForce;
    static const bool composeFBOCacheTrace = envFlag("SCENE_COMPOSELAYER_FBO_CACHE_TRACE", false);
    static const bool composeFBOTrace = envFlag("SCENE_COMPOSELAYER_FBO_TRACE", false);
    static const bool composeFBOChildStats =
        envFlag("SCENE_COMPOSELAYER_FBO_CHILD_STATS", false);
    const bool composeFBOChildStatsEnabled =
        composeFBOChildStats || composeFBOCacheTrace || composeFBOTrace;
    static const bool composeOwnerPassesAllowed =
        envFlag("SCENE_COMPOSELAYER_FBO_ALLOW_OWNER_PASSES", false);
    static const bool composeOwnerEffectsEnabled =
        envFlag("SCENE_COMPOSELAYER_FBO_OWNER_EFFECTS", false);

    auto composeHashCombineBytes = [&](uint64_t& h, const void* data, size_t len) {
        if (!data || len == 0) return;
        const uint64_t part = fnv1a64(data, len);
        h ^= part + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    };
    auto composeHashCombineString = [&](uint64_t& h, const std::string& value) {
        composeHashCombineBytes(h, value.data(), value.size());
    };
    auto composeHashPass = [&](uint64_t& h, const ScenePass& pass) {
        composeHashCombineString(h, pass.shaderName);
        composeHashCombineBytes(h, &pass.type, sizeof(pass.type));
        composeHashCombineBytes(h, &pass.blending, sizeof(pass.blending));
        if (pass.source.has_value()) composeHashCombineString(h, *pass.source);
        if (pass.target.has_value()) composeHashCombineString(h, *pass.target);
        for (const auto& tb : pass.textures) {
            composeHashCombineBytes(h, &tb.index, sizeof(tb.index));
            composeHashCombineString(h, tb.name);
            composeHashCombineString(h, tb.fallbackName);
        }
        for (const auto& [slot, name] : pass.binds) {
            composeHashCombineBytes(h, &slot, sizeof(slot));
            composeHashCombineString(h, name);
        }
    };
    auto composeHashObject = [&](uint64_t& h, const SceneObject& obj) {
        const ResolvedTransform resolved = resolveTransform(obj);
        const bool isVisible = resolveObjectVisible(obj);
        const float alpha = floatFromSetting(obj.alpha).value_or(1.0f);
        const glm::vec4 color = evalObjectColor4(obj);

        composeHashCombineBytes(h, &obj.id, sizeof(obj.id));
        composeHashCombineBytes(h, &obj.sceneIndex, sizeof(obj.sceneIndex));
        composeHashCombineString(h, obj.name);
        composeHashCombineBytes(h, &isVisible, sizeof(isVisible));
        composeHashCombineBytes(h, &resolved.origin, sizeof(resolved.origin));
        composeHashCombineBytes(h, &resolved.scale, sizeof(resolved.scale));
        composeHashCombineBytes(h, &resolved.anglesDeg, sizeof(resolved.anglesDeg));
        composeHashCombineBytes(h, &alpha, sizeof(alpha));
        composeHashCombineBytes(h, &color, sizeof(color));
        composeHashCombineBytes(h, &obj.size, sizeof(obj.size));
        composeHashCombineBytes(h, &obj.cropOffset, sizeof(obj.cropOffset));
        composeHashCombineBytes(h, &obj.fullscreen, sizeof(obj.fullscreen));
        composeHashCombineBytes(h, &obj.solidLayer, sizeof(obj.solidLayer));
        composeHashCombineBytes(h, &obj.autosize, sizeof(obj.autosize));
        composeHashCombineBytes(h, &obj.colorBlendMode, sizeof(obj.colorBlendMode));
        composeHashCombineBytes(h, &obj.textLayer, sizeof(obj.textLayer));
        if (obj.textLayer) {
            composeHashCombineString(h, obj.text);
            composeHashCombineString(h, obj.textFont);
            composeHashCombineBytes(h, &obj.textPointSize, sizeof(obj.textPointSize));
            composeHashCombineBytes(h, &obj.textPadding, sizeof(obj.textPadding));
            composeHashCombineBytes(h, &obj.textLimitWidth, sizeof(obj.textLimitWidth));
            composeHashCombineBytes(h, &obj.textLimitUseEllipsis, sizeof(obj.textLimitUseEllipsis));
            composeHashCombineBytes(h, &obj.textBlockAlign, sizeof(obj.textBlockAlign));
            composeHashCombineBytes(h, &obj.textMaxWidth, sizeof(obj.textMaxWidth));
            composeHashCombineBytes(h, &obj.textMaxRows, sizeof(obj.textMaxRows));
            composeHashCombineString(h, obj.textAnchor);
            composeHashCombineString(h, obj.textHorizontalAlign);
            composeHashCombineString(h, obj.textVerticalAlign);
            composeHashCombineString(h, obj.textDepthTest);
            composeHashCombineBytes(h, &obj.textOpaqueBackground, sizeof(obj.textOpaqueBackground));
            composeHashCombineBytes(h, &obj.textBackgroundColor, sizeof(obj.textBackgroundColor));
        }
        for (const auto& pass : obj.materialPasses) composeHashPass(h, pass);
        for (const auto& pass : obj.effectPasses) {
            if (!scenePassEffectVisible(pass)) continue;
            composeHashPass(h, pass);
        }
    };
    auto composeHashEvaluatedNode = [&](uint64_t& h, int objectId) {
        const EvaluatedLayerNode* node = evaluatedScene.findNode(objectId);
        const bool hasNode = node != nullptr;
        composeHashCombineBytes(h, &hasNode, sizeof(hasNode));
        if (!node) return;

        composeHashCombineBytes(h, &node->id, sizeof(node->id));
        composeHashCombineBytes(h, &node->parentId, sizeof(node->parentId));
        composeHashCombineBytes(h, &node->sceneIndex, sizeof(node->sceneIndex));
        composeHashCombineBytes(h, &node->kind, sizeof(node->kind));
        composeHashCombineString(h, node->name);
        composeHashCombineBytes(h, &node->local.origin, sizeof(node->local.origin));
        composeHashCombineBytes(h, &node->local.scale, sizeof(node->local.scale));
        composeHashCombineBytes(h, &node->local.anglesDeg, sizeof(node->local.anglesDeg));
        composeHashCombineBytes(h, &node->local.visible, sizeof(node->local.visible));
        composeHashCombineBytes(h, &node->local.alpha, sizeof(node->local.alpha));
        composeHashCombineBytes(h, &node->local.color, sizeof(node->local.color));
        composeHashCombineBytes(h, &node->transform.authoritative, sizeof(node->transform.authoritative));
        composeHashCombineBytes(h, &node->transform.attachmentResolved, sizeof(node->transform.attachmentResolved));
        composeHashCombineBytes(h, &node->transform.worldOrigin, sizeof(node->transform.worldOrigin));
        composeHashCombineBytes(h, &node->transform.worldScale, sizeof(node->transform.worldScale));
        composeHashCombineBytes(h, &node->transform.worldAnglesDeg, sizeof(node->transform.worldAnglesDeg));
        composeHashCombineBytes(h, &node->flags.visible, sizeof(node->flags.visible));
        composeHashCombineBytes(h, &node->flags.usesAttachmentSpace, sizeof(node->flags.usesAttachmentSpace));
        composeHashCombineBytes(h, &node->flags.usesNodeRootedYBasis, sizeof(node->flags.usesNodeRootedYBasis));
        composeHashCombineBytes(h, &node->inherited.parallaxDepth, sizeof(node->inherited.parallaxDepth));
        const auto& g = node->geometry;
        composeHashCombineBytes(h, &g.objSize, sizeof(g.objSize));
        composeHashCombineBytes(h, &g.croppedSize, sizeof(g.croppedSize));
        composeHashCombineBytes(h, &g.logicalSize, sizeof(g.logicalSize));
        composeHashCombineBytes(h, &g.visibleOffsetInLogical, sizeof(g.visibleOffsetInLogical));
        composeHashCombineBytes(h, &g.authoredOriginScreen, sizeof(g.authoredOriginScreen));
        composeHashCombineBytes(h, &g.restoreAutosizeCanvas, sizeof(g.restoreAutosizeCanvas));
        composeHashCombineBytes(h, &g.restoreAutosizeFinalQuad, sizeof(g.restoreAutosizeFinalQuad));
        composeHashCombineBytes(h, &g.useAspectFit, sizeof(g.useAspectFit));
        composeHashCombineBytes(h, &g.aspectFitScale, sizeof(g.aspectFitScale));
        composeHashCombineBytes(h, &g.aspectFitOffset, sizeof(g.aspectFitOffset));
    };
    auto evaluatedObjectBounds = [&](int objectId,
                                     glm::vec2& outTL,
                                     glm::vec2& outBR) -> bool {
        const EvaluatedLayerNode* node = evaluatedScene.findNode(objectId);
        if (!node) return false;
        const auto& g = node->geometry;
        if (g.objSize.x <= 0.0f || g.objSize.y <= 0.0f) return false;
        const glm::vec2 size = g.restoreAutosizeCanvas ? g.logicalSize : g.objSize;
        const glm::vec2 scaled(size.x * node->transform.worldScale.x,
                               size.y * node->transform.worldScale.y);
        const glm::vec2 halfAbs(std::abs(scaled.x) * 0.5f,
                                std::abs(scaled.y) * 0.5f);
        outTL = g.authoredOriginScreen - halfAbs;
        outBR = g.authoredOriginScreen + halfAbs;
        return true;
    };
    auto evaluatedObjectViewportBounds = [&](const SceneObject& obj,
                                             glm::vec2& outLo,
                                             glm::vec2& outHi) -> bool {
        const EvaluatedLayerNode* node = evaluatedScene.findNode(obj.id);
        if (!node) return false;
        const auto& g = node->geometry;
        if (g.objSize.x <= 0.0f || g.objSize.y <= 0.0f) return false;

        if (objectHasModelSpaceAncestor(scene, obj) &&
            envFlag("SCENE_SOLID_IMAGE_BILLBOARD", true)) {
            const ResolvedTransform modelSpaceResolved =
                ctx.transformResolver->resolveObjectModelTransform(obj);
            const float targetW = full ? (float)full.width : std::max(ctx.orthoSafe.x, 1.0f);
            const float targetH = full ? (float)full.height : std::max(ctx.orthoSafe.y, 1.0f);
            const SceneBillboardProjection projected =
                projectBillboardToClip(scene, modelSpaceResolved.origin,
                                       modelSpaceResolved.scale, g.objSize,
                                       targetW, targetH);

            bool any = false;
            glm::vec2 lo(std::numeric_limits<float>::max());
            glm::vec2 hi(-std::numeric_limits<float>::max());
            for (const WEQuadVertex& v : projected.clipQuad) {
                if (!std::isfinite(v.px) || !std::isfinite(v.py)) continue;
                const glm::vec2 p((v.px * 0.5f + 0.5f) * ctx.orthoSafe.x,
                                  (0.5f - v.py * 0.5f) * ctx.orthoSafe.y);
                lo.x = std::min(lo.x, p.x);
                lo.y = std::min(lo.y, p.y);
                hi.x = std::max(hi.x, p.x);
                hi.y = std::max(hi.y, p.y);
                any = true;
            }
            if (any && hi.x > lo.x && hi.y > lo.y) {
                outLo = lo;
                outHi = hi;
                return true;
            }
        }

        glm::vec2 tl, br;
        if (!evaluatedObjectBounds(obj.id, tl, br)) return false;
        const glm::vec2 a = scenePointToVisibleViewport(ctx, tl);
        const glm::vec2 b = scenePointToVisibleViewport(ctx, br);
        outLo = glm::vec2(std::min(a.x, b.x), std::min(a.y, b.y));
        outHi = glm::vec2(std::max(a.x, b.x), std::max(a.y, b.y));
        return true;
    };

    // --- Cursor delivery to object scripts (requires the JS runtime) ---
    // Mouse movement dispatches cursorEnter/Leave on topmost hoverable objects, while a
    // pending left-click (set by the app on mouse-down, or SCENE_FORCE_CLICK for headless
    // testing) dispatches cursorClick to the topmost clickable object. Handlers run inside
    // the JS runtime (shared state / animations); visible script side effects may land on
    // the next frame's read-back.
    if (scene.scriptRuntime) {
        const bool cursorDebug = envFlag("SCENE_CURSOR_DEBUG", false);
        auto cursorWorldForEvent = [&](glm::vec2 pos01) {
            const glm::vec2 world = cursorWorldPositionFromViewport01(
                pos01, ctx.orthoSize, ctx.orthoSafe);
            return ScriptVec3{world.x, world.y, 0.0};
        };
        auto dispatchCursorEvent = [&](int runtimeObjectId,
                                       const char* type,
                                       glm::vec2 pos01) {
            return scene.scriptRuntime->dispatchCursorEvent(
                runtimeObjectId, type, pos01.x, pos01.y,
                cursorWorldForEvent(pos01));
        };
        // One-shot synthetic injection for headless verification.
        static bool s_forcedClickDone = false;
        if (!s_forcedClickDone) {
            if (const char* fc = ::getenv("SCENE_FORCE_CLICK"); fc && *fc) {
                float fx = 0.5f, fy = 0.5f;
                if (std::sscanf(fc, "%f,%f", &fx, &fy) == 2) scene.pendingClick01 = glm::vec2(fx, fy);
                s_forcedClickDone = true;
            }
            if (const char* fo = ::getenv("SCENE_FORCE_CLICK_OBJECT"); fo && *fo) {
                for (const auto& obj : scene.objects) {
                    const bool match = (std::to_string(obj.id) == fo) ||
                                       (!obj.name.empty() && obj.name.find(fo) != std::string::npos);
                    if (!match) continue;
                    auto it = scene.jsRuntimeObjId.find(obj.id);
                    if (it == scene.jsRuntimeObjId.end()) continue;
                    if (dispatchCursorEvent(it->second, "cursorClick", glm::vec2(0.5f)))
                        sLog.out("[Cursor] forced cursorClick -> ", obj.name, " (id ", obj.id, ")");
                }
                s_forcedClickDone = true;
            }
        }

        auto runtimeObjectHandlesAny = [&](int runtimeObjId,
                                           std::initializer_list<const char*> types) -> bool {
            for (const char* type : types) {
                if (scene.scriptRuntime->objectHandlesCursor(runtimeObjId, type)) return true;
            }
            return false;
        };

        auto findTopmostCursorObject = [&](const glm::vec2& pos01,
                                           std::initializer_list<const char*> handlers,
                                           const char* debugKind) -> int {
            const glm::vec2 posVp = pos01 * ctx.orthoSafe;  // visible-ortho px, top-left
            int bestObjId = -1;
            int bestRenderIdx = -1;
            int bestPriority = -1;
            for (size_t i = 0; i < scene.objects.size(); ++i) {
                const SceneObject& obj = scene.objects[i];
                auto it = scene.jsRuntimeObjId.find(obj.id);
                if (it == scene.jsRuntimeObjId.end()) continue;
                if (!runtimeObjectHandlesAny(it->second, handlers)) continue;
                if (objectHasOutlineBillboardMaterial(obj)) {
                    continue;
                }
                const bool visibleForCursor = resolveObjectVisible(obj);
                const bool allowHiddenHoverHitbox =
                    debugKind && std::strcmp(debugKind, "hover") == 0 &&
                    runtimeObjectHandlesAny(it->second, {"cursorEnter", "cursorLeave"});
                if (!visibleForCursor && !allowHiddenHoverHitbox) continue;
                glm::vec2 lo, hi;
                if (!evaluatedObjectViewportBounds(obj, lo, hi)) continue;
                if (cursorDebug && debugKind && std::string(debugKind) != "hover")
                    sLog.out("[Cursor] ", debugKind, " id ", obj.id, " '", obj.name,
                             "' vp=[", lo.x, ",", lo.y, " .. ", hi.x, ",", hi.y,
                             "] pos=", posVp.x, ",", posVp.y);
                if (posVp.x < lo.x || posVp.x > hi.x || posVp.y < lo.y || posVp.y > hi.y) continue;
                if (cursorDebug && debugKind && std::string(debugKind) == "hover")
                    sLog.out("[Cursor] hover hit candidate id ", obj.id, " '", obj.name,
                             "' vp=[", lo.x, ",", lo.y, " .. ", hi.x, ",", hi.y,
                             "] mouse=", posVp.x, ",", posVp.y);
                const int priority = allowHiddenHoverHitbox && !visibleForCursor ? 1 : 0;
                if (priority > bestPriority ||
                    (priority == bestPriority && (int)i >= bestRenderIdx)) {
                    bestPriority = priority;
                    bestRenderIdx = (int)i;
                    bestObjId = obj.id;
                }
            }
            return bestObjId;
        };

        if (scene.mouseInputActive && scene.mousePos01.has_value()) {
            const glm::vec2 hover = *scene.mousePos01;
            const int hoverObjId = findTopmostCursorObject(hover, {"cursorEnter", "cursorLeave"}, "hover");
            if (hoverObjId != scene.cursorHoverObjectId) {
                const int oldObjId = scene.cursorHoverObjectId;
                if (oldObjId >= 0) {
                    auto oldIt = scene.jsRuntimeObjId.find(oldObjId);
                    if (oldIt != scene.jsRuntimeObjId.end() &&
                        scene.scriptRuntime->objectHandlesCursor(oldIt->second, "cursorLeave")) {
                        dispatchCursorEvent(oldIt->second, "cursorLeave", hover);
                        if (cursorDebug) sLog.out("[Cursor] dispatched cursorLeave -> id ", oldObjId);
                    }
                }
                if (hoverObjId >= 0) {
                    auto newIt = scene.jsRuntimeObjId.find(hoverObjId);
                    if (newIt != scene.jsRuntimeObjId.end() &&
                        scene.scriptRuntime->objectHandlesCursor(newIt->second, "cursorEnter")) {
                        dispatchCursorEvent(newIt->second, "cursorEnter", hover);
                        if (cursorDebug) sLog.out("[Cursor] dispatched cursorEnter -> id ", hoverObjId);
                    }
                }
                scene.cursorHoverObjectId = hoverObjId;
            }

            int moveObjId = scene.cursorActiveObjectId;
            auto moveIt = scene.jsRuntimeObjId.find(moveObjId);
            if (moveObjId < 0 || moveIt == scene.jsRuntimeObjId.end() ||
                !scene.scriptRuntime->objectHandlesCursor(moveIt->second, "cursorMove")) {
                moveObjId = findTopmostCursorObject(hover, {"cursorMove"}, "move");
                moveIt = scene.jsRuntimeObjId.find(moveObjId);
            }
            if (moveObjId >= 0 && moveIt != scene.jsRuntimeObjId.end() &&
                scene.scriptRuntime->objectHandlesCursor(moveIt->second, "cursorMove")) {
                dispatchCursorEvent(moveIt->second, "cursorMove", hover);
                if (cursorDebug) sLog.out("[Cursor] dispatched cursorMove -> id ", moveObjId);
            }
        }

        if (scene.pendingCursorDown01.has_value()) {
            const glm::vec2 down = *scene.pendingCursorDown01;
            scene.pendingCursorDown01.reset();
            const int bestObjId = findTopmostCursorObject(down, {"cursorDown", "cursorMove", "cursorUp"}, "down");
            scene.cursorActiveObjectId = bestObjId;
            if (bestObjId >= 0) {
                auto it = scene.jsRuntimeObjId.find(bestObjId);
                if (it != scene.jsRuntimeObjId.end() &&
                    scene.scriptRuntime->objectHandlesCursor(it->second, "cursorDown")) {
                    dispatchCursorEvent(it->second, "cursorDown", down);
                    if (cursorDebug) sLog.out("[Cursor] dispatched cursorDown -> id ", bestObjId);
                }
            }
        }

        if (scene.pendingCursorUp01.has_value()) {
            const glm::vec2 up = *scene.pendingCursorUp01;
            scene.pendingCursorUp01.reset();
            int bestObjId = scene.cursorActiveObjectId;
            auto it = scene.jsRuntimeObjId.find(bestObjId);
            if (bestObjId < 0 || it == scene.jsRuntimeObjId.end()) {
                bestObjId = findTopmostCursorObject(up, {"cursorUp"}, "up");
                it = scene.jsRuntimeObjId.find(bestObjId);
            }
            if (bestObjId >= 0 && it != scene.jsRuntimeObjId.end() &&
                scene.scriptRuntime->objectHandlesCursor(it->second, "cursorUp")) {
                dispatchCursorEvent(it->second, "cursorUp", up);
                if (cursorDebug) sLog.out("[Cursor] dispatched cursorUp -> id ", bestObjId);
            }
            scene.cursorActiveObjectId = -1;
        }

        const bool pointerClickThisFrame = scene.pendingClick01.has_value();
        scene.pointerClickPulse = pointerClickThisFrame ? 1.0f : 0.0f;
        if (scene.pendingClick01.has_value()) {
            const glm::vec2 click = *scene.pendingClick01;
            scene.pendingClick01.reset();
            const glm::vec2 clickVp = click * ctx.orthoSafe;  // visible-ortho px, top-left
            const int bestObjId = findTopmostCursorObject(click, {"cursorClick"}, "click");
            if (bestObjId >= 0) {
                auto it = scene.jsRuntimeObjId.find(bestObjId);
                dispatchCursorEvent(it->second, "cursorClick", click);
                if (cursorDebug) sLog.out("[Cursor] dispatched cursorClick -> id ", bestObjId);
            } else if (cursorDebug) {
                sLog.out("[Cursor] click ", clickVp.x, ",", clickVp.y, " hit no clickable object");
            }
        }
    } else if (scene.pendingClick01.has_value()) {
        scene.pointerClickPulse = 1.0f;
        scene.pendingClick01.reset();
    }

    auto boundsIntersect = [](const glm::vec2& aTL,
                              const glm::vec2& aBR,
                              const glm::vec2& bTL,
                              const glm::vec2& bBR) -> bool {
        return aTL.x < bBR.x && aBR.x > bTL.x &&
               aTL.y < bBR.y && aBR.y > bTL.y;
    };
    auto composeGroupCacheHash = [&](const SceneRuntime::ComposeGroup& group,
                                     std::string* rejectReason) -> uint64_t {
        auto reject = [&](const std::string& reason) -> uint64_t {
            if (rejectReason) *rejectReason = reason;
            return 0;
        };
        if (!composeFBOCacheEnabled) return reject("disabled");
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
        if (firstOrderIndex < 0) {
            return reject("no_render_order_anchor");
        }

        glm::vec2 groupTL(std::numeric_limits<float>::max(),
                          std::numeric_limits<float>::max());
        glm::vec2 groupBR(std::numeric_limits<float>::lowest(),
                          std::numeric_limits<float>::lowest());
        int boundedChildCount = 0;
        for (int childId : group.childIds) {
            glm::vec2 childTL(0.0f), childBR(0.0f);
            if (!evaluatedObjectBounds(childId, childTL, childBR)) continue;
            groupTL = glm::min(groupTL, childTL);
            groupBR = glm::max(groupBR, childBR);
            boundedChildCount++;
        }
        if (boundedChildCount == 0) {
            return reject("no_bounded_children");
        }
        constexpr float kComposeCacheGuardBand = 16.0f;
        groupTL.x -= kComposeCacheGuardBand;
        groupTL.y -= kComposeCacheGuardBand;
        groupBR.x += kComposeCacheGuardBand;
        groupBR.y += kComposeCacheGuardBand;

        auto priorObjectAffectsGroup = [&](const SceneObject& prior) -> bool {
            if (prior.passthrough) {
                return !prior.effectPasses.empty();
            }
            glm::vec2 priorTL(0.0f), priorBR(0.0f);
            if (!evaluatedObjectBounds(prior.id, priorTL, priorBR)) {
                return true;
            }
            return boundsIntersect(priorTL, priorBR, groupTL, groupBR);
        };

        const int firstGroupSceneIndex = ctx.renderOrder[(size_t)firstOrderIndex]
            ? ctx.renderOrder[(size_t)firstOrderIndex]->sceneIndex
            : std::numeric_limits<int>::min();
        if (ctx.hasVisibleParticles) {
            for (const auto& pobj : scene.particles) {
                const bool particleVisible = ctx.transformResolver
                    ? ctx.transformResolver->resolveParticleVisible(pobj)
                    : boolFromSetting(pobj.visible).value_or(true);
                if (!composeFBOCacheForce && particleVisible && pobj.sceneIndex < firstGroupSceneIndex) {
                    return reject("particle_before_group=" + std::to_string(pobj.sceneIndex));
                }
            }
        }

        for (int i = 0; i < firstOrderIndex; ++i) {
            const SceneObject* prior = ctx.renderOrder[(size_t)i];
            if (prior && !priorObjectAffectsGroup(*prior)) {
                continue;
            }
            if (!composeFBOCacheForce && prior && objectHasTemporalDynamicInputsPrepared(*prior)) {
                return reject("temporal_background_obj=" + std::to_string(prior->id));
            }
        }

        for (int childId : group.childIds) {
            auto it = ctx.renderObjectIndexById->find(childId);
            if (it == ctx.renderObjectIndexById->end()) continue;
            const SceneObject& child = scene.objects[it->second];
            if (!composeFBOCacheForce && objectHasTemporalDynamicInputsPrepared(child)) {
                return reject("temporal_child=" + std::to_string(child.id));
            }
        }

        uint64_t h = 0xcbf29ce484222325ull;
        if (composeFBOCacheForce) {
            // Coarse hash for the profiling-only force mode.  RT dimensions
            // are still checked at hit time by renderComposeGroupCtx().
            composeHashCombineBytes(h, &ctx.outputSize, sizeof(ctx.outputSize));
            composeHashCombineBytes(h, &owner.id, sizeof(owner.id));
            for (int childId : group.childIds) {
                composeHashCombineBytes(h, &childId, sizeof(childId));
            }
            return h == 0 ? 1 : h;
        }

        composeHashCombineBytes(h, &groupTL, sizeof(groupTL));
        composeHashCombineBytes(h, &groupBR, sizeof(groupBR));
        composeHashCombineBytes(h, &ctx.outputSize, sizeof(ctx.outputSize));
        composeHashCombineBytes(h, &ctx.orthoSize, sizeof(ctx.orthoSize));
        composeHashCombineBytes(h, &ctx.orthoSafe, sizeof(ctx.orthoSafe));
        composeHashCombineBytes(h, &scene.clearColor, sizeof(scene.clearColor));
        composeHashCombineBytes(h, &scene.clearEnabled, sizeof(scene.clearEnabled));
        composeHashCombineBytes(h, &scene.parallax.enabled, sizeof(scene.parallax.enabled));
        composeHashCombineBytes(h, &owner.id, sizeof(owner.id));

        for (int i = 0; i < firstOrderIndex; ++i) {
            if (const SceneObject* prior = ctx.renderOrder[(size_t)i]) {
                if (!priorObjectAffectsGroup(*prior)) continue;
                composeHashObject(h, *prior);
                composeHashEvaluatedNode(h, prior->id);
            }
        }
        composeHashObject(h, owner);
        composeHashEvaluatedNode(h, owner.id);
        for (int childId : group.childIds) {
            composeHashCombineBytes(h, &childId, sizeof(childId));
            if (auto it = ctx.renderObjectIndexById->find(childId);
                it != ctx.renderObjectIndexById->end()) {
                const SceneObject& child = scene.objects[it->second];
                composeHashObject(h, child);
                composeHashEvaluatedNode(h, child.id);
            }
        }
        return h == 0 ? 1 : h;
    };
    // Wrapper lambdas for remaining code (aggregate cache section + epilogue)
    // In composeFBOEnabled mode: dispatches compose groups at the first
    // appearance of ANY member (passthrough anchor or a child), then marks
    // every childId handled so subsequent appearances are skipped.  Firing
    // at the first-seen child rather than the passthrough handles scenes
    // where a child is pulled forward in renderOrder by its dependency
    // graph (at the cost of rendering the whole group at that child's
    // depth position — acceptable for v0.1 since compose children are
    // conceptually a single depth unit).
    auto dispatchComposeGroupForObject = [&](const SceneObject& obj) -> bool {
        // Returns true if the object was handled (either as part of a
        // freshly fired compose group or because it was already handled).
        if (!composeFBOEnabled) return false;
        if (handledComposeChildIds.contains(obj.id)) return true;
        int anchorOwnerId = -1;
        if (obj.composeLayerOwner >= 0 &&
            obj.composeLayerOwner < (int)scene.objects.size()) {
            // Adopted childless passthroughs anchor to their adopter's group
            // (projectlayer container) so they render interleaved inside it.
            anchorOwnerId = scene.objects[obj.composeLayerOwner].id;
        } else if (obj.passthrough) {
            anchorOwnerId = obj.id;
        }
        if (anchorOwnerId < 0) return false;
        if (auto onlyChild = envInt("SCENE_COMPOSELAYER_FBO_ONLY_CHILD");
            onlyChild.has_value() && obj.id != *onlyChild) {
            return false;
        }
        if (firedComposeGroups.contains(anchorOwnerId)) {
            // Anchor already fired; if this object wasn't in the handled
            // set, the group rejected FBO and the object should fall
            // through to the legacy path.
            return false;
        }
        auto git = scene.composeGroupByOwnerId.find(anchorOwnerId);
        if (git == scene.composeGroupByOwnerId.end()) return false;
        const auto& group = scene.composeGroups[git->second];
        firedComposeGroups.insert(anchorOwnerId);
        bool composeCacheEligible = false;
        uint64_t composeCacheHashValue = 0;
        if (composeFBOCacheEnabled) {
            std::string cacheRejectReason;
            composeCacheHashValue = composeGroupCacheHash(group, &cacheRejectReason);
            composeCacheEligible = composeCacheHashValue != 0;
            if (!composeCacheEligible) {
                ctx.frameStats.composeCacheBypassed++;
                if (composeFBOCacheTrace) {
                    sLog.out("[ComposeGroupFBO] cache_bypass id=", anchorOwnerId,
                             " reason=", cacheRejectReason);
                }
            }
        }
        std::vector<int> renderedComposeChildIds;
        if (composeFBOCacheTrace || composeFBOTrace) {
            int candidateTemporalChildren = 0;
            int candidateStaticChildren = 0;
            for (int childId : group.childIds) {
                auto childIt = ctx.renderObjectIndexById->find(childId);
                if (childIt == ctx.renderObjectIndexById->end()) continue;
                const SceneObject& child = scene.objects[childIt->second];
                if (objectHasTemporalDynamicInputsPrepared(child)) {
                    candidateTemporalChildren++;
                } else {
                    candidateStaticChildren++;
                }
            }
            sLog.out("[ComposeGroupFBO] child_dynamics id=", anchorOwnerId,
                     " static=", candidateStaticChildren,
                     " temporal=", candidateTemporalChildren);
        }
        if (renderComposeGroupCtx(ctx, group, composeCacheEligible, composeCacheHashValue,
                                  &renderedComposeChildIds)) {
            const bool fullGroupHandled =
                renderedComposeChildIds.empty() ||
                renderedComposeChildIds.size() == group.childIds.size();
            const auto& handledIds = renderedComposeChildIds.empty()
                ? group.childIds
                : renderedComposeChildIds;
            if (composeFBOChildStatsEnabled) {
                int handledTemporalChildren = 0;
                int handledStaticChildren = 0;
                for (int cid : handledIds) {
                    auto childIt = ctx.renderObjectIndexById->find(cid);
                    if (childIt == ctx.renderObjectIndexById->end()) continue;
                    const SceneObject& child = scene.objects[childIt->second];
                    if (objectHasTemporalDynamicInputsPrepared(child)) {
                        handledTemporalChildren++;
                    } else {
                        handledStaticChildren++;
                    }
                }
                ctx.frameStats.composeTemporalChildren += handledTemporalChildren;
                ctx.frameStats.composeStaticChildren += handledStaticChildren;
            }
            for (int cid : handledIds) handledComposeChildIds.insert(cid);
            if (group.composeOwnerIndex >= 0 &&
                group.composeOwnerIndex < (int)scene.objects.size()) {
                const SceneObject& owner = scene.objects[group.composeOwnerIndex];
                if (fullGroupHandled) handledComposeChildIds.insert(owner.id);
            }
            return true;
        }
        return false;
	    };
    bool scriptDynamicLayersRendered = false;
    auto renderScriptDynamicLayersOnce = [&]() {
        if (scriptDynamicLayersRendered) return;
        scriptDynamicLayersRendered = true;
        renderScriptDynamicLayers(ctx);
    };
    auto shouldFlushDynamicLayersBeforeObject = [](const SceneObject& obj) {
        return obj.passthrough && !obj.effectPasses.empty();
    };
	    auto renderImageObject = [&](const SceneObject& obj) {
            if (shouldFlushDynamicLayersBeforeObject(obj)) {
                renderScriptDynamicLayersOnce();
            }
	        if (dispatchComposeGroupForObject(obj)) return;
	        renderImageObjectImpl(ctx, obj);
	    };
    auto endSceneEncoder = [&]() {
        endSceneEncoderCtx(ctx, EncoderBreakReason::SubsystemBoundary);
    };
    auto flushPendingColorBlendBatch = [&]() { flushPendingColorBlendBatchCtx(ctx); };
    auto invalidateFullPingPongSync = [&]() { invalidateFullPingPongSyncCtx(ctx); };

    // Interleaved particle rendering: particles render at their author
    // sceneIndex slot rather than all at the end.  long_island's Lens
    // Flare (sun, idx 1) and Blinking Stars (idx 3) must render BETWEEN
    // 8-天空 (idx 0) and 4-岸+海 (idx 7) so the coast/sea image occludes
    // the bottom of the sun (rising sun look).
	    auto interleavedPState = interleavedParticlesBegin(ctx);
	    auto flushParticlesUpToSceneIndex = [&](int maxIdx) {
	        interleavedParticlesFlushUpTo(ctx, *interleavedPState, maxIdx);
	    };
	    auto endParticleEncoder = [&]() {
	        interleavedParticlesEnd(ctx, *interleavedPState);
	    };
    auto dumpFrameStage = [&](const std::string& stage) {
        if (!envFlag("SCENE_DUMP_FRAME_STAGES", false)) return;
        if (const auto frame = envInt("SCENE_DUMP_FRAME_STAGES_FRAME")) {
            if (*frame < 0 || ctx.frameIndex != (uint64_t)*frame) return;
        }
        endSceneEncoderCtx(ctx, EncoderBreakReason::Debug);
        id<MTLTexture> tex = sampleableSceneTextureCtx(ctx, ctx.full, ctx.fullRtName);
        if (!tex) tex = ctx.full;
        scheduleObjectRtDump(cmd, tex, "frame_stage_" + stage);
    };
    auto dumpFrameAfterObject = [&](const SceneObject& obj, const char* tag) {
        if (!envFlag("SCENE_DUMP_FRAME_AFTER_OBJECTS", false)) return;
        if (const auto frame = envInt("SCENE_DUMP_FRAME_AFTER_OBJECTS_FRAME")) {
            if (*frame < 0 || ctx.frameIndex != (uint64_t)*frame) return;
        }
        if (const auto fromSceneIndex = envInt("SCENE_DUMP_FRAME_AFTER_OBJECTS_FROM_SCENEIDX")) {
            if (obj.sceneIndex < *fromSceneIndex) return;
        }
        if (const auto objectId = envInt("SCENE_DUMP_FRAME_AFTER_OBJECTS_ID")) {
            if (obj.id != *objectId) return;
        }
        flushPendingColorBlendBatchCtx(ctx);
        endSceneEncoderCtx(ctx, EncoderBreakReason::Debug);
        id<MTLTexture> tex = sampleableSceneTextureCtx(ctx, ctx.full, ctx.fullRtName);
        if (!tex) tex = ctx.full;
        std::ostringstream label;
        label << "frame_after_obj_" << obj.sceneIndex << "_" << obj.id << "_" << tag << "_" << obj.name;
        scheduleObjectRtDump(cmd, tex, label.str());
    };

    {
    Metal::OptionalSignpostScope sp_objects(Metal::signpostProfileEnabled(), "frame.encode.objects");
    bool usedAggressiveStaticCache = false;
    // The aggressive static cache captures pre-composited static children
    // into a single RT to skip re-rendering them each frame.  Our compose
    // FBO path re-renders a compose group per frame (approach D: the
    // compose-local evaluator depends on the frame's transform resolver,
    // which may have animated parents).  Mixing the two would double-draw
    // or drop compose children.  For v0.1, if the FBO path is enabled the
    // aggressive cache is bypassed — the extra per-frame work is
    // negligible compared to the correctness guarantee.
	    if (aggressiveOptimizationEnabled && !composeFBOEnabled && scene.models.empty()) {
        std::unordered_set<int> overlayIds;
        overlayIds.reserve(ctx.overlayAfterParticles.size());
        for (const auto* objPtr : ctx.overlayAfterParticles) overlayIds.insert(objPtr->id);

        std::vector<const SceneObject*> staticBeforeParticles;
        std::vector<const SceneObject*> dynamicBeforeParticles;
        staticBeforeParticles.reserve(ctx.renderOrder.size());
        dynamicBeforeParticles.reserve(ctx.renderOrder.size());

	        for (const auto* objPtr : ctx.renderOrder) {
	            if (overlayIds.contains(objPtr->id)) continue;
	            if (objectIsDynamic(*objPtr)) dynamicBeforeParticles.push_back(objPtr);
	            else staticBeforeParticles.push_back(objPtr);
	        }

        if (!staticBeforeParticles.empty()) {
            auto hashCombineBytes = [&](uint64_t& h, const void* data, size_t len) {
                if (!data || len == 0) return;
                const uint64_t part = fnv1a64(data, len);
                h ^= part + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            };
            auto hashCombineString = [&](uint64_t& h, const std::string& value) {
                hashCombineBytes(h, value.data(), value.size());
            };

            uint64_t staticHash = 0xcbf29ce484222325ull;
            hashCombineBytes(staticHash, &ctx.outputSize, sizeof(ctx.outputSize));
            hashCombineBytes(staticHash, &scene.clearColor, sizeof(scene.clearColor));
            hashCombineBytes(staticHash, &scene.clearEnabled, sizeof(scene.clearEnabled));
            hashCombineBytes(staticHash, &scene.parallax.enabled, sizeof(scene.parallax.enabled));

            for (const auto* objPtr : staticBeforeParticles) {
                const SceneObject& obj = *objPtr;
                const ResolvedTransform resolved = resolveTransform(obj);
                const bool isVisible = resolveObjectVisible(obj);
                const float alpha = floatFromSetting(obj.alpha).value_or(1.0f);
                const glm::vec4 color = evalObjectColor4(obj);

                hashCombineBytes(staticHash, &obj.id, sizeof(obj.id));
                hashCombineBytes(staticHash, &obj.sceneIndex, sizeof(obj.sceneIndex));
                hashCombineString(staticHash, obj.name);
                hashCombineBytes(staticHash, &isVisible, sizeof(isVisible));
                hashCombineBytes(staticHash, &resolved.origin, sizeof(resolved.origin));
                hashCombineBytes(staticHash, &resolved.scale, sizeof(resolved.scale));
                hashCombineBytes(staticHash, &resolved.anglesDeg, sizeof(resolved.anglesDeg));
                hashCombineBytes(staticHash, &alpha, sizeof(alpha));
                hashCombineBytes(staticHash, &color, sizeof(color));
                hashCombineBytes(staticHash, &obj.size, sizeof(obj.size));
                hashCombineBytes(staticHash, &obj.cropOffset, sizeof(obj.cropOffset));
                hashCombineBytes(staticHash, &obj.fullscreen, sizeof(obj.fullscreen));
                hashCombineBytes(staticHash, &obj.solidLayer, sizeof(obj.solidLayer));
                hashCombineBytes(staticHash, &obj.autosize, sizeof(obj.autosize));
                hashCombineBytes(staticHash, &obj.colorBlendMode, sizeof(obj.colorBlendMode));
                hashCombineBytes(staticHash, &obj.textLayer, sizeof(obj.textLayer));
                if (obj.textLayer) {
                    hashCombineString(staticHash, obj.text);
                    hashCombineString(staticHash, obj.textFont);
                    hashCombineBytes(staticHash, &obj.textPointSize, sizeof(obj.textPointSize));
                    hashCombineBytes(staticHash, &obj.textPadding, sizeof(obj.textPadding));
                    hashCombineBytes(staticHash, &obj.textLimitWidth, sizeof(obj.textLimitWidth));
                    hashCombineBytes(staticHash, &obj.textLimitUseEllipsis, sizeof(obj.textLimitUseEllipsis));
                    hashCombineBytes(staticHash, &obj.textBlockAlign, sizeof(obj.textBlockAlign));
                    hashCombineBytes(staticHash, &obj.textMaxWidth, sizeof(obj.textMaxWidth));
                    hashCombineBytes(staticHash, &obj.textMaxRows, sizeof(obj.textMaxRows));
                    hashCombineString(staticHash, obj.textAnchor);
                    hashCombineString(staticHash, obj.textHorizontalAlign);
                    hashCombineString(staticHash, obj.textVerticalAlign);
                    hashCombineString(staticHash, obj.textDepthTest);
                    hashCombineBytes(staticHash, &obj.textOpaqueBackground, sizeof(obj.textOpaqueBackground));
                    hashCombineBytes(staticHash, &obj.textBackgroundColor, sizeof(obj.textBackgroundColor));
                }

                for (const auto& pass : obj.materialPasses) {
                    hashCombineString(staticHash, pass.shaderName);
                    hashCombineBytes(staticHash, &pass.type, sizeof(pass.type));
                    hashCombineBytes(staticHash, &pass.blending, sizeof(pass.blending));
                    for (const auto& tb : pass.textures) {
                        hashCombineBytes(staticHash, &tb.index, sizeof(tb.index));
                        hashCombineString(staticHash, tb.name);
                    }
                    for (const auto& [slot, name] : pass.binds) {
                        hashCombineBytes(staticHash, &slot, sizeof(slot));
                        hashCombineString(staticHash, name);
                    }
                }
                for (const auto& pass : obj.effectPasses) {
                    if (!scenePassEffectVisible(pass)) continue;
                    hashCombineString(staticHash, pass.shaderName);
                    hashCombineBytes(staticHash, &pass.type, sizeof(pass.type));
                    hashCombineBytes(staticHash, &pass.blending, sizeof(pass.blending));
                    if (pass.source.has_value()) hashCombineString(staticHash, *pass.source);
                    if (pass.target.has_value()) hashCombineString(staticHash, *pass.target);
                }
            }

            id<MTLTexture> staticRt = m_rts.getTexture("_rt_AggressiveStaticComposite");
            const int staticW = staticRt ? (int)staticRt.width : 0;
            const int staticH = staticRt ? (int)staticRt.height : 0;
            const bool needRebuildStatic =
                !m_aggressiveStaticCache.valid ||
                m_aggressiveStaticCache.hash != staticHash ||
                m_aggressiveStaticCache.width != staticW ||
                m_aggressiveStaticCache.height != staticH;

            if (needRebuildStatic && staticRt) {
                endSceneEncoder();
                ctx.full = staticRt;
                ctx.fullRtName = "_rt_AggressiveStaticComposite";
                ctx.fullKnownEmpty = true;
                invalidateFullPingPongSync();
                ctx.writtenRTs.clear();
                for (const auto* objPtr : staticBeforeParticles) {
                    renderImageObject(*objPtr);
                    dumpFrameAfterObject(*objPtr, "static_rebuild");
                }
                flushPendingColorBlendBatch();
                endSceneEncoder();
                m_aggressiveStaticCache.hash = staticHash;
                m_aggressiveStaticCache.width = staticW;
                m_aggressiveStaticCache.height = staticH;
                m_aggressiveStaticCache.valid = !ctx.fullKnownEmpty;
            }

            if (staticRt && m_aggressiveStaticCache.valid) {
                id<MTLTexture> workingFull = ctx.fullPrimary ? ctx.fullPrimary : m_rts.fullFramebuffer();
                if (workingFull && staticRt &&
                    workingFull.width == staticRt.width && workingFull.height == staticRt.height) {
                    id<MTLBlitCommandEncoder> prefill = [cmd blitCommandEncoder];
                    ctx.frameStats.blitEncoders++;
                    if (prefill) {
                        const MTLSize size = MTLSizeMake(workingFull.width, workingFull.height, 1);
                        [prefill copyFromTexture:staticRt
                                     sourceSlice:0
                                     sourceLevel:0
                                    sourceOrigin:MTLOriginMake(0, 0, 0)
                                      sourceSize:size
                                       toTexture:workingFull
                                destinationSlice:0
                                destinationLevel:0
                               destinationOrigin:MTLOriginMake(0, 0, 0)];
                        [prefill endEncoding];
                    }
                    ctx.full = workingFull;
                    ctx.fullRtName = "_rt_FullFrameBuffer";
                } else {
                    ctx.full = staticRt;
                    ctx.fullRtName = "_rt_AggressiveStaticComposite";
                }
                ctx.fullKnownEmpty = false;
                invalidateFullPingPongSync();
                ctx.writtenRTs.clear();
                ctx.writtenRTs.insert((__bridge const void*)ctx.full);
                usedAggressiveStaticCache = true;
            }
        } else {
            m_aggressiveStaticCache.valid = false;
        }

        if (usedAggressiveStaticCache) {
            for (const auto* objPtr : dynamicBeforeParticles) {
                flushParticlesUpToSceneIndex(objPtr->sceneIndex - 1);
                endParticleEncoder();
                renderImageObject(*objPtr);
                dumpFrameAfterObject(*objPtr, "dynamic");
            }
            flushPendingColorBlendBatch();
        } else {
            for (const auto* objPtr : ctx.renderOrder) {
                flushParticlesUpToSceneIndex(objPtr->sceneIndex - 1);
                endParticleEncoder();
                renderImageObject(*objPtr);
                dumpFrameAfterObject(*objPtr, "ordered");
            }
            flushPendingColorBlendBatch();
        }
    } else {
            for (const auto* objPtr : ctx.renderOrder) {
                flushParticlesUpToSceneIndex(objPtr->sceneIndex - 1);
                endParticleEncoder();
                renderImageObject(*objPtr);
            dumpFrameAfterObject(*objPtr, "ordered");
        }
        flushPendingColorBlendBatch();
    }
    // Any remaining particles (sceneIndex > last rendered image) draw now.
    flushParticlesUpToSceneIndex(std::numeric_limits<int>::max());
    endParticleEncoder();
    renderScriptDynamicLayersOnce();

    endSceneEncoderCtx(ctx, EncoderBreakReason::ScopeComplete);
    dumpFrameStage("after_objects");
    }  // SignpostScope frame.encode.objects

    flushPendingTemporalMotionCompositesCtx(ctx);
    clearTemporalMotionTextureIfNeededCtx(ctx, @"shaderMotionDeferredTemporalClear");
    dumpFrameStage("after_temporal");
    applySceneBloomPostCtx(ctx);
    dumpFrameStage("after_scene_bloom");

    // If nothing rendered into `ctx.full`, explicitly draw a fullscreen debug sample once.
    if (ctx.fullKnownEmpty) {
        std::array<id<MTLTexture>, 16> texSlots = {m_textures.debugTexture(), nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
        const FragmentUniforms u{timeSeconds, vector_float2{(float)ctx.full.width, (float)ctx.full.height}, sceneMaskFlipYDefaultOn(),
                     vector_float2{1.0f, 1.0f}, vector_float2{0.0f, 0.0f}};
        const std::optional<MTLClearColor> sceneClear = scene.clearEnabled
            ? std::optional<MTLClearColor>(MTLClearColorMake(scene.clearColor.x, scene.clearColor.y, scene.clearColor.z, 1.0))
            : std::nullopt;
        drawFullscreen(cmd, ctx.full, texSlots, Metal::ShaderKind::ImageSample, 0,
                       Metal::BlendMode::Normal, u, std::nullopt, false, true,
                       sceneClear, "fullFill", &ctx.encoderBoundaryStats,
                       StandaloneEncoderSource::Fallback);
        ctx.fullKnownEmpty = false;
        invalidateFullPingPongSync();
    }

    // 最后 copy 到 drawable：按用户选择拉伸、适应或裁切。
    if (drawableTexture) {
        // When the scene FB is MSAA, sample the single-sample resolve
        // sibling instead of the multisample RT (which can't be sampled).
        // The resolve texture has the latest content because each scene
        // encoder endEncoding did StoreAndMultisampleResolve.
        id<MTLTexture> fullSampleable = sampleableSceneTextureCtx(ctx, ctx.full, ctx.fullRtName);
        if (!fullSampleable) fullSampleable = ctx.full;
        const bool dumpFinalPresentRt = [&]() {
            if (!envFlag("SCENE_DUMP_FINAL_PRESENT_RT", false)) return false;
            if (const auto frame = envInt("SCENE_DUMP_FINAL_PRESENT_FRAME")) {
                return *frame >= 0 && ctx.frameIndex == (uint64_t)*frame;
            }
            return true;
        }();
        if (dumpFinalPresentRt) {
            scheduleObjectRtDump(cmd, fullSampleable, "final_present_source");
        }
        std::array<id<MTLTexture>, 16> texSlots = {fullSampleable, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
        vector_float2 uvScale = {1.0f, 1.0f};
        vector_float2 uvOffset = {0.0f, 0.0f};
        vector_float2 posScale = {1.0f, 1.0f};
        vector_float2 posOffset = {0.0f, 0.0f};
        if (ctx.full && drawableTexture.width > 0 && drawableTexture.height > 0) {
            const ViewportPlacement placement = computeViewportPlacement(
                glm::vec2((float)ctx.full.width, (float)ctx.full.height),
                glm::vec2((float)drawableTexture.width, (float)drawableTexture.height),
                viewportScaleModeForOutput(ctx.outputScalingMode));
            uvScale = vectorFloat2(placement.uvScale);
            uvOffset = vectorFloat2(placement.uvOffset);
            posScale = vectorFloat2(placement.posScale);
            posOffset = vectorFloat2(placement.posOffset);
        }
        const FragmentUniforms u{timeSeconds, vector_float2{(float)drawableTexture.width, (float)drawableTexture.height}, sceneMaskFlipYDefaultOn(),
                                 uvScale, uvOffset, posScale, posOffset};
        drawFullscreen(cmd, drawableTexture, texSlots, Metal::ShaderKind::Copy, 0,
                       Metal::BlendMode::Disabled, u, std::nullopt, false, false,
                       std::nullopt, "presentCopy", &ctx.encoderBoundaryStats,
                       StandaloneEncoderSource::Present);
        if (dumpFinalPresentRt) {
            scheduleObjectRtDump(cmd, drawableTexture, "final_present_drawable");
        }
    }

    if (scene.mousePos01.has_value()) {
        scene.mousePos01Last = scene.mousePos01;
    }
    scene.pointerClickPulse = 0.0f;

    // Log frame encoder statistics periodically (every ~10 seconds via time check).
    {
        static float s_lastEncoderStatsTime = -1.0f;
        static const bool perfEveryFrame = envFlag("SCENE_PERF_EVERY_FRAME", false);
        if (perfEveryFrame || s_lastEncoderStatsTime < 0.0f || (timeSeconds - s_lastEncoderStatsTime) >= 10.0f) {
            s_lastEncoderStatsTime = timeSeconds;
            sLog.out("[PERF] frame encoders render=", ctx.frameStats.renderEncoders,
                     " blit=", ctx.frameStats.blitEncoders,
                     " directToScene=", ctx.frameStats.directToSceneObjects,
                     " regularObjects=", ctx.frameStats.totalObjects,
                     " totalObjects=", (ctx.frameStats.directToSceneObjects + ctx.frameStats.totalObjects),
	                     " | scene=", ctx.frameStats.sceneEncoders,
	                     " material=", ctx.frameStats.materialEncoders,
	                     " materialCacheHits=", ctx.frameStats.materialCacheHits,
	                     " materialCacheMisses=", ctx.frameStats.materialCacheMisses,
                     " effect=", ctx.frameStats.effectEncoders,
                     " mask=", ctx.frameStats.maskEncoders,
                     " other=", ctx.frameStats.otherEncoders,
                     " roiProbe=", ctx.frameStats.deferredFinalRoiProbes,
                     " roiApply=", ctx.frameStats.deferredFinalRoiApplies,
                     " roiBudgetSkip=", ctx.frameStats.deferredFinalRoiProbeBudgetSkips,
                     " | composeGroups=", ctx.frameStats.composeGroups,
                     " composeChildren=", ctx.frameStats.composeChildren,
                     " composeChildStats=", composeFBOChildStatsEnabled ? 1 : 0,
                     " composeStaticChildren=", ctx.frameStats.composeStaticChildren,
                     " composeTemporalChildren=", ctx.frameStats.composeTemporalChildren,
                     " composePrime=", ctx.frameStats.composePrimeEncoders,
                     " composeFlush=", ctx.frameStats.composeFlushEncoders,
                     " composeCacheHits=", ctx.frameStats.composeCacheHits,
                     " composeCacheMisses=", ctx.frameStats.composeCacheMisses,
                     " composeCacheBypassed=", ctx.frameStats.composeCacheBypassed,
                     " composeCacheSkippedChildren=", ctx.frameStats.composeCacheSkippedChildren,
                     " composeDeferred=", ctx.frameStats.composeDeferredComposites,
	                     " composeDeferredFlushes=", ctx.frameStats.composeDeferredFlushes,
	                     " composeMaterialCacheHits=", ctx.frameStats.composeMaterialCacheHits,
	                     " composeMaterialCacheMisses=", ctx.frameStats.composeMaterialCacheMisses,
	                     " | motionPreflight=", ctx.frameStats.shaderMotionPreflights,
	                     " motionHits=", ctx.frameStats.shaderMotionPreflightHits,
	                     " motionUnsupported=", ctx.frameStats.shaderMotionUnsupportedResets,
	                     " motionRtReq=", ctx.frameStats.shaderMotionLocalMotionRtRequests,
	                     " motionRtUse=", ctx.frameStats.shaderMotionLocalMotionRtUses,
	                     " coverageRtReq=", ctx.frameStats.shaderMotionLocalCoverageRtRequests,
	                     " coverageRtUse=", ctx.frameStats.shaderMotionLocalCoverageRtUses,
	                     " motionComposite=", ctx.frameStats.shaderMotionComposites,
	                     " coverageComposite=", ctx.frameStats.shaderMotionCoverageComposites,
	                     " coverageMrt=", ctx.frameStats.shaderMotionCoverageMrtComposites,
	                     " reactiveComposite=", ctx.frameStats.shaderMotionReactiveComposites,
	                     " reactiveZeroSource=", ctx.frameStats.shaderMotionReactiveZeroSources,
	                     " composeColorCoverage=", ctx.frameStats.shaderMotionComposeColorCoverageUses,
	                         " deferredCarry=", ctx.frameStats.shaderMotionDeferredFinalCarriesCurrent,
	                         " zeroSkip=", ctx.frameStats.shaderMotionZeroIntermediateSkips,
	                         " queuedComposite=", ctx.frameStats.shaderMotionQueuedComposites,
                         " motionBatch=", ctx.frameStats.shaderMotionCompositeBatches,
                         " temporalQueued=", ctx.frameStats.shaderMotionTemporalQueuedComposites,
                         " temporalBatch=", ctx.frameStats.shaderMotionTemporalCompositeBatches);
            static const bool pingProbe = envFlag("SCENE_PINGPONG_PROBE", false);
            if (pingProbe) {
                const auto& fs = ctx.frameStats;
                const long long deferredSidePixels = std::max(
                    0LL, fs.pingPayPixels - fs.mainPingRequestedPixels);
                sLog.out("[PERF-PINGPROBE] pingPayObjects=", fs.pingPayObjects,
                         " (single=", fs.pingPaySingleEffect,
                         " multi=", fs.pingPayMultiEffect,
                         " zeroEffect=", fs.pingPayZeroEffect, ")",
                         " plannedPairMP/frame=", (double)fs.pingPayPixels / 1.0e6,
                         " requestedSides=", fs.mainPingSidesRequested,
                         " (A=", fs.mainPingSideARequests,
                         " B=", fs.mainPingSideBRequests, ")",
                         " requestedMP=", (double)fs.mainPingRequestedPixels / 1.0e6,
                         " cursorDeferredMP=", (double)deferredSidePixels / 1.0e6,
                         " skipMatEff=", fs.pingSkipMatEffObjects,
                         " skippedUnused=", fs.pingSkippedUnused,
                         " skippedUnusedMP=", (double)fs.pingSkippedUnusedPixels / 1.0e6,
                         " directToScene=", fs.directToSceneObjects,
                         " regularObjs=", fs.totalObjects);
            }
            static const bool resolutionDomainStats =
                envFlag("SCENE_RESOLUTION_DOMAIN_STATS", false);
            if (resolutionDomainStats) {
                const auto& fs = ctx.frameStats;
                const double logicalMP =
                    (double)fs.objectInternalLogicalPixels / 1.0e6;
                const double physicalMP =
                    (double)fs.objectInternalPhysicalPixels / 1.0e6;
                const double savedPercent = fs.objectInternalLogicalPixels > 0
                    ? 100.0 * (1.0 -
                        (double)fs.objectInternalPhysicalPixels /
                        (double)fs.objectInternalLogicalPixels)
                    : 0.0;
                const char* path = "native";
                if (ctx.resolution.upscalePath == UpscalePath::MetalFXSpatial) {
                    path = "metalfx_spatial";
                } else if (ctx.resolution.upscalePath ==
                           UpscalePath::MetalFXTemporalExperimental) {
                    path = "metalfx_temporal";
                }
                sLog.out("[ResolutionDomains] path=", path,
                         " display=", ctx.resolution.displayExtent.width, "x",
                             ctx.resolution.displayExtent.height,
                         " internal=", ctx.resolution.internalExtent.width, "x",
                             ctx.resolution.internalExtent.height,
                         " epoch=", ctx.resolution.epoch,
                         " objectPairs=", fs.objectInternalRtPairs,
                         " objectSides=", fs.objectInternalRtSides,
                         " scaledPairs=", fs.objectInternalRtScaledPairs,
                         " scaledSides=", fs.objectInternalRtScaledSides,
                         " maskedPairs=", fs.objectInternalRtMaskedPairs,
                         " maskedSides=", fs.objectInternalRtMaskedSides,
                         " logicalMP=", logicalMP,
                         " physicalMP=", physicalMP,
                         " savedPercent=", savedPercent,
                         " rejectedMask=", fs.objectInternalRtRejectedMask,
                         " rejectedContract=", fs.objectInternalRtRejectedContract,
                         " rejectedGeometry=", fs.objectInternalRtRejectedGeometry);
            }
		        }
	    }

    // Encoder-boundary diagnostics are an explicit per-frame closure probe,
    // independent from the coarse 10-second PERF sampling cadence above.
    logEncoderBoundaryStats(ctx.encoderBoundaryStats,
                            ctx.frameStats.renderEncoders,
                            m_rendererInstanceId,
                            ctx.frameIndex);

    m_shaderMotionUnsupportedTemporalThisFrame =
        m_shaderMotionUnsupportedTemporalThisFrame ||
        ctx.shaderMotionUnsupportedTemporalThisFrame;
    m_lastFrameEncoderSummary = {
        ctx.frameStats.renderEncoders,
        ctx.frameStats.effectEncoders,
        ctx.frameStats.blitEncoders,
    };
    m_rts.endFrame(ctx.frameIndex);
}

} // namespace SceneRuntime
