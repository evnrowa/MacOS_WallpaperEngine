#pragma once

#include <memory>
#include <string>
#include <atomic>
#include <cstdint>
#include <optional>
#include <unordered_map>

#ifdef __OBJC__
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#endif

#include "SceneRuntime/SceneRuntime.h"
#include "Metal/FrameInterpolationSchedule.h"
#include "Metal/MetalFXAutoPolicy.h"
#include "Metal/MetalFXUpscaleRoute.h"
#include "Metal/MetalRendererOptions.h"
#include "Metal/TemporalMotionPlan.h"
#include "Metal/TemporalJitter.h"
#include "Metal/TemporalObjectMotion.h"
#include "Metal/TemporalPuppetMotion.h"
#include "Metal/TemporalStaticShortcut.h"
#include "Metal/TemporalTransientSplit.h"
#include "Metal/TransientTextureRetentionPolicy.h"

namespace WallpaperEngine::Assets { class AssetLocator; }
namespace SceneRuntime { class SceneRenderer; }
namespace Assets { class TextureLoader; }

namespace Metal {

struct EffectQualityAutoState;
struct ContentAwareQuietState;

class RenderTargetPool;
class MetalPipelineCache;
class GpuTimingAccumulator;

// 最小 MetalRenderer：持有 device/queue/pipeline，并驱动 SceneRenderer。
class MetalRenderer {
  public:
#ifdef __OBJC__
    MetalRenderer(CAMetalLayer* layer,
                 SceneRuntime::SceneRuntime& scene,
                 WallpaperEngine::Assets::AssetLocator& assets,
                 const MetalRendererOptions& options = {});

    ~MetalRenderer();

    void drawableSizeChanged(int w, int h);
    void updateOptions(const MetalRendererOptions& options);
    // Invalidate a completed or in-flight automatic choice after a user
    // property/component change. Must be called on the serial render queue.
    void invalidateMetalFXAutoCalibration();
    void markDirty();
    // Records user-facing activity for this renderer only. Continuous scene
    // animation must not call this, otherwise dynamic wallpapers never idle.
    // SceneAppController invokes it on the serial render queue.
    void markInteraction();
    // NORMAL restores cache budgets. WARN drops diagnostic readbacks and
    // tightens future transient-RT retention. CRITICAL purges the free list;
    // when the owning surface is paused/occluded, display-sized MetalFX/FI
    // resources are also dropped and rebuilt before the next visible frame.
    void handleMemoryPressure(MemoryPressureLevel level,
                              bool releaseDisplayResources);
    bool needsFrame() const;
    // displayLinkTimeSeconds is the display link's predicted output timestamp.
    // GUI callers provide it so FPS pacing follows the display clock rather
    // than callback/dispatch jitter; headless callers use the wall-clock
    // fallback by omitting it.
    void drawFrame(double displayLinkTimeSeconds = -1.0);

    // --- Playback time-scale (smooth pause / resume) ----------------------
    // Animation and video playback follow the live scale while display-link /
    // Metal cadence stays at the configured target until the endpoint.
    // setPlaybackScaleTarget() requests a new endpoint (0 = stopped, 1 =
    // normal); drawFrame() eases toward it, presents the exact zero-rate
    // endpoint once, and lets the app controller suspend all later render
    // ticks. Calls that cross a stopped boundary must run on the renderer's
    // serial queue because they also re-anchor pacing clocks.
    void setPlaybackScaleTarget(double target);
    // Snap both the live scale and its target immediately (no ramp), reset the
    // wall-clock/pacing anchors, and invalidate temporal interpolation history.
    // This is a render-queue operation used when (re)creating a renderer or
    // crossing a hard pause boundary, so resume advances by zero seconds on
    // its first frame instead of absorbing part of the paused wall-clock gap.
    void setPlaybackScaleImmediate(double value);
    // Re-anchor wall/pacing clocks after an external hard suspension (window
    // occlusion, transient app pause) without changing the live scale/target.
    // The next frame has zero delta and cannot interpolate across the gap.
    void reanchorAfterSuspension();
    double playbackScale() const { return m_playbackScale.load(std::memory_order_relaxed); }
    double playbackScaleTarget() const { return m_playbackScaleTarget.load(std::memory_order_relaxed); }
    // Called on the render queue for the effective pause/occlusion state.
    // Besides pausing Scene video clocks, the suspended edge immediately
    // releases free transient RTs without touching active or persistent RTs.
    void setSurfaceSuspended(bool suspended);

  private:
    // Encodes one MTLFXFrameInterpolator pass using the current
    // prev/cur/depth/motion/output textures.  Assumes FI resources
    // exist (caller must verify fiActive and a continuous prev/current pair).
    // Consumes and clears m_fiHistoryResetPending. The first valid pair after
    // reset is primed with three passes; steady state encodes once per pair.
    // This method never presents—the chronological scheduler selects either
    // the generated midpoint or the retained current real color.
    void encodeFrameInterpolation(id<MTLCommandBuffer> cmd);
    void invalidateTemporalMotionHistory(
        TemporalHistoryInvalidationReason reason);
    void traceTemporalMotionPlan(bool temporalActive,
                                 bool frameInterpolationActive);

    bool metalfxAutoRequested() const;
    bool metalfxAutoCalibrationActive() const;
    bool spatialUpscaleEnabled() const;
    float effectiveMetalFXScale() const;
    std::optional<MetalFXAutoSampleTicket> prepareMetalFXAutoForNextFrame();
    bool metalfxSpatialRouteReady() const;
    bool metalfxFallbackOutputCompatible(
        MTLTextureUsage requiredUsage) const;
    bool ensureMetalFXFallbackOutput(MTLTextureUsage requiredUsage,
                                     const char* reason);

    bool metalfxTemporalRequested() const;
    bool metalfxTemporalHistoryEnabled() const;
    bool shaderMotionInjectionEnabled() const;
    bool shaderMotionAllowTemporalEnabled() const;
    bool temporalPuppetMotionEnabled() const;
    bool temporalParticleReactiveEnabled() const;
    bool temporalParticleMotionEnabled() const;
    float textSupersampleScale() const;

    // "效果画质/自动" performs a short, live A/B during the first rendered
    // frames. It resolves Auto to High or Medium before SceneRenderer sees
    // the value; Low remains a manual-only choice.
    void resetEffectQualityAutoCalibration();
    void prepareEffectQualityAutoIfNeeded();
    bool effectQualityAutoCalibrationActive() const;
    DynamicDistortionQuality effectQualityForNextRealFrame(
        bool& collectSample,
        std::shared_ptr<EffectQualityAutoState>& sampleState);
    void finishEffectQualityAutoIfReady();
    uint64_t effectQualityAutoFingerprint() const;

    void resetContentAwareQuiet(const char* reason);
    bool contentAwareQuietActive() const;
    void encodeContentAwareQuietSummary(id<MTLCommandBuffer> cmd,
                                        id<MTLTexture> sourceTexture,
                                        double now,
                                        bool motionReliable);

  public:

  private:
    CAMetalLayer* m_layer;
    id<MTLDevice> m_device;
    id<MTLCommandQueue> m_queue;

    SceneRuntime::SceneRuntime& m_scene;
    WallpaperEngine::Assets::AssetLocator& m_assets;

    std::unique_ptr<RenderTargetPool> m_rts;
    std::shared_ptr<MetalPipelineCache> m_pso;
    std::unique_ptr<Assets::TextureLoader> m_textures;
    std::unique_ptr<SceneRuntime::SceneRenderer> m_sceneRenderer;

    // Output (drawable) size in pixels.
    int m_w = 0;
    int m_h = 0;

    // Internal render size (may be scaled down when MetalFX is enabled).
    int m_renderW = 0;
    int m_renderH = 0;
    uint64_t m_renderResolutionEpoch = 1;

    MetalRendererOptions m_options;
    std::shared_ptr<MetalFXAutoPolicy> m_metalfxAuto;
    uint64_t m_loggedMetalFXAutoDecisionEpoch = 0;
    std::shared_ptr<EffectQualityAutoState> m_effectQualityAuto;
    std::shared_ptr<ContentAwareQuietState> m_contentQuiet;
    std::atomic_bool m_sceneLikelyDynamic = true;
    std::atomic_bool m_needsRedraw = true;
    double m_lastTickTime = -1.0;
    double m_frameAccumulator = 0.0;
    double m_lastFrameStartTime = -1.0;
    double m_lastInteractionTime = -1.0;
    double m_effectiveMaxFps = -1.0;
    int m_contentQuietAppliedLevel = 0;
    bool m_adaptiveIdle = false;
    bool m_rebuildDisplayResourcesAfterPressure = false;
    bool m_framebufferOnlyPresent = false;

    // --- Dynamic resolution controller state ---
    // m_lastGpuMs is written on the Metal completion thread and read on
    // the render thread (relaxed atomic); the rest are render-thread-only.
    std::atomic<double> m_lastGpuMs{0.0};
    float  m_dynResScale = 1.0f;       // current internal render scale
    double m_dynResEmaMs = 0.0;        // smoothed GPU frame time (ms)
    double m_dynResLastAdjust = -1.0;  // wall-clock of last scale change

    // MetalFX upscaler resources (optional).  The regular UI path still
    // creates the Spatial scaler; SCENE_METALFX_TEMPORAL=1 swaps in the
    // Temporal scaler as an experimental bridge toward true TAA/FI motion.
    id m_mfxSpatialScaler = nil; // id<MTLFXSpatialScaler>
    id m_mfxTemporalScaler = nil; // id<MTLFXTemporalScaler>
    id<MTLTexture> m_mfxInput = nil;
    id<MTLTexture> m_mfxOutput = nil;
    id<MTLTexture> m_mfxTemporalDepth = nil;
    id<MTLTexture> m_mfxTemporalMotion = nil;
    id<MTLTexture> m_mfxTemporalReactiveMask = nil;
    id<MTLRenderPipelineState> m_mfxTemporalMvPipeline = nil;
    id<MTLRenderPipelineState> m_objectMotionPipeline = nil;
    id<MTLRenderPipelineState> m_objectMotionDepthPipeline = nil;
    id<MTLRenderPipelineState> m_objectDepthPipeline = nil;
    id<MTLRenderPipelineState> m_objectDepthReactiveFarPipeline = nil;
    bool m_mfxTemporalReactiveMaskEnabled = false;
    bool m_mfxTemporalHistoryResetPending = false;
    std::uint64_t m_mfxDirectOutputUseCount = 0;
    std::uint64_t m_mfxFallbackOutputUseCount = 0;
    std::uint64_t m_mfxFallbackOutputAllocationCount = 0;
    std::uint64_t m_mfxFallbackOutputAllocationFailureCount = 0;
    double m_mfxFallbackOutputAllocationTotalMs = 0.0;
    double m_mfxFallbackOutputAllocationMaxMs = 0.0;
    bool m_mfxFallbackOutputAllocationSuppressed = false;

    // One resolution-independent interval is advanced after every real scene
    // render. Temporal consumes it in internal pixels and FI consumes the same
    // interval in display pixels; interpolated display ticks never advance it.
    TemporalMotionHistory m_temporalMotionHistory;
    TemporalMotionPlan m_temporalMotionPlan;
    TemporalJitterSequence m_temporalJitterSequence;
    TemporalStaticShortcutState m_temporalStaticShortcut;
    std::atomic_uint64_t m_temporalStaticShortcutExternalRevision{1};
    std::atomic_bool m_temporalStaticShortcutNeedsFrame{false};
    std::atomic_uint32_t m_temporalStaticSceneBlockers{0};
    std::atomic_bool m_temporalStaticSceneClassificationStable{false};
    std::uint64_t m_temporalStaticShortcutReplayCount = 0;
    std::uint64_t m_temporalStaticShortcutEntryCount = 0;
    std::uint64_t m_temporalStaticShortcutExitCount = 0;
    std::uint32_t m_temporalStaticShortcutLastTraceMask =
        ~std::uint32_t{0};
    TemporalObjectMotionHistory m_temporalObjectMotionHistory;
    TemporalPuppetMotionFrameObservation
        m_lastPuppetMotionObservation;
    std::optional<TemporalMotionTraceKey> m_lastTemporalMotionTraceKey;
    bool m_sceneHasPuppetMotion = false;
    std::uint32_t m_sceneParticleSystemCount = 0;
    TemporalTransientSplitPlan m_transientSplitPlan;
    std::vector<int> m_temporalParticleReactiveIds;
    std::uint64_t m_lateParticleOverlayDrawCount = 0;
    std::uint64_t m_lateParticleOverlayFailureCount = 0;

    // MetalFX Frame Interpolator resources (optional, macOS 26+).
    //
    // Two-texture ping-pong of display-resolution color.  On a real
    // frame, the current scene is rendered into m_fiCurColor. Spatial or
    // Temporal writes there directly when texture usages are compatible and
    // retains the intermediate+blit path as a fail-closed fallback. On an
    // pair-producing real frame, the interpolator consumes both prev and
    // current to synthesize the middle frame into m_fiOutput. Exact ordinary
    // quads write painter-rank depth and motion together; unsupported routes
    // clear depth to far and retain the conservative legacy/zero motion field.
    //
    // The schedule presents colors chronologically as
    // A, midpoint(A,B), B, midpoint(B,C), C. A render+FI tick is followed by
    // one retained-current presentation tick; FI-only ticks never advance the
    // scene, object-motion or physics state.
    id  m_mfxFrameInterpolator = nil; // id<MTLFXFrameInterpolator>
    id<MTLTexture> m_fiPrevColor = nil;
    id<MTLTexture> m_fiCurColor  = nil;
    id<MTLTexture> m_fiDepth     = nil;  // normalized non-reversed depth
    id<MTLTexture> m_fiMotion    = nil;  // shared/renderer-authored motion
    id<MTLTexture> m_fiOutput    = nil;
    FrameInterpolationSchedule m_fiSchedule;

    // Set true whenever the scene context changes in a way that should
    // invalidate the interpolator's internal history (wallpaper switch,
    // resize, toggle-on, puppet reload, etc.). Consumed by the first priming
    // encode for the next continuous color pair.
    bool    m_fiHistoryResetPending = false;

    // Frame-class counters for the SCENE_FI_HUD=1 diagnostic.  The
    // logger samples and resets these once per second so users can
    // verify FI is actually alternating real/interp in the expected
    // 1:1 ratio (and, by extension, that GPU render load is ~halved).
    uint32_t m_fiRealFrameCount   = 0;
    uint32_t m_fiInterpFrameCount = 0;
    std::uint64_t m_fiMotionBridgeBlitCount = 0;
    std::uint64_t m_fiMotionBridgeScaleCount = 0;
    std::uint64_t m_fiTemporalGuideReuseCount = 0;
    std::uint64_t m_fiMotionBridgeFailureCount = 0;
    // A runtime bridge failure is fail-closed for the current display-resource
    // epoch.  Resize/toggle/resource rebuild creates fresh textures and clears
    // suppression, allowing a clean retry without a per-frame failure loop.
    bool m_fiMotionBridgeSuppressed = false;
    // Particle motion proof is intentionally hysteretic: a scene must first
    // satisfy the stricter admission bound, while a small transient rise in
    // birth/trail fallback does not immediately tear down an active FI pair.
    // Hard proof/resource failures still clear the latch in the same frame.
    FrameInterpolationParticleMotionAdmission
        m_fiParticleMotionAdmission;
    // macOS 26 MetalFX can specialize FI for a Temporal scaler. In that mode
    // FI consumes the scaler's internal-resolution depth/motion guides
    // directly instead of rebuilding a display-resolution motion texture.
    bool m_fiUsesTemporalScaler = false;
    double   m_fiHudLastLogTime   = -1.0;

    // Per-object motion-vector pass pipeline.  Built at FI init.
    // Vertex shader: fullscreen triangle (covers viewport).
    // Fragment shader: emits a uniform float2 as RG (RG16Float target).
    // Usage: per-frame, for each image object we set a viewport to the
    // object's display-pixel bounds, bind the motion uniform, draw 3
    // vertices → that region of m_fiMotion is filled with its motion.
    // Back-to-front object order lets front objects overwrite back
    // ones at overlapping pixels (no blending).
    id<MTLRenderPipelineState> m_fiMvPipeline = nil;

    double m_startTime = 0.0;
    double m_lastProofTime = -1.0;
    double m_proofSuppressedUntil = -1.0;
    double m_lastStatsTime = -1.0;
    double m_textureStatsLastLogTime = -1.0;

    // Playback time-scale state (see setPlaybackScaleTarget).  m_sceneTime is
    // the accumulated *scaled* animation seconds handed to the scene as
    // timeSeconds; m_sceneClockPrev is the previous wall-clock sample used to
    // derive the real per-frame delta. m_playbackScale is also forwarded to
    // embedded video decoders and render pacing so all three clocks converge
    // on the same stop/resume endpoint.
    double m_sceneTime = 0.0;
    double m_sceneClockPrev = -1.0;
    std::atomic<double> m_playbackScale{1.0};
    std::atomic<double> m_playbackScaleTarget{1.0};
    double m_playbackRampSeconds = 0.6;

    // SCENE_GPU_TIMING=1 — command-buffer completion handlers record into
    // shared state while drawFrame() atomically drains one-second snapshots.
    // The shared ownership also keeps late completion handlers independent of
    // MetalRenderer's lifetime.
    std::shared_ptr<GpuTimingAccumulator> m_gpuTimingAccumulator;
    double m_gpuTimingLastLogTime = -1.0;

    // Default-off present-chain capture used by the bounded headless GUI
    // harness. It indexes committed drawables per renderer so a requested
    // real/interpolated sequence can be exported without changing cadence or
    // retaining a steady-state readback texture.
    std::uint64_t m_presentFrameIndex = 0;
    std::uint32_t m_presentDumpCaptured = 0;

    // Phase 3.3 — programmatic MTLCapture.  SCENE_PROFILE_CAPTURE=<path>
    // starts capture on the first drawFrame after construction, runs
    // for SCENE_PROFILE_CAPTURE_FRAMES (default 3) frames, then stops
    // and writes a .gputrace document for offline inspection in Xcode.
    // m_captureCountdown = -1 means "not requested / already finished".
    int      m_captureCountdown = -1;

    id<MTLBuffer> m_readback = nil;
    size_t m_readbackBytesPerRow = 0;
    size_t m_readbackSizeBytes = 0;
    int m_readbackW = 0;
    int m_readbackH = 0;

    std::unordered_map<std::string, id<MTLBuffer>> m_maskReadbacks;

    bool m_dumpedMasksOnce = false;

#endif
};

} // namespace Metal
