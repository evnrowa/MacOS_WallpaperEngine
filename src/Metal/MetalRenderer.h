#pragma once

#include <memory>
#include <string>
#include <atomic>
#include <limits>
#include <unordered_map>

#ifdef __OBJC__
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#endif

#include "SceneRuntime/SceneRuntime.h"

namespace WallpaperEngine::Assets { class AssetLocator; }
namespace SceneRuntime { class SceneRenderer; }
namespace Assets { class TextureLoader; }

namespace Metal {

enum class OutputScalingMode : uint8_t {
    Stretch = 0,
    Contain = 1,
    Cover = 2,
};

enum class DynamicDistortionQuality : uint8_t {
    Off = 0,
    Balanced = 1,
    Aggressive = 2,
    Auto = 3,
};

// Explicit opt-in for the lossy precise-mask optimization. The expensive
// effect interior is rendered at a reduced resolution, while the authored
// opacity mask is reapplied at full resolution so silhouette edges stay
// sharp. Unsupported graphs fail closed to the original full-resolution path.
enum class MaskBoundaryReconstructionQuality : uint8_t {
    Off = 0,
    Balanced = 1,    // 0.75x interior
    Performance = 2, // 0.50x interior
};

struct EffectQualityAutoState;
struct ContentAwareQuietState;

enum class MetalFXUpscalingMode : uint8_t {
    Spatial = 0,
    Temporal = 1,
};

class RenderTargetPool;
class MetalPipelineCache;

struct MetalRendererOptions {
    // 0 = uncapped (driven by display link refresh)
    double maxFps = 0.0;

    // Independent adaptive FPS cap. It is active iff maxFps >= 60; after the
    // renderer has no user interaction for the grace period, the effective cap
    // becomes exactly maxFps / 2. The configured maxFps itself is never changed.
    bool enableAdaptiveFrameRate = false;

    // MetalFX Spatial Scaler (upscaling) for performance.
    bool enableMetalFXSpatial = false;
    MetalFXUpscalingMode metalfxMode = MetalFXUpscalingMode::Spatial;
    // Render resolution scale (0 < scale <= 1). Only used when MetalFX is enabled.
    float metalfxScale = 0.75f;

    // How the authored scene is mapped into the actual output aspect ratio.
    OutputScalingMode outputScalingMode = OutputScalingMode::Cover;

    // Aggressive optimization: cache and reuse static pre-particle
    // layers by hashing transform/visibility/texture identity and
    // reusing the prior frame's render when nothing changed.
    //
    // Default ON as of Phase 3.4b (2026-04-20).  An earlier default-on
    // attempt failed with 26% pixel divergence on long_island; root
    // cause was that objectIsDynamic didn't flag framebuffer-dependent
    // composites (Translucent / Additive material blend, or
    // colorBlendMode > 0) as dynamic — the cached static render did
    // not see the in-sequence dynamic content below those objects.
    // Phase 3.4b extends the dynamic predicate to catch those; AO ON
    // now yields pixel-identical output to AO OFF on long_island /
    // chill_ocean at frame 60.  Stacks orthogonally with the 效果画质
    // tier: AO skips entire static-object render chains (big win on
    // static-heavy scenes), 效果画质 shrinks RTs within the remaining
    // dynamic chains (continues to win even when AO is on).
    bool enableAggressiveOptimization = true;

    // UI "效果画质" tier — scales down ping-pong composite RT families
    // plus low-frequency explicit scratch RTs such as shine rays to
    // reduce texture-fetch bandwidth (the dominant cost per the Phase
    // 3.3 profile: 96% Texture-Read-Limiter on hottest effect encoders).
    // UI tier mapping:
    //   High   → 1.0 / 1.0 (no downscale)
    //   Medium → 0.75 / 0.75
    //   Low    → 0.5 / 0.5
    // Name kept as "DynamicDistortionQuality" for ABI/bridging-header
    // stability; the actual semantic is now broader (applies to every
    // effect chain, not just waterwaves/foliagesway).  Env var
    // SCENE_EFFECT_RT_SCALE=<0.25..1.0> overrides the main-ping-pong
    // scale; SCENE_SHINE_RT_SCALE=<0.25..1.0> overrides the shine
    // scratch scale when set (debug / power-user precise control).
    DynamicDistortionQuality dynamicDistortionQuality = DynamicDistortionQuality::Off;

    // Lossy and therefore never enabled implicitly by the general effect
    // quality tier or auto calibration. Users must opt in separately.
    MaskBoundaryReconstructionQuality maskBoundaryReconstructionQuality =
        MaskBoundaryReconstructionQuality::Off;

    // Experimental final-effect ROI: for deferred final effects that write
    // only a small non-empty region, probe the local RT and restrict later
    // frames to that bounding box.  Opt-in because sudden mouse/audio-driven
    // expansion can outrun the previous-frame bounds until the next probe.
    bool enableDeferredFinalRoi = false;

    // Lossless RT lifetime optimization: allocate per-image ping-pong
    // intermediate RTs only after the object actually needs material/effect
    // passes.  Direct-to-scene and skip-material/effects objects never touch
    // those RTs, so eager allocation wastes memory on complex scenes.
    bool enableLazyImagePingRts = true;

    // MSAA sample count applied to the final scene framebuffer + puppet
    // albedo RTs.  1 = off (single-sample).  Must be a power-of-two
    // supported by the GPU (typically 1/2/4/8).  Higher values smooth
    // silhouette edges and suppress DXT5 decompression halos on puppet
    // textures (trunks / leaves on authored silhouettes), matching the
    // behaviour of the original Wallpaper Engine whose hardware pipeline
    // runs with MSAA enabled.  Cost: sampleCount× memory for MSAA
    // render targets and a per-frame resolve pass.
    int msaaSampleCount = 1;

    // MetalFX Frame Interpolation (experimental, macOS 26+).
    //
    // When ON, every second display-link tick is a synthesized
    // intermediate frame produced by MTLFXFrameInterpolator rather than
    // a real scene render, halving the GPU cost of rendering at a
    // given visual fps.  History consists of two display-resolution
    // color textures plus synthetic depth/motion (the MVP assumes no
    // per-pixel motion; static scenes look correct, animated scenes
    // may ghost — documented limitation).
    //
    // The UI toggle is hidden entirely when the runtime is < macOS 26
    // or the current Metal device doesn't advertise support.
    bool enableFrameInterpolation = false;

    // Experimental shader-domain motion-vector injection for the Temporal
    // MetalFX path. Kept as an explicit user setting because it is scene-
    // dependent and can cost extra motion/coverage passes.
    bool enableShaderMotionInjection = false;

    // Text-layer local supersampling. When enabled, text backing textures and
    // their local effect RTs are scaled by 1 / effective render scale, then
    // composited back into the scene at the original layer size.
    bool enableTextSupersampling = false;

    // Dynamic resolution: when ON, the renderer steers the internal
    // render scale frame-to-frame to keep GPU time under the target
    // budget (derived from the effective FPS cap, or 60fps when uncapped), then uses
    // the MetalFX Spatial scaler to upscale back to native.  Scale is
    // bounded to [0.6, 1.0] and adjusted in 0.1 steps with hysteresis +
    // rate limiting so the scaler/RT rebuild stays rare.  Owns the scale
    // (overrides the manual metalfxScale slider) while active; mutually
    // exclusive with Frame Interpolation (skipped while FI is active).
    bool enableDynamicResolution = false;

    // Lossless render-pass optimization: for passes that fully overwrite a
    // color target without blending or discard, use DontCare instead of Clear
    // so the driver can skip unnecessary tile initialization work.
    bool enableLoadActionDontCare = true;

    // Experimental godrays optimization: pair adjacent ray-march samples in
    // selected light-ray shaders.  This can reduce texture reads, but has a
    // small measured image delta on long_island, so keep it opt-in.
    bool enableGodraysSamplePairing = false;
};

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
    void markDirty();
    // Records user-facing activity for this renderer only. Continuous scene
    // animation must not call this, otherwise dynamic wallpapers never idle.
    // SceneAppController invokes it on the serial render queue.
    void markInteraction();
    // Memory-pressure levels 0/1. Always drops diagnostic readbacks; when the
    // owning surface is paused or occluded, also drops MetalFX/FI resources
    // that drawableSizeChanged() can rebuild before the next visible frame.
    void handleMemoryPressure(bool critical, bool releaseDisplayResources);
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
    // Scene-video textures have their own media clock, so freezing only the
    // animation timeline is insufficient. Called on the render queue by the
    // app controller whenever its effective pause/occlusion policy changes.
    void setEmbeddedVideoPaused(bool paused);

  private:
    // Encodes one MTLFXFrameInterpolator pass using the current
    // prev/cur/depth/motion/output textures.  Assumes FI resources
    // exist (caller must verify fiActive && historyValid).  Consumes
    // and clears m_fiHistoryResetPending.  Does NOT blit the output
    // anywhere — the caller decides whether this encode is a visible
    // interp frame (blit m_fiOutput → drawable) or a warm-up encode
    // on a real-render tick (discard output).
    void encodeFrameInterpolation(id<MTLCommandBuffer> cmd);

    // True when the render path should route through a MetalFX upscaler —
    // either the manual MetalFX toggle or the dynamic-resolution controller is active.
    bool spatialUpscaleEnabled() const {
        return m_options.enableMetalFXSpatial || m_options.enableDynamicResolution;
    }

    bool metalfxTemporalRequested() const;
    bool metalfxTemporalHistoryEnabled() const;
    bool shaderMotionInjectionEnabled() const;
    bool shaderMotionAllowTemporalEnabled() const;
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
    bool m_mfxTemporalReactiveMaskEnabled = false;
    bool m_mfxTemporalHistoryResetPending = false;
    float m_mfxTemporalLastParallaxX = std::numeric_limits<float>::max();
    float m_mfxTemporalLastParallaxY = std::numeric_limits<float>::max();

    // MetalFX Frame Interpolator resources (optional, macOS 26+).
    //
    // Two-texture ping-pong of display-resolution color.  On a real
    // frame, the current scene is rendered into m_fiCurColor (either
    // directly or by blitting m_mfxOutput → m_fiCurColor when Spatial
    // or Temporal is chained in front).  On an interpolated frame, the
    // interpolator consumes both prev and current to synthesize the
    // middle frame into m_fiOutput.  Depth + motion are flat/synthetic
    // for the zero-motion MVP.
    //
    // m_fiParity: 0 = next frame is a real render, 1 = next is interp.
    // Flipped at end of each drawFrame().
    // m_fiHistoryValid: false until two consecutive real frames have
    // filled prev and cur — prevents feeding the interpolator with
    // undefined prev on the very first frame or after a rebuild.
    id  m_mfxFrameInterpolator = nil; // id<MTLFXFrameInterpolator>
    id<MTLTexture> m_fiPrevColor = nil;
    id<MTLTexture> m_fiCurColor  = nil;
    id<MTLTexture> m_fiDepth     = nil;  // flat synthetic depth
    id<MTLTexture> m_fiMotion    = nil;  // all-zero motion
    id<MTLTexture> m_fiOutput    = nil;
    uint8_t m_fiParity = 0;
    bool    m_fiHistoryValid = false;

    // Two most recent real-frame wall-clock times.  The FI deltaTime is
    // defined as "time between current and previous frame" (per Apple
    // docs), i.e. the gap between the two real frames that prev/cur
    // were rendered at — NOT the gap between "last real frame and
    // current tick."  Using the latter feeds FI a deltaTime that
    // shrinks as interp frames approach the next real tick, which
    // distorts any time-based heuristics inside the interpolator.
    double  m_fiPrevRealFrameTime = -1.0;
    double  m_fiCurRealFrameTime  = -1.0;

    // Set true whenever the scene context changes in a way that should
    // invalidate the interpolator's internal history (wallpaper switch,
    // resize, toggle-on, puppet reload, etc.).  Consumed on the next
    // interp encode, which sets shouldResetHistory = YES, then cleared.
    bool    m_fiHistoryResetPending = false;

    // Frame-class counters for the SCENE_FI_HUD=1 diagnostic.  The
    // logger samples and resets these once per second so users can
    // verify FI is actually alternating real/interp in the expected
    // 1:1 ratio (and, by extension, that GPU render load is ~halved).
    uint32_t m_fiRealFrameCount   = 0;
    uint32_t m_fiInterpFrameCount = 0;
    double   m_fiHudLastLogTime   = -1.0;

    // Phase 2.2 scaffolding: last frame's scene parallax displacement
    // (in ortho units), used to compute a global screen-space motion
    // vector per real-tick.  The delta
    //   (currentParallax - lastParallax) → scaled to display pixels
    // is written to m_fiMotion so FI has something non-zero to
    // interpolate against.  It's a crude approximation — every pixel
    // gets the same motion, regardless of object depth or local
    // animation — but it's the minimum signal needed to unblock
    // continuous-stream FI and verify the wiring end-to-end.  Phase
    // 2.3+ replaces this with per-object motion from a dedicated
    // motion-render pass.
    //
    // Sentinel: the x == FLT_MAX special value means "uninitialised —
    // seed to current on next use so first-tick delta is zero."
    // Reset to sentinel on any FI resource rebuild (resize / toggle /
    // scene switch).
    float m_fiLastParallaxX = std::numeric_limits<float>::max();
    float m_fiLastParallaxY = std::numeric_limits<float>::max();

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

    // SCENE_GPU_TIMING=1 — rolling GPU-time accumulator sampled from
    // each command buffer's gpuEndTime - gpuStartTime.  Reported once
    // per second as (avg_ms, samples, current_fps) so we can
    // empirically measure optimization effects across commits.
    double   m_gpuTimingAccumMs = 0.0;
    uint32_t m_gpuTimingSamples = 0;
    double   m_gpuTimingLastLogTime = -1.0;

    // Phase 3.3 — per-category GPU-time buckets.  Same source as
    // m_gpuTimingAccumMs (cmd.GPUEndTime - cmd.GPUStartTime), split
    // by frame class so we can see what FI / Spatial actually save.
    //
    // Logged once per second alongside [GPU-Timing] when SCENE_GPU_TIMING=1:
    //   real    — plain render tick, no FI active
    //   realFI  — render tick with FI streaming encode piggy-backed
    //   interp  — FI-produced synthesized frame (no scene render)
    //   spatial — render tick with MetalFX Spatial scale pass
    double   m_gpuTimingRealMs      = 0.0;
    uint32_t m_gpuTimingRealN       = 0;
    double   m_gpuTimingRealFiMs    = 0.0;
    uint32_t m_gpuTimingRealFiN     = 0;
    double   m_gpuTimingInterpMs    = 0.0;
    uint32_t m_gpuTimingInterpN     = 0;
    double   m_gpuTimingSpatialMs   = 0.0;
    uint32_t m_gpuTimingSpatialN    = 0;
    double   m_gpuTimingTemporalMs  = 0.0;
    uint32_t m_gpuTimingTemporalN   = 0;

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
