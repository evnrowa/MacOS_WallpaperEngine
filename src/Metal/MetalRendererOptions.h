#pragma once

#include <cstdint>

namespace Metal {

enum class OutputScalingMode : std::uint8_t {
    Stretch = 0,
    Contain = 1,
    Cover = 2,
};

enum class DynamicDistortionQuality : std::uint8_t {
    Off = 0,
    Balanced = 1,
    Aggressive = 2,
    Auto = 3,
};

// Explicit opt-in for the lossy precise-mask optimization. The expensive
// effect interior is rendered at a reduced resolution, while the authored
// opacity mask is reapplied at full resolution so silhouette edges stay
// sharp. Unsupported graphs fail closed to the original full-resolution path.
enum class MaskBoundaryReconstructionQuality : std::uint8_t {
    Off = 0,
    Balanced = 1,    // 0.75x interior
    Performance = 2, // 0.50x interior
};

// User-selected routing policy.  Automatic is not an upscaling algorithm: it
// measures complete Native and Spatial 0.75 command buffers, then keeps one
// stable route.  Temporal remains a manual-only choice.
enum class MetalFXRoutingPolicy : std::uint8_t {
    Automatic = 0,
    Native = 1,
    Spatial = 2,
    Temporal = 3,
};

struct MetalRendererOptions {
    // 0 = uncapped (driven by display link refresh)
    double maxFps = 0.0;

    // Independent adaptive FPS cap. It is active iff maxFps >= 60; after the
    // renderer has no user interaction for the grace period, the effective cap
    // becomes exactly maxFps / 2. The configured maxFps itself is never changed.
    bool enableAdaptiveFrameRate = false;

    // Fresh installs default to the conservative automatic route. It starts
    // Native and selects Spatial 0.75 only after a stable full-frame A-B-A win.
    MetalFXRoutingPolicy metalfxPolicy = MetalFXRoutingPolicy::Automatic;
    // Manual render-resolution scale (0 < scale <= 1). Automatic always uses
    // a fixed 0.75 candidate and never mutates this saved manual value.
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

    // Experimental PUEC route for registered Puppet effect graphs. The GUI
    // defaults this ON for fresh installs; non-GUI/headless construction stays
    // OFF unless the environment capability route is explicitly selected.
    bool enablePuppetEffectCompaction = false;

    // Experimental exact Puppet sparse spatial-temporal route. The GUI
    // defaults this ON for fresh installs because native desktop pixel work is
    // GPU-dominant; non-GUI/headless construction stays OFF unless explicitly
    // selected. It keeps authored logical coordinates, executes only
    // dependency-proven group footprints, and fails closed before publish.
    // This remains separate from the bounded packed PUEC route above.
    bool enablePuppetSparseTemporalEffects = false;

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

} // namespace Metal
