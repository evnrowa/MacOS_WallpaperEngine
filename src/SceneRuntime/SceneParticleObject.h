#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "SceneTimeStage.h"
#include "WallpaperEngine/Data/Model/UserSetting.h"

namespace SceneRuntime {

// Minimal particle object representation for the MACOS_ONLY SceneRuntime path.
// This is intentionally a small subset of Wallpaper Engine's particle system:
// - CPU simulated particles (spawn + linear movement)
// - Sprite rendering with a single texture
//
// Parsed to roughly match ObjectParser::parseParticle defaults where possible.
struct SceneParticleObject {
    static constexpr uint32_t kWorldSpaceSimulationFlag = 1u << 0;
    static constexpr uint32_t kPerspectiveProjectionFlag = 1u << 2;

    enum class RendererOrientation : int {
        Screen = 0,
        Upright = 1,
        Fixed = 2,
    };

    int id = -1;
    int rngSeedId = -1;
    int sceneIndex = -1;
    int parentId = -1;
    int visibilitySourceParticleId = -1;
    std::string name;
    // Particle JSON path this object was loaded from (e.g.
    // "particles/presets/snowperspective.json").  Used to detect WE
    // "*perspective" presets that must render through the scene's
    // perspective camera instead of the 2D ortho projection.
    std::string particleFilePath;
    bool usesPerspectiveProjection = false;
    std::vector<int> dependencies;

    // Transform-ish settings.  Particle-local angles are radians (matching WE's
    // particle path); parent object/node angles remain in the normal scene
    // transform convention and are converted when resolving the world transform.
    WallpaperEngine::Data::Model::UserSettingUniquePtr origin;
    WallpaperEngine::Data::Model::UserSettingUniquePtr scale;
    WallpaperEngine::Data::Model::UserSettingUniquePtr angles;
    WallpaperEngine::Data::Model::UserSettingUniquePtr visible;
    TimeStageVisibilityBinding timeStageVisibility = TimeStageVisibilityBinding::None;
    glm::vec2 parallaxDepth = glm::vec2(0.0f);
    bool hasParallaxDepth = false;
    bool disablePropagation = false;
    // Live layer playback controlled by WE scripts through thisLayer.play(),
    // pause(), and stop(). Paused systems keep their existing particles frozen
    // and do not initialize or emit a new system until playback resumes.
    bool playing = true;

    // Per-parent emission (WE "static child of an emitting spawner").  When a
    // promoted static child belongs to a spawner whose emitter spreads its
    // (otherwise invisible) parent particles over an area, the child's glyphs
    // spawn at those live parent-particle positions (+ childEmitOffset) instead
    // of a fixed grid origin — matching WE, where each parent particle hosts
    // the child system at its own position (sub_1401E3E50 bakes the parent pos
    // into the child transform).  The promoted child's transform is aligned to
    // the spawner's (origin/scale/angles) so parent-local positions map to the
    // same world space.  spawnerSourceId keys the spawner's ParticleSystemState.
    int spawnerSourceId = -1;
    bool emitAtSpawnerParents = false;
    glm::vec3 childEmitOffset = glm::vec3(0.0f);

    // Compose-layer parent effects, applied directly to this particle's output
    // as a targeted substitute for routing the particle through the parent
    // composelayer's FBO+effect chain (which is image-object-only).  When the
    // particle's parent chain leads to a passthrough composelayer carrying a
    // "tint" and/or "opacity" effect, SceneLoader copies those values here and
    // the particle fragment shader replicates them (additive tint + screen-UV
    // opacity mask).  See m3 matrix (id 4183 under composite 1322).
    bool composeTintEnabled = false;
    glm::vec3 composeTintColor = glm::vec3(0.0f); // additive (BLENDMODE 31)
    float composeTintAlpha = 1.0f;                // tint blend opacity (g_BlendAlpha)
    bool composeMaskEnabled = false;
    std::string composeMaskPath;                  // opacity mask texture (screen-UV)
    float composeMaskAlpha = 1.0f;                // opacity g_UserAlpha

    // Particle definition (subset, but shaped to match common WE presets).
    uint32_t flags = 0;
    bool usesWorldSpaceSimulation() const {
        return (flags & kWorldSpaceSimulationFlag) != 0u;
    }
    uint32_t maxCount = 100;
    float startTime = 0.0f;
    bool ignoreStartTimeDelay = false;

    struct ScalarChangeOp {
        float startTime = 0.0f;
        float endTime = 1.0f;
        float startValue = 1.0f;
        float endValue = 0.0f;
    };

    enum class EmitterType : uint8_t {
        Unknown = 0,
        SphereRandom,
        BoxRandom,
    };

    struct ParticleEmitter {
        EmitterType type = EmitterType::Unknown;
        uint32_t flags = 0;
        float rate = 5.0f;
        float duration = 0.0f;
        glm::vec3 origin = glm::vec3(0.0f);
        glm::vec3 directions = glm::vec3(1.0f, 1.0f, 0.0f);
        // WE "sign" forces a component's sign after the random spread is
        // applied: 0 = unconstrained, >0 = force positive, <0 = force
        // negative.  snowperspective uses "0 0 1" to keep depth Z >= 0 so
        // every flake recedes INTO the scene (never toward the viewer).
        glm::vec3 sign = glm::vec3(0.0f);
        glm::vec3 distanceMin = glm::vec3(0.0f);
        glm::vec3 distanceMax = glm::vec3(256.0f);
        uint32_t instantaneous = 0;
        float speedMin = 0.0f;
        float speedMax = 0.0f;
        int controlPoint = -1;
    };

    struct ControlPoint {
        int id = -1;
        uint32_t flags = 0;
        glm::vec3 offset = glm::vec3(0.0f);
        bool lockToPointer = false;
    };

    enum class ChildType : uint8_t {
        Unknown = 0,
        Static,
        EventFollow,
        EventSpawn,
        EventDeath,
    };

    struct ChildParticle {
        int id = -1;
        ChildType type = ChildType::Unknown;
        std::string name;
        std::shared_ptr<SceneParticleObject> definition;
        uint32_t flags = 0;
        int controlPointStartIndex = 0;
        float probability = 0.0f;
        uint32_t maxCount = 0;
        glm::vec3 origin = glm::vec3(0.0f);
        glm::vec3 angles = glm::vec3(0.0f);
        glm::vec3 scale = glm::vec3(1.0f);
    };

    std::vector<ParticleEmitter> emitters;
    std::vector<ControlPoint> controlPoints;
    std::vector<ControlPoint> instanceControlPoints;
    std::vector<ChildParticle> children;

    enum class InitializerKind : uint8_t {
        SizeRandom,
        LifetimeRandom,
        AlphaRandom,
        ColorRandom,
        VelocityRandom,
        RotationRandom,
        AngularVelocityRandom,
        TurbulentVelocityRandom,
    };
    std::vector<InitializerKind> initializerOrder;

    EmitterType emitterType = EmitterType::Unknown;
    float rate = 5.0f;
    glm::vec3 emitterOrigin = glm::vec3(0.0f);
    glm::vec3 emitterDirections = glm::vec3(1.0f, 1.0f, 0.0f);
    glm::vec3 distanceMin = glm::vec3(0.0f);
    glm::vec3 distanceMax = glm::vec3(256.0f);

    // Initializers.
    bool hasSizeRandom = false;
    bool hasLifetimeRandom = false;
    bool hasAlphaRandom = false;
    bool hasColorRandom = false;
    float sizeMin = 4.0f;
    float sizeMax = 16.0f;
    float sizeExponent = 1.0f;

    float lifetimeMin = 0.25f;
    float lifetimeMax = 1.5f;

    float alphaMin = 0.25f;
    float alphaMax = 1.0f;
    float alphaExponent = 1.0f;

    glm::vec3 colorMin = glm::vec3(1.0f);
    glm::vec3 colorMax = glm::vec3(1.0f);

    bool hasVelocityRandom = false;
    glm::vec3 velocityMin = glm::vec3(0.0f);
    glm::vec3 velocityMax = glm::vec3(0.0f);

    bool hasRotationRandom = false;
    glm::vec3 rotationMin = glm::vec3(0.0f);
    glm::vec3 rotationMax = glm::vec3(0.0f);

    bool hasAngularVelocityRandom = false;
    glm::vec3 angularVelocityMin = glm::vec3(0.0f);
    glm::vec3 angularVelocityMax = glm::vec3(0.0f);

    bool hasTurbulentVelocityRandom = false;
    float turbulentScale = 1.0f;
    float turbulentSpeedMin = 0.0f;
    float turbulentSpeedMax = 0.0f;
    // Timescale lets the flow field evolve over real-time.  vapor0 smoke
    // declares timescale=0.5, meaning the streamlines rotate at half
    // wall-clock rate — without this the field direction would be fixed
    // in time and every particle would travel the same straight line.
    float turbulentTimescale = 1.0f;
    // Per-particle phase offset (uniform in [0, phasemax]).  Applied to
    // the noise-field sample so each particle gets a slightly desynchro-
    // nized sway.  vapor0 uses phasemax=0 so all particles share phase.
    float turbulentPhaseMax = 0.0f;
    glm::vec3 turbulentForward = glm::vec3(0.0f);
    glm::vec3 turbulentRight = glm::vec3(0.0f);
    // `offset` parameter — multiplies the perlin noise output before
    // adding forward.x to form the per-spawn rotation angle.  IDA
    // case 8 of sub_1401F1210: angle = perlin · π · offset + forward.x.
    float turbulentOffset = 0.0f;
    // The vector-form initializer is selected from authored intent, not from
    // a wallpaper name/preset allow-list. Older presets often contain only a
    // scalar `scale` and use the legacy drift fallback; presets that author a
    // direction/axis/offset describe the real rotated-vector initializer.
    bool turbulentVectorParametersAuthored = false;

    // Per-frame `turbulence` OPERATOR (continuous wobble, distinct from the
    // turbulentvelocityrandom INITIALIZER above which sets a one-shot
    // velocity at spawn).  Each particle gets a random phase + speed at
    // spawn; per frame, velocity is perturbed by a pseudo-noise direction
    // along masked axes, scaled by speed * scale * dt.  WE binary defaults
    // (sub_140189BF0): timescale=1, mask="1 1 1", scale=0.5, speed=0,
    // phase=0.
    bool opTurbulenceContinuous = false;
    glm::vec3 turbOpMask = glm::vec3(1.0f);
    float turbOpScale = 0.5f;
    float turbOpSpeedMin = 0.0f;
    float turbOpSpeedMax = 0.0f;
    float turbOpPhaseMin = 0.0f;
    float turbOpPhaseMax = 0.0f;
    float turbOpTimescale = 1.0f;
    // Continuous turbulence can be modulated by the live audio spectrum. Keep
    // these authored dependencies in the runtime model so motion-plan
    // classification cannot mistake an audio-reactive system for autonomous
    // noise. The renderer does not yet evaluate the modulation itself.
    int turbOpAudioProcessingMode = 0;
    glm::vec2 turbOpAudioProcessingBounds = glm::vec2(0.0f, 1.0f);
    int turbOpAudioProcessingFrequencyEnd = 64;

    // Operators.
    bool opMovement = false;
    glm::vec3 gravity = glm::vec3(0.0f);
    float drag = 0.0f;

    bool opAngularMovement = false;
    float angularDrag = 0.0f;
    glm::vec3 angularForce = glm::vec3(0.0f);

    bool opAlphaFade = false;
    float fadeIn = 0.0f;   // fraction of lifetime [0..1]
    float fadeOut = 1.0f;  // fraction of lifetime [0..1]

    bool opSizeChange = false;
    std::vector<ScalarChangeOp> sizeChanges;
    float sizeChangeStartTime = 0.0f;
    float sizeChangeEndTime = 1.0f;
    float sizeChangeStartValue = 1.0f;
    float sizeChangeEndValue = 0.0f;

    bool opAlphaChange = false;
    float alphaChangeStartTime = 0.0f;
    float alphaChangeEndTime = 1.0f;
    float alphaChangeStartValue = 1.0f;
    float alphaChangeEndValue = 0.0f;

    bool opColorChange = false;
    float colorChangeStartTime = 0.0f;
    float colorChangeEndTime = 1.0f;
    glm::vec3 colorChangeStartValue = glm::vec3(1.0f);
    glm::vec3 colorChangeEndValue = glm::vec3(1.0f);

    bool opOscillatePosition = false;
    // Same WE-binary defaults as oscAlpha* (sub_140188740): inserts 1.0/5.0
    // when only one bound is specified.
    glm::vec3 oscPosMask = glm::vec3(1.0f, 1.0f, 0.0f);
    float oscPosFreqMin = 1.0f;
    float oscPosFreqMax = 5.0f;
    float oscPosPhaseMin = 0.0f;
    float oscPosPhaseMax = 6.28318530718f;
    float oscPosScaleMin = 0.0f;
    float oscPosScaleMax = 0.0f; // scene units (pixels in ortho space)

    bool opOscillateAlpha = false;
    // Missing scalemax is the normal/full-bright upper bound for alpha
    // oscillation. Presets such as lost_cat Star_01 specify only scalemin=0.2;
    // treating the missing upper bound as 0 makes the whole sky pulse between
    // dim and invisible.
    float oscAlphaFreqMin = 1.0f;
    float oscAlphaFreqMax = 10.0f;
    float oscAlphaPhaseMin = 0.0f;
    float oscAlphaPhaseMax = 6.28318530718f;
    float oscAlphaScaleMin = 0.0f;
    float oscAlphaScaleMax = 1.0f;

    bool opOscillateSize = false;
    float oscSizeFreqMin = 1.0f;
    float oscSizeFreqMax = 10.0f;
    float oscSizePhaseMin = 0.0f;
    float oscSizePhaseMax = 6.28318530718f;
    float oscSizeScaleMin = 0.8f;
    float oscSizeScaleMax = 1.2f;

    bool opControlPointAttract = false;
    struct ControlPointAttractOp {
        int controlPoint = 0;
        glm::vec3 origin = glm::vec3(0.0f);
        float scale = 0.0f;
        float threshold = 0.0f;
    };
    std::vector<ControlPointAttractOp> controlPointAttractOps;
    int controlPoint = 0;
    glm::vec3 controlPointOrigin = glm::vec3(0.0f);
    float controlPointScale = 0.0f;
    float controlPointThreshold = 0.0f;

    bool opVortex = false;
    struct VortexOp {
        int controlPoint = 0;
        glm::vec3 axis = glm::vec3(0.0f, 0.0f, 1.0f);
        glm::vec3 offset = glm::vec3(0.0f);
        float distanceInner = 0.0f;
        float distanceOuter = 1000.0f;
        float speedInner = 100.0f;
        float speedOuter = 0.0f;
        int audioProcessingMode = 0;
    };
    std::vector<VortexOp> vortexOps;

    // Sprite texture (typically from particle material pass texture0).
    std::string texture0;

    // Blending hint from particle material.
    int blendingMode = 2; // Translucent by default (WallpaperEngine::Data::Model::BlendingMode_Translucent)

    // Material constants (genericparticle defaults)
    float overbright = 1.0f;
    bool cutoutEnabled = false;
    float cutoutStart = 0.1f;
    float cutoutEnd = 0.2f;
    float cutoutOpacity = 1.0f;
    bool alphaToCoverage = false;

    // Spritesheet combos
    bool spritesheetBlend = false;
    bool spritesheetBlendNPOT = false;

    // Renderer settings (sprite/spritetrail/ropetrail/rope)
    enum class RendererType : uint8_t {
        Sprite = 0,
        SpriteTrail,
        RopeTrail,
        Rope,
        Unknown,
    } rendererType = RendererType::Sprite;

    float trailLength = 0.0f;
    float trailMaxLength = 0.0f;
    float trailMinLength = 0.0f;
    // RopeTrail history snapshots per particle. The Windows parser defaults
    // the omitted field to four and clamps authored values to [2, 32].
    int trailSegments = 4;
    int trailSubdivision = 1;
    bool trailFadeAlpha = false;
    bool trailFadeSize = false;
    bool trailUVScrolling = false;
    RendererOrientation rendererOrientation = RendererOrientation::Screen;
    uint32_t rendererFlags = 0;

    // Scene object-level `color` field (the "颜色" column in the WE
    // editor UI; image objects also use this).  Multiplies the per-
    // particle color tint, so a gray-textured spark with no per-
    // particle colorrandom can still render orange when the object
    // sets `color: "1 0.5 0.2"`.  Defaults to white = no effect.
    glm::vec3 objectColor = glm::vec3(1.0f);

    // Instance overrides (scene object-level)
    float instanceCount = 1.0f;
    float instanceRate = 1.0f;
    bool hasInstanceCountOverride = false;
    bool hasInstanceRateOverride = false;
    float instanceLifetime = 1.0f;
    float instanceAlpha = 1.0f;
    float instanceSize = 1.0f;
    float instanceSpeed = 1.0f;
    float instanceBrightness = 1.0f;
    glm::vec3 instanceColorN = glm::vec3(1.0f);
    // Distinguishes an authored/scripted tint from the implicit white default.
    // Color-change operators may preserve their brightness envelope while the
    // explicit instance tint remains the final hue.
    bool hasInstanceColorNOverride = false;
    bool instanceColorNInherited = false;

    // Animation settings (aligned with Linux CParticle)
    int animationMode = 0; // 0: Loop, 1: Clamp, 2: RandomFrame
    float sequenceMultiplier = 1.0f;
    bool hasExplicitAnimationMode = false;
    bool hasExplicitSequenceMultiplier = false;

    // NEW: Advanced rendering features (NORMALMAP, REFRACT, LIGHTING)
    // Texture sources
    std::string texture1_normalmap;  // texture1 = normalmap (when NORMALMAP combo enabled)
    std::string texture2_refraction; // texture2 = refraction buffer (when REFRACT combo enabled)

    // Feature flags
    bool normalmapEnabled = false;
    bool refractEnabled = false;
    bool lightingEnabled = false;
    bool doubleSidedLighting = false;
    bool fogEnabled = false;

    // Refraction parameters
    float refractStrength = 0.1f;

    // Lighting parameters
    glm::vec3 lightAmbientColor = glm::vec3(0.2f, 0.35f, 0.55f);
    glm::vec3 lightSkylightColor = glm::vec3(0.8f, 0.9f, 1.0f);
    glm::vec3 lightSunColor = glm::vec3(1.0f, 1.0f, 0.95f);
    glm::vec3 lightSunDir = normalize(glm::vec3(1.0f, 1.0f, 1.0f));

    // Fog parameters
    float fogStartDistance = 0.0f;
    float fogEndDistance = 100.0f;
    glm::vec3 fogColor = glm::vec3(0.8f, 0.9f, 1.0f);
};

} // namespace SceneRuntime
