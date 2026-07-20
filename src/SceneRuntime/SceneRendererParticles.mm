// SceneRendererParticles.mm - particle rendering extracted from SceneRenderer::render().
#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#import <Foundation/Foundation.h>

#include "Metal/RenderTargetPool.h"
#include "Metal/MetalPipelineCache.h"
#include "Metal/PremulAlphaMode.h"
#include "Metal/SignpostScope.h"
#include "Metal/WEEffectPipelineCache.h"
#include "Assets/TextureLoader.h"
#include "TransformResolver.h"
#include "ParticleProjection.h"
#include "ParticleMotionPlan.h"
#include "ParticleRopeTrail.h"
#include "ParticleSimulation.h"
#include "LayerEvaluator.h"
#include "SceneCameraMatrices.h"
#include "SceneScriptPreparedBindings.h"

#include "WallpaperEngine/Logging/Log.h"

#include <unordered_set>
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <limits>
#include <optional>
#include <vector>
#include <unordered_map>
#include <nlohmann/json.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "SceneRendererHelpers.h"
#include "SceneClockUniforms.h"

namespace SceneRuntime {

// GPU-side per-instance particle data (non-WE instanced path).
struct ParticleInstanceGPU {
    vector_float2 posUV;
    float posNdcZ;
    float _pad0;
    vector_float2 sizePx;
    vector_float4 rotation;
    float frame;
    vector_float2 velDir;
    vector_float4 color;
};

struct ParticleVertex {
    float position[3];
    float texCoordVec4[4];   // uv.xy, rotation.z, size
    float color[4];
    float texCoordVec4C1[4]; // velocity.xyz, lifetimeNormOrFrame
    float texCoordC2[2];     // rotation.xy
};
static_assert(sizeof(ParticleVertex) == sizeof(float) * 17, "ParticleVertex must be tightly packed");

static std::uint64_t particleTemporalMotionKey(std::uint64_t domain,
                                               std::uint64_t owner,
                                               std::uint64_t spawnSeed) {
    std::uint64_t hash = 1469598103934665603ull;
    const std::uint64_t values[3] = {domain, owner, spawnSeed};
    for (const std::uint64_t value : values) {
        hash ^= value;
        hash *= 1099511628211ull;
    }
    return hash;
}

static bool particleProjectionDiffersOnlyByXYTranslation(
    const glm::mat4& previous,
    const glm::mat4& current) {
    constexpr float kEpsilon = 1.0e-5f;
    for (int column = 0; column < 4; ++column) {
        for (int row = 0; row < 4; ++row) {
            // Translation in clip X/Y is the only matrix-domain change for
            // which a center vector is exact over the complete sprite quad.
            if (column == 3 && (row == 0 || row == 1)) continue;
            if (std::abs(previous[column][row] - current[column][row]) >
                kEpsilon) {
                return false;
            }
        }
    }
    return true;
}

static std::optional<vector_float2> particleCenterMotionPixels(
    const glm::mat4& previousMvp,
    const glm::mat4& currentMvp,
    const glm::vec3& previousPosition,
    const glm::vec3& currentPosition,
    const glm::vec2& resolution) {
    const glm::vec4 previousClip =
        previousMvp * glm::vec4(previousPosition, 1.0f);
    const glm::vec4 currentClip =
        currentMvp * glm::vec4(currentPosition, 1.0f);
    if (!std::isfinite(previousClip.x) || !std::isfinite(previousClip.y) ||
        !std::isfinite(previousClip.w) || !std::isfinite(currentClip.x) ||
        !std::isfinite(currentClip.y) || !std::isfinite(currentClip.w) ||
        std::abs(previousClip.w) <= 1.0e-6f ||
        std::abs(currentClip.w) <= 1.0e-6f) {
        return std::nullopt;
    }
    const glm::vec2 previousNdc =
        glm::vec2(previousClip) / previousClip.w;
    const glm::vec2 currentNdc =
        glm::vec2(currentClip) / currentClip.w;
    const glm::vec2 motion =
        (previousNdc - currentNdc) * (0.5f * resolution);
    if (!std::isfinite(motion.x) || !std::isfinite(motion.y)) {
        return std::nullopt;
    }
    return vector_float2{motion.x, motion.y};
}

static const std::string kGenericParticleShader = "genericparticle";
static const std::string kGenericRopeParticleShader = "genericropeparticle";

static inline float weParticleMovementDragDt(float dt) {
    // Windows WE computes a separate delta for the animated sprite movement
    // captures that expose this path:
    //   dt * pow(min(0.025 / particleFrameInterval, 1), 0.7)
    // over_seas' sequenced bird particles match the capture with the particle
    // interval at 30 Hz.
    static const float kDragScale = std::pow(std::min(0.025f / (1.0f / 30.0f), 1.0f), 0.7f);
    return dt * kDragScale;
}

static std::optional<float> particleEnvFloat(const char* name) {
    const char* s = ::getenv(name);
    if (!s || !s[0]) return std::nullopt;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s) return std::nullopt;
    return v;
}

struct WEMovementStepSIMD {
    vector_float3 positionDelta;
    vector_float3 velocity;
};

static inline WEMovementStepSIMD applyWeParticleMovement(
    const vector_float3& velocity,
    const glm::vec3& gravity,
    float drag,
    float speedMul,
    bool useWeDragDt,
    float dt) {
    const float dragDt = useWeDragDt ? weParticleMovementDragDt(dt) : dt;
    const ParticleMovementStep step = advanceParticleMovementWE(
        glm::vec3(velocity.x, velocity.y, velocity.z),
        gravity,
        drag,
        speedMul,
        dt,
        dragDt);
    return WEMovementStepSIMD{
        vector_float3{step.positionDelta.x,
                      step.positionDelta.y,
                      step.positionDelta.z},
        vector_float3{step.velocity.x, step.velocity.y, step.velocity.z}};
}

static inline glm::vec3 rotateVectorAroundAxis(const glm::vec3& v,
                                               const glm::vec3& axis,
                                               float angle) {
    const float axisLen = glm::length(axis);
    if (axisLen <= 1.0e-6f) return v;
    const glm::vec3 n = axis / axisLen;
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    return (v * c) + (glm::cross(n, v) * s) + (n * glm::dot(n, v) * (1.0f - c));
}

static inline glm::vec3 clampColor01(const glm::vec3& c) {
    return glm::vec3(std::clamp(c.r, 0.0f, 1.0f),
                     std::clamp(c.g, 0.0f, 1.0f),
                     std::clamp(c.b, 0.0f, 1.0f));
}

static inline glm::vec3 particleInstanceColorNAuthoredForShader(const SceneParticleObject& pobj) {
    return clampColor01(pobj.instanceColorN);
}

static inline glm::vec3 particleInstanceColorNForShader(const SceneParticleObject& pobj) {
    // WE stores instanceoverride.colorn in authored/color-picker space, but
    // child/inherited particle modulation receives it in shader-linear space.
    // over_seas EID1694 shows 0.20000,0.21961,0.37647 arriving as
    // 0.04000,0.048229,0.14173; long_island EID744 similarly inherits the
    // parent red as 0.98431^2.
    const glm::vec3 c = particleInstanceColorNAuthoredForShader(pobj);
    return c * c;
}

static inline bool particleTextureNameLooksSpritesheet(const std::string& name) {
    const size_t sep = name.find_last_of('_');
    if (sep == std::string::npos || sep + 1 >= name.size()) return false;
    size_t i = sep + 1;
    auto readUInt = [&](int& out) -> bool {
        if (i >= name.size() || name[i] < '0' || name[i] > '9') return false;
        int v = 0;
        while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
            v = v * 10 + (name[i] - '0');
            ++i;
        }
        out = v;
        return true;
    };
    int w = 0, h = 0, frames = 0;
    if (!readUInt(w) || i >= name.size() || name[i++] != 'x') return false;
    if (!readUInt(h) || i >= name.size() || name[i++] != 'x') return false;
    if (!readUInt(frames) || i != name.size()) return false;
    return w > 0 && h > 0 && frames > 1;
}

static inline void updateParticleSpritesheetFrame(float age,
                                                  float lifetime,
                                                  int animationMode,
                                                  float sequenceMultiplier,
                                                  bool hasExplicitSequenceMultiplier,
                                                  int frameCount,
                                                  float sequenceDuration,
                                                  float& frame,
                                                  float& frameTimer) {
    if (frameCount <= 1) return;

    const float lifetimePos = lifetime > 0.0f ? age / lifetime : 0.0f;
    const float animSpeed = std::max(0.0f, sequenceMultiplier);
    const float frames = static_cast<float>(frameCount);

    if (animationMode == 2) { // RandomFrame: frameTimer is randomized at spawn.
        float randomizedFrame = frameTimer * frames;
        if (randomizedFrame >= frames) randomizedFrame = frames - 0.01f;
        frame = std::floor(randomizedFrame);
        return;
    }

    // Wallpaper Engine's particle update derives the sequence coordinate from
    // normalized lifetime and the authored sequence multiplier. In the
    // original binary, the equivalent SIMD path is:
    //
    //   sequence = age / lifetime * sequenceMultiplier
    //
    // Treating an explicit multiplier as frames/second made values such as 2
    // and 3 animate at a literal 2-3 fps. Keep the texture-duration clock only
    // for definitions that omit the multiplier; that is the compatibility path
    // used by duration-authored sheets such as Miku's one-second fog texture.
    const float lifetimeSequencePos = lifetimePos * animSpeed;

    if (animationMode == 1) { // Clamp/Once.
        frameTimer = lifetimeSequencePos;
        frame = std::min(lifetimeSequencePos * frames, frames - 1.0f);
        return;
    }

    if (hasExplicitSequenceMultiplier || sequenceDuration <= 0.0f) {
        frameTimer = lifetimeSequencePos;
        frame = std::fmod(lifetimeSequencePos * frames, frames);
        return;
    }

    // Definitions without an authored multiplier use the spritesheet's own
    // duration. This remains time-based: a higher render target only samples
    // the same clock more often and cannot accelerate the animation.
    frameTimer = std::fmod(age * animSpeed, sequenceDuration);
    const float cyclePos = frameTimer / sequenceDuration;
    frame = std::fmod(cyclePos * frames, frames);
}

static inline glm::vec3 particleInstanceColorNDirectForShader(const SceneParticleObject& pobj) {
    // Direct, authored particle color stays in picker space for normal sprite
    // systems (long_island EID730, chill_ocean dust baseline). Two paths arrive
    // shader-linear in WE captures: spritesheet particle textures (over_seas
    // EID1694) and promoted static children that inherit a parent's colorn
    // (long_island EID744).
    if (pobj.instanceColorNInherited || particleTextureNameLooksSpritesheet(pobj.texture0)) {
        return particleInstanceColorNForShader(pobj);
    }
    return particleInstanceColorNAuthoredForShader(pobj);
}

static inline glm::vec3 particleColorChangeForDraw(const SceneParticleObject& pobj,
                                                   float lifetimePosition) {
    const glm::vec3 authored(
        fadeValue(lifetimePosition,
                  pobj.colorChangeStartTime,
                  pobj.colorChangeEndTime,
                  pobj.colorChangeStartValue.r,
                  pobj.colorChangeEndValue.r),
        fadeValue(lifetimePosition,
                  pobj.colorChangeStartTime,
                  pobj.colorChangeEndTime,
                  pobj.colorChangeStartValue.g,
                  pobj.colorChangeEndValue.g),
        fadeValue(lifetimePosition,
                  pobj.colorChangeStartTime,
                  pobj.colorChangeEndTime,
                  pobj.colorChangeStartValue.b,
                  pobj.colorChangeEndValue.b));
    if (!pobj.hasInstanceColorNOverride) {
        // Preserve the established preset behavior: colorchange replaces a
        // colorrandom initializer, preventing alternating ribbon hues.
        return authored;
    }

    // An explicit instance `colorn` is the authored hue selection for this
    // placed particle system. Keep the colorchange curve's brightness envelope
    // while applying that selected hue last. Otherwise a reusable warm torch
    // preset (`1 .75 0 -> 1 0 0`) completely erases a placed blue tint, as in
    // feixiao, even though the scene explicitly overrides the instance color.
    const float intensity = std::max({authored.r, authored.g, authored.b, 0.0f});
    return particleInstanceColorNDirectForShader(pobj) *
           pobj.objectColor *
           std::max(0.0f, pobj.instanceBrightness) *
           intensity;
}

struct ParticleComboKey {
    bool useRopeShader = false;
    bool spritesheet = false;
    bool spritesheetBlend = false;
    bool spritesheetBlendNPOT = false;
    bool trailRenderer = false;
    bool cutout = false;
    bool alphaToCoverage = false;
    bool refract = false;
    bool lighting = false;
    bool doubleSidedLighting = false;
    bool fog = false;
    bool normalmap = false;
    bool composeFx = false;
    int tex0Format = 0;
    int tex1Format = 0;
    bool straightOutput = false;

    bool operator==(const ParticleComboKey& o) const {
        return useRopeShader == o.useRopeShader &&
               spritesheet == o.spritesheet &&
               spritesheetBlend == o.spritesheetBlend &&
               spritesheetBlendNPOT == o.spritesheetBlendNPOT &&
               trailRenderer == o.trailRenderer &&
               cutout == o.cutout &&
               alphaToCoverage == o.alphaToCoverage &&
               refract == o.refract &&
               lighting == o.lighting &&
               doubleSidedLighting == o.doubleSidedLighting &&
               fog == o.fog &&
               normalmap == o.normalmap &&
               composeFx == o.composeFx &&
               tex0Format == o.tex0Format &&
               tex1Format == o.tex1Format &&
               straightOutput == o.straightOutput;
    }
};

struct ParticleComboKeyHash {
    size_t operator()(const ParticleComboKey& k) const noexcept {
        uint64_t bits = 0;
        bits |= (uint64_t)k.useRopeShader << 0;
        bits |= (uint64_t)k.spritesheet << 1;
        bits |= (uint64_t)k.spritesheetBlend << 2;
        bits |= (uint64_t)k.spritesheetBlendNPOT << 3;
        bits |= (uint64_t)k.trailRenderer << 4;
        bits |= (uint64_t)k.cutout << 5;
        bits |= (uint64_t)k.alphaToCoverage << 6;
        bits |= (uint64_t)k.refract << 7;
        bits |= (uint64_t)k.lighting << 8;
        bits |= (uint64_t)k.doubleSidedLighting << 9;
        bits |= (uint64_t)k.fog << 10;
        bits |= (uint64_t)k.normalmap << 11;
        bits |= (uint64_t)k.composeFx << 12;
        bits |= (uint64_t)k.straightOutput << 13;
        bits |= (uint64_t)(k.tex0Format & 0xFF) << 16;
        bits |= (uint64_t)(k.tex1Format & 0xFF) << 24;
        return std::hash<uint64_t>{}(bits);
    }
};

static const std::map<std::string, int>& particleComboMapForKey(const ParticleComboKey& key) {
    // The render queue can still be draining while AppKit begins process
    // termination in profile/preview shutdown paths. Keep this tiny cache out
    // of static destruction so late render work never races a torn-down map.
    static auto* cache = new std::unordered_map<ParticleComboKey, std::map<std::string, int>, ParticleComboKeyHash>();
    if (const auto it = cache->find(key); it != cache->end()) return it->second;

    std::map<std::string, int> combos;
    auto set = [&](const char* name, int value) {
        combos.emplace(name, value);
    };
    set("THICKFORMAT", 1);
    set("GS_ENABLED", 0);
    set("SPRITESHEET", key.spritesheet ? 1 : 0);
    set("SPRITESHEETBLEND", key.spritesheetBlend ? 1 : 0);
    set("SPRITESHEETBLENDNPOT", key.spritesheetBlendNPOT ? 1 : 0);
    set("TRAILRENDERER", key.trailRenderer ? 1 : 0);
    set("TRAILSCROLLALPHA", 0);
    set("TRAILFADEALPHA", 0);
    set("TRAILFADESIZE", 0);
    set("CUTOUT", key.cutout ? 1 : 0);
    set("ALPHATOCOVERAGE", key.alphaToCoverage ? 1 : 0);
    set("REFRACT", key.refract ? 1 : 0);
    set("LIGHTING", key.lighting ? 1 : 0);
    set("DOUBLESIDEDLIGHTING", key.doubleSidedLighting ? 1 : 0);
    set("FOG", key.fog ? 1 : 0);
    set("FOG_DIST", key.fog ? 1 : 0);
    set("FOG_HEIGHT", 0);
    if (key.tex0Format > 0) set("TEX0FORMAT", key.tex0Format);
    if (key.tex1Format > 0) set("TEX1FORMAT", key.tex1Format);
    set("NORMALMAP", key.normalmap ? 1 : 0);
    // Only emit COMPOSE_FX when active, so non-compose particle shaders are
    // byte-identical to before this feature existed (no stray #define).
    if (key.composeFx) set("COMPOSE_FX", 1);
    if (key.straightOutput) set("WE_PARTICLE_STRAIGHT_OUTPUT", 1);

    auto [it, _] = cache->emplace(key, std::move(combos));
    return it->second;
}

// Vertex layout for genericropeparticle (No-GS, THICKFORMAT=1).  Each segment
// of the ribbon emits 6 vertices (2 triangles).  All 6 share the same start
// / end / CP attributes; only `uvs` varies per vertex to pick the corner.
//   a_PositionVec4   = (startPos.xyz, sizeStart)        — 16B
//   a_TexCoordVec4   = (endPos.xyz,   trailLength)      — 16B
//   a_TexCoordVec4C1 = (cp0.xyz,      trailPosition)    — 16B   // CP0 is the
//                                                                // point BEFORE startPos
//   a_TexCoordVec4C2 = (cp1.xyz,      sizeEnd)          — 16B   // CP1 is the
//                                                                // point AFTER endPos
//   a_TexCoordVec4C3 = colorEnd (rgba)                  — 16B
//   a_TexCoordC4     = uvs (xy)                         — 8B
//   a_Color          = colorStart (rgba)                — 16B
// Total: 104B = 26 floats.
struct ParticleRopeVertex {
    float startPosSize[4];   // a_PositionVec4
    float endPosTrailLen[4]; // a_TexCoordVec4
    float cp0TrailPos[4];    // a_TexCoordVec4C1
    float cp1SizeEnd[4];     // a_TexCoordVec4C2
    float colorEnd[4];       // a_TexCoordVec4C3
    float uvs[2];            // a_TexCoordC4
    float colorStart[4];     // a_Color
};
static_assert(sizeof(ParticleRopeVertex) == sizeof(float) * 26, "ParticleRopeVertex must be tightly packed");

// Number of sub-segments (CPU-expanded cubic-Bezier pieces) emitted between
// each pair of adjacent alive particles on a rope ribbon.  Matches the real
// WE `TRAILSUBDIVISION` macro fed to genericropeparticle.geom, which expands
// a single inter-particle segment into `TRAILSUBDIVISION + 1` strip quads.
// Metal has no geometry shader, so we expand on the CPU instead.
static int ropeChainSubdivCount(const SceneParticleObject& pobj) {
    return std::max(1, pobj.trailSubdivision + 1);
}

// SCENE_ROPE_SPLINE — default ON.  Set =0 to fall back to the
// `genericparticle` + TRAILRENDERER single-quad-per-segment emission
// path (pre-spline behaviour, IDA-verified math but visually subtle).
static bool ropeSplineEnabled() {
    static const bool kVal = []() {
        const char* s = ::getenv("SCENE_ROPE_SPLINE");
        if (!s) return true;
        if (s[0] == '\0') return true;
        if (::strcmp(s, "0") == 0 || ::strcmp(s, "false") == 0 || ::strcmp(s, "off") == 0) return false;
        return true;
    }();
    return kVal;
}


// ---------------------------------------------------------------------------
// Real-WE rope rendering (IDA-verified, sub_1401975D0 case 3 at 0x140197bb1):
//
// WE compiles the rope path with `genericropeparticle` + `THICKFORMAT=1`,
// `TRAILSUBDIVISION=<N>`, `ORIENTATION=<mode>` — NOT `TRAILRENDERER=1`
// (that's the spritetrail case 4).  The geometry shader connects every
// adjacent pair of ALIVE particles in the pobj (ordered by spawn age) into
// one continuous ribbon, cubic-Bezier-subdividing each inter-particle
// segment into `TRAILSUBDIVISION + 1` strip quads using Catmull-Rom-style
// tangents at 0.15 tension (see genericropeparticle.geom:44-170).
//
// We CPU-expand that subdivision here because Metal has no geometry shader.
// The natural curves in the reference vapor0 plume come from the chain of
// ~16 alive particles drifting organically — same turbulent spawn velocity
// plus sphererandom spread, drag, and controlpointattract — and being
// connected by the Bezier-smoothed ribbon, not from any coherent-cheat
// streamline synthesis.  The earlier `coherentRopeStreamlineOffset` cheat
// has been removed; per-particle `posHistory` is no longer maintained for
// rope renderers.

// ---------------------------------------------------------------------------
// 3D value noise.  Used by the per-frame `turbulence` OPERATOR apply
// (IDA case 13 in `sub_1401F62C0`).  WE dispatches noise via vtable
// qword_14043B508 (likely a SIMD Perlin / FastNoise variant); we use
// standard value noise which is visually similar — low-frequency, smoothly
// varying, zero-mean, bounded [-1, +1].
static inline float turbHash3D(int32_t xi, int32_t yi, int32_t zi) {
    // Teschner-style integer hash (fast, dependency-free).  Result in [-1, +1].
    uint32_t h = static_cast<uint32_t>(xi) * 0x8DA6B343u
               ^ static_cast<uint32_t>(yi) * 0xD8163841u
               ^ static_cast<uint32_t>(zi) * 0xCB1AB31Fu;
    h ^= h >> 13;
    h *= 0x165667B1u;
    h ^= h >> 16;
    return static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 8388608.0f) - 1.0f;
}

static inline float turbQuinticFade(float t) {
    // Ken Perlin's improved C2 smoothstep.
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

static inline float turbValueNoise3D(float x, float y, float z) {
    const float fx = std::floor(x);
    const float fy = std::floor(y);
    const float fz = std::floor(z);
    const int32_t xi = static_cast<int32_t>(fx);
    const int32_t yi = static_cast<int32_t>(fy);
    const int32_t zi = static_cast<int32_t>(fz);
    const float tx = turbQuinticFade(x - fx);
    const float ty = turbQuinticFade(y - fy);
    const float tz = turbQuinticFade(z - fz);

    const float c000 = turbHash3D(xi,     yi,     zi    );
    const float c100 = turbHash3D(xi + 1, yi,     zi    );
    const float c010 = turbHash3D(xi,     yi + 1, zi    );
    const float c110 = turbHash3D(xi + 1, yi + 1, zi    );
    const float c001 = turbHash3D(xi,     yi,     zi + 1);
    const float c101 = turbHash3D(xi + 1, yi,     zi + 1);
    const float c011 = turbHash3D(xi,     yi + 1, zi + 1);
    const float c111 = turbHash3D(xi + 1, yi + 1, zi + 1);

    const float x00 = c000 + (c100 - c000) * tx;
    const float x10 = c010 + (c110 - c010) * tx;
    const float x01 = c001 + (c101 - c001) * tx;
    const float x11 = c011 + (c111 - c011) * tx;
    const float y0 = x00 + (x10 - x00) * ty;
    const float y1 = x01 + (x11 - x01) * ty;
    return y0 + (y1 - y0) * tz;  // output in [-1, +1]
}

// Coherent streamline for rope smoke (vapor) particles.  Restored from the
// pre-codex e9b4655 implementation, which the user confirmed looked like real
// air-disturbed smoke (the later "IDA-faithful" rewrites that replaced it both
// straightened the column and only swayed).  Instead of integrating each
// particle independently, every rope particle is snapped onto ONE shared,
// age-parameterized ribbon, so the column reads as a single smooth plume that
// morphs in place.  Three independent noise layers:
//   1. baseDrift — slow, whole-column lateral sway (a gust of wind).
//   2. pathNoise — 2 octaves of value noise on (age, wallTime): the `age` axis
//      gives irregular bend shape along the ribbon, `wallTime` morphs it in
//      place over seconds (not a periodic sine).
//   3. ampMod — slow amplitude gusting between a moderate and a strong bend.
//      Floored above zero so the column is never globally flat (a global
//      ampMod of 0 used to flatten the whole plume at once = "went straight").
// Returns the position offset from the particle's spawn point: lateral X from
// the noise layers, vertical Y = age*speed (steady rise).
static glm::vec3 coherentRopeStreamlineOffset(float age, float timeWarp, float speed) {
    const float streamlineAmplitude = 45.0f;

    const float baseDriftRaw = turbValueNoise3D(0.0f, timeWarp * 0.25f, 13.9f);
    const float baseDriftX = 30.0f * baseDriftRaw;

    // One clean low-frequency bend (the lazy-S of real smoke), with only a
    // whisper of higher-octave wobble.  Heavier high-octave content made the
    // ribbon look kinked/busy vs the original's single smooth S.
    const float n1 = turbValueNoise3D(age * 0.42f, timeWarp * 0.55f, 0.0f);
    const float n2 = turbValueNoise3D(age * 1.00f, timeWarp * 0.85f + 7.3f, 1.7f);
    const float pathNoise = n1 + 0.12f * n2;

    // Amplitude gusts, but keep a floor so the column ALWAYS shows some bend.
    // The original biased ampMod to hit 0 ("sometimes near-straight"), but that
    // flattens the WHOLE column at once (ampMod is global, shared by every
    // particle) and reads as "the smoke went straight" at calm moments.
    const float ampRaw = turbValueNoise3D(timeWarp * 0.40f, 0.0f, 37.3f);
    const float ampMod = 0.65f + 0.45f * ampRaw;         // [0.20, 1.10] — never flat

    const float streamX = baseDriftX + streamlineAmplitude * pathNoise * ampMod;
    return glm::vec3(streamX, age * speed, 0.0f);
}

struct ParticleDrawUniforms {
    vector_float2 spritesheetSize; // (cols, rows)
    float textureFormat; // 0: none, 8: RG88, 9: R8
    float overbright;
    vector_float2 textureSize; // (w, h)
    float cutoutEnabled;
    float cutoutStart;
    float cutoutEnd;
    float cutoutOpacity;
    vector_float2 spritesheetFrameSize; // normalized
    float spritesheetFrames;
    float spritesheetBlendEnabled;
    float spritesheetBlendNPOT;
    float trailEnabled;
    float alphaToCoverage;
    
    // NEW: Advanced features
    float normalmapEnabled;
    float normalmapFormat;
    float refractEnabled;
    float refractStrength;
    float lightingEnabled;
    float doubleSidedLighting;
    vector_float3 lightAmbientColor;
    vector_float3 lightSkylightColor;
    vector_float3 lightSunColor;
    vector_float3 lightSunDir;
    vector_float2 screenSize;
    float fogEnabled;
    float fogStartDistance;
    float fogEndDistance;
    vector_float3 fogColor;

    // Compose-layer parent effects (targeted): additive tint + opacity mask.
    // Must stay in sync with the MSL ParticleDrawUniforms in MetalShaderLibrary.mm.
    vector_float4 composeTint;  // rgb = tintColor*tintAlpha, w = tintEnabled (1/0)
    vector_float4 composeMaskP; // x = maskEnabled, y = maskAlpha, z = premulFlag, w = 0
};

// Shared state across particle objects within a single frame.
struct ParticleRenderState {
    id<MTLRenderCommandEncoder> particleEnc = nil;
    bool particleEncOwnsTrackedSceneEncoder = false;
    bool particleEncOwnsStandaloneEncoder = false;
    SceneRenderer::EncoderBindings particleBindings;
    id<MTLRenderPipelineState> lastParticlePso = nil;
    id<MTLBuffer> lastParticleInstanceBuffer = nil;
    uint32_t lastParticleVertexBufferIndex = UINT32_MAX;
    bool lastParticleUniformValid = false;
    ParticleDrawUniforms lastParticleUniform{};
    glm::vec2 resolution{0.0f};
    bool dbgParticles = false;
    bool forceBurst = false;
    bool doParticleLogThisFrame = false;
    bool particleEncoderReactiveMrt = false;
};

static id<MTLTexture> makeTemporalParticleReactiveMask(
    id<MTLDevice> device,
    NSUInteger width,
    NSUInteger height,
    NSString* label) {
    if (!device || width == 0 || height == 0) return nil;
    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:
                                  MTLPixelFormatR8Unorm
                                                      width:width
                                                     height:height
                                                  mipmapped:NO];
    descriptor.storageMode = MTLStorageModePrivate;
    descriptor.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    texture.label = label;
    return texture;
}

static id<MTLRenderPipelineState> makeTemporalParticleReactiveUnionPipeline(
    id<MTLDevice> device) {
    if (!device) return nil;
    static NSString* const source = @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct ParticleReactiveUnionVertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex ParticleReactiveUnionVertexOut particle_reactive_union_vs(
    uint vertexId [[vertex_id]]) {
    const float2 positions[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0),
    };
    ParticleReactiveUnionVertexOut out;
    const float2 p = positions[vertexId];
    out.position = float4(p, 0.0, 1.0);
    out.uv = float2((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

fragment float4 particle_reactive_union_fs(
    ParticleReactiveUnionVertexOut in [[stage_in]],
    texture2d<float, access::sample> currentMask [[texture(0)]],
    texture2d<float, access::sample> previousMask [[texture(1)]],
    constant uint2& validity [[buffer(0)]]) {
    constexpr sampler nearestSampler(coord::normalized,
                                     address::clamp_to_edge,
                                     filter::nearest);
    const float current = validity.x != 0
        ? currentMask.sample(nearestSampler, in.uv).r
        : 0.0;
    const float previous = validity.y != 0
        ? previousMask.sample(nearestSampler, in.uv).r
        : 0.0;
    return float4(max(current, previous), 0.0, 0.0, 1.0);
}
)MSL";

    NSError* libraryError = nil;
    id<MTLLibrary> library =
        [device newLibraryWithSource:source options:nil error:&libraryError];
    if (!library) {
        sLog.exception("[TemporalParticleReactive] library compile failed: ",
                       libraryError
                           ? [[libraryError localizedDescription] UTF8String]
                           : "unknown");
        return nil;
    }

    MTLRenderPipelineDescriptor* descriptor =
        [[MTLRenderPipelineDescriptor alloc] init];
    descriptor.label = @"temporal_particle_reactive_union";
    descriptor.vertexFunction =
        [library newFunctionWithName:@"particle_reactive_union_vs"];
    descriptor.fragmentFunction =
        [library newFunctionWithName:@"particle_reactive_union_fs"];
    MTLRenderPipelineColorAttachmentDescriptor* color =
        descriptor.colorAttachments[0];
    color.pixelFormat = MTLPixelFormatR8Unorm;
    color.writeMask = MTLColorWriteMaskRed;
    // Preserve any shader-domain reactive guidance already present in the
    // central target while adding current/previous particle footprints.
    color.blendingEnabled = YES;
    color.rgbBlendOperation = MTLBlendOperationMax;
    color.alphaBlendOperation = MTLBlendOperationMax;
    color.sourceRGBBlendFactor = MTLBlendFactorOne;
    color.destinationRGBBlendFactor = MTLBlendFactorOne;
    color.sourceAlphaBlendFactor = MTLBlendFactorOne;
    color.destinationAlphaBlendFactor = MTLBlendFactorOne;

    NSError* pipelineError = nil;
    id<MTLRenderPipelineState> pipeline =
        [device newRenderPipelineStateWithDescriptor:descriptor
                                               error:&pipelineError];
    if (!pipeline) {
        sLog.exception("[TemporalParticleReactive] pipeline compile failed: ",
                       pipelineError
                           ? [[pipelineError localizedDescription] UTF8String]
                           : "unknown");
    }
    return pipeline;
}

// Opaque state for SceneRenderer::interleavedParticles{Begin,FlushUpTo,End}.
// Holds the persistent ParticleRenderState + a sorted lookup of particles
// keyed by sceneIndex.
struct SceneRenderer::InterleavedParticleState {
    ParticleRenderState prs;
    // Key is (sceneIndex, pobj.id) so multiple pobjs at the same sceneIndex
    // don't collide and drop later-inserted entries on std::map::emplace.
    // Previously this was just `sceneIndex` → if a synthetic promoted
    // child's sceneIndex happened to equal a top-level pobj's sceneIndex
    // (can occur when child promotion generates indices via
    // `parent_scene * 1000 + N + 1` that overlap sibling top-level
    // indices), `emplace` silently dropped the second pobj and it never
    // rendered.  Ordering by (sceneIndex, id) preserves the original
    // between-objects ordering and falls back to insertion id for stable
    // intra-index order.
    std::map<std::pair<int, int>, const SceneParticleObject*> byIndex;
};

void SceneRenderer::InterleavedParticleStateDeleter::operator()(InterleavedParticleState* p) const {
    delete p;
}

void SceneRenderer::beginTemporalParticleReactiveFrame(
    RenderFrameContext& ctx) {
    auto& observation = m_lastFrameTemporalParticleReactiveObservation;
    auto& motionObservation =
        m_lastFrameTemporalParticleMotionObservation;
    observation = {};
    motionObservation = {};
    m_particleReactiveLastCurrentIndex = -1;
    m_particleReactiveLastPreviousIndex = -1;
    if (ctx.temporalParticleReactiveIds.empty()) {
        // A disabled or temporarily inadmissible provider must not leave a
        // footprint that can be mistaken for the immediately previous real
        // frame when the feature becomes admissible again.
        m_particleReactivePreviousIndex = -1;
        m_particleReactivePreviousHasCoverage = false;
        return;
    }

    observation.requested = true;
    observation.candidateSystems = static_cast<std::uint32_t>(std::min<size_t>(
        ctx.temporalParticleReactiveIds.size(),
        std::numeric_limits<std::uint32_t>::max()));
    ctx.temporalParticleMotionRequested =
        envFlag("SCENE_FI_PARTICLE_MOTION", false);
    motionObservation.requested =
        ctx.temporalParticleMotionRequested;
    motionObservation.candidateSystems = observation.candidateSystems;

    id<MTLTexture> centralMask = ctx.temporalReactiveMaskTexture;
    id<MTLTexture> motion = ctx.temporalMotionTexture;
    id<MTLTexture> color = ctx.full;
    const bool compatible =
        centralMask && motion && color && m_we &&
        centralMask.pixelFormat == MTLPixelFormatR8Unorm &&
        motion.pixelFormat == MTLPixelFormatRG16Float &&
        centralMask.sampleCount == 1 && motion.sampleCount == 1 &&
        color.sampleCount == 1 &&
        centralMask.width == color.width &&
        centralMask.height == color.height &&
        motion.width == color.width && motion.height == color.height &&
        (centralMask.usage & MTLTextureUsageRenderTarget) != 0 &&
        (motion.usage & MTLTextureUsageRenderTarget) != 0;
    if (!compatible) {
        m_particleReactivePreviousIndex = -1;
        m_particleReactivePreviousHasCoverage = false;
        return;
    }

    const auto textureMatches = [&](id<MTLTexture> texture) {
        return texture && texture.width == centralMask.width &&
               texture.height == centralMask.height &&
               texture.pixelFormat == MTLPixelFormatR8Unorm &&
               texture.sampleCount == 1;
    };
    if (!textureMatches(m_particleReactiveMasks[0]) ||
        !textureMatches(m_particleReactiveMasks[1])) {
        m_particleReactiveMasks[0] = makeTemporalParticleReactiveMask(
            m_device,
            centralMask.width,
            centralMask.height,
            @"temporal_particle_reactive_0");
        m_particleReactiveMasks[1] = makeTemporalParticleReactiveMask(
            m_device,
            centralMask.width,
            centralMask.height,
            @"temporal_particle_reactive_1");
        m_particleReactivePreviousIndex = -1;
        m_particleReactivePreviousHasCoverage = false;
    }
    if (!m_particleReactiveMasks[0] || !m_particleReactiveMasks[1]) {
        m_particleReactiveMasks = {nil, nil};
        m_particleReactivePreviousIndex = -1;
        m_particleReactivePreviousHasCoverage = false;
        return;
    }
    if (!m_particleReactiveUnionPipeline) {
        m_particleReactiveUnionPipeline =
            makeTemporalParticleReactiveUnionPipeline(m_device);
    }
    if (!m_particleReactiveUnionPipeline) {
        m_particleReactivePreviousIndex = -1;
        m_particleReactivePreviousHasCoverage = false;
        return;
    }

    const int currentIndex =
        m_particleReactivePreviousIndex == 0 ? 1 : 0;
    id<MTLTexture> currentMask = m_particleReactiveMasks[currentIndex];
    ctx.temporalParticleReactiveCurrentMask = currentMask;
    ctx.temporalParticleReactiveResourcesReady = true;
    observation.resourcesReady = true;
    ctx.temporalParticleMotionResourcesReady =
        ctx.temporalParticleMotionRequested && m_we != nullptr;
    motionObservation.resourcesReady =
        ctx.temporalParticleMotionResourcesReady;

    // Only visible systems must reach the draw dispatcher this frame. An
    // invisible transition is represented by an empty current mask plus the
    // retained previous mask, which is precisely the one-frame death footprint
    // required by Temporal history rejection.
    if (ctx.scene && ctx.transformResolver) {
        for (const auto& particle : ctx.scene->particles) {
            if (!std::binary_search(ctx.temporalParticleReactiveIds.begin(),
                                    ctx.temporalParticleReactiveIds.end(),
                                    particle.id)) {
                continue;
            }
            if (ctx.transformResolver->resolveParticleVisible(particle)) {
                ctx.temporalParticleReactiveVisibleIds.insert(particle.id);
            }
        }
    }

    if (ctx.temporalParticleMotionRequested) {
        // A system that disappeared since the immediately previous real
        // render contributes death residuals. Drop its sparse state now so a
        // later visibility transition cannot reuse stale identities.
        for (const int id : ctx.temporalParticleReactiveIds) {
            if (ctx.temporalParticleReactiveVisibleIds.count(id) != 0) {
                continue;
            }
            auto state = m_particleSystems.find(id);
            if (state == m_particleSystems.end()) continue;
            auto& sys = state->second;
            if (sys.temporalMotionSnapshotFrame != UINT64_MAX &&
                sys.temporalMotionSnapshotFrame + 1u == ctx.frameIndex) {
                ctx.temporalParticleMotionDeathQuads +=
                    sys.previousTemporalMotionSnapshots.size();
            }
            sys.previousTemporalMotionSnapshots.clear();
            sys.currentTemporalMotionSnapshots.clear();
            sys.temporalMotionPreviousMvpValid = false;
            sys.temporalMotionSnapshotFrame = UINT64_MAX;
        }
    }
}

void SceneRenderer::finalizeTemporalParticleReactiveFrame(
    RenderFrameContext& ctx) {
    auto& observation = m_lastFrameTemporalParticleReactiveObservation;
    if (!observation.requested) return;

    observation.resourcesReady =
        ctx.temporalParticleReactiveResourcesReady;
    observation.visibleSystems = static_cast<std::uint32_t>(std::min<size_t>(
        ctx.temporalParticleReactiveVisibleIds.size(),
        std::numeric_limits<std::uint32_t>::max()));
    std::uint32_t visitedVisible = 0;
    for (const int id : ctx.temporalParticleReactiveVisibleIds) {
        if (ctx.temporalParticleReactiveVisitedIds.count(id) != 0) {
            ++visitedVisible;
        }
    }
    observation.visitedVisibleSystems = visitedVisible;
    observation.encodedSystems = static_cast<std::uint32_t>(std::min<size_t>(
        ctx.temporalParticleReactiveEncodedIds.size(),
        std::numeric_limits<std::uint32_t>::max()));
    observation.noDrawSystems = static_cast<std::uint32_t>(std::min<size_t>(
        ctx.temporalParticleReactiveNoDrawIds.size(),
        std::numeric_limits<std::uint32_t>::max()));
    observation.shaderUnsupported =
        ctx.temporalParticleReactiveShaderUnsupported;

    const bool routingComplete =
        visitedVisible == observation.visibleSystems;

    if (ctx.temporalParticleMotionRequested) {
        // Visible systems can legitimately return before allocating/drawing
        // (paused-before-first-play, zero effective count, delayed source).
        // If they owned sparse quads in the immediately previous real frame,
        // account for those deaths and invalidate the state here.
        for (const int id : ctx.temporalParticleReactiveNoDrawIds) {
            auto state = m_particleSystems.find(id);
            if (state == m_particleSystems.end()) continue;
            auto& sys = state->second;
            if (sys.temporalMotionSnapshotFrame != UINT64_MAX &&
                sys.temporalMotionSnapshotFrame + 1u == ctx.frameIndex) {
                ctx.temporalParticleMotionDeathQuads +=
                    sys.previousTemporalMotionSnapshots.size();
                sys.previousTemporalMotionSnapshots.clear();
                sys.currentTemporalMotionSnapshots.clear();
                sys.temporalMotionPreviousMvpValid = false;
                sys.temporalMotionSnapshotFrame = UINT64_MAX;
            }
        }
    }

    auto& motionObservation =
        m_lastFrameTemporalParticleMotionObservation;
    motionObservation.requested =
        ctx.temporalParticleMotionRequested;
    motionObservation.resourcesReady =
        ctx.temporalParticleMotionResourcesReady;
    motionObservation.candidateSystems = observation.candidateSystems;
    motionObservation.visibleSystems = observation.visibleSystems;
    motionObservation.visitedVisibleSystems =
        observation.visitedVisibleSystems;
    motionObservation.encodedSystems =
        static_cast<std::uint32_t>(std::min<size_t>(
            ctx.temporalParticleMotionEncodedIds.size(),
            std::numeric_limits<std::uint32_t>::max()));
    motionObservation.noDrawSystems = observation.noDrawSystems;
    motionObservation.currentQuads =
        ctx.temporalParticleMotionCurrentQuads;
    motionObservation.exactQuads =
        ctx.temporalParticleMotionExactQuads;
    motionObservation.fallbackQuads =
        ctx.temporalParticleMotionFallbackQuads;
    motionObservation.deathQuads =
        ctx.temporalParticleMotionDeathQuads;
    motionObservation.uploadedVertexBytes =
        ctx.temporalParticleMotionUploadedVertexBytes;
    if (ctx.temporalParticleMotionRequested) {
        for (const int id : ctx.temporalParticleReactiveIds) {
            const auto state = m_particleSystems.find(id);
            if (state == m_particleSystems.end()) continue;
            const auto& sys = state->second;
            if (sys.temporalMotionBuffer) {
                motionObservation.residentVertexBufferBytes +=
                    static_cast<std::uint64_t>(
                        sys.temporalMotionBuffer.length);
            }
            motionObservation.retainedSnapshotEntries +=
                static_cast<std::uint64_t>(
                    sys.previousTemporalMotionSnapshots.size());
        }
    }
    motionObservation.shaderUnsupported =
        ctx.temporalParticleMotionShaderUnsupported;

    bool motionRoutingComplete = true;
    if (ctx.temporalParticleMotionRequested) {
        for (const int id : ctx.temporalParticleReactiveVisitedIds) {
            const bool encoded =
                ctx.temporalParticleMotionEncodedIds.count(id) != 0;
            const bool noDraw =
                ctx.temporalParticleReactiveNoDrawIds.count(id) != 0;
            if (!encoded && !noDraw) {
                motionRoutingComplete = false;
                break;
            }
        }
    }
    motionObservation.complete =
        motionObservation.requested &&
        motionObservation.resourcesReady && routingComplete &&
        motionRoutingComplete && !motionObservation.shaderUnsupported;

    observation.complete = observation.resourcesReady && routingComplete &&
                           !observation.shaderUnsupported;
    if (!observation.complete) {
        // Do not carry an incomplete footprint into a later otherwise-valid
        // frame. MetalRenderer will perform the conservative full reset for
        // this interval and the next successful frame starts a fresh seed.
        m_particleReactivePreviousIndex = -1;
        m_particleReactivePreviousHasCoverage = false;
    } else {
        int currentIndex = -1;
        if (ctx.temporalParticleReactiveCurrentMask ==
            m_particleReactiveMasks[0]) {
            currentIndex = 0;
        } else if (ctx.temporalParticleReactiveCurrentMask ==
                   m_particleReactiveMasks[1]) {
            currentIndex = 1;
        }
        id<MTLTexture> centralMask = ctx.temporalReactiveMaskTexture;
        if (currentIndex < 0 || !centralMask ||
            !m_particleReactiveUnionPipeline) {
            observation.complete = false;
            m_particleReactivePreviousIndex = -1;
            m_particleReactivePreviousHasCoverage = false;
        } else {
            const bool currentHasCoverage =
                !ctx.temporalParticleReactiveEncodedIds.empty();
            const bool previousHasCoverage =
                m_particleReactivePreviousIndex >= 0 &&
                m_particleReactivePreviousHasCoverage;
            m_particleReactiveLastCurrentIndex =
                currentHasCoverage ? currentIndex : -1;
            m_particleReactiveLastPreviousIndex =
                previousHasCoverage
                    ? m_particleReactivePreviousIndex
                    : -1;

            // A quiescent interval has no local footprint to contribute. The
            // host already cleared the central reactive target, so avoid both
            // a standalone clear and a fullscreen union pass.
            if (!currentHasCoverage && !previousHasCoverage) {
                m_particleReactivePreviousIndex = currentIndex;
                m_particleReactivePreviousHasCoverage = false;
            } else {
                endSceneEncoderCtx(ctx,
                                   EncoderBreakReason::SubsystemBoundary);
                id<MTLTexture> previousMask = previousHasCoverage
                    ? m_particleReactiveMasks[
                          m_particleReactivePreviousIndex]
                    : ctx.temporalParticleReactiveCurrentMask;
                id<MTLTexture> currentMask = currentHasCoverage
                    ? ctx.temporalParticleReactiveCurrentMask
                    : previousMask;
                MTLRenderPassDescriptor* unionPass =
                    [MTLRenderPassDescriptor renderPassDescriptor];
                unionPass.colorAttachments[0].texture = centralMask;
                unionPass.colorAttachments[0].loadAction = MTLLoadActionLoad;
                unionPass.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> unionEncoder =
                    [ctx.cmd renderCommandEncoderWithDescriptor:unionPass];
                if (!unionEncoder) {
                    observation.complete = false;
                    m_particleReactivePreviousIndex = -1;
                    m_particleReactivePreviousHasCoverage = false;
                    m_particleReactiveLastCurrentIndex = -1;
                    m_particleReactiveLastPreviousIndex = -1;
                } else {
                    unionEncoder.label = @"temporal_particle_reactive_union";
                    ctx.frameStats.renderEncoders++;
                    ctx.frameStats.otherEncoders++;
                    ctx.encoderBoundaryStats.noteStandaloneOpen(
                        StandaloneEncoderSource::Particle);
                    ctx.encoderBoundaryStats.noteLegacyStandalone(
                        StandaloneEncoderSource::Particle);
                    [unionEncoder setRenderPipelineState:
                                      m_particleReactiveUnionPipeline];
                    [unionEncoder setFragmentTexture:currentMask atIndex:0];
                    [unionEncoder setFragmentTexture:previousMask atIndex:1];
                    const std::uint32_t validity[2] = {
                        currentHasCoverage ? 1u : 0u,
                        previousHasCoverage ? 1u : 0u,
                    };
                    [unionEncoder setFragmentBytes:validity
                                            length:sizeof(validity)
                                           atIndex:0];
                    [unionEncoder drawPrimitives:MTLPrimitiveTypeTriangle
                                      vertexStart:0
                                      vertexCount:3];
                    [unionEncoder endEncoding];
                    ctx.encoderBoundaryStats.noteStandaloneClose(
                        StandaloneEncoderSource::Particle);
                    m_particleReactivePreviousIndex = currentIndex;
                    m_particleReactivePreviousHasCoverage =
                        currentHasCoverage;
                }
            }
        }
    }

    if (envFlag("SCENE_TEMPORAL_PARTICLE_REACTIVE_TRACE", false)) {
        sLog.out("[TemporalParticleReactive] frame=", ctx.frameIndex,
                 " requested=", observation.requested ? 1 : 0,
                 " resources=", observation.resourcesReady ? 1 : 0,
                 " complete=", observation.complete ? 1 : 0,
                 " candidates=", observation.candidateSystems,
                 " visible=", observation.visibleSystems,
                 " visitedVisible=", observation.visitedVisibleSystems,
                 " encoded=", observation.encodedSystems,
                 " noDraw=", observation.noDrawSystems,
                 " shaderUnsupported=",
                 observation.shaderUnsupported ? 1 : 0,
                 " previousIndex=", m_particleReactivePreviousIndex,
                 " previousCoverage=",
                 m_particleReactivePreviousHasCoverage ? 1 : 0);
    }
    if (envFlag("SCENE_FI_PARTICLE_MOTION_TRACE", false)) {
        sLog.out("[TemporalParticleMotion] frame=", ctx.frameIndex,
                 " requested=", motionObservation.requested ? 1 : 0,
                 " resources=", motionObservation.resourcesReady ? 1 : 0,
                 " complete=", motionObservation.complete ? 1 : 0,
                 " candidates=", motionObservation.candidateSystems,
                 " visible=", motionObservation.visibleSystems,
                 " visitedVisible=",
                 motionObservation.visitedVisibleSystems,
                 " encoded=", motionObservation.encodedSystems,
                 " noDraw=", motionObservation.noDrawSystems,
                 " currentQuads=", motionObservation.currentQuads,
                 " exactQuads=", motionObservation.exactQuads,
                 " fallbackQuads=", motionObservation.fallbackQuads,
                 " deathQuads=", motionObservation.deathQuads,
                 " uploadedVertexBytes=",
                 motionObservation.uploadedVertexBytes,
                 " residentVertexBufferBytes=",
                 motionObservation.residentVertexBufferBytes,
                 " retainedSnapshotEntries=",
                 motionObservation.retainedSnapshotEntries,
                 " fallbackFraction=",
                 motionObservation.fallbackFraction(),
                 " representable=",
                 motionObservation.representable() ? 1 : 0,
                 " shaderUnsupported=",
                 motionObservation.shaderUnsupported ? 1 : 0);
    }
}

SceneRenderer::InterleavedParticleStatePtr
SceneRenderer::interleavedParticlesBegin(RenderFrameContext& ctx) {
    InterleavedParticleStatePtr state(new InterleavedParticleState(), InterleavedParticleStateDeleter{});
    state->prs.resolution = glm::vec2((float)ctx.full.width, (float)ctx.full.height);
    state->prs.dbgParticles = particleDebugEnabled();
    state->prs.forceBurst = particleForceBurstEnabled();
    // Honor SCENE_PARTICLE_DEBUG_FORCE so the interleaved-render path also
    // emits per-frame [Particle] logs (the regular orchestrator throttles
    // these to once per wall-clock-second, which makes per-frame headless
    // diagnostics impossible).
    static const bool kForceDbg = []() {
        const char* s = ::getenv("SCENE_PARTICLE_DEBUG_FORCE");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    state->prs.doParticleLogThisFrame = kForceDbg && state->prs.dbgParticles;
    for (const auto& pobj : ctx.scene->particles) {
        const bool routedToLateOverlay = std::binary_search(
            ctx.lateParticleOverlayIds.begin(),
            ctx.lateParticleOverlayIds.end(),
            pobj.id);
        if (routedToLateOverlay != ctx.lateParticleOverlayPass) continue;
        const bool visible = ctx.transformResolver
                                 ? ctx.transformResolver->resolveParticleVisible(pobj)
                                 : boolFromSetting(pobj.visible).value_or(true);
        if (!visible) continue;
        state->byIndex.emplace(std::make_pair(pobj.sceneIndex, pobj.id), &pobj);
    }
    return state;
}

void SceneRenderer::interleavedParticlesFlushUpTo(RenderFrameContext& ctx,
                                                    InterleavedParticleState& state,
                                                    int maxSceneIndex) {
    while (!state.byIndex.empty() && state.byIndex.begin()->first.first <= maxSceneIndex) {
        const auto* pobj = state.byIndex.begin()->second;
        state.byIndex.erase(state.byIndex.begin());
        renderSingleParticleObject(ctx, *pobj, state.prs);
    }
}

void SceneRenderer::interleavedParticlesEnd(RenderFrameContext& ctx,
                                             InterleavedParticleState& state) {
    if (state.prs.particleEnc) {
        const bool ownedTracked =
            state.prs.particleEncOwnsTrackedSceneEncoder;
        const bool ownedStandalone =
            state.prs.particleEncOwnsStandaloneEncoder;
        [state.prs.particleEnc endEncoding];
        if (ownedTracked) {
            ctx.encoderBoundaryStats.noteClose(
                TrackedEncoderKind::Scene,
                EncoderBreakReason::SubsystemBoundary);
        } else if (ownedStandalone) {
            ctx.encoderBoundaryStats.noteStandaloneClose(
                StandaloneEncoderSource::Particle);
        }
        state.prs.particleEnc = nil;
        state.prs.particleEncOwnsTrackedSceneEncoder = false;
        state.prs.particleEncOwnsStandaloneEncoder = false;
        state.prs.particleEncoderReactiveMrt = false;
        state.prs.particleBindings.reset();
    }
}

// ---------------------------------------------------------------------------
// renderSingleParticleObject – processes one particle system per frame.
// ---------------------------------------------------------------------------
void SceneRenderer::renderSingleParticleObject(
        RenderFrameContext& ctx,
        const SceneParticleObject& pobj,
        ParticleRenderState& prs) {
    // -- Alias context members --
    auto& scene = *ctx.scene;
    auto& assets = *ctx.assets;
    auto& cmd = ctx.cmd;
    const float timeSeconds = ctx.timeSeconds;
    auto& frameStats = ctx.frameStats;
    auto& full = ctx.full;
    auto& fullKnownEmpty = ctx.fullKnownEmpty;
    const auto& orthoSafe = ctx.orthoSafe;
    const auto& orthoSize = ctx.orthoSize;
    const auto& nearZ = ctx.nearZ;
    const auto& farZ = ctx.farZ;
    auto& sceneEnc = ctx.sceneEnc;
    auto& sceneEncDst = ctx.sceneEncDst;
    auto& sceneBindings = ctx.sceneBindings;
    const float dtSeconds = ctx.dtSeconds;
    const int particleSystemId = pobj.id;
    const bool particleReactiveRequestedForObject =
        ctx.temporalParticleReactiveResourcesReady &&
        std::binary_search(ctx.temporalParticleReactiveIds.begin(),
                           ctx.temporalParticleReactiveIds.end(),
                           particleSystemId);
    const bool particleMotionRequestedForObject =
        particleReactiveRequestedForObject &&
        ctx.temporalParticleMotionRequested &&
        ctx.temporalParticleMotionResourcesReady;
    if (particleReactiveRequestedForObject) {
        ctx.temporalParticleReactiveVisitedIds.insert(particleSystemId);
        // Remains in this set for all legitimate empty/no-fragment paths and
        // is removed only after a reactive-capable draw is encoded.
        ctx.temporalParticleReactiveNoDrawIds.insert(particleSystemId);
        if (!m_we) {
            ctx.temporalParticleReactiveShaderUnsupported = true;
        }
    }

    // DEBUG: SCENE_ONLY_PARTICLE_NAME — render only particle objects whose
    // name contains substr.  SCENE_SKIP_PARTICLE_NAME — skip those.
    static const std::string kOnlyParticleName = []() {
        const char* s = ::getenv("SCENE_ONLY_PARTICLE_NAME");
        return std::string(s ? s : "");
    }();
    static const std::string kSkipParticleName = []() {
        const char* s = ::getenv("SCENE_SKIP_PARTICLE_NAME");
        return std::string(s ? s : "");
    }();
    if (!kOnlyParticleName.empty() && pobj.name.find(kOnlyParticleName) == std::string::npos) return;
    if (!kSkipParticleName.empty() && pobj.name.find(kSkipParticleName) != std::string::npos) return;

    static const std::string kDumpParticleRtFilter = []() {
        const char* s = ::getenv("SCENE_DUMP_PARTICLE_RT");
        return std::string(s ? s : "");
    }();
    const bool dumpParticleRt = [&]() {
        if (const auto frame = envInt("SCENE_DUMP_PARTICLE_RT_FRAME")) {
            if (*frame < 0 || ctx.frameIndex != (uint64_t)*frame) return false;
        }
        if (kDumpParticleRtFilter.empty()) return false;
        if (kDumpParticleRtFilter == "1" || kDumpParticleRtFilter == "all" ||
            kDumpParticleRtFilter == "*") {
            return true;
        }
        if (kDumpParticleRtFilter == std::to_string(pobj.id)) return true;
        return pobj.name.find(kDumpParticleRtFilter) != std::string::npos;
    }();
    int dumpParticleRtIndex = 0;

    static const bool kBoxRandomMinMaxProbe =
        envFlag("SCENE_BOXRANDOM_MIN_MAX", false);
    static const bool kEmitterVelocityNoDirMult =
        envFlag("SCENE_PARTICLE_EMITTER_VEL_NO_DIR_MULT", false);
    static const bool kColorRandomSingleT =
        envFlag("SCENE_COLORRANDOM_SINGLE_T", false);
    static const bool kTurbulentWeRandomOrder =
        envFlag("SCENE_TURBULENT_WE_RANDOM_ORDER", true);
    static const std::optional<bool> kTurbulentIdaVectorOverride = []() -> std::optional<bool> {
        const char* raw = std::getenv("SCENE_TURBULENT_IDA_VECTOR");
        if (!raw || !raw[0]) return std::nullopt;
        return raw[0] != '0';
    }();
    static const bool kTurbulentLifetimeNormalize =
        envFlag("SCENE_TURBULENT_LIFETIME_NORMALIZE", true);
    static const bool kParticleWePreinitRandom =
        envFlag("SCENE_PARTICLE_WE_PREINIT_RANDOM", true);
    static const bool kOscillateUseRandomScalar =
        envFlag("SCENE_PARTICLE_OSCILLATE_USE_RANDOM_SCALAR", true);
    static const bool kSrcAlphaAdditiveParticles =
        envFlag("SCENE_WE_PARTICLE_SRCALPHA_ADDITIVE", false);
    static const bool kParticleAnalyticMotion =
        envFlag("SCENE_PARTICLE_ANALYTIC_MOTION", false);
    static const int kParticleAnalyticMinCount =
        std::max(1, envInt("SCENE_PARTICLE_ANALYTIC_MIN_COUNT").value_or(64));
    static const bool kParticleMotionDebug =
        envFlag("SCENE_PARTICLE_MOTION_DEBUG", false);

    // -- Alias particle render state (zero-diff body) --
    auto& particleEnc = prs.particleEnc;
    auto& particleEncOwnsTrackedSceneEncoder =
        prs.particleEncOwnsTrackedSceneEncoder;
    auto& particleEncOwnsStandaloneEncoder =
        prs.particleEncOwnsStandaloneEncoder;
    auto& particleBindings = prs.particleBindings;
    auto& lastParticlePso = prs.lastParticlePso;
    auto& lastParticleInstanceBuffer = prs.lastParticleInstanceBuffer;
    auto& lastParticleVertexBufferIndex = prs.lastParticleVertexBufferIndex;
    auto& lastParticleUniformValid = prs.lastParticleUniformValid;
    auto& lastParticleUniform = prs.lastParticleUniform;
    auto& particleEncoderReactiveMrt =
        prs.particleEncoderReactiveMrt;
    const auto& resolution = prs.resolution;
    const bool dbgParticles = prs.dbgParticles;
    const bool forceBurst = prs.forceBurst;
    const bool doParticleLogThisFrame = prs.doParticleLogThisFrame;

    // -- Wrap utility methods as lambdas for code compatibility --
    auto endSceneEncoder = [&]() {
        endSceneEncoderCtx(ctx, EncoderBreakReason::SubsystemBoundary);
    };
    auto invalidateFullPingPongSync = [&]() { invalidateFullPingPongSyncCtx(ctx); };
    const bool isVisible = ctx.transformResolver
        ? ctx.transformResolver->resolveParticleVisible(pobj)
        : boolFromSetting(pobj.visible).value_or(true);
    if (!isVisible) return;
    // A scripted pause before first playback must not allocate or prewarm a
    // particle system. Once a system exists, keep drawing its current state
    // with a zero simulation delta so pause() freezes instead of hiding it.
    if (!pobj.playing && m_particleSystems.find(pobj.id) == m_particleSystems.end()) return;
    const float countMul = std::max(0.0f, pobj.instanceCount);
    const uint32_t effectiveMaxCount = (pobj.maxCount == 0 || countMul == 0.0f)
                                          ? 0u
                                          : (uint32_t)std::max(1.0f, std::round((float)pobj.maxCount * countMul));
    if (effectiveMaxCount == 0) return;
    const float startTime = std::max(0.0f, pobj.startTime);
    // WE's particle `starttime` is stored on the particle/renderer data, but the
    // legacy CParticle path does not use it as a scene-time hard delay. Treating
    // authored values like 30/200 as seconds suppresses Lucy's starfield even
    // though the RDC has those particles live at ~7.4s. Keep the old behavior as
    // an explicit diagnostic switch for scenes that need A/B isolation.
    bool delayStartTime = false;
    if (envFlag("SCENE_PARTICLE_STARTTIME_DELAY", false)) delayStartTime = !pobj.ignoreStartTimeDelay;
    if (envFlag("SCENE_PARTICLE_IGNORE_STARTTIME", false)) delayStartTime = false;
    if (delayStartTime && timeSeconds < startTime) {
        if (doParticleLogThisFrame) {
            sLog.out("[Particle] waiting startTime name=", pobj.name, " id=", pobj.id,
                     " t=", timeSeconds, " start=", startTime, " max=", effectiveMaxCount,
                     " rate=", pobj.rate, " instRate=", pobj.instanceRate);
        }
        return;
    }
    if (doParticleLogThisFrame && !delayStartTime && startTime > 0.0f &&
        envFlag("SCENE_PARTICLE_STARTTIME_TRACE", false)) {
        sLog.out("[Particle] ignoring authored startTime as delay name=", pobj.name,
                 " id=", pobj.id, " start=", startTime);
    }

    const bool signpostProfile = Metal::signpostProfileEnabled();
    static const bool kRopeWhiteTex = []() {
        const char* s = ::getenv("SCENE_ROPE_WHITETEX");
        return s && s[0] != '\0';
    }();
    Metal::OptionalSignpostScope spParticleObject(signpostProfile, "particle.object");
    std::optional<Metal::OptionalSignpostScope> spParticleState;
    std::optional<Metal::OptionalSignpostScope> spParticleStateDetail;
    spParticleState.emplace(signpostProfile, "particle.state_emit");
    spParticleStateDetail.emplace(signpostProfile, "particle.state.prepare");

    auto& sys = m_particleSystems[pobj.id];
    if (sys.particles.empty() || sys.particles.size() != (size_t)effectiveMaxCount) {
        sys.particles.resize((size_t)effectiveMaxCount);
        for (auto& p : sys.particles) {
            p.age = 1.0f;
            p.lifetime = 0.0f;
            p.posScene = vector_float3{0.0f, 0.0f, 0.0f};
            p.velScene = vector_float3{0.0f, 0.0f, 0.0f};
            p.motionInitialVelocity = vector_float3{0.0f, 0.0f, 0.0f};
            p.motionInitialRotation = vector_float3{0.0f, 0.0f, 0.0f};
            p.sizeScene = 0.0f;
            p.sizeSceneInit = 0.0f;
            p.rotation = vector_float3{0.0f, 0.0f, 0.0f};
            p.angularVelocity = vector_float3{0.0f, 0.0f, 0.0f};
            p.baseAlpha = 1.0f;
            p.baseAlphaInit = 1.0f;
            p.oscPosFreq = 0.0f;
            p.oscPosPhase = 0.0f;
            p.oscPosScale = 0.0f;
            p.oscAlphaFreq = 0.0f;
            p.oscAlphaPhase = 0.0f;
            p.oscAlphaScaleMin = 1.0f;
            p.oscAlphaScaleMax = 1.0f;
            p.oscSizeFreq = 0.0f;
            p.oscSizePhase = 0.0f;
            p.oscSizeScaleMin = 1.0f;
            p.oscSizeScaleMax = 1.0f;
            p.color = vector_float4{1, 1, 1, 1};
            p.frame = 0.0f;
            p.frameTimer = 0.0f;
            p.randomScalar = 0.0f;
            p.spawnSeed = 0u;
            p.childParticles.clear();
        }
        int seedId = pobj.id;
        if (envFlag("SCENE_PROMOTED_CHILD_AUTHORED_SEED", false) && pobj.rngSeedId >= 0) {
            seedId = pobj.rngSeedId;
        }
        if (const auto overrideId = envInt("SCENE_PARTICLE_SEED_OVERRIDE_ID");
            overrideId && (*overrideId == pobj.id || *overrideId < 0)) {
            if (const auto overrideSeed = envInt("SCENE_PARTICLE_SEED_OVERRIDE_VALUE")) {
                seedId = *overrideSeed;
            }
        }
        sys.rng.reset(0x12345678u, envFlag("SCENE_PARTICLE_MT_RNG", false));
        sys.rng.mixSeed((uint32_t)(seedId * 0x9e3779b9u));
    }

    if (!sys.motionPlanInitialized || sys.motionPlanObject != &pobj) {
        ParticleMotionAnalysisContext motionContext;
        motionContext.ropeStreamlineEnabled =
            envFlag("SCENE_ROPE_STREAMLINE", false);

        // Consume the prepared typed binding plan rather than inspecting
        // script source or property-path substrings here. A scripted speed
        // binding is conservatively kept live in this first implementation;
        // count/rate/appearance bindings remain compatible with age-addressed
        // motion.
        const PreparedScriptBindingPlan& scriptPlan =
            preparedScriptBindingPlan(scene);
        for (const PreparedScriptParticleBinding& binding :
             scriptPlan.particleInstances) {
            if (binding.object != &pobj) continue;
            if (binding.field == PreparedParticleInstanceField::Speed) {
                motionContext.hasScriptedMotion = true;
                break;
            }
        }

        sys.motionPlan = analyzeParticleMotion(pobj, motionContext);
        sys.motionPlanObject = &pobj;
        sys.motionPlanInitialized = true;
        const bool executeAnalytic =
            kParticleAnalyticMotion && sys.motionPlan.usesAnalyticExecution() &&
            pobj.rendererType == SceneParticleObject::RendererType::Sprite &&
            effectiveMaxCount >= static_cast<uint32_t>(kParticleAnalyticMinCount);
        if (kParticleMotionDebug) {
            sLog.out("[ParticleMotion] id=", pobj.id,
                     " name=", pobj.name,
                     " recommended=", particleMotionBackendName(sys.motionPlan.backend),
                     " execution=",
                     executeAnalytic ? "analytic-age" : "live",
                     " reasons=0x", std::hex,
                     static_cast<uint32_t>(sys.motionPlan.reasons), std::dec,
                     " transformSensitive=", sys.motionPlan.transformSensitive ? 1 : 0,
                     " liveChildren=", sys.motionPlan.keepChildrenLive ? 1 : 0);
        }
    }
    const bool useAnalyticMotion =
        kParticleAnalyticMotion && sys.motionPlan.usesAnalyticExecution() &&
        pobj.rendererType == SceneParticleObject::RendererType::Sprite &&
        effectiveMaxCount >= static_cast<uint32_t>(kParticleAnalyticMinCount);

    // Initialize per-emitter state (rate accumulation + instantaneous emit) on first use or size change.
    // Even if emitters is empty, keep a single legacy slot.
    {
        const size_t emitterCount = pobj.emitters.empty() ? 1u : pobj.emitters.size();
        if (sys.emitterInstantRemaining.size() != emitterCount) {
            sys.emitterInstantRemaining.assign(emitterCount, 0u);
            sys.emitterAccumulators.assign(emitterCount, 0.0f);
            if (!pobj.emitters.empty()) {
                for (size_t i = 0; i < pobj.emitters.size(); ++i) {
                    sys.emitterInstantRemaining[i] = pobj.emitters[i].instantaneous;
                }
            }
        }
    }

    const bool firstParticleFrame = sys.lastTimeSeconds < 0.0f;
    // `instanceoverride.rate` advances the complete particle-system clock.
    // Emission, age, movement and time-driven operators must all observe the
    // same scaled delta.  Applying it only to emission changes the steady
    // population and makes low-rate systems blink; ignoring it makes them run
    // at full speed.  Amiya raindrops_down (rate=.02) is the discriminating
    // case: 0.2 authored seconds become 10 wall-clock seconds while the live
    // population remains 1000 * count(.4) * lifetime(.2) = 80.
    const float particleTimeRate = pobj.hasInstanceRateOverride
        ? std::max(0.01f, pobj.instanceRate)
        : 1.0f;
    float dt = 0.0f;
    if (sys.lastTimeSeconds >= 0.0f) {
        dt = pobj.playing ? (dtSeconds * particleTimeRate) : 0.0f;
        sys.simulationTimeSeconds += dt;
    } else {
        sys.simulationTimeSeconds = std::max(0.0f, timeSeconds) * particleTimeRate;
    }
    sys.lastTimeSeconds = timeSeconds;
    const float particleTimeSeconds = sys.simulationTimeSeconds;

    spParticleStateDetail.reset();
    spParticleStateDetail.emplace(signpostProfile, "particle.state.transform");
    const ResolvedParticleTransform particleResolved = ctx.transformResolver
        ? ctx.transformResolver->resolveParticleTransform(pobj)
        : ResolvedParticleTransform{
              vec3FromSetting(pobj.origin).value_or(glm::vec3(0.0f)),
              vec3FromSetting(pobj.scale).value_or(glm::vec3(1.0f)),
              vec3FromSetting(pobj.angles).value_or(glm::vec3(0.0f)),
          };
    const bool particleUsesNodeRootedYBasis = ctx.transformResolver
        ? ctx.transformResolver->resolveParticleUsesNodeRootedYBasis(pobj)
        : pobj.parentId >= 0;

    const glm::vec3 objOrigin3 = particleResolved.origin;
    const glm::vec2 particleViewportOrtho(std::max(orthoSafe.x, 1.0f),
                                          std::max(orthoSafe.y, 1.0f));
    const glm::vec2 objOriginScreen =
        scenePointToVisibleViewport(glm::vec2(objOrigin3.x, objOrigin3.y), orthoSize, particleViewportOrtho);
    glm::vec2 objOrigin = screenToCentered(objOriginScreen, particleViewportOrtho);
    // screenToCentered already returns Y-UP. Node-rooted particle transforms
    // are the one exception: their inherited transform has entered the legacy
    // node-rooted Y basis and must be converted back before projection. An
    // unconditional second flip mirrored ordinary root particles vertically
    // (Miku's authored y=-147 fog consequently appeared at the top).
    if (particleUsesNodeRootedYBasis) objOrigin.y = -objOrigin.y;

    // Parallax is computed once per root in LayerEvaluator and carried through
    // TransformResolver, matching image/shape layers. Recomputing only mouse
    // parallax here misses WE's static root-origin component and splits
    // neighboring particle/effect layers apart.
    glm::vec2 particleParallaxShiftScreen(0.0f, 0.0f);
    if (scene.parallax.enabled) {
        particleParallaxShiftScreen = particleResolved.propagatedRootShiftScreen;
    }
    const glm::vec2 particleParallaxShiftCentered =
        screenDeltaToCentered(particleParallaxShiftScreen);
    const glm::vec2 objOriginParallax = objOrigin + particleParallaxShiftCentered;

    const glm::vec3 objScale3 = particleResolved.scale;
    const glm::vec2 objScale(objScale3.x, objScale3.y);

    const glm::vec3 objAnglesRad3 = particleResolved.anglesRad;
    // WE scene particle transforms store angles in radians. The Windows
    // particle transform path feeds these values directly into sin/cos; applying
    // glm::radians here made rotated emitters (for example fantasy leaves1)
    // almost unrotated, moving both the emission origin and initial direction.
    const float objRotX = objAnglesRad3.x;
    const float objRotY = objAnglesRad3.y;
    const float objRotZ = objAnglesRad3.z;
    const float objRotS = std::sin(objRotZ);
    const float objRotC = std::cos(objRotZ);

    // "spritetrail" / "ropetrail" / "rope" all use the trail
    // (TRAILRENDERER) shader path. This is determined before matrix preparation
    // so the diagnostic, fallback and WE paths share the same projection frame.
    const bool useTrail = (pobj.rendererType == SceneParticleObject::RendererType::SpriteTrail ||
                           pobj.rendererType == SceneParticleObject::RendererType::RopeTrail ||
                           pobj.rendererType == SceneParticleObject::RendererType::Rope);
    const bool useOriginalTrailEye =
        useTrail && envFlag("SCENE_PARTICLE_TRAIL_CENTER_EYE", true);

    const bool perspectiveParticlesEnabled = []() {
        const char* s = ::getenv("SCENE_PARTICLE_PERSPECTIVE");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    const bool useParticlePerspective =
        pobj.usesPerspectiveProjection && perspectiveParticlesEnabled;
    const float perspFovDeg = (scene.cameraPerspectiveOverrideFov > 1.0f)
                                  ? scene.cameraPerspectiveOverrideFov
                                  : 95.0f;

    auto makeParticleProjectionFrame = [&]() {
        ParticleProjectionParams projectionParams;
        projectionParams.perspective = useParticlePerspective;
        projectionParams.useCenteredTrailEye =
            useOriginalTrailEye && !useParticlePerspective;
        projectionParams.authoredOriginIsWorldSceneSpace =
            !particleUsesNodeRootedYBasis;
        projectionParams.renderResolution = resolution;
        projectionParams.particleViewportOrtho = particleViewportOrtho;
        projectionParams.sceneOrthoSize = orthoSize;
        projectionParams.authoredOrigin = objOrigin3;
        projectionParams.centeredOrigin = objOrigin;
        projectionParams.screenParallaxShift = particleParallaxShiftScreen;
        projectionParams.anglesRad = objAnglesRad3;
        projectionParams.scale = objScale3;
        projectionParams.perspectiveFovDegrees = perspFovDeg;
        projectionParams.orthographicFar = scene.cameraFar;
        projectionParams.sceneEye = scene.cameraEye;
        return buildParticleProjectionFrame(projectionParams);
    };

    // The perspective eye distance is also used to reject particles behind the
    // eye plane before vertex emission. Derive it from the same helper inputs as
    // the actual projection instead of maintaining a second formula.
    const float perspEyeDist = useParticlePerspective
        ? makeParticleProjectionFrame().perspectiveEyeDistance
        : 0.0f;

    const bool useWEParticles = (m_we != nullptr);
    const bool particleReactiveMrt =
        particleReactiveRequestedForObject && useWEParticles;
    // Keep non-WE particle fallback aligned with the WE particle path:
    // particles are simulated in scene XY and projected by the same direct
    // orthographic transform used by centeredToUV().
    // WE's 2-D particle ortho path keeps authored particle Z inside clip
    // space. Sphererandom systems such as over_seas "Wind particles" spawn
    // positive Z offsets; a near plane at 0 maps those to negative Metal depth
    // after the OpenGL->Metal depth conversion and clips the entire draw.
    static const bool kLazyParticleCpuMatrices =
        envFlag("SCENE_PARTICLE_LAZY_CPU_MATRICES", true);
    // The normal WE path builds the same matrices later through the prepared
    // uniform-frame cache. Keep this legacy copy only for the non-WE fallback
    // and the vertex-dump diagnostic that reads it before encoding.
    const bool needsParticleCpuMatrices =
        !kLazyParticleCpuMatrices || !useWEParticles ||
        particleMotionRequestedForObject ||
        ::getenv("SCENE_PARTICLE_VERTEX_DUMP");
    std::optional<ParticleProjectionFrame> particleProjectionFrame;
    if (needsParticleCpuMatrices) {
        particleProjectionFrame.emplace(makeParticleProjectionFrame());
    }

    auto rotateLocalToScene = [&](const glm::vec2& v) {
        return glm::vec2(v.x * objRotC - v.y * objRotS, v.x * objRotS + v.y * objRotC);
    };
    auto movementGravityToLocal = [&](const glm::vec3& authoredGravity,
                                      bool worldSpaceSimulation) {
        // Flag-1 systems keep operator acceleration world-oriented. Ordinary
        // systems keep it local so the complete particle system, including its
        // movement, follows an authored mirror/rotation at draw time.
        return particleAuthoredAccelerationToLocal(
            authoredGravity, objAnglesRad3, objScale3,
            worldSpaceSimulation);
    };

    spParticleStateDetail.reset();
    spParticleStateDetail.emplace(signpostProfile, "particle.state.control_points");
    std::array<glm::vec3, 8> controlPointsLocal;
    controlPointsLocal.fill(glm::vec3(0.0f));
    const bool hasMouse = scene.mousePos01.has_value();
    const glm::vec2 mousePos01 = hasMouse ? *scene.mousePos01 : glm::vec2(0.0f);
    const glm::vec2 mouseWorld = cursorWorldPositionFromViewport01(
        mousePos01, orthoSize, particleViewportOrtho);
    // Match buildParticleProjectionFrame's model translation domain. Root
    // particles use their raw authored origin; node-rooted particles rebuild
    // that origin from the centered/Y-up working basis. Subtracting the
    // centered origin here mixed those two domains and displaced linked
    // control points vertically whenever the particle root was off-center.
    const glm::vec2 sceneCenter = orthoSize * 0.5f;
    glm::vec3 particleModelOrigin = particleUsesNodeRootedYBasis
        ? glm::vec3(sceneCenter.x + objOrigin.x,
                    sceneCenter.y - objOrigin.y,
                    objOrigin3.z)
        : objOrigin3;
    particleModelOrigin += glm::vec3(particleParallaxShiftCentered, 0.0f);
    if (!pobj.controlPoints.empty()) {
        for (const auto& cp : pobj.controlPoints) {
            if (cp.id < 0 || cp.id >= (int)controlPointsLocal.size()) continue;
            const bool linkMouse = ((cp.flags & 1u) != 0u) || cp.lockToPointer;
            glm::vec3 pos = cp.offset;
            if (linkMouse && hasMouse) {
                // Linked particle control points and input.cursorWorldPosition
                // must resolve through the same visible-viewport mapping.  The
                // control-point Y offset remains in the legacy particle basis,
                // hence its sign is inverted after converting the cursor to the
                // renderer's centered Y-up space.
                pos.x = mouseWorld.x - particleModelOrigin.x + cp.offset.x;
                pos.y = mouseWorld.y - particleModelOrigin.y - cp.offset.y;
                pos.z = cp.offset.z - particleModelOrigin.z;
            } else if (linkMouse) {
                // Preserve the legacy no-input placement for callers that have
                // not supplied a real cursor yet.
                pos.y = -pos.y;
                pos -= glm::vec3(objOrigin.x, objOrigin.y, objOrigin3.z);
            }
            controlPointsLocal[(size_t)cp.id] = pos;
        }
    }
    for (const auto& cp : pobj.instanceControlPoints) {
        if (cp.id < 0 || cp.id >= (int)controlPointsLocal.size()) continue;
        controlPointsLocal[(size_t)cp.id] = cp.offset;
    }

    auto controlPointIndexForEmitter = [&](const SceneParticleObject::ParticleEmitter& emitter) -> int {
        int idx = emitter.controlPoint;
        if (idx == -1 && !pobj.controlPoints.empty()) {
            for (const auto& cp : pobj.controlPoints) {
                if (cp.id != 0) continue;
                const bool linkMouse = ((cp.flags & 1u) != 0u) || cp.lockToPointer;
                if (linkMouse) idx = 0;
                break;
            }
        }
        return idx;
    };

    spParticleStateDetail.reset();
    spParticleStateDetail.emplace(signpostProfile, "particle.state.spawn_setup");
    uint32_t spawnCap = effectiveMaxCount;

    auto effectiveChildMaxCount = [](const SceneParticleObject::ChildParticle& childDecl,
                                     const SceneParticleObject& childObj,
                                     const SceneParticleObject& parentObj) -> uint32_t {
        const float countMul = std::max(0.0f, childObj.instanceCount) *
                               std::max(0.0f, parentObj.instanceCount);
        if (countMul <= 0.0f) return 0u;
        const uint32_t baseMax = std::max<uint32_t>(childDecl.maxCount, childObj.maxCount);
        if (baseMax == 0u) return 0u;
        return (uint32_t)std::max(1.0f, std::round((float)baseMax * countMul));
    };
    auto childRunsWithParent = [](const SceneParticleObject::ChildParticle& childDecl) -> bool {
        return childDecl.type == SceneParticleObject::ChildType::EventFollow;
    };
    auto sampleAlphaBase = [](auto& rng, const SceneParticleObject& obj) -> float {
        if (!obj.hasAlphaRandom) return 1.0f;
        const float t = rand01(rng);
        const float exp = std::max(0.0001f, obj.alphaExponent);
        const float adjusted = std::pow(t, exp);
        return obj.alphaMin + adjusted * (obj.alphaMax - obj.alphaMin);
    };
    auto sizeChangeMultiplier = [](float lifePos, const SceneParticleObject& obj) -> float {
        if (!obj.sizeChanges.empty()) {
            float m = 1.0f;
            for (const auto& change : obj.sizeChanges) {
                m *= fadeValue(lifePos, change.startTime, change.endTime,
                               change.startValue, change.endValue);
            }
            return m;
        }
        if (obj.opSizeChange) {
            return fadeValue(lifePos,
                             obj.sizeChangeStartTime,
                             obj.sizeChangeEndTime,
                             obj.sizeChangeStartValue,
                             obj.sizeChangeEndValue);
        }
        return 1.0f;
    };
    SceneRenderer::ParticleCPU* lastSpawnedParticle = nullptr;
    auto spawnOne = [&](const SceneParticleObject::ParticleEmitter& emitter) {
        Metal::OptionalSignpostScope spParticleSpawn(signpostProfile, "particle.state.spawn");
        for (auto& p : sys.particles) {
            if (p.age < p.lifetime) continue;

            // WE's particle update creates the emitter position/base velocity
            // first, then runs the authored initializer dispatcher in JSON
            // order (IDA: sub_1401EEA30 -> sub_1401F1210).  Keep that random
            // consumption order; otherwise static halos and trails pick the
            // wrong position/size/alpha tuple.
            p.age = 0.0f;
            p.lifetime = std::max(0.01f, pobj.instanceLifetime);
            p.sizeScene = 20.0f * pobj.instanceSize;
            p.sizeSceneInit = p.sizeScene;
            p.baseAlpha = clamp01(pobj.instanceAlpha);
            p.baseAlphaInit = p.baseAlpha;
            p.rotation = vector_float3{0.0f, 0.0f, 0.0f};
            p.angularVelocity = vector_float3{0.0f, 0.0f, 0.0f};
            p.oscPosPhase = 0.0f;
            p.oscPosFreq = 0.0f;
            p.oscPosScale = 0.0f;
            p.oscAlphaPhase = 0.0f;
            p.oscAlphaFreq = 0.0f;
            p.oscAlphaScaleMin = pobj.oscAlphaScaleMin;
            p.oscAlphaScaleMax = pobj.oscAlphaScaleMax;
            p.oscSizePhase = 0.0f;
            p.oscSizeFreq = 0.0f;
            p.oscSizeScaleMin = pobj.oscSizeScaleMin;
            p.oscSizeScaleMax = pobj.oscSizeScaleMax;
            glm::vec3 colorBase(1.0f);

            // Spawn position (scene units). Simulate in object-local space;
            // object transform is applied at draw time.
            const int controlPointIndex = controlPointIndexForEmitter(emitter);
            glm::vec3 spawnOrigin = glm::vec3(emitter.origin.x, emitter.origin.y, emitter.origin.z);
            if (controlPointIndex >= 0 && controlPointIndex < (int)controlPointsLocal.size()) {
                spawnOrigin = controlPointsLocal[(size_t)controlPointIndex];
            }
            glm::vec3 pos = spawnOrigin;
            if (emitter.type == SceneParticleObject::EmitterType::SphereRandom) {
                const float r0 = emitter.distanceMin.x;
                const float r1 = emitter.distanceMax.x;
                const float rr = randRange(sys.rng, std::min(r0, r1), std::max(r0, r1));
                glm::vec3 off(0.0f);
                bool found = false;
                for (int tries = 0; tries < 10; ++tries) {
                    const float theta = rand01(sys.rng) * 6.28318530718f;
                    const float phi = rand01(sys.rng) * 3.14159265359f;
                    glm::vec3 dir(std::sin(phi) * std::cos(theta),
                                  std::sin(phi) * std::sin(theta),
                                  std::cos(phi));
                    const glm::vec3 masked = glm::vec3(dir.x * emitter.directions.x,
                                                       dir.y * emitter.directions.y,
                                                       dir.z * emitter.directions.z);
                    const float len = glm::length(masked);
                    if (len > 0.001f) {
                        off = glm::normalize(masked) * rr;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    off = glm::vec3(0.0f, 1.0f, 0.0f) * rr;
                }
                // WE sphererandom "sign": force a component's sign after the
                // spread (snowperspective uses "0 0 1" → depth Z stays >= 0 so
                // all flakes recede into the scene).  0 leaves the axis free.
                if (emitter.sign.x != 0.0f) off.x = std::copysign(off.x, emitter.sign.x);
                if (emitter.sign.y != 0.0f) off.y = std::copysign(off.y, emitter.sign.y);
                if (emitter.sign.z != 0.0f) off.z = std::copysign(off.z, emitter.sign.z);
                pos += off;
            } else if (emitter.type == SceneParticleObject::EmitterType::BoxRandom) {
                // WE boxrandom emits SYMMETRIC around origin: each axis is
                // a uniform random in [-distanceMax + distanceMin, +distanceMax].
                // Long_island Stars (distancemax=2000,400,0 distancemin=0,0,0)
                // should spawn across the full sky width, but our previous
                // one-sided `[distanceMin, distanceMax]` clustered them in
                // the +X/+Y quadrant only — exactly matching the user-reported
                // "stars only on the right side of the sky" symptom.
                //
                // The compatibility particle path uses the same one-sided
                // spawn (line 402) so it shares this bug.  Real WE matches the
                // symmetric interpretation.  No IDA confirmation of the exact
                // spawn-time formula yet (the operator code is in the giant
                // sub_14018FC90 dispatch and hasn't been isolated), but the
                // symmetric form is the only formula consistent with both the
                // "0 0 0 default distancemin" and the visible reference output.
                const glm::vec3 off = kBoxRandomMinMaxProbe
                    ? glm::vec3(randRange(sys.rng, emitter.distanceMin.x, emitter.distanceMax.x),
                                randRange(sys.rng, emitter.distanceMin.y, emitter.distanceMax.y),
                                randRange(sys.rng, emitter.distanceMin.z, emitter.distanceMax.z))
                    : glm::vec3(randRange(sys.rng, -emitter.distanceMax.x + emitter.distanceMin.x, emitter.distanceMax.x),
                                randRange(sys.rng, -emitter.distanceMax.y + emitter.distanceMin.y, emitter.distanceMax.y),
                                randRange(sys.rng, -emitter.distanceMax.z + emitter.distanceMin.z, emitter.distanceMax.z));
                pos += off * emitter.directions;
            }
            // Per-parent placement (WE static child of an emitting spawner):
            // spawn at a live spawner parent-particle position (+ the child's
            // raw offset) instead of the fixed local emitter origin, so the
            // child appears wherever the spawner scattered its parents.  The
            // child's transform is aligned to the spawner's, so the spawner's
            // object-local parent positions map to the same world space here.
            if (pobj.emitAtSpawnerParents && pobj.spawnerSourceId >= 0) {
                auto sit = m_particleSystems.find(pobj.spawnerSourceId);
                if (sit != m_particleSystems.end() && !sit->second.particles.empty()) {
                    const auto& parents = sit->second.particles;
                    const size_t n = parents.size();
                    for (int tries = 0; tries < 8; ++tries) {
                        const size_t idx = (size_t)(rand01(sys.rng) * (float)n);
                        if (idx >= n) continue;
                        const auto& pp = parents[idx];
                        if (pp.age < pp.lifetime) {
                            pos = glm::vec3(pp.posScene.x, pp.posScene.y, pp.posScene.z) + pobj.childEmitOffset;
                            break;
                        }
                    }
                }
            }
            p.posScene = vector_float3{pos.x, pos.y, pos.z};
            p.posSpawn = p.posScene;
            p.posHistory.clear();
            p.posHistoryTimer = 0.0f;
            p.posHistoryCount = 0;
            p.trailHistory.clear();

            // Initial emitter velocity (scene units/sec).
            glm::vec3 vel(0.0f);
            {
                const glm::vec3 cur(p.posScene.x, p.posScene.y, p.posScene.z);
                const glm::vec3 offset = cur - spawnOrigin;
                glm::vec3 dir = (glm::length(offset) > 1e-4f) ? glm::normalize(offset) : glm::vec3(0.0f, 1.0f, 0.0f);
                if (!kEmitterVelocityNoDirMult) {
                    dir = dir * emitter.directions;
                }
                const float sp = randRange(sys.rng, std::min(emitter.speedMin, emitter.speedMax), std::max(emitter.speedMin, emitter.speedMax));
                vel = dir * sp;
            }

            auto applyColorRandom = [&]() {
                if (kColorRandomSingleT) {
                    const float t = rand01(sys.rng);
                    colorBase = glm::mix(pobj.colorMin, pobj.colorMax, t);
                    return;
                }
                // `randRange3` draws ONE random per axis.  For grayscale
                // random ranges (colorMin == colorMax on all three axes,
                // as in vapor0's "206 206 206 -> 184 184 184"), that means
                // each particle gets R/G/B with independent jitter.  On a
                // low-alpha rope ribbon the tint averages into visible
                // rainbow banding, so collapse gray ranges to one luminance
                // draw.
                const bool grayMin =
                    pobj.colorMin.r == pobj.colorMin.g && pobj.colorMin.g == pobj.colorMin.b;
                const bool grayMax =
                    pobj.colorMax.r == pobj.colorMax.g && pobj.colorMax.g == pobj.colorMax.b;
                if (grayMin && grayMax) {
                    const float t = rand01(sys.rng);
                    const float gray = lerp1(pobj.colorMin.r, pobj.colorMax.r, t);
                    colorBase = glm::vec3(gray, gray, gray);
                } else if (pobj.usesPerspectiveProjection) {
                    const float t = rand01(sys.rng);
                    colorBase = glm::mix(pobj.colorMin, pobj.colorMax, t);
                } else {
                    colorBase = randRange3(sys.rng, pobj.colorMin, pobj.colorMax);
                }
            };

            auto applyVelocityRandom = [&]() {
                const glm::vec3 v = randRange3(sys.rng, pobj.velocityMin, pobj.velocityMax);
                // Original runtime particle motion uses authored velocityrandom
                // directly for image-space rain systems such as rainperspective.
                const glm::vec3 add(v.x, v.y, v.z);
                vel += add * std::max(0.0f, pobj.instanceSpeed);
            };

            auto applyTurbulentVelocityRandom = [&]() {
                if (pobj.turbulentSpeedMax <= 0.0f) return;
                const bool turbulentWeOrder =
                    kTurbulentWeRandomOrder &&
                    pobj.rendererType != SceneParticleObject::RendererType::Rope;
                const float turbulentPreSample = turbulentWeOrder ? rand01(sys.rng) : 0.0f;
                const float sp = randRange(sys.rng, pobj.turbulentSpeedMin, pobj.turbulentSpeedMax);
                p.turbulentSpeed = sp;
                p.turbulentPhase = (pobj.turbulentPhaseMax > 0.0f)
                                     ? randRange(sys.rng, 0.0f, pobj.turbulentPhaseMax)
                                     : 0.0f;
                const float instSpeedMul = std::max(0.0f, pobj.instanceSpeed);

                if (pobj.rendererType == SceneParticleObject::RendererType::Rope) {
                    // Smoke/vapor rope plume.  WE's real smoke *twists* — verified
                    // against long_island.rdc EID717 and the live reference.  The
                    // IDA-literal reading "angle = forward.x + perlin·π·offset"
                    // collapses to a dead-straight column when a preset omits
                    // `offset` (vapor0: offset and forward both default to 0),
                    // which does NOT match WE.  So drive the writhe from the
                    // authored `timescale`/`scale` flow field, and only take the
                    // offset/forward path when an offset is actually authored.
                    float angle;
                    if (pobj.turbulentOffset != 0.0f) {
                        const float phase = (particleTimeSeconds * std::max(0.0f, pobj.turbulentTimescale) +
                                             p.turbulentPhase) *
                                            std::max(0.0f, pobj.turbulentScale);
                        const float noise = turbValueNoise3D(phase, phase + 19.17f, phase - 7.31f);
                        angle = pobj.turbulentForward.x +
                                noise * 3.14159265359f * pobj.turbulentOffset;
                    } else {
                        // Smooth S-curve writhe.  The rope is a chain of
                        // particles ordered by spawn time, so a lateral field
                        // sampled once at spawn traces the field's recent
                        // history up the column.  The authored `timescale`
                        // alone is far too slow — over vapor0's 4 s life it
                        // sweeps only ~1/3 of a sine cycle, reading as a rigid
                        // left/right sway instead of an S.  Tie the field
                        // frequency to the particle lifetime so the visible
                        // column always shows ~`cycles` propagating S-bends.
                        auto envF = [](const char* n, float d) {
                            const char* s = ::getenv(n);
                            return s ? std::strtof(s, nullptr) : d;
                        };
                        const float life = std::max(0.25f,
                            0.5f * (pobj.lifetimeMin + pobj.lifetimeMax));
                        // Drive the lateral angle from value noise along the
                        // spawn-time axis (which maps to position up the ribbon)
                        // rather than a pure sine.  Consecutive particles then
                        // veer by varying amounts and directions, so the column
                        // shows natural, ever-changing S-bends instead of a
                        // uniform repeating swing.  `features` ~ how many noise
                        // cells span one ribbon length; two octaves add a low
                        // main bend plus small-scale wobble.
                        const float features = envF("SCENE_ROPE_WRITHE_CYCLES", 2.0f);
                        const float f = features / life;
                        const float amp = 3.14159265359f *
                            std::max(0.05f, pobj.turbulentScale) *
                            envF("SCENE_ROPE_WRITHE_AMP", 1.3f);
                        const float t = particleTimeSeconds + p.turbulentPhase;
                        const float n1 = turbValueNoise3D(t * f,         3.1f, 0.0f);
                        const float n2 = turbValueNoise3D(t * f * 2.17f, 9.7f, 0.0f) * 0.5f;
                        angle = (n1 + n2) * amp;
                    }
                    glm::vec2 dir(std::sin(angle), -std::cos(angle));
                    glm::vec3 turbulentVel = glm::vec3(dir.x, dir.y, 0.0f) * sp * instSpeedMul;
                    turbulentVel.y = -turbulentVel.y;
                    vel += turbulentVel;
                } else {
                    // Non-rope (sparks/embers/glitter): probe IDA case 8.
                    // The dispatcher record has a 4-byte header; payload
                    // begins at r15+4.  sub_1402048C0 rotates authored
                    // `forward` around authored `right` by:
                    //   offset + perlin1d((time + phase) * timescale) * pi * scale
                    // before multiplying by the sampled speed.
                    const bool useAuthoredVectorInitializer =
                        kTurbulentIdaVectorOverride.value_or(
                            pobj.turbulentVectorParametersAuthored);
                    if (useAuthoredVectorInitializer) {
                        glm::vec3 forward = pobj.turbulentForward;
                        glm::vec3 right = pobj.turbulentRight;
                        const bool forwardMissing =
                            forward.x == 0.0f && forward.y == 0.0f && forward.z == 0.0f;
                        const bool rightMissing =
                            right.x == 0.0f && right.y == 0.0f && right.z == 0.0f;
                        if (forwardMissing) forward = glm::vec3(0.0f, 1.0f, 0.0f);
                        if (rightMissing) right = glm::vec3(0.0f, 0.0f, 1.0f);

                        const float phase = (particleTimeSeconds + p.turbulentPhase) *
                                            std::max(0.0f, pobj.turbulentTimescale);
                        const float noise = turbValueNoise3D(phase, phase + 19.17f, phase - 7.31f);
                        const float angle = pobj.turbulentOffset +
                                            noise * 3.14159265359f * pobj.turbulentScale;
                        vel += rotateVectorAroundAxis(forward, right, angle) * (sp * instSpeedMul);
                    } else {
                        const float perlinSample = turbulentWeOrder ? turbulentPreSample : rand01(sys.rng);
                        const float horizontalJitter = (perlinSample - 0.5f) * 0.15f;
                        const float avgLife = (pobj.lifetimeMin + pobj.lifetimeMax) > 0.0f
                            ? 0.5f * (pobj.lifetimeMin + pobj.lifetimeMax) : 1.0f;
                        float verticalK = 1.8f / std::max(0.5f, avgLife);
                        if (!kTurbulentLifetimeNormalize) {
                            verticalK = 1.0f;
                        }
                        glm::vec3 rotated(horizontalJitter, -verticalK, 0.0f);
                        glm::vec3 turbulentVel = rotated * (sp * instSpeedMul);
                        turbulentVel.y = -turbulentVel.y;
                        vel += turbulentVel;
                    }
                }
            };

            p.randomScalar = kParticleWePreinitRandom
                ? rand01(sys.rng)
                : 0.0f;

            p.turbulentSpeed = 0.0f;
            p.turbulentPhase = 0.0f;
            auto applyInitializer = [&](SceneParticleObject::InitializerKind kind) {
                switch (kind) {
                    case SceneParticleObject::InitializerKind::LifetimeRandom: {
                        if (!pobj.hasLifetimeRandom) break;
                        const float lifeBase = std::max(0.01f, randRange(sys.rng, pobj.lifetimeMin, pobj.lifetimeMax));
                        p.lifetime = std::max(0.01f, lifeBase * pobj.instanceLifetime);
                        break;
                    }
                    case SceneParticleObject::InitializerKind::SizeRandom: {
                        if (!pobj.hasSizeRandom) break;
                        const float t = rand01(sys.rng);
                        const float exp = std::max(0.0001f, pobj.sizeExponent);
                        const float adjusted = std::pow(t, exp);
                        const float sizeBase = std::max(0.0f, pobj.sizeMin + adjusted * (pobj.sizeMax - pobj.sizeMin));
                        p.sizeScene = sizeBase * pobj.instanceSize;
                        p.sizeSceneInit = p.sizeScene;
                        break;
                    }
                    case SceneParticleObject::InitializerKind::AlphaRandom: {
                        if (!pobj.hasAlphaRandom) break;
                        const float alphaBase = sampleAlphaBase(sys.rng, pobj);
                        p.baseAlpha = clamp01(alphaBase * pobj.instanceAlpha);
                        p.baseAlphaInit = p.baseAlpha;
                        break;
                    }
                    case SceneParticleObject::InitializerKind::ColorRandom:
                        if (pobj.hasColorRandom) applyColorRandom();
                        break;
                    case SceneParticleObject::InitializerKind::VelocityRandom:
                        if (pobj.hasVelocityRandom) applyVelocityRandom();
                        break;
                    case SceneParticleObject::InitializerKind::RotationRandom: {
                        if (!pobj.hasRotationRandom) break;
                        const glm::vec3 r = randRange3(sys.rng, pobj.rotationMin, pobj.rotationMax);
                        p.rotation = vector_float3{r.x, r.y, r.z};
                        break;
                    }
                    case SceneParticleObject::InitializerKind::AngularVelocityRandom: {
                        if (!pobj.hasAngularVelocityRandom) break;
                        const glm::vec3 av = randRange3(sys.rng, pobj.angularVelocityMin, pobj.angularVelocityMax);
                        p.angularVelocity = vector_float3{av.x, av.y, av.z};
                        break;
                    }
                    case SceneParticleObject::InitializerKind::TurbulentVelocityRandom:
                        if (pobj.hasTurbulentVelocityRandom) applyTurbulentVelocityRandom();
                        break;
                }
            };
            if (!pobj.initializerOrder.empty()) {
                for (const auto kind : pobj.initializerOrder) {
                    applyInitializer(kind);
                }
            } else {
                if (pobj.hasLifetimeRandom) applyInitializer(SceneParticleObject::InitializerKind::LifetimeRandom);
                if (pobj.hasSizeRandom) applyInitializer(SceneParticleObject::InitializerKind::SizeRandom);
                if (pobj.hasAlphaRandom) applyInitializer(SceneParticleObject::InitializerKind::AlphaRandom);
                if (pobj.hasColorRandom) applyInitializer(SceneParticleObject::InitializerKind::ColorRandom);
                if (pobj.hasVelocityRandom) applyInitializer(SceneParticleObject::InitializerKind::VelocityRandom);
                if (pobj.hasRotationRandom) applyInitializer(SceneParticleObject::InitializerKind::RotationRandom);
                if (pobj.hasAngularVelocityRandom) applyInitializer(SceneParticleObject::InitializerKind::AngularVelocityRandom);
                if (pobj.hasTurbulentVelocityRandom) applyInitializer(SceneParticleObject::InitializerKind::TurbulentVelocityRandom);
            }
            p.velScene = vector_float3{vel.x, vel.y, vel.z};

            const float brightnessMul = std::max(0.0f, pobj.instanceBrightness);
            const glm::vec3 cm = colorBase * particleInstanceColorNDirectForShader(pobj) * pobj.objectColor * brightnessMul;
            p.color = vector_float4{(float)cm.r, (float)cm.g, (float)cm.b, 1.0f};
            p.spawnSeed = sys.rng.seedWord() ^ 0xa511e9b3u;

            // Oscillation parameters are operator-local spawn state.  Draw
            // them after initializers so they do not disturb authored
            // initializer RNG order.
            if (pobj.opOscillatePosition && pobj.usesPerspectiveProjection) {
                p.oscPosPhase = randRange(sys.rng, pobj.oscPosPhaseMin, pobj.oscPosPhaseMax);
                p.oscPosFreq = randRange(sys.rng, pobj.oscPosFreqMin, pobj.oscPosFreqMax);
                p.oscPosScale = randRange(sys.rng, pobj.oscPosScaleMin, pobj.oscPosScaleMax);
            } else if (pobj.opOscillatePosition) {
                const float oscRand = rand01(sys.rng);
                p.oscPosPhase = lerp1(pobj.oscPosPhaseMin, pobj.oscPosPhaseMax, oscRand);
                p.oscPosFreq = lerp1(pobj.oscPosFreqMin, pobj.oscPosFreqMax, oscRand);
                p.oscPosScale = lerp1(pobj.oscPosScaleMin, pobj.oscPosScaleMax, oscRand);
            }

            if (pobj.opOscillateAlpha) {
                const float alphaOscRand = kOscillateUseRandomScalar
                    ? p.randomScalar
                    : rand01(sys.rng);
                p.oscAlphaPhase = lerp1(pobj.oscAlphaPhaseMin, pobj.oscAlphaPhaseMax, alphaOscRand);
                p.oscAlphaFreq = lerp1(pobj.oscAlphaFreqMin, pobj.oscAlphaFreqMax, alphaOscRand);
            }
            if (pobj.opOscillateSize) {
                const float sizeOscRand = rand01(sys.rng);
                p.oscSizePhase = lerp1(pobj.oscSizePhaseMin, pobj.oscSizePhaseMax, sizeOscRand);
                p.oscSizeFreq = lerp1(pobj.oscSizeFreqMin, pobj.oscSizeFreqMax, sizeOscRand);
            }

            if (::getenv("SCENE_MATRIX_SPAWN_DEBUG") && pobj.name.find("matrix_code") != std::string::npos) {
                static int s_matrixDbgN = 0;
                if (s_matrixDbgN++ < 24) {
                    fprintf(stderr, "[MatrixSpawn] life=%.2f color=(%.3f,%.3f,%.3f) vel=(%.1f,%.1f,%.1f) size=%.1f pos=(%.1f,%.1f,%.1f) rate=%.2f max=%u emitAtParents=%d instSpeed=%.2f\n",
                            p.lifetime, p.color.x, p.color.y, p.color.z,
                            vel.x, vel.y, vel.z, p.sizeScene, pos.x, pos.y, pos.z,
                            emitter.rate, (unsigned)pobj.maxCount, pobj.emitAtSpawnerParents ? 1 : 0,
                            pobj.instanceSpeed);
                }
            }

            // Per-particle init for `turbulence` per-frame operator.
            if (pobj.opTurbulenceContinuous) {
                p.turbOpPhase = randRange(sys.rng, pobj.turbOpPhaseMin, pobj.turbOpPhaseMax);
                if (pobj.turbOpSpeedMax > 0.0f) {
                    p.turbOpSpeed = randRange(sys.rng, pobj.turbOpSpeedMin, pobj.turbOpSpeedMax);
                } else {
                    p.turbOpSpeed = 0.0f;
                }
            } else {
                p.turbOpPhase = 0.0f;
                p.turbOpSpeed = 0.0f;
            }

            p.motionInitialVelocity = p.velScene;
            p.motionInitialRotation = p.rotation;

            // Rope rendering (chain-of-particles) does not need posHistory.
            // Only SpriteTrail / RopeTrail renderers use it.
            p.posHistory.clear();
            p.posHistoryTimer = 0.0f;
            p.posHistoryCount = 0;
            p.trailHistory.clear();

            // Initial frame
            p.frame = 0.0f;
            p.frameTimer = (pobj.animationMode == 2) ? rand01(sys.rng) : 0.0f; // RandomFrame

            Metal::OptionalSignpostScope spParticleChildInit(
                signpostProfile, "particle.state.child_init");
            p.childParticles.clear();
            p.childParticles.resize(pobj.children.size());
            for (size_t childIndex = 0; childIndex < pobj.children.size(); ++childIndex) {
                const auto& childDecl = pobj.children[childIndex];
                auto& childState = p.childParticles[childIndex];
                childState = SceneRenderer::ParticleCPU::ChildCPU{};
                if (!childRunsWithParent(childDecl)) continue;
                if (!childDecl.definition) continue;
                const auto& childObj = *childDecl.definition;
                if (childObj.rendererType != SceneParticleObject::RendererType::Sprite) continue;

                SceneParticleRandom childRng(p.spawnSeed ^ (0x9e3779b9u * (uint32_t)(childIndex + 1)),
                                             sys.rng.usingWEMT());
                const float probability = (childDecl.probability > 0.0f) ? childDecl.probability : 1.0f;
                if (rand01(childRng) > probability) continue;
                childState.enabled = true;
                childState.baseSeed = childRng.seedWord();
                childState.emitterAccumulator = rand01(childRng);
                childState.rng = childRng;
                childState.respawnCount = 0;
                childState.instances.clear();
                const uint32_t childCap = effectiveChildMaxCount(childDecl, childObj, pobj);
                if (childCap > 0u) {
                    childState.instances.reserve(std::min<uint32_t>(childCap, 256u));
                }

                const SceneParticleObject::ParticleEmitter* childEmitter = nullptr;
                if (!childObj.emitters.empty()) childEmitter = &childObj.emitters.front();
                SceneParticleObject::ParticleEmitter fallbackEmitter;
                if (!childEmitter) {
                    fallbackEmitter.type = childObj.emitterType;
                    fallbackEmitter.rate = childObj.rate;
                    fallbackEmitter.origin = childObj.emitterOrigin;
                    fallbackEmitter.directions = childObj.emitterDirections;
                    fallbackEmitter.distanceMin = childObj.distanceMin;
                    fallbackEmitter.distanceMax = childObj.distanceMax;
                    childEmitter = &fallbackEmitter;
                }
                childState.emitterInstantRemaining = childEmitter ? childEmitter->instantaneous : 0u;
            }
            lastSpawnedParticle = &p;
            return;
        }
    };

    auto resolveEmitterRate = [](const SceneParticleObject& obj,
                                 const SceneParticleObject::ParticleEmitter& emitter) {
        // `count` controls both the allocated population ceiling and authored
        // emission density. `rate` is already represented by the scaled
        // particle-system dt, so multiplying it here a second time would
        // square the clock rate. This keeps steady population independent of
        // playback speed: emitterRate * count * authoredLifetime.
        const float count = obj.hasInstanceCountOverride
            ? std::max(0.0f, obj.instanceCount)
            : 1.0f;
        return emitter.rate * count;
    };

    auto spawnOneTracked = [&](const SceneParticleObject::ParticleEmitter& emitter) -> SceneRenderer::ParticleCPU* {
        lastSpawnedParticle = nullptr;
        spawnOne(emitter);
        return lastSpawnedParticle;
    };

    auto prewarmSpawnedParticleToAge = [&](SceneRenderer::ParticleCPU* p, float age) {
        if (!p || p->lifetime <= 0.0f || age <= 0.0f) return;
        if (age >= p->lifetime) {
            p->age = p->lifetime;
            return;
        }
        if (pobj.rendererType == SceneParticleObject::RendererType::RopeTrail) {
            p->trailHistory.clear();
        }

        if (useAnalyticMotion) {
            p->age = age;
            const glm::vec3 position = particleLinearPositionAtAge(
                glm::vec3(p->posSpawn.x, p->posSpawn.y, p->posSpawn.z),
                glm::vec3(p->motionInitialVelocity.x,
                          p->motionInitialVelocity.y,
                          p->motionInitialVelocity.z),
                age);
            p->posScene = vector_float3{position.x, position.y, position.z};

            const glm::vec3 rotation = particleConstantAngularRotationAtAge(
                glm::vec3(p->motionInitialRotation.x,
                          p->motionInitialRotation.y,
                          p->motionInitialRotation.z),
                glm::vec3(p->angularVelocity.x,
                          p->angularVelocity.y,
                          p->angularVelocity.z),
                age,
                pobj.opAngularMovement);
            p->rotation = vector_float3{rotation.x, rotation.y, rotation.z};

            const float lifePos =
                (p->lifetime > 0.0f) ? (p->age / p->lifetime) : 1.0f;
            p->sizeScene = pobj.opSizeChange
                ? p->sizeSceneInit * sizeChangeMultiplier(lifePos, pobj)
                : p->sizeSceneInit;
            if (pobj.opOscillateSize && p->oscSizeFreq > 0.0f) {
                const float w = p->oscSizePhase + p->oscSizeFreq * p->age;
                const float osc = 0.5f + 0.5f * std::sin(w);
                p->sizeScene *= lerp1(
                    p->oscSizeScaleMin, p->oscSizeScaleMax, osc);
            }
            return;
        }

        const bool needsIntegratedWarmup =
            pobj.opMovement || pobj.opAngularMovement || pobj.opVortex ||
            pobj.opControlPointAttract || pobj.opTurbulenceContinuous ||
            pobj.opSizeChange || pobj.opOscillateSize;
        if (!needsIntegratedWarmup) {
            p->age = age;
            p->posScene.x += p->velScene.x * age;
            p->posScene.y += p->velScene.y * age;
            p->posScene.z += p->velScene.z * age;
            return;
        }

        float remaining = age;
        p->age = 0.0f;
        while (remaining > 0.0f && p->age < p->lifetime) {
            const float step = std::min(remaining, 1.0f / 30.0f);
            remaining -= step;
            p->age += step;
            vector_float3 movementPositionDelta{0.0f, 0.0f, 0.0f};
            bool movementIntegratedPosition = false;

            const float lifePos = (p->lifetime > 0.0f) ? (p->age / p->lifetime) : 1.0f;
            if (pobj.opSizeChange) {
                p->sizeScene = p->sizeSceneInit * sizeChangeMultiplier(lifePos, pobj);
            } else {
                p->sizeScene = p->sizeSceneInit;
            }
            if (pobj.opOscillateSize && p->oscSizeFreq > 0.0f) {
                const float w = p->oscSizePhase + p->oscSizeFreq * p->age;
                const float osc = 0.5f + 0.5f * std::sin(w);
                p->sizeScene *= lerp1(p->oscSizeScaleMin, p->oscSizeScaleMax, osc);
            }

            if (pobj.opMovement) {
                const float speedMul = std::max(0.0f, pobj.instanceSpeed);
                const glm::vec3 gravity = movementGravityToLocal(
                    pobj.gravity, pobj.usesWorldSpaceSimulation());
                const bool useWeDragDt =
                    glm::dot(gravity, gravity) > 1.0e-8f &&
                    pobj.hasExplicitSequenceMultiplier &&
                    pobj.sequenceMultiplier > 1.0f;
                const WEMovementStepSIMD movement = applyWeParticleMovement(
                    p->velScene, gravity, pobj.drag, speedMul, useWeDragDt, step);
                movementPositionDelta = movement.positionDelta;
                p->velScene = movement.velocity;
                movementIntegratedPosition = true;
            }

            if (pobj.opTurbulenceContinuous && p->turbOpSpeed > 0.0f) {
                const float pPhase = p->turbOpPhase;
                const float scale = pobj.turbOpScale;
                const float timeOffset = (particleTimeSeconds - remaining) * pobj.turbOpTimescale;
                const float nx = pPhase + (p->posScene.x * scale) + timeOffset;
                const float ny = pPhase + (p->posScene.y * scale) + timeOffset;
                const float nz = pPhase + (p->posScene.z * scale) + timeOffset;
                const float speedMul = std::max(0.0f, pobj.instanceSpeed);
                const float mag = p->turbOpSpeed * speedMul;
                glm::vec3 force(0.0f);
                if (pobj.turbOpMask.x != 0.0f) {
                    force.x = turbValueNoise3D(nx, ny, nz) * mag;
                }
                if (pobj.turbOpMask.y != 0.0f) {
                    force.y = turbValueNoise3D(
                        nx + 127.314f, ny + 311.732f, nz + 74.697f) * mag;
                }
                if (pobj.turbOpMask.z != 0.0f) {
                    force.z = turbValueNoise3D(
                        nx + 269.521f, ny + 183.367f, nz + 246.141f) * mag;
                }
                p->velScene.x += force.x * step;
                p->velScene.y += -force.y * step;
                p->velScene.z += force.z * step;
            }

            if (movementIntegratedPosition) {
                p->posScene.x += movementPositionDelta.x;
                p->posScene.y += movementPositionDelta.y;
                p->posScene.z += movementPositionDelta.z;
            } else {
                p->posScene.x += p->velScene.x * step;
                p->posScene.y += p->velScene.y * step;
                p->posScene.z += p->velScene.z * step;
            }
            if (pobj.opAngularMovement) {
                const glm::vec3 dragForce =
                    -pobj.angularDrag * glm::vec3(p->angularVelocity.x,
                                                  p->angularVelocity.y,
                                                  p->angularVelocity.z);
                const glm::vec3 totalAccel = dragForce + pobj.angularForce;
                p->angularVelocity.x += totalAccel.x * step;
                p->angularVelocity.y += totalAccel.y * step;
                p->angularVelocity.z += totalAccel.z * step;
            }
            p->rotation.x += p->angularVelocity.x * step;
            p->rotation.y += p->angularVelocity.y * step;
            p->rotation.z += p->angularVelocity.z * step;
        }
    };

    spParticleStateDetail.reset();
    static const bool kParticlePrewarm = envFlag("SCENE_PARTICLE_PREWARM", true);
    if (kParticlePrewarm && firstParticleFrame && !sys.didInitialPrewarm && timeSeconds > 0.0f) {
        Metal::OptionalSignpostScope spParticlePrewarm(
            signpostProfile, "particle.state.prewarm");
        sys.didInitialPrewarm = true;
        float warmSeconds = particleEnvFloat("SCENE_PARTICLE_PREWARM_SECONDS")
            .value_or(timeSeconds) * particleTimeRate;
        warmSeconds = std::clamp(warmSeconds, 0.0f,
                                 particleEnvFloat("SCENE_PARTICLE_PREWARM_MAX_SECONDS").value_or(8.0f));
        auto prewarmEmitter = [&](size_t emitterIndex, const SceneParticleObject::ParticleEmitter& emitter) {
            if (emitterIndex >= sys.emitterAccumulators.size()) return;
            if (emitterIndex >= sys.emitterInstantRemaining.size()) return;
            const float rate = std::max(0.0f, resolveEmitterRate(pobj, emitter));
            const float accumulated = rate * warmSeconds;
            const uint64_t emittedThroughWarm = (uint64_t)std::floor(accumulated);
            sys.emitterAccumulators[emitterIndex] =
                accumulated - (float)emittedThroughWarm;

            // Instantaneous particles are emitted at t=0. Advance them by the
            // full warm interval and let already-expired instances free their
            // slots before continuous events are reconstructed.
            const uint32_t instantaneous = sys.emitterInstantRemaining[emitterIndex];
            sys.emitterInstantRemaining[emitterIndex] = 0;
            for (uint32_t i = 0; i < std::min<uint32_t>(instantaneous, spawnCap); ++i) {
                prewarmSpawnedParticleToAge(spawnOneTracked(emitter), warmSeconds);
            }

            if (rate <= 0.0f || emittedThroughWarm == 0) return;
            const float authoredMaxLifetime = pobj.hasLifetimeRandom
                ? std::max(pobj.lifetimeMin, pobj.lifetimeMax) * pobj.instanceLifetime
                : pobj.instanceLifetime;
            const float relevantLifetime = std::max(0.01f, authoredMaxLifetime);
            const float relevantStartTime = std::max(0.0f, warmSeconds - relevantLifetime);
            const uint64_t emittedBeforeRelevantWindow =
                (uint64_t)std::floor(rate * relevantStartTime);
            uint64_t firstRelevantEmission = emittedBeforeRelevantWindow + 1u;
            if (emittedThroughWarm >= spawnCap) {
                firstRelevantEmission = std::max(
                    firstRelevantEmission,
                    emittedThroughWarm - (uint64_t)spawnCap + 1u);
            }
            for (uint64_t emission = firstRelevantEmission;
                 emission <= emittedThroughWarm;
                 ++emission) {
                const float emissionTime = (float)emission / rate;
                const float age = std::max(0.0f, warmSeconds - emissionTime);
                prewarmSpawnedParticleToAge(spawnOneTracked(emitter), age);
            }
        };
        if (!pobj.emitters.empty()) {
            for (size_t i = 0; i < pobj.emitters.size(); ++i) {
                prewarmEmitter(i, pobj.emitters[i]);
            }
        } else {
            SceneParticleObject::ParticleEmitter e;
            e.type = pobj.emitterType;
            e.rate = pobj.rate;
            e.origin = pobj.emitterOrigin;
            e.directions = pobj.emitterDirections;
            e.distanceMin = pobj.distanceMin;
            e.distanceMax = pobj.distanceMax;
            prewarmEmitter(0, e);
        }
    }

    // Emit particles (per-emitter accumulation, closer to Linux CParticle).
    spParticleStateDetail.emplace(signpostProfile, "particle.state.emit_accumulate");
    uint32_t emittedThisFrame = 0;
    auto emitForEmitter = [&](size_t emitterIndex, const SceneParticleObject::ParticleEmitter& emitter) {
        if (emitterIndex >= sys.emitterAccumulators.size()) return;
        if (emitterIndex >= sys.emitterInstantRemaining.size()) return;

        const float rate = std::max(0.0f, resolveEmitterRate(pobj, emitter));
        sys.emitterAccumulators[emitterIndex] += rate * dt;
        uint32_t toEmit = 0;
        if (sys.emitterAccumulators[emitterIndex] >= 1.0f) {
            toEmit = (uint32_t)std::floor(sys.emitterAccumulators[emitterIndex]);
            sys.emitterAccumulators[emitterIndex] -= (float)toEmit;
        }

        if (sys.emitterInstantRemaining[emitterIndex] > 0) {
            toEmit += sys.emitterInstantRemaining[emitterIndex];
            sys.emitterInstantRemaining[emitterIndex] = 0;
        }

        if (toEmit > 0) {
            toEmit = std::min<uint32_t>(toEmit, spawnCap);
            for (uint32_t i = 0; i < toEmit; ++i) spawnOne(emitter);
            emittedThisFrame += toEmit;
        }
    };

    // Debug/diagnostic: optionally force an initial burst at startTime to validate the render path quickly.
    if (forceBurst && !sys.didInitialBurst) {
        sys.didInitialBurst = true;
        uint32_t burstCount = std::min<uint32_t>(spawnCap, std::min<uint32_t>(spawnCap, 128u));
        SceneParticleObject::ParticleEmitter e;
        if (!pobj.emitters.empty()) {
            e = pobj.emitters.front();
        } else {
            e.type = pobj.emitterType;
            e.rate = pobj.rate;
            e.origin = pobj.emitterOrigin;
            e.directions = pobj.emitterDirections;
            e.distanceMin = pobj.distanceMin;
            e.distanceMax = pobj.distanceMax;
        }
        for (uint32_t i = 0; i < burstCount; ++i) spawnOne(e);
        emittedThisFrame += burstCount;
        if (doParticleLogThisFrame) {
            sLog.out("[Particle] FORCE_BURST name=", pobj.name, " id=", pobj.id, " burst=", burstCount);
        }
    }

    if (!pobj.emitters.empty()) {
        for (size_t i = 0; i < pobj.emitters.size(); ++i) {
            emitForEmitter(i, pobj.emitters[i]);
        }
    } else {
        // Fallback to legacy single-emitter fields.
        SceneParticleObject::ParticleEmitter e;
        e.type = pobj.emitterType;
        e.rate = pobj.rate;
        e.origin = pobj.emitterOrigin;
        e.directions = pobj.emitterDirections;
        e.distanceMin = pobj.distanceMin;
        e.distanceMax = pobj.distanceMax;
        emitForEmitter(0, e);
    }

    spParticleStateDetail.reset();
    spParticleState.reset();
    std::optional<Metal::OptionalSignpostScope> spParticleTextureMeta;
    spParticleTextureMeta.emplace(signpostProfile, "particle.texture_meta");

    // Setup texture & Spritesheet info BEFORE update loop (needed for frame logic)
    id<MTLTexture> tex0 = nil;
    if (!pobj.texture0.empty()) {
        tex0 = m_textures.tryLoadTexture(pobj.texture0, assets);
    }
    if (!tex0) tex0 = m_textures.whiteTexture();
    // Diagnostic: SCENE_ROPE_WHITETEX=1 forces white texture for rope ribbons
    // to isolate geometry/alpha issues from texture content.
    if (kRopeWhiteTex && pobj.rendererType == SceneParticleObject::RendererType::Rope) {
        tex0 = m_textures.whiteTexture();
    }
    
    const auto ss = pobj.texture0.empty() ? std::nullopt : m_textures.spritesheetInfo(pobj.texture0);
    const int ssCols = (ss.has_value()) ? std::max(0, ss->cols) : 0;
    const int ssRows = (ss.has_value()) ? std::max(0, ss->rows) : 0;
    const int ssFrames = (ss.has_value()) ? std::max(0, ss->frames) : 0;
    const float ssDuration = (ss.has_value()) ? std::max(0.0f, ss->duration) : 0.0f;
    const float ssFrameW = (ss.has_value() && ss->frameWidthPx > 0) ? (float)ss->frameWidthPx / std::max(1.0f, (float)tex0.width) : 0.0f;
    const float ssFrameH = (ss.has_value() && ss->frameHeightPx > 0) ? (float)ss->frameHeightPx / std::max(1.0f, (float)tex0.height) : 0.0f;
    
    // Texture Ratio: only apply if spritesheet (ssFrames > 1), otherwise 1.0 (strict alignment)
    float texRatio = 1.0f;
    if (ssFrames > 1) {
        if (ss.has_value() && ss->frameWidthPx > 0 && ss->frameHeightPx > 0) {
            texRatio = (float)ss->frameHeightPx / std::max(1.0f, (float)ss->frameWidthPx);
        } else if (ssCols > 0 && ssRows > 0) {
            const float frameW = (float)tex0.width / (float)ssCols;
            const float frameH = (float)tex0.height / (float)ssRows;
            texRatio = frameH / std::max(1.0f, frameW);
        } else {
            texRatio = (float)tex0.height / std::max(1.0f, (float)tex0.width);
        }
    }
    const float trailTextureRatio = (tex0 != nil)
                                        ? ((float)tex0.height / std::max(1.0f, (float)tex0.width))
                                        : 1.0f;
    spParticleTextureMeta.reset();
    std::optional<Metal::OptionalSignpostScope> spParticleSim;
    spParticleSim.emplace(signpostProfile, "particle.simulate");

    // Update
    if (dt > 0.0f) {
        for (auto& p : sys.particles) {
            if (p.age >= p.lifetime) continue;
            p.age += dt;
            vector_float3 movementPositionDelta{0.0f, 0.0f, 0.0f};
            bool movementIntegratedPosition = false;

            const float lifePos = (p.lifetime > 0.0f) ? (p.age / p.lifetime) : 1.0f;

            if (pobj.opSizeChange) {
                // IDA-verified (case 4 of operator apply dispatcher at
                // sub_1401F62C0).  Formula:
                //   t = clamp((lifePos - startTime) / (endTime - startTime), 0, 1)
                //   multiplier = startValue + (endValue - startValue) * t
                //   size = initial * multiplier
                // So lifePos < startTime  → multiplier = startValue
                //    lifePos > endTime    → multiplier = endValue
                // Reverted the earlier "full size before startTime"
                // interpretation which was inconsistent with WE — per
                // the real operator apply path, vapor0 particles DO
                // start at 0.2 × base size from birth.
                p.sizeScene = p.sizeSceneInit * sizeChangeMultiplier(lifePos, pobj);
            } else {
                p.sizeScene = p.sizeSceneInit;
            }
            if (pobj.opOscillateSize && p.oscSizeFreq > 0.0f) {
                const float w = p.oscSizePhase + p.oscSizeFreq * p.age;
                const float osc = 0.5f + 0.5f * std::sin(w);
                p.sizeScene *= lerp1(p.oscSizeScaleMin, p.oscSizeScaleMax, osc);
            }

            if (useAnalyticMotion) {
                const glm::vec3 position = particleLinearPositionAtAge(
                    glm::vec3(p.posSpawn.x, p.posSpawn.y, p.posSpawn.z),
                    glm::vec3(p.motionInitialVelocity.x,
                              p.motionInitialVelocity.y,
                              p.motionInitialVelocity.z),
                    p.age);
                p.posScene = vector_float3{position.x, position.y, position.z};

                const glm::vec3 rotation = particleConstantAngularRotationAtAge(
                    glm::vec3(p.motionInitialRotation.x,
                              p.motionInitialRotation.y,
                              p.motionInitialRotation.z),
                    glm::vec3(p.angularVelocity.x,
                              p.angularVelocity.y,
                              p.angularVelocity.z),
                    p.age,
                    pobj.opAngularMovement);
                p.rotation = vector_float3{rotation.x, rotation.y, rotation.z};
            } else {
            auto applyControlPointAttract = [&](const SceneParticleObject::ControlPointAttractOp& op) {
                if (op.scale == 0.0f) return;
                glm::vec3 target = op.origin;
                if (op.controlPoint >= 0 && op.controlPoint < (int)controlPointsLocal.size()) {
                    target += controlPointsLocal[(size_t)op.controlPoint];
                }
                const glm::vec3 cur(p.posScene.x, p.posScene.y, p.posScene.z);
                const glm::vec3 d = target - cur;
                const float dist = glm::length(d);
                const float threshold = std::max(0.0f, op.threshold);
                if (dist > 0.001f && (threshold <= 0.0f || dist < threshold)) {
                    const glm::vec3 dir = (dist > 1e-4f) ? (d / dist) : glm::vec3(0.0f);
                    const float accel = op.scale;
                    p.velScene.x += (float)(dir.x * accel * dt);
                    p.velScene.y += (float)(dir.y * accel * dt);
                    p.velScene.z += (float)(dir.z * accel * dt);
                    if (accel > 0.0f && threshold > 0.0f && dist < threshold * 0.1f) {
                        const float dampingFactor = 1.0f - (dist / (threshold * 0.1f)) * 0.75f;
                        p.velScene *= (1.0f - dampingFactor * dt);
                    }
                }
            };

            // controlpoint attract: execute every authored op in order.  Some
            // WE presets (over_seas birds) stack multiple attractors; keeping
            // only the last one pins the flock to a single off-screen point.
            if (pobj.opControlPointAttract) {
                if (!pobj.controlPointAttractOps.empty()) {
                    for (const auto& op : pobj.controlPointAttractOps) {
                        applyControlPointAttract(op);
                    }
                } else if (pobj.controlPointScale != 0.0f) {
                    SceneParticleObject::ControlPointAttractOp op;
                    op.controlPoint = pobj.controlPoint;
                    op.origin = pobj.controlPointOrigin;
                    op.scale = pobj.controlPointScale;
                    op.threshold = pobj.controlPointThreshold;
                    applyControlPointAttract(op);
                }
            }

            if (pobj.opMovement) {
                const float speedMul = std::max(0.0f, pobj.instanceSpeed);
                const glm::vec3 gravity = movementGravityToLocal(
                    pobj.gravity, pobj.usesWorldSpaceSimulation());
                const bool useWeDragDt =
                    glm::dot(gravity, gravity) > 1.0e-8f &&
                    pobj.hasExplicitSequenceMultiplier &&
                    pobj.sequenceMultiplier > 1.0f;
                const WEMovementStepSIMD movement = applyWeParticleMovement(
                    p.velScene, gravity, pobj.drag, speedMul, useWeDragDt, dt);
                movementPositionDelta = movement.positionDelta;
                p.velScene = movement.velocity;
                movementIntegratedPosition = true;
            }

            if (pobj.opVortex) {
                auto applyVortex = [&](const SceneParticleObject::VortexOp& op) {
                    // Matches the legacy CParticle vortex operator: add a
                    // tangential velocity around a control-point-relative center.
                    // Audio-modulated vortex exists upstream, but without an
                    // audio amplitude source WE skips it when audio mode is set.
                    if (op.audioProcessingMode > 0) return;

                    glm::vec3 axis = op.axis;
                    if (glm::length(axis) > 0.0f) {
                        axis = glm::normalize(axis);
                    } else {
                        axis = glm::vec3(0.0f, 0.0f, 1.0f);
                    }

                    glm::vec3 center = op.offset;
                    if (op.controlPoint >= 0 && op.controlPoint < (int)controlPointsLocal.size()) {
                        center += controlPointsLocal[(size_t)op.controlPoint];
                    }

                    const glm::vec3 cur(p.posScene.x, p.posScene.y, p.posScene.z);
                    const glm::vec3 toParticle = cur - center;
                    glm::vec3 direct = -glm::cross(axis, toParticle);
                    const float directLen = glm::length(direct);
                    if (directLen <= 0.001f) return;
                    direct /= directLen;

                    const float distance = glm::length(toParticle);
                    const float disMid = op.distanceOuter - op.distanceInner + 0.1f;
                    float speed = 0.0f;
                    if (disMid < 0.0f || distance < op.distanceInner) {
                        speed = op.speedInner;
                    } else if (distance > op.distanceOuter) {
                        speed = op.speedOuter;
                    } else {
                        const float t = (distance - op.distanceInner) / disMid;
                        speed = lerp1(op.speedInner, op.speedOuter, t);
                    }

                    p.velScene.x += direct.x * speed * dt;
                    p.velScene.y += direct.y * speed * dt;
                    p.velScene.z += direct.z * speed * dt;
                };

                for (const auto& op : pobj.vortexOps) {
                    applyVortex(op);
                }
            }

            // Per-frame `turbulence` OPERATOR.  Each particle has a phase
            // and a random speed assigned at spawn.  We advance the phase
            // by dt*timescale and use it to seed a smooth pseudo-random
            // direction (sin/cos of the phase at differing frequencies),
            // mask off disabled axes (mask 1=on, 0=off), then add to
            // velocity scaled by speed*scale*dt.  Y is flipped to match
            // our centered Y-up world convention.  Long_island sparks
            // declare {speed:100-150, scale:0.002, mask:"1 0 0"} → only
            // X-axis perturbation, magnitude up to 100*0.002=0.2 per
            // second — a very subtle ongoing wobble that combined with
            // gravity (-50 X) produces visible spark drift trajectories.
            // `turbulence` OPERATOR — IDA-faithful per-frame noise-driven
            // force along masked axes.  Replaces earlier trig-based cheat.
            // See the turbValueNoise3D block above for the decode reference.
            //
            // IDA formula (sub_1401F62C0 case 13):
            //     input.xyz = (pos.xyz + phase + time · timescale) · scale
            //     for each axis with mask[axis] != 0:
            //         force[axis] = noise(input shifted per-axis) · speed
            //     vel += force · dt
            //
            // Mask is BINARY (any non-zero enables the axis); WE also scales
            // force by scale, applied as a spatial frequency of the noise
            // input — we do NOT additionally multiply magnitude by scale, so
            // e.g. ember_glow with scale=0.002 / speedmin=100 / speedmax=150
            // gets low-frequency noise + full-magnitude ~100–150 u/s force.
            if (pobj.opTurbulenceContinuous && p.turbOpSpeed > 0.0f) {
                // IDA case 14 of sub_1401F62C0 (the turbulence operator;
                // case 13 is actually controlpointattract damping):
                //     v190 = particle_phase · cfg[+0x80] + global_time_term
                //     v192 = (v190 + pos.x) · scale
                //     ... (similar for y, z)
                // The per-particle phase is added as an INDEPENDENT
                // noise-position offset, NOT multiplied by `scale`.  This
                // is what gives each spark a distinct noise sample even
                // when scale is tiny (ember_small: scale=0.002).  Our
                // earlier formula `(pos + phase) · scale` collapsed the
                // phase into a 0.01-wide noise window that all sparks
                // shared — producing a tight column instead of scatter.
                const float pPhase = p.turbOpPhase;  // 0..phasemax
                const float scale = pobj.turbOpScale;
                const float timeOffset = particleTimeSeconds * pobj.turbOpTimescale;
                const float nx = pPhase + (p.posScene.x * scale) + timeOffset;
                const float ny = pPhase + (p.posScene.y * scale) + timeOffset;
                const float nz = pPhase + (p.posScene.z * scale) + timeOffset;
                const float speedMul = std::max(0.0f, pobj.instanceSpeed);
                const float mag = p.turbOpSpeed * speedMul;

                glm::vec3 force(0.0f);
                if (pobj.turbOpMask.x != 0.0f) {
                    force.x = turbValueNoise3D(nx, ny, nz) * mag;
                }
                if (pobj.turbOpMask.y != 0.0f) {
                    // Shift noise sampling for Y so it's decorrelated from X.
                    // These offsets are arbitrary constants (large, irrational
                    // prime-ish floats) that place the Y sample in a different
                    // noise-domain region.
                    force.y = turbValueNoise3D(
                        nx + 127.314f, ny + 311.732f, nz + 74.697f) * mag;
                }
                if (pobj.turbOpMask.z != 0.0f) {
                    force.z = turbValueNoise3D(
                        nx + 269.521f, ny + 183.367f, nz + 246.141f) * mag;
                }
                p.velScene.x += force.x * dt;
                p.velScene.y += -force.y * dt;  // scene Y is flipped
                p.velScene.z += force.z * dt;
            }

            if (movementIntegratedPosition) {
                p.posScene.x += movementPositionDelta.x;
                p.posScene.y += movementPositionDelta.y;
                p.posScene.z += movementPositionDelta.z;
            } else {
                p.posScene.x += p.velScene.x * dt;
                p.posScene.y += p.velScene.y * dt;
                p.posScene.z += p.velScene.z * dt;
            }
            // Coherent streamline for rope smoke: snap this particle onto the
            // shared age-parameterized noise ribbon so the whole column reads
            // as one smooth, naturally-morphing plume instead of independently
            // integrated particles.  Default on; SCENE_ROPE_STREAMLINE=0 falls
            // back to the per-particle spawn-velocity noise writhe above.
            // Optional coherent streamline (per-frame position snap onto a
            // shared age-parameterized ribbon).  It renders correctly headless
            // but reads STRAIGHT in the live GUI path (posScene is curved per
            // SCENE_ROPE_DEBUG, yet the GUI rope draws straight — unresolved
            // GUI-vs-headless render difference).  So it's DEFAULT OFF; the
            // smoke uses the per-particle spawn-velocity noise writhe above,
            // which the user confirmed curves correctly in the live app.
            if (pobj.rendererType == SceneParticleObject::RendererType::Rope &&
                pobj.hasTurbulentVelocityRandom && pobj.turbulentOffset == 0.0f &&
                p.turbulentSpeed > 0.0f &&
                envFlag("SCENE_ROPE_STREAMLINE", false)) {
                const float instSpeedMul = std::max(0.0f, pobj.instanceSpeed);
                const float v = p.turbulentSpeed * instSpeedMul;
                const float tWarp = particleTimeSeconds * std::max(0.0f, pobj.turbulentTimescale) +
                                    p.turbulentPhase;
                glm::vec3 stream = coherentRopeStreamlineOffset(p.age, tWarp, v);
                auto envF = [](const char* n, float d) {
                    const char* s = ::getenv(n);
                    return s ? std::strtof(s, nullptr) : d;
                };
                stream.x *= envF("SCENE_ROPE_WRITHE_AMP", 2.5f);
                p.posScene.x = p.posSpawn.x + stream.x;
                p.posScene.y = p.posSpawn.y + stream.y;
                p.posScene.z = p.posSpawn.z;
            }

            if (pobj.opAngularMovement) {
                const glm::vec3 dragForce = -pobj.angularDrag * glm::vec3(p.angularVelocity.x, p.angularVelocity.y, p.angularVelocity.z);
                const glm::vec3 totalAccel = dragForce + pobj.angularForce;
                p.angularVelocity.x += totalAccel.x * dt;
                p.angularVelocity.y += totalAccel.y * dt;
                p.angularVelocity.z += totalAccel.z * dt;

                p.rotation.x += p.angularVelocity.x * dt;
                p.rotation.y += p.angularVelocity.y * dt;
                p.rotation.z += p.angularVelocity.z * dt;

                const float pi = 3.14159265359f;
                const float twoPi = 6.28318530718f;
                while (p.rotation.x > pi) p.rotation.x -= twoPi;
                while (p.rotation.x < -pi) p.rotation.x += twoPi;
                while (p.rotation.y > pi) p.rotation.y -= twoPi;
                while (p.rotation.y < -pi) p.rotation.y += twoPi;
                while (p.rotation.z > pi) p.rotation.z -= twoPi;
                while (p.rotation.z < -pi) p.rotation.z += twoPi;
            } else {
                p.rotation.x += p.angularVelocity.x * dt;
                p.rotation.y += p.angularVelocity.y * dt;
                p.rotation.z += p.angularVelocity.z * dt;
            }
            }
            
            updateParticleSpritesheetFrame(p.age,
                                           p.lifetime,
                                           pobj.animationMode,
                                           pobj.sequenceMultiplier,
                                           pobj.hasExplicitSequenceMultiplier,
                                           ssFrames,
                                           ssDuration,
                                           p.frame,
                                           p.frameTimer);

            for (size_t childIndex = 0; childIndex < p.childParticles.size() && childIndex < pobj.children.size(); ++childIndex) {
                auto& childState = p.childParticles[childIndex];
                if (!childState.enabled) continue;
                const auto& childDecl = pobj.children[childIndex];
                if (!childRunsWithParent(childDecl)) continue;
                if (!childDecl.definition) continue;
                const auto& childObj = *childDecl.definition;
                if (childObj.rendererType != SceneParticleObject::RendererType::Sprite) continue;

                const uint32_t childCap = effectiveChildMaxCount(childDecl, childObj, pobj);
                if (childCap == 0u) {
                    childState.instances.clear();
                    continue;
                }

                childState.instances.erase(
                    std::remove_if(childState.instances.begin(), childState.instances.end(),
                                   [](const SceneRenderer::ParticleCPU::ChildCPU::Instance& inst) {
                                       return inst.age >= inst.lifetime;
                                   }),
                    childState.instances.end());

                const SceneParticleObject::ParticleEmitter* childEmitter = nullptr;
                if (!childObj.emitters.empty()) childEmitter = &childObj.emitters.front();
                SceneParticleObject::ParticleEmitter fallbackEmitter;
                if (!childEmitter) {
                    fallbackEmitter.type = childObj.emitterType;
                    fallbackEmitter.rate = childObj.rate;
                    fallbackEmitter.origin = childObj.emitterOrigin;
                    fallbackEmitter.directions = childObj.emitterDirections;
                    fallbackEmitter.distanceMin = childObj.distanceMin;
                    fallbackEmitter.distanceMax = childObj.distanceMax;
                    childEmitter = &fallbackEmitter;
                }

                const float childRate = std::max(0.0f, resolveEmitterRate(childObj, *childEmitter));
                childState.emitterAccumulator += childRate * dt;
                uint32_t toEmit = 0;
                if (childState.emitterAccumulator >= 1.0f) {
                    toEmit = (uint32_t)std::floor(childState.emitterAccumulator);
                    childState.emitterAccumulator -= (float)toEmit;
                }
                if (childState.emitterInstantRemaining > 0) {
                    toEmit += childState.emitterInstantRemaining;
                    childState.emitterInstantRemaining = 0;
                }

                for (uint32_t emitIndex = 0;
                     emitIndex < toEmit && childState.instances.size() < (size_t)childCap;
                     ++emitIndex) {
                    SceneParticleRandom& childRng = childState.rng;
                    SceneRenderer::ParticleCPU::ChildCPU::Instance inst;

                    float childSizeBase = 20.0f;
                    if (childObj.hasSizeRandom) {
                        const float rt = rand01(childRng);
                        const float exp = std::max(0.0001f, childObj.sizeExponent);
                        const float adjusted = std::pow(rt, exp);
                        childSizeBase = std::max(0.0f, childObj.sizeMin + adjusted * (childObj.sizeMax - childObj.sizeMin));
                    }
                    inst.sizeScene = childSizeBase * childObj.instanceSize * pobj.instanceSize;
                    inst.sizeSceneInit = inst.sizeScene;

                    const float childLifeBase = childObj.hasLifetimeRandom
                                                    ? std::max(0.01f, randRange(childRng, childObj.lifetimeMin, childObj.lifetimeMax))
                                                    : 1.0f;
                    inst.lifetime = childLifeBase * childObj.instanceLifetime * pobj.instanceLifetime;
                    if (inst.lifetime <= 0.0f) {
                        childState.respawnCount++;
                        continue;
                    }
                    inst.age = 0.0f;
                    inst.spawnSeed = childRng.seedWord() ^ 0xa511e9b3u;
                    childState.respawnCount++;

                    const float childAlphaBase = sampleAlphaBase(childRng, childObj);
                    inst.baseAlpha = clamp01(childAlphaBase * childObj.instanceAlpha * pobj.instanceAlpha);
                    inst.baseAlphaInit = inst.baseAlpha;

                    glm::vec3 childColorBase(1.0f);
                    if (childObj.hasColorRandom) {
                        if (kColorRandomSingleT) {
                            const float t = rand01(childRng);
                            childColorBase = glm::mix(childObj.colorMin, childObj.colorMax, t);
                        } else {
                            childColorBase = randRange3(childRng, childObj.colorMin, childObj.colorMax);
                        }
                    }
                    // Inherit the PARENT's instanceColorN + objectColor in
                    // addition to the child's own (which is usually 1).  WE
                    // child particles are tinted by their parent's editor
                    // "颜色" / instanceoverride.colorn — without this fold
                    // the long_island campfire halo (parent 大型 colorn
                    // #FB3D2C) renders as the child's warm-white colorrandom
                    // instead of the authored red-orange glow.
                    const glm::vec3 childColorMod =
                        childColorBase *
                        particleInstanceColorNForShader(childObj) *
                        childObj.objectColor *
                        particleInstanceColorNForShader(pobj) *
                        pobj.objectColor *
                        std::max(0.0f, childObj.instanceBrightness) *
                        std::max(0.0f, pobj.instanceBrightness);
                    inst.color = vector_float4{
                        (float)childColorMod.r,
                        (float)childColorMod.g,
                        (float)childColorMod.b,
                        1.0f
                    };

                    if (childObj.hasRotationRandom) {
                        const glm::vec3 childRot = randRange3(childRng, childObj.rotationMin, childObj.rotationMax);
                        inst.rotation = vector_float3{childRot.x, childRot.y, childRot.z};
                    } else {
                        // Child particle systems follow the same default as
                        // parent systems: no implicit random rotation.
                        inst.rotation = vector_float3{0.0f, 0.0f, 0.0f};
                    }
                    if (childObj.hasAngularVelocityRandom) {
                        const glm::vec3 childAngularVel = randRange3(childRng, childObj.angularVelocityMin, childObj.angularVelocityMax);
                        inst.angularVelocity = vector_float3{childAngularVel.x, childAngularVel.y, childAngularVel.z};
                    } else {
                        inst.angularVelocity = vector_float3{0.0f, 0.0f, 0.0f};
                    }

                    if (childObj.opOscillatePosition) {
                        const float childOscRand = rand01(childRng);
                        inst.oscPosPhase = lerp1(childObj.oscPosPhaseMin, childObj.oscPosPhaseMax, childOscRand);
                        inst.oscPosFreq = lerp1(childObj.oscPosFreqMin, childObj.oscPosFreqMax, childOscRand);
                        inst.oscPosScale = lerp1(childObj.oscPosScaleMin, childObj.oscPosScaleMax, childOscRand);
                    } else {
                        inst.oscPosPhase = 0.0f;
                        inst.oscPosFreq = 0.0f;
                        inst.oscPosScale = 0.0f;
                    }
                    if (childObj.opOscillateAlpha) {
                        const float childAlphaOscRand = rand01(childRng);
                        inst.oscAlphaPhase = lerp1(childObj.oscAlphaPhaseMin, childObj.oscAlphaPhaseMax, childAlphaOscRand);
                        inst.oscAlphaFreq = lerp1(childObj.oscAlphaFreqMin, childObj.oscAlphaFreqMax, childAlphaOscRand);
                    } else {
                        inst.oscAlphaPhase = 0.0f;
                        inst.oscAlphaFreq = 0.0f;
                    }
                    inst.oscAlphaScaleMin = childObj.oscAlphaScaleMin;
                    inst.oscAlphaScaleMax = childObj.oscAlphaScaleMax;
                    if (childObj.opOscillateSize) {
                        const float childSizeOscRand = rand01(childRng);
                        inst.oscSizePhase = lerp1(childObj.oscSizePhaseMin, childObj.oscSizePhaseMax, childSizeOscRand);
                        inst.oscSizeFreq = lerp1(childObj.oscSizeFreqMin, childObj.oscSizeFreqMax, childSizeOscRand);
                    } else {
                        inst.oscSizePhase = 0.0f;
                        inst.oscSizeFreq = 0.0f;
                    }
                    inst.oscSizeScaleMin = childObj.oscSizeScaleMin;
                    inst.oscSizeScaleMax = childObj.oscSizeScaleMax;

                    glm::vec3 childLocalPos(childEmitter->origin.x, childEmitter->origin.y, childEmitter->origin.z);
                    if (childEmitter->type == SceneParticleObject::EmitterType::SphereRandom) {
                        const float r0 = childEmitter->distanceMin.x;
                        const float r1 = childEmitter->distanceMax.x;
                        const float rr = randRange(childRng, std::min(r0, r1), std::max(r0, r1));
                        glm::vec3 off(0.0f);
                        bool found = false;
                        for (int tries = 0; tries < 10; ++tries) {
                            const float theta = rand01(childRng) * 6.28318530718f;
                            const float phi = rand01(childRng) * 3.14159265359f;
                            glm::vec3 dir(std::sin(phi) * std::cos(theta),
                                          std::sin(phi) * std::sin(theta),
                                          std::cos(phi));
                            const glm::vec3 masked = glm::vec3(dir.x * childEmitter->directions.x,
                                                               dir.y * childEmitter->directions.y,
                                                               dir.z * childEmitter->directions.z);
                            const float len = glm::length(masked);
                            if (len > 0.001f) {
                                off = glm::normalize(masked) * rr;
                                found = true;
                                break;
                            }
                        }
                        if (!found) off = glm::vec3(0.0f, 1.0f, 0.0f) * rr;
                        childLocalPos += off;
                    } else if (childEmitter->type == SceneParticleObject::EmitterType::BoxRandom) {
                        // Symmetric WE convention — see parent boxrandom block.
                        const glm::vec3 childOff = kBoxRandomMinMaxProbe
                            ? glm::vec3(randRange(childRng, childEmitter->distanceMin.x, childEmitter->distanceMax.x),
                                        randRange(childRng, childEmitter->distanceMin.y, childEmitter->distanceMax.y),
                                        randRange(childRng, childEmitter->distanceMin.z, childEmitter->distanceMax.z))
                            : glm::vec3(randRange(childRng, -childEmitter->distanceMax.x + childEmitter->distanceMin.x, childEmitter->distanceMax.x),
                                        randRange(childRng, -childEmitter->distanceMax.y + childEmitter->distanceMin.y, childEmitter->distanceMax.y),
                                        randRange(childRng, -childEmitter->distanceMax.z + childEmitter->distanceMin.z, childEmitter->distanceMax.z));
                        childLocalPos += childOff * childEmitter->directions;
                    }
                    // Most additive halo children in campfire/ember presets
                    // intentionally accumulate at the parent's spawn point.
                    // RopeTrail projectiles are different: their glow is an
                    // event-follow head halo and must keep following the
                    // gravity-bent parent drop.
                    const bool anchorAtSpawn = (childObj.blendingMode == 3) &&
                        (childObj.texture0.find("particle/halo") != std::string::npos) &&
                        (pobj.rendererType != SceneParticleObject::RendererType::RopeTrail);
                    const bool followsParent =
                        childDecl.type == SceneParticleObject::ChildType::EventFollow &&
                        !anchorAtSpawn;
                    const glm::vec3 parentPos = anchorAtSpawn
                        ? glm::vec3(p.posSpawn.x, p.posSpawn.y, p.posSpawn.z)
                        : glm::vec3(p.posScene.x, p.posScene.y, p.posScene.z);
                    const glm::vec3 childScenePos = parentPos + childLocalPos;
                    inst.posScene = vector_float3{childScenePos.x, childScenePos.y, childScenePos.z};
                    inst.followParent = followsParent;
                    inst.followOffsetScene = vector_float3{childLocalPos.x, childLocalPos.y, childLocalPos.z};

                    glm::vec3 childVel(0.0f);
                    {
                        const glm::vec3 offset = childLocalPos - glm::vec3(childEmitter->origin.x,
                                                                           childEmitter->origin.y,
                                                                           childEmitter->origin.z);
                        glm::vec3 dir = (glm::length(offset) > 1e-4f) ? glm::normalize(offset) : glm::vec3(0.0f, 1.0f, 0.0f);
                        if (!kEmitterVelocityNoDirMult) {
                            dir *= childEmitter->directions;
                        }
                        const float sp = randRange(childRng,
                                                   std::min(childEmitter->speedMin, childEmitter->speedMax),
                                                   std::max(childEmitter->speedMin, childEmitter->speedMax));
                        childVel = dir * sp;
                    }
                    if (childObj.hasVelocityRandom) {
                        const glm::vec3 add = randRange3(childRng, childObj.velocityMin, childObj.velocityMax);
                        childVel += glm::vec3(add.x, add.y, add.z) *
                                    std::max(0.0f, childObj.instanceSpeed * pobj.instanceSpeed);
                    }
                    if ((childDecl.type == SceneParticleObject::ChildType::EventFollow ||
                         childDecl.type == SceneParticleObject::ChildType::Unknown) &&
                        !anchorAtSpawn && !followsParent) {
                        childVel += glm::vec3(p.velScene.x, p.velScene.y, p.velScene.z);
                    }
                    inst.velScene = vector_float3{childVel.x, childVel.y, childVel.z};
                    inst.frame = 0.0f;
                    inst.frameTimer = (childObj.animationMode == 2) ? rand01(childRng) : 0.0f;

                    childState.instances.push_back(inst);
                }

                const auto childSs = childObj.texture0.empty() ? std::nullopt : m_textures.spritesheetInfo(childObj.texture0);
                const int childSsFrames = (childSs.has_value()) ? std::max(0, childSs->frames) : 0;
                const float childSsDuration = (childSs.has_value()) ? std::max(0.0f, childSs->duration) : 0.0f;

                for (auto& inst : childState.instances) {
                    if (inst.age >= inst.lifetime) continue;
                    inst.age += dt;
                    if (inst.age >= inst.lifetime) continue;
                    vector_float3 movementPositionDelta{0.0f, 0.0f, 0.0f};
                    bool movementIntegratedPosition = false;

                    const float childLifePos = (inst.lifetime > 0.0f) ? (inst.age / inst.lifetime) : 1.0f;
                    if (childObj.opSizeChange) {
                        inst.sizeScene = inst.sizeSceneInit * sizeChangeMultiplier(childLifePos, childObj);
                    } else {
                        inst.sizeScene = inst.sizeSceneInit;
                    }
                    if (childObj.opOscillateSize && inst.oscSizeFreq > 0.0f) {
                        const float w = inst.oscSizePhase + inst.oscSizeFreq * inst.age;
                        const float osc = 0.5f + 0.5f * std::sin(w);
                        inst.sizeScene *= lerp1(inst.oscSizeScaleMin, inst.oscSizeScaleMax, osc);
                    }

                    if (childObj.opMovement) {
                        const float speedMul = std::max(0.0f, childObj.instanceSpeed * pobj.instanceSpeed);
                        const glm::vec3 gravity =
                            movementGravityToLocal(
                                childObj.gravity,
                                childObj.usesWorldSpaceSimulation());
                        const bool useWeDragDt =
                            glm::dot(gravity, gravity) > 1.0e-8f &&
                            childObj.hasExplicitSequenceMultiplier &&
                            childObj.sequenceMultiplier > 1.0f;
                        const WEMovementStepSIMD movement = applyWeParticleMovement(
                            inst.velScene, gravity, childObj.drag, speedMul, useWeDragDt, dt);
                        movementPositionDelta = movement.positionDelta;
                        inst.velScene = movement.velocity;
                        movementIntegratedPosition = true;
                    }

                    if (inst.followParent) {
                        inst.followOffsetScene.x += movementIntegratedPosition
                            ? movementPositionDelta.x : inst.velScene.x * dt;
                        inst.followOffsetScene.y += movementIntegratedPosition
                            ? movementPositionDelta.y : inst.velScene.y * dt;
                        inst.followOffsetScene.z += movementIntegratedPosition
                            ? movementPositionDelta.z : inst.velScene.z * dt;
                        inst.posScene.x = p.posScene.x + inst.followOffsetScene.x;
                        inst.posScene.y = p.posScene.y + inst.followOffsetScene.y;
                        inst.posScene.z = p.posScene.z + inst.followOffsetScene.z;
                    } else {
                        inst.posScene.x += movementIntegratedPosition
                            ? movementPositionDelta.x : inst.velScene.x * dt;
                        inst.posScene.y += movementIntegratedPosition
                            ? movementPositionDelta.y : inst.velScene.y * dt;
                        inst.posScene.z += movementIntegratedPosition
                            ? movementPositionDelta.z : inst.velScene.z * dt;
                    }

                    if (childObj.opAngularMovement) {
                        const glm::vec3 dragForce = -childObj.angularDrag * glm::vec3(inst.angularVelocity.x, inst.angularVelocity.y, inst.angularVelocity.z);
                        const glm::vec3 totalAccel = dragForce + childObj.angularForce;
                        inst.angularVelocity.x += totalAccel.x * dt;
                        inst.angularVelocity.y += totalAccel.y * dt;
                        inst.angularVelocity.z += totalAccel.z * dt;
                    }
                    inst.rotation.x += inst.angularVelocity.x * dt;
                    inst.rotation.y += inst.angularVelocity.y * dt;
                    inst.rotation.z += inst.angularVelocity.z * dt;

                    updateParticleSpritesheetFrame(inst.age,
                                                   inst.lifetime,
                                                   childObj.animationMode,
                                                   childObj.sequenceMultiplier,
                                                   childObj.hasExplicitSequenceMultiplier,
                                                   childSsFrames,
                                                   childSsDuration,
                                                   inst.frame,
                                                   inst.frameTimer);
                }
            }
        }
    }
    spParticleSim.reset();

    // Original RopeTrail sampling is a system-wide fixed-size ring, not an
    // exact per-particle `age-length` window. IDA sub_1401975D0 stores
    // interval=length/segments; sub_1401E78B0 subtracts dt from one timer and,
    // when it expires, resets it to that interval while snapshotting every
    // live particle. Store those authored snapshots directly on each particle;
    // retaining and searching up to 512 per-frame trajectory points was both
    // redundant and extremely expensive for Miku's two 1000-particle systems.
    float ropeTrailPhase = 0.0f;
    float ropeTrailSampleInterval = 0.0f;
    if (pobj.rendererType == SceneParticleObject::RendererType::RopeTrail) {
        const int segmentCapacity = std::clamp(pobj.trailSegments, 2, 32);
        ropeTrailSampleInterval =
            std::max(0.001f, pobj.trailLength) / (float)segmentCapacity;
        const bool samplingContractChanged =
            std::abs(sys.ropeTrailSampleInterval - ropeTrailSampleInterval) > 1.0e-6f;
        if (firstParticleFrame || samplingContractChanged) {
            sys.ropeTrailSampleTimer = 0.0f;
            sys.ropeTrailSampleInterval = ropeTrailSampleInterval;
            sys.ropeTrailSampleTimes.clear();
            for (auto& particle : sys.particles) {
                particle.trailHistory.clear();
            }
        }
        sys.ropeTrailSampleTimer -= std::max(0.0f, dt);
        if (sys.ropeTrailSampleTimer <= 0.0f) {
            // The original resets rather than carrying an overshoot, so a
            // coarse/irregular frame cannot generate multiple history ticks.
            sys.ropeTrailSampleTimer = ropeTrailSampleInterval;
            sys.ropeTrailSampleTimes.push_back(particleTimeSeconds);
            if (sys.ropeTrailSampleTimes.size() > (size_t)segmentCapacity) {
                sys.ropeTrailSampleTimes.erase(
                    sys.ropeTrailSampleTimes.begin(),
                    sys.ropeTrailSampleTimes.end() - (ptrdiff_t)segmentCapacity);
            }
            for (auto& particle : sys.particles) {
                if (particle.age >= particle.lifetime) continue;
                auto& history = particle.trailHistory;
                history.push_back({particle.posScene, particleTimeSeconds});
                if (history.size() > (size_t)segmentCapacity) {
                    history.erase(
                        history.begin(),
                        history.end() - (ptrdiff_t)segmentCapacity);
                }
            }
        }
        ropeTrailPhase = std::clamp(
            1.0f - sys.ropeTrailSampleTimer / ropeTrailSampleInterval,
            0.0f, 1.0f);
    } else if (!sys.ropeTrailSampleTimes.empty() ||
               sys.ropeTrailSampleInterval != 0.0f) {
        sys.ropeTrailSampleTimer = 0.0f;
        sys.ropeTrailSampleInterval = 0.0f;
        sys.ropeTrailSampleTimes.clear();
    }

    std::optional<Metal::OptionalSignpostScope> spParticleBuild;
    std::optional<Metal::OptionalSignpostScope> spParticleBuildDetail;
    spParticleBuild.emplace(signpostProfile, "particle.build_vertices");
    spParticleBuildDetail.emplace(signpostProfile, "particle.build.setup");

    // Rope particles use a dedicated vertex layout (genericropeparticle.vert)
    // with spline control points for smooth cross-segment tangents.  Other
    // renderer types (Sprite, SpriteTrail, RopeTrail) stay on the existing
    // genericparticle path.
    const bool useRopeShader = useWEParticles && useTrail &&
                                pobj.rendererType == SceneParticleObject::RendererType::Rope &&
                                ropeSplineEnabled();
    // Per-object vertex scratch reused across frames and objects.  The render
    // path is single-threaded and each object's scratch is fully consumed into
    // its own sys.instanceBuffer (memcpy below) before the next object is
    // processed, so a single shared buffer is safe.  static thread_local keeps
    // the heap allocation alive across frames — the hot path does no per-frame
    // malloc/free; clear() resets size while retaining capacity.
    struct SpriteDrawBatch {
        const SceneParticleObject* obj = nullptr;
        NSUInteger vertexStart = 0;
        NSUInteger vertexCount = 0;
        bool useTrail = false;
    };
    struct SparseMotionCandidate {
        size_t vertexStart = 0;
        std::uint64_t key = 0;
        ParticleSystemState::TemporalMotionSnapshot snapshot;
    };
    static thread_local std::vector<ParticleInstanceGPU> instances;
    static thread_local std::vector<ParticleVertex> vertices;
    static thread_local std::vector<vector_float2> particleMotions;
    static thread_local std::vector<SparseMotionCandidate>
        sparseMotionCandidates;
    static thread_local std::vector<SpriteDrawBatch> spriteBatches;
    static thread_local std::vector<ParticleRopeVertex> ropeVertices;
    instances.clear();
    vertices.clear();
    particleMotions.clear();
    sparseMotionCandidates.clear();
    spriteBatches.clear();
    ropeVertices.clear();
    if (useWEParticles && !useRopeShader) {
        const size_t parentPieces =
            (pobj.rendererType == SceneParticleObject::RendererType::RopeTrail)
                ? (size_t)std::clamp(pobj.trailSegments, 2, 32) *
                      (size_t)std::clamp(pobj.trailSubdivision + 1, 1, 33)
                : 1u;
        size_t vertexReserve =
            (size_t)effectiveMaxCount * parentPieces * 6u;
        for (const auto& childDecl : pobj.children) {
            if (!childRunsWithParent(childDecl)) continue;
            if (!childDecl.definition) continue;
            const auto& childObj = *childDecl.definition;
            if (childObj.rendererType != SceneParticleObject::RendererType::Sprite) continue;
            vertexReserve +=
                (size_t)effectiveChildMaxCount(childDecl, childObj, pobj) *
                6u;
        }
        vertices.reserve(vertexReserve);
    } else if (!useWEParticles) {
        instances.reserve((size_t)pobj.maxCount);
    }

    // ======================================================================
    // Chain-of-particles rope emission — IDA-verified real-WE path.
    //
    // WE's rope renderer (genericropeparticle with TRAILSUBDIVISION=N) draws
    // ONE continuous ribbon through every alive particle in the pobj, ordered
    // by spawn age.  The geometry shader cubic-Bezier-subdivides each pair of
    // adjacent particles into N+1 strip quads using Catmull-Rom tangents at
    // 0.15 tension.  Metal has no GS, so we CPU-expand the subdivision here
    // and emit the resulting quads with the No-GS vertex format.
    //
    // The ribbon's shape comes from the organic drift of ~8–16 alive
    // particles — same turbulent spawn velocity plus sphererandom spread,
    // drag, and controlpointattract — and the cubic Bezier smoothing between
    // them.  No synthesized streamline, no coherent cheat.
    // ======================================================================
    auto ropeEffectiveAlpha = [&](const SceneRenderer::ParticleCPU& rp) -> float {
        const float t = (rp.lifetime > 0.0f) ? clamp01(rp.age / rp.lifetime) : 1.0f;
        float a = rp.baseAlpha;
        if (pobj.opAlphaChange) {
            const float m = fadeValue(t, pobj.alphaChangeStartTime, pobj.alphaChangeEndTime,
                                      pobj.alphaChangeStartValue, pobj.alphaChangeEndValue);
            a = rp.baseAlphaInit * m;
        }
        if (pobj.opAlphaFade) {
            a *= particleAlphaFadeMultiplierSeconds(rp.age, rp.lifetime, pobj.fadeIn, pobj.fadeOut);
        }
        if (pobj.opOscillateAlpha && rp.oscAlphaFreq > 0.0f) {
            const float w = rp.oscAlphaPhase + rp.oscAlphaFreq * rp.age;
            const float osc = 0.5f + 0.5f * std::sin(w);
            a *= lerp1(rp.oscAlphaScaleMin, rp.oscAlphaScaleMax, osc);
        }
        return clamp01(a);
    };
    spParticleBuildDetail.reset();
    spParticleBuildDetail.emplace(signpostProfile, "particle.build.rope");
    if (useRopeShader) {
        static thread_local std::vector<const SceneRenderer::ParticleCPU*> chain;
        chain.clear();
        chain.reserve(sys.particles.size());
        for (const auto& p : sys.particles) {
            if (p.age >= p.lifetime) continue;
            chain.push_back(&p);
        }
        // Sort oldest → newest by descending age.  The ribbon's tail is the
        // oldest particle (farthest drifted from the emitter), the head is
        // the freshest.  Same-age ties are fine — they'd render as
        // zero-length segments.
        std::sort(chain.begin(), chain.end(),
                  [](const SceneRenderer::ParticleCPU* a,
                     const SceneRenderer::ParticleCPU* b) {
                      return a->age > b->age;
                  });

        if (chain.size() >= 2) {
            struct SubPoint {
                vector_float3 pos;
                float size;         // half-width of ribbon at this point
                vector_float4 color; // premultiplied RGBA (already folded alpha)
            };
            auto makePoint = [&](const SceneRenderer::ParticleCPU& rp) -> SubPoint {
                SubPoint sp;
                sp.pos = rp.posScene;
                // Ribbon half-width.  Shader extrudes `±sizeStart` so total
                // width = 2 * sp.size; pass HALF p.sizeScene to match the
                // billboard quad width that the same particle would render
                // as via genericparticle (= p.sizeScene scene units across).
                // p.sizeScene already carries the authored sizerandom *
                // instanceSize * sizechange-multiplier — preserving every
                // user-configurable size knob from the scene preset and
                // instanceoverride.
                sp.size = 0.5f * rp.sizeScene;
                vector_float4 col = rp.color;
                // Preset colorchange replaces colorrandom, while an explicit
                // placed-instance tint remains the final hue.
                if (pobj.opColorChange) {
                    const float t = (rp.lifetime > 0.0f) ? clamp01(rp.age / rp.lifetime) : 1.0f;
                    const glm::vec3 changed = particleColorChangeForDraw(pobj, t);
                    col.x = changed.r;
                    col.y = changed.g;
                    col.z = changed.b;
                }
                col.w *= ropeEffectiveAlpha(rp);
                sp.color = col;
                return sp;
            };

            const int subdiv = ropeChainSubdivCount(pobj); // sub-segs per pair
            static thread_local std::vector<SubPoint> sub;
            sub.clear();
            sub.reserve(chain.size() * (size_t)subdiv + 1);
            sub.push_back(makePoint(*chain.front()));

            for (size_t i = 0; i + 1 < chain.size(); ++i) {
                const auto& pA = *chain[i];
                const auto& pD = *chain[i + 1];
                const glm::vec3 A(pA.posScene.x, pA.posScene.y, pA.posScene.z);
                const glm::vec3 D(pD.posScene.x, pD.posScene.y, pD.posScene.z);
                const glm::vec3 prev = (i > 0)
                    ? glm::vec3(chain[i - 1]->posScene.x,
                                chain[i - 1]->posScene.y,
                                chain[i - 1]->posScene.z)
                    : A;
                const glm::vec3 next = (i + 2 < chain.size())
                    ? glm::vec3(chain[i + 2]->posScene.x,
                                chain[i + 2]->posScene.y,
                                chain[i + 2]->posScene.z)
                    : D;
                // Catmull-Rom tangents at 0.15 tension — matches the WE
                // geometry shader's `CPStart = startPos + v_CPStart * 0.15`
                // and `CPEnd = endPos - v_CPEnd * 0.15` where v_CPStart =
                // (endPos - prevPos) and v_CPEnd = (nextPos - startPos).
                const glm::vec3 B = A + (D - prev) * 0.15f;
                const glm::vec3 C = D - (next - A) * 0.15f;
                const SubPoint spA = makePoint(pA);
                const SubPoint spD = makePoint(pD);
                for (int k = 1; k <= subdiv; ++k) {
                    const float tRaw = (float)k / (float)subdiv;
                    // LINEAR Bezier parameter (no smoothstep).  The WE GS
                    // applies smoothstep(0,1,counter) before feeding
                    // cubicBezier, but that clusters sub-points densely at
                    // pair endpoints and sparsely in the middle — for thin
                    // ribbons (sizeScene tens of units) the sparse middle
                    // sub-quads stop overlapping and the dense endpoint
                    // clusters print as visible "lumps" at every particle.
                    // GS hides this because each pair is one strip with
                    // continuous V interp; CPU-emitted sub-quads need
                    // EVEN spacing so successive sub-quad widths overlap
                    // along the chain direction.
                    const float ts = tRaw;
                    const float omt = 1.0f - ts;
                    const glm::vec3 pos = omt * omt * omt * A
                                        + 3.0f * omt * omt * ts * B
                                        + 3.0f * omt * ts * ts * C
                                        + ts * ts * ts * D;
                    SubPoint sp;
                    sp.pos = vector_float3{pos.x, pos.y, pos.z};
                    sp.size = lerp1(spA.size, spD.size, tRaw);
                    sp.color.x = lerp1(spA.color.x, spD.color.x, tRaw);
                    sp.color.y = lerp1(spA.color.y, spD.color.y, tRaw);
                    sp.color.z = lerp1(spA.color.z, spD.color.z, tRaw);
                    sp.color.w = lerp1(spA.color.w, spD.color.w, tRaw);
                    sub.push_back(sp);
                }
            }

            const int L = (int)sub.size();
            if (L >= 2) {
                ropeVertices.reserve((size_t)(L - 1) * 6);
                // Texture V slices per sub-segment so the sprite walks
                // continuously from V=1 (tail end) to V=0 (head end) across
                // the whole ribbon — matches the real-WE no-GS path where
                // `uvMin = 1 − trailPos/(L−1)`, `uvDelta = −1/(L−1)`.
                const float trailLengthAttr = (float)L;
                for (int k = 0; k < L - 1; ++k) {
                    const SubPoint& s0 = sub[(size_t)k];
                    const SubPoint& s1 = sub[(size_t)(k + 1)];
                    const vector_float3 cp0 = (k > 0) ? sub[(size_t)(k - 1)].pos : s0.pos;
                    const vector_float3 cp1 = (k + 2 < L) ? sub[(size_t)(k + 2)].pos : s1.pos;
                    const float trailPosAttr = (float)k;
                    auto emit = [&](float ux, float uy) {
                        ParticleRopeVertex v;
                        v.startPosSize[0] = s0.pos.x;
                        v.startPosSize[1] = s0.pos.y;
                        v.startPosSize[2] = s0.pos.z;
                        v.startPosSize[3] = s0.size;
                        v.endPosTrailLen[0] = s1.pos.x;
                        v.endPosTrailLen[1] = s1.pos.y;
                        v.endPosTrailLen[2] = s1.pos.z;
                        v.endPosTrailLen[3] = trailLengthAttr;
                        v.cp0TrailPos[0] = cp0.x;
                        v.cp0TrailPos[1] = cp0.y;
                        v.cp0TrailPos[2] = cp0.z;
                        v.cp0TrailPos[3] = trailPosAttr;
                        v.cp1SizeEnd[0] = cp1.x;
                        v.cp1SizeEnd[1] = cp1.y;
                        v.cp1SizeEnd[2] = cp1.z;
                        v.cp1SizeEnd[3] = s1.size;
                        v.colorEnd[0] = s1.color.x;
                        v.colorEnd[1] = s1.color.y;
                        v.colorEnd[2] = s1.color.z;
                        v.colorEnd[3] = s1.color.w;
                        v.uvs[0] = ux;
                        v.uvs[1] = uy;
                        v.colorStart[0] = s0.color.x;
                        v.colorStart[1] = s0.color.y;
                        v.colorStart[2] = s0.color.z;
                        v.colorStart[3] = s0.color.w;
                        ropeVertices.push_back(v);
                    };
                    emit(0.0f, 0.0f);
                    emit(1.0f, 0.0f);
                    emit(0.0f, 1.0f);
                    emit(1.0f, 0.0f);
                    emit(1.0f, 1.0f);
                    emit(0.0f, 1.0f);
                }
                // Diagnostic: dump CPU-emitted rope vertex data so a separate
                // tool can replay the shader's position/right computation and
                // visualize every sub-quad polygon in screen space, to pin
                // down where the inter-particle gaps come from.
                if (const char* dumpPath = ::getenv("SCENE_ROPE_VERTEX_DUMP")) {
                    bool dumpThisFrame = true;
                    if (const auto dumpFrame = envInt("SCENE_ROPE_VERTEX_DUMP_FRAME")) {
                        dumpThisFrame = (*dumpFrame >= 0 &&
                                         ctx.frameIndex == static_cast<uint64_t>(*dumpFrame));
                    }
                    static int dumpCount = 0;
                    // Dump once, optionally at a requested frame.
                    if (dumpThisFrame && dumpCount < 1 && chain.size() >= 2) {
                        ++dumpCount;
                        FILE* f = ::fopen(dumpPath, "w");
                        if (f) {
                            fprintf(f, "# pobj=%s id=%d L=%d numChain=%zu subdiv=%d\n",
                                    pobj.name.c_str(), pobj.id, L, chain.size(), subdiv);
                            for (size_t vi = 0; vi < ropeVertices.size(); ++vi) {
                                const auto& v = ropeVertices[vi];
                                fprintf(f, "v %zu start=%.3f,%.3f,%.3f size=%.2f end=%.3f,%.3f,%.3f trailLen=%.1f cp0=%.3f,%.3f,%.3f trailPos=%.1f cp1=%.3f,%.3f,%.3f sizeEnd=%.2f uvs=%.1f,%.1f cs=%.3f,%.3f,%.3f,%.3f ce=%.3f,%.3f,%.3f,%.3f\n",
                                        vi,
                                        v.startPosSize[0], v.startPosSize[1], v.startPosSize[2], v.startPosSize[3],
                                        v.endPosTrailLen[0], v.endPosTrailLen[1], v.endPosTrailLen[2], v.endPosTrailLen[3],
                                        v.cp0TrailPos[0], v.cp0TrailPos[1], v.cp0TrailPos[2], v.cp0TrailPos[3],
                                        v.cp1SizeEnd[0], v.cp1SizeEnd[1], v.cp1SizeEnd[2], v.cp1SizeEnd[3],
                                        v.uvs[0], v.uvs[1],
                                        v.colorStart[0], v.colorStart[1], v.colorStart[2], v.colorStart[3],
                                        v.colorEnd[0], v.colorEnd[1], v.colorEnd[2], v.colorEnd[3]);
                            }
                            ::fclose(f);
                            fprintf(stderr, "[RopeDump] wrote %zu verts to %s\n", ropeVertices.size(), dumpPath);
                        }
                    }
                }
            }
        }
    }
    spParticleBuildDetail.reset();
    spParticleBuildDetail.emplace(signpostProfile, "particle.build.sprite_setup");
    // texSample2D no longer flips V (we moved UV flip to fullscreen quad),
    // so particles need a V flip to keep textures aligned with the original GL path.
    const bool flipParticleV = true;
    auto emitSpriteQuad = [&](const glm::vec3& localPos,
                                const glm::vec3& rot,
                                const vector_float4& col,
                                float quadSizeHalf,
                                const vector_float3& particleVel,
                                float quadFrameNorm,
                                std::uint64_t temporalMotionKey) {
        const size_t base = vertices.size();
        vertices.resize(base + 6u);
        auto write = [&](size_t index, uint8_t corner) {
            static constexpr float kCornerUV[4][2] = {
                {0.0f, 1.0f}, {1.0f, 1.0f},
                {1.0f, 0.0f}, {0.0f, 0.0f},
            };
            const float u = kCornerUV[corner][0];
            const float v = kCornerUV[corner][1];
            const float vv = flipParticleV ? (1.0f - v) : v;
            ParticleVertex& vtx = vertices[base + index];
            vtx.position[0] = localPos.x;
            vtx.position[1] = localPos.y;
            vtx.position[2] = localPos.z;
            vtx.texCoordVec4[0] = u;
            vtx.texCoordVec4[1] = vv;
            vtx.texCoordVec4[2] = rot.z;
            vtx.texCoordVec4[3] = quadSizeHalf;
            vtx.color[0] = col.x;
            vtx.color[1] = col.y;
            vtx.color[2] = col.z;
            vtx.color[3] = col.w;
            vtx.texCoordVec4C1[0] = particleVel.x;
            vtx.texCoordVec4C1[1] = particleVel.y;
            vtx.texCoordVec4C1[2] = particleVel.z;
            vtx.texCoordVec4C1[3] = quadFrameNorm;
            vtx.texCoordC2[0] = rot.x;
            vtx.texCoordC2[1] = rot.y;
        };
        static constexpr uint8_t kTriangleCorners[6] = {0, 1, 2, 0, 2, 3};
        for (size_t i = 0; i < 6; ++i) write(i, kTriangleCorners[i]);
        if (particleMotionRequestedForObject) {
            sparseMotionCandidates.push_back({
                base,
                temporalMotionKey,
                ParticleSystemState::TemporalMotionSnapshot{
                    localPos, rot, quadSizeHalf},
            });
        }
    };
    spParticleBuildDetail.reset();
    spParticleBuildDetail.emplace(signpostProfile, "particle.build.parent");
    uint32_t aliveThisFrame = 0;
    for (size_t particleIndex = 0;
         particleIndex < sys.particles.size(); ++particleIndex) {
        const auto& p = sys.particles[particleIndex];
        if (p.age >= p.lifetime) continue;
        aliveThisFrame++;
        // Rope particles are emitted as ONE chained ribbon in the pobj-level
        // block above; skip the per-particle emission entirely.
        if (useRopeShader) continue;
        const float t = (p.lifetime > 0.0f) ? (p.age / p.lifetime) : 1.0f;

        glm::vec3 posScene(p.posScene.x, p.posScene.y, p.posScene.z);
        if (pobj.opOscillatePosition && p.oscPosScale > 0.0f && p.oscPosFreq > 0.0f) {
            // WE treats `frequency` as angular frequency (rad/s), not Hz —
            // see oscAlpha block below for the same convention.
            const float w = p.oscPosPhase + p.oscPosFreq * p.age;
            posScene.x += std::sin(w) * p.oscPosScale * pobj.oscPosMask.x;
            posScene.y += std::cos(w) * p.oscPosScale * pobj.oscPosMask.y;
            posScene.z += std::sin(w) * p.oscPosScale * pobj.oscPosMask.z;
        }

        // Preserve the authored XYZ for perspective particles. EID2161 passes
        // this full 3-D position to the geometry shader and applies the divide
        // through the particle MVP. The former CPU pre-divide flattened Z and
        // made every rain streak look coplanar.
        if (useParticlePerspective) {
            const float denom = perspEyeDist - posScene.z;
            if (denom <= 5.0f) {
                continue;
            }
        }

        // Scene-space size: Linux CParticle uses half-size for quad in [-1,1].
        const float sizeSceneHalf = 0.5f * p.sizeScene;

        float alphaBase = p.baseAlpha;
        if (pobj.opAlphaChange) {
            const float m = fadeValue(t, pobj.alphaChangeStartTime, pobj.alphaChangeEndTime,
                                      pobj.alphaChangeStartValue, pobj.alphaChangeEndValue);
            alphaBase = p.baseAlphaInit * m;
        }
        float alpha = alphaBase;
        if (pobj.opAlphaFade) {
            alpha *= particleAlphaFadeMultiplierSeconds(
                p.age, p.lifetime, pobj.fadeIn, pobj.fadeOut);
        }
        if (pobj.opOscillateAlpha && p.oscAlphaFreq > 0.0f) {
            // WE's `frequency` is angular (rad/s), not Hz.  Period = 2π/freq.
            // For long_island Stars (frequencymax=3) this means period of
            // ~2.1s instead of the 0.33s we previously applied — the
            // user-reported "stars blink too fast" symptom.  Verified by
            // dropping the 2π factor and observing per-particle blinking
            // settles into the slow ambient cadence visible in the WE
            // reference.
            //
            // IDA stores alpha oscillation as base scale + sin01 * delta.
            // A previous sqrt bias kept most particles near scaleMax, which
            // made dense star fields visibly overpopulated when scalemax was
            // omitted by the preset.
            const float w = p.oscAlphaPhase + p.oscAlphaFreq * p.age;
            const float osc = 0.5f + 0.5f * std::sin(w);
            const float s = lerp1(p.oscAlphaScaleMin, p.oscAlphaScaleMax, osc);
            alpha *= s;
        }

        vector_float4 c = p.color;
        c.w *= clamp01(alpha);
        if (pobj.opColorChange) {
            const glm::vec3 changed = particleColorChangeForDraw(pobj, t);
            c.x = changed.r;
            c.y = changed.g;
            c.z = changed.b;
        }

        const float lifetimeNorm = clamp01(t);
        const float frameNorm = (ssFrames > 1) ? (p.frame / std::max(1.0f, (float)ssFrames)) : lifetimeNorm;

        // SpriteTrail uses genericparticle's TRAILRENDERER velocity stretch.
        // RopeTrail is CPU-expanded below so event-follow sprite children can
        // still draw in the same particle object while the parent trail keeps
        // the original velocity * length * size * texture-aspect formula.
        glm::vec2 velLocal(p.velScene.x, p.velScene.y);

        if (useTrail) {
            if (useWEParticles) {
                auto emitSpriteTrailQuadUV = [&](const glm::vec3& localPos,
                                                  const glm::vec3& rot,
                                                  const vector_float4& col,
                                                  float quadSizeHalf,
                                                  const vector_float3& particleVel,
                                                  float quadFrameNorm,
                                                  float vMin, float vMax) {
                    const size_t base = vertices.size();
                    vertices.resize(base + 6u);
                    auto write = [&](size_t index, uint8_t corner) {
                        static constexpr float kCornerU[4] = {
                            0.0f, 1.0f, 1.0f, 0.0f,
                        };
                        const float u = kCornerU[corner];
                        const float v = corner < 2 ? vMax : vMin;
                        const float vv = flipParticleV ? (1.0f - v) : v;
                        ParticleVertex& vtx = vertices[base + index];
                        vtx.position[0] = localPos.x;
                        vtx.position[1] = localPos.y;
                        vtx.position[2] = localPos.z;
                        vtx.texCoordVec4[0] = u;
                        vtx.texCoordVec4[1] = vv;
                        vtx.texCoordVec4[2] = rot.z;
                        vtx.texCoordVec4[3] = quadSizeHalf;
                        vtx.color[0] = col.x;
                        vtx.color[1] = col.y;
                        vtx.color[2] = col.z;
                        vtx.color[3] = col.w;
                        vtx.texCoordVec4C1[0] = particleVel.x;
                        vtx.texCoordVec4C1[1] = particleVel.y;
                        vtx.texCoordVec4C1[2] = particleVel.z;
                        vtx.texCoordVec4C1[3] = quadFrameNorm;
                        vtx.texCoordC2[0] = rot.x;
                        vtx.texCoordC2[1] = rot.y;
                    };

                    // Quad UV layout: u spans [0,1] across width, v spans
                    // [vMin, vMax] along trail.  For non-rope trails (full
                    // sprite per particle), pass vMin=0, vMax=1.  For
                    // rope ribbon segments, pass per-segment slice so the
                    // texture flows continuously across consecutive
                    // segments without seam artifacts at uv.y=0/1
                    // boundaries.
                    static constexpr uint8_t kTriangleCorners[6] = {0, 1, 2, 0, 2, 3};
                    for (size_t i = 0; i < 6; ++i) write(i, kTriangleCorners[i]);
                };
                auto emitSpriteTrailQuad = [&](const glm::vec3& localPos,
                                               const glm::vec3& rot,
                                               const vector_float4& col,
                                               float quadSizeHalf,
                                               const vector_float3& particleVel,
                                               float quadFrameNorm) {
                    emitSpriteTrailQuadUV(localPos, rot, col, quadSizeHalf,
                                          particleVel, quadFrameNorm, 0.0f, 1.0f);
                };
                auto emitRopeTrailHistory = [&](const SceneRenderer::ParticleCPU& particle,
                                                 const vector_float4& col,
                                                 float quadFrameNorm) {
                    const auto& history = particle.trailHistory;
                    if (history.empty()) return;

                    // EID508 stores the live head followed by the newest-to-
                    // oldest positions from the system-wide snapshot ring.
                    // For omitted segments=4 and length=3 the cadence is
                    // 0.75 s. There is no synthetic exact three-second tail:
                    // four source records cover the live partial interval plus
                    // three completed intervals, which is why treating length
                    // as a literal per-particle time window overextended Arona.
                    static thread_local std::vector<glm::vec3> knots;
                    knots.clear();
                    const float headAge = std::max(0.0f, particle.age);
                    const float birthTime = particleTimeSeconds - headAge;
                    const int maxSourceSegments =
                        std::clamp(pobj.trailSegments, 2, 32);

                    knots.push_back(glm::vec3(
                        particle.posScene.x, particle.posScene.y, particle.posScene.z));
                    for (auto it = history.rbegin();
                         it != history.rend() &&
                         (int)knots.size() <= maxSourceSegments;
                         ++it) {
                        if (it->timeSeconds + 1.0e-5f < birthTime ||
                            it->timeSeconds > particleTimeSeconds + 1.0e-5f) continue;
                        knots.push_back(glm::vec3(
                            it->position.x, it->position.y, it->position.z));
                    }
                    if (knots.size() < 2) return;

                    const size_t sourceSegments = knots.size() - 1u;
                    const float phase = ropeTrailPhase;
                    // sub_1401ED5F0 uploads segmentCapacity - 0.5 to
                    // g_RenderVar0.w; EID508 therefore reports 3.5.
                    const float maxSegmentCount = (float)maxSourceSegments - 0.5f;
                    float usableLength = (float)sourceSegments - 1.0f;
                    if ((float)sourceSegments < maxSegmentCount) usableLength += phase;
                    if (usableLength <= 1.0e-5f) return;

                    static thread_local std::vector<float> sourceV;
                    sourceV.assign(knots.size(), 0.0f);
                    if (sourceSegments == 1u) {
                        sourceV[1] = 1.0f;
                    } else {
                        for (size_t i = 0; i < sourceSegments; ++i) {
                            const float delta = (i == 0u)
                                ? std::max(0.0f, phase) / usableLength
                                : 1.0f / usableLength;
                            sourceV[i + 1u] = sourceV[i] + delta;
                        }
                    }

                    const int piecesPerSegment =
                        std::clamp(pobj.trailSubdivision + 1, 1, 33);
                    const float authoredHalfWidth =
                        0.5f * std::max(0.0f, particle.sizeScene);
                    auto emitPiece = [&](const glm::vec3& start,
                                         const glm::vec3& end,
                                         const glm::vec3& rightStart,
                                         const glm::vec3& rightEnd,
                                         float originalVStart,
                                         float originalVEnd) {
                        if (glm::length(end - start) <= 1.0e-5f) return;
                        const glm::vec3 startL = start - rightStart;
                        const glm::vec3 startR = start + rightStart;
                        const glm::vec3 endL = end - rightEnd;
                        const glm::vec3 endR = end + rightEnd;
                        // originalV is not a generic sprite-corner coordinate:
                        // it is the numeric TRAILRENDERER V produced by WE's
                        // vertex shader. EID508 starts the partial live-head
                        // segment at V=0 and advances toward V=1 at the oldest
                        // tail record. Upload it verbatim; applying the generic
                        // GL sprite V flip here reverses particle/drop, putting
                        // its faint tail tip against the eventfollow head.
                        const float trailVStart = originalVStart;
                        const float trailVEnd = originalVEnd;

                        const size_t base = vertices.size();
                        vertices.resize(base + 6u);
                        auto write = [&](size_t index,
                                         uint8_t corner) {
                            const glm::vec3* positions[4] = {
                                &startL, &startR, &endR, &endL,
                            };
                            static constexpr float kCornerU[4] = {
                                0.0f, 1.0f, 1.0f, 0.0f,
                            };
                            const glm::vec3& position = *positions[corner];
                            const float u = kCornerU[corner];
                            const float trailV = corner < 2 ? trailVStart : trailVEnd;
                            ParticleVertex& vtx = vertices[base + index];
                            vtx.position[0] = position.x;
                            vtx.position[1] = position.y;
                            vtx.position[2] = position.z;
                            vtx.texCoordVec4[0] = u;
                            vtx.texCoordVec4[1] = trailV;
                            vtx.texCoordVec4[2] = 0.0f;
                            vtx.texCoordVec4[3] = 0.0f;
                            vtx.color[0] = col.x;
                            vtx.color[1] = col.y;
                            vtx.color[2] = col.z;
                            vtx.color[3] = col.w;
                            vtx.texCoordVec4C1[0] = 0.0f;
                            vtx.texCoordVec4C1[1] = 0.0f;
                            vtx.texCoordVec4C1[2] = 0.0f;
                            vtx.texCoordVec4C1[3] = quadFrameNorm;
                            vtx.texCoordC2[0] = 0.0f;
                            vtx.texCoordC2[1] = 0.0f;
                        };
                        static constexpr uint8_t kTriangleCorners[6] = {0, 1, 2, 0, 2, 3};
                        for (size_t i = 0; i < 6; ++i) {
                            write(i, kTriangleCorners[i]);
                        }
                    };

                    for (size_t segment = 0; segment < sourceSegments; ++segment) {
                        const glm::vec3 start = knots[segment];
                        const glm::vec3 end = knots[segment + 1u];
                        const glm::vec3 previous = segment > 0u
                            ? knots[segment - 1u] : start;
                        const glm::vec3 next = segment + 2u < knots.size()
                            ? knots[segment + 2u] : end;
                        // genericropeparticle.geom uses a 0.15-tension cubic.
                        const glm::vec3 controlStart =
                            start + (end - previous) * 0.15f;
                        const glm::vec3 controlEnd =
                            end + (start - next) * 0.15f;
                        const glm::vec3 rightStart = ropeTrailScaleCompensatedRight(
                            end - previous, objScale3, authoredHalfWidth);
                        const glm::vec3 rightEnd = ropeTrailScaleCompensatedRight(
                            next - start, objScale3, authoredHalfWidth);

                        for (int piece = 0; piece < piecesPerSegment; ++piece) {
                            const float q0 = (float)piece / (float)piecesPerSegment;
                            const float q1 = (float)(piece + 1) / (float)piecesPerSegment;
                            const float s0 = ropeTrailSmoothStep(q0);
                            const float s1 = ropeTrailSmoothStep(q1);
                            const glm::vec3 pieceStart = ropeTrailCubicBezier(
                                start, controlStart, controlEnd, end, s0);
                            const glm::vec3 pieceEnd = ropeTrailCubicBezier(
                                start, controlStart, controlEnd, end, s1);
                            const glm::vec3 pieceRightStart =
                                glm::mix(rightStart, rightEnd, s0);
                            const glm::vec3 pieceRightEnd =
                                glm::mix(rightStart, rightEnd, s1);
                            const float v0 = glm::mix(
                                sourceV[segment], sourceV[segment + 1u], s0);
                            const float v1 = glm::mix(
                                sourceV[segment], sourceV[segment + 1u], s1);
                            emitPiece(pieceStart, pieceEnd,
                                      pieceRightStart, pieceRightEnd, v0, v1);
                        }
                    }
                };
                if (pobj.rendererType == SceneParticleObject::RendererType::RopeTrail) {
                    // EID508 uses the genericropeparticle TRAILRENDERER path:
                    // RopeTrail is a time history ending at the live particle,
                    // not a long billboard aligned to instantaneous velocity.
                    emitRopeTrailHistory(p, c, frameNorm);
                } else {
                    emitSpriteTrailQuad(posScene,
                                        glm::vec3(p.rotation.x, p.rotation.y, p.rotation.z),
                                        c,
                                        sizeSceneHalf,
                                        p.velScene,
                                        frameNorm);
                }
            }
        } else {
            if (useWEParticles) {
                emitSpriteQuad(posScene,
                                 glm::vec3(p.rotation.x, p.rotation.y, p.rotation.z),
                                 c,
                                 sizeSceneHalf,
                                 p.velScene,
                                 frameNorm,
                                 particleTemporalMotionKey(
                                     0u, particleIndex, p.spawnSeed));
            } else {
                // Apply object transform for the non-WE instanced path (screen-space UVs).
                const glm::vec2 posLocalScaled = glm::vec2(posScene.x * objScale.x, posScene.y * objScale.y);
                const glm::vec2 posSceneWorld = objOrigin + rotateLocalToScene(posLocalScaled);
                const glm::vec2 uv = centeredToUV(posSceneWorld, particleViewportOrtho);

                float ndcZ = 0.0f;
                {
                    const glm::vec4 clip = particleProjectionFrame->mvp *
                        glm::vec4(posScene.x, posScene.y, posScene.z, 1.0f);
                    if (std::abs(clip.w) > 1e-6f) {
                        ndcZ = clip.z / clip.w;
                    }
                }

                const glm::vec2 velDirLocal = (glm::length(velLocal) > 1e-4f) ? glm::normalize(velLocal) : glm::vec2(0.0f, 1.0f);
                const glm::vec2 velWorld = rotateLocalToScene(glm::vec2(velDirLocal.x * objScale.x, velDirLocal.y * objScale.y));
                const glm::vec2 velDirWorld = (glm::length(velWorld) > 1e-4f) ? glm::normalize(velWorld) : glm::vec2(0.0f, 1.0f);
                const float baseSizePx = 0.5f * sceneSizeToPixels(p.sizeScene, resolution, particleViewportOrtho);
                const float sx = (objScale.x != 0.0f) ? std::abs(objScale.x) : 1.0f;
                const float sy = (objScale.y != 0.0f) ? std::abs(objScale.y) : 1.0f;
                const float sizePxX = baseSizePx * sx;
                const float sizePxY = baseSizePx * sy * texRatio;
                instances.push_back(ParticleInstanceGPU{vector_float2{uv.x, uv.y}, ndcZ, 0.0f, vector_float2{sizePxX, sizePxY},
                                                         vector_float4{p.rotation.x, p.rotation.y, p.rotation.z, 0.0f},
                                                         p.frame,
                                                         vector_float2{velDirWorld.x, velDirWorld.y}, c});
            }
        }
    }

    spParticleBuildDetail.reset();
    spParticleBuildDetail.emplace(signpostProfile, "particle.build.children");
    static thread_local std::vector<uint32_t> childAliveCounts;
    childAliveCounts.assign(pobj.children.size(), 0u);
    if (useWEParticles && !useRopeShader) {
        const NSUInteger parentVertexCount = (NSUInteger)vertices.size();
        if (parentVertexCount > 0) {
            const bool parentBatchUsesShaderTrail =
                useTrail && pobj.rendererType != SceneParticleObject::RendererType::RopeTrail;
            spriteBatches.push_back(SpriteDrawBatch{&pobj, 0, parentVertexCount, parentBatchUsesShaderTrail});
        }

        for (size_t childIndex = 0; childIndex < pobj.children.size(); ++childIndex) {
            const auto& childDecl = pobj.children[childIndex];
            if (!childRunsWithParent(childDecl)) continue;
            if (!childDecl.definition) continue;
            const auto& childObj = *childDecl.definition;
            if (childObj.rendererType != SceneParticleObject::RendererType::Sprite) continue;

            const NSUInteger start = (NSUInteger)vertices.size();
            const auto childSs = childObj.texture0.empty() ? std::nullopt : m_textures.spritesheetInfo(childObj.texture0);
            const int childSsFrames = (childSs.has_value()) ? std::max(0, childSs->frames) : 0;

            // Density-based alpha scaling for additive `particle/halo`
            // children.  Without HDR, additive stacking of N halos with
            // alpha a saturates the framebuffer (clamped to 1.0) and
            // loses the warm RGB tint — the halo center reads as flat
            // white instead of warm yellow.  Real WE handles this via
            // HDR + tonemap; we approximate by reducing per-particle
            // alpha as alive count grows so the cumulative peak stays
            // below saturation.  Target peak ≈ 0.6 in linear space:
            // bright but still tinted, with the warm shoulder visible.
            //   per-particle peak ≈ tex_alpha (~0.55) · authored_alpha
            //                       (~0.13) · density_factor
            //   accumulated peak ≈ alive · per_particle · factor ≤ 0.6
            //   → factor ≤ 8.4 / alive
            // This applies regardless of emitter spread; for spread-out
            // halos (long_island boxrandom 200x256) alive is similar
            // and the small alpha cap doesn't visibly change the look.
            float densityAlphaFactor = 1.0f;
            const float haloSize = (childObj.hasSizeRandom
                                        ? childObj.sizeMax * childObj.instanceSize * pobj.instanceSize
                                        : 0.0f);
            const bool isAdditiveHalo = (childObj.blendingMode == 3) &&
                (childObj.texture0.find("particle/halo") != std::string::npos) &&
                childObj.hasAlphaRandom && childObj.alphaMax <= 0.35f &&
                haloSize >= 256.0f;
            if (isAdditiveHalo) {
                uint32_t alive = 0;
                for (const auto& p : sys.particles) {
                    if (p.age >= p.lifetime) continue;
                    if (childIndex >= p.childParticles.size()) continue;
                    const auto& cs = p.childParticles[childIndex];
                    if (!cs.enabled) continue;
                    for (const auto& inst : cs.instances) {
                        if (inst.age < inst.lifetime) ++alive;
                    }
                }
                if (alive > 5) {
                    // Trade-off: the WE Windows reference shows BOTH a
                    // bright cream-white halo center AND ~25 distinct
                    // sparks visible inside/around it.  Without HDR
                    // accumulation we can't get both — bright halo
                    // saturates LDR framebuffer and washes out sparks.
                    // We pick "many visible sparks" over "bright halo"
                    // since spark count was the user's main complaint.
                    // Halo center stays at ~0.3 accumulated peak →
                    // bright enough to read as a glowing core but not
                    // saturating, so additive sparks above remain
                    // visible.  Set SCENE_HDR=1 to enable the full HDR
                    // pipeline and recover bright-halo + many-sparks
                    // both (current Reinhard Jodie tonemap darkens bg).
                    densityAlphaFactor = std::min(1.0f, 4.0f / (float)alive);
                }
            }

            for (size_t parentIndex = 0;
                 parentIndex < sys.particles.size(); ++parentIndex) {
                const auto& p = sys.particles[parentIndex];
                if (p.age >= p.lifetime) continue;
                if (childIndex >= p.childParticles.size()) continue;
                const auto& childState = p.childParticles[childIndex];
                if (!childState.enabled) continue;

                for (const auto& inst : childState.instances) {
                    if (inst.age >= inst.lifetime) continue;
                    const float childT = (inst.lifetime > 0.0f) ? clamp01(inst.age / inst.lifetime) : 1.0f;
                    glm::vec3 childPos(inst.posScene.x, inst.posScene.y, inst.posScene.z);
                    if (childObj.opOscillatePosition && inst.oscPosScale > 0.0f && inst.oscPosFreq > 0.0f) {
                        const float w = inst.oscPosPhase + inst.oscPosFreq * inst.age;
                        childPos.x += std::sin(w) * inst.oscPosScale * childObj.oscPosMask.x;
                        childPos.y += std::cos(w) * inst.oscPosScale * childObj.oscPosMask.y;
                        childPos.z += std::sin(w) * inst.oscPosScale * childObj.oscPosMask.z;
                    }

                    float childAlpha = inst.baseAlpha;
                    if (childObj.opAlphaChange) {
                        const float m = fadeValue(childT,
                                                  childObj.alphaChangeStartTime,
                                                  childObj.alphaChangeEndTime,
                                                  childObj.alphaChangeStartValue,
                                                  childObj.alphaChangeEndValue);
                        childAlpha = inst.baseAlphaInit * m;
                    }
                    if (childObj.opAlphaFade) {
                        childAlpha *= particleAlphaFadeMultiplierSeconds(inst.age,
                                                                         inst.lifetime,
                                                                         childObj.fadeIn,
                                                                         childObj.fadeOut);
                    }
                    if (childObj.opOscillateAlpha && inst.oscAlphaFreq > 0.0f) {
                        const float w = inst.oscAlphaPhase + inst.oscAlphaFreq * inst.age;
                        const float osc = 0.5f + 0.5f * std::sin(w);
                        const float s = lerp1(inst.oscAlphaScaleMin, inst.oscAlphaScaleMax, osc);
                        childAlpha *= s;
                    }

                    vector_float4 childColor = inst.color;
                    childColor.w *= clamp01(childAlpha) * densityAlphaFactor;
                    if (childObj.opColorChange) {
                        const glm::vec3 changed = particleColorChangeForDraw(childObj, childT);
                        childColor.x = changed.r;
                        childColor.y = changed.g;
                        childColor.z = changed.b;
                    }
                    if (childColor.w <= 0.0f) continue;

                    const float childFrameNorm = (childSsFrames > 1)
                                                     ? (inst.frame / std::max(1.0f, (float)childSsFrames))
                                                     : childT;
                    const float childRenderSize = inst.sizeScene;

                    emitSpriteQuad(childPos,
                                     glm::vec3(inst.rotation.x, inst.rotation.y, inst.rotation.z),
                                     childColor,
                                     0.5f * childRenderSize,
                                     inst.velScene,
                                     childFrameNorm,
                                     particleTemporalMotionKey(
                                         1u,
                                         (static_cast<std::uint64_t>(
                                              parentIndex) << 32u) |
                                             static_cast<std::uint64_t>(
                                                 childIndex),
                                         inst.spawnSeed));
                    childAliveCounts[childIndex]++;
                }
            }

            const NSUInteger childVertexCount = (NSUInteger)vertices.size() - start;
            if (childVertexCount > 0) {
                spriteBatches.push_back(SpriteDrawBatch{&childObj, start, childVertexCount, false});
            }
        }
    }
    spParticleBuildDetail.reset();
    spParticleBuild.reset();

    const NSUInteger instanceCount = (NSUInteger)instances.size();
    const NSUInteger vertexCount = useRopeShader
                                     ? (NSUInteger)ropeVertices.size()
                                     : (useWEParticles ? (NSUInteger)vertices.size() : instanceCount);
    if (particleMotionRequestedForObject) {
        const std::uint64_t currentQuads =
            static_cast<std::uint64_t>((vertexCount + 5u) / 6u);
        ctx.temporalParticleMotionCurrentQuads += currentQuads;

        sys.currentTemporalMotionSnapshots.clear();
        if (useWEParticles && !useRopeShader) {
            particleMotions.assign(
                vertices.size(), vector_float2{0.0f, 0.0f});
        }

        const bool immediatelyPrevious =
            sys.temporalMotionSnapshotFrame != UINT64_MAX &&
            sys.temporalMotionSnapshotFrame + 1u == ctx.frameIndex;
        const bool projectionReady =
            immediatelyPrevious &&
            sys.temporalMotionPreviousMvpValid &&
            particleProjectionFrame.has_value() &&
            particleProjectionDiffersOnlyByXYTranslation(
                sys.temporalMotionPreviousMvp,
                particleProjectionFrame->mvp);
        std::uint64_t exactQuads = 0;
        for (const SparseMotionCandidate& candidate :
             sparseMotionCandidates) {
            const auto [currentIt, inserted] =
                sys.currentTemporalMotionSnapshots.emplace(
                    candidate.key, candidate.snapshot);
            if (!inserted) continue;

            const auto previous =
                sys.previousTemporalMotionSnapshots.find(candidate.key);
            if (!projectionReady ||
                previous == sys.previousTemporalMotionSnapshots.end()) {
                continue;
            }
            const auto& previousSnapshot = previous->second;
            constexpr float kGeometryEpsilon = 1.0e-4f;
            const bool geometryStable =
                glm::length(previousSnapshot.rotation -
                            candidate.snapshot.rotation) <=
                    kGeometryEpsilon &&
                std::abs(previousSnapshot.halfSize -
                         candidate.snapshot.halfSize) <=
                    kGeometryEpsilon &&
                std::abs(previousSnapshot.position.z -
                         candidate.snapshot.position.z) <=
                    kGeometryEpsilon;
            if (!geometryStable) continue;

            const auto motion = particleCenterMotionPixels(
                sys.temporalMotionPreviousMvp,
                particleProjectionFrame->mvp,
                previousSnapshot.position,
                candidate.snapshot.position,
                resolution);
            if (!motion.has_value() ||
                candidate.vertexStart + 6u > particleMotions.size()) {
                continue;
            }
            for (size_t vertex = candidate.vertexStart;
                 vertex < candidate.vertexStart + 6u; ++vertex) {
                particleMotions[vertex] = *motion;
            }
            ++exactQuads;
        }

        std::uint64_t deathQuads = 0;
        if (immediatelyPrevious) {
            for (const auto& [key, snapshot] :
                 sys.previousTemporalMotionSnapshots) {
                (void)snapshot;
                if (sys.currentTemporalMotionSnapshots.count(key) == 0) {
                    ++deathQuads;
                }
            }
        }
        ctx.temporalParticleMotionExactQuads += exactQuads;
        ctx.temporalParticleMotionFallbackQuads +=
            currentQuads >= exactQuads ? currentQuads - exactQuads : 0u;
        ctx.temporalParticleMotionDeathQuads += deathQuads;

        sys.previousTemporalMotionSnapshots.swap(
            sys.currentTemporalMotionSnapshots);
        sys.currentTemporalMotionSnapshots.clear();
        sys.temporalMotionSnapshotFrame = ctx.frameIndex;
        if (particleProjectionFrame.has_value()) {
            sys.temporalMotionPreviousMvp = particleProjectionFrame->mvp;
            sys.temporalMotionPreviousMvpValid = true;
        } else {
            sys.temporalMotionPreviousMvpValid = false;
        }
    } else if (!ctx.temporalParticleMotionRequested) {
        // Default-off path retains no sparse identity tables or secondary
        // vertex buffers and therefore adds no steady-state particle work.
        sys.previousTemporalMotionSnapshots.clear();
        sys.currentTemporalMotionSnapshots.clear();
        sys.temporalMotionPreviousMvpValid = false;
        sys.temporalMotionSnapshotFrame = UINT64_MAX;
        sys.temporalMotionBuffer = nil;
        sys.temporalMotionCapacity = 0;
    }
    if (const char* dumpPath = ::getenv("SCENE_PARTICLE_VERTEX_DUMP")) {
        bool dumpThisFrame = dumpPath[0] != '\0';
        if (const auto dumpFrame = envInt("SCENE_PARTICLE_VERTEX_DUMP_FRAME")) {
            dumpThisFrame = (*dumpFrame >= 0 &&
                             ctx.frameIndex == static_cast<uint64_t>(*dumpFrame));
        }
        bool dumpThisObject = dumpThisFrame;
        if (const char* traceName = ::getenv("SCENE_PARTICLE_TRACE_NAME")) {
            if (traceName[0] != '\0' && pobj.name.find(traceName) == std::string::npos) {
                dumpThisObject = false;
            }
        }
        static bool s_particleVertexDumped = false;
        if (dumpThisObject && !s_particleVertexDumped && useWEParticles && !useRopeShader) {
            s_particleVertexDumped = true;
            FILE* f = ::fopen(dumpPath, "w");
            if (f) {
                fprintf(f, "# frame=%llu parent=%s id=%d vertexCount=%llu batches=%zu useTrail=%d\n",
                        (unsigned long long)ctx.frameIndex,
                        pobj.name.c_str(),
                        pobj.id,
                        (unsigned long long)vertexCount,
                        spriteBatches.size(),
                        useTrail ? 1 : 0);
                const glm::mat4& particleModelInv = particleProjectionFrame->modelInv;
                const glm::vec3 debugEyePosition = particleProjectionFrame->eye;
                fprintf(f,
                        "# uniforms trail=%.9g,%.9g,%.9g,0 tex=%lux%lu texRatio=%.9g trailTexRatio=%.9g overbright=%.9g blend=%d eye=%.9g,%.9g,%.9g objOriginParallax=%.9g,%.9g\n",
                        pobj.trailLength,
                        pobj.trailMaxLength,
                        pobj.trailMinLength,
                        (unsigned long)tex0.width,
                        (unsigned long)tex0.height,
                        texRatio,
                        trailTextureRatio,
                        pobj.overbright,
                        pobj.blendingMode,
                        debugEyePosition.x,
                        debugEyePosition.y,
                        debugEyePosition.z,
                        objOriginParallax.x,
                        objOriginParallax.y);
                if (pobj.rendererType == SceneParticleObject::RendererType::RopeTrail) {
                    const glm::vec3 localGravity =
                        movementGravityToLocal(
                            pobj.gravity, pobj.usesWorldSpaceSimulation());
                    const glm::vec3 effectiveWorldGravity =
                        glm::mat3(particleProjectionFrame->model) * localGravity;
                    fprintf(f,
                            "# ropetrail segments=%d interval=%.9g phase=%.9g ticks=%zu\n",
                            std::clamp(pobj.trailSegments, 2, 32),
                            ropeTrailSampleInterval,
                            ropeTrailPhase,
                            sys.ropeTrailSampleTimes.size());
                    fprintf(f,
                            "# movement gravityWorld=%.9g,%.9g,%.9g gravityLocal=%.9g,%.9g,%.9g effectiveWorld=%.9g,%.9g,%.9g\n",
                            pobj.gravity.x,
                            pobj.gravity.y,
                            pobj.gravity.z,
                            localGravity.x,
                            localGravity.y,
                            localGravity.z,
                            effectiveWorldGravity.x,
                            effectiveWorldGravity.y,
                            effectiveWorldGravity.z);
                }
                auto dumpMat4 = [&](const char* label, const glm::mat4& m) {
                    fprintf(f,
                            "# %s %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n",
                            label,
                            m[0][0], m[0][1], m[0][2], m[0][3],
                            m[1][0], m[1][1], m[1][2], m[1][3],
                            m[2][0], m[2][1], m[2][2], m[2][3],
                            m[3][0], m[3][1], m[3][2], m[3][3]);
                };
                dumpMat4("mvp", particleProjectionFrame->mvp);
                dumpMat4("modelInv", particleModelInv);
                for (size_t bi = 0; bi < spriteBatches.size(); ++bi) {
                    const auto& batch = spriteBatches[bi];
                    const auto* batchObj = batch.obj;
                    fprintf(f, "batch %zu obj=%s id=%d start=%llu count=%llu shaderTrail=%d renderer=%d\n",
                            bi,
                            batchObj ? batchObj->name.c_str() : "(null)",
                            batchObj ? batchObj->id : -1,
                            (unsigned long long)batch.vertexStart,
                            (unsigned long long)batch.vertexCount,
                            batch.useTrail ? 1 : 0,
                            batchObj ? (int)batchObj->rendererType : -1);
                    const NSUInteger end = std::min<NSUInteger>((NSUInteger)vertices.size(),
                                                                batch.vertexStart + batch.vertexCount);
                    uint32_t particleIndex = 0;
                    for (NSUInteger vi = batch.vertexStart;
                         vi + 5u < end;
                         vi += 6u, ++particleIndex) {
                        const ParticleVertex& v0 = vertices[(size_t)vi];
                        const ParticleVertex& v1 = vertices[(size_t)vi + 1u];
                        const float edgeWidth = glm::length(glm::vec3(
                            v1.position[0] - v0.position[0],
                            v1.position[1] - v0.position[1],
                            v1.position[2] - v0.position[2]));
                        fprintf(f,
                                "p %u center=%.6f,%.6f,%.6f half=%.6f color=%.6f,%.6f,%.6f,%.6f vel=%.6f,%.6f,%.6f frame=%.6f uv0=%.6f,%.6f rot=%.6f,%.6f,%.6f edge=%.6f\n",
                                particleIndex,
                                v0.position[0], v0.position[1], v0.position[2],
                                v0.texCoordVec4[3],
                                v0.color[0], v0.color[1], v0.color[2], v0.color[3],
                                v0.texCoordVec4C1[0], v0.texCoordVec4C1[1], v0.texCoordVec4C1[2],
                                v0.texCoordVec4C1[3],
                                v0.texCoordVec4[0], v0.texCoordVec4[1],
                                v0.texCoordC2[0], v0.texCoordC2[1], v0.texCoordVec4[2],
                                edgeWidth);
                    }
                }
                ::fclose(f);
                fprintf(stderr, "[ParticleVertexDump] wrote %s\n", dumpPath);
            }
        }
    }
    if (doParticleLogThisFrame) {
        sLog.out("[Particle] name=", pobj.name, " id=", pobj.id,
                 " dt=", dt,
                 " emitted=", emittedThisFrame,
                 " alive=", aliveThisFrame,
                 " verts=", (uint64_t)vertexCount,
                 " max=", effectiveMaxCount,
                 " rate=", pobj.rate,
                 " instRate=", pobj.instanceRate,
                 " instBrightness=", pobj.instanceBrightness,
                 " tex0=", pobj.texture0,
                 " blendMode=", pobj.blendingMode,
                 " overbright=", pobj.overbright,
                 " useWEParticles=", useWEParticles);
        for (size_t childIndex = 0; childIndex < childAliveCounts.size(); ++childIndex) {
            if (childAliveCounts[childIndex] == 0u) continue;
            const auto& childDecl = pobj.children[childIndex];
            const char* childName = childDecl.name.empty() ? "(unnamed)" : childDecl.name.c_str();
            if (childDecl.definition && !childDecl.definition->name.empty()) {
                childName = childDecl.definition->name.c_str();
            }
            sLog.out("[Particle] name=", pobj.name, "/child:", childName,
                     " id=", pobj.id,
                     " childIndex=", (uint64_t)childIndex,
                     " alive=", childAliveCounts[childIndex],
                     " tex0=", childDecl.definition ? childDecl.definition->texture0 : std::string(),
                     " blendMode=", childDecl.definition ? childDecl.definition->blendingMode : 0);
        }
    }
    auto parentFinalAlphaForTrace = [&](const SceneRenderer::ParticleCPU& tp) -> float {
        const float tt = (tp.lifetime > 0.0f) ? clamp01(tp.age / tp.lifetime) : 1.0f;
        float alpha = tp.baseAlpha;
        if (pobj.opAlphaChange) {
            const float m = fadeValue(tt,
                                      pobj.alphaChangeStartTime,
                                      pobj.alphaChangeEndTime,
                                      pobj.alphaChangeStartValue,
                                      pobj.alphaChangeEndValue);
            alpha = tp.baseAlphaInit * m;
        }
        if (pobj.opAlphaFade) {
            alpha *= particleAlphaFadeMultiplierSeconds(tp.age,
                                                        tp.lifetime,
                                                        pobj.fadeIn,
                                                        pobj.fadeOut);
        }
        if (pobj.opOscillateAlpha && tp.oscAlphaFreq > 0.0f) {
            const float w = tp.oscAlphaPhase + tp.oscAlphaFreq * tp.age;
            const float osc = 0.5f + 0.5f * std::sin(w);
            alpha *= lerp1(tp.oscAlphaScaleMin, tp.oscAlphaScaleMax, osc);
        }
        return clamp01(alpha);
    };
    auto childFinalAlphaForTrace = [&](const SceneRenderer::ParticleCPU::ChildCPU::Instance& inst,
                                       const SceneParticleObject& childObj) -> float {
        const float tt = (inst.lifetime > 0.0f) ? clamp01(inst.age / inst.lifetime) : 1.0f;
        float alpha = inst.baseAlpha;
        if (childObj.opAlphaChange) {
            const float m = fadeValue(tt,
                                      childObj.alphaChangeStartTime,
                                      childObj.alphaChangeEndTime,
                                      childObj.alphaChangeStartValue,
                                      childObj.alphaChangeEndValue);
            alpha = inst.baseAlphaInit * m;
        }
        if (childObj.opAlphaFade) {
            alpha *= particleAlphaFadeMultiplierSeconds(inst.age,
                                                        inst.lifetime,
                                                        childObj.fadeIn,
                                                        childObj.fadeOut);
        }
        if (childObj.opOscillateAlpha && inst.oscAlphaFreq > 0.0f) {
            const float w = inst.oscAlphaPhase + inst.oscAlphaFreq * inst.age;
            const float osc = 0.5f + 0.5f * std::sin(w);
            alpha *= lerp1(inst.oscAlphaScaleMin, inst.oscAlphaScaleMax, osc);
        }
        return clamp01(alpha);
    };
    if (const char* traceName = ::getenv("SCENE_PARTICLE_TRACE_NAME")) {
        if (traceName[0] != '\0' && pobj.name.find(traceName) != std::string::npos) {
            bool traceThisFrame = true;
            if (const auto traceFrame = envInt("SCENE_PARTICLE_TRACE_FRAME")) {
                if (*traceFrame >= 0 && ctx.frameIndex != (uint64_t)*traceFrame) {
                    traceThisFrame = false;
                }
            }
            if (traceThisFrame) {
                const auto traceLimitEnv = envInt("SCENE_PARTICLE_TRACE_LIMIT");
                const uint32_t traceLimit = traceLimitEnv.has_value()
                    ? (uint32_t)std::max(0, *traceLimitEnv)
                    : 8u;
                uint32_t printed = 0;
                for (const auto& p : sys.particles) {
                    if (p.age >= p.lifetime) continue;
                    if (printed == 0) {
                        sLog.out("[ParticleTrace] name=", pobj.name,
                                 " id=", pobj.id,
                                 " t=", timeSeconds,
                                 " dt=", dt,
                                 " alive=", aliveThisFrame,
                                 " verts=", (uint64_t)vertexCount);
                    }
                    sLog.out("[ParticleTrace] sample=", printed,
                             " pos=(", p.posScene.x, ",", p.posScene.y, ",", p.posScene.z, ")",
                             " vel=(", p.velScene.x, ",", p.velScene.y, ",", p.velScene.z, ")",
                             " age=", p.age,
                             " life=", p.lifetime,
                             " size=", p.sizeScene,
                             " half=", 0.5f * p.sizeScene,
                             " alpha=", p.baseAlpha,
                             " finalAlpha=", parentFinalAlphaForTrace(p),
                             " color=(", p.color.x, ",", p.color.y, ",", p.color.z, ",", p.color.w, ")",
                             " frame=", p.frame,
                             " frameTimer=", p.frameTimer);
                    for (size_t childIndex = 0; childIndex < p.childParticles.size() && childIndex < pobj.children.size(); ++childIndex) {
                        const auto& childState = p.childParticles[childIndex];
                        if (!childState.enabled) continue;
                        const auto& childDecl = pobj.children[childIndex];
                        const char* childName = childDecl.name.empty() ? "(unnamed)" : childDecl.name.c_str();
                        uint32_t childPrinted = 0;
                        for (const auto& inst : childState.instances) {
                            if (inst.age >= inst.lifetime) continue;
                            sLog.out("[ParticleTraceChild] parentSample=", printed,
                                     " childIndex=", (uint64_t)childIndex,
                                     " child=", childName,
                                     " sample=", childPrinted,
                                     " pos=(", inst.posScene.x, ",", inst.posScene.y, ",", inst.posScene.z, ")",
                                     " vel=(", inst.velScene.x, ",", inst.velScene.y, ",", inst.velScene.z, ")",
                                     " age=", inst.age,
                                     " life=", inst.lifetime,
                                     " size=", inst.sizeScene,
                                     " alpha=", inst.baseAlpha,
                                     " finalAlpha=", childDecl.definition
                                                        ? childFinalAlphaForTrace(inst, *childDecl.definition)
                                                        : inst.baseAlpha);
                            if (++childPrinted >= traceLimit) break;
                        }
                    }
                    if (++printed >= traceLimit) break;
                }
            }
        }
    }
    if (vertexCount == 0) return;

    std::optional<Metal::OptionalSignpostScope> spParticleUpload;
    spParticleUpload.emplace(signpostProfile, "particle.upload");

    const size_t elemSize = useRopeShader
                              ? sizeof(ParticleRopeVertex)
                              : (useWEParticles ? sizeof(ParticleVertex) : sizeof(ParticleInstanceGPU));
    const size_t neededCount = useRopeShader
                                 ? ropeVertices.size()
                                 : (useWEParticles ? vertices.size() : instances.size());
    // Capacity is kept in ELEMENT units tied to elemSize.  A single pobj
    // keeps one renderer type for its lifetime, so we don't have to worry
    // about elemSize changing on an existing buffer — but belt-and-braces:
    // reallocate if byte-capacity would be insufficient, not just unit
    // count.  (`instanceCapacity` tracks the count most recently used, so
    // after a rope→non-rope switch the unit check alone could mis-size.)
    const size_t haveBytes = sys.instanceBuffer ? (size_t)sys.instanceBuffer.length : 0;
    const size_t needBytes = neededCount * elemSize;
    if (!sys.instanceBuffer || haveBytes < needBytes) {
        size_t cap = std::max<size_t>(256, neededCount);
        cap = (cap + 255) & ~((size_t)255);
        sys.instanceBuffer = [m_device newBufferWithLength:cap * elemSize options:MTLResourceStorageModeShared];
        sys.instanceCapacity = cap;
    }
    if (useRopeShader) {
        ::memcpy(sys.instanceBuffer.contents, ropeVertices.data(), ropeVertices.size() * sizeof(ParticleRopeVertex));
    } else if (useWEParticles) {
        ::memcpy(sys.instanceBuffer.contents, vertices.data(), vertices.size() * sizeof(ParticleVertex));
    } else {
        ::memcpy(sys.instanceBuffer.contents, instances.data(), instances.size() * sizeof(ParticleInstanceGPU));
    }
    if (particleMotionRequestedForObject && useWEParticles &&
        !useRopeShader) {
        if (particleMotions.size() != vertices.size()) {
            ctx.temporalParticleMotionShaderUnsupported = true;
        } else {
            const size_t motionCount = particleMotions.size();
            const size_t motionBytes =
                motionCount * sizeof(vector_float2);
            const size_t haveMotionBytes = sys.temporalMotionBuffer
                ? static_cast<size_t>(sys.temporalMotionBuffer.length)
                : 0u;
            if (!sys.temporalMotionBuffer ||
                haveMotionBytes < motionBytes) {
                size_t capacity = std::max<size_t>(256u, motionCount);
                capacity = (capacity + 255u) & ~size_t(255u);
                sys.temporalMotionBuffer =
                    [m_device newBufferWithLength:
                                  capacity * sizeof(vector_float2)
                                           options:
                                  MTLResourceStorageModeShared];
                sys.temporalMotionCapacity = capacity;
            }
            if (!sys.temporalMotionBuffer) {
                ctx.temporalParticleMotionShaderUnsupported = true;
            } else if (motionBytes != 0u) {
                ::memcpy(sys.temporalMotionBuffer.contents,
                         particleMotions.data(), motionBytes);
                ctx.temporalParticleMotionUploadedVertexBytes +=
                    static_cast<std::uint64_t>(motionBytes);
            }
        }
    }
    spParticleUpload.reset();
    std::optional<Metal::OptionalSignpostScope> spParticleEncode;
    spParticleEncode.emplace(signpostProfile, "particle.encode");
    std::optional<Metal::OptionalSignpostScope> spParticleEncodeDetail;
    std::optional<Metal::OptionalSignpostScope> spParticleEncodeSubdetail;

    Metal::BlendMode blend = Metal::BlendMode::Translucent;
    if (pobj.blendingMode == (int)WallpaperEngine::Data::Model::BlendingMode_Additive) blend = Metal::BlendMode::Additive;
    else if (pobj.blendingMode == (int)WallpaperEngine::Data::Model::BlendingMode_Normal) blend = Metal::BlendMode::Translucent;
    else if (pobj.blendingMode == (int)WallpaperEngine::Data::Model::BlendingMode_Translucent) blend = Metal::BlendMode::Translucent;

    id<MTLTexture> particleRefractSnapshot = nil;
    bool particleRefractSnapshotValid = false;

    auto resetParticleEncoderCache = [&]() {
        particleBindings.reset();
        lastParticlePso = nil;
        lastParticleInstanceBuffer = nil;
        lastParticleVertexBufferIndex = UINT32_MAX;
        lastParticleUniformValid = false;
    };

    auto endParticleEncoderForSync = [&]() {
        if (!particleEnc) return;
        const bool ownedTracked = particleEncOwnsTrackedSceneEncoder;
        const bool ownedStandalone = particleEncOwnsStandaloneEncoder;
        [particleEnc endEncoding];
        if (ownedTracked) {
            ctx.encoderBoundaryStats.noteClose(
                TrackedEncoderKind::Scene,
                EncoderBreakReason::SubsystemBoundary);
        } else if (ownedStandalone) {
            ctx.encoderBoundaryStats.noteStandaloneClose(
                StandaloneEncoderSource::Particle);
        }
        particleEnc = nil;
        particleEncOwnsTrackedSceneEncoder = false;
        particleEncOwnsStandaloneEncoder = false;
        particleEncoderReactiveMrt = false;
        resetParticleEncoderCache();
    };

    auto dumpParticleRtTexture = [&](const std::string& stage) {
        if (!dumpParticleRt || !full) return;
        endParticleEncoderForSync();
        endSceneEncoder();
        std::ostringstream label;
        label << "particle" << pobj.id << "_" << dumpParticleRtIndex++ << "_" << stage;
        scheduleObjectRtDump(cmd, full, label.str());
    };
    if (envFlag("SCENE_DUMP_PARTICLE_RT_BEFORE", false)) {
        dumpParticleRtTexture("scene_before");
    }

    auto ensureParticleRefractSnapshot = [&]() -> id<MTLTexture> {
        if (particleRefractSnapshotValid) return particleRefractSnapshot;
        if (!full || fullKnownEmpty) {
            particleRefractSnapshot = m_textures.transparentTexture();
            particleRefractSnapshotValid = (particleRefractSnapshot != nil);
            return particleRefractSnapshot;
        }

        endParticleEncoderForSync();
        endSceneEncoder();

        std::string fullRtName = ctx.fullRtName;
        if (fullRtName.empty()) {
            fullRtName = (full == ctx.fullSecondary) ? "_rt_FullFrameBuffer_Copy" : "_rt_FullFrameBuffer";
        }

        if (full.sampleCount > 1) {
            particleRefractSnapshot = sampleableSceneTextureCtx(ctx, full, fullRtName);
            particleRefractSnapshotValid = (particleRefractSnapshot != nil && particleRefractSnapshot != full);
            return particleRefractSnapshot;
        }

        id<MTLTexture> snapshot = nil;
        if (full == ctx.fullSecondary) {
            snapshot = ctx.fullPrimary ? ctx.fullPrimary : m_rts.getTexture("_rt_FullFrameBuffer");
        } else {
            snapshot = ctx.fullSecondary ? ctx.fullSecondary : m_rts.getTexture("_rt_FullFrameBuffer_Copy");
        }
        if (!snapshot || snapshot == full ||
            snapshot.width != full.width || snapshot.height != full.height) {
            return nil;
        }

        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        if (!blit) return nil;
        frameStats.blitEncoders++;
        const MTLSize size = MTLSizeMake(full.width, full.height, 1);
        [blit copyFromTexture:full
                   sourceSlice:0
                   sourceLevel:0
                  sourceOrigin:MTLOriginMake(0, 0, 0)
                    sourceSize:size
                     toTexture:snapshot
              destinationSlice:0
              destinationLevel:0
             destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];

        particleRefractSnapshot = snapshot;
        particleRefractSnapshotValid = true;
        return particleRefractSnapshot;
    };

    if (signpostProfile) spParticleEncodeDetail.emplace(true, "particle.encode.encoder");
    bool needsWEParticleRefractSnapshot = false;
    if (useWEParticles) {
        if (useRopeShader) {
            needsWEParticleRefractSnapshot = pobj.refractEnabled;
        } else {
            for (const auto& batch : spriteBatches) {
                if (batch.obj && batch.obj->refractEnabled) {
                    needsWEParticleRefractSnapshot = true;
                    break;
                }
            }
        }
    }
    if (needsWEParticleRefractSnapshot) {
        (void)ensureParticleRefractSnapshot();
    }

    // A Metal render encoder's attachment set is immutable. If a diagnostic
    // mix of reactive and ordinary particle systems is requested, close the
    // prior encoder before switching between color-only and MRT variants.
    if (particleEnc &&
        particleEncoderReactiveMrt != particleReactiveMrt) {
        endParticleEncoderForSync();
    }

    // Reuse a single encoder for all particle draws in this frame.
    if (!particleEnc) {
        // Particle PSOs are compiled without a depth attachment format.  A
        // scene encoder left open by a model depth pass therefore cannot be
        // handed off even when the color attachment matches.
        if (!particleReactiveMrt && sceneEnc && sceneEncDst == full &&
            ctx.sceneEncDepth == nil) {
            particleEnc = sceneEnc;
            particleEncOwnsTrackedSceneEncoder = true;
            particleEncOwnsStandaloneEncoder = false;
            particleEncoderReactiveMrt = false;
            sceneEnc = nil;
            sceneEncDst = nil;
            ctx.sceneEncDepth = nil;
            ctx.modelSceneEncoder = nil;
            ctx.modelSceneEncoderDraws = 0;
            particleBindings = sceneBindings;
            sceneBindings.reset();
            particleEnc.label = @"particleEnc";
            // sceneEnc may have a scissor / viewport set from the last
            // image-object draw (e.g. the scissor narrowed to that
            // object's screen bounds).  If we draw particles without
            // resetting, particles OUTSIDE that scissor get clipped
            // out entirely — the Lens Flare / Stars / Smoke-not-visible
            // bug.  Explicitly reset to fullscreen.
            MTLScissorRect fullScissor{0, 0, (NSUInteger)full.width, (NSUInteger)full.height};
            [particleEnc setScissorRect:fullScissor];
            MTLViewport fullVp{0.0, 0.0, (double)full.width, (double)full.height, 0.0, 1.0};
            [particleEnc setViewport:fullVp];
        } else {
            endSceneEncoder();
            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = full;
            rp.colorAttachments[0].loadAction = fullKnownEmpty ? MTLLoadActionClear : MTLLoadActionLoad;
            rp.colorAttachments[0].clearColor = (fullKnownEmpty && ctx.finalSceneClear.has_value())
                ? *ctx.finalSceneClear
                : MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
            // MSAA: if full FB is multisample, resolve into the pool's
            // single-sample sibling on endEncoding so later BLENDMODE
            // reads and the final drawable copy see up-to-date content.
            if (full.sampleCount > 1) {
                id<MTLTexture> resolveTex = (full == ctx.fullSecondary)
                    ? m_rts.getResolveTexture("_rt_FullFrameBuffer_Copy")
                    : m_rts.getResolveTexture("_rt_FullFrameBuffer");
                if (resolveTex && resolveTex != full) {
                    rp.colorAttachments[0].resolveTexture = resolveTex;
                    rp.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
                } else {
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                }
            } else {
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            }
            if (particleReactiveMrt) {
                // Attachment 1 receives explicit zero motion; attachment 2 is
                // the current real-frame particle footprint. Motion loads so
                // interleaved systems do not disturb earlier providers. The
                // first particle MRT encoder clears the private footprint as
                // part of its tile load; later interleaved MRT encoders load
                // it, avoiding a standalone fullscreen clear pass.
                rp.colorAttachments[1].texture = ctx.temporalMotionTexture;
                rp.colorAttachments[1].loadAction = MTLLoadActionLoad;
                rp.colorAttachments[1].storeAction = MTLStoreActionStore;
                rp.colorAttachments[2].texture =
                    ctx.temporalParticleReactiveCurrentMask;
                rp.colorAttachments[2].loadAction =
                    ctx.temporalParticleReactiveCurrentMaskInitialized
                        ? MTLLoadActionLoad
                        : MTLLoadActionClear;
                rp.colorAttachments[2].storeAction = MTLStoreActionStore;
                rp.colorAttachments[2].clearColor =
                    MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
            }
            particleEnc = [cmd renderCommandEncoderWithDescriptor:rp];
            if (particleEnc) {
                particleEncOwnsTrackedSceneEncoder = false;
                particleEncOwnsStandaloneEncoder = true;
                particleEncoderReactiveMrt = particleReactiveMrt;
                ctx.encoderBoundaryStats.noteStandaloneOpen(
                    StandaloneEncoderSource::Particle);
                particleEnc.label = @"particleEnc";
                particleBindings.reset();
                frameStats.renderEncoders++;
                frameStats.otherEncoders++;
                ctx.encoderBoundaryStats.noteLegacyStandalone(
                    StandaloneEncoderSource::Particle);
                if (particleReactiveMrt) {
                    ctx.temporalParticleReactiveCurrentMaskInitialized = true;
                }
            }
        }
        if (particleBindings.cullMode != (int)MTLCullModeNone) {
            [particleEnc setCullMode:MTLCullModeNone];
            particleBindings.cullMode = (int)MTLCullModeNone;
        }
        if (m_depthNoWrite && particleBindings.depthState != m_depthNoWrite) {
            [particleEnc setDepthStencilState:m_depthNoWrite];
            particleBindings.depthState = m_depthNoWrite;
        }
        lastParticlePso = nil;
        lastParticleInstanceBuffer = nil;
        lastParticleVertexBufferIndex = UINT32_MAX;
        lastParticleUniformValid = false;

    }
    spParticleEncodeDetail.reset();

    if (useWEParticles) {
        auto buildParticleUniformFrameState = [&]() {
            return makeParticleProjectionFrame();
        };
        // Independent A/B axis. Disabled reproduces the former per-draw-batch
        // transform preparation; enabled shares the result across this object's
        // batches without changing any uniform values.
        static const bool kPreparedParticleUniformFrame =
            envFlag("SCENE_PARTICLE_PREPARED_UNIFORM_FRAME", true);
        std::optional<ParticleProjectionFrame> preparedParticleUniformFrame;
        if (kPreparedParticleUniformFrame) {
            Metal::OptionalSignpostScope spUniformFrame(
                signpostProfile, "particle.encode.we.uniform_frame");
            const std::array<float, ParticleSystemState::kUniformFrameSignatureSize> signature = {
                particleViewportOrtho.x, particleViewportOrtho.y, scene.cameraFar,
                objOriginParallax.x, objOriginParallax.y, objOrigin3.z,
                objRotZ, objRotY, objRotX,
                objScale3.x, objScale3.y, objScale3.z,
                objOrigin.x, objOrigin.y,
                useOriginalTrailEye ? 1.0f : 0.0f,
                useParticlePerspective ? 1.0f : 0.0f,
                perspEyeDist,
                scene.cameraEye.x, scene.cameraEye.y, scene.cameraEye.z,
                orthoSize.x, orthoSize.y,
                resolution.x, resolution.y,
                objOrigin3.x, objOrigin3.y,
            };
            if (sys.uniformFrameCacheValid && sys.uniformFrameSignature == signature) {
                ParticleProjectionFrame cachedFrame;
                cachedFrame.model = sys.uniformFrameModel;
                cachedFrame.mvp = sys.uniformFrameMvp;
                cachedFrame.modelInv = sys.uniformFrameModelInv;
                cachedFrame.eye = sys.uniformFrameEye;
                preparedParticleUniformFrame.emplace(cachedFrame);
            } else {
                preparedParticleUniformFrame.emplace(buildParticleUniformFrameState());
                sys.uniformFrameSignature = signature;
                sys.uniformFrameModel = preparedParticleUniformFrame->model;
                sys.uniformFrameMvp = preparedParticleUniformFrame->mvp;
                sys.uniformFrameModelInv = preparedParticleUniformFrame->modelInv;
                sys.uniformFrameEye = preparedParticleUniformFrame->eye;
                sys.uniformFrameCacheValid = true;
            }
        }

        static thread_local std::vector<SpriteDrawBatch> weDrawBatches;
        weDrawBatches.clear();
        if (useRopeShader) {
            weDrawBatches.push_back(SpriteDrawBatch{&pobj, 0, vertexCount, useTrail});
        } else {
            weDrawBatches = spriteBatches;
        }

        for (const auto& drawBatch : weDrawBatches) {
        if (!drawBatch.obj || drawBatch.vertexCount == 0) continue;
        const bool batchUseRopeShader = (drawBatch.obj == &pobj) && useRopeShader;
        const bool batchUseTrail = drawBatch.useTrail;
        const SceneParticleObject& pobj = *drawBatch.obj;
        const bool useRopeShader = batchUseRopeShader;
        const bool useTrail = batchUseTrail;

        if (signpostProfile) spParticleEncodeDetail.emplace(true, "particle.encode.we.pipeline");
        if (signpostProfile) spParticleEncodeSubdetail.emplace(true, "particle.encode.we.texture_meta");
        id<MTLTexture> tex0 = nil;
        if (!pobj.texture0.empty()) {
            tex0 = m_textures.tryLoadTexture(pobj.texture0, assets);
        }
        if (!tex0) tex0 = m_textures.whiteTexture();
        if (kRopeWhiteTex && pobj.rendererType == SceneParticleObject::RendererType::Rope) {
            tex0 = m_textures.whiteTexture();
        }

        id<MTLTexture> tex1 = nil;
        if (pobj.normalmapEnabled && !pobj.texture1_normalmap.empty()) {
            tex1 = m_textures.tryLoadTexture(pobj.texture1_normalmap, assets);
        }
        spParticleEncodeSubdetail.reset();

        if (signpostProfile) spParticleEncodeSubdetail.emplace(true, "particle.encode.we.refract_meta");
        id<MTLTexture> tex3 = nil;
        if (pobj.refractEnabled) {
            if (!pobj.texture2_refraction.empty()) {
                tex3 = m_textures.tryLoadTexture(pobj.texture2_refraction, assets);
            }
            if (!tex3) tex3 = particleRefractSnapshotValid ? particleRefractSnapshot : ensureParticleRefractSnapshot();
            if (!tex3) tex3 = m_textures.transparentTexture();
        }
        spParticleEncodeSubdetail.reset();

        // Compose-layer opacity mask (g_Texture6, screen-space).  Loaded here so
        // the uniform flag below reflects actual availability — a missing mask
        // disables masking (matrix stays visible) instead of going fully black.
        if (signpostProfile) spParticleEncodeSubdetail.emplace(true, "particle.encode.we.compose_meta");
        id<MTLTexture> composeMaskTex = nil;
        if (pobj.composeMaskEnabled && !pobj.composeMaskPath.empty()) {
            composeMaskTex = m_textures.tryLoadTexture(pobj.composeMaskPath, assets);
        }
        const bool composeMaskReady = (composeMaskTex != nil);
        spParticleEncodeSubdetail.reset();

        const uint8_t targetSampleCount =
            (uint8_t)std::max<NSUInteger>(1u, full.sampleCount);
        uint32_t featureMask = 0;
        featureMask |= pobj.spritesheetBlend ? (1u << 0) : 0u;
        featureMask |= pobj.spritesheetBlendNPOT ? (1u << 1) : 0u;
        featureMask |= pobj.cutoutEnabled ? (1u << 2) : 0u;
        featureMask |= pobj.alphaToCoverage ? (1u << 3) : 0u;
        featureMask |= pobj.refractEnabled ? (1u << 4) : 0u;
        featureMask |= pobj.lightingEnabled ? (1u << 5) : 0u;
        featureMask |= pobj.doubleSidedLighting ? (1u << 6) : 0u;
        featureMask |= pobj.fogEnabled ? (1u << 7) : 0u;
        featureMask |= pobj.normalmapEnabled ? (1u << 8) : 0u;
        featureMask |= pobj.composeTintEnabled ? (1u << 9) : 0u;
        featureMask |= pobj.composeMaskEnabled ? (1u << 10) : 0u;
        featureMask |= particleReactiveMrt ? (1u << 11) : 0u;
        featureMask |= ((uint32_t)pobj.rendererType & 0xffu) << 16;

        auto planMatches = [&](const ParticleSystemState::PreparedDrawPlan& plan) {
            return plan.object == &pobj &&
                   plan.useRopeShader == useRopeShader &&
                   plan.useTrail == useTrail &&
                   plan.featureMask == featureMask &&
                   plan.blendingMode == pobj.blendingMode &&
                   plan.targetPixelFormat == (uint64_t)full.pixelFormat &&
                   plan.targetSampleCount == targetSampleCount &&
                   plan.texture0Name == pobj.texture0 &&
                   plan.normalmapName == pobj.texture1_normalmap &&
                   plan.composeMaskName == pobj.composeMaskPath &&
                   plan.texture0 == tex0 &&
                   plan.normalmap == tex1 &&
                   plan.composeMask == composeMaskTex &&
                   plan.pipeline && plan.pipeline->ok && plan.pipeline->pso;
        };

        auto buildDrawPlan = [&](ParticleSystemState::PreparedDrawPlan& plan) {
            Metal::OptionalSignpostScope spPlanBuild(
                signpostProfile, "particle.encode.we.plan_build");
            plan = {};
            plan.object = &pobj;
            plan.useRopeShader = useRopeShader;
            plan.useTrail = useTrail;
            plan.featureMask = featureMask;
            plan.blendingMode = pobj.blendingMode;
            plan.targetPixelFormat = (uint64_t)full.pixelFormat;
            plan.targetSampleCount = targetSampleCount;
            plan.texture0Name = pobj.texture0;
            plan.normalmapName = pobj.texture1_normalmap;
            plan.composeMaskName = pobj.composeMaskPath;
            plan.texture0 = tex0;
            plan.normalmap = tex1;
            plan.composeMask = composeMaskTex;

            const auto ss = pobj.texture0.empty()
                ? std::nullopt : m_textures.spritesheetInfo(pobj.texture0);
            plan.spritesheetCols = ss ? std::max(0, ss->cols) : 0;
            plan.spritesheetRows = ss ? std::max(0, ss->rows) : 0;
            plan.spritesheetFrames = ss ? std::max(0, ss->frames) : 0;
            plan.spritesheetNpot = ss && ss->nonPowerOfTwo;
            plan.spritesheetFrameWidth = (ss && ss->frameWidthPx > 0)
                ? (float)ss->frameWidthPx / std::max(1.0f, (float)tex0.width) : 0.0f;
            plan.spritesheetFrameHeight = (ss && ss->frameHeightPx > 0)
                ? (float)ss->frameHeightPx / std::max(1.0f, (float)tex0.height) : 0.0f;
            if (plan.spritesheetFrames > 1) {
                if (ss && ss->frameWidthPx > 0 && ss->frameHeightPx > 0) {
                    plan.textureRatio = (float)ss->frameHeightPx /
                        std::max(1.0f, (float)ss->frameWidthPx);
                } else if (plan.spritesheetCols > 0 && plan.spritesheetRows > 0) {
                    const float frameW = (float)tex0.width / (float)plan.spritesheetCols;
                    const float frameH = (float)tex0.height / (float)plan.spritesheetRows;
                    plan.textureRatio = frameH / std::max(1.0f, frameW);
                } else {
                    plan.textureRatio = (float)tex0.height / std::max(1.0f, (float)tex0.width);
                }
            }
            plan.textureResolution0 = texResolution(tex0);
            if (!pobj.texture0.empty()) {
                if (auto tr = m_textures.texResolution(pobj.texture0)) {
                    plan.textureResolution0 =
                        glm::vec4(tr->texWidth, tr->texHeight, tr->realWidth, tr->realHeight);
                }
                if (auto f = m_textures.texFormat(pobj.texture0)) {
                    plan.textureFormat = (float)(*f);
                }
            }
            if (tex1 && !pobj.texture1_normalmap.empty()) {
                if (auto f = m_textures.texFormat(pobj.texture1_normalmap)) {
                    plan.normalmapFormat = (float)(*f);
                }
            }

            plan.weBlendMode = (uint8_t)pobj.blendingMode;
            if (pobj.blendingMode == (int)WallpaperEngine::Data::Model::BlendingMode_Normal ||
                pobj.blendingMode == (int)WallpaperEngine::Data::Model::BlendingMode_Translucent) {
                plan.weBlendMode =
                    (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent;
            }
            if (kSrcAlphaAdditiveParticles &&
                pobj.blendingMode == (int)WallpaperEngine::Data::Model::BlendingMode_Additive) {
                plan.weBlendMode = Metal::kWEBlendModeSrcAlphaAdditive;
            }
            const ParticleComboKey comboKey{
                useRopeShader,
                !useRopeShader && plan.spritesheetFrames > 0,
                !useRopeShader && pobj.spritesheetBlend,
                !useRopeShader && (pobj.spritesheetBlendNPOT || plan.spritesheetNpot),
                useTrail && !useRopeShader,
                pobj.cutoutEnabled,
                pobj.alphaToCoverage,
                pobj.refractEnabled,
                pobj.lightingEnabled,
                pobj.doubleSidedLighting,
                pobj.fogEnabled,
                tex1 != nil,
                pobj.composeTintEnabled || pobj.composeMaskEnabled,
                plan.textureFormat > 0.0f ? (int)plan.textureFormat : 0,
                plan.normalmapFormat > 0.0f ? (int)plan.normalmapFormat : 0,
                plan.weBlendMode == Metal::kWEBlendModeSrcAlphaAdditive,
            };
            const auto& combos = particleComboMapForKey(comboKey);
            const std::string& shaderBase = useRopeShader
                ? kGenericRopeParticleShader : kGenericParticleShader;
            plan.pipeline = m_we->get(
                shaderBase, combos, assets, full.pixelFormat, plan.weBlendMode,
                std::nullopt, -1, targetSampleCount,
                particleReactiveMrt, particleReactiveMrt, &combos);
        };

        static const bool kPreparedParticleDrawPlan =
            envFlag("SCENE_PARTICLE_PREPARED_DRAW_PLAN", true);
        ParticleSystemState::PreparedDrawPlan legacyDrawPlan;
        ParticleSystemState::PreparedDrawPlan* drawPlan = nullptr;
        if (kPreparedParticleDrawPlan) {
            if (signpostProfile) {
                spParticleEncodeSubdetail.emplace(true, "particle.encode.we.plan_lookup");
            }
            auto it = std::find_if(
                sys.preparedDrawPlans.begin(), sys.preparedDrawPlans.end(),
                [&](const ParticleSystemState::PreparedDrawPlan& candidate) {
                    return candidate.object == &pobj &&
                           candidate.useRopeShader == useRopeShader &&
                           candidate.useTrail == useTrail;
                });
            if (it == sys.preparedDrawPlans.end()) {
                sys.preparedDrawPlans.emplace_back();
                it = std::prev(sys.preparedDrawPlans.end());
            }
            drawPlan = &*it;
            const bool hit = planMatches(*drawPlan);
            spParticleEncodeSubdetail.reset();
            if (!hit) buildDrawPlan(*drawPlan);
        } else {
            drawPlan = &legacyDrawPlan;
            buildDrawPlan(*drawPlan);
        }

        const int ssCols = drawPlan->spritesheetCols;
        const int ssRows = drawPlan->spritesheetRows;
        const int ssFrames = drawPlan->spritesheetFrames;
        const float ssFrameW = drawPlan->spritesheetFrameWidth;
        const float ssFrameH = drawPlan->spritesheetFrameHeight;
        const float texRatio = drawPlan->textureRatio;
        const glm::vec4 texResolution0 = drawPlan->textureResolution0;
        const Metal::WEPipeline* prog = drawPlan->pipeline;
        spParticleEncodeSubdetail.reset();
        spParticleEncodeDetail.reset();
        if (!prog || !prog->ok || !prog->pso) return;

        const bool particleReactiveShaderReady =
            !particleReactiveMrt ||
            (prog->writesMotionOutput &&
             prog->writesMotionCoverageOutput &&
             prog->motionOutputPrefersReactiveMask);
        if (!particleReactiveShaderReady) {
            // The MRT PSO still renders color (unsupported motion attachments
            // use writeMask=None), but the host must reset full Temporal
            // history rather than trusting an absent local footprint.
            ctx.temporalParticleReactiveShaderUnsupported = true;
        }
        const bool particleSparseMotionStreamReady =
            !particleMotionRequestedForObject || useRopeShader ||
            (prog->particleMotionVertexBufferIndex != UINT32_MAX &&
             sys.temporalMotionBuffer != nil);
        if (!particleSparseMotionStreamReady) {
            ctx.temporalParticleMotionShaderUnsupported = true;
        }

        if (signpostProfile) spParticleEncodeDetail.emplace(true, "particle.encode.we.state");
        if (prog->pso != lastParticlePso) {
            [particleEnc setRenderPipelineState:prog->pso];
            lastParticlePso = prog->pso;
        }

        if (sys.instanceBuffer != lastParticleInstanceBuffer || prog->vertexBufferIndex != lastParticleVertexBufferIndex) {
            [particleEnc setVertexBuffer:sys.instanceBuffer offset:0 atIndex:prog->vertexBufferIndex];
            lastParticleInstanceBuffer = sys.instanceBuffer;
            lastParticleVertexBufferIndex = prog->vertexBufferIndex;
        }
        if (particleMotionRequestedForObject && !useRopeShader &&
            prog->particleMotionVertexBufferIndex != UINT32_MAX &&
            sys.temporalMotionBuffer) {
            [particleEnc setVertexBuffer:sys.temporalMotionBuffer
                                  offset:0
                                 atIndex:
                    prog->particleMotionVertexBufferIndex];
        }
        spParticleEncodeDetail.reset();

        if (signpostProfile) spParticleEncodeDetail.emplace(true, "particle.encode.we.uniforms");
        if (signpostProfile) spParticleEncodeSubdetail.emplace(true, "particle.encode.we.uniform_build");
        ParticleProjectionFrame legacyParticleUniformFrame;
        if (!preparedParticleUniformFrame) {
            Metal::OptionalSignpostScope spUniformFrame(
                signpostProfile, "particle.encode.we.uniform_frame");
            legacyParticleUniformFrame = buildParticleUniformFrameState();
        }
        const ParticleProjectionFrame& particleUniformFrame = preparedParticleUniformFrame
            ? *preparedParticleUniformFrame : legacyParticleUniformFrame;
        const glm::mat4& model = particleUniformFrame.model;
        const glm::mat4& mvp = particleUniformFrame.mvp;
        const glm::mat4& modelInv = particleUniformFrame.modelInv;
        const glm::vec3& particleShaderEyePosition = particleUniformFrame.eye;
        auto& vsUBO = prepareZeroedScratch(m_particleVsUniformScratch, prog->vsUniforms.byteSize);
        auto& fsUBO = prepareZeroedScratch(m_particleFsUniformScratch, prog->fsUniforms.byteSize);

        auto applyUniformDefaults = [&](const Metal::WEUniformLayout& layout, std::vector<uint8_t>& ubo) {
            for (const uint32_t memberIndex : layout.defaultMemberIndices) {
                if ((size_t)memberIndex >= layout.members.size()) continue;
                writeUniformDefaultValues(ubo, layout.members[memberIndex]);
            }
        };

        auto applyBuiltins = [&](const Metal::WEUniformLayout& layout, std::vector<uint8_t>& ubo) {
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Time)) {
                const float v = timeSeconds;
                writeUniform(ubo, *m, &v, sizeof(float));
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Frametime)) {
                const float v = std::max(0.0f, dtSeconds);
                writeUniform(ubo, *m, &v, sizeof(float));
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Daytime)) {
                const float v = sceneDaytimeFraction(timeSeconds);
                writeUniform(ubo, *m, &v, sizeof(float));
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Overbright)) {
                const float v = pobj.overbright;
                writeUniform(ubo, *m, &v, sizeof(float));
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_CutoutStart)) {
                const float v = pobj.cutoutStart;
                writeUniform(ubo, *m, &v, sizeof(float));
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_CutoutEnd)) {
                const float v = pobj.cutoutEnd;
                writeUniform(ubo, *m, &v, sizeof(float));
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_CutoutOpacity)) {
                const float v = pobj.cutoutOpacity;
                writeUniform(ubo, *m, &v, sizeof(float));
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_UserAlpha)) {
                const float v = 1.0f;
                writeUniform(ubo, *m, &v, sizeof(float));
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Alpha)) {
                const float v = 1.0f;
                writeUniform(ubo, *m, &v, sizeof(float));
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Color)) {
                const glm::vec3 v(1.0f, 1.0f, 1.0f);
                writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Color4)) {
                const glm::vec4 v(1.0f, 1.0f, 1.0f, 1.0f);
                writeUniform(ubo, *m, &v[0], sizeof(float) * 4);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ModelViewProjectionMatrix)) {
                writeUniform(ubo, *m, &mvp[0][0], sizeof(float) * 16);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ModelMatrix)) {
                writeUniform(ubo, *m, &model[0][0], sizeof(float) * 16);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ModelMatrixInverse)) {
                writeUniform(ubo, *m, &modelInv[0][0], sizeof(float) * 16);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_OrientationUp)) {
                const glm::vec3 v(0.0f, 1.0f, 0.0f);
                writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_OrientationRight)) {
                const glm::vec3 v(1.0f, 0.0f, 0.0f);
                writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_OrientationForward)) {
                const glm::vec3 v(0.0f, 0.0f, 1.0f);
                writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ViewUp)) {
                const glm::vec3 v(0.0f, 1.0f, 0.0f);
                writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ViewRight)) {
                const glm::vec3 v(1.0f, 0.0f, 0.0f);
                writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_EyePosition)) {
                const glm::vec3 v = particleShaderEyePosition;
                writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_RenderVar0)) {
                glm::vec4 v;
                if (useRopeShader) {
                    // Rope shader semantic: x=SegmentMaxCountUnscaled,
                    // y=unused, z=SegmentUVTimeOffset, w=SegmentMaxCount.
                    //
                    // Each segment's UV range is computed as
                    //   uvMin = 1 - trailPos / SegmentMaxCount
                    //   uvMax = uvMin + 1 / SegmentMaxCount
                    //
                    // Our rope renderer now uses the shader's NO-GS else
                    // branch (TRAILRENDERER=0, TRAILSCROLLALPHA=0), which
                    // derives UV from the per-vertex `trailLength` attribute
                    // only — SegmentMaxCount is unused.  Pass 1.0 so the
                    // value is well-defined without influencing output.
                    v = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);
                } else {
                    v = glm::vec4(pobj.trailLength, pobj.trailMaxLength, pobj.trailMinLength, 0.0f);
                }
                writeUniform(ubo, *m, &v[0], sizeof(float) * 4);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_RenderVar1)) {
                const float frameW = (ssFrameW > 0.0f) ? ssFrameW : ((ssCols > 0) ? (1.0f / (float)ssCols) : 1.0f);
                const float frameH = (ssFrameH > 0.0f) ? ssFrameH : ((ssRows > 0) ? (1.0f / (float)ssRows) : 1.0f);
                const float texRatioLocal = texRatio;
                const glm::vec4 v(frameW, frameH, (float)ssFrames, texRatioLocal);
                writeUniform(ubo, *m, &v[0], sizeof(float) * 4);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_TextureResolution_0)) {
                glm::vec4 r = texResolution0;
                writeUniform(ubo, *m, &r[0], sizeof(float) * 4);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_RefractAmount)) {
                writeUniform(ubo, *m, &pobj.refractStrength, sizeof(float));
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LightAmbientColor)) {
                const glm::vec3 v = pobj.lightAmbientColor;
                writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LightSkylightColor)) {
                const glm::vec3 v = pobj.lightSkylightColor;
                writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LightSunColor)) {
                const glm::vec3 v = pobj.lightSunColor;
                writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LightSunDir)) {
                const glm::vec3 v = pobj.lightSunDir;
                writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_FogDistanceColor)) {
                const glm::vec3 v = pobj.fogColor;
                writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
            }
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_FogDistanceParams)) {
                const float start = pobj.fogStartDistance;
                const float range = std::max(0.0001f, pobj.fogEndDistance - pobj.fogStartDistance);
                const glm::vec4 v(start, range, 0.0f, 1.0f);
                writeUniform(ubo, *m, &v[0], sizeof(float) * 4);
            }
        };

        applyUniformDefaults(prog->vsUniforms, vsUBO);
        applyUniformDefaults(prog->fsUniforms, fsUBO);

        applyBuiltins(prog->vsUniforms, vsUBO);
        applyBuiltins(prog->fsUniforms, fsUBO);

        // Compose-layer parent effects (m3 matrix under composite 1322): the
        // particle bypasses the image-only compose-FBO path, so replicate the
        // parent composelayer's additive tint + opacity mask directly.  The
        // uniforms are declared in genericparticle.frag under #if COMPOSE_FX
        // and written here by name (find() returns null when COMPOSE_FX=0).
        if (pobj.composeTintEnabled || pobj.composeMaskEnabled) {
            const float premulFlag = WE::premulAlphaEnabled() ? 1.0f : 0.0f;
            // WEGlobals path (when the compose uniforms land in the packed UBO).
            // For the genericparticle variant they're plain uniforms instead, so
            // these find() calls return null and the plain-uniform writer below
            // injects the values; both paths are harmless no-ops when inactive.
            if (const auto* m = prog->fsUniforms.find("g_ComposeTint")) {
                const float t[4] = {
                    pobj.composeTintColor.r * pobj.composeTintAlpha,
                    pobj.composeTintColor.g * pobj.composeTintAlpha,
                    pobj.composeTintColor.b * pobj.composeTintAlpha,
                    premulFlag};
                writeUniform(fsUBO, *m, t, sizeof(t));
            }
            if (const auto* m = prog->fsUniforms.find("g_ComposeMask")) {
                const float mk[4] = {
                    composeMaskReady ? 1.0f : 0.0f,
                    pobj.composeMaskAlpha, 0.0f, 0.0f};
                writeUniform(fsUBO, *m, mk, sizeof(mk));
            }
        }
        spParticleEncodeSubdetail.reset();

        if (signpostProfile) spParticleEncodeSubdetail.emplace(true, "particle.encode.we.uniform_bind");
        if (!vsUBO.empty() &&
            shouldBindBytes(particleBindings, true, prog->vsUniforms.mslBufferIndex, vsUBO.data(), vsUBO.size())) {
            [particleEnc setVertexBytes:vsUBO.data() length:vsUBO.size() atIndex:prog->vsUniforms.mslBufferIndex];
        }
        if (!fsUBO.empty() &&
            shouldBindBytes(particleBindings, false, prog->fsUniforms.mslBufferIndex, fsUBO.data(), fsUBO.size())) {
            [particleEnc setFragmentBytes:fsUBO.data() length:fsUBO.size() atIndex:prog->fsUniforms.mslBufferIndex];
        }
        spParticleEncodeSubdetail.reset();

        if (signpostProfile) spParticleEncodeSubdetail.emplace(true, "particle.encode.we.plain_uniforms");
        auto writePlainUniform = [&](const Metal::WEPlainUniform& u, bool isVertexStage) {
            const bool overlapsPackedUBO =
                (isVertexStage && !vsUBO.empty() && u.mslBufferIndex == prog->vsUniforms.mslBufferIndex) ||
                (!isVertexStage && !fsUBO.empty() && u.mslBufferIndex == prog->fsUniforms.mslBufferIndex);
            if (overlapsPackedUBO) {
                return;
            }

            auto& buf = prepareZeroedScratch(m_particlePlainUniformScratch, u.byteSize);

            auto write = [&](const void* data, size_t len) {
                if (len > buf.size()) len = buf.size();
                ::memcpy(buf.data(), data, len);
            };

            if (u.hasDefaultValues && !u.defaultValues.empty()) {
                const auto& vals = u.defaultValues;
                switch (u.kind) {
                    case Metal::WEUniformMember::Kind::Float: {
                        const float v = vals[0];
                        write(&v, sizeof(float));
                    } break;
                    case Metal::WEUniformMember::Kind::Int:
                    case Metal::WEUniformMember::Kind::Bool: {
                        const int v = (int)vals[0];
                        write(&v, sizeof(int));
                    } break;
                    case Metal::WEUniformMember::Kind::Vec2: {
                        const float v[2] = {vals[0], vals.size() > 1 ? vals[1] : 0.0f};
                        write(v, sizeof(float) * 2);
                    } break;
                    case Metal::WEUniformMember::Kind::Vec3: {
                        const float v[3] = {vals[0], vals.size() > 1 ? vals[1] : 0.0f, vals.size() > 2 ? vals[2] : 0.0f};
                        write(v, sizeof(float) * 3);
                    } break;
                    case Metal::WEUniformMember::Kind::Vec4: {
                        const float v[4] = {vals[0], vals.size() > 1 ? vals[1] : 0.0f, vals.size() > 2 ? vals[2] : 0.0f, vals.size() > 3 ? vals[3] : 0.0f};
                        write(v, sizeof(float) * 4);
                    } break;
                    default:
                        break;
                }
            }

            switch (u.builtinSlot) {
                case Metal::BuiltinSlot::g_Time:
                    if (u.kind == Metal::WEUniformMember::Kind::Float) {
                        const float v = timeSeconds;
                        write(&v, sizeof(float));
                    }
                    break;
                case Metal::BuiltinSlot::g_Frametime:
                    if (u.kind == Metal::WEUniformMember::Kind::Float) {
                        const float v = std::max(0.0f, dtSeconds);
                        write(&v, sizeof(float));
                    }
                    break;
                case Metal::BuiltinSlot::g_Daytime:
                    if (u.kind == Metal::WEUniformMember::Kind::Float) {
                        const float v = sceneDaytimeFraction(timeSeconds);
                        write(&v, sizeof(float));
                    }
                    break;
                case Metal::BuiltinSlot::g_ModelViewProjectionMatrix:
                    if (u.kind == Metal::WEUniformMember::Kind::Mat4) {
                        write(&mvp[0][0], sizeof(float) * 16);
                    }
                    break;
                case Metal::BuiltinSlot::g_ModelMatrix:
                    if (u.kind == Metal::WEUniformMember::Kind::Mat4) {
                        write(&model[0][0], sizeof(float) * 16);
                    }
                    break;
                case Metal::BuiltinSlot::g_ModelMatrixInverse:
                    if (u.kind == Metal::WEUniformMember::Kind::Mat4) {
                        write(&modelInv[0][0], sizeof(float) * 16);
                    }
                    break;
                case Metal::BuiltinSlot::g_OrientationUp:
                    if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                        const glm::vec3 v(0.0f, 1.0f, 0.0f);
                        write(&v[0], sizeof(float) * 3);
                    }
                    break;
                case Metal::BuiltinSlot::g_OrientationRight:
                    if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                        const glm::vec3 v(1.0f, 0.0f, 0.0f);
                        write(&v[0], sizeof(float) * 3);
                    }
                    break;
                case Metal::BuiltinSlot::g_OrientationForward:
                    if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                        const glm::vec3 v(0.0f, 0.0f, 1.0f);
                        write(&v[0], sizeof(float) * 3);
                    }
                    break;
                case Metal::BuiltinSlot::g_ViewUp:
                    if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                        const glm::vec3 v(0.0f, 1.0f, 0.0f);
                        write(&v[0], sizeof(float) * 3);
                    }
                    break;
                case Metal::BuiltinSlot::g_ViewRight:
                    if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                        const glm::vec3 v(1.0f, 0.0f, 0.0f);
                        write(&v[0], sizeof(float) * 3);
                    }
                    break;
                case Metal::BuiltinSlot::g_EyePosition:
                    if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                        const glm::vec3 v = particleShaderEyePosition;
                        write(&v[0], sizeof(float) * 3);
                    }
                    break;
                case Metal::BuiltinSlot::g_RenderVar0:
                    if (u.kind == Metal::WEUniformMember::Kind::Vec4) {
                        glm::vec4 v;
                        if (useRopeShader) {
                            v = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);
                        } else {
                            v = glm::vec4(pobj.trailLength, pobj.trailMaxLength, pobj.trailMinLength, 0.0f);
                        }
                        write(&v[0], sizeof(float) * 4);
                    }
                    break;
                case Metal::BuiltinSlot::g_RenderVar1:
                    if (u.kind == Metal::WEUniformMember::Kind::Vec4) {
                        const float frameW = (ssFrameW > 0.0f) ? ssFrameW : ((ssCols > 0) ? (1.0f / (float)ssCols) : 1.0f);
                        const float frameH = (ssFrameH > 0.0f) ? ssFrameH : ((ssRows > 0) ? (1.0f / (float)ssRows) : 1.0f);
                        const float texRatioLocal = texRatio;
                        const glm::vec4 v(frameW, frameH, (float)ssFrames, texRatioLocal);
                        write(&v[0], sizeof(float) * 4);
                    }
                    break;
                case Metal::BuiltinSlot::g_TextureResolution_0:
                    if (u.kind == Metal::WEUniformMember::Kind::Vec4) {
                        glm::vec4 r = texResolution0;
                        write(&r[0], sizeof(float) * 4);
                    }
                    break;
                case Metal::BuiltinSlot::g_Overbright:
                    if (u.kind == Metal::WEUniformMember::Kind::Float) {
                        const float v = pobj.overbright;
                        write(&v, sizeof(float));
                    }
                    break;
                case Metal::BuiltinSlot::g_CutoutStart:
                    if (u.kind == Metal::WEUniformMember::Kind::Float) {
                        write(&pobj.cutoutStart, sizeof(float));
                    }
                    break;
                case Metal::BuiltinSlot::g_CutoutEnd:
                    if (u.kind == Metal::WEUniformMember::Kind::Float) {
                        write(&pobj.cutoutEnd, sizeof(float));
                    }
                    break;
                case Metal::BuiltinSlot::g_CutoutOpacity:
                    if (u.kind == Metal::WEUniformMember::Kind::Float) {
                        write(&pobj.cutoutOpacity, sizeof(float));
                    }
                    break;
                case Metal::BuiltinSlot::g_RefractAmount:
                    if (u.kind == Metal::WEUniformMember::Kind::Float) {
                        write(&pobj.refractStrength, sizeof(float));
                    }
                    break;
                case Metal::BuiltinSlot::g_LightAmbientColor:
                    if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                        const glm::vec3 v = pobj.lightAmbientColor;
                        write(&v[0], sizeof(float) * 3);
                    }
                    break;
                case Metal::BuiltinSlot::g_LightSkylightColor:
                    if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                        const glm::vec3 v = pobj.lightSkylightColor;
                        write(&v[0], sizeof(float) * 3);
                    }
                    break;
                case Metal::BuiltinSlot::g_LightSunColor:
                    if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                        const glm::vec3 v = pobj.lightSunColor;
                        write(&v[0], sizeof(float) * 3);
                    }
                    break;
                case Metal::BuiltinSlot::g_LightSunDir:
                    if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                        const glm::vec3 v = pobj.lightSunDir;
                        write(&v[0], sizeof(float) * 3);
                    }
                    break;
                case Metal::BuiltinSlot::g_FogDistanceColor:
                    if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                        const glm::vec3 v = pobj.fogColor;
                        write(&v[0], sizeof(float) * 3);
                    }
                    break;
                case Metal::BuiltinSlot::g_FogDistanceParams:
                    if (u.kind == Metal::WEUniformMember::Kind::Vec4) {
                        const float start = pobj.fogStartDistance;
                        const float range = std::max(0.0001f, pobj.fogEndDistance - pobj.fogStartDistance);
                        const glm::vec4 v(start, range, 0.0f, 1.0f);
                        write(&v[0], sizeof(float) * 4);
                    }
                    break;
                default:
                    break;
            }

            // Compose-layer parent effects (m3 matrix under composite 1322)
            // arrive as plain uniforms in this shader variant (WEGlobals empty),
            // so inject their values here by name.  No-op when COMPOSE_FX is off
            // (the uniforms aren't declared, so they never appear here).
            if (!isVertexStage && u.kind == Metal::WEUniformMember::Kind::Vec4) {
                if (u.name == "g_ComposeTint") {
                    const float t[4] = {
                        pobj.composeTintColor.r * pobj.composeTintAlpha,
                        pobj.composeTintColor.g * pobj.composeTintAlpha,
                        pobj.composeTintColor.b * pobj.composeTintAlpha,
                        WE::premulAlphaEnabled() ? 1.0f : 0.0f};
                    write(t, sizeof(t));
                } else if (u.name == "g_ComposeMask") {
                    const float mk[4] = {
                        composeMaskReady ? 1.0f : 0.0f, pobj.composeMaskAlpha, 0.0f, 0.0f};
                    write(mk, sizeof(mk));
                }
            }

            if (!shouldBindBytes(particleBindings, isVertexStage, u.mslBufferIndex, buf.data(), buf.size())) {
                return;
            }
            if (isVertexStage) {
                [particleEnc setVertexBytes:buf.data() length:buf.size() atIndex:u.mslBufferIndex];
            } else {
                [particleEnc setFragmentBytes:buf.data() length:buf.size() atIndex:u.mslBufferIndex];
            }
        };

        for (const auto& u : prog->vsPlainUniforms) writePlainUniform(u, true);
        for (const auto& u : prog->fsPlainUniforms) writePlainUniform(u, false);
        spParticleEncodeSubdetail.reset();
        spParticleEncodeDetail.reset();

        if (signpostProfile) spParticleEncodeDetail.emplace(true, "particle.encode.we.textures");
        std::array<id<MTLTexture>, 16> texSlots = {tex0, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
        if (tex1) texSlots[1] = tex1; else texSlots[1] = m_textures.blackTexture();
        if (tex3) texSlots[3] = tex3;
        if (composeMaskReady) texSlots[6] = composeMaskTex; // g_Texture6 compose opacity mask

        auto bindTexture = [&](uint8_t index, id<MTLTexture> tex) {
            if (particleBindings.valid && index < EncoderBindings::kMaxFragmentTextures &&
                particleBindings.fsTextures[index] == tex) return;
            if (index < EncoderBindings::kMaxFragmentTextures) {
                particleBindings.fsTextures[index] = tex;
            }
            [particleEnc setFragmentTexture:tex atIndex:index];
        };
        auto bindSampler = [&](uint8_t index, id<MTLSamplerState> sampler) {
            if (particleBindings.valid && index < EncoderBindings::kMaxFragmentTextures &&
                particleBindings.fsSamplers[index] == sampler) return;
            if (index < EncoderBindings::kMaxFragmentTextures) {
                particleBindings.fsSamplers[index] = sampler;
            }
            [particleEnc setFragmentSamplerState:sampler atIndex:index];
        };

        // Force linear-min sampler for particle textures so high-frequency
        // brush V noise gets averaged out at sub-pixel sub-quad density
        // (rope ribbons can pack ~1 sub-quad per screen pixel; the
        // default clamp/repeat samplers point-sample ONE brush texel per
        // fragment and produce alternating opaque/transparent sub-quads
        // when the brush has noisy V edges — see m_samplerParticle
        // comment in SceneRenderer.mm).
        const auto particleSampler = m_samplerParticle ? m_samplerParticle : m_samplerClamp;
        if (!prog->fsTextureBindings.empty()) {
            for (const uint8_t b : prog->fsTextureBindings) {
                id<MTLTexture> tex = (b < texSlots.size()) ? texSlots[b] : nil;
                bindTexture(b, tex ? tex : m_textures.blackTexture());
                bindSampler(b, particleSampler);
            }
        } else {
            bindTexture(0, texSlots[0]);
            bindSampler(0, particleSampler);
        }
        spParticleEncodeDetail.reset();

        if (signpostProfile) spParticleEncodeDetail.emplace(true, "particle.encode.we.draw");
        [particleEnc drawPrimitives:MTLPrimitiveTypeTriangle
                         vertexStart:drawBatch.vertexStart
                         vertexCount:drawBatch.vertexCount];
        if (particleReactiveMrt && particleReactiveShaderReady) {
            ctx.temporalParticleReactiveEncodedIds.insert(particleSystemId);
            ctx.temporalParticleReactiveNoDrawIds.erase(particleSystemId);
        }
        if (particleMotionRequestedForObject &&
            particleReactiveShaderReady &&
            particleSparseMotionStreamReady) {
            ctx.temporalParticleMotionEncodedIds.insert(particleSystemId);
        }
        spParticleEncodeDetail.reset();
        }
    } else {
        if (signpostProfile) spParticleEncodeDetail.emplace(true, "particle.encode.fallback.pipeline");
        id<MTLRenderPipelineState> pso = m_pso.pipeline(Metal::ShaderKind::Particles, 0, blend,
                                                        (uint8_t)std::max<NSUInteger>(1u, full.sampleCount));
        if (pso != lastParticlePso) {
            [particleEnc setRenderPipelineState:pso];
            lastParticlePso = pso;
        }

        if (sys.instanceBuffer != lastParticleInstanceBuffer) {
            [particleEnc setVertexBuffer:sys.instanceBuffer offset:0 atIndex:0];
            lastParticleInstanceBuffer = sys.instanceBuffer;
            lastParticleVertexBufferIndex = 0;
        }

        const FragmentUniforms u{timeSeconds, vector_float2{(float)full.width, (float)full.height}, sceneMaskFlipYDefaultOn(),
                                 vector_float2{1.0f, 1.0f}, vector_float2{0.0f, 0.0f}};
        if (shouldBindBytes(particleBindings, true, 1, &u, sizeof(FragmentUniforms))) {
            [particleEnc setVertexBytes:&u length:sizeof(FragmentUniforms) atIndex:1];
        }
        spParticleEncodeDetail.reset();

        if (signpostProfile) spParticleEncodeDetail.emplace(true, "particle.encode.fallback.texture_meta");
        const float overbright = pobj.overbright;
        float texFmt = 0.0f;
        if (!pobj.texture0.empty()) {
            if (auto f = m_textures.texFormat(pobj.texture0)) texFmt = (float)(*f);
        }
        // NEW: Setup advanced feature parameters
        float normalmapFmt = 0.0f;
        id<MTLTexture> tex1 = nil;
        if (pobj.normalmapEnabled && !pobj.texture1_normalmap.empty()) {
            tex1 = m_textures.tryLoadTexture(pobj.texture1_normalmap, assets);
            if (tex1) {
                if (auto f = m_textures.texFormat(pobj.texture1_normalmap)) normalmapFmt = (float)(*f);
            }
        }

        id<MTLTexture> tex2 = nil;
        if (pobj.refractEnabled && !pobj.texture2_refraction.empty()) {
            tex2 = m_textures.tryLoadTexture(pobj.texture2_refraction, assets);
        }

        const bool useNormalmap = pobj.normalmapEnabled && (tex1 != nil);
        const bool useRefract = pobj.refractEnabled && (tex2 != nil);

        // Compose-layer parent effects (m3 matrix under composite 1322):
        // additive tint + screen-UV opacity mask, replicated per-particle
        // because particles bypass the image-only compose-FBO path.
        const bool composePremul = WE::premulAlphaEnabled();
        id<MTLTexture> composeMaskTex = nil;
        vector_float4 composeTintVal{0.0f, 0.0f, 0.0f, 0.0f};
        vector_float4 composeMaskVal{0.0f, 0.0f, composePremul ? 1.0f : 0.0f, 0.0f};
        if (pobj.composeTintEnabled) {
            composeTintVal = vector_float4{
                pobj.composeTintColor.r * pobj.composeTintAlpha,
                pobj.composeTintColor.g * pobj.composeTintAlpha,
                pobj.composeTintColor.b * pobj.composeTintAlpha,
                1.0f};
        }
        if (pobj.composeMaskEnabled && !pobj.composeMaskPath.empty()) {
            composeMaskTex = m_textures.tryLoadTexture(pobj.composeMaskPath, assets);
            if (composeMaskTex) {
                composeMaskVal.x = 1.0f;
                composeMaskVal.y = pobj.composeMaskAlpha;
            }
        }
        if (!composeMaskTex) composeMaskTex = m_textures.blackTexture();
        spParticleEncodeDetail.reset();

        if (signpostProfile) spParticleEncodeDetail.emplace(true, "particle.encode.fallback.uniforms");
        const ParticleDrawUniforms pu{
            // Base parameters
            vector_float2{(float)ssCols, (float)ssRows}, texFmt, overbright,
            vector_float2{(float)tex0.width, (float)tex0.height},
            pobj.cutoutEnabled ? 1.0f : 0.0f, pobj.cutoutStart, pobj.cutoutEnd, pobj.cutoutOpacity,
            vector_float2{ssFrameW, ssFrameH}, (float)ssFrames,
            pobj.spritesheetBlend ? 1.0f : 0.0f, pobj.spritesheetBlendNPOT ? 1.0f : 0.0f,
            useTrail ? 1.0f : 0.0f, pobj.alphaToCoverage ? 1.0f : 0.0f,
            // NEW: Advanced features
            useNormalmap ? 1.0f : 0.0f, normalmapFmt,
            useRefract ? 1.0f : 0.0f, pobj.refractStrength,
            pobj.lightingEnabled ? 1.0f : 0.0f, pobj.doubleSidedLighting ? 1.0f : 0.0f,
            vector_float3{pobj.lightAmbientColor.r, pobj.lightAmbientColor.g, pobj.lightAmbientColor.b},
            vector_float3{pobj.lightSkylightColor.r, pobj.lightSkylightColor.g, pobj.lightSkylightColor.b},
            vector_float3{pobj.lightSunColor.r, pobj.lightSunColor.g, pobj.lightSunColor.b},
            vector_float3{pobj.lightSunDir.r, pobj.lightSunDir.g, pobj.lightSunDir.b},
            vector_float2{(float)full.width, (float)full.height},
            pobj.fogEnabled ? 1.0f : 0.0f, pobj.fogStartDistance, pobj.fogEndDistance,
            vector_float3{pobj.fogColor.r, pobj.fogColor.g, pobj.fogColor.b},
            composeTintVal, composeMaskVal
        };
        const bool uniformChanged = !lastParticleUniformValid ||
                                    (::memcmp(&lastParticleUniform, &pu, sizeof(ParticleDrawUniforms)) != 0);
        if (uniformChanged) {
            if (shouldBindBytes(particleBindings, true, 2, &pu, sizeof(ParticleDrawUniforms))) {
                [particleEnc setVertexBytes:&pu length:sizeof(ParticleDrawUniforms) atIndex:2];
            }
            if (shouldBindBytes(particleBindings, false, 0, &pu, sizeof(ParticleDrawUniforms))) {
                [particleEnc setFragmentBytes:&pu length:sizeof(ParticleDrawUniforms) atIndex:0];
            }
            lastParticleUniform = pu;
            lastParticleUniformValid = true;
        }
        spParticleEncodeDetail.reset();

        if (signpostProfile) spParticleEncodeDetail.emplace(true, "particle.encode.fallback.textures");
        auto bindTexture = [&](uint8_t index, id<MTLTexture> tex) {
            if (particleBindings.valid && index < EncoderBindings::kMaxFragmentTextures &&
                particleBindings.fsTextures[index] == tex) return;
            if (index < EncoderBindings::kMaxFragmentTextures) {
                particleBindings.fsTextures[index] = tex;
            }
            [particleEnc setFragmentTexture:tex atIndex:index];
        };

        auto bindSampler = [&](uint8_t index, id<MTLSamplerState> sampler) {
            if (particleBindings.valid && index < EncoderBindings::kMaxFragmentTextures &&
                particleBindings.fsSamplers[index] == sampler) return;
            if (index < EncoderBindings::kMaxFragmentTextures) {
                particleBindings.fsSamplers[index] = sampler;
            }
            [particleEnc setFragmentSamplerState:sampler atIndex:index];
        };

        bindTexture(0, tex0);

        // Always bind textures for slots used by the particle shader to satisfy validation.
        if (!tex1) tex1 = m_textures.blackTexture();
        if (!tex2) tex2 = m_textures.blackTexture();
        bindTexture(1, tex1);
        bindTexture(2, tex2);
        bindTexture(3, composeMaskTex); // compose-layer opacity mask (samples sampler 0)

        bool clamp = true;
        if (!pobj.texture0.empty()) {
            if (auto c = m_textures.clampUVs(pobj.texture0)) clamp = *c;
        }
        bindSampler(0, clamp ? m_samplerClamp : m_samplerRepeat);
        spParticleEncodeDetail.reset();

        if (signpostProfile) spParticleEncodeDetail.emplace(true, "particle.encode.fallback.draw");
        [particleEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:instanceCount];
        spParticleEncodeDetail.reset();
    }

    if (dumpParticleRt) {
        dumpParticleRtTexture("scene_after");
    }

    fullKnownEmpty = false;
    invalidateFullPingPongSync();
    spParticleEncode.reset();
}

// ---------------------------------------------------------------------------
// renderParticlesImpl – orchestrator for particle rendering.
// ---------------------------------------------------------------------------
void SceneRenderer::renderParticlesImpl(RenderFrameContext& ctx) {
    auto& scene = *ctx.scene;
    auto& full = ctx.full;
    auto& overlayAfterParticles = ctx.overlayAfterParticles;
    const float timeSeconds = ctx.timeSeconds;

    const bool dbgParticles = particleDebugEnabled();
    const bool forceBurst = particleForceBurstEnabled();
    static int s_lastParticleLogSec = -1;
    const int curLogSec = (int)std::floor(std::max(0.0f, timeSeconds));
    // Log once per wall-clock-second.  In headless single-frame dump mode
    // we want at least the first frame to log even if the binary processes
    // multiple internal warm-up frames before the dump frame, so allow log
    // when SCENE_PARTICLE_DEBUG_FORCE=1 (no throttle).
    static const bool kForceParticleLog = []() {
        const char* s = ::getenv("SCENE_PARTICLE_DEBUG_FORCE");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    const bool doParticleLogThisFrame = dbgParticles && (kForceParticleLog || (curLogSec != s_lastParticleLogSec));
    if (doParticleLogThisFrame && !kForceParticleLog) {
        s_lastParticleLogSec = curLogSec;
    }

    static bool s_printedParticleEnv = false;
    if (!s_printedParticleEnv) {
        s_printedParticleEnv = true;
        const char* rawDbg = ::getenv("SCENE_PARTICLE_DEBUG");
        const char* rawBurst = ::getenv("SCENE_PARTICLE_FORCE_BURST");
        sLog.out("[Particle] debug init rawDebug=", rawDbg ? rawDbg : "(null)",
                 " rawBurst=", rawBurst ? rawBurst : "(null)",
                 " parsedDebug=", dbgParticles, " parsedBurst=", forceBurst,
                 " sceneParticles=", scene.particles.size());
    }

    ParticleRenderState prs;
    prs.resolution = glm::vec2((float)full.width, (float)full.height);
    prs.dbgParticles = dbgParticles;
    prs.forceBurst = forceBurst;
    prs.doParticleLogThisFrame = doParticleLogThisFrame;

    for (const auto& pobj : scene.particles) {
        const bool routedToLateOverlay = std::binary_search(
            ctx.lateParticleOverlayIds.begin(),
            ctx.lateParticleOverlayIds.end(),
            pobj.id);
        if (routedToLateOverlay != ctx.lateParticleOverlayPass) continue;
        renderSingleParticleObject(ctx, pobj, prs);
    }

    if (prs.particleEnc) {
        const bool ownedTracked = prs.particleEncOwnsTrackedSceneEncoder;
        const bool ownedStandalone = prs.particleEncOwnsStandaloneEncoder;
        [prs.particleEnc endEncoding];
        if (ownedTracked) {
            ctx.encoderBoundaryStats.noteClose(
                TrackedEncoderKind::Scene,
                EncoderBreakReason::SubsystemBoundary);
        } else if (ownedStandalone) {
            ctx.encoderBoundaryStats.noteStandaloneClose(
                StandaloneEncoderSource::Particle);
        }
        prs.particleEncOwnsTrackedSceneEncoder = false;
        prs.particleEncOwnsStandaloneEncoder = false;
        prs.particleEncoderReactiveMrt = false;
    }

    if (!overlayAfterParticles.empty()) {
        for (const auto* objPtr : overlayAfterParticles) {
            renderImageObjectImpl(ctx, *objPtr);
        }
        flushPendingColorBlendBatchCtx(ctx);
    }
    endSceneEncoderCtx(ctx, EncoderBreakReason::ScopeComplete);
}

bool SceneRenderer::renderLateParticleOverlay(
    SceneRuntime& scene,
    WallpaperEngine::Assets::AssetLocator& assets,
    id<MTLCommandBuffer> cmd,
    id<MTLTexture> displayTexture,
    float timeSeconds,
    float dtSeconds,
    Metal::OutputScalingMode outputScalingMode,
    std::span<const int> lateParticleOverlayIds,
    RenderResolutionContext resolutionContext) {
    Metal::OptionalSignpostScope lateOverlayScope(
        Metal::signpostProfileEnabled(), "frame.late_particle_overlay");
    if (!cmd || !displayTexture || displayTexture.width == 0 ||
        displayTexture.height == 0) {
        return false;
    }
    if (lateParticleOverlayIds.empty()) return true;

    RenderFrameContext ctx;
    ctx.scene = &scene;
    ctx.assets = &assets;
    ctx.cmd = cmd;
    ctx.drawableTexture = displayTexture;
    ctx.timeSeconds = timeSeconds;
    ctx.outputScalingMode = outputScalingMode;
    ctx.dtSeconds = std::max(0.0f, dtSeconds);
    ctx.frameIndex = m_lateParticleFrameCounter++;
    ctx.lateParticleOverlayIds = lateParticleOverlayIds;
    ctx.lateParticleOverlayPass = true;

    ctx.orthoSize = scene.orthoSize;
    const glm::vec2 authoredOrthoSafe(
        std::max(ctx.orthoSize.x, 1.0f),
        std::max(ctx.orthoSize.y, 1.0f));
    ctx.outputSize = glm::vec2(
        static_cast<float>(displayTexture.width),
        static_cast<float>(displayTexture.height));
    const ViewportScaleMode viewportScaleMode =
        viewportScaleModeForOutput(outputScalingMode);
    static const bool viewportOrthoProjection =
        envFlag("SCENE_VIEWPORT_ORTHO_PROJECTION", true);
    const bool useViewportOrthoProjection =
        viewportOrthoProjection && viewportScaleMode == ViewportScaleMode::Cover;
    ctx.orthoSafe = useViewportOrthoProjection
        ? visibleOrthoSizeForOutput(
              authoredOrthoSafe, ctx.outputSize, viewportScaleMode)
        : authoredOrthoSafe;
    ctx.compSize = useViewportOrthoProjection
        ? safeViewportSize(ctx.outputSize)
        : outputScaledSourceSize(
              authoredOrthoSafe, ctx.outputSize, viewportScaleMode);
    ctx.nearZ = 0.0f;
    ctx.farZ = std::max(scene.cameraFar, 1000.0f);

    // This pass is already in display space; do not let the base render's
    // internal MetalFX extent rescale particle geometry or allocate another
    // full-frame target. Preserve only the epoch for diagnostics.
    ctx.resolution = {
        .displayExtent = {
            static_cast<int>(displayTexture.width),
            static_cast<int>(displayTexture.height),
        },
        .internalExtent = {
            static_cast<int>(displayTexture.width),
            static_cast<int>(displayTexture.height),
        },
        .upscalePath = UpscalePath::Native,
        .epoch = resolutionContext.epoch,
    };
    ctx.fullPrimary = nil;
    ctx.fullSecondary = nil;
    ctx.full = displayTexture;
    ctx.fullRtName.clear();
    ctx.fullKnownEmpty = false;
    ctx.finalSceneClear.reset();
    ctx.finalSceneWriteMask.reset();
    ctx.viewProj = orthographicSceneViewProjection(
        scene, ctx.orthoSafe, ctx.nearZ, ctx.farZ);

    const SceneGraph& graph = sceneGraphForFrame(scene);
    EvaluatedScene evaluatedScene = evaluateScene(scene, graph);
    TransformResolver transformResolver(scene, evaluatedScene);
    ctx.sceneGraph = &graph;
    ctx.evaluatedScene = &evaluatedScene;
    ctx.transformResolver = &transformResolver;

    static const bool encoderBreakStatsEnabled =
        envFlag("SCENE_ENCODER_BREAK_STATS", false);
    ctx.encoderBoundaryStats.enabled = encoderBreakStatsEnabled;
    auto state = interleavedParticlesBegin(ctx);
    interleavedParticlesFlushUpTo(
        ctx, *state, std::numeric_limits<int>::max());
    interleavedParticlesEnd(ctx, *state);
    return true;
}

} // namespace SceneRuntime
