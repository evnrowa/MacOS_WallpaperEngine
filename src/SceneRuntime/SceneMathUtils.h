#pragma once

// Pure scalar/vector math + deterministic PRNG + particle alpha-fade curves. No Metal,
// no env, no project types — pulled out of SceneRendererHelpers.h so this math is
// reusable on its own. (SceneRuntime::rand01/randRange/randRange3 here take a uint32_t&
// seed; SceneParticleRandom.h provides distinct SceneParticleRandom& overloads — the two
// coexist as overloads, same as before this split.)

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <glm/glm.hpp>

namespace SceneRuntime {

inline float lerp1(float a, float b, float t) {
    return a + (b - a) * t;
}

inline float clamp01(float v) {
    return std::max(0.0f, std::min(1.0f, v));
}

inline float smoothstep01(float t) {
    t = clamp01(t);
    return t * t * (3.0f - 2.0f * t);
}

inline float fadeValue(float life, float startTime, float endTime, float startValue, float endValue) {
    if (endTime <= startTime) {
        return (life < startTime) ? startValue : endValue;
    }
    const float t = clamp01((life - startTime) / (endTime - startTime));
    return lerp1(startValue, endValue, t);
}

inline uint32_t xorshift32(uint32_t& s) {
    if (s == 0) s = 0x6d2b79f5u;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

inline float rand01(uint32_t& s) {
    const uint32_t v = xorshift32(s) & 0x00ffffffu;
    return (float)v / (float)0x01000000u;
}

inline float randRange(uint32_t& s, float a, float b) {
    return lerp1(a, b, rand01(s));
}

inline glm::vec3 randRange3(uint32_t& s, const glm::vec3& a, const glm::vec3& b) {
    return glm::vec3(randRange(s, a.x, b.x), randRange(s, a.y, b.y), randRange(s, a.z, b.z));
}

inline glm::vec2 randomUnitCircle(uint32_t& s) {
    const float ang = rand01(s) * 6.28318530718f;
    return glm::vec2(std::cos(ang), std::sin(ang));
}

inline glm::vec2 randomInDisk(uint32_t& s) {
    // Uniform disk.
    const float r = std::sqrt(rand01(s));
    return randomUnitCircle(s) * r;
}

inline float fadeAlpha01(float tNorm, float fadeIn, float fadeOut) {
    float a = 1.0f;
    if (fadeIn > 0.0f && tNorm <= fadeIn) {
        a *= clamp01(tNorm / std::max(fadeIn, 1e-6f));
    }
    if (fadeOut < 1.0f && tNorm > fadeOut) {
        const float outT = (tNorm - fadeOut) / std::max(1.0f - fadeOut, 1e-6f);
        a *= clamp01(1.0f - outT);
    }
    return clamp01(a);
}

inline float particleAlphaFadeMultiplier01(float life, float fadeInTime, float fadeOutTime) {
    life = clamp01(life);
    fadeInTime = clamp01(fadeInTime);
    fadeOutTime = clamp01(fadeOutTime);

    // Match CParticle::createAlphaFadeOperator: fade times are normalized
    // lifetime positions, and fade-in takes precedence when the ranges overlap.
    if (life <= fadeInTime) {
        return fadeValue(life, 0.0f, fadeInTime, 0.0f, 1.0f);
    }
    if (life > fadeOutTime) {
        return 1.0f - fadeValue(life, fadeOutTime, 1.0f, 0.0f, 1.0f);
    }
    return 1.0f;
}

inline float particleAlphaFadeMultiplierSeconds(float ageSeconds,
                                                float lifetimeSeconds,
                                                float fadeInSeconds,
                                                float fadeOutSeconds) {
    if (lifetimeSeconds <= 0.0f) return 1.0f;
    const float life = clamp01(ageSeconds / lifetimeSeconds);
    float mul = 1.0f;
    if (fadeInSeconds > 0.0f) {
        const float fadeInEnd = std::min(1.0f, fadeInSeconds / lifetimeSeconds);
        if (fadeInEnd > 0.0f && life < fadeInEnd) {
            mul *= fadeValue(life, 0.0f, fadeInEnd, 0.0f, 1.0f);
        }
    }
    if (fadeOutSeconds > 0.0f) {
        const float fadeOutStart = std::max(0.0f, 1.0f - (fadeOutSeconds / lifetimeSeconds));
        if (life > fadeOutStart) {
            mul *= 1.0f - fadeValue(life, fadeOutStart, 1.0f, 0.0f, 1.0f);
        }
    }
    return clamp01(mul);
}

}  // namespace SceneRuntime
