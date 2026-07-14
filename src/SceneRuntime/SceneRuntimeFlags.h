#pragma once

// Named SCENE_* runtime flag accessors (feature toggles + debug switches), each read
// once and memoized. Built on the cached primitives in RuntimeEnvOptions.h. Pulled out
// of SceneRendererHelpers.h so callers can query a specific flag without the renderer /
// Metal surface. (This is the plan's "SceneDebugOptions" candidate; named for what it
// actually holds, since several entries are behavior toggles rather than debug-only.)

#include <cstdlib>

#include "SceneRuntime/RuntimeEnvOptions.h"  // cachedGetenv

namespace SceneRuntime {

inline bool particleDebugEnabled() {
    static const bool s_val = [] {
        const char* s = cachedGetenv("SCENE_PARTICLE_DEBUG");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    return s_val;
}

inline bool probeDepthParallaxEnabled() {
    static const bool s_val = [] {
        const char* s = cachedGetenv("SCENE_PROOF_DEPTHPARALLAX");
        return s && s[0] == '1';
    }();
    return s_val;
}

inline bool prewarmWEEnabled() {
    static const bool s_val = [] {
        const char* s = cachedGetenv("SCENE_WE_PREWARM_SHADERS");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    return s_val;
}

inline bool particleForceBurstEnabled() {
    static const bool s_val = [] {
        const char* s = cachedGetenv("SCENE_PARTICLE_FORCE_BURST");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    return s_val;
}

inline int particleForceBurstCount() {
    static const int s_val = [] {
        const char* s = cachedGetenv("SCENE_PARTICLE_FORCE_BURST");
        if (!s || !s[0]) return 0;
        const int v = std::atoi(s);
        return (v <= 0) ? 0 : v;
    }();
    return s_val;
}

inline float sceneMaskFlipYDefaultOn() {
    static const float s_val = [] {
        const char* s = cachedGetenv("SCENE_MASK_FLIP_Y");
        if (!s) return 0.0f;
        if (s[0] == '0' && s[1] == '\0') return 0.0f;
        return 1.0f;
    }();
    return s_val;
}

}  // namespace SceneRuntime
