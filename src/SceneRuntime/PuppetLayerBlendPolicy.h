#pragma once

#include <algorithm>
#include <cmath>

namespace WallpaperEngine::SceneRuntime {

// Runtime bits are deliberately separate from the authored fields. The
// original player retires a non-mirrored blend-in bit after the transition,
// but our SceneObject remains the source of live script/config updates and is
// reapplied to the controller every frame.
struct PuppetLayerBlendRuntimeState {
    bool blendInActive = false;
    bool blendOutActive = false;
};

inline PuppetLayerBlendRuntimeState makePuppetLayerBlendRuntimeState(
    bool blendIn,
    bool blendOut,
    bool mirroredPlayback) {
    return {
        .blendInActive = blendIn,
        // wallpaper64 clears authored blend-out for non-mirrored clips when
        // constructing an animation layer. Mirrored playback keeps it so the
        // two ends of every triangle-wave cycle can cross-fade.
        .blendOutActive = blendOut && mirroredPlayback,
    };
}

inline float puppetLayerBlendWindow(
    double duration,
    float blendTime) {
    if (!std::isfinite(duration) || !std::isfinite(blendTime)) return 0.0f;
    return static_cast<float>(std::min(duration * 0.5, static_cast<double>(blendTime)));
}

inline float evaluatePuppetLayerBlend(
    float authoredBlend,
    double duration,
    double sampleTime,
    float blendTime,
    bool mirroredPlayback,
    PuppetLayerBlendRuntimeState& state) {
    float weight = std::max(0.0f, authoredBlend);
    constexpr float kTransitionEpsilon = 1.1920929e-7f;
    const float window = puppetLayerBlendWindow(duration, blendTime);
    const bool validWindow =
        std::min(duration, static_cast<double>(blendTime)) > kTransitionEpsilon &&
        window > kTransitionEpsilon;

    if (state.blendInActive) {
        const float factor = validWindow
            ? std::clamp(static_cast<float>(sampleTime) / window, 0.0f, 1.0f)
            : 1.0f;
        weight *= factor;

        // wallpaper64 keeps this bit for mirrored clips so the fade repeats
        // whenever the sample clock returns to the first endpoint. Ordinary
        // looping/single clips retire it after their initial fade-in.
        if (!mirroredPlayback && factor >= 1.0f) {
            state.blendInActive = false;
        }
    }

    if (state.blendOutActive) {
        const float factor = validWindow
            ? std::clamp(
                  static_cast<float>(duration - sampleTime) / window,
                  0.0f,
                  1.0f)
            : 1.0f;
        weight *= factor;
    }

    return weight;
}

} // namespace WallpaperEngine::SceneRuntime
