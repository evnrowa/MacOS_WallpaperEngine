// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>

namespace SceneRuntime {

// SceneRenderer historically low-pass filtered the elapsed interval before
// advancing simulation. That is harmless at a fixed render cadence, but a
// Frame-Interpolation schedule intentionally changes real Scene renders from
// every display tick to every second tick. Filtering the resulting 1/30 s
// interval from a 1/60 s starting value permanently drops elapsed time during
// the transition and makes Puppet/particle animation run behind presentation.
//
// FI real frames therefore use the measured scene-clock delta exactly. A mode
// transition also snaps once so returning to the ordinary cadence cannot
// inherit the prior 1/30 s value. The legacy smoothing remains byte-for-byte
// for ordinary full-rate rendering.
[[nodiscard]] inline float resolveSceneSimulationDelta(
    float rawDeltaSeconds,
    float previousSmoothedDeltaSeconds,
    float playbackTimeScale,
    bool preserveElapsedTime,
    bool preservedElapsedTimeLastFrame,
    float smoothingFactor = 0.15f) noexcept {
    const float raw = std::max(0.0f, rawDeltaSeconds);
    const bool cadenceModeChanged =
        preserveElapsedTime != preservedElapsedTimeLastFrame;
    if (playbackTimeScale < 0.999f || preserveElapsedTime ||
        cadenceModeChanged) {
        return raw;
    }
    const float t = std::clamp(smoothingFactor, 0.0f, 1.0f);
    return previousSmoothedDeltaSeconds +
           (raw - previousSmoothedDeltaSeconds) * t;
}

} // namespace SceneRuntime
