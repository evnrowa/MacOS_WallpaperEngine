#pragma once

#include <algorithm>
#include <cmath>

namespace Metal::PlaybackTransition {

// Keep the transition policy in one place so the Metal scene clock,
// AVPlayer-backed scene textures, and top-level video backend all use the same
// playback-rate endpoint and duration semantics. Render cadence deliberately
// remains at the configured target until the zero-rate endpoint is presented.
inline constexpr double kDurationSeconds = 0.6;
inline constexpr double kEndpointEpsilon = 1e-4;

inline double clampScale(double value) {
    return std::clamp(value, 0.0, 1.0);
}

inline bool atEndpoint(double value, double endpoint) {
    return std::fabs(clampScale(value) - clampScale(endpoint)) <=
           kEndpointEpsilon;
}

inline bool active(double current, double target) {
    return !atEndpoint(current, target);
}

// Advances the playback rate by a real-time amount. The returned rate is the
// rate for the *next* interval; callers should integrate the just-finished
// interval using the previous rate so independently-clocked video stays in
// lockstep with the scene clock.
inline double advance(double current,
                      double target,
                      double elapsedSeconds,
                      double durationSeconds = kDurationSeconds) {
    current = clampScale(current);
    target = clampScale(target);
    if (atEndpoint(current, target)) return target;

    const double step = durationSeconds > kEndpointEpsilon
        ? std::max(0.0, elapsedSeconds) / durationSeconds
        : 1.0;
    return current < target
        ? std::min(target, current + step)
        : std::max(target, current - step);
}

} // namespace Metal::PlaybackTransition
