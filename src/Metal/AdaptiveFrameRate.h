#pragma once

namespace Metal {

// The adaptive-frame-rate contract is deliberately kept as a tiny, pure
// function so pacing, diagnostics, UI descriptions, and tests all share the
// same boundary conditions.  In particular, 60 fps is adaptive and the idle
// cap is an exact division (60 -> 30, 61 -> 30.5, 75 -> 37.5).
constexpr bool adaptiveFrameRateActive(bool enabled, double configuredFps) {
    return enabled && configuredFps >= 60.0;
}

constexpr double adaptiveFrameRateEffectiveFps(bool enabled,
                                               double configuredFps,
                                               bool idle) {
    return adaptiveFrameRateActive(enabled, configuredFps) && idle
        ? configuredFps / 2.0
        : configuredFps;
}

// Compile-time boundary matrix.  These assertions make accidental changes to
// the frozen R1 semantics fail every renderer build, without requiring Metal or
// an Objective-C runtime in the test path.
static_assert(adaptiveFrameRateEffectiveFps(false, 120.0, true) == 120.0);
static_assert(adaptiveFrameRateEffectiveFps(true, 0.0, true) == 0.0);
static_assert(adaptiveFrameRateEffectiveFps(true, 30.0, true) == 30.0);
static_assert(adaptiveFrameRateEffectiveFps(true, 59.0, true) == 59.0);
static_assert(adaptiveFrameRateEffectiveFps(true, 60.0, false) == 60.0);
static_assert(adaptiveFrameRateEffectiveFps(true, 60.0, true) == 30.0);
static_assert(adaptiveFrameRateEffectiveFps(true, 61.0, false) == 61.0);
static_assert(adaptiveFrameRateEffectiveFps(true, 61.0, true) == 30.5);
static_assert(adaptiveFrameRateEffectiveFps(true, 75.0, true) == 37.5);
static_assert(adaptiveFrameRateEffectiveFps(true, 90.0, true) == 45.0);
static_assert(adaptiveFrameRateEffectiveFps(true, 120.0, true) == 60.0);

} // namespace Metal
