// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>

namespace Assets::Detail {

// Pure policy shared by the Objective-C++ transport bridge and its standalone
// regression test. Keeping normalization here makes a malformed host rate
// fail closed (paused) rather than leaking NaN into AVPlayer.
struct GlobalVideoPlaybackPolicy {
    static constexpr double kStoppedRateEpsilon = 1e-4;

    bool paused = false;
    double rate = 1.0;

    static double normalizeRate(double value) {
        if (!std::isfinite(value)) return 0.0;
        return std::clamp(value, 0.0, 1.0);
    }

    bool update(bool nextPaused, double nextRate) {
        nextRate = normalizeRate(nextRate);
        if (paused == nextPaused && rate == nextRate) return false;
        paused = nextPaused;
        rate = nextRate;
        return true;
    }

    bool transportMustPause() const {
        return paused || rate <= kStoppedRateEpsilon;
    }

    bool entersTransportPauseFrom(
        const GlobalVideoPlaybackPolicy& previous) const {
        return !previous.transportMustPause() && transportMustPause();
    }

    bool entersExplicitPauseFrom(
        const GlobalVideoPlaybackPolicy& previous) const {
        return !previous.paused && paused;
    }

    static double sceneAnchoredMediaTime(double playStartMedia,
                                         double playStartSceneTime,
                                         double lastSampledSceneTime,
                                         double authoredRate,
                                         double fallback) {
        const double anchored = playStartMedia +
            (lastSampledSceneTime - playStartSceneTime) * authoredRate;
        return std::isfinite(anchored) ? anchored : fallback;
    }
};

} // namespace Assets::Detail
