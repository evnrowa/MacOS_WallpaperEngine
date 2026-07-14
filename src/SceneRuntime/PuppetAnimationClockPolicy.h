#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "WallpaperEngine/Data/Model/PuppetData.h"

namespace WallpaperEngine::SceneRuntime {

// This is the clock state stored by wallpaper64's animation layer at offsets
// +252 (time), +260 bit 31 (mirrored reverse direction), and +260 bit 30
// (single-playback ended). It is deliberately independent of pose/blend state.
struct PuppetAnimationClockState {
    double time = 0.0;
    bool reversed = false;
    bool ended = false;
};

struct PuppetAnimationFrameSample {
    uint32_t current = 0;
    uint32_t next = 0;
    double fraction = 0.0;
};

inline double puppetAnimationDuration(double fps, uint32_t frameCount) {
    return std::isfinite(fps) && fps > 0.0 && frameCount > 0
        ? static_cast<double>(
              static_cast<float>(frameCount) / static_cast<float>(fps))
        : 0.0;
}

inline double puppetAnimationFrame(double time, double fps) {
    if (!std::isfinite(time) || !std::isfinite(fps) || fps <= 0.0) return 0.0;
    const float frameDuration = 1.0f / static_cast<float>(fps);
    return static_cast<double>(static_cast<float>(time) / frameDuration);
}

inline double puppetAnimationTime(double frame, double fps) {
    if (!std::isfinite(frame) || !std::isfinite(fps) || fps <= 0.0) return 0.0;
    const float frameDuration = 1.0f / static_cast<float>(fps);
    return static_cast<double>(static_cast<float>(frame) * frameDuration);
}

// Matches sub_14014CB70: the discrete current key is clamped to
// [0, frameCount-1], the following key is allowed to be frameCount, and the
// interpolation fraction comes from the frame-local remainder. The renderer's
// decoded-track fallback holds the last available key when that sentinel has no
// decoded sample.
inline PuppetAnimationFrameSample samplePuppetAnimationFrame(
    double time,
    double fps,
    uint32_t frameCount) {
    PuppetAnimationFrameSample result;
    if (!std::isfinite(time) || !std::isfinite(fps) || fps <= 0.0 || frameCount == 0) {
        return result;
    }

    const float frameDuration = 1.0f / static_cast<float>(fps);
    const float sampleTime = static_cast<float>(time);
    const double framePosition = static_cast<double>(sampleTime / frameDuration);
    const double rawFrame = std::trunc(framePosition);
    const double maxCurrent = static_cast<double>(frameCount - 1);
    result.current = static_cast<uint32_t>(std::clamp(rawFrame, 0.0, maxCurrent));
    result.next = std::min<uint32_t>(result.current + 1, frameCount);
    result.fraction = static_cast<double>(std::fmod(sampleTime, frameDuration) / frameDuration);
    return result;
}

// Matches sub_140179F30. Negative time is intentionally not normalized for a
// forward loop/mirror clock: authored scripts use setFrame(negative) as a
// start delay, during which sampling clamps to the first key. Mirrored clocks
// reflect only after crossing the endpoint in their current direction.
inline void advancePuppetAnimationClock(
    PuppetAnimationClockState& state,
    double deltaSeconds,
    double duration,
    Data::Model::PuppetPlaybackMode mode) {
    if (!std::isfinite(deltaSeconds) || !std::isfinite(duration) || duration <= 0.0) {
        return;
    }
    if (mode == Data::Model::PuppetPlaybackMode::Once &&
        (state.ended || state.time >= duration)) {
        return;
    }

    const float durationF = static_cast<float>(duration);
    const float deltaF = static_cast<float>(deltaSeconds);
    const float signedDelta = state.reversed ? -deltaF : deltaF;
    const float nextTime = static_cast<float>(state.time) + signedDelta;

    switch (mode) {
        case Data::Model::PuppetPlaybackMode::PingPong: {
            if (state.reversed) {
                if (nextTime <= 0.0) {
                    state.time = -std::fmod(nextTime, durationF);
                    state.reversed = false;
                } else {
                    state.time = nextTime;
                }
            } else if (nextTime >= durationF) {
                state.time = durationF - std::fmod(nextTime, durationF);
                state.reversed = true;
            } else {
                state.time = nextTime;
            }
            break;
        }
        case Data::Model::PuppetPlaybackMode::Once:
            if (nextTime >= durationF) {
                state.time = durationF;
                state.ended = true;
            } else {
                state.time = nextTime;
            }
            break;
        case Data::Model::PuppetPlaybackMode::Loop:
        default:
            state.time = (nextTime < 0.0f || nextTime >= durationF)
                ? std::fmod(nextTime, durationF)
                : nextTime;
            break;
    }
}

}  // namespace WallpaperEngine::SceneRuntime
