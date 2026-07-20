#pragma once

#include <algorithm>
#include <cstdlib>

namespace SceneMacOS {

// Two drawables save one full-size CAMetalLayer surface at conventional
// refresh rates. Above 60 fps, or whenever FI is active, the extra drawable is
// required to keep a real render / interpolated present pair from blocking in
// nextDrawable. Apple's MetalFX FI present-helper example likewise fixes the
// layer at three drawables.
constexpr int drawableCountForTargetFps(
    double configuredFps,
    bool frameInterpolationEnabled = false) {
    return configuredFps > 60.0 || frameInterpolationEnabled ? 3 : 2;
}

inline int requestedDrawableCount(
    double configuredFps,
    bool frameInterpolationEnabled = false) {
    if (const char* s = ::getenv("SCENE_CAMETAL_MAX_DRAWABLES"); s && s[0]) {
        return std::clamp(std::atoi(s), 2, 3);
    }
    return drawableCountForTargetFps(
        configuredFps, frameInterpolationEnabled);
}

static_assert(drawableCountForTargetFps(0.0) == 2);
static_assert(drawableCountForTargetFps(60.0) == 2);
static_assert(drawableCountForTargetFps(60.0, true) == 3);
static_assert(drawableCountForTargetFps(60.5) == 3);
static_assert(drawableCountForTargetFps(120.0) == 3);

} // namespace SceneMacOS
