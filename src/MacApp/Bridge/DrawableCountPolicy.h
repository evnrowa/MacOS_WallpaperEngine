#pragma once

#include <algorithm>
#include <cstdlib>

namespace SceneMacOS {

// Two drawables save one full-size CAMetalLayer surface at conventional
// refresh rates. Above 60 fps, the extra drawable is required to keep a
// moderately expensive scene from blocking in nextDrawable long enough to
// miss the following display-link tick.
constexpr int drawableCountForTargetFps(double configuredFps) {
    return configuredFps > 60.0 ? 3 : 2;
}

inline int requestedDrawableCount(double configuredFps) {
    if (const char* s = ::getenv("SCENE_CAMETAL_MAX_DRAWABLES"); s && s[0]) {
        return std::clamp(std::atoi(s), 2, 3);
    }
    return drawableCountForTargetFps(configuredFps);
}

static_assert(drawableCountForTargetFps(0.0) == 2);
static_assert(drawableCountForTargetFps(60.0) == 2);
static_assert(drawableCountForTargetFps(60.5) == 3);
static_assert(drawableCountForTargetFps(120.0) == 3);

} // namespace SceneMacOS
