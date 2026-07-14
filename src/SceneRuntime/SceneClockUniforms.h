#pragma once

#include "SceneFakeClock.h"

#include <algorithm>
#include <ctime>

namespace SceneRuntime {

inline float sceneDaytimeFraction(float sceneTimeSeconds) {
    const auto fakeMs = sceneFakeClockBaseMs();
    const std::time_t now = fakeMs
        ? static_cast<std::time_t>(*fakeMs / 1000 + sceneTimeSeconds)
        : std::time(nullptr);
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    const float seconds = static_cast<float>(local.tm_hour * 3600 + local.tm_min * 60 + local.tm_sec);
    return std::clamp(seconds / 86400.0f, 0.0f, 1.0f);
}

} // namespace SceneRuntime
