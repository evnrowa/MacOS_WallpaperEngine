#pragma once

// Injectable fake wall-clock for headless/deterministic runs. Both the live clock text (xy's JS
// clock script via `new Date()`) and the time-stage SYNC mode (localClockSecondsNow) otherwise read
// the REAL system time, so any two captures taken minutes apart differ in the clock region — which
// makes headless A/B of the clock/media UI impossible (a confound that cost a whole debugging
// session). Set one of:
//   SCENE_FAKE_CLOCK_EPOCH=<unix seconds, may be fractional>   — full deterministic timestamp
//   SCENE_FAKE_CLOCK="HH:MM[:SS]"                              — time-of-day today (local tz)
// Returns the base wall-clock as Unix MILLISECONDS, or nullopt when unset (→ real clock).
// The JS Date shim advances it by the deterministic scene time (`__now`) so the clock TICKS
// reproducibly under SCENE_HEADLESS_STEP_DT.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <optional>

namespace SceneRuntime {

inline std::optional<int64_t> sceneFakeClockBaseMs() {
    if (const char* e = std::getenv("SCENE_FAKE_CLOCK_EPOCH"); e && e[0]) {
        char* end = nullptr;
        const double secs = std::strtod(e, &end);
        if (end != e) return static_cast<int64_t>(secs * 1000.0);
    }
    if (const char* c = std::getenv("SCENE_FAKE_CLOCK"); c && c[0]) {
        int hh = 0, mm = 0, ss = 0;
        if (std::sscanf(c, "%d:%d:%d", &hh, &mm, &ss) >= 2) {
            std::time_t now = std::time(nullptr);
            std::tm lt{};
#if defined(_WIN32)
            localtime_s(&lt, &now);
#else
            localtime_r(&now, &lt);
#endif
            lt.tm_hour = hh;
            lt.tm_min = mm;
            lt.tm_sec = ss;
            const std::time_t t = std::mktime(&lt);  // today's date at the requested time, local tz
            if (t != (std::time_t)-1) return static_cast<int64_t>(t) * 1000;
        }
    }
    return std::nullopt;
}

}  // namespace SceneRuntime
