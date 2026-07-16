#pragma once

#include <os/log.h>
#include <os/signpost.h>

#include "Metal/SignpostCpuAccumulator.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace Metal {

inline os_log_t signpostLog() {
    static os_log_t s_log = os_log_create("scene.macos", "frame");
    return s_log;
}

namespace detail {
// Lightweight per-scope CPU accumulator, gated by SCENE_SIGNPOST_CPU=1.  Lets
// us get a per-scope breakdown by name (frame.evaluate vs frame.encode.objects
// vs …) without Instruments running.  Summary printed at process exit via
// atexit (NSApp terminate -> exit(0) runs atexit handlers).
//
// Each scope records BOTH wall-clock time (steady_clock) and on-CPU thread
// time (CLOCK_THREAD_CPUTIME_ID).  The gap (stall = wall - cpu) is the time
// the thread spent *blocked* (waiting on the GPU, a drawable, a lock, …)
// rather than computing — the signal for diagnosing "low CPU load but long
// frame time".
inline std::size_t signpostCpuSampleCapacity() {
    static const std::size_t capacity = []() {
        constexpr std::size_t kDefault = 4096;
        constexpr unsigned long long kMinimum = 32;
        constexpr unsigned long long kMaximum = 65536;
        const char* value = ::getenv("SCENE_SIGNPOST_CPU_SAMPLE_CAP");
        if (!value || !value[0]) return kDefault;

        errno = 0;
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(value, &end, 10);
        if (errno != 0 || end == value || !end || *end != '\0' ||
            parsed < kMinimum || parsed > kMaximum) {
            return kDefault;
        }
        return static_cast<std::size_t>(parsed);
    }();
    return capacity;
}
inline SignpostCpuAccumulator& signpostCpuAcc() {
    static SignpostCpuAccumulator a(signpostCpuSampleCapacity());
    return a;
}
inline bool signpostCpuEnabled() {
    static const bool on = []() {
        const char* s = ::getenv("SCENE_SIGNPOST_CPU");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    return on;
}
inline bool osSignpostEnabled() {
    static const bool on = []() {
        const char* s = ::getenv("SCENE_OS_SIGNPOST");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    return on;
}
// On-CPU time of the calling thread, in milliseconds.  Excludes time the
// thread spent blocked/sleeping — so (wall - threadCpuMs) isolates stalls.
inline double threadCpuMs() {
#if defined(CLOCK_THREAD_CPUTIME_ID)
    struct timespec ts;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
#else
    return 0.0;
#endif
}
inline void signpostCpuRegisterAtexit();
struct SignpostCpuManualToken {
    SignpostCpuAccumulator::Token epoch;
    std::chrono::steady_clock::time_point wallStart;
    double cpuStartMs = 0.0;
    bool active = false;
};
inline SignpostCpuManualToken signpostCpuBeginManual() {
    SignpostCpuManualToken token;
    if (!signpostCpuEnabled()) return token;
    signpostCpuRegisterAtexit();
    token.epoch = signpostCpuAcc().beginToken();
    token.wallStart = std::chrono::steady_clock::now();
    token.cpuStartMs = threadCpuMs();
    token.active = true;
    return token;
}
inline void signpostCpuAddManual(const char* name,
                                 const SignpostCpuManualToken& token) {
    if (!token.active) return;
    const double wallMs = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - token.wallStart).count();
    const double cpuMs = threadCpuMs() - token.cpuStartMs;
    (void)signpostCpuAcc().record(name, token.epoch, wallMs, cpuMs);
}
inline void signpostCpuPrint() {
    // Copy one bounded snapshot under the accumulator lock, then sort and
    // print without blocking active profiling threads.
    const SignpostCpuSnapshot snapshot = signpostCpuAcc().snapshot();
    std::fprintf(stderr,
                 "[SignpostCPU] per-scope wall / cpu / stall (avg ms, n):\n");
    for (const auto& [name, v] : snapshot.scopes) {
        if (v.count == 0) continue;
        const double n = (double)v.count;
        const double wall = v.totalWallMs / n;
        const double cpu = v.totalCpuMs / n;
        const double stall = std::max(0.0, wall - cpu);
        const double stallPct = (wall > 1e-9) ? (100.0 * stall / wall) : 0.0;

        std::vector<double> wallSamples;
        std::vector<double> cpuSamples;
        wallSamples.reserve(v.percentileSamples.size());
        cpuSamples.reserve(v.percentileSamples.size());
        for (const SignpostCpuSample& sample : v.percentileSamples) {
            wallSamples.push_back(sample.wallMs);
            cpuSamples.push_back(sample.cpuMs);
        }
        std::sort(wallSamples.begin(), wallSamples.end());
        std::sort(cpuSamples.begin(), cpuSamples.end());
        const double wallP50 =
            SignpostCpuAccumulator::percentileFromSorted(wallSamples, 0.50);
        const double wallP95 =
            SignpostCpuAccumulator::percentileFromSorted(wallSamples, 0.95);
        const double cpuP50 =
            SignpostCpuAccumulator::percentileFromSorted(cpuSamples, 0.50);
        const double cpuP95 =
            SignpostCpuAccumulator::percentileFromSorted(cpuSamples, 0.95);
        std::fprintf(stderr,
                     "  %-26s wall %.4f p50 %.4f p95 %.4f  cpu %.4f p50 %.4f p95 %.4f  stall %.4f (%4.1f%%)  (n=%llu)",
                     name.c_str(), wall, wallP50, wallP95,
                     cpu, cpuP50, cpuP95, stall, stallPct,
                     (unsigned long long)v.count);
        if (v.percentileSamples.size() < v.count) {
            std::fprintf(stderr,
                         " percentileSamples=%zu/%llu",
                         v.percentileSamples.size(),
                         (unsigned long long)v.count);
        }
        std::fputc('\n', stderr);
    }
}
inline void signpostCpuRegisterAtexit() {
    static std::once_flag once;
    std::call_once(once, []() {
        (void)signpostCpuAcc();
        ::atexit(detail::signpostCpuPrint);
    });
}
}  // namespace detail

inline void resetSignpostCpu() {
    if (!detail::signpostCpuEnabled()) return;
    detail::signpostCpuAcc().reset();
}

inline bool signpostProfileEnabled() {
    return detail::signpostCpuEnabled() || detail::osSignpostEnabled();
}

// RAII interval helper.  Open Instruments → "os_signpost" → subsystem
// `scene.macos` category `frame` with SCENE_OS_SIGNPOST=1 to see intervals.
// Set SCENE_SIGNPOST_CPU=1 for a lightweight per-scope wall/cpu/stall
// breakdown printed at exit (no Instruments). Percentile samples use a paired
// per-scope reservoir capped by SCENE_SIGNPOST_CPU_SAMPLE_CAP (default 4096,
// accepted range 32...65536); count and averages always cover every sample.
class SignpostScope {
public:
    explicit SignpostScope(const char* name) : m_name(name) {
        if (detail::osSignpostEnabled()) {
            m_log = signpostLog();
            m_id = os_signpost_id_generate(m_log);
            if (m_id != OS_SIGNPOST_ID_INVALID && os_signpost_enabled(m_log)) {
                os_signpost_interval_begin(m_log, m_id, "frame", "%s", m_name);
            }
        }
        if (detail::signpostCpuEnabled()) {
            detail::signpostCpuRegisterAtexit();
            m_cpuToken = detail::signpostCpuAcc().beginToken();
            m_wallStart = std::chrono::steady_clock::now();
            m_cpuStartMs = detail::threadCpuMs();
            m_cpuTimed = true;
        }
    }
    ~SignpostScope() {
        if (m_id != OS_SIGNPOST_ID_INVALID && os_signpost_enabled(m_log)) {
            os_signpost_interval_end(m_log, m_id, "frame", "%s", m_name);
        }
        if (m_cpuTimed) {
            const double wallMs = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - m_wallStart)
                                      .count();
            const double cpuMs = detail::threadCpuMs() - m_cpuStartMs;
            (void)detail::signpostCpuAcc().record(
                m_name, m_cpuToken, wallMs, cpuMs);
        }
    }
    SignpostScope(const SignpostScope&) = delete;
    SignpostScope& operator=(const SignpostScope&) = delete;

private:
    const char* m_name = nullptr;
    os_log_t m_log = nullptr;
    os_signpost_id_t m_id = OS_SIGNPOST_ID_INVALID;
    bool m_cpuTimed = false;
    SignpostCpuAccumulator::Token m_cpuToken;
    std::chrono::steady_clock::time_point m_wallStart;
    double m_cpuStartMs = 0.0;
};

class OptionalSignpostScope {
public:
    OptionalSignpostScope(bool enabled, const char* name) {
        if (enabled) {
            m_scope.emplace(name);
        }
    }

private:
    std::optional<SignpostScope> m_scope;
};

} // namespace Metal
