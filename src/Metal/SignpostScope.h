#pragma once

#include <os/log.h>
#include <os/signpost.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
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
struct ScopeAcc {
    double wallMs = 0.0;
    double cpuMs = 0.0;
    uint64_t count = 0;
    std::vector<double> wallSamples;
    std::vector<double> cpuSamples;
};
struct SignpostCpuAcc {
    std::mutex mtx;
    std::unordered_map<std::string, ScopeAcc> map;  // name -> {wall, cpu, count}
};
inline SignpostCpuAcc& signpostCpuAcc() {
    static SignpostCpuAcc a;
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
inline void signpostCpuAddManual(const char* name,
                                 std::chrono::steady_clock::time_point wallStart,
                                 double cpuStartMs) {
    if (!signpostCpuEnabled()) return;
    const double wallMs = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - wallStart).count();
    const double cpuMs = threadCpuMs() - cpuStartMs;
    auto& a = signpostCpuAcc();
    std::lock_guard<std::mutex> lk(a.mtx);
    auto& e = a.map[name];
    e.wallMs += wallMs;
    e.cpuMs += cpuMs;
    e.count += 1;
    e.wallSamples.push_back(wallMs);
    e.cpuSamples.push_back(cpuMs);
}
inline double percentileMs(std::vector<double> samples, double percentile) {
    if (samples.empty()) return 0.0;
    std::sort(samples.begin(), samples.end());
    const size_t index = std::min(
        samples.size() - 1,
        static_cast<size_t>(std::ceil(percentile * static_cast<double>(samples.size()))) - 1);
    return samples[index];
}
inline void signpostCpuPrint() {
    auto& a = signpostCpuAcc();
    std::lock_guard<std::mutex> lk(a.mtx);
    std::fprintf(stderr,
                 "[SignpostCPU] per-scope wall / cpu / stall (avg ms, n):\n");
    for (const auto& [name, v] : a.map) {
        if (v.count == 0) continue;
        const double n = (double)v.count;
        const double wall = v.wallMs / n;
        const double cpu = v.cpuMs / n;
        const double stall = std::max(0.0, wall - cpu);
        const double stallPct = (wall > 1e-9) ? (100.0 * stall / wall) : 0.0;
        const double wallP50 = percentileMs(v.wallSamples, 0.50);
        const double wallP95 = percentileMs(v.wallSamples, 0.95);
        const double cpuP50 = percentileMs(v.cpuSamples, 0.50);
        const double cpuP95 = percentileMs(v.cpuSamples, 0.95);
        std::fprintf(stderr,
                     "  %-26s wall %.4f p50 %.4f p95 %.4f  cpu %.4f p50 %.4f p95 %.4f  stall %.4f (%4.1f%%)  (n=%llu)\n",
                     name.c_str(), wall, wallP50, wallP95,
                     cpu, cpuP50, cpuP95, stall, stallPct,
                     (unsigned long long)v.count);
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
    auto& a = detail::signpostCpuAcc();
    std::lock_guard<std::mutex> lk(a.mtx);
    a.map.clear();
}

inline bool signpostProfileEnabled() {
    return detail::signpostCpuEnabled() || detail::osSignpostEnabled();
}

// RAII interval helper.  Open Instruments → "os_signpost" → subsystem
// `scene.macos` category `frame` with SCENE_OS_SIGNPOST=1 to see intervals.
// Set SCENE_SIGNPOST_CPU=1 for a lightweight per-scope wall/cpu/stall
// breakdown printed at exit (no Instruments).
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
            m_wallStart = std::chrono::steady_clock::now();
            m_cpuStartMs = detail::threadCpuMs();
            m_cpuTimed = true;
            detail::signpostCpuRegisterAtexit();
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
            auto& a = detail::signpostCpuAcc();
            std::lock_guard<std::mutex> lk(a.mtx);
            auto& e = a.map[m_name];
            e.wallMs += wallMs;
            e.cpuMs += cpuMs;
            e.count += 1;
            e.wallSamples.push_back(wallMs);
            e.cpuSamples.push_back(cpuMs);
        }
    }
    SignpostScope(const SignpostScope&) = delete;
    SignpostScope& operator=(const SignpostScope&) = delete;

private:
    const char* m_name = nullptr;
    os_log_t m_log = nullptr;
    os_signpost_id_t m_id = OS_SIGNPOST_ID_INVALID;
    bool m_cpuTimed = false;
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
