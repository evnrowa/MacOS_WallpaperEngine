#pragma once

// Pure backoff / motion / probe-interval math for the deferred-final local-ROI probe scheduler.
// Non-media, non-render-mutating; pulled out of SceneRendererImageObject.mm.

#include <algorithm>
#include <cmath>
#include <cstdint>

#import <Metal/Metal.h>

namespace SceneRuntime {

inline uint64_t deferredFinalLocalRoiBackoffFrames(uint32_t streak,
                                                   int baseProbeInterval,
                                                   int maxBackoffFrames) {
    const uint64_t baseFrames = (uint64_t)std::max(1, baseProbeInterval);
    const uint64_t maxFrames = (uint64_t)std::max<int>(baseProbeInterval, maxBackoffFrames);
    if (streak == 0) return baseFrames;

    uint64_t multiplier = 20;
    if (streak == 1) {
        multiplier = 4;
    } else if (streak == 2) {
        multiplier = 10;
    }
    return std::clamp(baseFrames * multiplier, baseFrames, maxFrames);
}

inline double deferredFinalLocalRoiScissorMotion(MTLScissorRect a,
                                                 MTLScissorRect b,
                                                 int width,
                                                 int height) {
    const double denom = std::max(1.0, (double)std::max(width, height));
    const double dx = std::abs((double)a.x - (double)b.x);
    const double dy = std::abs((double)a.y - (double)b.y);
    const double dw = std::abs((double)a.width - (double)b.width);
    const double dh = std::abs((double)a.height - (double)b.height);
    return std::max(std::max(dx, dy), std::max(dw, dh)) / denom;
}

inline uint64_t deferredFinalLocalRoiUsefulInterval(bool hadPreviousUseful,
                                                    bool moving,
                                                    uint32_t stableStreak,
                                                    uint32_t movingStreak,
                                                    int baseProbeInterval,
                                                    int minProbeInterval,
                                                    int warmupProbeInterval) {
    const uint64_t baseFrames = (uint64_t)std::max(1, baseProbeInterval);
    const uint64_t minFrames = (uint64_t)std::clamp(minProbeInterval, 1, std::max(1, baseProbeInterval));
    const uint64_t warmupFrames = (uint64_t)std::clamp(warmupProbeInterval, 1, std::max(1, baseProbeInterval));
    if (!hadPreviousUseful) return std::min(baseFrames, warmupFrames);
    if (moving) {
        return (movingStreak >= 2) ? minFrames : std::min(baseFrames, warmupFrames);
    }
    if (stableStreak >= 3) return baseFrames;
    return std::min(baseFrames, std::max<uint64_t>(warmupFrames, minFrames));
}

}  // namespace SceneRuntime
