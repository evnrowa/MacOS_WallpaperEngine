// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace Metal {

struct MetalFXUpscaleRoute {
    bool writeDirectlyToFrameInterpolationHistory = false;
    bool copyIntermediateToFrameInterpolationHistory = false;
    bool requiresFallbackOutput = true;
    bool allocateFallbackOutput = false;
    bool canEncodeWithCurrentResources = false;
};

// Pure routing policy for a scaler output. FI color history can be the scaler
// output only when its texture was created with every usage bit required by
// that scaler. Otherwise retain the established intermediate+blit fallback.
constexpr MetalFXUpscaleRoute planMetalFXUpscaleRoute(
    bool frameInterpolationActive,
    bool frameInterpolationHistoryTexturePresent,
    std::uint64_t frameInterpolationHistoryUsage,
    std::uint64_t scalerOutputUsage,
    bool fallbackOutputPresent) {
    const bool usageCompatible =
        (frameInterpolationHistoryUsage & scalerOutputUsage) ==
        scalerOutputUsage;
    const bool direct = frameInterpolationActive &&
                        frameInterpolationHistoryTexturePresent &&
                        usageCompatible;
    const bool requiresFallback = !direct;
    return {
        .writeDirectlyToFrameInterpolationHistory = direct,
        .copyIntermediateToFrameInterpolationHistory =
            frameInterpolationActive && !direct,
        .requiresFallbackOutput = requiresFallback,
        .allocateFallbackOutput =
            requiresFallback && !fallbackOutputPresent,
        .canEncodeWithCurrentResources =
            direct || fallbackOutputPresent,
    };
}

} // namespace Metal
