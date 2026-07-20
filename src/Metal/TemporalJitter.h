// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace Metal {

// MetalFX defines jitter as the raster displacement, in input pixels, needed
// to return a subpixel sample to the reference pixel center. Consequently the
// value passed to jitterOffsetX/Y is also the value applied to rasterized
// geometry. It is the negative of (samplePosition - pixelCenter).
struct TemporalJitterSample {
    float x = 0.0f;
    float y = 0.0f;
    std::uint32_t phase = 0;

    [[nodiscard]] constexpr bool isZero() const noexcept {
        return x == 0.0f && y == 0.0f;
    }
};

[[nodiscard]] constexpr float temporalJitterRadicalInverse(
    std::uint32_t index,
    std::uint32_t base) noexcept {
    float inverseBase = 1.0f / static_cast<float>(base);
    float factor = inverseBase;
    float result = 0.0f;
    while (index != 0u) {
        result += static_cast<float>(index % base) * factor;
        index /= base;
        factor *= inverseBase;
    }
    return result;
}

class TemporalJitterSequence {
  public:
    static constexpr std::uint32_t kPhaseCount = 8;

    [[nodiscard]] constexpr TemporalJitterSample advance() noexcept {
        const std::uint32_t phase = m_nextPhase;
        const std::uint32_t haltonIndex = phase + 1u;
        m_nextPhase = (m_nextPhase + 1u) % kPhaseCount;
        // Apple describes jitterOffset as pixelCenter - samplePosition.
        // Bases 2/3 provide a deterministic, allocation-free 2-D pattern.
        return {
            0.5f - temporalJitterRadicalInverse(haltonIndex, 2u),
            0.5f - temporalJitterRadicalInverse(haltonIndex, 3u),
            phase,
        };
    }

    constexpr void reset() noexcept { m_nextPhase = 0u; }

    [[nodiscard]] constexpr std::uint32_t nextPhase() const noexcept {
        return m_nextPhase;
    }

  private:
    std::uint32_t m_nextPhase = 0u;
};

} // namespace Metal
