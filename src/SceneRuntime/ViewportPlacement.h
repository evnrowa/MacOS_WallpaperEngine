#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <glm/glm.hpp>

namespace SceneRuntime {

enum class ViewportScaleMode : uint8_t {
    Stretch = 0,
    Contain = 1,
    Cover = 2,
};

struct ViewportPlacement {
    glm::vec2 sourceSize = glm::vec2(1.0f);
    glm::vec2 destinationSize = glm::vec2(1.0f);
    glm::vec2 uvScale = glm::vec2(1.0f);
    glm::vec2 uvOffset = glm::vec2(0.0f);
    glm::vec2 posScale = glm::vec2(1.0f);
    glm::vec2 posOffset = glm::vec2(0.0f);

    [[nodiscard]] glm::vec2 destination01ToSource01(glm::vec2 p) const {
        p = clamp01(p);
        glm::vec2 ndc = p * 2.0f - glm::vec2(1.0f);
        const float eps = 1.0e-6f;
        if (std::abs(posScale.x) > eps) {
            ndc.x = (ndc.x - posOffset.x) / posScale.x;
        }
        if (std::abs(posScale.y) > eps) {
            ndc.y = (ndc.y - posOffset.y) / posScale.y;
        }

        glm::vec2 source01 = (ndc + glm::vec2(1.0f)) * 0.5f;
        source01 = source01 * uvScale + uvOffset;
        return clamp01(source01);
    }

    [[nodiscard]] glm::vec2 source01ToDestination01(glm::vec2 p) const {
        p = clamp01(p);
        const float eps = 1.0e-6f;
        if (std::abs(uvScale.x) > eps) {
            p.x = (p.x - uvOffset.x) / uvScale.x;
        }
        if (std::abs(uvScale.y) > eps) {
            p.y = (p.y - uvOffset.y) / uvScale.y;
        }

        glm::vec2 ndc = p * 2.0f - glm::vec2(1.0f);
        ndc = ndc * posScale + posOffset;
        return clamp01((ndc + glm::vec2(1.0f)) * 0.5f);
    }

  private:
    [[nodiscard]] static glm::vec2 clamp01(glm::vec2 p) {
        p.x = std::clamp(p.x, 0.0f, 1.0f);
        p.y = std::clamp(p.y, 0.0f, 1.0f);
        return p;
    }
};

[[nodiscard]] inline glm::vec2 safeViewportSize(glm::vec2 size) {
    return glm::vec2(std::max(size.x, 1.0f), std::max(size.y, 1.0f));
}

[[nodiscard]] inline glm::vec2 outputScaledSourceSize(glm::vec2 authoredSize,
                                                       glm::vec2 outputSize,
                                                       ViewportScaleMode mode) {
    authoredSize = safeViewportSize(authoredSize);
    outputSize = safeViewportSize(outputSize);
    if (mode == ViewportScaleMode::Stretch) {
        return outputSize;
    }

    const float authoredAspect = authoredSize.x / authoredSize.y;
    const float outputAspect = outputSize.x / outputSize.y;
    if (authoredAspect <= 0.0f || outputAspect <= 0.0f) {
        return outputSize;
    }

    glm::vec2 scaled = outputSize;
    if (mode == ViewportScaleMode::Contain) {
        if (outputAspect >= authoredAspect) {
            scaled.y = outputSize.y;
            scaled.x = outputSize.y * authoredAspect;
        } else {
            scaled.x = outputSize.x;
            scaled.y = outputSize.x / authoredAspect;
        }
    } else if (mode == ViewportScaleMode::Cover) {
        if (outputAspect >= authoredAspect) {
            scaled.x = outputSize.x;
            scaled.y = outputSize.x / authoredAspect;
        } else {
            scaled.y = outputSize.y;
            scaled.x = outputSize.y * authoredAspect;
        }
    }
    return safeViewportSize(scaled);
}

[[nodiscard]] inline glm::vec2 visibleOrthoSizeForOutput(glm::vec2 authoredSize,
                                                          glm::vec2 outputSize,
                                                          ViewportScaleMode mode) {
    authoredSize = safeViewportSize(authoredSize);
    outputSize = safeViewportSize(outputSize);
    if (mode != ViewportScaleMode::Cover) {
        return authoredSize;
    }

    const float authoredAspect = authoredSize.x / authoredSize.y;
    const float outputAspect = outputSize.x / outputSize.y;
    if (authoredAspect <= 0.0f || outputAspect <= 0.0f) {
        return authoredSize;
    }

    glm::vec2 visible = authoredSize;
    if (outputAspect < authoredAspect) {
        visible.x = authoredSize.y * outputAspect;
    } else if (outputAspect > authoredAspect) {
        visible.y = authoredSize.x / outputAspect;
    }
    return safeViewportSize(visible);
}

[[nodiscard]] inline ViewportPlacement computeViewportPlacement(glm::vec2 sourceSize,
                                                                glm::vec2 destinationSize,
                                                                ViewportScaleMode mode) {
    ViewportPlacement placement;
    placement.sourceSize = safeViewportSize(sourceSize);
    placement.destinationSize = safeViewportSize(destinationSize);

    if (mode == ViewportScaleMode::Stretch) {
        return placement;
    }

    const float sourceAspect = placement.sourceSize.x / placement.sourceSize.y;
    const float destinationAspect = placement.destinationSize.x / placement.destinationSize.y;
    if (sourceAspect <= 0.0f || destinationAspect <= 0.0f) {
        return placement;
    }

    if (mode == ViewportScaleMode::Contain) {
        if (destinationAspect > sourceAspect) {
            placement.posScale.x = sourceAspect / destinationAspect;
        } else if (destinationAspect < sourceAspect) {
            placement.posScale.y = destinationAspect / sourceAspect;
        }
    } else if (mode == ViewportScaleMode::Cover) {
        if (destinationAspect > sourceAspect) {
            placement.uvScale.y = sourceAspect / destinationAspect;
            placement.uvOffset.y = (1.0f - placement.uvScale.y) * 0.5f;
        } else if (destinationAspect < sourceAspect) {
            placement.uvScale.x = destinationAspect / sourceAspect;
            placement.uvOffset.x = (1.0f - placement.uvScale.x) * 0.5f;
        }
    }
    return placement;
}

} // namespace SceneRuntime
