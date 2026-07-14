#pragma once

#include <algorithm>
#include <cmath>

#include <glm/glm.hpp>

namespace SceneRuntime {

inline float ropeTrailSmoothStep(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline glm::vec3 ropeTrailCubicBezier(const glm::vec3& a,
                                      const glm::vec3& b,
                                      const glm::vec3& c,
                                      const glm::vec3& d,
                                      float t) {
    const float u = 1.0f - t;
    return u * u * u * a +
           3.0f * t * u * u * b +
           3.0f * t * t * u * c +
           t * t * t * d;
}

// Original WE expands particle positions through the object scale before the
// RopeTrail GS, but leaves the authored particle radius in screen/scene units.
// Our Metal path keeps scale in the model matrix, so an uncorrected local
// offset is scaled a second time. Construct the local offset whose transformed
// result is a perpendicular of exactly authoredHalfWidth.
inline glm::vec3 ropeTrailScaleCompensatedRight(const glm::vec3& tangent,
                                                const glm::vec3& objectScale,
                                                float authoredHalfWidth) {
    const float sx = objectScale.x;
    const float sy = objectScale.y;
    if (std::abs(sx) <= 1.0e-6f || std::abs(sy) <= 1.0e-6f) {
        return glm::vec3(0.0f);
    }

    const glm::vec2 transformedTangent(tangent.x * sx, tangent.y * sy);
    const float transformedLength = glm::length(transformedTangent);
    if (transformedLength <= 1.0e-6f || authoredHalfWidth <= 0.0f) {
        return glm::vec3(0.0f);
    }

    const glm::vec2 worldRight =
        glm::vec2(-transformedTangent.y, transformedTangent.x) /
        transformedLength;
    return glm::vec3(worldRight.x * authoredHalfWidth / sx,
                     worldRight.y * authoredHalfWidth / sy,
                     0.0f);
}

} // namespace SceneRuntime
