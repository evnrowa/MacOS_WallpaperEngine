#pragma once

// Color normalization + small rotation / cone helpers: authored 0-255 colors -> 0-1,
// XYZ-degrees rotation matrix, rotated unit vector, and cone half-angle cosine. Pure glm.
// Pulled out of SceneRendererHelpers.h. (LayerEvaluator.cpp keeps its own file-local
// rotationMatrixXYZDegrees and does not include this header.)

#include <algorithm>
#include <cmath>

#include <glm/glm.hpp>

#include "SceneRuntime/SceneAngleUnits.h"  // sceneRotationMatrixXYZ

namespace SceneRuntime {

inline glm::vec3 normalizeAuthoredColor(glm::vec3 color) {
    if (color.x > 1.0f || color.y > 1.0f || color.z > 1.0f) {
        color /= 255.0f;
    }
    return color;
}

inline glm::mat4 rotationMatrixXYZDegrees(const glm::vec3& anglesDeg) {
    return sceneRotationMatrixXYZ(anglesDeg);
}

inline glm::vec3 rotatedUnitVector(const glm::vec3& localDir, const glm::vec3& anglesDeg) {
    const glm::vec4 rotated = rotationMatrixXYZDegrees(anglesDeg) * glm::vec4(localDir, 0.0f);
    const glm::vec3 out(rotated.x, rotated.y, rotated.z);
    const float len = glm::length(out);
    if (len <= 1e-6f) return glm::vec3(0.0f, 0.0f, 1.0f);
    return out / len;
}

inline float coneCosineFromDegrees(float angleDeg) {
    const float clamped = std::clamp(angleDeg, 0.0f, 180.0f);
    return std::cos(glm::radians(clamped * 0.5f));
}

}  // namespace SceneRuntime
