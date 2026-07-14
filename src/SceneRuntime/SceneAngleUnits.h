#pragma once

#include <cstdlib>
#include <cmath>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace SceneRuntime {

inline float sceneAngleRadians(float angle) {
    if (!std::isfinite(angle)) return 0.0f;
    if (const char* legacy = std::getenv("SCENE_LEGACY_ANGLE_UNITS")) {
        if (legacy[0] == '1' && legacy[1] == '\0') {
            return glm::radians(angle);
        }
    }

    // Wallpaper Engine scene `angles` are authored in radians.  Some derived
    // paths in this port historically carried degree values in the same field,
    // so accept large values as degrees while treating WE-sized values as-is.
    constexpr float kPi = 3.14159265358979323846f;
    constexpr float kAuthoredRadiansLimit = 2.0f * kPi + 0.001f;
    if (std::abs(angle) <= kAuthoredRadiansLimit) {
        return angle;
    }
    return glm::radians(angle);
}

inline glm::vec3 sceneAnglesRadians(const glm::vec3& angles) {
    return glm::vec3(sceneAngleRadians(angles.x),
                     sceneAngleRadians(angles.y),
                     sceneAngleRadians(angles.z));
}

inline glm::mat4 sceneRotationMatrixXYZ(const glm::vec3& angles) {
    const glm::vec3 radians = sceneAnglesRadians(angles);
    glm::mat4 rot(1.0f);
    rot = glm::rotate(rot, radians.z, glm::vec3(0, 0, 1));
    rot = glm::rotate(rot, radians.y, glm::vec3(0, 1, 0));
    rot = glm::rotate(rot, radians.x, glm::vec3(1, 0, 0));
    return rot;
}

} // namespace SceneRuntime
