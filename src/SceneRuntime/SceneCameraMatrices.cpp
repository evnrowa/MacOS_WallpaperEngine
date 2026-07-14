#include "SceneCameraMatrices.h"

#include <algorithm>
#include <cmath>

#include <glm/gtc/matrix_transform.hpp>

namespace SceneRuntime {

glm::vec3 safeCameraForward(const SceneRuntime& scene) {
    glm::vec3 forward = scene.cameraCenter - scene.cameraEye;
    if (glm::length(forward) <= 0.00001f) {
        forward = glm::vec3(0.0f, 0.0f, -1.0f);
    }
    return glm::normalize(forward);
}

glm::vec3 safeCameraRight(const SceneRuntime& scene) {
    glm::vec3 right = glm::cross(safeCameraForward(scene), scene.cameraUp);
    if (glm::length(right) <= 0.00001f) {
        right = glm::vec3(1.0f, 0.0f, 0.0f);
    }
    return glm::normalize(right);
}

glm::vec3 safeCameraUp(const SceneRuntime& scene) {
    glm::vec3 up = glm::cross(safeCameraRight(scene), safeCameraForward(scene));
    if (glm::length(up) <= 0.00001f) {
        up = glm::vec3(0.0f, 1.0f, 0.0f);
    }
    return glm::normalize(up);
}

ScenePerspectiveCameraMatrices perspectiveCameraMatrices(const SceneRuntime& scene,
                                                         float targetWidth,
                                                         float targetHeight) {
    if (scene.cameraMatricesOverridden) {
        return ScenePerspectiveCameraMatrices{
            scene.cameraViewOverride,
            scene.cameraProjectionOverride,
            scene.cameraViewProjectionOverride,
        };
    }

    const float width = std::max(targetWidth, 1.0f);
    const float height = std::max(targetHeight, 1.0f);
    const float aspect = std::max(width / height, 0.001f);
    const float fovDeg = (scene.cameraFov > 1.0f) ? scene.cameraFov : 50.0f;
    const float nearZ = std::max(scene.cameraNear, 0.0001f);
    const float farZ = std::max(scene.cameraFar, nearZ + 1.0f);

    glm::mat4 projection = glm::perspective(glm::radians(fovDeg), aspect, nearZ, farZ);
    glm::mat4 depthClip(1.0f);
    depthClip[2][2] = 0.5f;
    depthClip[3][2] = 0.5f;
    projection = depthClip * projection;

    ScenePerspectiveCameraMatrices out;
    out.view = glm::lookAt(scene.cameraEye, scene.cameraCenter, scene.cameraUp);
    out.projection = projection;
    out.viewProjection = out.projection * out.view;
    return out;
}

glm::mat4 perspectiveViewProjection(const SceneRuntime& scene,
                                    float targetWidth,
                                    float targetHeight) {
    return perspectiveCameraMatrices(scene, targetWidth, targetHeight).viewProjection;
}

glm::mat4 orthographicSceneViewProjection(const SceneRuntime& scene,
                                          const glm::vec2& targetSize,
                                          float nearZ,
                                          float farZ) {
    const glm::vec2 safeSize = glm::max(targetSize, glm::vec2(1.0f));
    const float depthExtent = std::max({std::abs(nearZ), std::abs(farZ), 1.0f});
    glm::mat4 projection = glm::ortho<float>(
        -safeSize.x * 0.5f, safeSize.x * 0.5f,
        -safeSize.y * 0.5f, safeSize.y * 0.5f,
        -depthExtent, depthExtent);
    projection = glm::translate(projection, scene.cameraEye);

    // WE's D3D puppet draws place the planar layer at NDC depth 0.5. Keeping
    // the orthographic depth interval symmetric also prevents tiny negative
    // round-off at z=0 from clipping an entire mesh on Metal.
    glm::mat4 depthClip(1.0f);
    depthClip[2][2] = 0.5f;
    depthClip[3][2] = 0.5f;
    return depthClip * projection *
           glm::lookAt(scene.cameraEye, scene.cameraCenter, scene.cameraUp);
}

} // namespace SceneRuntime
