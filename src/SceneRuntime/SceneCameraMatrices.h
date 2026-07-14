#pragma once

#include <glm/glm.hpp>

#include "SceneRuntime.h"

namespace SceneRuntime {

struct ScenePerspectiveCameraMatrices {
    glm::mat4 view{1.0f};
    glm::mat4 projection{1.0f};
    glm::mat4 viewProjection{1.0f};
};

[[nodiscard]] glm::vec3 safeCameraForward(const SceneRuntime& scene);
[[nodiscard]] glm::vec3 safeCameraRight(const SceneRuntime& scene);
[[nodiscard]] glm::vec3 safeCameraUp(const SceneRuntime& scene);

[[nodiscard]] ScenePerspectiveCameraMatrices perspectiveCameraMatrices(
    const SceneRuntime& scene,
    float targetWidth,
    float targetHeight);

[[nodiscard]] glm::mat4 perspectiveViewProjection(
    const SceneRuntime& scene,
    float targetWidth,
    float targetHeight);

[[nodiscard]] glm::mat4 orthographicSceneViewProjection(
    const SceneRuntime& scene,
    const glm::vec2& targetSize,
    float nearZ,
    float farZ);

} // namespace SceneRuntime
