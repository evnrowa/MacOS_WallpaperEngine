#pragma once

#include <array>

#include <glm/glm.hpp>

#include "SceneObject.h"
#include "SceneRuntime.h"
#include "WEQuadGeometry.h"

namespace SceneRuntime {

struct SceneBillboardProjection {
    std::array<WEQuadVertex, 6> clipQuad{};
};

[[nodiscard]] bool objectUsesModelSpaceBillboard(const SceneRuntime& scene,
                                                 const SceneObject& object);

[[nodiscard]] bool objectHasModelSpaceAncestor(const SceneRuntime& scene,
                                               const SceneObject& object);

[[nodiscard]] bool objectHasOutlineBillboardMaterial(const SceneObject& object);

[[nodiscard]] SceneBillboardProjection projectBillboardToClip(
    const SceneRuntime& scene,
    const glm::vec3& origin,
    const glm::vec3& scale,
    const glm::vec2& size,
    float targetWidth,
    float targetHeight,
    const glm::vec2& centerOffsetScreen = glm::vec2(0.0f),
    float rollRadians = 0.0f);

} // namespace SceneRuntime
