#pragma once

#include <glm/vec2.hpp>

namespace SceneRuntime {

struct SceneRuntime;
struct ScriptAnimationEventState;
struct ScriptSharedState;

void refreshScriptRuntimeCameraTransforms(SceneRuntime& scene,
                                          const glm::vec2& targetSize);
void applyScriptPuppetAnimationLayerReadback(SceneRuntime& scene);
void updateScriptRuntimeFrameBridge(
    SceneRuntime& scene,
    float timeSeconds,
    float dtSeconds,
    const ScriptSharedState& sharedState,
    const ScriptAnimationEventState* scriptAnimationEvents,
    const glm::vec2& cursorViewportOrthoSize);

} // namespace SceneRuntime
