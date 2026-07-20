#pragma once

namespace SceneRuntime {

struct SceneRuntime;
struct ScriptAnimationEventState;

void updateOriginAnimations(SceneRuntime& scene,
                            float timeSeconds,
                            const ScriptAnimationEventState* scriptAnimationEvents);
void updateScaleAnimations(SceneRuntime& scene,
                           float timeSeconds,
                           const ScriptAnimationEventState* scriptAnimationEvents);

} // namespace SceneRuntime
