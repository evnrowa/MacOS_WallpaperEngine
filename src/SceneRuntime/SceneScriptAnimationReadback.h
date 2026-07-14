#pragma once

#include <cstdint>

namespace SceneRuntime {

struct SceneRuntime;
struct SceneObject;
struct ScriptAnimationEventState;
class WEScriptRuntime;

bool objectHasActiveNamedScriptAnimation(const WEScriptRuntime& runtime,
                                         int runtimeObjId,
                                         const SceneObject& obj);

void applyScriptAnimationReadback(SceneRuntime& scene,
                                  uint32_t readbackAllow,
                                  const ScriptAnimationEventState* scriptAnimationEvents,
                                  bool coverReveal,
                                  bool preferActiveScriptSlotOverEvents,
                                  bool mediaDebugReadback);

} // namespace SceneRuntime
