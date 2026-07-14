#pragma once

#include <cstdint>

namespace SceneRuntime {

struct SceneRuntime;
struct ScriptObjectState;
class WEScriptRuntime;

enum class ScriptLayerSeedPhase {
    Initial,
    Live,
};

uint32_t scriptReadbackMaskFromEnv();
bool scriptReadbackDumpEnabled();
uint32_t scriptHostWriteMaskForReadback(const ScriptObjectState& state);

void seedScriptLayerState(SceneRuntime& scene, WEScriptRuntime& rt, ScriptLayerSeedPhase phase);
void applyScriptLayerBasicReadback(SceneRuntime& scene,
                                   uint32_t readbackAllow,
                                   bool dumpReadback,
                                   float timeSeconds);
void applyScriptLayerTextReadback(SceneRuntime& scene,
                                  bool dumpReadback,
                                  float timeSeconds);

} // namespace SceneRuntime
