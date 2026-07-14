#pragma once

namespace SceneRuntime {

struct SceneRuntime;
class WEScriptRuntime;

void pushParticleInstanceScriptValues(SceneRuntime& scene, WEScriptRuntime& runtime);
void pullParticleInstanceScriptValues(SceneRuntime& scene, const WEScriptRuntime& runtime);

} // namespace SceneRuntime
