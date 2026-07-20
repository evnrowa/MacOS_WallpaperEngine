#pragma once

#include "SceneScriptAnimation.h"
#include "SceneScriptSharedState.h"

#include <string>
#include <vector>

namespace SceneRuntime {

class WEScriptRuntime;

ScriptSharedColorInputs resolveNativeMediaArtworkColorInputs();
void maybeInjectFakeNowPlaying(float sceneTimeSeconds);
std::string scriptSharedColorDebugSnapshot(WEScriptRuntime* runtime);
void dispatchMediaEventsFromEnv(SceneRuntime& scene,
                                const ScriptSharedState& sharedState,
                                float timeSeconds);
void pushSharedColorsToRuntime(SceneRuntime& scene,
                               const ScriptSharedState& sharedState);
bool sceneHasMediaScriptAnimationRoots(const SceneRuntime& scene);
bool sceneJsCoverRevealActive(const SceneRuntime& scene);
bool rendererMediaIntegrationActive();
bool rendererMediaSignatureStopped(const SceneRuntime& scene);
void appendMediaScriptAnimationRoots(SceneRuntime& scene,
                                     std::vector<ScriptAnimationRootEvent>& roots,
                                     float timeSeconds);

} // namespace SceneRuntime
