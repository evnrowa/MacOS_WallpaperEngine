#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "SceneAnimation.h"

namespace SceneRuntime {

struct SceneRuntime;

struct ScriptAnimationEventState {
    std::unordered_set<std::string> rootEvents;
    std::unordered_set<std::string> activeEvents;
    std::unordered_map<std::string, std::unordered_set<std::string>> activeEventsByTaskList;
    std::unordered_map<std::string, float> rootEventTimes;
    std::unordered_map<std::string, float> activeEventTimes;
    std::unordered_map<std::string, float> truthyEventDataTimes;
    std::unordered_map<std::string, std::unordered_map<std::string, float>> activeEventTimesByTaskList;
    std::unordered_map<std::string, float> activeTaskListStartTimes;
    std::unordered_map<std::string, float> taskListEndTimes;
    std::unordered_map<std::string, bool> taskListBackwardModes;
    float timeSeconds = 0.0f;
};

struct ScriptAnimationRootEvent {
    std::string name;
    float timeSeconds = 0.0f;
    bool truthyData = false;
};

std::vector<ScriptAnimationRootEvent> scriptAnimationRootEventsFromEnvironment();
ScriptAnimationEventState resolveScriptAnimationEvents(
    const SceneRuntime& scene,
    const std::vector<ScriptAnimationRootEvent>& rootEvents,
    float timeSeconds);
bool scriptAnimationCloseRootActive(const ScriptAnimationEventState* eventState);
std::optional<float> resolveScriptAnimationFrame(
    const KeyframeTrack1D& track,
    const ScriptAnimationEventState& eventState);

} // namespace SceneRuntime
