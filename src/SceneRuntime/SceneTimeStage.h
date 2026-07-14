#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "WallpaperEngine/Data/JSON.h"
#include "WallpaperEngine/Data/Model/Types.h"

namespace SceneRuntime {

struct SceneRuntime;

enum class TimeStageVisibilityBinding : uint8_t {
    None = 0,
    NightWrapVisible,
};

enum class TimeStageAlphaBinding : uint8_t {
    None = 0,
    DayWindowGlow,
};

struct TimeStageRuntime {
    bool hasBindings = false;
    bool controllerPresent = false;
    bool userSwitchEnabled = true;
    std::string mode = "sync";
    int lockedStage = 1;
    float rotationIntervalMinutes = 10.0f;
    float currentStage = 1.0f;
    float targetStage = 1.0f;
    float transitionStartStage = 1.0f;
    float transitionTargetStage = 1.0f;
    float transitionStartSeconds = 0.0f;
    float transitionDurationSeconds = 3.0f;
    bool transitionInitialized = false;
    float morningSeconds = 19800.0f;
    float daytimeSeconds = 27000.0f;
    float sunsetSeconds = 64800.0f;
    float nightSeconds = 68400.0f;
};

bool detectTimeStageControllerScript(const WallpaperEngine::Data::JSON::JSON& settingJson);

std::optional<std::string> parseTimeStageConstantBinding(
    const std::string& constantName,
    const WallpaperEngine::Data::JSON::JSON& constantJson);

std::vector<std::string> parseTimeStageConstantBindings(
    const WallpaperEngine::Data::JSON::JSON& constantsJson);

TimeStageVisibilityBinding parseTimeStageVisibilityBinding(
    const WallpaperEngine::Data::JSON::JSON& settingJson);

TimeStageAlphaBinding parseTimeStageAlphaBinding(
    const WallpaperEngine::Data::JSON::JSON& settingJson);

void configureTimeStageRuntime(
    TimeStageRuntime& timeStage,
    const WallpaperEngine::Data::Model::Properties& properties);

void updateAndApplyTimeStage(SceneRuntime& scene, float timeSeconds);

} // namespace SceneRuntime
