#pragma once

#include <optional>
#include <string>
#include <vector>

#include "WallpaperEngine/Data/JSON.h"

namespace SceneRuntime {

struct KeyframeHandle1D {
    bool enabled = false;
    float x = 0.0f;
    float y = 0.0f;
};

struct Keyframe1D {
    float frame = 0.0f;
    float value = 0.0f;
    KeyframeHandle1D back;
    KeyframeHandle1D front;
    bool step = false;
};

struct KeyframeEvent1D {
    float frame = 0.0f;
    std::string name;
};

struct ScriptAnimationTaskBinding {
    std::string taskListName;
    std::vector<std::string> startEvents;
    float rate = 1.0f;
    bool backwardTaskList = false;
    bool requiresTruthyEventData = false;
};

struct ScriptTaskListEndEvent {
    std::string taskListName;
    std::string eventName;
    bool backwardMode = false;
};

struct ScriptEventForward {
    std::string sourceEvent;
    std::string emittedEvent;
    bool emittedDataTruthy = false;
    bool emittedDataFromSource = false;
    bool emittedDataWhenMediaActive = false;
};

struct KeyframeTrack1D {
    std::vector<Keyframe1D> keys;      // sorted by frame
    std::vector<KeyframeEvent1D> events;
    std::vector<ScriptAnimationTaskBinding> scriptTaskBindings;
    std::string animationName;
    float fps = 30.0f;
    float length = 30.0f;              // loop length in frames
    bool loop = true;                  // options.mode == "loop"
    bool wraploop = true;              // options.wraploop
    bool mirror = false;               // options.mode == "mirror"
    bool startPaused = false;          // options.startpaused
    bool startPausedSpecified = false;
};

struct KeyframeOptions1D {
    std::string animationName;
    std::vector<KeyframeEvent1D> events;
    std::vector<ScriptAnimationTaskBinding> scriptTaskBindings;
    float fps = 30.0f;
    float length = 30.0f;
    bool loop = true;
    bool wraploop = true;
    bool mirror = false;
    bool startPaused = false;
    bool startPausedSpecified = false;
    bool hasEvents = false;
    std::optional<std::string> parentKey;
};

KeyframeOptions1D parseKeyframeOptions1D(const WallpaperEngine::Data::JSON::JSON& animationJson,
                                         bool inheritedStartPaused = false);
KeyframeTrack1D parseKeyframeTrack1D(const WallpaperEngine::Data::JSON::JSON& animationJson,
                                     const char* channelName,
                                     const KeyframeOptions1D& options);
bool parseAnimationRelative(const WallpaperEngine::Data::JSON::JSON& animationJson,
                            bool defaultValue);
void applyScriptSchedulerInitialPause(KeyframeOptions1D& options,
                                      const WallpaperEngine::Data::JSON::JSON& animatedPropertyJson);
std::vector<ScriptTaskListEndEvent> parseScriptTaskListEndEvents(const std::string& script);
std::vector<ScriptEventForward> parseScriptEventForwards(const std::string& script);
float sampleKeyframeTrack1D(const KeyframeTrack1D& track, float timeSeconds);
float sampleKeyframeTrackAtFrame(const KeyframeTrack1D& track, float frame);
std::optional<float> keyframeEventFrame(const KeyframeTrack1D& track,
                                        const std::string& eventName);

} // namespace SceneRuntime
