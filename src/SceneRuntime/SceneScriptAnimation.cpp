#include "SceneScriptAnimation.h"

#include "SceneObject.h"
#include "ScenePass.h"
#include "SceneRuntime.h"
#include "NowPlayingState.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace SceneRuntime {
namespace {

void trimAscii(std::string& value) {
    auto isSpace = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!value.empty() && isSpace(static_cast<unsigned char>(value.front()))) {
        value.erase(value.begin());
    }
    while (!value.empty() && isSpace(static_cast<unsigned char>(value.back()))) {
        value.pop_back();
    }
}

void appendDelimitedEvents(const char* raw, std::vector<std::string>& out) {
    if (!raw || !raw[0]) return;

    std::string token;
    std::stringstream ss(raw);
    while (std::getline(ss, token, ',')) {
        size_t start = 0;
        while (start < token.size()) {
            size_t end = token.find_first_of("; \t\r\n", start);
            std::string part = token.substr(start, end == std::string::npos ? std::string::npos : end - start);
            trimAscii(part);
            if (!part.empty()) out.push_back(std::move(part));
            if (end == std::string::npos) break;
            start = end + 1;
        }
    }
}

bool envBool(const char* name, bool fallback = false) {
    const char* raw = std::getenv(name);
    if (!raw || !raw[0]) return fallback;
    std::string value(raw);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

bool traceScriptAnimations() {
    return envBool("SCENE_SCRIPT_ANIMATION_TRACE", false);
}

bool traceTrackName(const std::string& animationName) {
    if (!traceScriptAnimations()) return false;
    const char* filter = std::getenv("SCENE_SCRIPT_ANIMATION_TRACE_FILTER");
    if (!filter || !filter[0]) return true;
    return animationName.find(filter) != std::string::npos;
}

bool traceEventName(const std::string& eventName) {
    if (!traceScriptAnimations()) return false;
    const char* filter = std::getenv("SCENE_SCRIPT_ANIMATION_TRACE_FILTER");
    if (!filter || !filter[0]) return true;
    return eventName.find(filter) != std::string::npos;
}

bool mediaIntegrationActive() {
    const NowPlayingSnapshot np = nowPlaying().get();
    return mediaUiActiveFromNowPlayingOrEnv(np);
}

bool mediaCallbackEventHasPayload(const std::string& event) {
    return event == "mediaThumbnailChanged" ||
           event == "mediaPropertiesChanged" ||
           event == "mediaPlaybackChanged" ||
           event == "mediaTimelineChanged";
}

bool insertTimedEvent(std::unordered_set<std::string>& events,
                      std::unordered_map<std::string, float>& eventTimes,
                      const std::string& event,
                      float timeSeconds) {
    if (event.empty()) return false;
    bool changed = events.insert(event).second;
    const auto it = eventTimes.find(event);
    if (it == eventTimes.end() || timeSeconds < it->second - 0.0001f) {
        eventTimes[event] = timeSeconds;
        changed = true;
    }
    return changed;
}

void traceTimedEvent(const char* source, const std::string& event, float timeSeconds) {
    if (!traceEventName(event)) return;
    std::fprintf(stderr, "[ScriptAni] event %-22s t=%7.4f source=%s\n",
                 event.c_str(), timeSeconds, source ? source : "?");
}

std::optional<float> eventTimeIn(const std::unordered_map<std::string, float>& eventTimes,
                                 const std::string& event) {
    const auto it = eventTimes.find(event);
    if (it == eventTimes.end()) return std::nullopt;
    return it->second;
}

bool eventHasTruthyDataAt(const ScriptAnimationEventState& state,
                          const std::string& event,
                          float timeSeconds) {
    const auto it = state.truthyEventDataTimes.find(event);
    return it != state.truthyEventDataTimes.end() &&
           it->second <= timeSeconds + 0.0001f;
}

bool markTruthyEventData(ScriptAnimationEventState& state,
                         const std::string& event,
                         float timeSeconds) {
    if (event.empty()) return false;
    const auto it = state.truthyEventDataTimes.find(event);
    if (it != state.truthyEventDataTimes.end() && it->second <= timeSeconds + 0.0001f) {
        return false;
    }
    state.truthyEventDataTimes[event] = timeSeconds;
    return true;
}

bool isEventDispatcherBinding(const ScriptAnimationTaskBinding& binding) {
    return binding.taskListName == "eventDispatcher";
}

bool taskListIsActive(const ScriptAnimationTaskBinding& binding,
                      const ScriptAnimationEventState& state) {
    if (binding.taskListName.empty()) return false;
    if (isEventDispatcherBinding(binding)) return true;
    return state.activeTaskListStartTimes.find(binding.taskListName) !=
           state.activeTaskListStartTimes.end();
}

bool activateTaskList(ScriptAnimationEventState& state,
                      const std::string& taskListName,
                      const std::string& rootEvent,
                      float timeSeconds) {
    if (taskListName.empty() || taskListName == "eventDispatcher") return false;
    const auto it = state.activeTaskListStartTimes.find(taskListName);
    if (it != state.activeTaskListStartTimes.end() &&
        it->second <= timeSeconds + 0.0001f) {
        return false;
    }
    state.activeTaskListStartTimes[taskListName] = timeSeconds;
    if (traceEventName(rootEvent) || traceEventName(taskListName)) {
        std::fprintf(stderr, "[ScriptAni] task  %-22s t=%7.4f root=%s\n",
                     taskListName.c_str(), timeSeconds, rootEvent.c_str());
    }
    return true;
}

void activateTaskListsFromTrack(const KeyframeTrack1D& track,
                                ScriptAnimationEventState& state,
                                bool& changed) {
    for (const auto& binding : track.scriptTaskBindings) {
        if (isEventDispatcherBinding(binding)) continue;
        for (const auto& event : binding.startEvents) {
            const auto rootTime = eventTimeIn(state.rootEventTimes, event);
            if (!rootTime || *rootTime > state.timeSeconds + 0.0001f) continue;
            if (activateTaskList(state, binding.taskListName, event, *rootTime)) {
                changed = true;
            }
        }
    }
}

void activateTaskListsFromOriginAnimation(const SceneObject::OriginKeyframeAnimation& animation,
                                          ScriptAnimationEventState& state,
                                          bool& changed) {
    activateTaskListsFromTrack(animation.x, state, changed);
    activateTaskListsFromTrack(animation.y, state, changed);
    activateTaskListsFromTrack(animation.z, state, changed);
}

void activateTaskListsFromScaleAnimation(const SceneObject::ScaleKeyframeAnimation& animation,
                                         ScriptAnimationEventState& state,
                                         bool& changed) {
    activateTaskListsFromTrack(animation.x, state, changed);
    activateTaskListsFromTrack(animation.y, state, changed);
    activateTaskListsFromTrack(animation.z, state, changed);
}

void activateTaskListsFromConstantAnimation(const ShaderConstantAnimation& animation,
                                            ScriptAnimationEventState& state,
                                            bool& changed) {
    for (const auto& channel : animation.channels) {
        activateTaskListsFromTrack(channel, state, changed);
    }
}

void activateTaskListsFromPasses(const std::vector<ScenePass>& passes,
                                 ScriptAnimationEventState& state,
                                 bool& changed) {
    for (const auto& pass : passes) {
        for (const auto& animation : pass.constantAnimations) {
            activateTaskListsFromConstantAnimation(animation, state, changed);
        }
    }
}

void activateTaskLists(const SceneRuntime& scene,
                       ScriptAnimationEventState& state,
                       bool& changed) {
    for (const auto& [id, node] : scene.nodeTransforms) {
        (void)id;
        if (node.originAnimation.has_value()) {
            activateTaskListsFromOriginAnimation(*node.originAnimation, state, changed);
        }
        if (node.scaleAnimation.has_value()) {
            activateTaskListsFromScaleAnimation(*node.scaleAnimation, state, changed);
        }
    }
    for (const auto& obj : scene.objects) {
        if (obj.alphaAnimation.has_value()) activateTaskListsFromTrack(*obj.alphaAnimation, state, changed);
        if (obj.originAnimation.has_value()) {
            activateTaskListsFromOriginAnimation(*obj.originAnimation, state, changed);
        }
        if (obj.scaleAnimation.has_value()) {
            activateTaskListsFromScaleAnimation(*obj.scaleAnimation, state, changed);
        }
        activateTaskListsFromPasses(obj.materialPasses, state, changed);
        activateTaskListsFromPasses(obj.effectPasses, state, changed);
    }
}

std::optional<float> bindingTriggerTime(const ScriptAnimationTaskBinding& binding,
                                        const ScriptAnimationEventState& state) {
    std::optional<float> best;
    auto consider = [&](std::optional<float> time) {
        if (!time) return;
        if (!best || *time < *best) best = *time;
    };

    if (!taskListIsActive(binding, state)) return std::nullopt;

    const auto taskIt = state.activeEventTimesByTaskList.find(binding.taskListName);
    for (const auto& event : binding.startEvents) {
        if (binding.requiresTruthyEventData) {
            consider(eventTimeIn(state.truthyEventDataTimes, event));
        } else if (isEventDispatcherBinding(binding)) {
            consider(eventTimeIn(state.rootEventTimes, event));
            consider(eventTimeIn(state.activeEventTimes, event));
        } else {
            consider(eventTimeIn(state.rootEventTimes, event));
            if (taskIt != state.activeEventTimesByTaskList.end()) consider(eventTimeIn(taskIt->second, event));
        }
    }
    return best;
}

bool bindingPlaysBackward(const ScriptAnimationTaskBinding& binding,
                          const ScriptAnimationEventState& state) {
    bool backwardMode = binding.backwardTaskList;
    if (const auto it = state.taskListBackwardModes.find(binding.taskListName);
        it != state.taskListBackwardModes.end()) {
        backwardMode = it->second;
    }
    const float signedRate = (backwardMode ? -1.0f : 1.0f) * binding.rate;
    return signedRate <= 0.0f;
}

bool trackFrameRange(const KeyframeTrack1D& track, float& firstFrame, float& lastFrame) {
    bool initialized = false;
    auto addFrame = [&](float frame) {
        if (!std::isfinite(frame)) return;
        if (!initialized) {
            firstFrame = lastFrame = frame;
            initialized = true;
            return;
        }
        firstFrame = std::min(firstFrame, frame);
        lastFrame = std::max(lastFrame, frame);
    };

    for (const auto& key : track.keys) addFrame(key.frame);
    for (const auto& event : track.events) addFrame(event.frame);
    return initialized;
}

std::optional<float> playbackFrameForBinding(const KeyframeTrack1D& track,
                                             const ScriptAnimationTaskBinding& binding,
                                             float triggerTime,
                                             const ScriptAnimationEventState& state) {
    if (state.timeSeconds + 0.0001f < triggerTime) return std::nullopt;

    float firstFrame = 0.0f;
    float lastFrame = 0.0f;
    if (!trackFrameRange(track, firstFrame, lastFrame)) return std::nullopt;

    const float rate = std::max(0.0001f, std::fabs(binding.rate));
    const float elapsedFrames = std::max(0.0f, state.timeSeconds - triggerTime) *
                                std::max(0.01f, track.fps) * rate;
    if (bindingPlaysBackward(binding, state)) {
        return std::clamp(lastFrame - elapsedFrames, firstFrame, lastFrame);
    }
    return std::clamp(firstFrame + elapsedFrames, firstFrame, lastFrame);
}

std::optional<float> playbackEventTime(const KeyframeTrack1D& track,
                                       const ScriptAnimationTaskBinding& binding,
                                       float triggerTime,
                                       const ScriptAnimationEventState& state,
                                       float eventFrame) {
    float firstFrame = 0.0f;
    float lastFrame = 0.0f;
    if (!trackFrameRange(track, firstFrame, lastFrame)) return std::nullopt;

    const float fps = std::max(0.01f, track.fps);
    const float rate = std::max(0.0001f, std::fabs(binding.rate));
    const float deltaFrames = bindingPlaysBackward(binding, state)
        ? (lastFrame - eventFrame)
        : (eventFrame - firstFrame);
    if (deltaFrames < -0.0001f) return std::nullopt;
    return triggerTime + std::max(0.0f, deltaFrames) / (fps * rate);
}

bool eventReached(const ScriptAnimationTaskBinding& binding,
                  const ScriptAnimationEventState& state,
                  float playheadFrame,
                  float eventFrame) {
    if (bindingPlaysBackward(binding, state)) return eventFrame >= playheadFrame - 0.0001f;
    return eventFrame <= playheadFrame + 0.0001f;
}

std::optional<float> triggeredPlaybackFrame(const KeyframeTrack1D& track,
                                            const ScriptAnimationEventState& state) {
    std::optional<float> bestTrigger;
    std::optional<float> bestFrame;
    for (const auto& binding : track.scriptTaskBindings) {
        const auto triggerTime = bindingTriggerTime(binding, state);
        if (!triggerTime) continue;
        const auto frame = playbackFrameForBinding(track, binding, *triggerTime, state);
        if (!frame) continue;
        if (!bestTrigger || *triggerTime < *bestTrigger) {
            bestTrigger = *triggerTime;
            bestFrame = *frame;
        }
    }
    return bestFrame;
}

void recordTaskListEndTime(const KeyframeTrack1D& track,
                           const ScriptAnimationTaskBinding& binding,
                           float triggerTime,
                           ScriptAnimationEventState& state,
                           bool& changed) {
    if (binding.taskListName.empty()) return;

    float firstFrame = 0.0f;
    float lastFrame = 0.0f;
    if (!trackFrameRange(track, firstFrame, lastFrame)) return;

    const float endFrame = bindingPlaysBackward(binding, state) ? firstFrame : lastFrame;
    const auto endTime = playbackEventTime(track, binding, triggerTime, state, endFrame);
    if (!endTime) return;

    const auto it = state.taskListEndTimes.find(binding.taskListName);
    if (it == state.taskListEndTimes.end() || *endTime > it->second + 0.0001f) {
        state.taskListEndTimes[binding.taskListName] = *endTime;
        changed = true;
    }
}

void emitTrackPathEvents(const KeyframeTrack1D& track,
                         const ScriptAnimationTaskBinding& binding,
                         float triggerTime,
                         float playheadFrame,
                         ScriptAnimationEventState& state,
                         bool& changed) {
    auto& taskEvents = state.activeEventsByTaskList[binding.taskListName];
    auto& taskEventTimes = state.activeEventTimesByTaskList[binding.taskListName];
    recordTaskListEndTime(track, binding, triggerTime, state, changed);
    for (const auto& event : track.events) {
        if (!eventReached(binding, state, playheadFrame, event.frame)) continue;
        const auto eventTime = playbackEventTime(track, binding, triggerTime, state, event.frame);
        if (!eventTime || *eventTime > state.timeSeconds + 0.0001f) continue;

        if (insertTimedEvent(taskEvents, taskEventTimes, event.name, *eventTime)) {
            traceTimedEvent(binding.taskListName.c_str(), event.name, *eventTime);
            changed = true;
        }
        if (insertTimedEvent(state.activeEvents, state.activeEventTimes, event.name, *eventTime)) changed = true;
    }
}

void emitTaskListEndEvents(const SceneRuntime& scene,
                           ScriptAnimationEventState& state,
                           bool& changed) {
    for (const auto& endEvent : scene.scriptTaskListEndEvents) {
        if (endEvent.taskListName.empty() || endEvent.eventName.empty()) continue;
        const auto endIt = state.taskListEndTimes.find(endEvent.taskListName);
        if (endIt == state.taskListEndTimes.end()) continue;
        if (endIt->second > state.timeSeconds + 0.0001f) continue;
        if (insertTimedEvent(state.activeEvents, state.activeEventTimes,
                             endEvent.eventName, endIt->second)) {
            traceTimedEvent(endEvent.taskListName.c_str(), endEvent.eventName, endIt->second);
            changed = true;
        }
    }
}

void emitEventForwards(const SceneRuntime& scene,
                       ScriptAnimationEventState& state,
                       bool& changed) {
    for (const auto& forward : scene.scriptEventForwards) {
        if (forward.sourceEvent.empty() || forward.emittedEvent.empty()) continue;
        const auto sourceTime = eventTimeIn(state.activeEventTimes, forward.sourceEvent);
        if (!sourceTime || *sourceTime > state.timeSeconds + 0.0001f) continue;
        if (insertTimedEvent(state.activeEvents, state.activeEventTimes,
                             forward.emittedEvent, *sourceTime)) {
            traceTimedEvent(forward.sourceEvent.c_str(), forward.emittedEvent, *sourceTime);
            changed = true;
        }
        const bool dataTruthy = forward.emittedDataTruthy ||
            (forward.emittedDataFromSource &&
             eventHasTruthyDataAt(state, forward.sourceEvent, *sourceTime)) ||
            (forward.emittedDataWhenMediaActive && mediaIntegrationActive());
        if (dataTruthy && markTruthyEventData(state, forward.emittedEvent, *sourceTime)) {
            changed = true;
        }
    }
}

void visitTrack(const KeyframeTrack1D& track,
                ScriptAnimationEventState& state,
                bool& changed) {
    if (track.scriptTaskBindings.empty() || track.events.empty()) return;

    for (const auto& binding : track.scriptTaskBindings) {
        const auto triggerTime = bindingTriggerTime(binding, state);
        if (!triggerTime) continue;
        const auto playheadFrame = playbackFrameForBinding(track, binding, *triggerTime, state);
        if (!playheadFrame) continue;
        emitTrackPathEvents(track, binding, *triggerTime, *playheadFrame, state, changed);
    }
}

void visitOriginAnimation(const SceneObject::OriginKeyframeAnimation& animation,
                          ScriptAnimationEventState& state,
                          bool& changed) {
    visitTrack(animation.x, state, changed);
    visitTrack(animation.y, state, changed);
    visitTrack(animation.z, state, changed);
}

void visitScaleAnimation(const SceneObject::ScaleKeyframeAnimation& animation,
                         ScriptAnimationEventState& state,
                         bool& changed) {
    visitTrack(animation.x, state, changed);
    visitTrack(animation.y, state, changed);
    visitTrack(animation.z, state, changed);
}

void visitConstantAnimation(const ShaderConstantAnimation& animation,
                            ScriptAnimationEventState& state,
                            bool& changed) {
    for (const auto& channel : animation.channels) {
        visitTrack(channel, state, changed);
    }
}

void visitPasses(const std::vector<ScenePass>& passes,
                 ScriptAnimationEventState& state,
                 bool& changed) {
    for (const auto& pass : passes) {
        for (const auto& animation : pass.constantAnimations) {
            visitConstantAnimation(animation, state, changed);
        }
    }
}

std::optional<float> directActiveEventFrame(const KeyframeTrack1D& track,
                                            const ScriptAnimationEventState& state) {
    std::optional<float> frame;
    for (const auto& event : track.events) {
        if (state.activeEventTimes.find(event.name) == state.activeEventTimes.end() &&
            state.rootEventTimes.find(event.name) == state.rootEventTimes.end()) {
            continue;
        }
        frame = frame.has_value() ? std::max(*frame, event.frame) : event.frame;
    }
    return frame;
}

} // namespace

bool scriptAnimationCloseRootActive(const ScriptAnimationEventState* eventState) {
    if (!eventState) return false;
    return eventState->rootEvents.find("mStartB") != eventState->rootEvents.end() ||
           eventState->activeEvents.find("mStartB") != eventState->activeEvents.end();
}

std::vector<ScriptAnimationRootEvent> scriptAnimationRootEventsFromEnvironment() {
    std::vector<std::string> names;
    appendDelimitedEvents(std::getenv("SCENE_SCRIPT_ANIMATION_START_EVENTS"), names);
    appendDelimitedEvents(std::getenv("SCENE_SCRIPT_ANIMATION_ROOT_EVENTS"), names);

    std::unordered_set<std::string> seen;
    std::vector<ScriptAnimationRootEvent> unique;
    unique.reserve(names.size());
    for (auto& event : names) {
        if (seen.insert(event).second) {
            unique.push_back(ScriptAnimationRootEvent{std::move(event), 0.0f, false});
        }
    }
    return unique;
}

ScriptAnimationEventState resolveScriptAnimationEvents(
    const SceneRuntime& scene,
    const std::vector<ScriptAnimationRootEvent>& rootEvents,
    float timeSeconds) {
    ScriptAnimationEventState state;
    state.timeSeconds = std::max(0.0f, timeSeconds);
    for (const auto& endEvent : scene.scriptTaskListEndEvents) {
        if (!endEvent.taskListName.empty()) {
            state.taskListBackwardModes[endEvent.taskListName] = endEvent.backwardMode;
        }
    }
    for (const auto& root : rootEvents) {
        if (root.name.empty()) continue;
        const float rootTime = std::max(0.0f, root.timeSeconds);
        if (rootTime > state.timeSeconds + 0.0001f) continue;
        state.rootEvents.insert(root.name);
        const auto existingRoot = state.rootEventTimes.find(root.name);
        if (existingRoot == state.rootEventTimes.end() ||
            rootTime < existingRoot->second - 0.0001f) {
            state.rootEventTimes[root.name] = rootTime;
        }
        insertTimedEvent(state.activeEvents, state.activeEventTimes, root.name, rootTime);
        traceTimedEvent("root", root.name, rootTime);
        if (root.truthyData || (mediaIntegrationActive() && mediaCallbackEventHasPayload(root.name))) {
            markTruthyEventData(state, root.name, rootTime);
        }
    }
    if (state.rootEvents.empty()) return state;

    bool changed = true;
    for (int iteration = 0; iteration < 16 && changed; ++iteration) {
        changed = false;
        bool graphChanged = false;
        activateTaskLists(scene, state, graphChanged);
        for (const auto& [id, node] : scene.nodeTransforms) {
            (void)id;
            if (node.originAnimation.has_value()) {
                visitOriginAnimation(*node.originAnimation, state, graphChanged);
            }
            if (node.scaleAnimation.has_value()) {
                visitScaleAnimation(*node.scaleAnimation, state, graphChanged);
            }
        }
        for (const auto& obj : scene.objects) {
            if (obj.alphaAnimation.has_value()) {
                visitTrack(*obj.alphaAnimation, state, graphChanged);
            }
            if (obj.originAnimation.has_value()) {
                visitOriginAnimation(*obj.originAnimation, state, graphChanged);
            }
            if (obj.scaleAnimation.has_value()) {
                visitScaleAnimation(*obj.scaleAnimation, state, graphChanged);
            }
            visitPasses(obj.materialPasses, state, graphChanged);
            visitPasses(obj.effectPasses, state, graphChanged);
        }
        emitEventForwards(scene, state, graphChanged);

        bool endChanged = false;
        if (!graphChanged) {
            emitTaskListEndEvents(scene, state, endChanged);
        }
        changed = graphChanged || endChanged;
    }

    return state;
}

std::optional<float> resolveScriptAnimationFrame(
    const KeyframeTrack1D& track,
    const ScriptAnimationEventState& eventState) {
    if (const auto frame = triggeredPlaybackFrame(track, eventState)) {
        if (traceTrackName(track.animationName)) {
            std::fprintf(stderr, "[ScriptAni] frame %-24s -> %7.3f at t=%7.4f\n",
                         track.animationName.c_str(), *frame, eventState.timeSeconds);
        }
        return frame;
    }
    const auto directFrame = directActiveEventFrame(track, eventState);
    if (directFrame && traceTrackName(track.animationName)) {
        std::fprintf(stderr, "[ScriptAni] direct %-23s -> %7.3f at t=%7.4f\n",
                     track.animationName.c_str(), *directFrame, eventState.timeSeconds);
    }
    return directFrame;
}

} // namespace SceneRuntime
