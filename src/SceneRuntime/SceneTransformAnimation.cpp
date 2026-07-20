#include "SceneTransformAnimation.h"

#include "SceneAnimation.h"
#include "SceneRuntime.h"
#include "SceneScriptAnimation.h"

#include "WallpaperEngine/Logging/Log.h"

#include <cstdlib>
#include <optional>
#include <string>

namespace SceneRuntime {
namespace {

template <typename Animation>
bool hasAuthoredKeyframeEvents(const Animation& animation) {
    return !animation.x.events.empty() ||
           !animation.y.events.empty() ||
           !animation.z.events.empty();
}

template <typename Animation>
bool hasStartPausedTrack(const Animation& animation) {
    return animation.x.startPaused ||
           animation.y.startPaused ||
           animation.z.startPaused;
}

std::optional<float> scriptFrameForAnyAxis(
    const SceneObject::OriginKeyframeAnimation& animation,
    const ScriptAnimationEventState& scriptAnimationEvents) {
    if (const auto frame = resolveScriptAnimationFrame(animation.x, scriptAnimationEvents)) return frame;
    if (const auto frame = resolveScriptAnimationFrame(animation.y, scriptAnimationEvents)) return frame;
    if (const auto frame = resolveScriptAnimationFrame(animation.z, scriptAnimationEvents)) return frame;
    return std::nullopt;
}

std::optional<float> scriptFrameForAnyAxis(
    const SceneObject::ScaleKeyframeAnimation& animation,
    const ScriptAnimationEventState& scriptAnimationEvents) {
    if (const auto frame = resolveScriptAnimationFrame(animation.x, scriptAnimationEvents)) return frame;
    if (const auto frame = resolveScriptAnimationFrame(animation.y, scriptAnimationEvents)) return frame;
    if (const auto frame = resolveScriptAnimationFrame(animation.z, scriptAnimationEvents)) return frame;
    return std::nullopt;
}

float sampleTrackWithOptionalScriptFrame(
    const KeyframeTrack1D& track,
    float timeSeconds,
    const ScriptAnimationEventState* scriptAnimationEvents) {
    if (scriptAnimationEvents) {
        if (const auto frame = resolveScriptAnimationFrame(track, *scriptAnimationEvents)) {
            return sampleKeyframeTrackAtFrame(track, *frame);
        }
    }
    return sampleKeyframeTrack1D(track, timeSeconds);
}

glm::vec3 evalAnimatedOriginWithScriptEvents(
    const SceneObject::OriginKeyframeAnimation& animation,
    float timeSeconds,
    const ScriptAnimationEventState* scriptAnimationEvents) {
    glm::vec3 result = animation.base;
    if (!animation.x.keys.empty()) {
        const float sample = sampleTrackWithOptionalScriptFrame(
            animation.x, timeSeconds, scriptAnimationEvents);
        result.x = animation.relative ? animation.base.x + sample : sample;
    }
    if (!animation.y.keys.empty()) {
        const float sample = sampleTrackWithOptionalScriptFrame(
            animation.y, timeSeconds, scriptAnimationEvents);
        result.y = animation.relative ? animation.base.y + sample : sample;
    }
    if (!animation.z.keys.empty()) {
        const float sample = sampleTrackWithOptionalScriptFrame(
            animation.z, timeSeconds, scriptAnimationEvents);
        result.z = animation.relative ? animation.base.z + sample : sample;
    }
    return result;
}

glm::vec3 evalAnimatedScaleWithScriptEvents(
    const SceneObject::ScaleKeyframeAnimation& animation,
    float timeSeconds,
    const ScriptAnimationEventState* scriptAnimationEvents) {
    glm::vec3 result = animation.base;
    if (!animation.x.keys.empty()) {
        const float sample = sampleTrackWithOptionalScriptFrame(
            animation.x, timeSeconds, scriptAnimationEvents);
        result.x = animation.relative ? animation.base.x + sample : sample;
    }
    if (!animation.y.keys.empty()) {
        const float sample = sampleTrackWithOptionalScriptFrame(
            animation.y, timeSeconds, scriptAnimationEvents);
        result.y = animation.relative ? animation.base.y + sample : sample;
    }
    if (!animation.z.keys.empty()) {
        const float sample = sampleTrackWithOptionalScriptFrame(
            animation.z, timeSeconds, scriptAnimationEvents);
        result.z = animation.relative ? animation.base.z + sample : sample;
    }
    return result;
}

} // namespace

// Apply origin (position) keyframe animation each frame: sample the c0/c1/c2
// tracks at the current scene time and write base+offset back into object
// transforms. Objects without originAnimation remain unchanged.
void updateOriginAnimations(SceneRuntime& scene,
                            float timeSeconds,
                            const ScriptAnimationEventState* scriptAnimationEvents) {
    for (auto& [id, node] : scene.nodeTransforms) {
        (void)id;
        if (!node.originAnimation.has_value()) continue;
        if (hasAuthoredKeyframeEvents(*node.originAnimation)) {
            if (scriptAnimationEvents &&
                scriptFrameForAnyAxis(*node.originAnimation, *scriptAnimationEvents).has_value()) {
                node.origin = evalAnimatedOriginWithScriptEvents(*node.originAnimation,
                                                                 timeSeconds,
                                                                 scriptAnimationEvents);
            } else if (hasStartPausedTrack(*node.originAnimation)) {
                node.origin = evalAnimatedOriginWithScriptEvents(*node.originAnimation,
                                                                 timeSeconds,
                                                                 nullptr);
            }
            // Pure transform nodes with named animation events are owned by
            // WE's script scheduler (CAniClass/AnimationTaskList). Sampling
            // them by global time creates invalid intermediate states. A
            // start-paused track still defines the scheduler's initial pose.
            continue;
        }
        node.origin = evalAnimatedOriginWithScriptEvents(
            *node.originAnimation, timeSeconds, scriptAnimationEvents);
    }

    for (auto& object : scene.objects) {
        if (!object.originAnimation.has_value() || !object.origin || !object.origin->value) continue;
        const glm::vec3 sampled = evalAnimatedOriginWithScriptEvents(
            *object.originAnimation, timeSeconds, scriptAnimationEvents);
        object.origin->value->update(sampled);
        if (std::getenv("SCENE_ORIGIN_ANIM_TRACE") &&
            object.name.find("封面") != std::string::npos) {
            sLog.out("[OriginAnimTrace] t=", timeSeconds, " obj=", object.id, " '", object.name,
                     "' nativeSampled=(", sampled.x, ",", sampled.y, ",", sampled.z, ")");
        }
    }
}

void updateScaleAnimations(SceneRuntime& scene,
                           float timeSeconds,
                           const ScriptAnimationEventState* scriptAnimationEvents) {
    for (auto& [id, node] : scene.nodeTransforms) {
        (void)id;
        if (!node.scaleAnimation.has_value()) continue;
        if (hasAuthoredKeyframeEvents(*node.scaleAnimation)) {
            if (scriptAnimationEvents &&
                scriptFrameForAnyAxis(*node.scaleAnimation, *scriptAnimationEvents).has_value()) {
                node.scale = evalAnimatedScaleWithScriptEvents(*node.scaleAnimation,
                                                               timeSeconds,
                                                               scriptAnimationEvents);
            } else if (hasStartPausedTrack(*node.scaleAnimation)) {
                node.scale = evalAnimatedScaleWithScriptEvents(*node.scaleAnimation,
                                                               timeSeconds,
                                                               nullptr);
            }
            // Event-authored transform nodes need script-event playheads, not
            // scene-time sampling.
            continue;
        }
        if (node.audioScale) continue;
        node.scale = evalAnimatedScaleWithScriptEvents(
            *node.scaleAnimation, timeSeconds, scriptAnimationEvents);
    }

    for (auto& object : scene.objects) {
        if (!object.scaleAnimation.has_value() || !object.scale || !object.scale->value) continue;
        if (object.audioScale) continue;
        object.scale->value->update(evalAnimatedScaleWithScriptEvents(
            *object.scaleAnimation, timeSeconds, scriptAnimationEvents));
    }
}

} // namespace SceneRuntime
