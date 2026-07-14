#include "SceneConstantAnimation.h"

#include <algorithm>
#include <unordered_map>

#include "SceneObject.h"
#include "SceneRuntime.h"
#include "SceneScriptAnimation.h"
#include "WallpaperEngine/Data/Model/UserSetting.h"

namespace SceneRuntime {

using DynamicValue = WallpaperEngine::Data::Model::DynamicValue;
using ShaderConstantMap = WallpaperEngine::Data::Model::ShaderConstantMap;
using UserSettingUniquePtr = WallpaperEngine::Data::Model::UserSettingUniquePtr;
using WallpaperEngine::Data::JSON::JSON;

namespace {

int componentCountForValue(const DynamicValue& value) {
    switch (value.getType()) {
        case DynamicValue::UnderlyingType::IVec4:
        case DynamicValue::UnderlyingType::Vec4:
            return 4;
        case DynamicValue::UnderlyingType::IVec3:
        case DynamicValue::UnderlyingType::Vec3:
            return 3;
        case DynamicValue::UnderlyingType::IVec2:
        case DynamicValue::UnderlyingType::Vec2:
            return 2;
        case DynamicValue::UnderlyingType::Float:
        case DynamicValue::UnderlyingType::Int:
        case DynamicValue::UnderlyingType::Boolean:
            return 1;
        default:
            return 0;
    }
}

glm::vec4 valueAsVec4(const DynamicValue& value) {
    switch (value.getType()) {
        case DynamicValue::UnderlyingType::IVec4: {
            const auto v = value.getIVec4();
            return glm::vec4((float)v.x, (float)v.y, (float)v.z, (float)v.w);
        }
        case DynamicValue::UnderlyingType::IVec3: {
            const auto v = value.getIVec3();
            return glm::vec4((float)v.x, (float)v.y, (float)v.z, 0.0f);
        }
        case DynamicValue::UnderlyingType::IVec2: {
            const auto v = value.getIVec2();
            return glm::vec4((float)v.x, (float)v.y, 0.0f, 0.0f);
        }
        case DynamicValue::UnderlyingType::Vec4:
            return value.getVec4();
        case DynamicValue::UnderlyingType::Vec3: {
            const auto v = value.getVec3();
            return glm::vec4(v, 0.0f);
        }
        case DynamicValue::UnderlyingType::Vec2: {
            const auto v = value.getVec2();
            return glm::vec4(v, 0.0f, 0.0f);
        }
        case DynamicValue::UnderlyingType::Boolean:
            return glm::vec4(value.getBool() ? 1.0f : 0.0f);
        case DynamicValue::UnderlyingType::Int:
            return glm::vec4((float)value.getInt());
        case DynamicValue::UnderlyingType::Float:
        default:
            return glm::vec4(value.getFloat());
    }
}

bool hasKeyframes(const ShaderConstantAnimation& animation) {
    return std::any_of(animation.channels.begin(), animation.channels.end(),
                       [](const KeyframeTrack1D& channel) { return !channel.keys.empty(); });
}

bool isStartPaused(const ShaderConstantAnimation& animation) {
    return std::any_of(animation.channels.begin(), animation.channels.end(),
                       [](const KeyframeTrack1D& channel) {
                           return channel.startPaused && !channel.keys.empty();
                       });
}

bool hasExplicitStartPaused(const ShaderConstantAnimation& animation) {
    return std::any_of(animation.channels.begin(), animation.channels.end(),
                       [](const KeyframeTrack1D& channel) {
                           return channel.startPausedSpecified;
                       });
}

std::optional<float> nativeScriptAnimationFrame(const ShaderConstantAnimation& animation,
                                                const ScriptAnimationEventState& scriptAnimationEvents) {
    for (const auto& channel : animation.channels) {
        if (channel.keys.empty()) continue;
        if (const auto frame = resolveScriptAnimationFrame(channel, scriptAnimationEvents)) {
            return frame;
        }
    }
    return std::nullopt;
}

void forceStartPaused(ShaderConstantAnimation& animation) {
    for (auto& channel : animation.channels) {
        channel.startPaused = true;
    }
}

void inheritParentStartPaused(std::vector<ShaderConstantAnimation>& animations) {
    if (animations.empty()) return;

    std::unordered_map<std::string, bool> parentPaused;
    parentPaused.reserve(animations.size());
    for (const auto& animation : animations) {
        parentPaused[animation.constantName] = isStartPaused(animation);
    }

    bool changed = true;
    for (int pass = 0; pass < 4 && changed; ++pass) {
        changed = false;
        for (auto& animation : animations) {
            if (animation.parentKey.empty() || hasExplicitStartPaused(animation) || isStartPaused(animation)) {
                continue;
            }
            const auto it = parentPaused.find(animation.parentKey);
            if (it == parentPaused.end() || !it->second) {
                continue;
            }
            forceStartPaused(animation);
            parentPaused[animation.constantName] = true;
            changed = true;
        }
    }
}

glm::vec4 evaluateConstantAnimation(const ShaderConstantAnimation& animation,
                                    float timeSeconds,
                                    const ScriptAnimationEventState* scriptAnimationEvents) {
    glm::vec4 value = animation.base;
    for (int i = 0; i < 4; ++i) {
        const auto& channel = animation.channels[(size_t)i];
        if (channel.keys.empty()) continue;
        const auto scriptFrame = scriptAnimationEvents
            ? resolveScriptAnimationFrame(channel, *scriptAnimationEvents)
            : std::nullopt;
        const float sampled = scriptFrame.has_value()
            ? sampleKeyframeTrackAtFrame(channel, *scriptFrame)
            : sampleKeyframeTrack1D(channel, timeSeconds);
        value[(glm::length_t)i] = animation.relative ? animation.base[(glm::length_t)i] + sampled : sampled;
    }
    return value;
}

void writeAnimatedValue(const ShaderConstantAnimation& animation,
                        const glm::vec4& value,
                        const UserSettingUniquePtr& setting) {
    if (!setting || !setting->value) return;

    switch (animation.valueType) {
        case DynamicValue::UnderlyingType::IVec4:
            setting->value->update(glm::ivec4(value));
            return;
        case DynamicValue::UnderlyingType::IVec3:
            setting->value->update(glm::ivec3(glm::vec3(value)));
            return;
        case DynamicValue::UnderlyingType::IVec2:
            setting->value->update(glm::ivec2(glm::vec2(value)));
            return;
        case DynamicValue::UnderlyingType::Vec4:
            setting->value->update(value);
            return;
        case DynamicValue::UnderlyingType::Vec3:
            setting->value->update(glm::vec3(value));
            return;
        case DynamicValue::UnderlyingType::Vec2:
            setting->value->update(glm::vec2(value));
            return;
        case DynamicValue::UnderlyingType::Boolean:
            setting->value->update(value.x != 0.0f);
            return;
        case DynamicValue::UnderlyingType::Int:
            // Shader constants are untyped at the scene JSON level: authors often write a float
            // uniform's resting value as `1`, then animate it to fractional values such as 0.3.
            // Preserve the sampled float instead of truncating to 0, which would collapse masks.
            setting->value->update(value.x);
            return;
        case DynamicValue::UnderlyingType::Float:
        default:
            setting->value->update(value.x);
            return;
    }
}

void applyConstantAnimations(std::vector<ScenePass>& passes,
                             float timeSeconds,
                             const ScriptAnimationEventState* scriptAnimationEvents,
                             float mediaThumbnailEventTime) {
    for (auto& pass : passes) {
        for (const auto& animation : pass.constantAnimations) {
            ShaderConstantMap& target = animation.overrideConstants
                ? pass.overrideConstants
                : pass.constants;
            const auto it = target.find(animation.constantName);
            if (it == target.end()) continue;
            // Media-cover crossfade: replay the track from the last mediaThumbnailChanged
            // epoch (the bound script's getAnimation().play()), not from scene t=0 — a
            // free-running `single` track finishes once at startup and the previous→current
            // cover crossfade never shows again on later track changes.
            float sampleTime = timeSeconds;
            if (animation.restartOnMediaThumbnail && mediaThumbnailEventTime >= 0.0f) {
                sampleTime = std::max(0.0f, timeSeconds - mediaThumbnailEventTime);
            }
            writeAnimatedValue(animation,
                               evaluateConstantAnimation(animation, sampleTime, scriptAnimationEvents),
                               it->second);
        }
    }
}

} // namespace

std::vector<ShaderConstantAnimation> parseShaderConstantAnimations(
    const JSON& constantsJson,
    const ShaderConstantMap& parsedConstants,
    bool overrideConstants) {
    std::vector<ShaderConstantAnimation> out;
    if (!constantsJson.is_object()) return out;

    for (const auto& kv : constantsJson.items()) {
        const auto& raw = kv.value();
        if (!raw.is_object()) continue;
        const auto animIt = raw.find("animation");
        if (animIt == raw.end() || !animIt->is_object()) continue;

        const auto parsedIt = parsedConstants.find(kv.key());
        if (parsedIt == parsedConstants.end() || !parsedIt->second || !parsedIt->second->value) {
            continue;
        }

        const DynamicValue& baseValue = *parsedIt->second->value;
        const int componentCount = componentCountForValue(baseValue);
        if (componentCount <= 0) continue;

        KeyframeOptions1D options = parseKeyframeOptions1D(*animIt);
        applyScriptSchedulerInitialPause(options, raw);

        ShaderConstantAnimation animation;
        animation.constantName = kv.key();
        animation.overrideConstants = overrideConstants;
        animation.base = valueAsVec4(baseValue);
        animation.relative = parseAnimationRelative(*animIt, false);
        animation.componentCount = componentCount;
        animation.valueType = baseValue.getType();
        if (options.parentKey.has_value()) {
            animation.parentKey = *options.parentKey;
        }
        animation.channels[0] = parseKeyframeTrack1D(*animIt, "c0", options);
        animation.channels[1] = parseKeyframeTrack1D(*animIt, "c1", options);
        animation.channels[2] = parseKeyframeTrack1D(*animIt, "c2", options);
        animation.channels[3] = parseKeyframeTrack1D(*animIt, "c3", options);

        if (hasKeyframes(animation)) {
            out.push_back(std::move(animation));
        }
    }

    inheritParentStartPaused(out);
    return out;
}

void updateShaderConstantAnimations(SceneRuntime& scene,
                                    float timeSeconds,
                                    const ScriptAnimationEventState* scriptAnimationEvents) {
    for (auto& obj : scene.objects) {
        applyConstantAnimations(obj.materialPasses, timeSeconds, scriptAnimationEvents,
                                scene.lastMediaThumbnailEventTime);
        applyConstantAnimations(obj.effectPasses, timeSeconds, scriptAnimationEvents,
                                scene.lastMediaThumbnailEventTime);
    }
}

void applyScriptTimelineConstantAnimations(
    SceneRuntime& scene,
    const std::function<std::optional<ScriptTimelineSlot>(int, int, const std::string&)>& slotForAnimation,
    const ScriptAnimationEventState* scriptAnimationEvents) {
    auto applyPasses = [&](int objId, std::vector<ScenePass>& passes) {
        for (auto& pass : passes) {
            const int eff = pass.effectInstanceId.value_or(-1);
            std::unordered_map<std::string, float> closeFramesByConstant;
            if (scriptAnimationCloseRootActive(scriptAnimationEvents)) {
                closeFramesByConstant.reserve(pass.constantAnimations.size());
                for (const auto& animation : pass.constantAnimations) {
                    if (const auto frame = nativeScriptAnimationFrame(animation, *scriptAnimationEvents)) {
                        closeFramesByConstant[animation.constantName] = *frame;
                    }
                }
            }
            for (const auto& animation : pass.constantAnimations) {
                // Only event-scheduler-driven constants (a channel carries an addTask binding or is
                // startpaused) are JS-timeline-driven; free-running constants stay on codex's path.
                bool scriptDriven = false, startPaused = false;
                bool hasTaskBinding = false, onlyEventDispatcherBindings = true;
                for (const auto& ch : animation.channels) {
                    if (ch.keys.empty()) continue;
                    if (!ch.scriptTaskBindings.empty() || ch.startPaused) scriptDriven = true;
                    if (ch.startPaused) startPaused = true;
                    for (const auto& binding : ch.scriptTaskBindings) {
                        hasTaskBinding = true;
                        if (binding.taskListName != "eventDispatcher")
                            onlyEventDispatcherBindings = false;
                    }
                }
                if (!scriptDriven) continue;
                // xy's close root (mStartB) is a native event-scheduler transition. JS CAniClass
                // slots for the same constants may still be touched/ended at the open endpoint
                // (e.g. Radius frame 60), so the close frame must win while mStartB is active.
                std::optional<float> closeFrame;
                const auto closeIt = closeFramesByConstant.find(animation.constantName);
                if (closeIt != closeFramesByConstant.end()) {
                    closeFrame = closeIt->second;
                } else if (!animation.parentKey.empty()) {
                    const auto parentCloseIt = closeFramesByConstant.find(animation.parentKey);
                    if (parentCloseIt != closeFramesByConstant.end()) {
                        closeFrame = parentCloseIt->second;
                    }
                }
                // Resolve THIS animation's own JS timeline frame (per effect pass, by constant name).
                std::optional<ScriptTimelineSlot> slotOpt = slotForAnimation(objId, eff, animation.constantName);
                bool inheritedParentSlot = false;
                if ((!slotOpt || !slotOpt->touched) && !animation.parentKey.empty()) {
                    std::optional<ScriptTimelineSlot> parentSlot = slotForAnimation(objId, eff, animation.parentKey);
                    if (parentSlot && parentSlot->touched) {
                        slotOpt = parentSlot;
                        inheritedParentSlot = true;
                    }
                }
                std::optional<float> frameOpt;
                if (slotOpt && slotOpt->touched) {
                    const bool endedAtEndpoint =
                        slotOpt->ended && !slotOpt->playing && slotOpt->frameCount > 0.0f &&
                        (slotOpt->frame <= 0.01f || slotOpt->frame >= slotOpt->frameCount - 0.01f);
                    // EventDispatcher-triggered timelines in xy are one-shot content/color update
                    // wipes. Their endpoint is the resting mask, not a layout state to hold over
                    // the component. Once the JS CAniClass has ended, let startpaused constants
                    // fall back to frame 0 instead of pinning the last update-wipe frame.
                    if (!(hasTaskBinding && onlyEventDispatcherBindings && endedAtEndpoint)) {
                        frameOpt = slotOpt->frame;
                    }
                }
                float frame;
                if (closeFrame) frame = *closeFrame;   // native mStartB close overrides stale JS open slot
                else if (frameOpt) frame = *frameOpt;  // its CAniClass played: use its frame
                else if (startPaused) frame = 0.0f;    // never played + paused: rest at authored start
                else continue;                         // never played, not paused: keep codex's value
                ShaderConstantMap& target = animation.overrideConstants ? pass.overrideConstants : pass.constants;
                const auto it = target.find(animation.constantName);
                if (it == target.end()) continue;
                glm::vec4 value = animation.base;
                for (int i = 0; i < 4; ++i) {
                    if (animation.channels[(size_t)i].keys.empty()) continue;
                    const float s = sampleKeyframeTrackAtFrame(animation.channels[(size_t)i], frame);
                    value[(glm::length_t)i] = animation.relative ? animation.base[(glm::length_t)i] + s : s;
                }
                writeAnimatedValue(animation, value, it->second);
                if (std::getenv("SCENE_JS_ANIM_DEBUG"))
                    fprintf(stdout, "[constAnim] obj=%d eff=%d const='%s' frame=%.1f%s value=(%.3f,%.3f,%.3f,%.3f)\n",
                            objId, eff,
                            (animation.constantName + (inheritedParentSlot ? "<parent>" : "")).c_str(),
                            frame, closeFrame ? " close" : "",
                            value.x, value.y, value.z, value.w);
            }
        }
    };
    for (auto& obj : scene.objects) {
        applyPasses(obj.id, obj.materialPasses);
        applyPasses(obj.id, obj.effectPasses);
    }
}

// Legacy (5cc0ade) variant used when SCENE_JS_COVER_REVEAL is off: one frame per OBJECT
// (frameForObject), applied to every script-driven constant on it; never played => keep codex's
// value (no startpaused rest). Preserved verbatim so the default path stays byte-identical.
void applyScriptTimelineConstantAnimationsLegacy(
    SceneRuntime& scene,
    const std::function<std::optional<float>(int)>& frameForObject) {
    auto applyPasses = [&](int objId, std::vector<ScenePass>& passes) {
        std::optional<float> frame;
        bool resolved = false;
        for (auto& pass : passes) {
            for (const auto& animation : pass.constantAnimations) {
                bool scriptDriven = false;
                for (const auto& ch : animation.channels)
                    if (!ch.keys.empty() && (!ch.scriptTaskBindings.empty() || ch.startPaused)) { scriptDriven = true; break; }
                if (!scriptDriven) continue;
                if (!resolved) { frame = frameForObject(objId); resolved = true; }
                if (!frame) return;
                ShaderConstantMap& target = animation.overrideConstants ? pass.overrideConstants : pass.constants;
                const auto it = target.find(animation.constantName);
                if (it == target.end()) continue;
                glm::vec4 value = animation.base;
                for (int i = 0; i < 4; ++i) {
                    if (animation.channels[(size_t)i].keys.empty()) continue;
                    const float s = sampleKeyframeTrackAtFrame(animation.channels[(size_t)i], *frame);
                    value[(glm::length_t)i] = animation.relative ? animation.base[(glm::length_t)i] + s : s;
                }
                writeAnimatedValue(animation, value, it->second);
            }
        }
    };
    for (auto& obj : scene.objects) {
        applyPasses(obj.id, obj.materialPasses);
        applyPasses(obj.id, obj.effectPasses);
    }
}

} // namespace SceneRuntime
