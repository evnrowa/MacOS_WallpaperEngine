#include "SceneScriptAnimationReadback.h"

#include "SceneAnimation.h"
#include "SceneRuntime.h"
#include "SceneScriptAnimation.h"
#include "RuntimeEnvOptions.h"
#include "Script/WEScriptRuntime.h"

#include "WallpaperEngine/Logging/Log.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <string>
#include <unordered_set>

namespace SceneRuntime {
namespace {

template <typename Animation>
bool hasStartPausedTrack(const Animation& animation) {
    return animation.x.startPaused ||
           animation.y.startPaused ||
           animation.z.startPaused;
}

bool hasStartPausedTrack(const KeyframeTrack1D& track) {
    return track.startPaused;
}

bool scriptAnimSlotHasDriveSignal(const ScriptAnimSlot& slot) {
    return slot.touched && (slot.playing || slot.ended || slot.frame > 0.01);
}

bool scriptAnimSlotCanDriveTracks(const ScriptAnimSlot& slot,
                                  const KeyframeTrack1D& x,
                                  const KeyframeTrack1D& y,
                                  const KeyframeTrack1D& z) {
    return scriptAnimSlotHasDriveSignal(slot) &&
           (x.startPaused || y.startPaused || z.startPaused);
}

bool scriptAnimSlotCanDriveTrack(const ScriptAnimSlot& slot,
                                 const KeyframeTrack1D& track) {
    return scriptAnimSlotHasDriveSignal(slot) && track.startPaused;
}

template <typename Animation>
bool scriptAnimSlotCanDriveAnimation(const ScriptAnimSlot& slot,
                                     const Animation& animation) {
    return scriptAnimSlotHasDriveSignal(slot) && hasStartPausedTrack(animation);
}

template <typename Fn>
void forEachKeyframeAnimationName(const KeyframeTrack1D& track, Fn&& fn) {
    if (!track.animationName.empty()) fn(track.animationName);
}

template <typename Animation, typename Fn>
void forEachKeyframeAnimationName(const Animation& animation, Fn&& fn) {
    const std::array<const std::string*, 3> names{{&animation.x.animationName,
                                                   &animation.y.animationName,
                                                   &animation.z.animationName}};
    for (size_t i = 0; i < names.size(); ++i) {
        const std::string& name = *names[i];
        if (name.empty()) continue;
        bool duplicate = false;
        for (size_t j = 0; j < i; ++j) {
            if (*names[j] == name) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) fn(name);
    }
}

struct NamedScriptAnimSlot {
    std::string animationName;
    ScriptAnimSlot slot;
};

template <typename Animation>
std::optional<NamedScriptAnimSlot> touchedNamedScriptAnimationSlot(const WEScriptRuntime& runtime,
                                                                  int runtimeObjId,
                                                                  const Animation& animation) {
    std::optional<NamedScriptAnimSlot> result;
    forEachKeyframeAnimationName(animation, [&](const std::string& name) {
        if (result) return;
        const ScriptAnimSlot slot = runtime.animSlot(runtimeObjId, namedScriptAnimKey(name));
        if (slot.touched) result = NamedScriptAnimSlot{name, slot};
    });
    return result;
}

template <typename Animation>
bool activeNamedScriptAnimationSlot(const WEScriptRuntime& runtime,
                                    int runtimeObjId,
                                    const Animation& animation) {
    bool active = false;
    forEachKeyframeAnimationName(animation, [&](const std::string& name) {
        if (active) return;
        const ScriptAnimSlot slot = runtime.animSlot(runtimeObjId, namedScriptAnimKey(name));
        active = slot.touched && slot.frameCount > 0.0 && (slot.playing || !slot.ended);
    });
    return active;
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

std::optional<float> scriptAnimationEventFrame(const KeyframeTrack1D& track,
                                               const ScriptAnimationEventState* scriptAnimationEvents) {
    if (!scriptAnimationEvents) return std::nullopt;
    return resolveScriptAnimationFrame(track, *scriptAnimationEvents);
}

std::optional<float> scriptAnimationEventFrame(const SceneObject::OriginKeyframeAnimation& animation,
                                               const ScriptAnimationEventState* scriptAnimationEvents) {
    if (!scriptAnimationEvents) return std::nullopt;
    return scriptFrameForAnyAxis(animation, *scriptAnimationEvents);
}

std::optional<float> scriptAnimationEventFrame(const SceneObject::ScaleKeyframeAnimation& animation,
                                               const ScriptAnimationEventState* scriptAnimationEvents) {
    if (!scriptAnimationEvents) return std::nullopt;
    return scriptFrameForAnyAxis(animation, *scriptAnimationEvents);
}

bool scriptAnimationHasEventFrame(const KeyframeTrack1D& track,
                                  const ScriptAnimationEventState* scriptAnimationEvents) {
    return scriptAnimationEvents &&
           resolveScriptAnimationFrame(track, *scriptAnimationEvents).has_value();
}

bool scriptAnimationHasEventFrame(const SceneObject::OriginKeyframeAnimation& animation,
                                  const ScriptAnimationEventState* scriptAnimationEvents) {
    return scriptAnimationEvents &&
           scriptFrameForAnyAxis(animation, *scriptAnimationEvents).has_value();
}

bool scriptAnimationHasEventFrame(const SceneObject::ScaleKeyframeAnimation& animation,
                                  const ScriptAnimationEventState* scriptAnimationEvents) {
    return scriptAnimationEvents &&
           scriptFrameForAnyAxis(animation, *scriptAnimationEvents).has_value();
}

bool scriptAnimationPriorityTraceMatches(int sceneId,
                                         const std::string& objectName,
                                         const char* property,
                                         const std::string& animationName) {
    if (!envFlag("SCENE_SCRIPT_ANIMATION_TRACE", false)) return false;
    const char* rawFilter = std::getenv("SCENE_SCRIPT_ANIMATION_TRACE_FILTER");
    if (!rawFilter || !rawFilter[0]) return true;
    const std::string filter(rawFilter);
    if (objectName.find(filter) != std::string::npos) return true;
    if (animationName.find(filter) != std::string::npos) return true;
    if (property && std::string(property).find(filter) != std::string::npos) return true;
    return std::to_string(sceneId).find(filter) != std::string::npos;
}

void traceScriptAnimationPriority(int sceneId,
                                  const std::string& objectName,
                                  const char* property,
                                  const char* source,
                                  const ScriptAnimSlot* slot,
                                  const std::string& animationName = std::string()) {
    if (!scriptAnimationPriorityTraceMatches(sceneId, objectName, property, animationName)) return;
    sLog.out("[ScriptAniPriority] id=", sceneId,
             " obj='", objectName, "' prop=", property ? property : "?",
             " source=", source ? source : "?",
             animationName.empty() ? "" : " name='",
             animationName.empty() ? "" : animationName,
             animationName.empty() ? "" : "'",
             slot ? " frame=" : "",
             slot ? std::to_string(slot->frame) : "",
             slot ? " frameCount=" : "",
             slot ? std::to_string(slot->frameCount) : "",
             slot ? " playing=" : "",
             slot ? std::to_string((int)slot->playing) : "",
             slot ? " ended=" : "",
             slot ? std::to_string((int)slot->ended) : "");
}

template <typename Animation>
ScriptAnimSlot selectScriptAnimSlot(const WEScriptRuntime& runtime,
                                    int runtimeObjId,
                                    int sceneId,
                                    const std::string& objectName,
                                    const char* property,
                                    const Animation& animation,
                                    const ScriptAnimSlot& fallbackSlot,
                                    const ScriptAnimationEventState* scriptAnimationEvents,
                                    bool preferActiveScriptSlotOverEvents) {
    std::optional<NamedScriptAnimSlot> namedSlot;
    bool namedSlotResolved = false;
    auto resolveNamedSlot = [&]() -> const std::optional<NamedScriptAnimSlot>& {
        if (!namedSlotResolved) {
            namedSlot = touchedNamedScriptAnimationSlot(runtime, runtimeObjId, animation);
            namedSlotResolved = true;
        }
        return namedSlot;
    };

    const bool playingScriptSlot =
        (fallbackSlot.playing && scriptAnimSlotCanDriveAnimation(fallbackSlot, animation)) ||
        [&]() {
            const auto& slot = resolveNamedSlot();
            return slot && slot->slot.playing &&
                   scriptAnimSlotCanDriveAnimation(slot->slot, animation);
        }();
    if (preferActiveScriptSlotOverEvents && !playingScriptSlot &&
        scriptAnimationCloseRootActive(scriptAnimationEvents) &&
        scriptAnimationHasEventFrame(animation, scriptAnimationEvents)) {
        if (envFlag("SCENE_SCRIPT_ANIMATION_TRACE", false)) {
            const auto nativeFrame = scriptAnimationEventFrame(animation, scriptAnimationEvents);
            ScriptAnimSlot nativeView{};
            nativeView.frame = nativeFrame.value_or(-1.0);
            traceScriptAnimationPriority(sceneId, objectName, property, "scriptAnimationEvents.close",
                                         &nativeView);
            const auto& slot = resolveNamedSlot();
            if (slot && scriptAnimSlotHasDriveSignal(slot->slot)) {
                traceScriptAnimationPriority(sceneId, objectName, property, "suppressedNamed",
                                             &slot->slot, slot->animationName);
            }
            if (fallbackSlot.touched) {
                traceScriptAnimationPriority(sceneId, objectName, property,
                                             "suppressedPropertySlot", &fallbackSlot);
            }
        }
        return ScriptAnimSlot{};
    }
    if (preferActiveScriptSlotOverEvents) {
        const auto& slot = resolveNamedSlot();
        if (slot && scriptAnimSlotCanDriveAnimation(slot->slot, animation)) {
            traceScriptAnimationPriority(sceneId, objectName, property, "named", &slot->slot,
                                         slot->animationName);
            return slot->slot;
        }
    }
    if (preferActiveScriptSlotOverEvents &&
        scriptAnimSlotCanDriveAnimation(fallbackSlot, animation)) {
        traceScriptAnimationPriority(sceneId, objectName, property, "propertySlot", &fallbackSlot);
        return fallbackSlot;
    }
    if (scriptAnimationHasEventFrame(animation, scriptAnimationEvents)) {
        traceScriptAnimationPriority(sceneId, objectName, property, "scriptAnimationEvents", nullptr);
        if (envFlag("SCENE_SCRIPT_ANIMATION_TRACE", false)) {
            const auto& slot = resolveNamedSlot();
            if (slot && scriptAnimSlotHasDriveSignal(slot->slot)) {
                traceScriptAnimationPriority(sceneId, objectName, property, "suppressedNamed",
                                             &slot->slot, slot->animationName);
            }
            if (fallbackSlot.touched) {
                traceScriptAnimationPriority(sceneId, objectName, property,
                                             "suppressedPropertySlot", &fallbackSlot);
            }
        }
        return ScriptAnimSlot{};
    }
    const auto& slot = resolveNamedSlot();
    if (slot) {
        traceScriptAnimationPriority(sceneId, objectName, property, "named", &slot->slot,
                                     slot->animationName);
        return slot->slot;
    }
    if (fallbackSlot.touched) {
        traceScriptAnimationPriority(sceneId, objectName, property, "legacy", &fallbackSlot);
    }
    return fallbackSlot;
}

float sampleTrackFromSlot(const ScriptAnimSlot& sl, const KeyframeTrack1D& t, float base, bool relative) {
    if (t.keys.empty()) return base;
    const float v = sampleKeyframeTrackAtFrame(t, (float)sl.frame);
    return relative ? base + v : v;
}

bool trackStartPaused(const KeyframeTrack1D& x,
                      const KeyframeTrack1D& y,
                      const KeyframeTrack1D& z) {
    return x.startPaused || y.startPaused || z.startPaused;
}

void applyObjectAnimationReadback(SceneRuntime& scene,
                                  SceneObject& obj,
                                  uint32_t readbackAllow,
                                  const ScriptAnimationEventState* scriptAnimationEvents,
                                  bool coverReveal,
                                  bool preferActiveScriptSlotOverEvents,
                                  bool mediaDebugReadback) {
    obj.alphaAnimationFrameOverride.reset();
    auto it = scene.jsRuntimeObjId.find(obj.id);
    if (it == scene.jsRuntimeObjId.end()) return;
    const ScriptObjectState& s = scene.scriptRuntime->objectState(it->second);

    const ScriptAnimSlot legacySlot{s.animFrame, s.animFrameCount, s.animPlaying, s.animTouched};
    ScriptAnimSlot originSlot = coverReveal
        ? scene.scriptRuntime->animSlot(it->second, scriptAnimKey(-1, "origin")) : legacySlot;
    ScriptAnimSlot alphaSlot = coverReveal
        ? scene.scriptRuntime->animSlot(it->second, scriptAnimKey(-1, "alpha")) : legacySlot;
    ScriptAnimSlot ownScaleSlot = coverReveal
        ? scene.scriptRuntime->animSlot(it->second, scriptAnimKey(-1, "scale")) : legacySlot;
    if (obj.alphaAnimation) {
        alphaSlot = selectScriptAnimSlot(*scene.scriptRuntime, it->second, obj.id, obj.name,
                                         "alpha", *obj.alphaAnimation, alphaSlot,
                                         scriptAnimationEvents, preferActiveScriptSlotOverEvents);
    }
    if (obj.originAnimation) {
        originSlot = selectScriptAnimSlot(*scene.scriptRuntime, it->second, obj.id, obj.name,
                                          "origin", *obj.originAnimation, originSlot,
                                          scriptAnimationEvents, preferActiveScriptSlotOverEvents);
    }
    if (obj.scaleAnimation) {
        ownScaleSlot = selectScriptAnimSlot(*scene.scriptRuntime, it->second, obj.id, obj.name,
                                            "scale", *obj.scaleAnimation, ownScaleSlot,
                                            scriptAnimationEvents, preferActiveScriptSlotOverEvents);
    }

    bool scaleInheritedOriginSlot = false;
    ScriptAnimSlot scaleSlot = ownScaleSlot;
    if (preferActiveScriptSlotOverEvents && obj.originAnimation && obj.scaleAnimation &&
        !ownScaleSlot.touched && originSlot.touched &&
        trackStartPaused(obj.originAnimation->x, obj.originAnimation->y, obj.originAnimation->z) &&
        trackStartPaused(obj.scaleAnimation->x, obj.scaleAnimation->y, obj.scaleAnimation->z)) {
        scaleSlot = originSlot;
        scaleInheritedOriginSlot = true;
    }
    if ((readbackAllow & ScriptObjectState::kAlpha) && obj.alphaAnimation && obj.alpha && obj.alpha->value) {
        if (scriptAnimSlotCanDriveTrack(alphaSlot, *obj.alphaAnimation)) {
            obj.alphaAnimationFrameOverride = static_cast<float>(alphaSlot.frame);
        }
    }
    if ((readbackAllow & ScriptObjectState::kOrigin) && obj.originAnimation && obj.origin && obj.origin->value) {
        const auto& a = *obj.originAnimation;
        if (scriptAnimSlotCanDriveTracks(originSlot, a.x, a.y, a.z)) {
            glm::vec3 r(sampleTrackFromSlot(originSlot, a.x, a.base.x, a.relative),
                        sampleTrackFromSlot(originSlot, a.y, a.base.y, a.relative),
                        sampleTrackFromSlot(originSlot, a.z, a.base.z, a.relative));
            if (std::isfinite(r.x) && std::isfinite(r.y) && std::isfinite(r.z)) obj.origin->value->update(r);
        }
    }
    if ((readbackAllow & ScriptObjectState::kScale) && obj.scaleAnimation && obj.scale && obj.scale->value) {
        const auto& a = *obj.scaleAnimation;
        if (scriptAnimSlotCanDriveTracks(scaleSlot, a.x, a.y, a.z)) {
            glm::vec3 r(sampleTrackFromSlot(scaleSlot, a.x, a.base.x, a.relative),
                        sampleTrackFromSlot(scaleSlot, a.y, a.base.y, a.relative),
                        sampleTrackFromSlot(scaleSlot, a.z, a.base.z, a.relative));
            if (std::isfinite(r.x) && std::isfinite(r.y) && std::isfinite(r.z)) obj.scale->value->update(r);
        }
    }
    if (mediaDebugReadback) {
        const std::string& nm = obj.name;
        auto has = [&](const char* k) { return nm.find(k) != std::string::npos; };
        if (has("封面") || has("标题") || has("艺术家") || nm == "背景" || has("时钟")) {
            auto sp3 = [](const KeyframeTrack1D& x, const KeyframeTrack1D& y, const KeyframeTrack1D& z) {
                return (int)(x.startPaused || y.startPaused || z.startPaused);
            };
            const bool hasOA = (bool)obj.originAnimation, hasSA = (bool)obj.scaleAnimation;
            sLog.out("[MediaDbgRB] id=", obj.id, " '", obj.name, "' mask=", (int)s.writeMask,
                     " | originAnim=", (int)hasOA,
                     (hasOA ? std::string(" sp=") + std::to_string(sp3(obj.originAnimation->x, obj.originAnimation->y, obj.originAnimation->z)) : ""),
                     " oSlot{t=", (int)originSlot.touched, " f=", originSlot.frame, " p=", (int)originSlot.playing, "}",
                     " e=", (int)originSlot.ended,
                     hasOA ? std::string(" drives=") + std::to_string((int)scriptAnimSlotCanDriveTracks(originSlot, obj.originAnimation->x, obj.originAnimation->y, obj.originAnimation->z)) : std::string(),
                     " | scaleAnim=", (int)hasSA,
                     (hasSA ? std::string(" sp=") + std::to_string(sp3(obj.scaleAnimation->x, obj.scaleAnimation->y, obj.scaleAnimation->z)) : ""),
                     " sSlot{t=", (int)scaleSlot.touched, " f=", scaleSlot.frame, " p=", (int)scaleSlot.playing, "}",
                     scaleInheritedOriginSlot ? " inheritedOrigin=1" : "",
                     " e=", (int)scaleSlot.ended,
                     hasSA ? std::string(" drives=") + std::to_string((int)scriptAnimSlotCanDriveTracks(scaleSlot, obj.scaleAnimation->x, obj.scaleAnimation->y, obj.scaleAnimation->z)) : std::string());
        }
    }
}

void applyNodeAnimationReadback(SceneRuntime& scene,
                                int nodeId,
                                SceneRuntime::NodeTransform& node,
                                uint32_t readbackAllow,
                                const ScriptAnimationEventState* scriptAnimationEvents,
                                bool coverReveal,
                                bool preferActiveScriptSlotOverEvents,
                                bool mediaDebugReadback) {
    auto it = scene.jsRuntimeObjId.find(nodeId);
    if (it == scene.jsRuntimeObjId.end()) return;
    const ScriptObjectState& s = scene.scriptRuntime->objectState(it->second);
    const ScriptAnimSlot legacySlot{s.animFrame, s.animFrameCount, s.animPlaying, s.animTouched};
    ScriptAnimSlot originSlot = coverReveal
        ? scene.scriptRuntime->animSlot(it->second, scriptAnimKey(-1, "origin")) : legacySlot;
    ScriptAnimSlot ownScaleSlot = coverReveal
        ? scene.scriptRuntime->animSlot(it->second, scriptAnimKey(-1, "scale")) : legacySlot;
    if (node.originAnimation) {
        originSlot = selectScriptAnimSlot(*scene.scriptRuntime, it->second, nodeId, s.name,
                                          "origin", *node.originAnimation, originSlot,
                                          scriptAnimationEvents, preferActiveScriptSlotOverEvents);
    }
    if (node.scaleAnimation) {
        ownScaleSlot = selectScriptAnimSlot(*scene.scriptRuntime, it->second, nodeId, s.name,
                                            "scale", *node.scaleAnimation, ownScaleSlot,
                                            scriptAnimationEvents, preferActiveScriptSlotOverEvents);
    }

    bool scaleInheritedOriginSlot = false;
    ScriptAnimSlot scaleSlot = ownScaleSlot;
    if (preferActiveScriptSlotOverEvents && node.originAnimation && node.scaleAnimation &&
        !ownScaleSlot.touched && originSlot.touched &&
        trackStartPaused(node.originAnimation->x, node.originAnimation->y, node.originAnimation->z) &&
        trackStartPaused(node.scaleAnimation->x, node.scaleAnimation->y, node.scaleAnimation->z)) {
        scaleSlot = originSlot;
        scaleInheritedOriginSlot = true;
    }
    if ((readbackAllow & ScriptObjectState::kOrigin) && node.originAnimation) {
        const auto& a = *node.originAnimation;
        if (scriptAnimSlotCanDriveTracks(originSlot, a.x, a.y, a.z)) {
            glm::vec3 r(sampleTrackFromSlot(originSlot, a.x, a.base.x, a.relative),
                        sampleTrackFromSlot(originSlot, a.y, a.base.y, a.relative),
                        sampleTrackFromSlot(originSlot, a.z, a.base.z, a.relative));
            if (std::isfinite(r.x) && std::isfinite(r.y) && std::isfinite(r.z)) node.origin = r;
        }
    }
    if ((readbackAllow & ScriptObjectState::kScale) && node.scaleAnimation) {
        const auto& a = *node.scaleAnimation;
        if (scriptAnimSlotCanDriveTracks(scaleSlot, a.x, a.y, a.z)) {
            glm::vec3 r(sampleTrackFromSlot(scaleSlot, a.x, a.base.x, a.relative),
                        sampleTrackFromSlot(scaleSlot, a.y, a.base.y, a.relative),
                        sampleTrackFromSlot(scaleSlot, a.z, a.base.z, a.relative));
            if (std::isfinite(r.x) && std::isfinite(r.y) && std::isfinite(r.z)) node.scale = r;
        }
    }
    if (mediaDebugReadback && (nodeId == 46 || nodeId == 255 || nodeId == 389 ||
                               nodeId == 456 || nodeId == 522)) {
        auto sp3 = [](const KeyframeTrack1D& x, const KeyframeTrack1D& y, const KeyframeTrack1D& z) {
            return (int)(x.startPaused || y.startPaused || z.startPaused);
        };
        const bool hasOA = (bool)node.originAnimation, hasSA = (bool)node.scaleAnimation;
        sLog.out("[MediaDbgRBNode] id=", nodeId, " '", s.name, "' mask=", (int)s.writeMask,
                 " | originAnim=", (int)hasOA,
                 (hasOA ? std::string(" sp=") + std::to_string(sp3(node.originAnimation->x, node.originAnimation->y, node.originAnimation->z)) : ""),
                 " oSlot{t=", (int)originSlot.touched, " f=", originSlot.frame, " p=", (int)originSlot.playing, "}",
                 " e=", (int)originSlot.ended,
                 hasOA ? std::string(" drives=") + std::to_string((int)scriptAnimSlotCanDriveTracks(originSlot, node.originAnimation->x, node.originAnimation->y, node.originAnimation->z)) : std::string(),
                 " | scaleAnim=", (int)hasSA,
                 (hasSA ? std::string(" sp=") + std::to_string(sp3(node.scaleAnimation->x, node.scaleAnimation->y, node.scaleAnimation->z)) : ""),
                 " sSlot{t=", (int)scaleSlot.touched, " f=", scaleSlot.frame, " p=", (int)scaleSlot.playing, "}",
                 scaleInheritedOriginSlot ? " inheritedOrigin=1" : "",
                 " e=", (int)scaleSlot.ended,
                 hasSA ? std::string(" drives=") + std::to_string((int)scriptAnimSlotCanDriveTracks(scaleSlot, node.scaleAnimation->x, node.scaleAnimation->y, node.scaleAnimation->z)) : std::string());
    }
}

} // namespace

bool objectHasActiveNamedScriptAnimation(const WEScriptRuntime& runtime,
                                         int runtimeObjId,
                                         const SceneObject& obj) {
    if (obj.alphaAnimation &&
        activeNamedScriptAnimationSlot(runtime, runtimeObjId, *obj.alphaAnimation)) {
        return true;
    }
    if (obj.originAnimation &&
        activeNamedScriptAnimationSlot(runtime, runtimeObjId, *obj.originAnimation)) {
        return true;
    }
    if (obj.scaleAnimation &&
        activeNamedScriptAnimationSlot(runtime, runtimeObjId, *obj.scaleAnimation)) {
        return true;
    }
    return false;
}

void applyScriptAnimationReadback(SceneRuntime& scene,
                                  uint32_t readbackAllow,
                                  const ScriptAnimationEventState* scriptAnimationEvents,
                                  bool coverReveal,
                                  bool preferActiveScriptSlotOverEvents,
                                  bool mediaDebugReadback) {
    if (!scene.scriptRuntime) return;

    std::unordered_set<int> concreteIds;
    concreteIds.reserve(scene.objects.size() + scene.particles.size());
    for (auto& obj : scene.objects) {
        concreteIds.insert(obj.id);
        applyObjectAnimationReadback(scene,
                                     obj,
                                     readbackAllow,
                                     scriptAnimationEvents,
                                     coverReveal,
                                     preferActiveScriptSlotOverEvents,
                                     mediaDebugReadback);
    }
    for (const auto& pobj : scene.particles) concreteIds.insert(pobj.id);
    for (auto& [nodeId, node] : scene.nodeTransforms) {
        if (concreteIds.count(nodeId)) continue;
        applyNodeAnimationReadback(scene,
                                   nodeId,
                                   node,
                                   readbackAllow,
                                   scriptAnimationEvents,
                                   coverReveal,
                                   preferActiveScriptSlotOverEvents,
                                   mediaDebugReadback);
    }
}

} // namespace SceneRuntime
