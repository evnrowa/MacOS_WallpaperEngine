#include "SceneScriptRuntimeBridge.h"

#include "NowPlayingState.h"
#include "ParticleInstanceScriptBindings.h"
#include "RuntimeEnvOptions.h"
#include "SceneCameraMatrices.h"
#include "SceneMediaScriptIntegration.h"
#include "SceneRuntime.h"
#include "SceneScriptAnimation.h"
#include "SceneScriptAnimationReadback.h"
#include "SceneScriptLayerBindings.h"
#include "SceneScriptPreparedBindings.h"
#include "SceneScriptSharedState.h"
#include "SceneSpaceUtils.h"
#include "Script/WEScriptRuntime.h"

#include "Metal/SignpostScope.h"
#include "WallpaperEngine/Logging/Log.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace SceneRuntime {

static ScriptMat4 scriptMat4FromGlm(const glm::mat4& m) {
    ScriptMat4 out{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            out[col * 4 + row] = m[col][row];
        }
    }
    return out;
}

static glm::mat4 glmMat4FromScript(const ScriptMat4& m) {
    glm::mat4 out(1.0f);
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            out[col][row] = static_cast<float>(m[col * 4 + row]);
        }
    }
    return out;
}

static ScriptCameraTransforms scriptPerspectiveCameraTransforms(const SceneRuntime& scene,
                                                               const glm::vec2& targetSize) {
    const ScenePerspectiveCameraMatrices matrices =
        perspectiveCameraMatrices(scene,
                                  std::max(targetSize.x, 1.0f),
                                  std::max(targetSize.y, 1.0f));
    ScriptCameraTransforms out;
    out.view = scriptMat4FromGlm(matrices.view);
    out.projection = scriptMat4FromGlm(matrices.projection);
    out.viewProjection = scriptMat4FromGlm(matrices.viewProjection);
    return out;
}

static void applyScriptCameraTransformOverride(SceneRuntime& scene,
                                               const ScriptCameraTransforms& transforms) {
    scene.cameraViewOverride = glmMat4FromScript(transforms.view);
    scene.cameraProjectionOverride = glmMat4FromScript(transforms.projection);
    scene.cameraViewProjectionOverride = glmMat4FromScript(transforms.viewProjection);
    scene.cameraMatricesOverridden = true;
}

void refreshScriptRuntimeCameraTransforms(SceneRuntime& scene,
                                          const glm::vec2& targetSize) {
    if (!scene.scriptRuntime) return;
    scene.scriptRuntime->setCameraTransforms(
        scriptPerspectiveCameraTransforms(scene, targetSize));
}

static double keyframeTrackLength(const KeyframeTrack1D& track) {
    return track.keys.empty() ? 0.0 : static_cast<double>(track.length);
}

static double keyframeAnimationLength(const KeyframeTrack1D& track) {
    return keyframeTrackLength(track);
}

template <typename Animation>
static double keyframeAnimationLength(const Animation& animation) {
    return std::max({keyframeTrackLength(animation.x),
                     keyframeTrackLength(animation.y),
                     keyframeTrackLength(animation.z)});
}

template <typename Fn>
static void forEachKeyframeAnimationName(const KeyframeTrack1D& track, Fn&& fn) {
    if (!track.animationName.empty()) fn(track.animationName);
}

template <typename Animation, typename Fn>
static void forEachKeyframeAnimationName(const Animation& animation, Fn&& fn) {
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

// ─── Utility Ctx methods (operate on per-frame context) ──────────────────────



// --- effect-pass read-back helpers (SCENE_JS_RUNTIME=1) ---
// A constantshadervalues script transforms its constant via init/update(value)->value.
// We round-trip Float/Int/Vec2/Vec3 constants (Bool/Vec4 remain on the legacy skip path).
namespace {
using WEDynamicValue = WallpaperEngine::Data::Model::DynamicValue;

ScriptValue dynamicToScriptValue(const WEDynamicValue& d) {
    using K = ScriptValue::Kind;
    ScriptValue sv;
    switch (d.getType()) {
        case WEDynamicValue::Float: sv.kind = K::Number; sv.number = d.getFloat(); break;
        case WEDynamicValue::Int:   sv.kind = K::Number; sv.number = d.getInt(); break;
        case WEDynamicValue::Boolean: sv.kind = K::Bool; sv.boolean = d.getBool(); break;
        case WEDynamicValue::Vec2: { auto v = d.getVec2(); sv.kind = K::Vec3; sv.vec = {v.x, v.y, 0.0}; } break;
        case WEDynamicValue::Vec3: { auto v = d.getVec3(); sv.kind = K::Vec3; sv.vec = {v.x, v.y, v.z}; } break;
        default: sv.kind = K::Number; sv.number = 0.0; break;
    }
    return sv;
}
void scriptValueToDynamic(WEDynamicValue& d, const ScriptValue& sv) {
    const bool isVec = sv.kind == ScriptValue::Kind::Vec3;
    switch (d.getType()) {
        case WEDynamicValue::Float:
        case WEDynamicValue::Int:  d.update(static_cast<float>(isVec ? sv.vec.x : sv.number)); break;
        case WEDynamicValue::Boolean:
            d.update(sv.kind == ScriptValue::Kind::Bool ? sv.boolean :
                     (isVec ? sv.vec.x != 0.0 : sv.number != 0.0));
            break;
        case WEDynamicValue::Vec2: d.update(glm::vec2(sv.vec.x, sv.vec.y)); break;
        case WEDynamicValue::Vec3: d.update(glm::vec3(sv.vec.x, sv.vec.y, sv.vec.z)); break;
        default: break;
    }
}

// Resolve each constant-bound script to its live pass DynamicValue and invoke
// fn(runtimeObjId, effectInstanceId, constantName, dynamicValue) for the types we round-trip.
// Effect constants must be matched by effect instance, not just constant name: WE scenes commonly
// have several effects named "Radius"/"Area" on one object, and conflating them makes JS read-back
// clobber the wrong mask/visibility pass.
template <typename F>
void forEachConstantScript(SceneRuntime& scene, F&& fn) {
    if (scriptPreparedBindingsEnabled()) {
        const PreparedScriptBindingPlan& plan = preparedScriptBindingPlan(scene);
        for (const PreparedScriptConstantBinding& binding : plan.constants) {
            if (!binding.value) continue;
            fn(binding.runtimeObjectId,
               binding.effectInstanceId,
               binding.propertyName,
               *binding.value);
        }
        return;
    }
    for (const auto& cs : scene.capturedScripts) {
        if (cs.propertyPath.find("constantshadervalues") == std::string::npos) continue;
        auto rit = scene.jsRuntimeObjId.find(cs.objId);
        if (rit == scene.jsRuntimeObjId.end()) continue;
        SceneObject* obj = nullptr;
        for (auto& o : scene.objects) if (o.id == cs.objId) { obj = &o; break; }
        if (!obj) continue;
        // Skip constants that codex's SceneTimeStage owns (the time filter `stage`): xy binds a JS
        // `stage` script to every time_switching effect, but in our bridge that script returns 0
        // and its read-back would clobber the C++-computed time-of-day every frame — freezing the
        // time filter once JS went default-on. Let SceneTimeStage drive these; the JS push/read-back
        // must not touch them.
        auto passMatchesScript = [&](const ScenePass& p) {
            return cs.effectInstanceId < 0 || p.effectInstanceId.value_or(-1) == cs.effectInstanceId;
        };
        auto ownedByTimeStage = [&](const std::vector<ScenePass>& passes) {
            for (const auto& p : passes) {
                if (!passMatchesScript(p)) continue;
                if (std::find(p.timeStageConstantNames.begin(), p.timeStageConstantNames.end(),
                              cs.boundProperty) != p.timeStageConstantNames.end()) return true;
            }
            return false;
        };
        if (ownedByTimeStage(obj->effectPasses) || ownedByTimeStage(obj->materialPasses)) continue;
        auto scan = [&](std::vector<ScenePass>& passes) -> WEDynamicValue* {
            for (auto& p : passes) {
                if (!passMatchesScript(p)) continue;
                if (p.auxiliary) continue;
                if (auto it = p.overrideConstants.find(cs.boundProperty); it != p.overrideConstants.end() && it->second && it->second->value) return it->second->value.get();
                if (auto it = p.constants.find(cs.boundProperty); it != p.constants.end() && it->second && it->second->value) return it->second->value.get();
            }
            return nullptr;
        };
        WEDynamicValue* dv = scan(obj->effectPasses);
        if (!dv) dv = scan(obj->materialPasses);
        if (!dv) continue;
        const auto t = dv->getType();
        if (t != WEDynamicValue::Float && t != WEDynamicValue::Int && t != WEDynamicValue::Vec2 && t != WEDynamicValue::Vec3) continue;
        fn(rit->second, cs.effectInstanceId, cs.boundProperty, *dv);
    }
}

template <typename F>
void forEachEffectVisibleScript(SceneRuntime& scene, F&& fn) {
    if (scriptPreparedBindingsEnabled()) {
        const PreparedScriptBindingPlan& plan = preparedScriptBindingPlan(scene);
        for (const PreparedScriptEffectVisibleBinding& binding : plan.effectVisibility) {
            if (!binding.value) continue;
            fn(binding.runtimeObjectId, binding.effectInstanceId, *binding.value);
        }
        return;
    }
    for (const auto& cs : scene.capturedScripts) {
        if (cs.effectInstanceId < 0) continue;
        if (cs.boundProperty != "visible") continue;
        if (cs.propertyPath.find("effects[") == std::string::npos) continue;
        auto rit = scene.jsRuntimeObjId.find(cs.objId);
        if (rit == scene.jsRuntimeObjId.end()) continue;
        for (auto& obj : scene.objects) {
            if (obj.id != cs.objId) continue;
            for (auto& pass : obj.effectPasses) {
                if (pass.effectInstanceId.value_or(-1) != cs.effectInstanceId) continue;
                if (!pass.effectVisible || !pass.effectVisible->value) continue;
                fn(rit->second, cs.effectInstanceId, *pass.effectVisible->value);
            }
            break;
        }
    }
}

template <typename F>
void forEachPuppetLayerPropertyScript(SceneRuntime& scene, F&& fn) {
    if (scriptPreparedBindingsEnabled()) {
        const PreparedScriptBindingPlan& plan = preparedScriptBindingPlan(scene);
        for (const PreparedScriptPuppetLayerBinding& binding : plan.puppetLayers) {
            if (!binding.object ||
                binding.layerIndex >= binding.object->puppetAnimationLayers.size()) {
                continue;
            }
            fn(binding.runtimeObjectId,
               binding.bindingInstanceId,
               binding.propertyName,
               binding.object->puppetAnimationLayers[binding.layerIndex]);
        }
        return;
    }

    for (const CapturedScript& script : scene.capturedScripts) {
        if (script.animationLayerIndex < 0) continue;
        if (script.boundProperty != "rate" &&
            script.boundProperty != "blend" &&
            script.boundProperty != "visible") {
            continue;
        }
        const auto runtimeIt = scene.jsRuntimeObjId.find(script.objId);
        if (runtimeIt == scene.jsRuntimeObjId.end()) continue;
        for (SceneObject& object : scene.objects) {
            if (object.id != script.objId ||
                script.animationLayerIndex >=
                    static_cast<int>(object.puppetAnimationLayers.size())) {
                continue;
            }
            fn(runtimeIt->second,
               script.bindingInstanceId,
               script.boundProperty,
               object.puppetAnimationLayers[
                   static_cast<size_t>(script.animationLayerIndex)]);
            break;
        }
    }
}

void pushPuppetLayerPropertyScriptValues(SceneRuntime& scene, WEScriptRuntime& runtime) {
    forEachPuppetLayerPropertyScript(
        scene,
        [&](int runtimeObjectId,
            int bindingInstanceId,
            const std::string& property,
            const SceneObject::PuppetAnimationLayer& layer) {
            ScriptValue value;
            if (property == "visible") {
                value.kind = ScriptValue::Kind::Bool;
                value.boolean = layer.visible;
            } else {
                value.kind = ScriptValue::Kind::Number;
                value.number = property == "rate" ? layer.rate : layer.blend;
            }
            runtime.setBoundValue(
                runtimeObjectId, property, value, bindingInstanceId);
        });
}

void pullPuppetLayerPropertyScriptValues(SceneRuntime& scene, WEScriptRuntime& runtime) {
    forEachPuppetLayerPropertyScript(
        scene,
        [&](int runtimeObjectId,
            int bindingInstanceId,
            const std::string& property,
            SceneObject::PuppetAnimationLayer& layer) {
            ScriptValue value;
            if (!runtime.getReturnValue(
                    runtimeObjectId, property, &value, bindingInstanceId)) {
                return;
            }
            const double scalar = value.kind == ScriptValue::Kind::Bool
                ? (value.boolean ? 1.0 : 0.0)
                : (value.kind == ScriptValue::Kind::Vec3
                    ? value.vec.x
                    : value.number);
            if (property == "rate") {
                if (std::isfinite(scalar)) layer.rate = static_cast<float>(scalar);
            } else if (property == "blend") {
                if (std::isfinite(scalar)) layer.blend = static_cast<float>(scalar);
            } else if (property == "visible") {
                layer.visible = scalar != 0.0;
            }
        });
}

void synchronizeScriptPuppetLayerRates(
    SceneRuntime& scene,
    WEScriptRuntime& runtime,
    double elapsedSeconds) {
    for (const SceneObject& object : scene.objects) {
        const auto runtimeIt = scene.jsRuntimeObjId.find(object.id);
        if (runtimeIt == scene.jsRuntimeObjId.end()) continue;
        for (size_t layerIndex = 0;
             layerIndex < object.puppetAnimationLayers.size();
             ++layerIndex) {
            runtime.synchronizePuppetAnimationLayerRate(
                runtimeIt->second,
                layerIndex,
                object.puppetAnimationLayers[layerIndex].rate,
                elapsedSeconds);
        }
    }
}
} // namespace

// SCENE_JS_RUNTIME=1: run the wallpaper's own object scripts under JavaScriptCore and
// (Phase 2b) write the computed per-object state back into the scene. The runtime is
// built once, then ticked each frame; afterwards any thisObject/thisLayer field a script
// wrote is applied to the matching SceneObject (visible/alpha/origin/scale/parallaxDepth).

// Read-back can be A/B'd via SCENE_JS_RUNTIME_APPLY=0. With the flag OFF the whole thing
// is a no-op (capturedScripts is empty for scenes without scripts).
static double puppetLayerFrameCount(const SceneObject& obj,
                                    const SceneObject::PuppetAnimationLayer& layer) {
    if (!obj.puppetController || layer.animation < 0) return 0.0;
    return static_cast<double>(obj.puppetController->animationFrameCount(layer.animation));
}

static void seedScriptPuppetAnimationLayers(SceneRuntime& scene, WEScriptRuntime& runtime) {
    for (const auto& obj : scene.objects) {
        if (obj.puppetAnimationLayers.empty()) continue;
        auto rit = scene.jsRuntimeObjId.find(obj.id);
        if (rit == scene.jsRuntimeObjId.end()) continue;
        std::vector<ScriptPuppetAnimationLayerState> layers;
        layers.reserve(obj.puppetAnimationLayers.size());
        for (const auto& layer : obj.puppetAnimationLayers) {
            ScriptPuppetAnimationLayerState state;
            state.id = layer.id;
            state.name = layer.name;
            state.frameCount = puppetLayerFrameCount(obj, layer);
            state.fps = obj.puppetController
                ? obj.puppetController->animationFPS(layer.animation)
                : 0.0;
            state.duration = obj.puppetController
                ? obj.puppetController->animationDuration(layer.animation)
                : 0.0;
            state.frame = std::clamp((double)layer.initialProgress, 0.0, 1.0) * state.frameCount;
            state.rate = layer.rate;
            state.blend = layer.blend;
            state.visible = layer.visible;
            const auto playbackMode = obj.puppetController
                ? obj.puppetController->animationPlaybackMode(layer.animation)
                : WallpaperEngine::Data::Model::PuppetPlaybackMode::Loop;
            if (playbackMode == WallpaperEngine::Data::Model::PuppetPlaybackMode::PingPong) {
                state.playbackMode = ScriptPuppetAnimationLayerState::PlaybackMode::Mirror;
            } else if (playbackMode == WallpaperEngine::Data::Model::PuppetPlaybackMode::Once) {
                state.playbackMode = ScriptPuppetAnimationLayerState::PlaybackMode::Single;
            }
            layers.push_back(std::move(state));
        }
        runtime.seedPuppetAnimationLayers(rit->second, layers);
    }
}

void applyScriptPuppetAnimationLayerReadback(SceneRuntime& scene) {
    if (!scene.scriptRuntime) return;
    for (auto& obj : scene.objects) {
        if (obj.puppetAnimationLayers.empty()) continue;
        auto rit = scene.jsRuntimeObjId.find(obj.id);
        if (rit == scene.jsRuntimeObjId.end()) continue;
        const ScriptObjectState& state = scene.scriptRuntime->objectState(rit->second);
        const size_t n = std::min(obj.puppetAnimationLayers.size(), state.puppetLayers.size());
        bool consumedFrameDirty = false;
        for (size_t i = 0; i < n; ++i) {
            const auto& src = state.puppetLayers[i];
            auto& dst = obj.puppetAnimationLayers[i];
            // Once a JS runtime exists it owns the AnimationLayer clock, so
            // getFrame(), setFrame(), play/pause/stop and the renderer all
            // observe the same bounded clock. The controller consumes the
            // exact frame-domain value without advancing a second time.
            dst.externallyDrivenClock = true;
            dst.requestedFrame = src.frame;
            ++dst.seekRevision;
            dst.seekDiscontinuous = src.frameDirty;
            if ((src.writeMask & ScriptPuppetAnimationLayerState::kWriteVisible) != 0) {
                dst.visible = src.visible;
            }
            if ((src.writeMask & ScriptPuppetAnimationLayerState::kWriteBlend) != 0) {
                dst.blend = (float)src.blend;
            }
            if ((src.writeMask & (ScriptPuppetAnimationLayerState::kWriteRate |
                                  ScriptPuppetAnimationLayerState::kWritePlayback)) != 0) {
                dst.rate = src.playing ? (float)src.rate : 0.0f;
            }
            if (src.frameDirty) {
                consumedFrameDirty = true;
            }
        }
        if (consumedFrameDirty) {
            scene.scriptRuntime->clearPuppetAnimationLayerFrameDirty(rit->second);
        }
    }
}

static void ensureScriptRuntime(SceneRuntime& scene,
                                bool kCoverReveal,
                                bool debug) {
    if (!scene.scriptRuntime) {
        auto rt = std::make_shared<WEScriptRuntime>(kCoverReveal, kCoverReveal);
        if (!scene.userPropertiesJson.empty()) rt->setUserProperties(scene.userPropertiesJson);
        scene.jsRuntimeObjId.clear();
        auto ensureRuntimeObject = [&](int sceneId, const std::string& name) -> int {
            if (sceneId < 0) return -1;
            if (auto it = scene.jsRuntimeObjId.find(sceneId); it != scene.jsRuntimeObjId.end())
                return it->second;
            const int rObj = rt->registerObject(name);
            scene.jsRuntimeObjId.emplace(sceneId, rObj);
            return rObj;
        };
        for (const auto& obj : scene.objects) {
            ensureRuntimeObject(obj.id, obj.name);
        }
        for (const auto& model : scene.models) {
            ensureRuntimeObject(model.id, model.name);
        }
        for (const auto& pobj : scene.particles) {
            ensureRuntimeObject(pobj.id, pobj.name);
        }
        std::vector<int> nodeIds;
        nodeIds.reserve(scene.nodeTransforms.size());
        for (const auto& [nodeId, node] : scene.nodeTransforms) {
            (void)node;
            nodeIds.push_back(nodeId);
        }
        std::sort(nodeIds.begin(), nodeIds.end());
        for (int nodeId : nodeIds) {
            const auto nit = scene.nodeTransforms.find(nodeId);
            if (nit == scene.nodeTransforms.end()) continue;
            ensureRuntimeObject(nodeId, nit->second.name);
        }
        auto setRuntimeParent = [&](int sceneId, int parentSceneId) {
            auto it = scene.jsRuntimeObjId.find(sceneId);
            if (it == scene.jsRuntimeObjId.end()) return;
            int parentRuntimeId = -1;
            if (parentSceneId >= 0) {
                auto pit = scene.jsRuntimeObjId.find(parentSceneId);
                if (pit != scene.jsRuntimeObjId.end()) parentRuntimeId = pit->second;
            }
            rt->setObjectParent(it->second, parentRuntimeId);
        };
        auto& concreteScriptIds = scene.jsConcreteObjectIds;
        concreteScriptIds.clear();
        concreteScriptIds.reserve(scene.objects.size() + scene.models.size() + scene.particles.size());
        for (const auto& obj : scene.objects) {
            concreteScriptIds.insert(obj.id);
            setRuntimeParent(obj.id, obj.parentId);
        }
        for (const auto& model : scene.models) {
            concreteScriptIds.insert(model.id);
            setRuntimeParent(model.id, model.parentId);
        }
        for (const auto& pobj : scene.particles) {
            concreteScriptIds.insert(pobj.id);
            setRuntimeParent(pobj.id, pobj.parentId);
        }
        for (const auto& [nodeId, node] : scene.nodeTransforms) {
            if (concreteScriptIds.count(nodeId)) continue;
            setRuntimeParent(nodeId, node.parentId);
        }
        for (const auto& cs : scene.capturedScripts) {
            const int rObj = ensureRuntimeObject(cs.objId, cs.objectName);
            if (rObj < 0) continue;
            std::string err;
            rt->loadObjectScript(rObj, cs.propertyPath, cs.boundProperty, cs.bindingInstanceId,
                                 cs.source, cs.scriptPropertiesJson, &err);
        }
        // Seed each scripted object's initial typed state (origin/scale/alpha/visible) from
        // its authored scene values so a property script's init(value)/applyUserProperties
        // sees the real authored value, not the ScriptObjectState defaults. Without this,
        // xy's clock origin script captures origPos=value=0 then writes origin=origPos+0=0,
        // collapsing the clock onto the scene origin. Must run before callInit.
        seedScriptLayerState(scene, *rt, ScriptLayerSeedPhase::Initial);
        // getAnimation() frame span PER SCRIPT: a script bound to scale must report the scale
        // track's length, not the origin's — the author's CAniClass validates that an event is
        // bound to frame==frameCount (the cover has separate origin/scale animations of length
        // 60 vs 50/120; one frameCount per object made the scale script throw). Keyed by
        // (objId, boundProperty); the runtime selects by the currently-running script.
        {
            // Length of an effect/material-pass constant animation = its longest keyframe channel,
            // looked up by (effectInstanceId, constantName). The cover's two visible_area `Area`
            // passes are 60 (reveal) and 120 (startpaused title-wipe); each CAniClass needs its OWN
            // length, so we must NOT collapse both to the object's origin-track length (the old bug).
            auto constLen = [](const SceneObject& o, int eff, const std::string& name) -> double {
                double best = 0.0;
                auto scan = [&](const std::vector<ScenePass>& passes) {
                    for (const auto& p : passes) {
                        if (p.effectInstanceId.value_or(-1) != eff) continue;
                        for (const auto& a : p.constantAnimations) {
                            if (a.constantName != name) continue;
                            for (const auto& ch : a.channels)
                                if (!ch.keys.empty()) best = std::max(best, (double)ch.length);
                        }
                    }
                };
                scan(o.materialPasses); scan(o.effectPasses);
                return best;
            };
            std::unordered_map<int, const SceneObject*> byId;
            for (const auto& o : scene.objects) byId[o.id] = &o;
            auto registerNamedAnimationFrames = [&](int sceneId, const auto& animation) {
                auto rit = scene.jsRuntimeObjId.find(sceneId);
                if (rit == scene.jsRuntimeObjId.end()) return;
                const double fc = keyframeAnimationLength(animation);
                if (fc <= 0.0) return;
                forEachKeyframeAnimationName(animation, [&](const std::string& name) {
                    const std::string animKey = namedScriptAnimKey(name);
                    rt->setScriptAnimationFrameCount(rit->second, animKey, fc);
                    if (std::getenv("SCENE_JS_ANIM_DEBUG"))
                        sLog.out("[animFC] sceneId=", sceneId, " animKey='", animKey, "' fc=", fc);
                });
            };
            for (const auto& o : scene.objects) {
                if (o.alphaAnimation) registerNamedAnimationFrames(o.id, *o.alphaAnimation);
                if (o.originAnimation) registerNamedAnimationFrames(o.id, *o.originAnimation);
                if (o.scaleAnimation) registerNamedAnimationFrames(o.id, *o.scaleAnimation);
            }
            for (const auto& [nodeId, node] : scene.nodeTransforms) {
                if (node.originAnimation) registerNamedAnimationFrames(nodeId, *node.originAnimation);
                if (node.scaleAnimation) registerNamedAnimationFrames(nodeId, *node.scaleAnimation);
            }
            for (const auto& cs : scene.capturedScripts) {
                auto rit = scene.jsRuntimeObjId.find(cs.objId);
                auto oit = byId.find(cs.objId);
                auto nit = scene.nodeTransforms.find(cs.objId);
                if (rit == scene.jsRuntimeObjId.end()) continue;
                const std::string& bp = cs.boundProperty;
                double fc = 0.0;
                // COVER_REVEAL on: effect/material-pass constants use their OWN track length (eff387
                // gets 120, not the object's origin length). Off: legacy 5cc0ade fc = object's
                // origin/scale/alpha track, keyed by bound property alone.
                if (oit != byId.end()) {
                    const SceneObject& o = *oit->second;
                    if (kCoverReveal && cs.effectInstanceId >= 0)
                        fc = constLen(o, cs.effectInstanceId, bp);
                    else if (bp.find("scale") != std::string::npos && o.scaleAnimation)
                        fc = keyframeAnimationLength(*o.scaleAnimation);
                    else if (bp.find("alpha") != std::string::npos && o.alphaAnimation)
                        fc = o.alphaAnimation->keys.empty() ? 0.0 : (double)o.alphaAnimation->length;
                    else if (o.originAnimation)  // origin (or any other) prefers the origin track
                        fc = keyframeAnimationLength(*o.originAnimation);
                    else if (o.scaleAnimation)
                        fc = keyframeAnimationLength(*o.scaleAnimation);
                } else if (nit != scene.nodeTransforms.end()) {
                    const auto& n = nit->second;
                    if (bp.find("scale") != std::string::npos && n.scaleAnimation)
                        fc = keyframeAnimationLength(*n.scaleAnimation);
                    else if (n.originAnimation)
                        fc = keyframeAnimationLength(*n.originAnimation);
                    else if (n.scaleAnimation)
                        fc = keyframeAnimationLength(*n.scaleAnimation);
                } else {
                    continue;
                }
                const std::string animKey = kCoverReveal ? scriptAnimKey(cs.effectInstanceId, bp) : bp;
                rt->setScriptAnimationFrameCount(rit->second, animKey, fc);
                if (std::getenv("SCENE_JS_ANIM_DEBUG") && fc > 0.0)
                    sLog.out("[animFC] obj='", cs.objectName, "' id=", cs.objId, " animKey='", animKey, "' fc=", fc);
            }
        }
        // Mark WE media-cover crossfade constants: the constant's bound script restarts its
        // keyframe track via getAnimation().play() on each mediaThumbnailChanged (the standard
        // blend/blendgradient cover template, media + mumu). Native evaluation then replays the
        // track from scene.lastMediaThumbnailEventTime (see applyConstantAnimations) so the
        // previous→current crossfade shows on every track change, not just at scene start.
        for (const auto& cs : scene.capturedScripts) {
            if (cs.effectInstanceId < 0) continue;
            if (cs.source.find("mediaThumbnailChanged") == std::string::npos ||
                cs.source.find("getAnimation") == std::string::npos)
                continue;
            for (auto& obj : scene.objects) {
                if (obj.id != cs.objId) continue;
                auto markPasses = [&](std::vector<ScenePass>& passes) {
                    for (auto& p : passes) {
                        if (p.effectInstanceId.value_or(-1) != cs.effectInstanceId) continue;
                        for (auto& a : p.constantAnimations) {
                            if (a.constantName == cs.boundProperty) {
                                a.restartOnMediaThumbnail = true;
                                if (std::getenv("SCENE_JS_ANIM_DEBUG"))
                                    sLog.out("[mediaAnim] restart-on-thumbnail obj=", obj.id,
                                             " '", obj.name, "' eff=", cs.effectInstanceId,
                                             " const=", a.constantName);
                            }
                        }
                    }
                };
                markPasses(obj.materialPasses);
                markPasses(obj.effectPasses);
                break;
            }
        }
        // Seed constant-bound scripts with the authored constant value so init(value) is valid.
        forEachConstantScript(scene, [&](int rObj, int eff, const std::string& n, WEDynamicValue& dv) {
            rt->setBoundValue(rObj, n, dynamicToScriptValue(dv), eff); });
        forEachEffectVisibleScript(scene, [&](int rObj, int eff, WEDynamicValue& dv) {
            rt->setBoundValue(rObj, "visible", dynamicToScriptValue(dv), eff); });
        pushPuppetLayerPropertyScriptValues(scene, *rt);
        pushParticleInstanceScriptValues(scene, *rt);
        if (std::getenv("SCENE_JS_ANIM_DEBUG"))
            rt->evalScript(
                "globalThis.__caniLog=[];"
                "if(typeof shared!=='undefined'){"
                "if(shared.testAniList&&shared.testAniList.start){var __S=shared.testAniList.start;"
                "shared.testAniList.start=function(e){__caniLog.push('start('+e+')');return __S.call(this,e);};}"
                "if(shared.testAniList&&shared.testAniList.backward){var __B=shared.testAniList.backward;"
                "shared.testAniList.backward=function(e){__caniLog.push('backward('+e+')');return __B.call(this,e);};}"
                "}");
        // engine.canvasSize/screenResolution: inject the authored ortho size BEFORE init()
        // so layout scripts (slider * canvasSize → layer origin) compute real coordinates.
        rt->evalScript("globalThis.__canvasW=" + std::to_string(scene.orthoSize.x) +
                       ";globalThis.__canvasH=" + std::to_string(scene.orthoSize.y) + ";");
        rt->setCameraTransforms(scriptPerspectiveCameraTransforms(scene, scene.orthoSize));
        seedScriptPuppetAnimationLayers(scene, *rt);
        rt->callInit();
        if (std::getenv("SCENE_JS_ANIM_DEBUG"))
            sLog.out("[probe] m_exp_on_update=", rt->evalScript("''+(engine.userProperties&&engine.userProperties.m_exp_on_update)"),
                     " media=", rt->evalScript("''+(engine.userProperties&&engine.userProperties.media)"),
                     " c=", rt->evalScript("''+(engine.userProperties&&engine.userProperties.c)"),
                     " testAniList=", rt->evalScript("''+(typeof shared!=='undefined'&&!!shared.testAniList)"));
        if (!scene.userPropertiesJson.empty()) rt->applyUserProperties(scene.userPropertiesJson);
        forEachConstantScript(scene, [&](int rObj, int eff, const std::string& n, WEDynamicValue& dv) {
            ScriptValue sv; if (rt->getReturnValue(rObj, n, &sv, eff)) scriptValueToDynamic(dv, sv); });
        forEachEffectVisibleScript(scene, [&](int rObj, int eff, WEDynamicValue& dv) {
            ScriptValue sv; if (rt->getReturnValue(rObj, "visible", &sv, eff)) scriptValueToDynamic(dv, sv); });
        pullPuppetLayerPropertyScriptValues(scene, *rt);
        synchronizeScriptPuppetLayerRates(scene, *rt, 0.0);
        pullParticleInstanceScriptValues(scene, *rt);
        scene.scriptRuntime = rt;
        if (debug) {
            sLog.out("[JsRuntime] built: objects=", rt->objectCount(),
                     " scripts=", (int)scene.capturedScripts.size(),
                     " loaded=", rt->loadedScriptCount(),
                     " parseErr=", rt->parseErrorCount(),
                     " runErr=", rt->runErrorCount());
            const auto& errs = rt->errors();
            static const size_t kErrDump = []{ const char* s=::getenv("SCENE_JS_ERR_DUMP"); return (s&&s[0])?(size_t)std::max(0,atoi(s)):(size_t)10; }();
            for (size_t i = 0; i < errs.size() && i < kErrDump; i++) sLog.out("  [JsRuntime] ", errs[i]);
        }
    }
}

static bool updateScriptRuntimeLivePhase(
    SceneRuntime& scene,
    float timeSeconds,
    float dtSeconds,
    const ScriptSharedState& sharedState,
    const glm::vec2& cursorViewportOrthoSize) {
    // Seed shared palette globals before media events. xy's mediaThumbnailChanged() dispatches
    // m*ColorUpdate listeners immediately, and #77's mixed-color listener reads shared.mTextColor /
    // shared.mMixedColor instead of event.data.
    {
        Metal::OptionalSignpostScope sp(
            Metal::signpostProfileEnabled(), "script.live_seed");
        pushSharedColorsToRuntime(scene, sharedState);
        // Property-bound update(value) scripts expect `value` to be the live property value from the
        // previous frame, not the one-time authored seed. Push the renderer's current object/node state
        // into JSC before events and update(); seedObjectState deliberately leaves writeMask untouched.
        seedScriptLayerState(scene, *scene.scriptRuntime, ScriptLayerSeedPhase::Live);
    }

    // Deliver now-playing media events (cover/clock expand UI). Runs every frame but only
    // dispatches on an actual state change. Independent of read-back APPLY — the scheduler
    // must react regardless; its computed values are then read back below when apply is on.
    {
        Metal::OptionalSignpostScope sp(
            Metal::signpostProfileEnabled(), "script.media_events");
        dispatchMediaEventsFromEnv(scene, sharedState, (float)timeSeconds);
        if (std::getenv("SCENE_JS_ANIM_DEBUG")) {
            std::string log = scene.scriptRuntime->evalScript("var s=(__caniLog||[]).join(' | ');__caniLog=[];s");
            if (!log.empty()) sLog.out("[CAniTrace] ", log);
        }
    }

    const bool apply = envFlag("SCENE_JS_RUNTIME_APPLY", true);
    // Push live effect-pass constant values so each constant script's update(value) sees them.
    {
        Metal::OptionalSignpostScope sp(
            Metal::signpostProfileEnabled(), "script.binding_push");
        if (apply) {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_push.constants");
            forEachConstantScript(scene, [&](int rObj, int eff, const std::string& n, WEDynamicValue& dv) {
                scene.scriptRuntime->setBoundValue(rObj, n, dynamicToScriptValue(dv), eff); });
        }
        if (apply) {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_push.visibility");
            forEachEffectVisibleScript(scene, [&](int rObj, int eff, WEDynamicValue& dv) {
                scene.scriptRuntime->setBoundValue(rObj, "visible", dynamicToScriptValue(dv), eff); });
        }
        if (apply) {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_push.particles");
            pushParticleInstanceScriptValues(scene, *scene.scriptRuntime);
        }
        if (apply) {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_push.puppet_layers");
            pushPuppetLayerPropertyScriptValues(scene, *scene.scriptRuntime);
        }
    }

    // Feed this frame's FFT spectrum to the JS audio buffers (engine.registerAudioBuffers) so the
    // audio-viz waveform and the cover's reactive border respond to the music.
    {
        Metal::OptionalSignpostScope sp(
            Metal::signpostProfileEnabled(), "script.input_push");
        scene.scriptRuntime->setAudioSpectrum(scene.audio.spectrum16.data(), (int)scene.audio.spectrum16.size(),
                                              scene.audio.spectrum32.data(), (int)scene.audio.spectrum32.size());
        scene.scriptRuntime->setCameraTransforms(scriptPerspectiveCameraTransforms(scene, scene.orthoSize));
        const glm::vec2 cursor01 = scene.mousePos01.value_or(glm::vec2(0.5f, 0.5f));
        const double nx = std::clamp(static_cast<double>(cursor01.x), 0.0, 1.0);
        const double ny = std::clamp(static_cast<double>(cursor01.y), 0.0, 1.0);
        const glm::vec2 cursorWorldXY = cursorWorldPositionFromViewport01(
            glm::vec2(static_cast<float>(nx), static_cast<float>(ny)),
            scene.orthoSize,
            cursorViewportOrthoSize);
        const ScriptVec3 cursorWorld{
            static_cast<double>(cursorWorldXY.x),
            static_cast<double>(cursorWorldXY.y),
            0.0,
        };
        scene.scriptRuntime->setInputCursor(cursorWorld, nx, ny, scene.pointerButtonDown);
    }

    {
        Metal::OptionalSignpostScope sp(
            Metal::signpostProfileEnabled(), "script.call_update");
        scene.scriptRuntime->callUpdate(dtSeconds, timeSeconds);
    }
    if (std::getenv("SCENE_JS_ANIM_DEBUG"))
        sLog.out("[media] shared after update ", scriptSharedColorDebugSnapshot(scene.scriptRuntime.get()));

    if (auto cameraOverride = scene.scriptRuntime->cameraTransformOverride()) {
        applyScriptCameraTransformOverride(scene, *cameraOverride);
    } else {
        scene.cameraMatricesOverridden = false;
    }

    return apply;
}

static void pullScriptRuntimeReadback(
    SceneRuntime& scene,
    float timeSeconds,
    float dtSeconds,
    const ScriptSharedState& sharedState,
    const ScriptAnimationEventState* scriptAnimationEvents,
    bool kCoverReveal,
    bool preferActiveScriptSlotOverEvents) {
    // Write transformed effect-pass constants back into the passes.
    {
        Metal::OptionalSignpostScope sp(
            Metal::signpostProfileEnabled(), "script.binding_pull");
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_pull.constants");
            forEachConstantScript(scene, [&](int rObj, int eff, const std::string& n, WEDynamicValue& dv) {
                ScriptValue sv; if (scene.scriptRuntime->getReturnValue(rObj, n, &sv, eff)) scriptValueToDynamic(dv, sv); });
        }
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_pull.visibility");
            forEachEffectVisibleScript(scene, [&](int rObj, int eff, WEDynamicValue& dv) {
                ScriptValue sv; if (scene.scriptRuntime->getReturnValue(rObj, "visible", &sv, eff)) scriptValueToDynamic(dv, sv); });
        }
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_pull.particles");
            pullParticleInstanceScriptValues(scene, *scene.scriptRuntime);
        }
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.binding_pull.puppet_layers");
            pullPuppetLayerPropertyScriptValues(scene, *scene.scriptRuntime);
            synchronizeScriptPuppetLayerRates(
                scene, *scene.scriptRuntime, dtSeconds);
        }
    }

    // Make the artwork color reach the title/artist text, the cover translucent fill, and the cover's
    // circular audio bars. Those listeners apply their color ONLY on the one-shot mRefreshTextColor;
    // the album auto-pick path animates via mPlayTextUpdateAni (which they do NOT subscribe to), so in
    // the live now-playing path they get stuck at the default-path color (m_text_color light blue /
    // authored near-black 'Bg color' / the audio-viz default red) — the JS read-back above then writes
    // that stale default into the pass constants. The clock recovers (it reads shared.textColorAni each
    // frame); the bound color constants do not. applyScriptSharedState() (run before the JS update)
    // already computed the album color for exactly these parsed color-role bindings, so re-apply it
    // AFTER the read-back to let the artwork color WIN over the JS default for those constants only.
    // Uses the STABLE C++ album colors (state.textColor/mixedColor/…), not the animated *ColorAni, so
    // it does not feed the author's transition interpolator back into itself. Scoped to media color
    // roles + gated on sharedState.active (no media → no-op → non-media scenes byte-identical).
    // Toggle with SCENE_MEDIA_COLOR_WINS.
    {
        Metal::OptionalSignpostScope sp(
            Metal::signpostProfileEnabled(), "script.post_readback");
        auto scriptValueToString = [](const ScriptValue& sv) -> std::string {
            switch (sv.kind) {
                case ScriptValue::Kind::String: return sv.str;
                case ScriptValue::Kind::Bool: return sv.boolean ? "true" : "false";
                case ScriptValue::Kind::Number: return std::to_string(sv.number);
                case ScriptValue::Kind::Vec3:
                    return std::to_string(sv.vec.x) + "," +
                           std::to_string(sv.vec.y) + "," +
                           std::to_string(sv.vec.z);
            }
            return {};
        };
        std::unordered_set<int> mediaTextObjectIds;
        bool clearMediaText = false;
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.post.media_state");
            static const bool kMediaColorWins = envFlag("SCENE_MEDIA_COLOR_WINS", true);
            if (kMediaColorWins && sharedState.active && !rendererMediaSignatureStopped(scene))
                applyScriptSharedState(scene, sharedState);
            // Paused keeps current media (WE semantics): song title/artist text must survive the
            // paused state and clear only when there is truly no current media (stop/quit).
            const bool mediaTextDataPresent = [] {
                const NowPlayingSnapshot np = nowPlaying().get();
                if (np.active) {
                    return nowPlayingHasThumbnail(np) && playbackStateHasCurrentMedia(np.playback);
                }
                const char* pb = std::getenv("SCENE_MEDIA_PLAYBACK");
                return sceneMediaEnvHasThumbnail() &&
                       playbackStateHasCurrentMedia(pb ? std::string(pb) : std::string());
            }();
            clearMediaText = rendererMediaSignatureStopped(scene) ||
                             (!rendererMediaIntegrationActive() && !mediaTextDataPresent);
            for (const auto& cs : scene.capturedScripts) {
                if (cs.boundProperty != "text") continue;
                if (cs.source.find("mediaPropertiesChanged") == std::string::npos) continue;
                mediaTextObjectIds.insert(cs.objId);
                auto rit = scene.jsRuntimeObjId.find(cs.objId);
                if (rit == scene.jsRuntimeObjId.end()) continue;
                for (auto& obj : scene.objects) {
                    if (obj.id == cs.objId) {
                        if (clearMediaText) {
                            obj.text.clear();
                            break;
                        }
                        ScriptValue sv;
                        if (scene.scriptRuntime->getReturnValue(rit->second, "text", &sv))
                            obj.text = scriptValueToString(sv);
                        break;
                    }
                }
            }
        }
        const uint32_t readbackAllow = scriptReadbackMaskFromEnv();
        const bool dumpReadback = scriptReadbackDumpEnabled();
        static const bool kMediaDebugReadback = envFlag("SCENE_MEDIA_DEBUG", false);
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.post.text");
            applyScriptLayerTextReadback(scene, dumpReadback, timeSeconds);
        }
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.post.basic");
            applyScriptLayerBasicReadback(scene, readbackAllow, dumpReadback, timeSeconds);
        }

        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.post.media_host_text");
            for (auto& obj : scene.objects) {
                auto it = scene.jsRuntimeObjId.find(obj.id);
                if (it == scene.jsRuntimeObjId.end()) continue;
                const ScriptObjectState& s = scene.scriptRuntime->objectState(it->second);
                if (!clearMediaText &&
                    (scriptHostWriteMaskForReadback(s) & ScriptObjectState::kText) &&
                    obj.textLayer && mediaTextObjectIds.count(obj.id))
                    obj.text = s.text;
            }
        }
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.post.animation");
            applyScriptAnimationReadback(scene,
                                         readbackAllow,
                                         scriptAnimationEvents,
                                         kCoverReveal,
                                         preferActiveScriptSlotOverEvents,
                                         kMediaDebugReadback);
        }
        {
            Metal::OptionalSignpostScope spPhase(
                Metal::signpostProfileEnabled(), "script.post.clear_dirty");
            scene.scriptRuntime->clearFrameWriteMasks();
        }
    }
}

void updateScriptRuntimeFrameBridge(SceneRuntime& scene, float timeSeconds, float dtSeconds,
                                const ScriptSharedState& sharedState,
                                const ScriptAnimationEventState* scriptAnimationEvents,
                                const glm::vec2& cursorViewportOrthoSize) {
    if (scene.capturedScripts.empty()) return;
    const bool debug = envFlag("SCENE_JS_RUNTIME_DEBUG", false);
    // SCENE_JS_COVER_REVEAL (explicit override) / media-auto reveal: off => legacy per-object getAnimation timelines
    // (frameCount keyed by bound property; readback drives origin/scale from the per-object
    // animFrame) == 5cc0ade. On => per-effect-pass keying for the media cover reveal.
    const bool kCoverReveal = sceneJsCoverRevealActive(scene);
    const bool preferActiveScriptSlotOverEvents =
        kCoverReveal ||
        sceneHasMediaScriptAnimationRoots(scene);
    // mediaScriptAnimationHadPlayback remains a one-way transition ratchet for appending mStartB
    // and for the stopped-media collapse window. It must not affect slot priority here; otherwise
    // the readback path would stay in media mode forever after one playback edge.
    ensureScriptRuntime(scene, kCoverReveal, debug);
    if (!updateScriptRuntimeLivePhase(
            scene, timeSeconds, dtSeconds, sharedState, cursorViewportOrthoSize)) {
        return;
    }
    pullScriptRuntimeReadback(
        scene,
        timeSeconds,
        dtSeconds,
        sharedState,
        scriptAnimationEvents,
        kCoverReveal,
        preferActiveScriptSlotOverEvents);
}

} // namespace SceneRuntime
