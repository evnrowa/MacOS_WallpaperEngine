#include "SceneScriptPreparedBindings.h"

#include "RuntimeEnvOptions.h"
#include "SceneRuntime.h"

#include "WallpaperEngine/Data/Model/DynamicValue.h"

#include <algorithm>
#include <optional>
#include <unordered_map>

namespace SceneRuntime {
namespace {

using WEDynamicValue = WallpaperEngine::Data::Model::DynamicValue;

std::optional<PreparedParticleInstanceField> particleField(const std::string& name) {
    if (name == "count") return PreparedParticleInstanceField::Count;
    if (name == "rate") return PreparedParticleInstanceField::Rate;
    if (name == "lifetime") return PreparedParticleInstanceField::Lifetime;
    if (name == "alpha") return PreparedParticleInstanceField::Alpha;
    if (name == "size") return PreparedParticleInstanceField::Size;
    if (name == "speed") return PreparedParticleInstanceField::Speed;
    if (name == "brightness") return PreparedParticleInstanceField::Brightness;
    if (name == "colorn") return PreparedParticleInstanceField::ColorN;
    return std::nullopt;
}

std::optional<PreparedPuppetLayerField> puppetLayerField(const std::string& name) {
    if (name == "rate") return PreparedPuppetLayerField::Rate;
    if (name == "blend") return PreparedPuppetLayerField::Blend;
    if (name == "visible") return PreparedPuppetLayerField::Visible;
    return std::nullopt;
}

bool planMatchesScene(const PreparedScriptBindingPlan& plan, const SceneRuntime& scene) {
    return plan.valid &&
           plan.scene == &scene &&
           plan.capturedScriptsData == scene.capturedScripts.data() &&
           plan.capturedScriptsSize == scene.capturedScripts.size() &&
           plan.objectsData == scene.objects.data() &&
           plan.objectsSize == scene.objects.size() &&
           plan.particlesData == scene.particles.data() &&
           plan.particlesSize == scene.particles.size() &&
           plan.runtimeObjectIdCount == scene.jsRuntimeObjId.size();
}

} // namespace

bool scriptPreparedBindingsEnabled() {
    static const bool enabled = envFlag("SCENE_JS_PREPARED_BINDINGS", true);
    return enabled;
}

const PreparedScriptBindingPlan& preparedScriptBindingPlan(SceneRuntime& scene) {
    PreparedScriptBindingPlan& plan = scene.preparedScriptBindings;
    if (planMatchesScene(plan, scene)) return plan;

    plan = PreparedScriptBindingPlan{};
    plan.scene = &scene;
    plan.capturedScriptsData = scene.capturedScripts.data();
    plan.capturedScriptsSize = scene.capturedScripts.size();
    plan.objectsData = scene.objects.data();
    plan.objectsSize = scene.objects.size();
    plan.particlesData = scene.particles.data();
    plan.particlesSize = scene.particles.size();
    plan.runtimeObjectIdCount = scene.jsRuntimeObjId.size();

    std::unordered_map<int, SceneObject*> objectsById;
    objectsById.reserve(scene.objects.size());
    for (auto& object : scene.objects) objectsById.emplace(object.id, &object);

    std::unordered_map<int, SceneParticleObject*> particlesById;
    particlesById.reserve(scene.particles.size());
    for (auto& particle : scene.particles) particlesById.emplace(particle.id, &particle);

    plan.constants.reserve(scene.capturedScripts.size());
    plan.effectVisibility.reserve(scene.capturedScripts.size());
    plan.particleInstances.reserve(scene.capturedScripts.size());
    plan.puppetLayers.reserve(scene.capturedScripts.size());

    for (const CapturedScript& script : scene.capturedScripts) {
        const auto runtimeIt = scene.jsRuntimeObjId.find(script.objId);
        if (runtimeIt == scene.jsRuntimeObjId.end()) continue;
        const int runtimeObjectId = runtimeIt->second;

        if (script.propertyPath.find("constantshadervalues") != std::string::npos) {
            const auto objectIt = objectsById.find(script.objId);
            if (objectIt != objectsById.end()) {
                SceneObject& object = *objectIt->second;
                auto passMatchesScript = [&](const ScenePass& pass) {
                    return script.effectInstanceId < 0 ||
                           pass.effectInstanceId.value_or(-1) == script.effectInstanceId;
                };
                auto ownedByTimeStage = [&](const std::vector<ScenePass>& passes) {
                    for (const ScenePass& pass : passes) {
                        if (!passMatchesScript(pass)) continue;
                        if (std::find(pass.timeStageConstantNames.begin(),
                                      pass.timeStageConstantNames.end(),
                                      script.boundProperty) != pass.timeStageConstantNames.end()) {
                            return true;
                        }
                    }
                    return false;
                };
                if (!ownedByTimeStage(object.effectPasses) &&
                    !ownedByTimeStage(object.materialPasses)) {
                    auto findValue = [&](std::vector<ScenePass>& passes) -> WEDynamicValue* {
                        for (ScenePass& pass : passes) {
                            if (!passMatchesScript(pass)) continue;
                            // Generated auxiliary passes mirror a source pass
                            // after script evaluation; they must never become
                            // the owner of the captured script binding.
                            if (pass.auxiliary) continue;
                            if (auto it = pass.overrideConstants.find(script.boundProperty);
                                it != pass.overrideConstants.end() && it->second && it->second->value) {
                                return it->second->value.get();
                            }
                            if (auto it = pass.constants.find(script.boundProperty);
                                it != pass.constants.end() && it->second && it->second->value) {
                                return it->second->value.get();
                            }
                        }
                        return nullptr;
                    };
                    WEDynamicValue* value = findValue(object.effectPasses);
                    if (!value) value = findValue(object.materialPasses);
                    if (value) {
                        const auto type = value->getType();
                        if (type == WEDynamicValue::Float || type == WEDynamicValue::Int ||
                            type == WEDynamicValue::Vec2 || type == WEDynamicValue::Vec3) {
                            plan.constants.push_back({runtimeObjectId,
                                                      script.effectInstanceId,
                                                      script.boundProperty,
                                                      value});
                        }
                    }
                }
            }
        }

        if (script.effectInstanceId >= 0 && script.boundProperty == "visible" &&
            script.propertyPath.find("effects[") != std::string::npos) {
            const auto objectIt = objectsById.find(script.objId);
            if (objectIt != objectsById.end()) {
                for (ScenePass& pass : objectIt->second->effectPasses) {
                    if (pass.effectInstanceId.value_or(-1) != script.effectInstanceId) continue;
                    if (!pass.effectVisible || !pass.effectVisible->value) continue;
                    plan.effectVisibility.push_back({runtimeObjectId,
                                                     script.effectInstanceId,
                                                     pass.effectVisible->value.get()});
                }
            }
        }

        if (script.propertyPath.find("instanceoverride") != std::string::npos) {
            const auto particleIt = particlesById.find(script.objId);
            const auto field = particleField(script.boundProperty);
            if (particleIt != particlesById.end() && field) {
                plan.particleInstances.push_back({runtimeObjectId,
                                                  script.boundProperty,
                                                  particleIt->second,
                                                  *field});
            }
        }

        if (script.animationLayerIndex >= 0) {
            const auto objectIt = objectsById.find(script.objId);
            const auto field = puppetLayerField(script.boundProperty);
            if (objectIt != objectsById.end() && field &&
                script.animationLayerIndex <
                    static_cast<int>(objectIt->second->puppetAnimationLayers.size())) {
                plan.puppetLayers.push_back({
                    .runtimeObjectId = runtimeObjectId,
                    .bindingInstanceId = script.bindingInstanceId,
                    .propertyName = script.boundProperty,
                    .object = objectIt->second,
                    .layerIndex = static_cast<size_t>(script.animationLayerIndex),
                    .field = *field,
                });
            }
        }
    }

    plan.valid = true;
    return plan;
}

} // namespace SceneRuntime
