#include "ParticleInstanceScriptBindings.h"

#include "SceneRuntime.h"
#include "SceneScriptPreparedBindings.h"
#include "Script/WEScriptRuntime.h"

#include <cmath>
#include <optional>

namespace SceneRuntime {
namespace {

bool scriptValueToFiniteFloat(const ScriptValue& sv, float& out) {
    double value = 0.0;
    if (sv.kind == ScriptValue::Kind::Bool) {
        value = sv.boolean ? 1.0 : 0.0;
    } else if (sv.kind == ScriptValue::Kind::Vec3) {
        value = sv.vec.x;
    } else if (sv.kind == ScriptValue::Kind::Number) {
        value = sv.number;
    } else {
        return false;
    }
    if (!std::isfinite(value)) return false;
    out = static_cast<float>(value);
    return true;
}

bool scriptValueToFiniteVec3(const ScriptValue& sv, glm::vec3& out) {
    if (sv.kind != ScriptValue::Kind::Vec3) return false;
    if (!std::isfinite(sv.vec.x) ||
        !std::isfinite(sv.vec.y) ||
        !std::isfinite(sv.vec.z)) {
        return false;
    }
    out = glm::vec3(sv.vec.x, sv.vec.y, sv.vec.z);
    return true;
}

std::optional<ScriptValue> particleInstanceScriptValue(const SceneParticleObject& pobj,
                                                       const std::string& field) {
    ScriptValue sv;
    sv.kind = ScriptValue::Kind::Number;
    if (field == "count") sv.number = pobj.instanceCount;
    else if (field == "rate") sv.number = pobj.instanceRate;
    else if (field == "lifetime") sv.number = pobj.instanceLifetime;
    else if (field == "alpha") sv.number = pobj.instanceAlpha;
    else if (field == "size") sv.number = pobj.instanceSize;
    else if (field == "speed") sv.number = pobj.instanceSpeed;
    else if (field == "brightness") sv.number = pobj.instanceBrightness;
    else if (field == "colorn") {
        sv.kind = ScriptValue::Kind::Vec3;
        sv.vec = {pobj.instanceColorN.x, pobj.instanceColorN.y, pobj.instanceColorN.z};
    } else {
        return std::nullopt;
    }
    return sv;
}

ScriptValue particleInstanceScriptValue(const SceneParticleObject& pobj,
                                        PreparedParticleInstanceField field) {
    ScriptValue sv;
    sv.kind = ScriptValue::Kind::Number;
    switch (field) {
        case PreparedParticleInstanceField::Count: sv.number = pobj.instanceCount; break;
        case PreparedParticleInstanceField::Rate: sv.number = pobj.instanceRate; break;
        case PreparedParticleInstanceField::Lifetime: sv.number = pobj.instanceLifetime; break;
        case PreparedParticleInstanceField::Alpha: sv.number = pobj.instanceAlpha; break;
        case PreparedParticleInstanceField::Size: sv.number = pobj.instanceSize; break;
        case PreparedParticleInstanceField::Speed: sv.number = pobj.instanceSpeed; break;
        case PreparedParticleInstanceField::Brightness: sv.number = pobj.instanceBrightness; break;
        case PreparedParticleInstanceField::ColorN:
            sv.kind = ScriptValue::Kind::Vec3;
            sv.vec = {pobj.instanceColorN.x, pobj.instanceColorN.y, pobj.instanceColorN.z};
            break;
    }
    return sv;
}

bool applyParticleInstanceScriptValue(SceneParticleObject& pobj,
                                      const std::string& field,
                                      const ScriptValue& sv) {
    if (field == "colorn") {
        glm::vec3 color(1.0f);
        if (!scriptValueToFiniteVec3(sv, color)) return false;
        if (color.x > 1.0f || color.y > 1.0f || color.z > 1.0f) color /= 255.0f;
        pobj.instanceColorN = color;
        pobj.hasInstanceColorNOverride = true;
        pobj.instanceColorNInherited = false;
        return true;
    }

    float value = 0.0f;
    if (!scriptValueToFiniteFloat(sv, value)) return false;
    if (field == "count") {
        pobj.instanceCount = value;
        pobj.hasInstanceCountOverride = true;
    } else if (field == "rate") {
        pobj.instanceRate = value;
        pobj.hasInstanceRateOverride = true;
    } else if (field == "lifetime") {
        pobj.instanceLifetime = value;
    } else if (field == "alpha") {
        pobj.instanceAlpha = value;
    } else if (field == "size") {
        pobj.instanceSize = value;
    } else if (field == "speed") {
        pobj.instanceSpeed = value;
    } else if (field == "brightness") {
        pobj.instanceBrightness = value;
    } else {
        return false;
    }
    return true;
}

bool applyParticleInstanceScriptValue(SceneParticleObject& pobj,
                                      PreparedParticleInstanceField field,
                                      const ScriptValue& sv) {
    if (field == PreparedParticleInstanceField::ColorN) {
        glm::vec3 color(1.0f);
        if (!scriptValueToFiniteVec3(sv, color)) return false;
        if (color.x > 1.0f || color.y > 1.0f || color.z > 1.0f) color /= 255.0f;
        pobj.instanceColorN = color;
        pobj.hasInstanceColorNOverride = true;
        pobj.instanceColorNInherited = false;
        return true;
    }

    float value = 0.0f;
    if (!scriptValueToFiniteFloat(sv, value)) return false;
    switch (field) {
        case PreparedParticleInstanceField::Count:
            pobj.instanceCount = value;
            pobj.hasInstanceCountOverride = true;
            break;
        case PreparedParticleInstanceField::Rate:
            pobj.instanceRate = value;
            pobj.hasInstanceRateOverride = true;
            break;
        case PreparedParticleInstanceField::Lifetime: pobj.instanceLifetime = value; break;
        case PreparedParticleInstanceField::Alpha: pobj.instanceAlpha = value; break;
        case PreparedParticleInstanceField::Size: pobj.instanceSize = value; break;
        case PreparedParticleInstanceField::Speed: pobj.instanceSpeed = value; break;
        case PreparedParticleInstanceField::Brightness: pobj.instanceBrightness = value; break;
        case PreparedParticleInstanceField::ColorN: return false;
    }
    return true;
}

template <typename F>
void forEachParticleInstanceScript(SceneRuntime& scene, F&& fn) {
    for (const auto& cs : scene.capturedScripts) {
        if (cs.propertyPath.find("instanceoverride") == std::string::npos) continue;
        auto rit = scene.jsRuntimeObjId.find(cs.objId);
        if (rit == scene.jsRuntimeObjId.end()) continue;
        for (auto& pobj : scene.particles) {
            if (pobj.id != cs.objId) continue;
            auto currentValue = particleInstanceScriptValue(pobj, cs.boundProperty);
            if (!currentValue) break;
            fn(rit->second, cs.boundProperty, pobj, *currentValue);
            break;
        }
    }
}

} // namespace

void pushParticleInstanceScriptValues(SceneRuntime& scene, WEScriptRuntime& runtime) {
    if (scriptPreparedBindingsEnabled()) {
        const PreparedScriptBindingPlan& plan = preparedScriptBindingPlan(scene);
        for (const PreparedScriptParticleBinding& binding : plan.particleInstances) {
            if (!binding.object) continue;
            runtime.setBoundValue(binding.runtimeObjectId,
                                  binding.propertyName,
                                  particleInstanceScriptValue(*binding.object, binding.field));
        }
        return;
    }
    forEachParticleInstanceScript(scene, [&](int rObj,
                                             const std::string& name,
                                             SceneParticleObject&,
                                             const ScriptValue& value) {
        runtime.setBoundValue(rObj, name, value);
    });
}

void pullParticleInstanceScriptValues(SceneRuntime& scene, const WEScriptRuntime& runtime) {
    if (scriptPreparedBindingsEnabled()) {
        const PreparedScriptBindingPlan& plan = preparedScriptBindingPlan(scene);
        for (const PreparedScriptParticleBinding& binding : plan.particleInstances) {
            if (!binding.object) continue;
            ScriptValue returned;
            if (runtime.getReturnValue(binding.runtimeObjectId,
                                       binding.propertyName,
                                       &returned)) {
                applyParticleInstanceScriptValue(*binding.object, binding.field, returned);
            }
        }
        return;
    }
    forEachParticleInstanceScript(scene, [&](int rObj,
                                             const std::string& name,
                                             SceneParticleObject& pobj,
                                             const ScriptValue&) {
        ScriptValue returned;
        if (runtime.getReturnValue(rObj, name, &returned)) {
            applyParticleInstanceScriptValue(pobj, name, returned);
        }
    });
}

} // namespace SceneRuntime
