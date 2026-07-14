#include "SceneScriptLayerBindings.h"

#include "SceneAngleUnits.h"
#include "SceneRuntime.h"
#include "RuntimeEnvOptions.h"
#include "Script/WEScriptRuntime.h"
#include "UserSettingAccessors.h"

#include "WallpaperEngine/Data/Model/DynamicValue.h"
#include "WallpaperEngine/Logging/Log.h"

#include <glm/glm.hpp>
#include <nlohmann/json.hpp>

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace SceneRuntime {
namespace {

using WEDynamicValue = WallpaperEngine::Data::Model::DynamicValue;

bool preparedReadbackEnabled() {
    static const bool enabled = envFlag("SCENE_JS_PREPARED_READBACK", true);
    return enabled;
}

struct OriginSeedOverride {
    std::optional<double> x;
    std::optional<double> y;
    std::optional<double> z;
};

void scriptValueToDynamic(WEDynamicValue& d, const ScriptValue& sv) {
    const bool isVec = sv.kind == ScriptValue::Kind::Vec3;
    switch (d.getType()) {
        case WEDynamicValue::Float:
        case WEDynamicValue::Int:
            d.update(static_cast<float>(isVec ? sv.vec.x : sv.number));
            break;
        case WEDynamicValue::Boolean:
            d.update(sv.kind == ScriptValue::Kind::Bool ? sv.boolean :
                     (isVec ? sv.vec.x != 0.0 : sv.number != 0.0));
            break;
        case WEDynamicValue::Vec2:
            d.update(glm::vec2(sv.vec.x, sv.vec.y));
            break;
        case WEDynamicValue::Vec3:
            d.update(glm::vec3(sv.vec.x, sv.vec.y, sv.vec.z));
            break;
        default:
            break;
    }
}

bool scriptValueFiniteForDynamic(const WEDynamicValue& d, const ScriptValue& sv) {
    auto finite1 = [](double v) { return std::isfinite(v); };
    switch (d.getType()) {
        case WEDynamicValue::Float:
        case WEDynamicValue::Int:
            if (sv.kind == ScriptValue::Kind::Bool) return true;
            return sv.kind == ScriptValue::Kind::Vec3 ? finite1(sv.vec.x) : finite1(sv.number);
        case WEDynamicValue::Boolean:
            if (sv.kind == ScriptValue::Kind::Bool) return true;
            return sv.kind == ScriptValue::Kind::Vec3 ? finite1(sv.vec.x) : finite1(sv.number);
        case WEDynamicValue::Vec2:
            return sv.kind == ScriptValue::Kind::Vec3 && finite1(sv.vec.x) && finite1(sv.vec.y);
        case WEDynamicValue::Vec3:
            return sv.kind == ScriptValue::Kind::Vec3 &&
                   finite1(sv.vec.x) && finite1(sv.vec.y) && finite1(sv.vec.z);
        default:
            return false;
    }
}

bool applyReturnedDynamic(WEDynamicValue& d, const ScriptValue& sv) {
    if (!scriptValueFiniteForDynamic(d, sv)) return false;
    scriptValueToDynamic(d, sv);
    return true;
}

double normalizeReturnedAlpha(double v) {
    if (!std::isfinite(v)) return v;
    return (v > 1.0 && v <= 100.0) ? (v / 100.0) : v;
}

bool applyReturnedAlphaDynamic(WEDynamicValue& d, const ScriptValue& sv) {
    if (!scriptValueFiniteForDynamic(d, sv)) return false;
    ScriptValue normalized = sv;
    if (sv.kind == ScriptValue::Kind::Bool) {
        normalized.kind = ScriptValue::Kind::Number;
        normalized.number = sv.boolean ? 1.0 : 0.0;
    } else if (sv.kind == ScriptValue::Kind::Vec3) {
        normalized.vec.x = normalizeReturnedAlpha(sv.vec.x);
    } else {
        normalized.number = normalizeReturnedAlpha(sv.number);
    }
    scriptValueToDynamic(d, normalized);
    return true;
}

bool scriptValueToFiniteVec3(const ScriptValue& sv, glm::vec3& out) {
    if (sv.kind != ScriptValue::Kind::Vec3) return false;
    if (!std::isfinite(sv.vec.x) || !std::isfinite(sv.vec.y) || !std::isfinite(sv.vec.z))
        return false;
    out = glm::vec3(sv.vec.x, sv.vec.y, sv.vec.z);
    return true;
}

bool finite1(double v) {
    return std::isfinite(v);
}

bool finite3(const ScriptVec3& v) {
    return finite1(v.x) && finite1(v.y) && finite1(v.z);
}

glm::vec3 sceneAnglesToScriptDegrees(const glm::vec3& angles) {
    constexpr double kRadToDeg = 57.2957795130823208768;
    const glm::vec3 radians = sceneAnglesRadians(angles);
    return glm::vec3(radians.x * kRadToDeg,
                     radians.y * kRadToDeg,
                     radians.z * kRadToDeg);
}

glm::vec3 scriptDegreesToSceneAngles(const glm::vec3& angles) {
    constexpr double kDegToRad = 0.0174532925199432957692;
    return glm::vec3(angles.x * kDegToRad,
                     angles.y * kDegToRad,
                     angles.z * kDegToRad);
}

glm::vec3 scriptDegreesToSceneAngles(const ScriptVec3& angles) {
    return scriptDegreesToSceneAngles(glm::vec3(angles.x, angles.y, angles.z));
}

ScriptValue scriptAngleValueToSceneValue(const ScriptValue& sv) {
    if (sv.kind != ScriptValue::Kind::Vec3) return sv;
    ScriptValue out = sv;
    const glm::vec3 sceneAngles = scriptDegreesToSceneAngles(sv.vec);
    out.vec = ScriptVec3(sceneAngles.x, sceneAngles.y, sceneAngles.z);
    return out;
}

nlohmann::json parseJsonObjectOrEmpty(const std::string& text) {
    if (text.empty()) return nlohmann::json::object();
    try {
        nlohmann::json parsed = nlohmann::json::parse(text);
        return parsed.is_object() ? parsed : nlohmann::json::object();
    } catch (...) {
        return nlohmann::json::object();
    }
}

std::optional<double> jsonNumberLike(const nlohmann::json& value) {
    if (value.is_number()) {
        const double v = value.get<double>();
        return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
    }
    if (value.is_boolean()) {
        return value.get<bool>() ? 1.0 : 0.0;
    }
    if (value.is_string()) {
        const std::string s = value.get<std::string>();
        const char* begin = s.c_str();
        char* end = nullptr;
        const double v = std::strtod(begin, &end);
        if (end == begin || !std::isfinite(v)) return std::nullopt;
        while (end && *end && std::isspace(static_cast<unsigned char>(*end))) ++end;
        return (end && *end == '\0') ? std::optional<double>(v) : std::nullopt;
    }
    return std::nullopt;
}

std::optional<double> resolveScriptNumberSpec(const nlohmann::json& spec,
                                              const nlohmann::json& userProps) {
    if (!spec.is_object() || spec.is_array()) return jsonNumberLike(spec);
    if (const auto userIt = spec.find("user");
        userIt != spec.end() && userIt->is_string() && userProps.is_object()) {
        if (const auto propIt = userProps.find(userIt->get<std::string>());
            propIt != userProps.end()) {
            if (auto resolved = resolveScriptNumberSpec(*propIt, userProps)) return resolved;
        }
    }
    if (const auto valueIt = spec.find("value"); valueIt != spec.end()) {
        return resolveScriptNumberSpec(*valueIt, userProps);
    }
    if (const auto optionsIt = spec.find("options");
        optionsIt != spec.end() && optionsIt->is_array() && !optionsIt->empty()) {
        const auto& first = optionsIt->front();
        if (first.is_object()) {
            if (const auto optValueIt = first.find("value"); optValueIt != first.end())
                return resolveScriptNumberSpec(*optValueIt, userProps);
        }
        return resolveScriptNumberSpec(first, userProps);
    }
    return jsonNumberLike(spec);
}

std::unordered_map<int, OriginSeedOverride> buildInitialOriginSeedOverrides(const SceneRuntime& scene) {
    std::unordered_map<int, OriginSeedOverride> overrides;
    const nlohmann::json userProps = parseJsonObjectOrEmpty(scene.userPropertiesJson);
    const bool debug = std::getenv("SCENE_JS_INITIAL_SEED_DEBUG") != nullptr;
    for (const auto& cs : scene.capturedScripts) {
        if (cs.boundProperty != "origin") continue;
        const nlohmann::json props = parseJsonObjectOrEmpty(cs.scriptPropertiesJson);
        if (!props.is_object()) continue;

        OriginSeedOverride ov;
        ov.x = resolveScriptNumberSpec(props.value("aX", nlohmann::json()), userProps);
        ov.y = resolveScriptNumberSpec(props.value("aY", nlohmann::json()), userProps);
        ov.z = resolveScriptNumberSpec(props.value("aZ", nlohmann::json()), userProps);
        if (!ov.x && !ov.y && !ov.z) continue;
        overrides[cs.objId] = ov;
        if (debug) {
            sLog.out("[JsInitialSeed] obj='", cs.objectName, "' id=", cs.objId,
                     " originOverride=(",
                     ov.x ? std::to_string(*ov.x) : std::string("-"),
                     ",", ov.y ? std::to_string(*ov.y) : std::string("-"),
                     ",", ov.z ? std::to_string(*ov.z) : std::string("-"), ")");
        }
    }
    return overrides;
}

ScriptVec3 seededOriginVec3(const std::unordered_map<int, OriginSeedOverride>& overrides,
                            int objId,
                            glm::vec3 origin) {
    if (auto it = overrides.find(objId); it != overrides.end()) {
        if (it->second.x) origin.x = static_cast<float>(*it->second.x);
        if (it->second.y) origin.y = static_cast<float>(*it->second.y);
        if (it->second.z) origin.z = static_cast<float>(*it->second.z);
    }
    return ScriptVec3{origin.x, origin.y, origin.z};
}

std::string scriptValueDebugString(const ScriptValue& sv) {
    std::ostringstream os;
    switch (sv.kind) {
        case ScriptValue::Kind::Bool:
            os << (sv.boolean ? "true" : "false");
            break;
        case ScriptValue::Kind::Number:
            os << sv.number;
            break;
        case ScriptValue::Kind::String:
            os << sv.str;
            break;
        case ScriptValue::Kind::Vec3:
            os << sv.vec.x << "," << sv.vec.y << "," << sv.vec.z;
            break;
    }
    return os.str();
}

std::string scriptValueToTextString(const ScriptValue& sv) {
    return scriptValueDebugString(sv);
}

void dumpReturnedScriptValue(int objId,
                             const std::string& objName,
                             const char* prop,
                             const ScriptValue& sv,
                             bool applied,
                             float timeSeconds) {
    static const std::string kReturnDumpFilter = []() {
        const char* s = std::getenv("SCENE_JS_RETURN_DUMP");
        return std::string(s ? s : "");
    }();
    if (kReturnDumpFilter.empty()) return;
    if (kReturnDumpFilter != "1" && kReturnDumpFilter != "*" &&
        kReturnDumpFilter != std::to_string(objId) &&
        objName.find(kReturnDumpFilter) == std::string::npos)
        return;

    const char* kind = "number";
    switch (sv.kind) {
        case ScriptValue::Kind::Bool:
            kind = "bool";
            break;
        case ScriptValue::Kind::Number:
            kind = "number";
            break;
        case ScriptValue::Kind::String:
            kind = "string";
            break;
        case ScriptValue::Kind::Vec3:
            kind = "vec3";
            break;
    }
    sLog.out("[JsReturn] t=", timeSeconds, " obj='", objName, "' id=", objId,
             " prop=", prop, " kind=", kind, " value=", scriptValueDebugString(sv),
             " applied=", applied ? 1 : 0);
}

void dumpReturnedScriptValue(const SceneObject& obj,
                             const char* prop,
                             const ScriptValue& sv,
                             bool applied,
                             float timeSeconds) {
    dumpReturnedScriptValue(obj.id, obj.name, prop, sv, applied, timeSeconds);
}

void dumpReturnedScriptValue(const SceneModelObject& obj,
                             const char* prop,
                             const ScriptValue& sv,
                             bool applied,
                             float timeSeconds) {
    dumpReturnedScriptValue(obj.id, obj.name, prop, sv, applied, timeSeconds);
}

void applyObjectReadback(SceneRuntime& scene,
                         SceneObject& obj,
                         uint32_t readbackAllow,
                         bool dumpReadback,
                         float timeSeconds) {
    auto it = scene.jsRuntimeObjId.find(obj.id);
    if (it == scene.jsRuntimeObjId.end()) return;
    const ScriptObjectState& s = scene.scriptRuntime->objectState(it->second);
    const uint32_t hostWriteMask = scriptHostWriteMaskForReadback(s);
    const uint32_t returnMask = scene.scriptRuntime->objectReturnMask(it->second);
    constexpr uint32_t kObjectReadbackFields =
        ScriptObjectState::kVisible | ScriptObjectState::kAlpha |
        ScriptObjectState::kBrightness | ScriptObjectState::kOrigin |
        ScriptObjectState::kScale | ScriptObjectState::kAngles |
        ScriptObjectState::kParallax;
    if (!dumpReadback &&
        !((hostWriteMask | returnMask) & readbackAllow & kObjectReadbackFields)) {
        return;
    }
    if (dumpReadback && ((hostWriteMask & (ScriptObjectState::kOrigin | ScriptObjectState::kScale |
                                         ScriptObjectState::kAngles |
                                         ScriptObjectState::kAlpha | ScriptObjectState::kBrightness |
                                         ScriptObjectState::kVisible |
                                         ScriptObjectState::kParallax)) ||
                         s.animTouched)) {
        sLog.out("[JsReadback] t=", timeSeconds, " obj='", obj.name, "' id=", obj.id,
                 " mask=", (int)hostWriteMask, " everMask=", (int)s.writeMask,
                 " scale=(", s.scale.x, ",", s.scale.y, ")",
                 " origin=(", s.origin.x, ",", s.origin.y, ")",
                 " angles=(", s.angles.x, ",", s.angles.y, ",", s.angles.z, ")",
                 " vis=", (int)s.visible, " alpha=", s.alpha, " brightness=", s.brightness,
                 " pdepth=(", s.parallaxDepth.x, ",", s.parallaxDepth.y, ")",
                 " animTouched=", (int)s.animTouched, " animFrame=", s.animFrame, " animFC=", s.animFrameCount);
    }

    ScriptValue returnedValue;
    if ((returnMask & readbackAllow & ScriptObjectState::kVisible) && obj.visible && obj.visible->value &&
        scene.scriptRuntime->getReturnValue(it->second, "visible", &returnedValue)) {
        const bool applied = applyReturnedDynamic(*obj.visible->value, returnedValue);
        dumpReturnedScriptValue(obj, "visible", returnedValue, applied, timeSeconds);
    }
    if ((returnMask & readbackAllow & ScriptObjectState::kAlpha) && obj.alpha && obj.alpha->value &&
        scene.scriptRuntime->getReturnValue(it->second, "alpha", &returnedValue)) {
        const bool applied = applyReturnedAlphaDynamic(*obj.alpha->value, returnedValue);
        dumpReturnedScriptValue(obj, "alpha", returnedValue, applied, timeSeconds);
    }
    if ((returnMask & readbackAllow & ScriptObjectState::kBrightness) && obj.brightness && obj.brightness->value &&
        scene.scriptRuntime->getReturnValue(it->second, "brightness", &returnedValue)) {
        const bool applied = applyReturnedDynamic(*obj.brightness->value, returnedValue);
        dumpReturnedScriptValue(obj, "brightness", returnedValue, applied, timeSeconds);
    }
    if ((returnMask & readbackAllow & ScriptObjectState::kOrigin) && obj.origin && obj.origin->value &&
        scene.scriptRuntime->getReturnValue(it->second, "origin", &returnedValue)) {
        const bool applied = applyReturnedDynamic(*obj.origin->value, returnedValue);
        dumpReturnedScriptValue(obj, "origin", returnedValue, applied, timeSeconds);
    }
    if ((returnMask & readbackAllow & ScriptObjectState::kScale) && obj.scale && obj.scale->value &&
        scene.scriptRuntime->getReturnValue(it->second, "scale", &returnedValue)) {
        const bool applied = applyReturnedDynamic(*obj.scale->value, returnedValue);
        dumpReturnedScriptValue(obj, "scale", returnedValue, applied, timeSeconds);
    }
    if ((returnMask & readbackAllow & ScriptObjectState::kAngles) && obj.angles && obj.angles->value &&
        scene.scriptRuntime->getReturnValue(it->second, "angles", &returnedValue)) {
        const ScriptValue sceneAngleValue = scriptAngleValueToSceneValue(returnedValue);
        const bool applied = applyReturnedDynamic(*obj.angles->value, sceneAngleValue);
        dumpReturnedScriptValue(obj, "angles", sceneAngleValue, applied, timeSeconds);
    }
    if ((returnMask & readbackAllow & ScriptObjectState::kParallax) &&
        scene.scriptRuntime->getReturnValue(it->second, "parallaxDepth", &returnedValue)) {
        glm::vec3 returnedParallax(0.0f);
        if (scriptValueToFiniteVec3(returnedValue, returnedParallax))
            obj.parallaxDepth = glm::vec2(returnedParallax.x, returnedParallax.y);
    }

    if ((readbackAllow & ScriptObjectState::kVisible) &&
        (hostWriteMask & ScriptObjectState::kVisible) && obj.visible && obj.visible->value)
        obj.visible->value->update(s.visible);
    if ((readbackAllow & ScriptObjectState::kAlpha) &&
        (hostWriteMask & ScriptObjectState::kAlpha) && obj.alpha && obj.alpha->value && finite1(s.alpha))
        obj.alpha->value->update(static_cast<float>(normalizeReturnedAlpha(s.alpha)));
    if ((readbackAllow & ScriptObjectState::kBrightness) &&
        (hostWriteMask & ScriptObjectState::kBrightness) && obj.brightness && obj.brightness->value && finite1(s.brightness))
        obj.brightness->value->update(static_cast<float>(std::max(0.0, s.brightness)));
    if ((readbackAllow & ScriptObjectState::kOrigin) &&
        (hostWriteMask & ScriptObjectState::kOrigin) && obj.origin && obj.origin->value && finite3(s.origin))
        obj.origin->value->update(glm::vec3(s.origin.x, s.origin.y, s.origin.z));
    if ((readbackAllow & ScriptObjectState::kScale) &&
        (hostWriteMask & ScriptObjectState::kScale) && obj.scale && obj.scale->value && finite3(s.scale))
        obj.scale->value->update(glm::vec3(s.scale.x, s.scale.y, s.scale.z));
    if ((readbackAllow & ScriptObjectState::kAngles) &&
        (hostWriteMask & ScriptObjectState::kAngles) && obj.angles && obj.angles->value && finite3(s.angles))
        obj.angles->value->update(scriptDegreesToSceneAngles(s.angles));
    if ((readbackAllow & ScriptObjectState::kParallax) &&
        (hostWriteMask & ScriptObjectState::kParallax) && finite3(s.parallaxDepth))
        obj.parallaxDepth = glm::vec2(s.parallaxDepth.x, s.parallaxDepth.y);
}

void applyModelReadback(SceneRuntime& scene,
                        SceneModelObject& model,
                        uint32_t readbackAllow,
                        bool dumpReadback,
                        float timeSeconds) {
    auto it = scene.jsRuntimeObjId.find(model.id);
    if (it == scene.jsRuntimeObjId.end()) return;
    const ScriptObjectState& s = scene.scriptRuntime->objectState(it->second);
    const uint32_t hostWriteMask = scriptHostWriteMaskForReadback(s);
    const uint32_t returnMask = scene.scriptRuntime->objectReturnMask(it->second);
    constexpr uint32_t kModelReadbackFields =
        ScriptObjectState::kVisible | ScriptObjectState::kAlpha |
        ScriptObjectState::kOrigin | ScriptObjectState::kScale |
        ScriptObjectState::kAngles;
    if (!dumpReadback &&
        !((hostWriteMask | returnMask) & readbackAllow & kModelReadbackFields)) {
        return;
    }
    if (dumpReadback && (hostWriteMask & (ScriptObjectState::kOrigin | ScriptObjectState::kScale |
                                        ScriptObjectState::kAngles |
                                        ScriptObjectState::kAlpha | ScriptObjectState::kVisible))) {
        sLog.out("[JsReadbackModel] t=", timeSeconds, " obj='", model.name, "' id=", model.id,
                 " mask=", (int)hostWriteMask, " everMask=", (int)s.writeMask,
                 " scale=(", s.scale.x, ",", s.scale.y, ")",
                 " origin=(", s.origin.x, ",", s.origin.y, ")",
                 " angles=(", s.angles.x, ",", s.angles.y, ",", s.angles.z, ")",
                 " vis=", (int)s.visible, " alpha=", s.alpha);
    }

    ScriptValue returnedValue;
    if ((returnMask & readbackAllow & ScriptObjectState::kVisible) &&
        model.visible && model.visible->value &&
        scene.scriptRuntime->getReturnValue(it->second, "visible", &returnedValue)) {
        const bool applied = applyReturnedDynamic(*model.visible->value, returnedValue);
        dumpReturnedScriptValue(model, "visible", returnedValue, applied, timeSeconds);
    }
    if ((returnMask & readbackAllow & ScriptObjectState::kAlpha) &&
        model.alpha && model.alpha->value &&
        scene.scriptRuntime->getReturnValue(it->second, "alpha", &returnedValue)) {
        const bool applied = applyReturnedAlphaDynamic(*model.alpha->value, returnedValue);
        dumpReturnedScriptValue(model, "alpha", returnedValue, applied, timeSeconds);
    }
    if ((returnMask & readbackAllow & ScriptObjectState::kOrigin) &&
        model.origin && model.origin->value &&
        scene.scriptRuntime->getReturnValue(it->second, "origin", &returnedValue)) {
        const bool applied = applyReturnedDynamic(*model.origin->value, returnedValue);
        dumpReturnedScriptValue(model, "origin", returnedValue, applied, timeSeconds);
    }
    if ((returnMask & readbackAllow & ScriptObjectState::kScale) &&
        model.scale && model.scale->value &&
        scene.scriptRuntime->getReturnValue(it->second, "scale", &returnedValue)) {
        const bool applied = applyReturnedDynamic(*model.scale->value, returnedValue);
        dumpReturnedScriptValue(model, "scale", returnedValue, applied, timeSeconds);
    }
    if ((returnMask & readbackAllow & ScriptObjectState::kAngles) &&
        model.angles && model.angles->value &&
        scene.scriptRuntime->getReturnValue(it->second, "angles", &returnedValue)) {
        const ScriptValue sceneAngleValue = scriptAngleValueToSceneValue(returnedValue);
        const bool applied = applyReturnedDynamic(*model.angles->value, sceneAngleValue);
        dumpReturnedScriptValue(model, "angles", sceneAngleValue, applied, timeSeconds);
    }

    if ((readbackAllow & ScriptObjectState::kVisible) &&
        (hostWriteMask & ScriptObjectState::kVisible) && model.visible && model.visible->value)
        model.visible->value->update(s.visible);
    if ((readbackAllow & ScriptObjectState::kAlpha) &&
        (hostWriteMask & ScriptObjectState::kAlpha) && model.alpha && model.alpha->value && finite1(s.alpha))
        model.alpha->value->update(static_cast<float>(normalizeReturnedAlpha(s.alpha)));
    if ((readbackAllow & ScriptObjectState::kOrigin) &&
        (hostWriteMask & ScriptObjectState::kOrigin) && model.origin && model.origin->value && finite3(s.origin))
        model.origin->value->update(glm::vec3(s.origin.x, s.origin.y, s.origin.z));
    if ((readbackAllow & ScriptObjectState::kScale) &&
        (hostWriteMask & ScriptObjectState::kScale) && model.scale && model.scale->value && finite3(s.scale))
        model.scale->value->update(glm::vec3(s.scale.x, s.scale.y, s.scale.z));
    if ((readbackAllow & ScriptObjectState::kAngles) &&
        (hostWriteMask & ScriptObjectState::kAngles) && model.angles && model.angles->value && finite3(s.angles))
        model.angles->value->update(scriptDegreesToSceneAngles(s.angles));
}

void applyParticleReadback(SceneRuntime& scene,
                           SceneParticleObject& pobj,
                           uint32_t readbackAllow,
                           bool dumpReadback,
                           float timeSeconds) {
    auto it = scene.jsRuntimeObjId.find(pobj.id);
    if (it == scene.jsRuntimeObjId.end()) return;
    const ScriptObjectState& s = scene.scriptRuntime->objectState(it->second);
    const uint32_t hostWriteMask = scriptHostWriteMaskForReadback(s);
    const uint32_t returnMask = scene.scriptRuntime->objectReturnMask(it->second);
    constexpr uint32_t kParticleReadbackFields =
        ScriptObjectState::kVisible | ScriptObjectState::kOrigin |
        ScriptObjectState::kScale | ScriptObjectState::kAngles |
        ScriptObjectState::kParallax | ScriptObjectState::kPlaying;
    if (!dumpReadback &&
        !((hostWriteMask | returnMask) & readbackAllow & kParticleReadbackFields)) {
        return;
    }
    if (dumpReadback && (hostWriteMask & (ScriptObjectState::kOrigin | ScriptObjectState::kScale |
                                        ScriptObjectState::kAngles |
                                        ScriptObjectState::kVisible | ScriptObjectState::kParallax))) {
        sLog.out("[JsReadbackParticle] t=", timeSeconds, " obj='", pobj.name, "' id=", pobj.id,
                 " mask=", (int)hostWriteMask, " everMask=", (int)s.writeMask,
                 " scale=(", s.scale.x, ",", s.scale.y, ")",
                 " origin=(", s.origin.x, ",", s.origin.y, ")",
                 " angles=(", s.angles.x, ",", s.angles.y, ",", s.angles.z, ")",
                 " vis=", (int)s.visible,
                 " pdepth=(", s.parallaxDepth.x, ",", s.parallaxDepth.y, ")");
    }

    ScriptValue returnedValue;
    if ((returnMask & readbackAllow & ScriptObjectState::kVisible) &&
        pobj.visible && pobj.visible->value &&
        scene.scriptRuntime->getReturnValue(it->second, "visible", &returnedValue))
        applyReturnedDynamic(*pobj.visible->value, returnedValue);
    if ((returnMask & readbackAllow & ScriptObjectState::kOrigin) &&
        pobj.origin && pobj.origin->value &&
        scene.scriptRuntime->getReturnValue(it->second, "origin", &returnedValue))
        applyReturnedDynamic(*pobj.origin->value, returnedValue);
    if ((returnMask & readbackAllow & ScriptObjectState::kScale) &&
        pobj.scale && pobj.scale->value &&
        scene.scriptRuntime->getReturnValue(it->second, "scale", &returnedValue))
        applyReturnedDynamic(*pobj.scale->value, returnedValue);
    if ((returnMask & readbackAllow & ScriptObjectState::kAngles) &&
        pobj.angles && pobj.angles->value &&
        scene.scriptRuntime->getReturnValue(it->second, "angles", &returnedValue))
        applyReturnedDynamic(*pobj.angles->value, scriptAngleValueToSceneValue(returnedValue));
    if ((returnMask & readbackAllow & ScriptObjectState::kParallax) &&
        scene.scriptRuntime->getReturnValue(it->second, "parallaxDepth", &returnedValue)) {
        glm::vec3 returnedParallax(0.0f);
        if (scriptValueToFiniteVec3(returnedValue, returnedParallax)) {
            pobj.parallaxDepth = glm::vec2(returnedParallax.x, returnedParallax.y);
            pobj.hasParallaxDepth = true;
        }
    }

    if ((readbackAllow & ScriptObjectState::kVisible) &&
        (hostWriteMask & ScriptObjectState::kVisible) && pobj.visible && pobj.visible->value)
        pobj.visible->value->update(s.visible);
    if ((readbackAllow & ScriptObjectState::kOrigin) &&
        (hostWriteMask & ScriptObjectState::kOrigin) && pobj.origin && pobj.origin->value && finite3(s.origin))
        pobj.origin->value->update(glm::vec3(s.origin.x, s.origin.y, s.origin.z));
    if ((readbackAllow & ScriptObjectState::kScale) &&
        (hostWriteMask & ScriptObjectState::kScale) && pobj.scale && pobj.scale->value && finite3(s.scale))
        pobj.scale->value->update(glm::vec3(s.scale.x, s.scale.y, s.scale.z));
    if ((readbackAllow & ScriptObjectState::kAngles) &&
        (hostWriteMask & ScriptObjectState::kAngles) && pobj.angles && pobj.angles->value && finite3(s.angles))
        pobj.angles->value->update(scriptDegreesToSceneAngles(s.angles));
    if ((readbackAllow & ScriptObjectState::kParallax) &&
        (hostWriteMask & ScriptObjectState::kParallax) && finite3(s.parallaxDepth)) {
        pobj.parallaxDepth = glm::vec2(s.parallaxDepth.x, s.parallaxDepth.y);
        pobj.hasParallaxDepth = true;
    }
    if ((readbackAllow & ScriptObjectState::kPlaying) &&
        (hostWriteMask & ScriptObjectState::kPlaying)) {
        pobj.playing = s.playing;
    }
}

void applyNodeReadback(SceneRuntime& scene,
                       int nodeId,
                       SceneRuntime::NodeTransform& node,
                       uint32_t readbackAllow,
                       bool dumpReadback,
                       float timeSeconds) {
    auto it = scene.jsRuntimeObjId.find(nodeId);
    if (it == scene.jsRuntimeObjId.end()) return;
    const ScriptObjectState& s = scene.scriptRuntime->objectState(it->second);
    const uint32_t hostWriteMask = scriptHostWriteMaskForReadback(s);
    const uint32_t returnMask = scene.scriptRuntime->objectReturnMask(it->second);
    constexpr uint32_t kNodeReadbackFields =
        ScriptObjectState::kVisible | ScriptObjectState::kOrigin |
        ScriptObjectState::kScale | ScriptObjectState::kAngles |
        ScriptObjectState::kParallax;
    if (!dumpReadback &&
        !((hostWriteMask | returnMask) & readbackAllow & kNodeReadbackFields)) {
        return;
    }
    if (dumpReadback && ((hostWriteMask & (ScriptObjectState::kOrigin | ScriptObjectState::kScale |
                                         ScriptObjectState::kAngles |
                                         ScriptObjectState::kVisible | ScriptObjectState::kParallax)) ||
                         s.animTouched)) {
        sLog.out("[JsReadbackNode] t=", timeSeconds, " obj='", s.name, "' id=", nodeId,
                 " mask=", (int)hostWriteMask, " everMask=", (int)s.writeMask,
                 " scale=(", s.scale.x, ",", s.scale.y, ")",
                 " origin=(", s.origin.x, ",", s.origin.y, ")",
                 " angles=(", s.angles.x, ",", s.angles.y, ",", s.angles.z, ")",
                 " vis=", (int)s.visible,
                 " pdepth=(", s.parallaxDepth.x, ",", s.parallaxDepth.y, ")",
                 " animTouched=", (int)s.animTouched, " animFrame=", s.animFrame, " animFC=", s.animFrameCount);
    }

    ScriptValue returnedValue;
    if ((returnMask & readbackAllow & ScriptObjectState::kVisible) &&
        node.visible && node.visible->value &&
        scene.scriptRuntime->getReturnValue(it->second, "visible", &returnedValue))
        applyReturnedDynamic(*node.visible->value, returnedValue);
    if ((returnMask & readbackAllow & ScriptObjectState::kOrigin) &&
        scene.scriptRuntime->getReturnValue(it->second, "origin", &returnedValue)) {
        glm::vec3 returnedOrigin(0.0f);
        if (scriptValueToFiniteVec3(returnedValue, returnedOrigin)) node.origin = returnedOrigin;
    }
    if ((returnMask & readbackAllow & ScriptObjectState::kScale) &&
        scene.scriptRuntime->getReturnValue(it->second, "scale", &returnedValue)) {
        glm::vec3 returnedScale(1.0f);
        if (scriptValueToFiniteVec3(returnedValue, returnedScale)) node.scale = returnedScale;
    }
    if ((returnMask & readbackAllow & ScriptObjectState::kAngles) &&
        scene.scriptRuntime->getReturnValue(it->second, "angles", &returnedValue)) {
        glm::vec3 returnedAngles(0.0f);
        if (scriptValueToFiniteVec3(returnedValue, returnedAngles))
            node.anglesDeg = scriptDegreesToSceneAngles(returnedAngles);
    }
    if ((returnMask & readbackAllow & ScriptObjectState::kParallax) &&
        scene.scriptRuntime->getReturnValue(it->second, "parallaxDepth", &returnedValue)) {
        glm::vec3 returnedParallax(0.0f);
        if (scriptValueToFiniteVec3(returnedValue, returnedParallax)) {
            node.parallaxDepth = glm::vec2(returnedParallax.x, returnedParallax.y);
            node.hasParallaxDepth = true;
        }
    }

    if ((readbackAllow & ScriptObjectState::kVisible) &&
        (hostWriteMask & ScriptObjectState::kVisible) && node.visible && node.visible->value)
        node.visible->value->update(s.visible);
    if ((readbackAllow & ScriptObjectState::kOrigin) &&
        (hostWriteMask & ScriptObjectState::kOrigin) && finite3(s.origin))
        node.origin = glm::vec3(s.origin.x, s.origin.y, s.origin.z);
    if ((readbackAllow & ScriptObjectState::kScale) &&
        (hostWriteMask & ScriptObjectState::kScale) && finite3(s.scale))
        node.scale = glm::vec3(s.scale.x, s.scale.y, s.scale.z);
    if ((readbackAllow & ScriptObjectState::kAngles) &&
        (hostWriteMask & ScriptObjectState::kAngles) && finite3(s.angles))
        node.anglesDeg = scriptDegreesToSceneAngles(s.angles);
    if ((readbackAllow & ScriptObjectState::kParallax) &&
        (hostWriteMask & ScriptObjectState::kParallax) && finite3(s.parallaxDepth)) {
        node.parallaxDepth = glm::vec2(s.parallaxDepth.x, s.parallaxDepth.y);
        node.hasParallaxDepth = true;
    }
}

} // namespace

uint32_t scriptHostWriteMaskForReadback(const ScriptObjectState& state) {
    static const bool kTypedDirtyReadback =
        envFlag("SCENE_JS_TYPED_DIRTY_READBACK", true);
    return kTypedDirtyReadback ? state.frameWriteMask : state.writeMask;
}

uint32_t scriptReadbackMaskFromEnv() {
    static const uint32_t readbackAllow = [] {
        const char* s = std::getenv("SCENE_JS_READBACK");
        if (!s || !*s) return ~0u;
        std::string v(s);
        uint32_t m = 0;
        if (v.find("origin") != std::string::npos) m |= ScriptObjectState::kOrigin;
        if (v.find("scale") != std::string::npos) m |= ScriptObjectState::kScale;
        if (v.find("angles") != std::string::npos) m |= ScriptObjectState::kAngles;
        if (v.find("visible") != std::string::npos) m |= ScriptObjectState::kVisible;
        if (v.find("alpha") != std::string::npos) m |= ScriptObjectState::kAlpha;
        if (v.find("brightness") != std::string::npos) m |= ScriptObjectState::kBrightness;
        if (v.find("parallax") != std::string::npos) m |= ScriptObjectState::kParallax;
        if (v.find("playing") != std::string::npos || v.find("playback") != std::string::npos)
            m |= ScriptObjectState::kPlaying;
        return m;
    }();
    return readbackAllow;
}

bool scriptReadbackDumpEnabled() {
    return envFlag("SCENE_JS_READBACK_DUMP", false);
}

void seedScriptLayerState(SceneRuntime& scene, WEScriptRuntime& rt, ScriptLayerSeedPhase phase) {
    const std::unordered_map<int, OriginSeedOverride> initialOriginOverrides =
        (phase == ScriptLayerSeedPhase::Initial)
            ? buildInitialOriginSeedOverrides(scene)
            : std::unordered_map<int, OriginSeedOverride>{};
    const bool preparedReadback = preparedReadbackEnabled();
    std::unordered_set<int> concreteIdsFallback;
    const std::unordered_set<int>* concreteIds = &scene.jsConcreteObjectIds;
    if (!preparedReadback) {
        concreteIdsFallback.reserve(scene.objects.size() + scene.models.size() + scene.particles.size());
        for (const auto& obj : scene.objects) concreteIdsFallback.insert(obj.id);
        for (const auto& model : scene.models) concreteIdsFallback.insert(model.id);
        for (const auto& pobj : scene.particles) concreteIdsFallback.insert(pobj.id);
        concreteIds = &concreteIdsFallback;
    }

    for (auto& obj : scene.objects) {
        auto it = scene.jsRuntimeObjId.find(obj.id);
        if (it == scene.jsRuntimeObjId.end()) continue;
        ScriptVec3 o{0, 0, 0}, sc{1, 1, 1}, angles{0, 0, 0};
        double al = 1.0;
        bool vis = true;
        if (obj.origin && obj.origin->value) {
            glm::vec3 v = obj.origin->value->getVec3();
            o = seededOriginVec3(initialOriginOverrides, obj.id, v);
        }
        if (obj.scale && obj.scale->value) {
            glm::vec3 v = obj.scale->value->getVec3();
            sc = {v.x, v.y, v.z};
        }
        if (obj.angles && obj.angles->value) {
            glm::vec3 v = obj.angles->value->getVec3();
            v = sceneAnglesToScriptDegrees(v);
            angles = {v.x, v.y, v.z};
        }
        const ScriptVec3 sz{obj.size.x, obj.size.y, 0.0};
        if (obj.alpha && obj.alpha->value) al = obj.alpha->value->getFloat();
        if (obj.visible && obj.visible->value) vis = obj.visible->value->getBool();
        const ScriptVec3 pd{obj.parallaxDepth.x, obj.parallaxDepth.y, 0.0};
        const double brightness = floatFromSetting(obj.brightness).value_or(1.0f);
        rt.seedObjectState(it->second, o, sc, angles, sz, al, vis, pd, brightness);
    }

    for (auto& model : scene.models) {
        auto it = scene.jsRuntimeObjId.find(model.id);
        if (it == scene.jsRuntimeObjId.end()) continue;
        const glm::vec3 ov = vec3FromSetting(model.origin).value_or(glm::vec3(0.0f));
        const glm::vec3 sv = vec3FromSetting(model.scale).value_or(glm::vec3(1.0f));
        const glm::vec3 av = vec3FromSetting(model.angles).value_or(glm::vec3(0.0f));
        const ScriptVec3 o = seededOriginVec3(initialOriginOverrides, model.id, ov);
        const ScriptVec3 sc{sv.x, sv.y, sv.z};
        const glm::vec3 scriptAngles = sceneAnglesToScriptDegrees(av);
        const ScriptVec3 angles{scriptAngles.x, scriptAngles.y, scriptAngles.z};
        const ScriptVec3 sz{0.0, 0.0, 0.0};
        const double al = floatFromSetting(model.alpha).value_or(1.0f);
        const bool vis = boolFromSetting(model.visible).value_or(true);
        const ScriptVec3 pd{0.0, 0.0, 0.0};
        rt.seedObjectState(it->second, o, sc, angles, sz, al, vis, pd, 1.0);
    }

    for (auto& pobj : scene.particles) {
        auto it = scene.jsRuntimeObjId.find(pobj.id);
        if (it == scene.jsRuntimeObjId.end()) continue;
        const glm::vec3 ov = vec3FromSetting(pobj.origin).value_or(glm::vec3(0.0f));
        const glm::vec3 sv = vec3FromSetting(pobj.scale).value_or(glm::vec3(1.0f));
        const glm::vec3 av = vec3FromSetting(pobj.angles).value_or(glm::vec3(0.0f));
        const ScriptVec3 o = seededOriginVec3(initialOriginOverrides, pobj.id, ov);
        const ScriptVec3 sc{sv.x, sv.y, sv.z};
        const glm::vec3 scriptAngles = sceneAnglesToScriptDegrees(av);
        const ScriptVec3 angles{scriptAngles.x, scriptAngles.y, scriptAngles.z};
        const ScriptVec3 sz{0.0, 0.0, 0.0};
        const bool vis = boolFromSetting(pobj.visible).value_or(true);
        const ScriptVec3 pd{pobj.parallaxDepth.x, pobj.parallaxDepth.y, 0.0};
        rt.seedObjectState(it->second, o, sc, angles, sz, 1.0, vis, pd, 1.0);
    }

    for (auto& [nodeId, node] : scene.nodeTransforms) {
        if (concreteIds->count(nodeId)) continue;
        auto it = scene.jsRuntimeObjId.find(nodeId);
        if (it == scene.jsRuntimeObjId.end()) continue;
        const ScriptVec3 o = seededOriginVec3(initialOriginOverrides, nodeId, node.origin);
        const ScriptVec3 sc{node.scale.x, node.scale.y, node.scale.z};
        const glm::vec3 scriptAngles = sceneAnglesToScriptDegrees(node.anglesDeg);
        const ScriptVec3 angles{scriptAngles.x, scriptAngles.y, scriptAngles.z};
        const ScriptVec3 sz{0.0, 0.0, 0.0};
        const ScriptVec3 pd{node.parallaxDepth.x, node.parallaxDepth.y, 0.0};
        bool vis = true;
        if (node.visible && node.visible->value) vis = node.visible->value->getBool();
        rt.seedObjectState(it->second, o, sc, angles, sz, 1.0, vis, pd, 1.0);
    }
}

void applyScriptLayerBasicReadback(SceneRuntime& scene,
                                   uint32_t readbackAllow,
                                   bool dumpReadback,
                                   float timeSeconds) {
    if (!scene.scriptRuntime) return;

    const bool preparedReadback = preparedReadbackEnabled();
    std::unordered_set<int> concreteIdsFallback;
    const std::unordered_set<int>* concreteIds = &scene.jsConcreteObjectIds;
    if (!preparedReadback) {
        concreteIdsFallback.reserve(scene.objects.size() + scene.models.size() + scene.particles.size());
    }
    for (auto& obj : scene.objects) {
        if (!preparedReadback) concreteIdsFallback.insert(obj.id);
        applyObjectReadback(scene, obj, readbackAllow, dumpReadback, timeSeconds);
    }
    for (auto& model : scene.models) {
        if (!preparedReadback) concreteIdsFallback.insert(model.id);
        applyModelReadback(scene, model, readbackAllow, dumpReadback, timeSeconds);
    }
    for (auto& pobj : scene.particles) {
        if (!preparedReadback) concreteIdsFallback.insert(pobj.id);
        applyParticleReadback(scene, pobj, readbackAllow, dumpReadback, timeSeconds);
    }
    for (auto& [nodeId, node] : scene.nodeTransforms) {
        if (concreteIds->count(nodeId)) continue;
        applyNodeReadback(scene, nodeId, node, readbackAllow, dumpReadback, timeSeconds);
    }
}

void applyScriptLayerTextReadback(SceneRuntime& scene,
                                  bool dumpReadback,
                                  float timeSeconds) {
    if (!scene.scriptRuntime) return;

    for (auto& obj : scene.objects) {
        if (!obj.textLayer || obj.textScript.empty()) continue;
        if (obj.textScript.find("mediaPropertiesChanged") != std::string::npos) continue;

        auto it = scene.jsRuntimeObjId.find(obj.id);
        if (it == scene.jsRuntimeObjId.end()) continue;

        const ScriptObjectState& state = scene.scriptRuntime->objectState(it->second);
        const uint32_t returnMask = scene.scriptRuntime->objectReturnMask(it->second);
        // Text listeners and timers are sparse: once a script assigns thisObject.text,
        // that value remains authoritative until the next assignment. frameWriteMask is
        // intentionally transient for transforms, but using it here made an interval-driven
        // clock fall back to its init() placeholder on every frame between timer ticks.
        const bool hostTextWritten =
            (state.writeMask & ScriptObjectState::kText) != 0;
        if (!(returnMask & ScriptObjectState::kText) &&
            !hostTextWritten) {
            continue;
        }

        ScriptValue returnedValue;
        if ((returnMask & ScriptObjectState::kText) &&
            scene.scriptRuntime->getReturnValue(it->second, "text", &returnedValue)) {
            obj.text = scriptValueToTextString(returnedValue);
            dumpReturnedScriptValue(obj, "text", returnedValue, true, timeSeconds);
        }

        if (hostTextWritten) {
            obj.text = state.text;
            if (dumpReadback) {
                ScriptValue writtenValue;
                writtenValue.kind = ScriptValue::Kind::String;
                writtenValue.str = state.text;
                dumpReturnedScriptValue(obj, "text", writtenValue, true, timeSeconds);
            }
        }
    }
}

} // namespace SceneRuntime
