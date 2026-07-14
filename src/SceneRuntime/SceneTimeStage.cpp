#include "SceneTimeStage.h"

#include "SceneFakeClock.h"
#include "SceneRuntime.h"

#include "WallpaperEngine/Data/Model/DynamicValue.h"
#include "WallpaperEngine/Data/Model/Property.h"
#include "WallpaperEngine/Data/Model/UserSetting.h"
#include "WallpaperEngine/Logging/Log.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <sstream>

using JSON = WallpaperEngine::Data::JSON::JSON;
using WallpaperEngine::Data::Model::DynamicValue;
using WallpaperEngine::Data::Model::Properties;
using WallpaperEngine::Data::Model::ShaderConstantMap;
using WallpaperEngine::Data::Model::UserSettingUniquePtr;

namespace SceneRuntime {
namespace {

std::string compactScript(const std::string& script) {
    std::string out;
    out.reserve(script.size());
    for (char c : script) {
        if (!std::isspace(static_cast<unsigned char>(c))) out.push_back(c);
    }
    return out;
}

std::optional<std::string> scriptFromSettingJson(const JSON& settingJson) {
    if (!settingJson.is_object()) return std::nullopt;
    const auto it = settingJson.find("script");
    if (it == settingJson.end() || !it->is_string()) return std::nullopt;
    return it->get<std::string>();
}

std::optional<float> envFloat(const char* name) {
    const char* value = std::getenv(name);
    if (!value || value[0] == '\0') return std::nullopt;
    char* end = nullptr;
    const float parsed = std::strtof(value, &end);
    if (end == value || !std::isfinite(parsed)) return std::nullopt;
    return parsed;
}

bool propBool(const Properties& properties, const char* name, bool fallback) {
    const auto it = properties.find(name);
    if (it == properties.end() || !it->second) return fallback;
    return it->second->getBool();
}

float propFloat(const Properties& properties, const char* name, float fallback) {
    const auto it = properties.find(name);
    if (it == properties.end() || !it->second) return fallback;
    switch (it->second->getType()) {
        case DynamicValue::UnderlyingType::Float:
        case DynamicValue::UnderlyingType::Int:
        case DynamicValue::UnderlyingType::Boolean:
            return it->second->getFloat();
        case DynamicValue::UnderlyingType::String: {
            char* end = nullptr;
            const float parsed = std::strtof(it->second->getString().c_str(), &end);
            return (end != it->second->getString().c_str() && std::isfinite(parsed)) ? parsed : fallback;
        }
        default:
            return fallback;
    }
}

std::string propString(const Properties& properties, const char* name, const std::string& fallback) {
    const auto it = properties.find(name);
    if (it == properties.end() || !it->second) return fallback;
    if (it->second->getType() == DynamicValue::UnderlyingType::String) {
        return it->second->getString();
    }
    return it->second->toString();
}

float parseClockSeconds(const std::string& text, float fallback) {
    std::string normalized = text;
    const std::string fullwidthColon = "\xEF\xBC\x9A";
    size_t pos = 0;
    while ((pos = normalized.find(fullwidthColon, pos)) != std::string::npos) {
        normalized.replace(pos, fullwidthColon.size(), ":");
        ++pos;
    }

    int hour = 0;
    int minute = 0;
    char sep = '\0';
    std::stringstream ss(normalized);
    ss >> hour >> sep >> minute;
    if (!ss || sep != ':' || hour < 0 || hour > 24 || minute < 0 || minute > 59) {
        return fallback;
    }
    const float seconds = (float)(hour * 3600 + minute * 60);
    return (seconds >= 0.0f && seconds <= 86400.0f) ? seconds : fallback;
}

float propClockSeconds(const Properties& properties, const char* name, float fallback) {
    const auto it = properties.find(name);
    if (it == properties.end() || !it->second) return fallback;
    if (it->second->getType() == DynamicValue::UnderlyingType::String) {
        return parseClockSeconds(it->second->getString(), fallback);
    }
    const float numeric = it->second->getFloat();
    return (numeric >= 0.0f && numeric <= 86400.0f) ? numeric : fallback;
}

float stageForClockSeconds(const TimeStageRuntime& ts, float seconds) {
    if (seconds > ts.nightSeconds) return 0.0f;
    if (seconds > ts.sunsetSeconds) return 3.0f;
    if (seconds > ts.daytimeSeconds) return 2.0f;
    if (seconds > ts.morningSeconds) return 1.0f;
    return 0.0f;
}

float localClockSecondsNow() {
    // Honor the injectable fake clock (SCENE_FAKE_CLOCK[_EPOCH]) so headless time-stage sync is
    // deterministic; falls back to the real clock when unset.
    const auto fakeMs = sceneFakeClockBaseMs();
    const std::time_t now = fakeMs ? (std::time_t)(*fakeMs / 1000) : std::time(nullptr);
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    return (float)(local.tm_hour * 3600 + local.tm_min * 60 + local.tm_sec);
}

float resolveTargetStage(const TimeStageRuntime& ts, float timeSeconds) {
    if (!ts.userSwitchEnabled) {
        return 1.0f;
    }

    if (ts.mode == "locked") {
        return (float)std::clamp(ts.lockedStage, 0, 4);
    }

    if (ts.mode == "rotating") {
        const float interval = std::max(0.001f, ts.rotationIntervalMinutes) * 60.0f;
        float wrapped = std::fmod(std::max(0.0f, timeSeconds) / interval, 4.0f);
        if (wrapped < 0.0f) wrapped += 4.0f;
        return std::floor(wrapped);
    }

    return stageForClockSeconds(ts, localClockSecondsNow());
}

bool stageIdsDiffer(float a, float b) {
    return (int)std::lround(a) != (int)std::lround(b);
}

float transitionEndpointForTarget(float currentStage, float targetStage) {
    // The original JS transitions sunset -> night through stage 4, then wraps
    // the stored stage back to 0 in the completion callback.
    if (targetStage <= 0.001f && currentStage > 2.5f) return 4.0f;
    return targetStage;
}

float normalizeWrappedStage(float stage) {
    return stage >= 3.999f ? 0.0f : stage;
}

float updateStageTransition(TimeStageRuntime& ts, float targetStage, float timeSeconds) {
    targetStage = std::clamp(targetStage, 0.0f, 4.0f);
    if (!ts.transitionInitialized) {
        ts.transitionInitialized = true;
        ts.currentStage = normalizeWrappedStage(targetStage);
        ts.targetStage = normalizeWrappedStage(targetStage);
        ts.transitionStartStage = ts.currentStage;
        ts.transitionTargetStage = ts.currentStage;
        ts.transitionStartSeconds = timeSeconds;
        return ts.currentStage;
    }

    if (!ts.userSwitchEnabled) {
        ts.currentStage = 1.0f;
        ts.targetStage = 1.0f;
        ts.transitionStartStage = 1.0f;
        ts.transitionTargetStage = 1.0f;
        ts.transitionStartSeconds = timeSeconds;
        return ts.currentStage;
    }

    const float normalizedTarget = normalizeWrappedStage(targetStage);
    if (stageIdsDiffer(ts.targetStage, normalizedTarget)) {
        ts.transitionStartStage = ts.currentStage;
        ts.transitionTargetStage = transitionEndpointForTarget(ts.currentStage, normalizedTarget);
        ts.transitionStartSeconds = timeSeconds;
        ts.targetStage = normalizedTarget;
    }

    const float duration = std::max(0.001f, ts.transitionDurationSeconds);
    const float t = std::clamp((timeSeconds - ts.transitionStartSeconds) / duration, 0.0f, 1.0f);
    ts.currentStage =
        ts.transitionStartStage + (ts.transitionTargetStage - ts.transitionStartStage) * t;
    if (t >= 1.0f) {
        ts.currentStage = normalizeWrappedStage(ts.targetStage);
        ts.transitionStartStage = ts.currentStage;
        ts.transitionTargetStage = ts.currentStage;
    }
    return ts.currentStage;
}

bool writeScalarSetting(const UserSettingUniquePtr& setting, float value) {
    if (!setting || !setting->value) return false;
    setting->value->update(value);
    return true;
}

void writeStageToConstants(ShaderConstantMap& constants,
                           const std::vector<std::string>& names,
                           float stage) {
    for (const auto& name : names) {
        const auto it = constants.find(name);
        if (it == constants.end()) continue;
        writeScalarSetting(it->second, stage);
    }
}

void applyStageToPasses(std::vector<ScenePass>& passes, float stage) {
    for (auto& pass : passes) {
        if (pass.timeStageConstantNames.empty()) continue;
        writeStageToConstants(pass.constants, pass.timeStageConstantNames, stage);
        writeStageToConstants(pass.overrideConstants, pass.timeStageConstantNames, stage);
    }
}

bool nightWrapVisible(float stage) {
    return stage < 0.5f || stage > 3.5f;
}

float dayWindowGlowAlpha(float stage) {
    const float d = std::abs(stage - 1.5f);
    return d > 1.0f ? 0.0f : (1.5f - d);
}

void writeVisibility(const UserSettingUniquePtr& setting, bool visible) {
    if (!setting || !setting->value) return;
    setting->value->update(visible);
}

void applyVisibilityBinding(const UserSettingUniquePtr& setting,
                            TimeStageVisibilityBinding binding,
                            float stage) {
    switch (binding) {
        case TimeStageVisibilityBinding::NightWrapVisible:
            writeVisibility(setting, nightWrapVisible(stage));
            break;
        case TimeStageVisibilityBinding::None:
        default:
            break;
    }
}

void applyAlphaBinding(const UserSettingUniquePtr& setting,
                       TimeStageAlphaBinding binding,
                       float stage) {
    switch (binding) {
        case TimeStageAlphaBinding::DayWindowGlow:
            writeScalarSetting(setting, dayWindowGlowAlpha(stage));
            break;
        case TimeStageAlphaBinding::None:
        default:
            break;
    }
}

} // namespace

bool detectTimeStageControllerScript(const JSON& settingJson) {
    const auto script = scriptFromSettingJson(settingJson);
    if (!script) return false;
    const std::string compact = compactScript(*script);
    return compact.find("timeStageUpdate") != std::string::npos &&
           compact.find("ts_morning") != std::string::npos &&
           compact.find("ts_daytime") != std::string::npos &&
           compact.find("ts_sunset") != std::string::npos &&
           compact.find("ts_night") != std::string::npos &&
           (compact.find("TAniClass") != std::string::npos ||
            compact.find("syncRealTime") != std::string::npos);
}

std::optional<std::string> parseTimeStageConstantBinding(const std::string& constantName,
                                                         const JSON& constantJson) {
    const auto script = scriptFromSettingJson(constantJson);
    if (!script) return std::nullopt;

    const std::string compact = compactScript(*script);
    if (compact.find("timeStageUpdate") == std::string::npos) return std::nullopt;
    const std::string assignment = std::string("thisObject.") + constantName + "=event.data";
    const std::string listenerAssignment =
        std::string("listener.thisObject.") + constantName + "=event.data";
    if (compact.find(assignment) == std::string::npos &&
        compact.find(listenerAssignment) == std::string::npos) {
        return std::nullopt;
    }
    return constantName;
}

std::vector<std::string> parseTimeStageConstantBindings(const JSON& constantsJson) {
    std::vector<std::string> names;
    if (!constantsJson.is_object()) return names;
    for (const auto& kv : constantsJson.items()) {
        if (auto bound = parseTimeStageConstantBinding(kv.key(), kv.value())) {
            names.push_back(*bound);
        }
    }
    return names;
}

TimeStageVisibilityBinding parseTimeStageVisibilityBinding(const JSON& settingJson) {
    const auto script = scriptFromSettingJson(settingJson);
    if (!script) return TimeStageVisibilityBinding::None;
    const std::string compact = compactScript(*script);
    if (compact.find("timeStageUpdate") == std::string::npos ||
        compact.find("thisLayer.visible") == std::string::npos) {
        return TimeStageVisibilityBinding::None;
    }
    if (compact.find("event.data<0.5") != std::string::npos &&
        compact.find("event.data>3.5") != std::string::npos) {
        return TimeStageVisibilityBinding::NightWrapVisible;
    }
    return TimeStageVisibilityBinding::None;
}

TimeStageAlphaBinding parseTimeStageAlphaBinding(const JSON& settingJson) {
    const auto script = scriptFromSettingJson(settingJson);
    if (!script) return TimeStageAlphaBinding::None;
    const std::string compact = compactScript(*script);
    if (compact.find("timeStageUpdate") == std::string::npos ||
        compact.find("thisLayer.alpha") == std::string::npos) {
        return TimeStageAlphaBinding::None;
    }
    if (compact.find("Math.abs(event.data-1.5)") != std::string::npos &&
        compact.find("d>1?0:(1.5-d)") != std::string::npos) {
        return TimeStageAlphaBinding::DayWindowGlow;
    }
    return TimeStageAlphaBinding::None;
}

void configureTimeStageRuntime(TimeStageRuntime& timeStage, const Properties& properties) {
    timeStage.userSwitchEnabled = propBool(properties, "ts", true);
    timeStage.mode = propString(properties, "ts_mode", "sync");
    if (timeStage.mode != "sync" && timeStage.mode != "locked" && timeStage.mode != "rotating") {
        timeStage.mode = "sync";
    }
    timeStage.lockedStage = std::clamp((int)std::lround(propFloat(properties, "ts_locked_time", 1.0f)), 0, 4);
    timeStage.rotationIntervalMinutes =
        std::max(0.001f, propFloat(properties, "ts_rotation_interval", timeStage.rotationIntervalMinutes));
    timeStage.morningSeconds = propClockSeconds(properties, "ts_morning", timeStage.morningSeconds);
    timeStage.daytimeSeconds = propClockSeconds(properties, "ts_daytime", timeStage.daytimeSeconds);
    timeStage.sunsetSeconds = propClockSeconds(properties, "ts_sunset", timeStage.sunsetSeconds);
    timeStage.nightSeconds = propClockSeconds(properties, "ts_night", timeStage.nightSeconds);
}

void updateAndApplyTimeStage(SceneRuntime& scene, float timeSeconds) {
    if (!scene.timeStage.hasBindings && !scene.timeStage.controllerPresent) return;

    // Re-read the controlling user properties (ts / ts_mode / ts_locked_time / ...) every
    // frame so the time filter responds when the user toggles or switches it at runtime.
    // configureTimeStageRuntime only ran at load, so the live `ts` checkbox never reached
    // userSwitchEnabled and resolveTargetStage stayed pinned at 1.0 (清晨) no matter what
    // the user picked.  This only re-reads config (mode/stage/clock thresholds); the
    // transition state is untouched, so updateStageTransition still eases between stages.
    // Headless is byte-identical: nothing mutates these properties mid-run, so each
    // re-read returns the same load-time values.
    configureTimeStageRuntime(scene.timeStage, scene.properties);

    if (auto overrideStage = envFloat("SCENE_TIME_STAGE")) {
        scene.timeStage.currentStage = std::clamp(*overrideStage, 0.0f, 4.0f);
        scene.timeStage.targetStage = normalizeWrappedStage(scene.timeStage.currentStage);
        scene.timeStage.transitionInitialized = true;
    } else {
        const float targetStage = resolveTargetStage(scene.timeStage, timeSeconds);
        updateStageTransition(scene.timeStage, targetStage, timeSeconds);
    }
    const float stage = scene.timeStage.currentStage;

    for (auto& [id, node] : scene.nodeTransforms) {
        (void)id;
        applyVisibilityBinding(node.visible, node.timeStageVisibility, stage);
    }

    for (auto& obj : scene.objects) {
        applyVisibilityBinding(obj.visible, obj.timeStageVisibility, stage);
        applyAlphaBinding(obj.alpha, obj.timeStageAlpha, stage);
        applyStageToPasses(obj.materialPasses, stage);
        applyStageToPasses(obj.effectPasses, stage);
    }

    for (auto& particle : scene.particles) {
        applyVisibilityBinding(particle.visible, particle.timeStageVisibility, stage);
    }

    const char* debugEnv = std::getenv("SCENE_TIME_STAGE_DEBUG");
    if (debugEnv && debugEnv[0] == '1' && debugEnv[1] == '\0') {
        // Log on CHANGE (not once) so a LIVE settings switch produces a trace. The mode/lockedStage
        // below are what configureTimeStageRuntime just READ from scene.properties this frame: if you
        // switch the time setting in the app and NO new [TimeStage] line appears, the property never
        // reached the time stage live (propagation bug); if it does appear, currentStage should then
        // be seen easing toward the new target over the following frames.
        static std::string lastMode; static int lastLocked = -999;
        static bool lastEnabled = false; static float lastTarget = -999.0f; static bool first = true;
        const bool changed = first || scene.timeStage.mode != lastMode ||
                             scene.timeStage.lockedStage != lastLocked ||
                             scene.timeStage.userSwitchEnabled != lastEnabled ||
                             std::abs(scene.timeStage.targetStage - lastTarget) > 0.001f;
        if (changed) {
            first = false;
            lastMode = scene.timeStage.mode; lastLocked = scene.timeStage.lockedStage;
            lastEnabled = scene.timeStage.userSwitchEnabled; lastTarget = scene.timeStage.targetStage;
            sLog.out("[TimeStage] CHANGE stage=", stage,
                     " target=", scene.timeStage.targetStage,
                     " mode=", scene.timeStage.mode,
                     " lockedStage=", scene.timeStage.lockedStage,
                     " enabled=", scene.timeStage.userSwitchEnabled ? 1 : 0,
                     " clockSec=", localClockSecondsNow(),
                     " thr(m/d/s/n)=", scene.timeStage.morningSeconds, "/", scene.timeStage.daytimeSeconds,
                     "/", scene.timeStage.sunsetSeconds, "/", scene.timeStage.nightSeconds);
        }
    }
}

} // namespace SceneRuntime
