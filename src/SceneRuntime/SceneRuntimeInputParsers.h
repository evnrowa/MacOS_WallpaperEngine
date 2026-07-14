#pragma once

// Detect whether a setting carries a runtime input (a bound {user:...} property, a {script:...}, or an
// attached condition) and append a script's task-list end-events / event-forwards onto the SceneRuntime.
// Used during load to decide which settings must stay dynamic. Pulled out of SceneLoader.cpp as part of
// the SceneLoading parser split. NB: this header is in namespace SceneRuntime and lacks SceneLoader.cpp's
// using directives, so JSON / UserSettingUniquePtr are introduced via the declarations below.

#include <optional>
#include <string>
#include <utility>

#include "WallpaperEngine/Data/JSON.h"
#include "WallpaperEngine/Data/Model/Types.h"
#include "SceneAnimation.h"   // parseScriptTaskListEndEvents / parseScriptEventForwards
#include "SceneRuntime.h"     // SceneRuntime (scriptTaskListEndEvents / scriptEventForwards)

namespace SceneRuntime {

using JSON = WallpaperEngine::Data::JSON::JSON;
using WallpaperEngine::Data::Model::UserSettingUniquePtr;

inline bool settingJsonHasRuntimeInput(const JSON& settingJson) {
    if (!settingJson.is_object()) return false;
    if (const auto userIt = settingJson.find("user");
        userIt != settingJson.end() && !userIt->is_null()) {
        return true;
    }
    if (const auto scriptIt = settingJson.find("script");
        scriptIt != settingJson.end() && !scriptIt->is_null()) {
        return true;
    }
    return false;
}

inline std::optional<std::string> scriptFromSettingJson(const JSON& settingJson) {
    if (!settingJson.is_object()) return std::nullopt;
    const auto scriptIt = settingJson.find("script");
    if (scriptIt == settingJson.end() || !scriptIt->is_string()) return std::nullopt;
    return scriptIt->get<std::string>();
}

inline void appendScriptRuntimeBindings(SceneRuntime& runtime, const JSON& settingJson) {
    const auto script = scriptFromSettingJson(settingJson);
    if (!script) return;
    for (auto& endEvent : parseScriptTaskListEndEvents(*script)) {
        runtime.scriptTaskListEndEvents.push_back(std::move(endEvent));
    }
    for (auto& forward : parseScriptEventForwards(*script)) {
        runtime.scriptEventForwards.push_back(std::move(forward));
    }
}

inline bool settingHasRuntimeInput(const UserSettingUniquePtr& setting, const JSON* settingJson) {
    if (setting && (setting->property != nullptr || setting->condition.has_value())) {
        return true;
    }
    return settingJson != nullptr && settingJsonHasRuntimeInput(*settingJson);
}

}  // namespace SceneRuntime
