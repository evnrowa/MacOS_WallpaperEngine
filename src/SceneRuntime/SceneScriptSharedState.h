#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "WallpaperEngine/Data/JSON.h"

namespace SceneRuntime {

struct SceneRuntime;

enum class ScriptSharedColorRole : uint8_t {
    None = 0,
    Background,
    Border,
    Text,
    Mixed,
    SwapTextOrMixed,
};

struct ScriptSharedColorBinding {
    std::string constantName;
    bool overrideConstants = false;
    ScriptSharedColorRole role = ScriptSharedColorRole::None;
};

struct ScriptSharedState {
    bool active = false;
    bool swapTextAndBorder = false;
    glm::vec3 backgroundColor = glm::vec3(1.0f);
    glm::vec3 borderColor = glm::vec3(1.0f);
    glm::vec3 textColor = glm::vec3(1.0f);
    glm::vec3 mixedColor = glm::vec3(1.0f);
};

struct ScriptSharedColorInputs {
    std::optional<glm::vec3> primary;
    std::optional<glm::vec3> secondary;
    std::optional<glm::vec3> tertiary;
};

std::vector<ScriptSharedColorBinding> parseScriptSharedColorBindings(
    const WallpaperEngine::Data::JSON::JSON& constantsJson,
    bool overrideConstants);

bool parseScriptSharedBackgroundColorController(
    const WallpaperEngine::Data::JSON::JSON& settingJson);

ScriptSharedState resolveScriptSharedState(
    const SceneRuntime& scene,
    const ScriptSharedColorInputs& nativeColorInputs = {});
void applyScriptSharedState(SceneRuntime& scene, const ScriptSharedState& state);

} // namespace SceneRuntime
