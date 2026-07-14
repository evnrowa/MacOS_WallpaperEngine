#include "SceneScriptSharedState.h"

#include "SceneObject.h"
#include "ScenePass.h"
#include "SceneRuntime.h"
#include "NowPlayingState.h"

#include "WallpaperEngine/Data/Model/DynamicValue.h"
#include "WallpaperEngine/Data/Model/Property.h"
#include "WallpaperEngine/Data/Model/UserSetting.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <sstream>

namespace SceneRuntime {
namespace {

using DynamicValue = WallpaperEngine::Data::Model::DynamicValue;
using Properties = WallpaperEngine::Data::Model::Properties;
using ShaderConstantMap = WallpaperEngine::Data::Model::ShaderConstantMap;
using UserSettingUniquePtr = WallpaperEngine::Data::Model::UserSettingUniquePtr;
using WallpaperEngine::Data::JSON::JSON;

std::string compactScript(const std::string& script) {
    std::string out;
    out.reserve(script.size());
    for (char c : script) {
        if (!std::isspace(static_cast<unsigned char>(c))) out.push_back(c);
    }
    return out;
}

std::optional<std::string> scriptFromJson(const JSON& value) {
    if (!value.is_object()) return std::nullopt;
    const auto it = value.find("script");
    if (it == value.end() || !it->is_string()) return std::nullopt;
    return it->get<std::string>();
}

bool envBool(const char* name, bool fallback = false) {
    const char* raw = std::getenv(name);
    if (!raw || !raw[0]) return fallback;
    std::string value(raw);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

std::string envString(const char* name) {
    const char* raw = std::getenv(name);
    return raw ? std::string(raw) : std::string();
}

std::optional<float> parseFloatToken(const std::string& token) {
    char* end = nullptr;
    const float parsed = std::strtof(token.c_str(), &end);
    if (end == token.c_str() || !std::isfinite(parsed)) return std::nullopt;
    return parsed;
}

std::optional<glm::vec3> parseVec3Text(std::string text) {
    std::replace(text.begin(), text.end(), ',', ' ');
    std::stringstream ss(text);
    std::string a;
    std::string b;
    std::string c;
    if (!(ss >> a >> b >> c)) return std::nullopt;
    const auto x = parseFloatToken(a);
    const auto y = parseFloatToken(b);
    const auto z = parseFloatToken(c);
    if (!x || !y || !z) return std::nullopt;
    return glm::clamp(glm::vec3(*x, *y, *z), glm::vec3(0.0f), glm::vec3(1.0f));
}

std::optional<glm::vec3> envVec3(const char* name) {
    const std::string value = envString(name);
    if (value.empty()) return std::nullopt;
    return parseVec3Text(value);
}

std::optional<glm::vec3> valueAsVec3(const DynamicValue& value) {
    switch (value.getType()) {
        case DynamicValue::Vec4:
            return glm::vec3(value.getVec4());
        case DynamicValue::Vec3:
            return value.getVec3();
        case DynamicValue::IVec4:
            return glm::vec3(value.getIVec4()) / 255.0f;
        case DynamicValue::IVec3:
            return glm::vec3(value.getIVec3()) / 255.0f;
        case DynamicValue::Float:
            return glm::vec3(value.getFloat());
        case DynamicValue::String:
            return parseVec3Text(value.getString());
        default:
            return std::nullopt;
    }
}

std::optional<glm::vec3> propVec3(const Properties& properties, const char* name) {
    const auto it = properties.find(name);
    if (it == properties.end() || !it->second) return std::nullopt;
    return valueAsVec3(*it->second);
}

bool propBool(const Properties& properties, const char* name, bool fallback) {
    const auto it = properties.find(name);
    if (it == properties.end() || !it->second) return fallback;
    const DynamicValue& value = *it->second;
    switch (value.getType()) {
        case DynamicValue::Boolean:
            return value.getBool();
        case DynamicValue::Int:
            return value.getInt() != 0;
        case DynamicValue::Float:
            return value.getFloat() != 0.0f;
        case DynamicValue::String: {
            std::string text = value.getString();
            std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            if (text == "1" || text == "true" || text == "yes" || text == "on") return true;
            if (text == "0" || text == "false" || text == "no" || text == "off") return false;
            return fallback;
        }
        default:
            return fallback;
    }
}

float propFloat(const Properties& properties, const char* name, float fallback) {
    const auto it = properties.find(name);
    if (it == properties.end() || !it->second) return fallback;
    const DynamicValue& value = *it->second;
    switch (value.getType()) {
        case DynamicValue::Float:
        case DynamicValue::Int:
        case DynamicValue::Boolean:
            return value.getFloat();
        case DynamicValue::String: {
            const auto parsed = parseFloatToken(value.getString());
            return parsed.value_or(fallback);
        }
        default:
            return fallback;
    }
}

glm::vec3 mixColor(const glm::vec3& base, const glm::vec3& color, float weight) {
    weight = std::clamp(weight, 0.0f, 1.0f);
    return base * (1.0f - weight) + color * weight;
}

bool mediaPlaybackExpandsUi() {
    return playbackStateExpandsMediaUi(envString("SCENE_MEDIA_PLAYBACK"));
}

ScriptSharedColorRole parseColorRoleFromScript(const std::string& script) {
    const std::string compact = compactScript(script);
    if (compact.find("registerListener('mBgColorUpdate'") != std::string::npos ||
        compact.find("registerListener(\"mBgColorUpdate\"") != std::string::npos) {
        return ScriptSharedColorRole::Background;
    }
    if (compact.find("registerListener('mBdColorUpdate'") != std::string::npos ||
        compact.find("registerListener(\"mBdColorUpdate\"") != std::string::npos) {
        return ScriptSharedColorRole::Border;
    }
    if (compact.find("registerListener('mTextColorUpdate'") != std::string::npos ||
        compact.find("registerListener(\"mTextColorUpdate\"") != std::string::npos) {
        return ScriptSharedColorRole::Text;
    }
    if (compact.find("registerListener('mMixedColorUpdate'") != std::string::npos ||
        compact.find("registerListener(\"mMixedColorUpdate\"") != std::string::npos) {
        if (compact.find("engine.userProperties.m_swap_tb_color?shared.mTextColor:shared.mMixedColor")
            != std::string::npos) {
            return ScriptSharedColorRole::SwapTextOrMixed;
        }
        return ScriptSharedColorRole::Mixed;
    }
    return ScriptSharedColorRole::None;
}

glm::vec3 colorForRole(const ScriptSharedState& state, ScriptSharedColorRole role) {
    switch (role) {
        case ScriptSharedColorRole::Background:
            return state.backgroundColor;
        case ScriptSharedColorRole::Border:
            return state.borderColor;
        case ScriptSharedColorRole::Text:
            return state.textColor;
        case ScriptSharedColorRole::Mixed:
            return state.mixedColor;
        case ScriptSharedColorRole::SwapTextOrMixed:
            return state.swapTextAndBorder ? state.textColor : state.mixedColor;
        case ScriptSharedColorRole::None:
        default:
            return glm::vec3(1.0f);
    }
}

void writeColorToSetting(const UserSettingUniquePtr& setting, const glm::vec3& color) {
    if (!setting || !setting->value) return;
    DynamicValue& value = *setting->value;
    switch (value.getType()) {
        case DynamicValue::Vec4: {
            const float alpha = value.getVec4().a;
            value.update(glm::vec4(color, alpha));
            return;
        }
        case DynamicValue::Vec3:
            value.update(color);
            return;
        case DynamicValue::IVec4: {
            const int alpha = value.getIVec4().a;
            value.update(glm::ivec4(glm::clamp(glm::round(color * 255.0f),
                                               glm::vec3(0.0f),
                                               glm::vec3(255.0f)),
                                    alpha));
            return;
        }
        case DynamicValue::IVec3:
            value.update(glm::ivec3(glm::clamp(glm::round(color * 255.0f),
                                               glm::vec3(0.0f),
                                               glm::vec3(255.0f))));
            return;
        default:
            value.update(color);
            return;
    }
}

void applyBindingsToPasses(std::vector<ScenePass>& passes, const ScriptSharedState& state) {
    for (auto& pass : passes) {
        for (const auto& binding : pass.scriptSharedColorBindings) {
            ShaderConstantMap& target =
                binding.overrideConstants ? pass.overrideConstants : pass.constants;
            const auto it = target.find(binding.constantName);
            if (it == target.end()) continue;
            writeColorToSetting(it->second, colorForRole(state, binding.role));
        }
    }
}

} // namespace

std::vector<ScriptSharedColorBinding> parseScriptSharedColorBindings(
    const JSON& constantsJson,
    bool overrideConstants) {
    std::vector<ScriptSharedColorBinding> out;
    if (!constantsJson.is_object()) return out;
    for (const auto& kv : constantsJson.items()) {
        const auto script = scriptFromJson(kv.value());
        if (!script) continue;
        const ScriptSharedColorRole role = parseColorRoleFromScript(*script);
        if (role == ScriptSharedColorRole::None) continue;
        out.push_back(ScriptSharedColorBinding{
            .constantName = kv.key(),
            .overrideConstants = overrideConstants,
            .role = role,
        });
    }
    return out;
}

bool parseScriptSharedBackgroundColorController(const JSON& settingJson) {
    const auto script = scriptFromJson(settingJson);
    if (!script) return false;
    const std::string compact = compactScript(*script);
    return compact.find("shared.bgColorAni") != std::string::npos &&
           compact.find("shared.updateColorFunc=mediaThumbnailChanged") != std::string::npos;
}

ScriptSharedState resolveScriptSharedState(
    const SceneRuntime& scene,
    const ScriptSharedColorInputs& nativeColorInputs) {
    ScriptSharedState state;
    const bool forced = envBool("SCENE_SCRIPT_SHARED_COLOR", false);
    const NowPlayingSnapshot np = nowPlaying().get();
    const bool hasThumbnail = envBool("SCENE_MEDIA_HAS_THUMBNAIL", false) ||
                              !envString("SCENE_MEDIA_THUMBNAIL").empty() ||
                              !envString("SCENE_MEDIA_THUMBNAIL_TEXTURE").empty() ||
                              !envString("SCENE_MEDIA_PREVIOUS_THUMBNAIL_TEXTURE").empty();
    const bool liveMediaUiActive = nowPlayingMediaUiActive(np);
    const bool envMediaUiActive = !np.active && hasThumbnail && mediaPlaybackExpandsUi();
    const bool mediaUiActive = liveMediaUiActive || envMediaUiActive;
    if (!forced && !mediaUiActive) return state;

    state.active = true;
    state.swapTextAndBorder = propBool(scene.properties, "m_swap_tb_color", false);

    const glm::vec3 propBackground =
        propVec3(scene.properties, "m_bg_color").value_or(glm::vec3(1.0f));
    const glm::vec3 propBorder =
        propVec3(scene.properties, "m_bd_color").value_or(glm::vec3(1.0f));
    const glm::vec3 propText =
        propVec3(scene.properties, "m_text_color").value_or(glm::vec3(1.0f));
    const float mixWeight = propFloat(scene.properties, "m_bg_color_mix_strength", 0.2f);
    const float textMixWeight = propFloat(scene.properties, "m_octext_color_mixing_f", 0.5f);

    auto primary = envVec3("SCENE_MEDIA_PRIMARY_COLOR");
    auto secondary = envVec3("SCENE_MEDIA_SECONDARY_COLOR");
    auto tertiary = envVec3("SCENE_MEDIA_TERTIARY_COLOR");
    if (!primary && liveMediaUiActive && np.hasColors) {
        primary = glm::vec3(np.primaryColor[0], np.primaryColor[1], np.primaryColor[2]);
        secondary = glm::vec3(np.secondaryColor[0], np.secondaryColor[1], np.secondaryColor[2]);
        tertiary = glm::vec3(np.tertiaryColor[0], np.tertiaryColor[1], np.tertiaryColor[2]);
    }
    if (!primary && nativeColorInputs.primary) {
        primary = nativeColorInputs.primary;
        secondary = nativeColorInputs.secondary;
        tertiary = nativeColorInputs.tertiary;
    }

    if (primary || secondary || tertiary) {
        const glm::vec3 p = primary.value_or(propBackground);
        const glm::vec3 s = secondary.value_or(p);
        const glm::vec3 t = tertiary.value_or(s);
        const glm::vec3 average = (p * 4.0f + s * 2.0f + t) / 7.0f;
        const glm::vec3 lightBase(1.0f);
        state.backgroundColor = glm::clamp(mixColor(lightBase, average, mixWeight),
                                           glm::vec3(0.0f),
                                           glm::vec3(1.0f));
        state.borderColor = glm::clamp(p, glm::vec3(0.0f), glm::vec3(1.0f));
        // Text color follows the album too (xy's auto-pick): keep the album HUE/saturation but pull its
        // brightness (HSV value = max channel) into the authored readable band [min,max]_text_brightness.
        // Without this the text stays the static m_text_color (light blue) and never reflects the artwork.
        {
            const float minB = propFloat(scene.properties, "m_min_text_brightness", 0.7f);
            const float maxB = propFloat(scene.properties, "m_max_text_brightness", 0.9f);
            const float v = std::max({average.r, average.g, average.b});
            const float targetV = glm::clamp(v, std::min(minB, maxB), std::max(minB, maxB));
            const glm::vec3 tint = (v > 1e-4f) ? average * (targetV / v) : glm::vec3(targetV);
            state.textColor = glm::clamp(tint, glm::vec3(0.0f), glm::vec3(1.0f));
        }
        state.mixedColor = glm::clamp(mixColor(state.backgroundColor,
                                               state.textColor,
                                               textMixWeight),
                                      glm::vec3(0.0f),
                                      glm::vec3(1.0f));
        return state;
    }

    state.backgroundColor = propBackground;
    state.borderColor = propBorder;
    state.textColor = propText;
    state.mixedColor = propBorder;
    return state;
}

void applyScriptSharedState(SceneRuntime& scene, const ScriptSharedState& state) {
    if (!state.active) return;
    for (auto& obj : scene.objects) {
        if (obj.scriptSharedBackgroundColorController) {
            writeColorToSetting(obj.color, state.backgroundColor);
        }
        applyBindingsToPasses(obj.materialPasses, state);
        applyBindingsToPasses(obj.effectPasses, state);
    }
}

} // namespace SceneRuntime
