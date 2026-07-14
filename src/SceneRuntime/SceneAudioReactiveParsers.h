#pragma once

// Parse Wallpaper Engine "mumu-style" audio-reactive JS scripts into static config structs we drive
// natively: scale (scriptProperties-indirected frequency/smoothing/min/max), angles-Z (literal
// frequencyResolution/sourceFrequency/smoothingRate + value.z = angleInitial.z +/- smoothValue*K),
// and scalar audioamount overrides. Pure source-pattern matching; pulled out of SceneLoader.cpp as
// part of the SceneLoading parser split. NB: this header is in namespace SceneRuntime and lacks
// SceneLoader.cpp's `using namespace WallpaperEngine::Data::Model;` + JSON alias, so JSON / Properties
// are introduced via the declarations below.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>

#include "WallpaperEngine/Data/JSON.h"
#include "WallpaperEngine/Data/Model/Types.h"
#include "SceneObject.h"             // AudioReactiveScaleConfig / AudioReactiveAnglesZ / AudioReactiveScalar
#include "SceneFieldParsers.h"       // parseSettingVec3Value
#include "ScenePropertyReaders.h"    // readScriptPropertyFloat

namespace SceneRuntime {

using JSON = WallpaperEngine::Data::JSON::JSON;
using WallpaperEngine::Data::Model::Properties;

inline std::optional<AudioReactiveScaleConfig> parseAudioReactiveScaleConfig(const JSON& parent,
                                                                             const char* key,
                                                                             const Properties& properties,
                                                                             const glm::vec3& def) {
    const auto it = parent.find(key);
    if (it == parent.end() || !it->is_object()) return std::nullopt;
    const auto scriptIt = it->find("script");
    if (scriptIt == it->end() || !scriptIt->is_string()) return std::nullopt;

    const std::string script = scriptIt->get<std::string>();
    const bool looksLikeAudioScale =
        script.find("registerAudioBuffers") != std::string::npos &&
        script.find("audioBuffer.average") != std::string::npos &&
        script.find("scriptProperties.frequency") != std::string::npos &&
        script.find("scriptProperties.smoothing") != std::string::npos &&
        script.find("scriptProperties.minvalue") != std::string::npos &&
        script.find("scriptProperties.maxvalue") != std::string::npos;
    if (!looksLikeAudioScale) return std::nullopt;

    AudioReactiveScaleConfig cfg;
    cfg.baseScale = parseSettingVec3Value(*it, def).value_or(def);

    if (const auto propsIt = it->find("scriptproperties");
        propsIt != it->end() && propsIt->is_object()) {
        if (const auto p = propsIt->find("frequency"); p != propsIt->end()) {
            if (auto v = readScriptPropertyFloat(*p, properties)) {
                cfg.frequency = std::clamp((int)std::lround(*v), 0, 15);
            }
        }
        if (const auto p = propsIt->find("smoothing"); p != propsIt->end()) {
            if (auto v = readScriptPropertyFloat(*p, properties)) {
                cfg.smoothing = std::max(0.0f, *v);
            }
        }
        if (const auto p = propsIt->find("minvalue"); p != propsIt->end()) {
            if (auto v = readScriptPropertyFloat(*p, properties)) {
                cfg.minValue = std::max(0.0f, *v);
            }
        }
        if (const auto p = propsIt->find("maxvalue"); p != propsIt->end()) {
            if (auto v = readScriptPropertyFloat(*p, properties)) {
                cfg.maxValue = std::max(0.0f, *v);
            }
        }
    }

    return cfg;
}

// Mumu-style angles audio script:
//   let frequencyResolution = 16; let sourceFrequency = N; let smoothingRate = R;
//   let audioBuffer = engine.registerAudioBuffers(frequencyResolution);
//   var smoothValue = INIT;  var angleInitial;
//   export function update(value) {
//       let audioDelta = audioBuffer.average[sourceFrequency] - smoothValue;
//       smoothValue += audioDelta * engine.frametime * smoothingRate;
//       smoothValue = Math.max(MIN, smoothValue);
//       smoothValue = Math.min(MAX, smoothValue);
//       value.z = angleInitial.z [+|-] (smoothValue * K);
//       return value;
//   }
//   export function init(value) { angleInitial = value; }
//
// Unlike parseAudioReactiveScaleConfig, the constants are LITERALS in the JS
// source (no scriptProperties indirection), so we extract them with cheap
// substring searches.  Negative K and the surrounding +/- operator are both
// honoured; the final multiplier stored on the config is the signed value
// such that  value.z = baseAngleZ + multiplier * smoothValue.
inline std::optional<AudioReactiveAnglesZ> parseAudioReactiveAnglesZScript(
    const JSON& parent, const char* key, const glm::vec3& def) {
    const auto it = parent.find(key);
    if (it == parent.end() || !it->is_object()) return std::nullopt;
    const auto scriptIt = it->find("script");
    if (scriptIt == it->end() || !scriptIt->is_string()) return std::nullopt;

    const std::string script = scriptIt->get<std::string>();
    if (script.find("registerAudioBuffers") == std::string::npos) return std::nullopt;
    if (script.find("audioBuffer.average") == std::string::npos) return std::nullopt;
    if (script.find("value.z") == std::string::npos) return std::nullopt;
    if (script.find("angleInitial") == std::string::npos) return std::nullopt;

    auto findLiteralAfter = [&](const std::string& needle) -> std::optional<std::string> {
        const auto pos = script.find(needle);
        if (pos == std::string::npos) return std::nullopt;
        size_t cursor = pos + needle.size();
        // Skip whitespace and an optional '=' (so the same helper works for
        // `Math.max(MIN,` style call args by passing "Math.max(" as needle).
        while (cursor < script.size() && (script[cursor] == ' ' || script[cursor] == '\t' ||
                                          script[cursor] == '=' || script[cursor] == '(')) {
            ++cursor;
        }
        const size_t start = cursor;
        while (cursor < script.size() &&
               (std::isdigit((unsigned char)script[cursor]) || script[cursor] == '.' ||
                script[cursor] == '-' || script[cursor] == '+' || script[cursor] == 'e' ||
                script[cursor] == 'E')) {
            ++cursor;
        }
        if (cursor == start) return std::nullopt;
        return script.substr(start, cursor - start);
    };

    auto parseInt = [](const std::string& s, int fallback) -> int {
        try { return (int)std::stol(s); } catch (...) { return fallback; }
    };
    auto parseFloat = [](const std::string& s, float fallback) -> float {
        try { return std::stof(s); } catch (...) { return fallback; }
    };

    AudioReactiveAnglesZ cfg;
    if (auto v = findLiteralAfter("frequencyResolution")) {
        const int res = parseInt(*v, 16);
        cfg.frequencyResolution = (res == 32 || res == 64) ? res : 16;
    }
    if (auto v = findLiteralAfter("sourceFrequency")) {
        cfg.frequency = std::clamp(parseInt(*v, 0), 0, cfg.frequencyResolution - 1);
    }
    if (auto v = findLiteralAfter("smoothingRate")) {
        cfg.smoothing = std::max(0.0f, parseFloat(*v, 1.0f));
    }
    if (auto v = findLiteralAfter("Math.max")) {
        cfg.smoothMin = parseFloat(*v, 0.0f);
    }
    if (auto v = findLiteralAfter("Math.min")) {
        cfg.smoothMax = parseFloat(*v, 1000.0f);
    }
    cfg.smoothValue = cfg.smoothMin;

    // Extract  value.z = angleInitial.z <op> (smoothValue * K)
    {
        const auto pos = script.find("value.z");
        if (pos == std::string::npos) return std::nullopt;
        // operator after `angleInitial.z`
        const auto opPos = script.find("angleInitial.z", pos);
        if (opPos == std::string::npos) return std::nullopt;
        size_t cur = opPos + std::string("angleInitial.z").size();
        while (cur < script.size() && (script[cur] == ' ' || script[cur] == '\t')) ++cur;
        char op = '+';
        if (cur < script.size() && (script[cur] == '+' || script[cur] == '-')) {
            op = script[cur];
            ++cur;
        }
        // find the smoothValue * K factor
        const auto mulPos = script.find("smoothValue", cur);
        if (mulPos == std::string::npos) return std::nullopt;
        size_t star = script.find('*', mulPos);
        if (star == std::string::npos) return std::nullopt;
        size_t numStart = star + 1;
        while (numStart < script.size() && (script[numStart] == ' ' || script[numStart] == '\t')) ++numStart;
        size_t numEnd = numStart;
        while (numEnd < script.size() &&
               (std::isdigit((unsigned char)script[numEnd]) || script[numEnd] == '.' ||
                script[numEnd] == '-' || script[numEnd] == '+' || script[numEnd] == 'e' ||
                script[numEnd] == 'E')) {
            ++numEnd;
        }
        if (numEnd == numStart) return std::nullopt;
        const float k = parseFloat(script.substr(numStart, numEnd - numStart), 0.0f);
        cfg.multiplier = (op == '-') ? -k : k;
    }

    // Capture the static `value:` (angleInitial.z) — radians vec3.
    if (auto base = parseSettingVec3Value(*it, def)) {
        cfg.baseAngleZ = base->z;
    } else {
        cfg.baseAngleZ = def.z;
    }
    return cfg;
}

// Mumu-style scalar-output audio script, used for `audioamount` overrides on
// effect-pass constantshadervalues:
//   let frequencyResolution = 16; let sourceFrequency = N; let smoothingRate = R;
//   var smoothValue = INIT;
//   export function update(value) {
//       let audioDelta = audioBuffer.average[sourceFrequency] - smoothValue;
//       smoothValue += audioDelta * engine.frametime * smoothingRate;
//       smoothValue = Math.min(MAX, smoothValue);   // (Math.max(MIN, …) is optional)
//       value = (smoothValue * K);
//       return value;
//   }
// The output is a scalar — no `.z` projection.  Returns the binding with the
// initial smoothValue already loaded so the first frame is consistent with
// what the script's `var smoothValue = INIT` would produce before any audio
// arrives.
inline bool isScriptIdentChar(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c == '$';
}

inline std::optional<size_t> findBareValueAssignment(const std::string& script) {
    size_t pos = 0;
    while ((pos = script.find("value", pos)) != std::string::npos) {
        const bool leftOk = (pos == 0) || !isScriptIdentChar(script[pos - 1]);
        size_t cursor = pos + std::string("value").size();
        const bool rightIdentOk = (cursor >= script.size()) || !isScriptIdentChar(script[cursor]);
        if (!leftOk || !rightIdentOk) {
            pos += std::string("value").size();
            continue;
        }

        while (cursor < script.size() && (script[cursor] == ' ' || script[cursor] == '\t' ||
                                          script[cursor] == '\r' || script[cursor] == '\n')) {
            ++cursor;
        }
        if (cursor < script.size() && script[cursor] == '=') {
            const char next = (cursor + 1 < script.size()) ? script[cursor + 1] : '\0';
            if (next != '=' && next != '>') return cursor;
        }
        pos += std::string("value").size();
    }
    return std::nullopt;
}

inline std::optional<AudioReactiveScalar> parseAudioReactiveScalarScript(const JSON& node) {
    if (!node.is_object()) return std::nullopt;
    const auto scriptIt = node.find("script");
    if (scriptIt == node.end() || !scriptIt->is_string()) return std::nullopt;

    const std::string script = scriptIt->get<std::string>();
    if (script.find("registerAudioBuffers") == std::string::npos) return std::nullopt;
    if (script.find("audioBuffer.average") == std::string::npos) return std::nullopt;
    // Must be a scalar-output script — angles scripts use `value.z = …`, which
    // we route through parseAudioReactiveAnglesZScript instead.
    if (script.find("value.z") != std::string::npos) return std::nullopt;
    // The scalar-output preset assigns to bare `value` (no `.z` / `.x` / `.y`).
    // Require at least one such assignment to avoid false positives on more
    // elaborate scripts that return a struct or do per-component math.
    const auto valueAssignment = findBareValueAssignment(script);
    if (!valueAssignment) return std::nullopt;

    auto findLiteralAfter = [&](const std::string& needle) -> std::optional<std::string> {
        const auto pos = script.find(needle);
        if (pos == std::string::npos) return std::nullopt;
        size_t cursor = pos + needle.size();
        while (cursor < script.size() && (script[cursor] == ' ' || script[cursor] == '\t' ||
                                          script[cursor] == '=' || script[cursor] == '(')) {
            ++cursor;
        }
        const size_t start = cursor;
        while (cursor < script.size() &&
               (std::isdigit((unsigned char)script[cursor]) || script[cursor] == '.' ||
                script[cursor] == '-' || script[cursor] == '+' || script[cursor] == 'e' ||
                script[cursor] == 'E')) {
            ++cursor;
        }
        if (cursor == start) return std::nullopt;
        return script.substr(start, cursor - start);
    };
    auto parseInt = [](const std::string& s, int fallback) -> int {
        try { return (int)std::stol(s); } catch (...) { return fallback; }
    };
    auto parseFloat = [](const std::string& s, float fallback) -> float {
        try { return std::stof(s); } catch (...) { return fallback; }
    };

    AudioReactiveScalar cfg;
    if (auto v = findLiteralAfter("frequencyResolution")) {
        const int res = parseInt(*v, 16);
        cfg.frequencyResolution = (res == 32 || res == 64) ? res : 16;
    }
    if (auto v = findLiteralAfter("sourceFrequency")) {
        cfg.frequency = std::clamp(parseInt(*v, 0), 0, cfg.frequencyResolution - 1);
    }
    if (auto v = findLiteralAfter("smoothingRate")) {
        cfg.smoothing = std::max(0.0f, parseFloat(*v, 1.0f));
    }
    // Math.max(MIN, smoothValue) — optional in this preset.
    if (auto v = findLiteralAfter("Math.max")) {
        cfg.smoothMin = parseFloat(*v, cfg.smoothMin);
    }
    // Math.min(MAX, smoothValue) — typically present (the script caps the
    // smoothed value so it can decay back as audio fades).
    if (auto v = findLiteralAfter("Math.min")) {
        cfg.smoothMax = parseFloat(*v, cfg.smoothMax);
    }
    if (auto v = findLiteralAfter("var smoothValue")) {
        cfg.smoothValue = parseFloat(*v, 0.0f);
    }

    // Multiplier: `value = (smoothValue * K)` — capture K as signed float.
    {
        const auto mulPos = script.find("smoothValue", *valueAssignment);
        if (mulPos == std::string::npos) return std::nullopt;
        const auto star = script.find('*', mulPos);
        if (star == std::string::npos) return std::nullopt;
        size_t numStart = star + 1;
        while (numStart < script.size() && (script[numStart] == ' ' || script[numStart] == '\t')) ++numStart;
        size_t numEnd = numStart;
        while (numEnd < script.size() &&
               (std::isdigit((unsigned char)script[numEnd]) || script[numEnd] == '.' ||
                script[numEnd] == '-' || script[numEnd] == '+' || script[numEnd] == 'e' ||
                script[numEnd] == 'E')) {
            ++numEnd;
        }
        if (numEnd == numStart) return std::nullopt;
        cfg.multiplier = parseFloat(script.substr(numStart, numEnd - numStart), 1.0f);
    }
    return cfg;
}

}  // namespace SceneRuntime
