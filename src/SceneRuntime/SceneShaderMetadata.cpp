#include "SceneShaderMetadata.h"

#include <cmath>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <sstream>
#include <string_view>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "WallpaperEngine/Assets/AssetLocator.h"

namespace SceneRuntime {
namespace {

void parseComboDefaultsFromSource(const std::string& source, std::map<std::string, int>& out) {
    size_t start = 0;
    while (start <= source.size()) {
        size_t end = source.find('\n', start);
        if (end == std::string::npos) end = source.size();
        const std::string_view line(source.data() + start, end - start);

        constexpr std::string_view kPrefix = "// [COMBO] ";
        const size_t comboPos = line.find(kPrefix);
        if (comboPos != std::string_view::npos) {
            const std::string jsonText(line.substr(comboPos + kPrefix.size()));
            try {
                const auto j = nlohmann::json::parse(jsonText);
                if (j.is_object() && j.contains("combo") && j["combo"].is_string()) {
                    int defaultValue = 0;
                    if (j.contains("default")) {
                        const auto& def = j["default"];
                        if (def.is_number_integer() || def.is_number_unsigned()) {
                            defaultValue = def.get<int>();
                        } else if (def.is_number_float()) {
                            defaultValue = (int)std::lround(def.get<double>());
                        } else if (def.is_boolean()) {
                            defaultValue = def.get<bool>() ? 1 : 0;
                        }
                    }
                    out.emplace(j["combo"].get<std::string>(), defaultValue);
                }
            } catch (...) {
            }
        }

        if (end >= source.size()) break;
        start = end + 1;
    }
}

std::string safeShaderSource(
    WallpaperEngine::Assets::AssetLocator& assets,
    const std::string& shaderName,
    bool vertex) {
    try {
        return vertex ? assets.vertexShader(shaderName)
                      : assets.fragmentShader(shaderName);
    } catch (...) {
        return {};
    }
}

bool sourceContainsAny(const std::string& source,
                       std::initializer_list<std::string_view> tokens) {
    for (const auto token : tokens) {
        if (source.find(token) != std::string::npos) return true;
    }
    return false;
}

// Uniform declarations describe what the runtime may bind, not what the
// compiled pass actually consumes.  Ignore declaration-only references so a
// shader such as effects/444 (which declares g_Time but never reads it) is not
// reported as time-dependent.  This remains deliberately lexical: the audit
// is a cheap candidate filter, not a replacement for compiler IR analysis.
std::string sourceWithoutUniformDeclarations(const std::string& source) {
    std::string filtered;
    filtered.reserve(source.size());
    size_t start = 0;
    while (start <= source.size()) {
        size_t end = source.find('\n', start);
        if (end == std::string::npos) end = source.size();
        std::string_view line(source.data() + start, end - start);
        if (const size_t comment = line.find("//"); comment != std::string_view::npos) {
            line = line.substr(0, comment);
        }
        const size_t first = line.find_first_not_of(" \t\r");
        const bool declaration = first != std::string_view::npos &&
                                 line.substr(first).starts_with("uniform ");
        if (!declaration) {
            filtered.append(line.data(), line.size());
            filtered.push_back('\n');
        }
        if (end >= source.size()) break;
        start = end + 1;
    }
    return filtered;
}

uint32_t runtimeDependencyMaskFromSource(const std::string& source) {
    const std::string executableSource = sourceWithoutUniformDeclarations(source);
    uint32_t mask = ShaderRuntimeDependencyNone;
    if (sourceContainsAny(executableSource, {"g_Time", "g_DayTime"})) {
        mask |= ShaderRuntimeDependencyTime;
    }
    if (sourceContainsAny(executableSource, {"g_Frametime", "g_FrameTime", "g_DeltaTime"})) {
        mask |= ShaderRuntimeDependencyFrameTime;
    }
    if (sourceContainsAny(executableSource, {"g_AudioSpectrum", "g_AudioSamples", "g_Audio"})) {
        mask |= ShaderRuntimeDependencyAudio;
    }
    if (sourceContainsAny(executableSource, {"g_PointerPosition", "g_PointerState", "g_Mouse",
                                             "g_Cursor"})) {
        mask |= ShaderRuntimeDependencyPointer;
    }
    if (sourceContainsAny(executableSource, {"texSample2D(", "texSample2DLod(",
                                             "texture2D(", "texture2DLod(",
                                             "texture(", "textureLod("})) {
        mask |= ShaderRuntimeDependencyTextureInput;
    }
    return mask;
}

} // namespace

std::map<std::string, int> loadShaderComboDefaults(
    const std::string& shaderName,
    WallpaperEngine::Assets::AssetLocator& assets) {
    if (shaderName.empty()) return {};

    const std::string vertexSource = safeShaderSource(assets, shaderName, true);
    const std::string fragmentSource = safeShaderSource(assets, shaderName, false);
    if (vertexSource.empty() && fragmentSource.empty()) return {};

    const std::string cacheKey =
        shaderName + "#" +
        std::to_string(std::hash<std::string>{}(vertexSource)) + "#" +
        std::to_string(std::hash<std::string>{}(fragmentSource));

    static std::mutex s_cacheMutex;
    static std::unordered_map<std::string, std::map<std::string, int>> s_cache;
    {
        std::lock_guard<std::mutex> lock(s_cacheMutex);
        if (auto it = s_cache.find(cacheKey); it != s_cache.end()) {
            return it->second;
        }
    }

    std::map<std::string, int> defaults;
    parseComboDefaultsFromSource(vertexSource, defaults);
    parseComboDefaultsFromSource(fragmentSource, defaults);

    {
        std::lock_guard<std::mutex> lock(s_cacheMutex);
        auto [it, _] = s_cache.emplace(cacheKey, defaults);
        return it->second;
    }
}

uint32_t loadShaderRuntimeDependencyMask(
    const std::string& shaderName,
    WallpaperEngine::Assets::AssetLocator& assets) {
    if (shaderName.empty()) return ShaderRuntimeDependencyNone;

    const std::string vertexSource = safeShaderSource(assets, shaderName, true);
    const std::string fragmentSource = safeShaderSource(assets, shaderName, false);
    const std::string cacheKey =
        shaderName + "#" +
        std::to_string(std::hash<std::string>{}(vertexSource)) + "#" +
        std::to_string(std::hash<std::string>{}(fragmentSource));

    static std::mutex s_dependencyCacheMutex;
    static std::unordered_map<std::string, uint32_t> s_dependencyCache;
    {
        std::lock_guard<std::mutex> lock(s_dependencyCacheMutex);
        if (auto it = s_dependencyCache.find(cacheKey); it != s_dependencyCache.end()) {
            return it->second;
        }
    }

    const uint32_t mask = runtimeDependencyMaskFromSource(vertexSource) |
                          runtimeDependencyMaskFromSource(fragmentSource);
    {
        std::lock_guard<std::mutex> lock(s_dependencyCacheMutex);
        s_dependencyCache.emplace(cacheKey, mask);
    }
    return mask;
}

} // namespace SceneRuntime
