#pragma once

// Cached environment-flag parsing. Environment variables do not change at runtime,
// so every name is read through getenv() once and memoized. Pulled out of
// SceneRendererHelpers.h so any TU can parse SCENE_* options without dragging in the
// renderer/Metal/JSON surface of that header.

#include <cstdlib>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "SceneRuntime/SceneEnv.h"  // envFlagValue

namespace SceneRuntime {

// Transparent hash/equal so the name->value caches can be probed with a
// std::string_view or const char* without allocating a std::string key.
struct TransparentStringHash {
    using is_transparent = void;

    size_t operator()(std::string_view value) const noexcept {
        return std::hash<std::string_view>{}(value);
    }

    size_t operator()(const std::string& value) const noexcept {
        return (*this)(std::string_view(value));
    }

    size_t operator()(const char* value) const noexcept {
        return (*this)(std::string_view(value ? value : ""));
    }
};

struct TransparentStringEqual {
    using is_transparent = void;

    bool operator()(std::string_view lhs, std::string_view rhs) const noexcept {
        return lhs == rhs;
    }

    bool operator()(const std::string& lhs, const std::string& rhs) const noexcept {
        return lhs == rhs;
    }

    bool operator()(const std::string& lhs, std::string_view rhs) const noexcept {
        return std::string_view(lhs) == rhs;
    }

    bool operator()(std::string_view lhs, const std::string& rhs) const noexcept {
        return lhs == std::string_view(rhs);
    }
};

// Cached getenv: environment variables don't change at runtime, so read once.
inline const char* cachedGetenv(const char* name) {
    static std::unordered_map<const char*, const char*> s_ptrCache;
    auto pit = s_ptrCache.find(name);
    if (pit != s_ptrCache.end()) return pit->second;

    static std::unordered_map<std::string, const char*, TransparentStringHash, TransparentStringEqual> s_cache;
    auto it = s_cache.find(std::string_view(name));
    if (it != s_cache.end()) {
        s_ptrCache.emplace(name, it->second);
        return it->second;
    }
    const char* val = ::getenv(name);
    s_cache.emplace(name, val);
    s_ptrCache.emplace(name, val);
    return val;
}

inline bool cacheDebugEnabled() {
    static const bool s_val = [] {
        const char* s = cachedGetenv("SCENE_CACHE_DEBUG");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    return s_val;
}

inline bool envFlag(const char* name, bool defaultValue) {
    static std::unordered_map<const char*, bool> s_ptrCache;
    auto pit = s_ptrCache.find(name);
    if (pit != s_ptrCache.end()) return pit->second;

    static std::unordered_map<std::string, bool, TransparentStringHash, TransparentStringEqual> s_cache;
    auto it = s_cache.find(std::string_view(name));
    if (it != s_cache.end()) {
        s_ptrCache.emplace(name, it->second);
        return it->second;
    }
    const char* s = cachedGetenv(name);
    bool val = envFlagValue(s, defaultValue);
    s_cache.emplace(name, val);
    s_ptrCache.emplace(name, val);
    return val;
}

inline std::optional<int> envInt(const char* name) {
    // Use a pair<bool,int> to avoid std::optional in unordered_map (no hash).
    static std::unordered_map<const char*, std::pair<bool,int>> s_ptrCache;
    auto pit = s_ptrCache.find(name);
    if (pit != s_ptrCache.end()) {
        return pit->second.first ? std::optional<int>(pit->second.second) : std::nullopt;
    }

    static std::unordered_map<std::string, std::pair<bool,int>, TransparentStringHash, TransparentStringEqual> s_cache;
    auto it = s_cache.find(std::string_view(name));
    if (it != s_cache.end()) {
        s_ptrCache.emplace(name, it->second);
        return it->second.first ? std::optional<int>(it->second.second) : std::nullopt;
    }
    const char* s = cachedGetenv(name);
    std::pair<bool,int> result{false, 0};
    if (s && *s) {
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end && *end == '\0') result = {true, (int)v};
    }
    s_cache.emplace(name, result);
    s_ptrCache.emplace(name, result);
    return result.first ? std::optional<int>(result.second) : std::nullopt;
}

}  // namespace SceneRuntime
