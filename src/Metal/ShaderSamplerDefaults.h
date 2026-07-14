#pragma once

// Sampler default-name normalization helpers: strip the materials/ prefix + image extension,
// lower-case, and detect runtime render-target names. Pure string logic pulled out of
// WEEffectPipelineCache.mm.

#include <algorithm>
#include <cctype>
#include <string>

namespace Metal {

inline std::string stripSamplerDefaultName(const std::string& s) {
    if (s.empty()) return s;
    std::string out = s;
    constexpr char kPrefix[] = "materials/";
    constexpr size_t kPrefixLen = sizeof(kPrefix) - 1;
    if (out.compare(0, kPrefixLen, kPrefix) == 0) {
        out = out.substr(kPrefixLen);
    }
    const std::string exts[] = {".png", ".jpg", ".jpeg"};
    for (const auto& ext : exts) {
        if (out.size() >= ext.size() && out.compare(out.size() - ext.size(), ext.size(), ext) == 0) {
            out.resize(out.size() - ext.size());
            break;
        }
    }
    return out;
}

inline std::string normalizeSamplerDefaultName(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

inline bool samplerDefaultIsRtName(const std::string& s) {
    return s.rfind("_rt_", 0) == 0 || s.rfind("_alias_", 0) == 0;
}

}  // namespace Metal
