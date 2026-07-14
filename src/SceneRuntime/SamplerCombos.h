#pragma once

// Parse sampler-combo / mode metadata out of GLSL shader source. WE encodes
// per-texture info as a trailing JSON comment on each
//     uniform sampler2D g_TextureN;   // { "combo": "...", "mode": "flowmask", ... }
// line; these helpers scan that source and map texture slots to combos/modes.
// Pulled out of SceneRendererHelpers.h so shader-metadata parsing is reusable without
// the renderer/Metal surface.

#include <cstring>
#include <map>
#include <set>
#include <string>

#include <nlohmann/json.hpp>

namespace SceneRuntime {

inline std::map<int, std::string> parseSamplerModes(const std::string& src) {
    std::map<int, std::string> out;
    size_t start = 0;
    while (true) {
        size_t end = src.find('\n', start);
        if (end == std::string::npos) end = src.size();
        std::string line = src.substr(start, end - start);
        const auto uPos = line.find("uniform ");
        const auto cPos = line.find("//");
        const auto semi = line.find(';');
        if (uPos != std::string::npos && cPos != std::string::npos && semi != std::string::npos && semi < cPos) {
            const auto lastSpace = line.find_last_of(' ', semi);
            if (lastSpace != std::string::npos) {
                std::string uname = line.substr(lastSpace + 1, semi - (lastSpace + 1));
                if (uname.rfind("g_Texture", 0) == 0) {
                    int slot = -1;
                    try { slot = std::stoi(uname.substr(strlen("g_Texture"))); } catch (...) { slot = -1; }
                    if (slot >= 0 && slot < 16) {
                        std::string jsonText = line.substr(cPos + 2);
                        try {
                            auto j = nlohmann::json::parse(jsonText);
                            if (j.is_object() && j.contains("mode") && j["mode"].is_string()) {
                                out[slot] = j["mode"].get<std::string>();
                            }
                        } catch (...) {}
                    }
                }
            }
        }
        if (end >= src.size()) break;
        start = end + 1;
    }
    return out;
}

inline std::set<int> parseFlowmaskSlots(const std::string& src) {
    std::set<int> out;
    for (const auto& [slot, mode] : parseSamplerModes(src)) {
        if (mode == "flowmask") out.insert(slot);
    }
    return out;
}

// Legacy scene exports commonly place an opacity mask in texture slot 1 even
// when the shader's MASK sampler lives in slot 2/3. That export convention is
// not applicable when slot 1 has an explicit data role such as a depth map,
// flow map, or normal map: moving it would disconnect the shader's real input.
inline bool samplerModeAllowsLegacyOpacityMaskRemap(const std::string& mode) {
    return mode.empty() || mode == "opacitymask";
}

inline std::map<std::string, int> parseSamplerComboSlots(const std::string& src) {
    std::map<std::string, int> out;
    size_t start = 0;
    while (true) {
        size_t end = src.find('\n', start);
        if (end == std::string::npos) end = src.size();
        std::string line = src.substr(start, end - start);

        const auto uPos = line.find("uniform ");
        const auto cPos = line.find("//");
        const auto semi = line.find(';');
        if (uPos != std::string::npos && cPos != std::string::npos && semi != std::string::npos && semi < cPos) {
            const auto lastSpace = line.find_last_of(' ', semi);
            if (lastSpace != std::string::npos) {
                std::string uname = line.substr(lastSpace + 1, semi - (lastSpace + 1));
                if (uname.rfind("g_Texture", 0) == 0) {
                    int slot = -1;
                    try {
                        slot = std::stoi(uname.substr(strlen("g_Texture")));
                    } catch (...) {
                        slot = -1;
                    }
                    if (slot >= 0 && slot < 16) {
                        std::string jsonText = line.substr(cPos + 2);
                        try {
                            auto j = nlohmann::json::parse(jsonText);
                            if (j.is_object() && j.contains("combo") && j["combo"].is_string()) {
                                out[j["combo"].get<std::string>()] = slot;
                            }
                        } catch (...) {
                        }
                    }
                }
            }
        }

        if (end >= src.size()) break;
        start = end + 1;
    }
    return out;
}

}  // namespace SceneRuntime
