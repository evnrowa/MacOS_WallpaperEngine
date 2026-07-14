#pragma once

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <string>

namespace WallpaperEngine {

inline std::string lowercaseTextureExtension(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

inline bool isVideoTexturePath(const std::filesystem::path& path) {
    const std::string ext = lowercaseTextureExtension(path);
    return ext == ".mp4" || ext == ".m4v" || ext == ".mov";
}

}  // namespace WallpaperEngine
