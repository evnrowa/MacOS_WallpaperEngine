#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

namespace WallpaperEngine::Assets {
class AssetLocator;
}

namespace SceneRuntime {

enum ShaderRuntimeDependency : uint32_t {
    ShaderRuntimeDependencyNone = 0,
    ShaderRuntimeDependencyTime = 1u << 0,
    ShaderRuntimeDependencyFrameTime = 1u << 1,
    ShaderRuntimeDependencyAudio = 1u << 2,
    ShaderRuntimeDependencyPointer = 1u << 3,
    ShaderRuntimeDependencyTextureInput = 1u << 4,
};

std::map<std::string, int> loadShaderComboDefaults(
    const std::string& shaderName,
    WallpaperEngine::Assets::AssetLocator& assets);

// Default-off profiling metadata for R8. This is deliberately a conservative
// lexical classification of the authored shader sources, not a claim that a
// referenced uniform changes every frame.
uint32_t loadShaderRuntimeDependencyMask(
    const std::string& shaderName,
    WallpaperEngine::Assets::AssetLocator& assets);

} // namespace SceneRuntime
