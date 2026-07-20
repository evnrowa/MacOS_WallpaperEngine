#pragma once

#include <cstdint>
#include <string>

namespace WallpaperEngine::Assets {
class AssetLocator;
}

namespace SceneRuntime {

struct SceneRuntime;

struct PuppetEffectDomainAuditOptions {
    uint32_t guardX = 0;
    uint32_t guardY = 0;
    bool includeIslands = true;
};

[[nodiscard]] std::string dumpPuppetEffectDomainAuditJson(
    const SceneRuntime& scene,
    WallpaperEngine::Assets::AssetLocator& assets,
    const PuppetEffectDomainAuditOptions& options = {});

}  // namespace SceneRuntime
