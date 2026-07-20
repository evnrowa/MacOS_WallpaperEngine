#pragma once

#include <cstdint>
#include <string>

namespace WallpaperEngine::Assets {
class AssetLocator;
}

namespace SceneRuntime {

enum class StaticMaskSupportMode : uint8_t {
    NonZero = 0,
    FlowDeviation,
};

enum class StaticMaskSupportReason : uint8_t {
    None = 0,
    Empty,
    AssetUnavailable,
    ParseFailed,
    UnsupportedFormat,
    InvalidDimensions,
    InvalidPayload,
};

[[nodiscard]] const char* staticMaskSupportReasonName(
    StaticMaskSupportReason value) noexcept;

struct StaticMaskSupport {
    bool valid = false;
    bool empty = false;
    StaticMaskSupportReason reason = StaticMaskSupportReason::AssetUnavailable;
    std::string detail;
    std::string logicalName;
    std::string resolvedLogicalPath;
    std::string sourceSha256;
    uint32_t textureWidth = 0;
    uint32_t textureHeight = 0;
    uint32_t contentWidth = 0;
    uint32_t contentHeight = 0;
    uint32_t minX = 0;
    uint32_t minY = 0;
    uint32_t maxX = 0;  // exclusive
    uint32_t maxY = 0;  // exclusive
};

[[nodiscard]] StaticMaskSupport analyzeStaticMaskSupport(
    const std::string& logicalName,
    StaticMaskSupportMode mode,
    WallpaperEngine::Assets::AssetLocator& assets);

}  // namespace SceneRuntime
