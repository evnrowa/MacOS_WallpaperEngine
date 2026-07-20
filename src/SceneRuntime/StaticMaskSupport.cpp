#include "StaticMaskSupport.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "EffectOptimization/EffectSourceIdentity.h"
#include "WallpaperEngine/Assets/AssetLocator.h"
#include "WallpaperEngine/Data/Assets/Texture.h"
#include "WallpaperEngine/Data/Parsers/TextureParser.h"

namespace SceneRuntime {
namespace {

using Texture = WallpaperEngine::Data::Assets::Texture;
using TextureFormat = WallpaperEngine::Data::Assets::TextureFormat;
using Mipmap = WallpaperEngine::Data::Assets::Mipmap;

std::vector<std::filesystem::path> candidatesFor(const std::string& name) {
    std::vector<std::filesystem::path> result;
    const std::filesystem::path path(name);
    result.push_back(path);
    const bool hasTex = path.has_extension() && path.extension() == ".tex";
    if (!hasTex) result.emplace_back(name + ".tex");
    const bool alreadyMaterials = path.begin() != path.end() &&
                                  *path.begin() == "materials";
    if (!alreadyMaterials) {
        result.push_back(std::filesystem::path("materials") / path);
        if (!hasTex) {
            result.push_back(std::filesystem::path("materials") /
                             std::filesystem::path(name + ".tex"));
        }
    }
    return result;
}

bool envEnabled(const char* name) {
    const char* value = std::getenv(name);
    return value && value[0] == '1' && value[1] == '\0';
}

uint8_t threshold() {
    const char* value = std::getenv("SCENE_MASK_BOUNDS_THRESHOLD");
    if (!value) return 1;
    const int parsed = std::atoi(value);
    return parsed >= 0 && parsed <= 255 ? static_cast<uint8_t>(parsed) : 1;
}

StaticMaskSupport fail(const std::string& name,
                       StaticMaskSupportReason reason,
                       std::string detail) {
    StaticMaskSupport result;
    result.logicalName = name;
    result.reason = reason;
    result.detail = std::move(detail);
    return result;
}

}  // namespace

const char* staticMaskSupportReasonName(StaticMaskSupportReason value) noexcept {
    switch (value) {
        case StaticMaskSupportReason::None: return "none";
        case StaticMaskSupportReason::Empty: return "empty";
        case StaticMaskSupportReason::AssetUnavailable: return "asset-unavailable";
        case StaticMaskSupportReason::ParseFailed: return "parse-failed";
        case StaticMaskSupportReason::UnsupportedFormat: return "unsupported-format";
        case StaticMaskSupportReason::InvalidDimensions: return "invalid-dimensions";
        case StaticMaskSupportReason::InvalidPayload: return "invalid-payload";
    }
    return "unknown";
}

StaticMaskSupport analyzeStaticMaskSupport(
    const std::string& logicalName,
    StaticMaskSupportMode mode,
    WallpaperEngine::Assets::AssetLocator& assets) {
    if (logicalName.empty()) {
        return fail(logicalName, StaticMaskSupportReason::AssetUnavailable,
                    "empty mask name");
    }

    std::string bytes;
    std::filesystem::path resolved;
    for (const auto& candidate : candidatesFor(logicalName)) {
        try {
            bytes = assets.readString(candidate);
        } catch (...) {
            bytes.clear();
        }
        if (!bytes.empty()) {
            resolved = candidate;
            break;
        }
    }
    if (bytes.empty()) {
        return fail(logicalName, StaticMaskSupportReason::AssetUnavailable,
                    "no .tex candidate resolved");
    }

    std::unique_ptr<Texture> texture;
    try {
        auto stream = std::make_shared<std::istringstream>(bytes, std::ios::binary);
        WallpaperEngine::Data::Utils::BinaryReader reader(stream);
        WallpaperEngine::Data::Parsers::TextureParseOptions options;
        options.mipmapRetention =
            WallpaperEngine::Data::Parsers::TextureMipmapRetention::LargestPerImage;
        options.retainCompressedData = false;
        texture = WallpaperEngine::Data::Parsers::TextureParser::parse(reader, options);
    } catch (const std::exception& error) {
        return fail(logicalName, StaticMaskSupportReason::ParseFailed,
                    error.what());
    } catch (...) {
        return fail(logicalName, StaticMaskSupportReason::ParseFailed,
                    "texture parser threw");
    }
    if (!texture || texture->images.empty()) {
        return fail(logicalName, StaticMaskSupportReason::ParseFailed,
                    "texture has no images");
    }

    const Mipmap* best = nullptr;
    uint64_t bestArea = 0;
    for (const auto& [_, mipmaps] : texture->images) {
        for (const auto& mip : mipmaps) {
            if (!mip) continue;
            const uint64_t area = static_cast<uint64_t>(mip->width) * mip->height;
            if (area > bestArea) {
                bestArea = area;
                best = mip.get();
            }
        }
    }
    if (!best || best->width == 0 || best->height == 0) {
        return fail(logicalName, StaticMaskSupportReason::InvalidDimensions,
                    "largest mip is empty");
    }

    uint32_t channels = 0;
    switch (texture->format) {
        case WallpaperEngine::Data::Assets::TextureFormat_R8:
            channels = 1;
            break;
        case WallpaperEngine::Data::Assets::TextureFormat_RG88:
            channels = 2;
            break;
        case WallpaperEngine::Data::Assets::TextureFormat_RGB888:
            channels = 3;
            break;
        case WallpaperEngine::Data::Assets::TextureFormat_ARGB8888:
            channels = 4;
            break;
        default:
            return fail(logicalName, StaticMaskSupportReason::UnsupportedFormat,
                        "only raw R8/RG88/RGB888/RGBA8888 masks are audited");
    }
    const uint64_t expected = static_cast<uint64_t>(best->width) *
                              best->height * channels;
    if (!best->uncompressedData || best->uncompressedSize < 0 ||
        static_cast<uint64_t>(best->uncompressedSize) < expected) {
        return fail(logicalName, StaticMaskSupportReason::InvalidPayload,
                    "raw mask payload is smaller than declared extent");
    }

    const uint8_t* pixels = reinterpret_cast<const uint8_t*>(
        best->uncompressedData.get());
    const uint8_t activeThreshold = threshold();
    const bool inverted = envEnabled("SCENE_MASK_INVERT");
    uint32_t minX = best->width;
    uint32_t minY = best->height;
    uint32_t maxX = 0;
    uint32_t maxY = 0;
    bool any = false;
    for (uint32_t y = 0; y < best->height; ++y) {
        for (uint32_t x = 0; x < best->width; ++x) {
            const uint8_t* pixel = pixels +
                (static_cast<size_t>(y) * best->width + x) * channels;
            bool active = false;
            if (mode == StaticMaskSupportMode::FlowDeviation) {
                const int r = pixel[0];
                const int g = channels > 1 ? pixel[1] : pixel[0];
                active = std::abs(r - 127) > activeThreshold ||
                         std::abs(g - 127) > activeThreshold;
            } else {
                uint8_t value = 0;
                const uint32_t colorChannels = channels == 4 ? 3 : channels;
                for (uint32_t channel = 0; channel < colorChannels; ++channel) {
                    value = std::max(value, pixel[channel]);
                }
                active = inverted
                    ? value < static_cast<uint8_t>(255 - activeThreshold)
                    : value > activeThreshold;
            }
            if (!active) continue;
            any = true;
            minX = std::min(minX, x);
            minY = std::min(minY, y);
            maxX = std::max(maxX, x + 1);
            maxY = std::max(maxY, y + 1);
        }
    }

    StaticMaskSupport result;
    result.valid = true;
    result.empty = !any;
    result.reason = any ? StaticMaskSupportReason::None
                        : StaticMaskSupportReason::Empty;
    result.detail = any ? "exact raw level-0 support bbox"
                        : "mask has no active texel";
    result.logicalName = logicalName;
    result.resolvedLogicalPath = resolved.generic_string();
    result.sourceSha256 = EffectOptimization::sha256Bytes(bytes);
    result.textureWidth = best->width;
    result.textureHeight = best->height;
    result.contentWidth = texture->width > 0 ? texture->width : best->width;
    result.contentHeight = texture->height > 0 ? texture->height : best->height;
    if (result.contentWidth == 0 || result.contentHeight == 0) {
        return fail(logicalName, StaticMaskSupportReason::InvalidDimensions,
                    "content extent is zero");
    }
    if (any) {
        if (envEnabled("SCENE_MASK_FLIP_Y")) {
            const uint32_t flippedMin = best->height - maxY;
            const uint32_t flippedMax = best->height - minY;
            minY = flippedMin;
            maxY = flippedMax;
        }
        result.minX = minX;
        result.minY = minY;
        result.maxX = maxX;
        result.maxY = maxY;
    }
    return result;
}

}  // namespace SceneRuntime
