#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <string>
#include <utility>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>

namespace Metal {

struct TextureMemoryRecord {
    std::string name;
    std::string category;
    std::string pixelFormat;
    size_t estimatedBytes = 0;
    size_t width = 0;
    size_t height = 0;
    size_t depth = 1;
    size_t mipmapLevelCount = 1;
    size_t sampleCount = 1;
};

// Video conversion owns resources that are not independent Metal texture
// allocations: a CVPixelBuffer/IOSurface backing, two plane views and a cache
// object. Keep those logical-reference counts separate from physical texture
// counts so the NV12 backing is included once without adding Y + UV +
// IOSurface three times.
struct VideoResourceMemoryStats {
    size_t inFlightConversionCount = 0;
    size_t decoderSurfaceCount = 0;
    size_t decoderSurfaceEstimatedBytes = 0;
    size_t planeViewCount = 0;
    size_t planeLogicalEstimatedBytes = 0;
    size_t pixelBufferReferenceCount = 0;
    size_t textureCacheCount = 0;
    // Every distinct entry/generation/role observation retained by the
    // snapshot. This includes the representative observation for each
    // physical identity and is therefore not a duplicate-allocation count.
    size_t roleReferenceCount = 0;
    // References beyond the first observation for each physical identity.
    size_t sharedIdentityAliasCount = 0;
    size_t invalidDescriptorCount = 0;
    size_t descriptorConflictCount = 0;
    bool estimatedBytesOverflowed = false;
};

struct TextureMemoryStats {
    size_t totalTextureCount = 0;
    size_t fileTextureCount = 0;
    size_t videoTextureCount = 0;
    size_t renderTargetCount = 0;
    size_t resolveTextureCount = 0;
    size_t missingTextureCount = 0;
    size_t totalEstimatedBytes = 0;
    std::map<std::string, size_t> countByPixelFormat;
    std::map<std::string, size_t> bytesByPixelFormat;
    std::vector<TextureMemoryRecord> records;
    VideoResourceMemoryStats videoResources;
};

inline const char* pixelFormatName(MTLPixelFormat format) {
    switch (format) {
        case MTLPixelFormatInvalid: return "Invalid";
        case MTLPixelFormatA8Unorm: return "A8Unorm";
        case MTLPixelFormatR8Unorm: return "R8Unorm";
        case MTLPixelFormatR8Unorm_sRGB: return "R8Unorm_sRGB";
        case MTLPixelFormatR8Snorm: return "R8Snorm";
        case MTLPixelFormatR8Uint: return "R8Uint";
        case MTLPixelFormatR8Sint: return "R8Sint";
        case MTLPixelFormatR16Unorm: return "R16Unorm";
        case MTLPixelFormatR16Snorm: return "R16Snorm";
        case MTLPixelFormatR16Uint: return "R16Uint";
        case MTLPixelFormatR16Sint: return "R16Sint";
        case MTLPixelFormatR16Float: return "R16Float";
        case MTLPixelFormatRG8Unorm: return "RG8Unorm";
        case MTLPixelFormatRG8Unorm_sRGB: return "RG8Unorm_sRGB";
        case MTLPixelFormatRG8Snorm: return "RG8Snorm";
        case MTLPixelFormatRG8Uint: return "RG8Uint";
        case MTLPixelFormatRG8Sint: return "RG8Sint";
        case MTLPixelFormatB5G6R5Unorm: return "B5G6R5Unorm";
        case MTLPixelFormatA1BGR5Unorm: return "A1BGR5Unorm";
        case MTLPixelFormatABGR4Unorm: return "ABGR4Unorm";
        case MTLPixelFormatBGR5A1Unorm: return "BGR5A1Unorm";
        case MTLPixelFormatR32Uint: return "R32Uint";
        case MTLPixelFormatR32Sint: return "R32Sint";
        case MTLPixelFormatR32Float: return "R32Float";
        case MTLPixelFormatRG16Unorm: return "RG16Unorm";
        case MTLPixelFormatRG16Snorm: return "RG16Snorm";
        case MTLPixelFormatRG16Uint: return "RG16Uint";
        case MTLPixelFormatRG16Sint: return "RG16Sint";
        case MTLPixelFormatRG16Float: return "RG16Float";
        case MTLPixelFormatRGBA8Unorm: return "RGBA8Unorm";
        case MTLPixelFormatRGBA8Unorm_sRGB: return "RGBA8Unorm_sRGB";
        case MTLPixelFormatRGBA8Snorm: return "RGBA8Snorm";
        case MTLPixelFormatRGBA8Uint: return "RGBA8Uint";
        case MTLPixelFormatRGBA8Sint: return "RGBA8Sint";
        case MTLPixelFormatBGRA8Unorm: return "BGRA8Unorm";
        case MTLPixelFormatBGRA8Unorm_sRGB: return "BGRA8Unorm_sRGB";
        case MTLPixelFormatRGB10A2Unorm: return "RGB10A2Unorm";
        case MTLPixelFormatRGB10A2Uint: return "RGB10A2Uint";
        case MTLPixelFormatRG11B10Float: return "RG11B10Float";
        case MTLPixelFormatRGB9E5Float: return "RGB9E5Float";
        case MTLPixelFormatBGR10A2Unorm: return "BGR10A2Unorm";
        case MTLPixelFormatRG32Uint: return "RG32Uint";
        case MTLPixelFormatRG32Sint: return "RG32Sint";
        case MTLPixelFormatRG32Float: return "RG32Float";
        case MTLPixelFormatRGBA16Unorm: return "RGBA16Unorm";
        case MTLPixelFormatRGBA16Snorm: return "RGBA16Snorm";
        case MTLPixelFormatRGBA16Uint: return "RGBA16Uint";
        case MTLPixelFormatRGBA16Sint: return "RGBA16Sint";
        case MTLPixelFormatRGBA16Float: return "RGBA16Float";
        case MTLPixelFormatRGBA32Uint: return "RGBA32Uint";
        case MTLPixelFormatRGBA32Sint: return "RGBA32Sint";
        case MTLPixelFormatRGBA32Float: return "RGBA32Float";
        case MTLPixelFormatBC1_RGBA: return "BC1_RGBA";
        case MTLPixelFormatBC1_RGBA_sRGB: return "BC1_RGBA_sRGB";
        case MTLPixelFormatBC2_RGBA: return "BC2_RGBA";
        case MTLPixelFormatBC2_RGBA_sRGB: return "BC2_RGBA_sRGB";
        case MTLPixelFormatBC3_RGBA: return "BC3_RGBA";
        case MTLPixelFormatBC3_RGBA_sRGB: return "BC3_RGBA_sRGB";
        case MTLPixelFormatBC4_RUnorm: return "BC4_RUnorm";
        case MTLPixelFormatBC4_RSnorm: return "BC4_RSnorm";
        case MTLPixelFormatBC5_RGUnorm: return "BC5_RGUnorm";
        case MTLPixelFormatBC5_RGSnorm: return "BC5_RGSnorm";
        case MTLPixelFormatBC6H_RGBFloat: return "BC6H_RGBFloat";
        case MTLPixelFormatBC6H_RGBUfloat: return "BC6H_RGBUfloat";
        case MTLPixelFormatBC7_RGBAUnorm: return "BC7_RGBAUnorm";
        case MTLPixelFormatBC7_RGBAUnorm_sRGB: return "BC7_RGBAUnorm_sRGB";
        case MTLPixelFormatDepth32Float: return "Depth32Float";
        case MTLPixelFormatStencil8: return "Stencil8";
        case MTLPixelFormatDepth24Unorm_Stencil8: return "Depth24Unorm_Stencil8";
        case MTLPixelFormatDepth32Float_Stencil8: return "Depth32Float_Stencil8";
        default: return "Other";
    }
}

inline bool compressedBlockInfo(MTLPixelFormat format, size_t& bytesPerBlock) {
    switch (format) {
        case MTLPixelFormatBC1_RGBA:
        case MTLPixelFormatBC1_RGBA_sRGB:
        case MTLPixelFormatBC4_RUnorm:
        case MTLPixelFormatBC4_RSnorm:
            bytesPerBlock = 8;
            return true;
        case MTLPixelFormatBC2_RGBA:
        case MTLPixelFormatBC2_RGBA_sRGB:
        case MTLPixelFormatBC3_RGBA:
        case MTLPixelFormatBC3_RGBA_sRGB:
        case MTLPixelFormatBC5_RGUnorm:
        case MTLPixelFormatBC5_RGSnorm:
        case MTLPixelFormatBC6H_RGBFloat:
        case MTLPixelFormatBC6H_RGBUfloat:
        case MTLPixelFormatBC7_RGBAUnorm:
        case MTLPixelFormatBC7_RGBAUnorm_sRGB:
            bytesPerBlock = 16;
            return true;
        default:
            bytesPerBlock = 0;
            return false;
    }
}

inline size_t bytesPerPixel(MTLPixelFormat format) {
    switch (format) {
        case MTLPixelFormatA8Unorm:
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatR8Unorm_sRGB:
        case MTLPixelFormatR8Snorm:
        case MTLPixelFormatR8Uint:
        case MTLPixelFormatR8Sint:
        case MTLPixelFormatStencil8:
            return 1;
        case MTLPixelFormatR16Unorm:
        case MTLPixelFormatR16Snorm:
        case MTLPixelFormatR16Uint:
        case MTLPixelFormatR16Sint:
        case MTLPixelFormatR16Float:
        case MTLPixelFormatRG8Unorm:
        case MTLPixelFormatRG8Unorm_sRGB:
        case MTLPixelFormatRG8Snorm:
        case MTLPixelFormatRG8Uint:
        case MTLPixelFormatRG8Sint:
        case MTLPixelFormatB5G6R5Unorm:
        case MTLPixelFormatA1BGR5Unorm:
        case MTLPixelFormatABGR4Unorm:
        case MTLPixelFormatBGR5A1Unorm:
            return 2;
        case MTLPixelFormatR32Uint:
        case MTLPixelFormatR32Sint:
        case MTLPixelFormatR32Float:
        case MTLPixelFormatRG16Unorm:
        case MTLPixelFormatRG16Snorm:
        case MTLPixelFormatRG16Uint:
        case MTLPixelFormatRG16Sint:
        case MTLPixelFormatRG16Float:
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case MTLPixelFormatRGBA8Snorm:
        case MTLPixelFormatRGBA8Uint:
        case MTLPixelFormatRGBA8Sint:
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatBGRA8Unorm_sRGB:
        case MTLPixelFormatRGB10A2Unorm:
        case MTLPixelFormatRGB10A2Uint:
        case MTLPixelFormatRG11B10Float:
        case MTLPixelFormatRGB9E5Float:
        case MTLPixelFormatBGR10A2Unorm:
        case MTLPixelFormatDepth32Float:
        case MTLPixelFormatDepth24Unorm_Stencil8:
            return 4;
        case MTLPixelFormatRG32Uint:
        case MTLPixelFormatRG32Sint:
        case MTLPixelFormatRG32Float:
        case MTLPixelFormatRGBA16Unorm:
        case MTLPixelFormatRGBA16Snorm:
        case MTLPixelFormatRGBA16Uint:
        case MTLPixelFormatRGBA16Sint:
        case MTLPixelFormatRGBA16Float:
        case MTLPixelFormatDepth32Float_Stencil8:
            return 8;
        case MTLPixelFormatRGBA32Uint:
        case MTLPixelFormatRGBA32Sint:
        case MTLPixelFormatRGBA32Float:
            return 16;
        default:
            return 4;
    }
}

inline size_t estimateTextureBytes(id<MTLTexture> texture) {
    if (!texture) return 0;

    const MTLPixelFormat format = texture.pixelFormat;
    const size_t levels = std::max<size_t>(1, (size_t)texture.mipmapLevelCount);
    const size_t arrayLength = std::max<size_t>(1, (size_t)texture.arrayLength);
    const size_t samples = std::max<size_t>(1, (size_t)texture.sampleCount);

    size_t bytes = 0;
    size_t bytesPerBlock = 0;
    const bool isCompressed = compressedBlockInfo(format, bytesPerBlock);
    for (size_t level = 0; level < levels; ++level) {
        const size_t w = std::max<size_t>(1, (size_t)texture.width >> level);
        const size_t h = std::max<size_t>(1, (size_t)texture.height >> level);
        const size_t d = std::max<size_t>(1, (size_t)texture.depth >> level);
        if (isCompressed) {
            const size_t blocksX = (w + 3) / 4;
            const size_t blocksY = (h + 3) / 4;
            bytes += blocksX * blocksY * d * bytesPerBlock * arrayLength * samples;
        } else {
            bytes += w * h * d * bytesPerPixel(format) * arrayLength * samples;
        }
    }
    return bytes;
}

inline void recordTextureMemory(TextureMemoryStats& stats,
                                id<MTLTexture> texture,
                                const std::string& name = {},
                                const std::string& category = {}) {
    if (!texture) return;
    const std::string format = pixelFormatName(texture.pixelFormat);
    const size_t bytes = estimateTextureBytes(texture);
    stats.totalTextureCount += 1;
    stats.totalEstimatedBytes += bytes;
    stats.countByPixelFormat[format] += 1;
    stats.bytesByPixelFormat[format] += bytes;
    if (!name.empty()) {
        TextureMemoryRecord record;
        record.name = name;
        record.category = category;
        record.pixelFormat = format;
        record.estimatedBytes = bytes;
        record.width = std::max<size_t>(1, (size_t)texture.width);
        record.height = std::max<size_t>(1, (size_t)texture.height);
        record.depth = std::max<size_t>(1, (size_t)texture.depth);
        record.mipmapLevelCount = std::max<size_t>(1, (size_t)texture.mipmapLevelCount);
        record.sampleCount = std::max<size_t>(1, (size_t)texture.sampleCount);
        stats.records.push_back(std::move(record));
    }
}

inline double bytesToMiB(size_t bytes) {
    return (double)bytes / (1024.0 * 1024.0);
}

} // namespace Metal

#endif
