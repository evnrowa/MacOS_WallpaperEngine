#pragma once

// Debug-only diagnostics dumping: GPU texture probes plus PNG dumps of object render
// targets, motion-vector (RG16F) textures, and coverage. None of this runs during normal
// rendering — every entry point is gated by a SCENE_*_DUMP env flag. Moved verbatim out of
// SceneRendererHelpers.h.

#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include <glm/glm.hpp>

#include "SceneRuntime/RuntimeEnvOptions.h"
#include "WallpaperEngine/Logging/Log.h"

namespace SceneRuntime {

inline void scheduleTextureProbe(id<MTLCommandBuffer> cmd,
                                 id<MTLDevice> device,
                                 id<MTLTexture> tex,
                                 const char* tag,
                                 int sx,
                                 int sy) {
    if (!cmd || !device || !tex || !tag) return;
    const int w = (int)tex.width;
    const int h = (int)tex.height;
    if (w <= 0 || h <= 0) return;
    sx = std::max(0, std::min(w - 1, sx));
    sy = std::max(0, std::min(h - 1, sy));

    const NSUInteger bytesPerRow = 256;
    id<MTLBuffer> buf = [device newBufferWithLength:bytesPerRow options:MTLResourceStorageModeShared];
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit copyFromTexture:tex
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(sx, sy, 0)
               sourceSize:MTLSizeMake(1, 1, 1)
                 toBuffer:buf
        destinationOffset:0
   destinationBytesPerRow:bytesPerRow
 destinationBytesPerImage:bytesPerRow];
    [blit endEncoding];

    const uint64_t texW = (uint64_t)w;
    const uint64_t texH = (uint64_t)h;
    const uint64_t fmt = (uint64_t)tex.pixelFormat;
    __block id<MTLBuffer> bufBlock = buf;
    __block id<MTLTexture> texBlock = tex;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
        const uint8_t* p = (const uint8_t*)bufBlock.contents;
        if (!p) return;
        sLog.out("[INFO] probe tag=", tag,
                 " tex=", (__bridge void*)texBlock,
                 " fmt=", fmt,
                 " size=", texW, "x", texH,
                 " xy=", sx, ",", sy,
                 " px=", (uint64_t)p[0], ",", (uint64_t)p[1], ",", (uint64_t)p[2], ",", (uint64_t)p[3]);
    }];
}

inline float floatFromHalfBits(uint16_t bits) {
    const uint32_t sign = (uint32_t)(bits & 0x8000u) << 16;
    uint32_t exp = (bits >> 10) & 0x1fu;
    uint32_t mant = bits & 0x03ffu;

    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ffu;
            const uint32_t exp32 = exp + (127u - 15u);
            out = sign | (exp32 << 23) | (mant << 13);
        }
    } else if (exp == 0x1fu) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        const uint32_t exp32 = exp + (127u - 15u);
        out = sign | (exp32 << 23) | (mant << 13);
    }

    float value = 0.0f;
    std::memcpy(&value, &out, sizeof(value));
    return value;
}

inline std::string sanitizedMotionDumpLabel(std::string label) {
    if (label.empty()) label = "motion";
    for (char& ch : label) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (!std::isalnum(c) && ch != '_' && ch != '-' && ch != '.') {
            ch = '_';
        }
    }
    if (label.size() > 96) label.resize(96);
    return label;
}

inline int motionDumpLimit() {
    static const int value = [] {
        const char* s = cachedGetenv("SCENE_SHADER_MOTION_DUMP_LIMIT");
        if (!s || !s[0]) return 80;
        try {
            return std::max(1, std::min(2000, std::stoi(std::string(s))));
        } catch (...) {
            return 80;
        }
    }();
    return value;
}

inline float motionDumpScale() {
    static const float value = [] {
        const char* s = cachedGetenv("SCENE_SHADER_MOTION_DUMP_SCALE");
        if (!s || !s[0]) return 8.0f;
        try {
            return std::max(0.001f, std::min(65536.0f, std::stof(std::string(s))));
        } catch (...) {
            return 8.0f;
        }
    }();
    return value;
}

inline std::string motionDumpDirectory() {
    static const std::string value = [] {
        const char* s = cachedGetenv("SCENE_SHADER_MOTION_DUMP_DIR");
        return (s && s[0]) ? std::string(s) : std::string("/tmp/we_shader_motion");
    }();
    return value;
}

inline bool motionDumpLabelAllowed(const std::string& label) {
    const char* filter = cachedGetenv("SCENE_SHADER_MOTION_DUMP_FILTER");
    return !filter || !filter[0] || label.find(filter) != std::string::npos;
}

inline int objectRtDumpLimit() {
    static const int value = [] {
        const char* s = cachedGetenv("SCENE_DUMP_OBJECT_RT_LIMIT");
        if (!s || !s[0]) return 120;
        try {
            return std::max(1, std::min(2000, std::stoi(std::string(s))));
        } catch (...) {
            return 120;
        }
    }();
    return value;
}

inline std::string objectRtDumpDirectory() {
    static const std::string value = [] {
        const char* s = cachedGetenv("SCENE_DUMP_OBJECT_RT_DIR");
        return (s && s[0]) ? std::string(s) : std::string("/tmp/scene_object_rt");
    }();
    return value;
}

inline bool objectRtDumpFormatSupported(MTLPixelFormat pixelFormat) {
    return pixelFormat == MTLPixelFormatBGRA8Unorm ||
           pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB ||
           pixelFormat == MTLPixelFormatRGBA8Unorm ||
           pixelFormat == MTLPixelFormatRGBA8Unorm_sRGB ||
           pixelFormat == MTLPixelFormatR8Unorm;
}

inline bool writeObjectRtDumpPng(const uint8_t* src,
                                 NSUInteger width,
                                 NSUInteger height,
                                 NSUInteger bytesPerRow,
                                 MTLPixelFormat pixelFormat,
                                 const std::string& path,
                                 const std::string& label) {
    if (!src || width == 0 || height == 0 || !objectRtDumpFormatSupported(pixelFormat)) {
        return false;
    }

    const NSUInteger outBytesPerRow = width * 4;
    NSMutableData* outData = [NSMutableData dataWithLength:outBytesPerRow * height];
    if (!outData) return false;
    uint8_t* out = (uint8_t*)outData.mutableBytes;

    uint64_t nonZeroAlpha = 0;
    uint8_t minAlpha = 255;
    uint8_t maxAlpha = 0;
    for (NSUInteger y = 0; y < height; ++y) {
        const uint8_t* row = src + y * bytesPerRow;
        uint8_t* outRow = out + y * outBytesPerRow;
        for (NSUInteger x = 0; x < width; ++x) {
            const NSUInteger inputBytesPerPixel =
                pixelFormat == MTLPixelFormatR8Unorm ? 1 : 4;
            const uint8_t* px = row + x * inputBytesPerPixel;
            uint8_t b = 0;
            uint8_t g = 0;
            uint8_t r = 0;
            uint8_t a = 0;
            if (pixelFormat == MTLPixelFormatR8Unorm) {
                r = px[0];
                g = px[0];
                b = px[0];
                a = px[0];
            } else if (pixelFormat == MTLPixelFormatBGRA8Unorm ||
                pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB) {
                b = px[0];
                g = px[1];
                r = px[2];
                a = px[3];
            } else {
                r = px[0];
                g = px[1];
                b = px[2];
                a = px[3];
            }
            minAlpha = std::min(minAlpha, a);
            maxAlpha = std::max(maxAlpha, a);
            if (a != 0) nonZeroAlpha++;

            uint8_t* dst = outRow + x * 4;
            dst[0] = b;
            dst[1] = g;
            dst[2] = r;
            dst[3] = a;
        }
    }

    if (const char* rawEnv = std::getenv("SCENE_DUMP_OBJECT_RT_RAW");
        rawEnv && rawEnv[0] == '1' && rawEnv[1] == '\0') {
        const std::string rawPath = path + ".rawbgra";
        if (FILE* f = std::fopen(rawPath.c_str(), "wb")) {
            std::fwrite(out, 1, outBytesPerRow * height, f);
            std::fclose(f);
        }
    }

    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    if (!cs) return false;
    CGDataProviderRef provider =
        CGDataProviderCreateWithData(nullptr, outData.bytes, outBytesPerRow * height, nullptr);
    if (!provider) {
        CGColorSpaceRelease(cs);
        return false;
    }
    const CGBitmapInfo bmi =
        (CGBitmapInfo)((CGBitmapInfo)kCGBitmapByteOrder32Little |
                       (CGBitmapInfo)kCGImageAlphaFirst);
    CGImageRef img = CGImageCreate((size_t)width, (size_t)height,
                                  8, 32, outBytesPerRow, cs, bmi,
                                  provider, nullptr, false, kCGRenderingIntentDefault);
    if (!img) {
        CGDataProviderRelease(provider);
        CGColorSpaceRelease(cs);
        return false;
    }

    NSString* nsPath = [NSString stringWithUTF8String:path.c_str()];
    NSURL* url = [NSURL fileURLWithPath:nsPath];
    CGImageDestinationRef dst =
        CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, nullptr);
    bool ok = false;
    if (dst) {
        CGImageDestinationAddImage(dst, img, nullptr);
        ok = CGImageDestinationFinalize(dst);
        CFRelease(dst);
    }
    CGImageRelease(img);
    CGDataProviderRelease(provider);
    CGColorSpaceRelease(cs);

    sLog.out("[ObjectRTDump] ", ok ? "wrote " : "FAILED ",
             path,
             " label=", label,
             " size=", (int)width, "x", (int)height,
             " alphaNonzero=", nonZeroAlpha,
             " alphaMin=", (int)minAlpha,
             " alphaMax=", (int)maxAlpha,
             " format=", (uint64_t)pixelFormat);
    return ok;
}

inline void scheduleObjectRtDump(id<MTLCommandBuffer> cmd,
                                 id<MTLTexture> tex,
                                 std::string label) {
    if (!cmd || !tex) return;
    if (tex.sampleCount != 1) return;
    if (!objectRtDumpFormatSupported(tex.pixelFormat)) {
        static std::unordered_set<uint64_t> s_loggedFormats;
        const uint64_t key = (uint64_t)tex.pixelFormat;
        if (s_loggedFormats.insert(key).second) {
            sLog.out("[ObjectRTDump] skip unsupported format=", key);
        }
        return;
    }

    label = sanitizedMotionDumpLabel(std::move(label));
    static std::atomic<int> s_dumpCounter{0};
    const int index = s_dumpCounter.fetch_add(1, std::memory_order_relaxed);
    if (index >= objectRtDumpLimit()) return;

    const NSUInteger width = tex.width;
    const NSUInteger height = tex.height;
    if (width == 0 || height == 0) return;

    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:tex.pixelFormat
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> staging = [tex.device newTextureWithDescriptor:desc];
    if (!staging) return;

    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    if (!blit) return;
    NSString* blitLabel = [NSString stringWithFormat:@"objectRTDump_%@",
                           [NSString stringWithUTF8String:label.c_str()]];
    blit.label = blitLabel;
    [blit copyFromTexture:tex
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(width, height, 1)
                toTexture:staging
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];

    const std::string dir = objectRtDumpDirectory();
    NSString* nsDir = [NSString stringWithUTF8String:dir.c_str()];
    [[NSFileManager defaultManager] createDirectoryAtPath:nsDir
                              withIntermediateDirectories:YES
                                               attributes:nil
                                                    error:nil];
    std::ostringstream path;
    path << dir << "/" << index << "_" << label << ".png";
    const std::string pathStr = path.str();
    const MTLPixelFormat pixelFormat = tex.pixelFormat;
    __block id<MTLTexture> stagingBlock = staging;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
        const NSUInteger bytesPerPixel =
            pixelFormat == MTLPixelFormatR8Unorm ? 1 : 4;
        const NSUInteger bytesPerRow = width * bytesPerPixel;
        NSMutableData* buf = [NSMutableData dataWithLength:bytesPerRow * height];
        if (!buf) return;
        [stagingBlock getBytes:buf.mutableBytes
                   bytesPerRow:bytesPerRow
                    fromRegion:MTLRegionMake2D(0, 0, width, height)
                   mipmapLevel:0];
        writeObjectRtDumpPng((const uint8_t*)buf.bytes,
                             width,
                             height,
                             bytesPerRow,
                             pixelFormat,
                             pathStr,
                             label);
    }];
}

// Diagnostic-only exact payload dump for small RGBA32F render targets.  This
// intentionally writes decimal float values rather than a display image so
// offline optimizer gates can compare every table entry without quantization.
inline void scheduleRgba32FloatJsonDump(id<MTLCommandBuffer> cmd,
                                        id<MTLTexture> tex,
                                        std::string path,
                                        std::string label) {
    if (!cmd || !tex || tex.sampleCount != 1 ||
        tex.pixelFormat != MTLPixelFormatRGBA32Float ||
        tex.width == 0 || tex.height == 0 || path.empty()) {
        return;
    }
    label = sanitizedMotionDumpLabel(std::move(label));
    const NSUInteger width = tex.width;
    const NSUInteger height = tex.height;
    const NSUInteger payloadBytesPerRow = width * sizeof(float) * 4;
    const NSUInteger bytesPerRow = (payloadBytesPerRow + 255u) & ~255u;
    id<MTLBuffer> staging =
        [tex.device newBufferWithLength:bytesPerRow * height
                                options:MTLResourceStorageModeShared];
    if (!staging) return;
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    if (!blit) return;
    blit.label = @"namedRTFloatJsonDump";
    [blit copyFromTexture:tex
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(width, height, 1)
                 toBuffer:staging
        destinationOffset:0
   destinationBytesPerRow:bytesPerRow
 destinationBytesPerImage:bytesPerRow * height];
    [blit endEncoding];

    __block id<MTLBuffer> stagingBlock = staging;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
        const auto* bytes = static_cast<const uint8_t*>(stagingBlock.contents);
        if (!bytes) return;
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) {
            sLog.error("[NamedRTDump] failed path=", path);
            return;
        }
        out << "{\n  \"schema\": \"scene_macos.rgba32f-table.v1\",\n"
            << "  \"label\": \"" << label << "\",\n"
            << "  \"width\": " << width << ",\n"
            << "  \"height\": " << height << ",\n"
            << "  \"values\": [\n" << std::setprecision(9);
        bool first = true;
        for (NSUInteger y = 0; y < height; ++y) {
            const float* row = reinterpret_cast<const float*>(bytes + y * bytesPerRow);
            for (NSUInteger x = 0; x < width; ++x) {
                if (!first) out << ",\n";
                first = false;
                const float* value = row + x * 4;
                out << "    [" << value[0] << ", " << value[1] << ", "
                    << value[2] << ", " << value[3] << "]";
            }
        }
        out << "\n  ]\n}\n";
        out.close();
        sLog.out("[NamedRTDump] wrote ", path,
                 " label=", label,
                 " size=", (int)width, "x", (int)height);
    }];
}

inline bool writeMotionVectorPngFromRG16Float(const uint8_t* src,
                                              NSUInteger width,
                                              NSUInteger height,
                                              NSUInteger bytesPerRow,
                                              const std::string& path,
                                              const std::string& label,
                                              float scale,
                                              bool signedVisualization) {
    if (!src || width == 0 || height == 0) return false;

    const NSUInteger outBytesPerRow = width * 4;
    NSMutableData* outData = [NSMutableData dataWithLength:outBytesPerRow * height];
    if (!outData) return false;
    uint8_t* out = (uint8_t*)outData.mutableBytes;

    float minX = std::numeric_limits<float>::infinity();
    float minY = std::numeric_limits<float>::infinity();
    float maxX = -std::numeric_limits<float>::infinity();
    float maxY = -std::numeric_limits<float>::infinity();
    uint64_t nonZero = 0;
    uint64_t nonFinite = 0;

    auto clampByte = [](float v) -> uint8_t {
        if (!std::isfinite(v)) return 255;
        v = std::max(0.0f, std::min(255.0f, v));
        return (uint8_t)std::lround(v);
    };

    for (NSUInteger y = 0; y < height; ++y) {
        const uint8_t* row = src + y * bytesPerRow;
        uint8_t* outRow = out + y * outBytesPerRow;
        for (NSUInteger x = 0; x < width; ++x) {
            const uint16_t* rg = (const uint16_t*)(row + x * 4);
            float vx = floatFromHalfBits(rg[0]);
            float vy = floatFromHalfBits(rg[1]);
            if (!std::isfinite(vx) || !std::isfinite(vy)) {
                nonFinite++;
                vx = std::isfinite(vx) ? vx : 0.0f;
                vy = std::isfinite(vy) ? vy : 0.0f;
            }
            minX = std::min(minX, vx);
            minY = std::min(minY, vy);
            maxX = std::max(maxX, vx);
            maxY = std::max(maxY, vy);
            const float mag = std::max(std::abs(vx), std::abs(vy));
            if (mag > 1.0e-6f) nonZero++;

            uint8_t r = 0;
            uint8_t g = 0;
            uint8_t b = clampByte(mag * scale);
            if (signedVisualization) {
                r = clampByte(128.0f + vx * scale);
                g = clampByte(128.0f + vy * scale);
            } else {
                r = clampByte(std::abs(vx) * scale);
                g = clampByte(std::abs(vy) * scale);
            }
            uint8_t* px = outRow + x * 4;
            px[0] = b;
            px[1] = g;
            px[2] = r;
            px[3] = 255;
        }
    }

    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    if (!cs) return false;
    CGDataProviderRef provider =
        CGDataProviderCreateWithData(nullptr, outData.bytes, outBytesPerRow * height, nullptr);
    if (!provider) {
        CGColorSpaceRelease(cs);
        return false;
    }
    const CGBitmapInfo bmi =
        (CGBitmapInfo)((CGBitmapInfo)kCGBitmapByteOrder32Little |
                       (CGBitmapInfo)kCGImageAlphaPremultipliedFirst);
    CGImageRef img = CGImageCreate((size_t)width, (size_t)height,
                                  8, 32, outBytesPerRow, cs, bmi,
                                  provider, nullptr, false, kCGRenderingIntentDefault);
    if (!img) {
        CGDataProviderRelease(provider);
        CGColorSpaceRelease(cs);
        return false;
    }

    NSString* nsPath = [NSString stringWithUTF8String:path.c_str()];
    NSURL* url = [NSURL fileURLWithPath:nsPath];
    CGImageDestinationRef dst =
        CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, nullptr);
    bool ok = false;
    if (dst) {
        CGImageDestinationAddImage(dst, img, nullptr);
        ok = CGImageDestinationFinalize(dst);
        CFRelease(dst);
    }
    CGImageRelease(img);
    CGDataProviderRelease(provider);
    CGColorSpaceRelease(cs);

    sLog.out("[MotionDump] ", ok ? "wrote " : "FAILED ",
             path,
             " label=", label,
             " size=", (int)width, "x", (int)height,
             " nonzero=", nonZero,
             " nonfinite=", nonFinite,
             " min=(", minX, ",", minY, ")",
             " max=(", maxX, ",", maxY, ")",
             " scale=", scale,
             " mode=", signedVisualization ? "signed" : "abs");
    return ok;
}

inline bool writeCoveragePng(const uint8_t* src,
                             NSUInteger width,
                             NSUInteger height,
                             NSUInteger bytesPerRow,
                             MTLPixelFormat pixelFormat,
                             const std::string& path,
                             const std::string& label) {
    if (!src || width == 0 || height == 0) return false;

    const NSUInteger outBytesPerRow = width * 4;
    NSMutableData* outData = [NSMutableData dataWithLength:outBytesPerRow * height];
    if (!outData) return false;
    uint8_t* out = (uint8_t*)outData.mutableBytes;

    uint8_t minCoverage = 255;
    uint8_t maxCoverage = 0;
    uint64_t nonZero = 0;

    for (NSUInteger y = 0; y < height; ++y) {
        const uint8_t* row = src + y * bytesPerRow;
        uint8_t* outRow = out + y * outBytesPerRow;
        for (NSUInteger x = 0; x < width; ++x) {
            uint8_t coverage = 0;
            if (pixelFormat == MTLPixelFormatR8Unorm) {
                coverage = row[x];
            } else if (pixelFormat == MTLPixelFormatBGRA8Unorm ||
                       pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB ||
                       pixelFormat == MTLPixelFormatRGBA8Unorm ||
                       pixelFormat == MTLPixelFormatRGBA8Unorm_sRGB) {
                coverage = row[x * 4 + 3];
            }
            minCoverage = std::min(minCoverage, coverage);
            maxCoverage = std::max(maxCoverage, coverage);
            if (coverage != 0) nonZero++;

            uint8_t* px = outRow + x * 4;
            px[0] = coverage;
            px[1] = coverage;
            px[2] = coverage;
            px[3] = 255;
        }
    }

    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    if (!cs) return false;
    CGDataProviderRef provider =
        CGDataProviderCreateWithData(nullptr, outData.bytes, outBytesPerRow * height, nullptr);
    if (!provider) {
        CGColorSpaceRelease(cs);
        return false;
    }
    const CGBitmapInfo bmi =
        (CGBitmapInfo)((CGBitmapInfo)kCGBitmapByteOrder32Little |
                       (CGBitmapInfo)kCGImageAlphaPremultipliedFirst);
    CGImageRef img = CGImageCreate((size_t)width, (size_t)height,
                                  8, 32, outBytesPerRow, cs, bmi,
                                  provider, nullptr, false, kCGRenderingIntentDefault);
    if (!img) {
        CGDataProviderRelease(provider);
        CGColorSpaceRelease(cs);
        return false;
    }

    NSString* nsPath = [NSString stringWithUTF8String:path.c_str()];
    NSURL* url = [NSURL fileURLWithPath:nsPath];
    CGImageDestinationRef dst =
        CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, nullptr);
    bool ok = false;
    if (dst) {
        CGImageDestinationAddImage(dst, img, nullptr);
        ok = CGImageDestinationFinalize(dst);
        CFRelease(dst);
    }
    CGImageRelease(img);
    CGDataProviderRelease(provider);
    CGColorSpaceRelease(cs);

    sLog.out("[CoverageDump] ", ok ? "wrote " : "FAILED ",
             path,
             " label=", label,
             " size=", (int)width, "x", (int)height,
             " nonzero=", nonZero,
             " min=", (int)minCoverage,
             " max=", (int)maxCoverage,
             " format=", (uint64_t)pixelFormat);
    return ok;
}

inline void scheduleMotionVectorDump(id<MTLCommandBuffer> cmd,
                                     id<MTLTexture> tex,
                                     std::string label) {
    if (!envFlag("SCENE_SHADER_MOTION_DUMP", false)) return;
    if (!cmd || !tex) return;
    if (tex.sampleCount != 1 || tex.pixelFormat != MTLPixelFormatRG16Float) return;

    label = sanitizedMotionDumpLabel(std::move(label));
    if (!motionDumpLabelAllowed(label)) return;

    static std::atomic<int> s_dumpCounter{0};
    const int index = s_dumpCounter.fetch_add(1, std::memory_order_relaxed);
    if (index >= motionDumpLimit()) return;

    const NSUInteger width = tex.width;
    const NSUInteger height = tex.height;
    if (width == 0 || height == 0) return;

    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:tex.pixelFormat
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> staging = [tex.device newTextureWithDescriptor:desc];
    if (!staging) return;

    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    if (!blit) return;
    NSString* blitLabel = [NSString stringWithFormat:@"motionDump_%@", [NSString stringWithUTF8String:label.c_str()]];
    blit.label = blitLabel;
    [blit copyFromTexture:tex
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(width, height, 1)
                toTexture:staging
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];

    const std::string dir = motionDumpDirectory();
    NSString* nsDir = [NSString stringWithUTF8String:dir.c_str()];
    [[NSFileManager defaultManager] createDirectoryAtPath:nsDir
                              withIntermediateDirectories:YES
                                               attributes:nil
                                                    error:nil];
    std::ostringstream path;
    path << dir << "/" << index << "_" << label << ".png";
    const std::string pathStr = path.str();
    const float scale = motionDumpScale();
    const bool signedVisualization = envFlag("SCENE_SHADER_MOTION_DUMP_SIGNED", false);
    __block id<MTLTexture> stagingBlock = staging;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
        const NSUInteger bytesPerRow = width * 4;
        NSMutableData* buf = [NSMutableData dataWithLength:bytesPerRow * height];
        if (!buf) return;
        [stagingBlock getBytes:buf.mutableBytes
                   bytesPerRow:bytesPerRow
                    fromRegion:MTLRegionMake2D(0, 0, width, height)
                   mipmapLevel:0];
        writeMotionVectorPngFromRG16Float((const uint8_t*)buf.bytes,
                                          width,
                                          height,
                                          bytesPerRow,
                                          pathStr,
                                          label,
                                          scale,
                                          signedVisualization);
    }];
}

inline void scheduleCoverageDump(id<MTLCommandBuffer> cmd,
                                 id<MTLTexture> tex,
                                 std::string label) {
    if (!envFlag("SCENE_SHADER_MOTION_DUMP", false)) return;
    if (!cmd || !tex) return;
    if (tex.sampleCount != 1) return;
    const MTLPixelFormat pixelFormat = tex.pixelFormat;
    const bool supported =
        pixelFormat == MTLPixelFormatR8Unorm ||
        pixelFormat == MTLPixelFormatBGRA8Unorm ||
        pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB ||
        pixelFormat == MTLPixelFormatRGBA8Unorm ||
        pixelFormat == MTLPixelFormatRGBA8Unorm_sRGB;
    if (!supported) return;

    label = sanitizedMotionDumpLabel(std::move(label));
    if (!motionDumpLabelAllowed(label)) return;

    static std::atomic<int> s_dumpCounter{0};
    const int index = s_dumpCounter.fetch_add(1, std::memory_order_relaxed);
    if (index >= motionDumpLimit()) return;

    const NSUInteger width = tex.width;
    const NSUInteger height = tex.height;
    if (width == 0 || height == 0) return;

    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixelFormat
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> staging = [tex.device newTextureWithDescriptor:desc];
    if (!staging) return;

    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    if (!blit) return;
    NSString* blitLabel = [NSString stringWithFormat:@"coverageDump_%@", [NSString stringWithUTF8String:label.c_str()]];
    blit.label = blitLabel;
    [blit copyFromTexture:tex
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(width, height, 1)
                toTexture:staging
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];

    const std::string dir = motionDumpDirectory();
    NSString* nsDir = [NSString stringWithUTF8String:dir.c_str()];
    [[NSFileManager defaultManager] createDirectoryAtPath:nsDir
                              withIntermediateDirectories:YES
                                               attributes:nil
                                                    error:nil];
    std::ostringstream path;
    path << dir << "/" << index << "_" << label << ".png";
    const std::string pathStr = path.str();
    __block id<MTLTexture> stagingBlock = staging;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
        const NSUInteger bytesPerPixel = (pixelFormat == MTLPixelFormatR8Unorm) ? 1 : 4;
        const NSUInteger bytesPerRow = width * bytesPerPixel;
        NSMutableData* buf = [NSMutableData dataWithLength:bytesPerRow * height];
        if (!buf) return;
        [stagingBlock getBytes:buf.mutableBytes
                   bytesPerRow:bytesPerRow
                    fromRegion:MTLRegionMake2D(0, 0, width, height)
                   mipmapLevel:0];
        writeCoveragePng((const uint8_t*)buf.bytes,
                         width,
                         height,
                         bytesPerRow,
                         pixelFormat,
                         pathStr,
                         label);
    }];
}

}  // namespace SceneRuntime
