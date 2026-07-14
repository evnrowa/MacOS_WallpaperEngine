#pragma once

// Shader-motion (frame-interpolation) texture helpers: ensure/snapshot the per-object motion-vector
// (RG16F) and coverage (R8) textures in a caller-owned name->texture cache. Pure texture management
// (no SceneRenderer member state — the cache and FrameEncoderStats are passed in); pulled verbatim
// out of SceneRendererImageObject.mm. Obj-C++ header: include only from .mm translation units.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>

#include "SceneRendererFrameContext.h"  // FrameEncoderStats

namespace SceneRuntime {

inline id<MTLTexture> ensureShaderMotionLocalTexture(
    id<MTLDevice> device,
    std::unordered_map<std::string, id<MTLTexture>>& cache,
    const std::string& name,
    NSUInteger width,
    NSUInteger height) {
    if (!device || name.empty() || width == 0 || height == 0) return nil;
    if (auto it = cache.find(name); it != cache.end()) {
        id<MTLTexture> tex = it->second;
        if (tex && tex.width == width && tex.height == height &&
            tex.sampleCount == 1 && tex.pixelFormat == MTLPixelFormatRG16Float) {
            return tex;
        }
        cache.erase(it);
    }

    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    if (tex) {
        tex.label = [NSString stringWithUTF8String:name.c_str()];
        cache[name] = tex;
    }
    return tex;
}

inline id<MTLTexture> ensureShaderMotionZeroTexture(
    id<MTLDevice> device,
    std::unordered_map<std::string, id<MTLTexture>>& cache) {
    static const std::string kName = "_rt_shaderMotionZero_1x1";
    if (!device) return nil;
    if (auto it = cache.find(kName); it != cache.end()) {
        id<MTLTexture> tex = it->second;
        if (tex && tex.width == 1 && tex.height == 1 &&
            tex.sampleCount == 1 && tex.pixelFormat == MTLPixelFormatRG16Float) {
            return tex;
        }
        cache.erase(it);
    }

    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                           width:1
                                                          height:1
                                                       mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    if (!tex) return nil;
    tex.label = [NSString stringWithUTF8String:kName.c_str()];
    const std::array<uint16_t, 2> zero{{0, 0}};
    [tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
           mipmapLevel:0
             withBytes:zero.data()
           bytesPerRow:sizeof(uint16_t) * zero.size()];
    cache[kName] = tex;
    return tex;
}

inline id<MTLTexture> snapshotShaderMotionTexture(
    id<MTLCommandBuffer> cmd,
    id<MTLDevice> device,
    std::unordered_map<std::string, id<MTLTexture>>& cache,
    id<MTLTexture> source,
    const std::string& name,
    FrameEncoderStats& frameStats,
    NSString* label) {
    if (!cmd || !source || source.sampleCount != 1 ||
        source.pixelFormat != MTLPixelFormatRG16Float) {
        return nil;
    }
    id<MTLTexture> snapshot =
        ensureShaderMotionLocalTexture(device, cache, name, source.width, source.height);
    if (!snapshot || snapshot == source) return nil;

    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    if (!blit) return nil;
    blit.label = label;
    frameStats.blitEncoders++;
    [blit copyFromTexture:source
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(source.width, source.height, 1)
                toTexture:snapshot
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    return snapshot;
}

inline id<MTLTexture> ensureShaderMotionCoverageTexture(
    id<MTLDevice> device,
    std::unordered_map<std::string, id<MTLTexture>>& cache,
    const std::string& name,
    NSUInteger width,
    NSUInteger height) {
    if (!device || name.empty() || width == 0 || height == 0) return nil;
    if (auto it = cache.find(name); it != cache.end()) {
        id<MTLTexture> tex = it->second;
        if (tex && tex.width == width && tex.height == height &&
            tex.sampleCount == 1 && tex.pixelFormat == MTLPixelFormatR8Unorm) {
            return tex;
        }
        cache.erase(it);
    }

    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    if (tex) {
        tex.label = [NSString stringWithUTF8String:name.c_str()];
        cache[name] = tex;
    }
    return tex;
}

}  // namespace SceneRuntime
