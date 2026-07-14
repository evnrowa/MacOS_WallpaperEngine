#pragma once

// Generic Metal texture property queries (pixel-format alpha test, resolution vec4). No
// media, no env. Pulled out of SceneRendererHelpers.h.

#import <Metal/Metal.h>

#include <glm/glm.hpp>

namespace SceneRuntime {

inline bool textureHasAlpha(id<MTLTexture> tex) {
    if (!tex) return false;
    switch (tex.pixelFormat) {
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatBGRA8Unorm_sRGB:
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case MTLPixelFormatRGBA16Float:
        case MTLPixelFormatRGBA32Float:
        case MTLPixelFormatBC1_RGBA:
        case MTLPixelFormatBC3_RGBA:
        case MTLPixelFormatBC7_RGBAUnorm:
            return true;
        default:
            return true;
    }
}

inline glm::vec4 texResolution(id<MTLTexture> t) {
    if (!t) return glm::vec4(1, 1, 1, 1);
    // We don't currently track "real" size vs texture size in the Metal path; use 1:1.
    return glm::vec4((float)t.width, (float)t.height, (float)t.width, (float)t.height);
}

}  // namespace SceneRuntime
