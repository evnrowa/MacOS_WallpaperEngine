#pragma once

// Metal viewport / scissor geometry: equality, clamping, intersection/union, derivation
// of scissor rects from UV rects / mask bounds / clip quads, and the color load-action
// policy. Pure logic over Metal value types — no env beyond the SCENE_LOADACTION_DONTCARE
// debug override, no media. Pulled out of SceneRendererHelpers.h.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <glm/glm.hpp>

#include "SceneRuntime/SceneRenderer.h"  // WEQuadVertex
#include "Assets/TextureLoader.h"        // TextureLoader::MaskBounds

namespace SceneRuntime {

inline bool sameViewport(const MTLViewport& lhs, const MTLViewport& rhs) {
    return lhs.originX == rhs.originX &&
           lhs.originY == rhs.originY &&
           lhs.width == rhs.width &&
           lhs.height == rhs.height &&
           lhs.znear == rhs.znear &&
           lhs.zfar == rhs.zfar;
}

inline bool sameScissorRect(const MTLScissorRect& lhs, const MTLScissorRect& rhs) {
    return lhs.x == rhs.x && lhs.y == rhs.y && lhs.width == rhs.width && lhs.height == rhs.height;
}

inline std::optional<MTLScissorRect> clampScissorRect(MTLScissorRect rect,
                                                      NSUInteger width,
                                                      NSUInteger height) {
    if (width == 0 || height == 0) return std::nullopt;
    const NSUInteger x = std::min(rect.x, width);
    const NSUInteger y = std::min(rect.y, height);
    const NSUInteger maxW = (x < width) ? (width - x) : 0;
    const NSUInteger maxH = (y < height) ? (height - y) : 0;
    const NSUInteger w = std::min(rect.width, maxW);
    const NSUInteger h = std::min(rect.height, maxH);
    if (w == 0 || h == 0) return std::nullopt;
    return MTLScissorRect{x, y, w, h};
}

inline bool scissorCoversTarget(std::optional<MTLScissorRect> scissor,
                                NSUInteger targetWidth,
                                NSUInteger targetHeight) {
    if (!scissor.has_value()) return true;
    if (auto clamped = clampScissorRect(*scissor, targetWidth, targetHeight)) {
        return clamped->x == 0 &&
               clamped->y == 0 &&
               clamped->width == targetWidth &&
               clamped->height == targetHeight;
    }
    return false;
}

inline std::optional<MTLScissorRect> intersectScissorRects(MTLScissorRect a,
                                                           MTLScissorRect b) {
    const NSUInteger x0 = std::max(a.x, b.x);
    const NSUInteger y0 = std::max(a.y, b.y);
    const NSUInteger x1 = std::min(a.x + a.width, b.x + b.width);
    const NSUInteger y1 = std::min(a.y + a.height, b.y + b.height);
    if (x1 <= x0 || y1 <= y0) return std::nullopt;
    return MTLScissorRect{x0, y0, x1 - x0, y1 - y0};
}

inline std::optional<MTLScissorRect> scissorFromUvRect(const glm::vec4& uvRect,
                                                       id<MTLTexture> dst,
                                                       float guardPx = 0.0f,
                                                       bool nullWhenCoversTarget = true) {
    if (!dst || dst.width == 0 || dst.height == 0) return std::nullopt;
    const double dstW = (double)dst.width;
    const double dstH = (double)dst.height;
    const double guard = std::max(0.0, (double)guardPx);
    const double x0d = std::floor(std::min((double)uvRect.x, (double)uvRect.z) * dstW - guard);
    const double y0d = std::floor(std::min((double)uvRect.y, (double)uvRect.w) * dstH - guard);
    const double x1d = std::ceil(std::max((double)uvRect.x, (double)uvRect.z) * dstW + guard);
    const double y1d = std::ceil(std::max((double)uvRect.y, (double)uvRect.w) * dstH + guard);

    const int x0 = std::clamp((int)x0d, 0, (int)dst.width);
    const int y0 = std::clamp((int)y0d, 0, (int)dst.height);
    const int x1 = std::clamp((int)x1d, x0, (int)dst.width);
    const int y1 = std::clamp((int)y1d, y0, (int)dst.height);
    if (x1 <= x0 || y1 <= y0) return std::nullopt;
    if (nullWhenCoversTarget &&
        x0 == 0 && y0 == 0 &&
        x1 == (int)dst.width &&
        y1 == (int)dst.height) {
        return std::nullopt;
    }
    return MTLScissorRect{
        (NSUInteger)x0,
        (NSUInteger)y0,
        (NSUInteger)(x1 - x0),
        (NSUInteger)(y1 - y0),
    };
}

inline std::atomic_bool& loadActionDontCareRuntimeFlag() {
    static std::atomic_bool enabled{true};
    return enabled;
}

inline void setLoadActionDontCareEnabled(bool enabled) {
    loadActionDontCareRuntimeFlag().store(enabled, std::memory_order_relaxed);
}

inline bool loadActionDontCareEnabled() {
    // Keep the env var as a hard debug override for command-line profiling.
    static const bool envDisables = []() {
        const char* s = ::getenv("SCENE_LOADACTION_DONTCARE");
        return s && s[0] == '0' && s[1] == '\0';
    }();
    if (envDisables) return false;
    return loadActionDontCareRuntimeFlag().load(std::memory_order_relaxed);
}

inline MTLLoadAction colorLoadActionForDraw(bool preserveDestination,
                                            bool needsBlendLoad,
                                            bool destinationKnownEmpty,
                                            bool fullTargetOverwriteNoDiscard) {
    if (preserveDestination || (needsBlendLoad && !destinationKnownEmpty)) {
        return MTLLoadActionLoad;
    }
    if (!loadActionDontCareEnabled()) {
        return MTLLoadActionClear;
    }
    // Translucent/additive blending still needs a defined destination color
    // even when it is logically empty; keep the clear-to-zero/scene-clear path.
    if (fullTargetOverwriteNoDiscard && !needsBlendLoad) {
        return MTLLoadActionDontCare;
    }
    return MTLLoadActionClear;
}

inline std::optional<MTLScissorRect> scissorFromMaskBounds(const Assets::TextureLoader::MaskBounds& bb,
                                                           id<MTLTexture> dst) {
    if (!dst || bb.texWidth == 0 || bb.texHeight == 0) return std::nullopt;

    const double sx = (double)dst.width / (double)bb.texWidth;
    const double sy = (double)dst.height / (double)bb.texHeight;

    auto clampU = [](int v, int lo, int hi) { return std::max(lo, std::min(v, hi)); };

    const int x0 = (int)std::floor((double)bb.minX * sx);
    const int y0 = (int)std::floor((double)bb.minY * sy);
    const int x1 = (int)std::ceil((double)(bb.maxX + 1) * sx);
    const int y1 = (int)std::ceil((double)(bb.maxY + 1) * sy);

    const int dx = clampU(x0, 0, (int)dst.width);
    const int dy = clampU(y0, 0, (int)dst.height);
    const int ex = clampU(x1, dx, (int)dst.width);
    const int ey = clampU(y1, dy, (int)dst.height);

    const int w = ex - dx;
    const int h = ey - dy;
    if (w <= 0 || h <= 0) return std::nullopt;

    return MTLScissorRect{(NSUInteger)dx, (NSUInteger)dy, (NSUInteger)w, (NSUInteger)h};
}

inline std::optional<MTLScissorRect> scissorFromClipQuad(const std::array<WEQuadVertex, 6>& vertices,
                                                         id<MTLTexture> dst) {
    if (!dst || dst.width == 0 || dst.height == 0) return std::nullopt;

    float minX = std::numeric_limits<float>::infinity();
    float minY = std::numeric_limits<float>::infinity();
    float maxX = -std::numeric_limits<float>::infinity();
    float maxY = -std::numeric_limits<float>::infinity();

    for (const auto& vertex : vertices) {
        minX = std::min(minX, vertex.px);
        minY = std::min(minY, vertex.py);
        maxX = std::max(maxX, vertex.px);
        maxY = std::max(maxY, vertex.py);
    }

    if (!std::isfinite(minX) || !std::isfinite(minY) || !std::isfinite(maxX) || !std::isfinite(maxY)) {
        return std::nullopt;
    }

    const double width = (double)dst.width;
    const double height = (double)dst.height;
    const double pixelMinX = ((double)minX * 0.5 + 0.5) * width;
    const double pixelMaxX = ((double)maxX * 0.5 + 0.5) * width;
    const double pixelMinY = (0.5 - (double)maxY * 0.5) * height;
    const double pixelMaxY = (0.5 - (double)minY * 0.5) * height;

    const int x0 = (int)std::floor(pixelMinX);
    const int y0 = (int)std::floor(pixelMinY);
    const int x1 = (int)std::ceil(pixelMaxX);
    const int y1 = (int)std::ceil(pixelMaxY);

    const int clampedX0 = std::max(0, std::min(x0, (int)dst.width));
    const int clampedY0 = std::max(0, std::min(y0, (int)dst.height));
    const int clampedX1 = std::max(clampedX0, std::min(x1, (int)dst.width));
    const int clampedY1 = std::max(clampedY0, std::min(y1, (int)dst.height));
    if (clampedX1 <= clampedX0 || clampedY1 <= clampedY0) return std::nullopt;

    return MTLScissorRect{
        (NSUInteger)clampedX0,
        (NSUInteger)clampedY0,
        (NSUInteger)(clampedX1 - clampedX0),
        (NSUInteger)(clampedY1 - clampedY0),
    };
}

inline bool scissorRectsOverlap(MTLScissorRect a, MTLScissorRect b) {
    const NSUInteger aMaxX = a.x + a.width;
    const NSUInteger aMaxY = a.y + a.height;
    const NSUInteger bMaxX = b.x + b.width;
    const NSUInteger bMaxY = b.y + b.height;
    return a.x < bMaxX && b.x < aMaxX && a.y < bMaxY && b.y < aMaxY;
}

inline MTLScissorRect unionScissorRects(MTLScissorRect a, MTLScissorRect b) {
    const NSUInteger minX = std::min(a.x, b.x);
    const NSUInteger minY = std::min(a.y, b.y);
    const NSUInteger maxX = std::max(a.x + a.width, b.x + b.width);
    const NSUInteger maxY = std::max(a.y + a.height, b.y + b.height);
    return MTLScissorRect{minX, minY, maxX - minX, maxY - minY};
}

}  // namespace SceneRuntime
