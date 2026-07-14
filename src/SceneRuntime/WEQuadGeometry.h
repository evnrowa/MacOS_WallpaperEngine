#pragma once

// Construction of WE fullscreen / subrect quad vertex arrays (WEQuadVertex). Pulled out
// of SceneRendererHelpers.h to group quad geometry; depends on SceneRenderer.h only for
// the WEQuadVertex / WEQuadSpace types.

#include <algorithm>
#include <array>
#include <cstddef>

#include <simd/simd.h>
#include <glm/glm.hpp>

#include "SceneRuntime/SceneRenderer.h"  // WEQuadVertex, WEQuadSpace

namespace SceneRuntime {

inline WEQuadVertex makeWEQuadVertex(const glm::vec3& pos, float u, float v) {
    return WEQuadVertex{pos.x, pos.y, pos.z, u, v};
}

inline std::array<WEQuadVertex, 6> makeWEFullscreenVertices(WEQuadSpace quadSpace,
                                                             vector_float2 posScale,
                                                             vector_float2 posOffset,
                                                             vector_float2 uvInset = {0.0f, 0.0f}) {
    // Original runtime only flips the copy-space quad on backends whose texture
    // origin requires it. Our Metal/CoreGraphics upload path already lands
    // textures in top-origin sampling space, so copy-space should stay unflipped.
    const bool flipV = false;
    const float uLeft = uvInset.x;
    const float uRight = 1.0f - uvInset.x;
    const float vTop = flipV ? (1.0f - uvInset.y) : uvInset.y;
    const float vBottom = flipV ? uvInset.y : (1.0f - uvInset.y);

    const WEQuadVertex baseVerts[6] = {
        {-1.f, -1.f, 0.f, uLeft,  vBottom},
        { 1.f, -1.f, 0.f, uRight, vBottom},
        {-1.f,  1.f, 0.f, uLeft,  vTop},
        { 1.f, -1.f, 0.f, uRight, vBottom},
        { 1.f,  1.f, 0.f, uRight, vTop},
        {-1.f,  1.f, 0.f, uLeft,  vTop},
    };

    std::array<WEQuadVertex, 6> verts;
    for (size_t i = 0; i < verts.size(); ++i) {
        verts[i] = baseVerts[i];
        verts[i].px = (verts[i].px * posScale.x) + posOffset.x;
        verts[i].py = (verts[i].py * posScale.y) + posOffset.y;
    }
    return verts;
}

inline std::array<WEQuadVertex, 6> makeWEPassSubrectVertices(const glm::vec2& dstSize,
                                                             const glm::vec2& subrectOrigin,
                                                             const glm::vec2& subrectSize) {
    const float safeW = std::max(dstSize.x, 1.0f);
    const float safeH = std::max(dstSize.y, 1.0f);

    const float leftPx = subrectOrigin.x;
    const float topPx = subrectOrigin.y;
    const float rightPx = leftPx + subrectSize.x;
    const float bottomPx = topPx + subrectSize.y;

    const float left = -1.0f + (2.0f * leftPx / safeW);
    const float right = -1.0f + (2.0f * rightPx / safeW);
    const float top = 1.0f - (2.0f * topPx / safeH);
    const float bottom = 1.0f - (2.0f * bottomPx / safeH);

    return {
        makeWEQuadVertex(glm::vec3(left, top, 0.0f), 0.0f, 0.0f),
        makeWEQuadVertex(glm::vec3(left, bottom, 0.0f), 0.0f, 1.0f),
        makeWEQuadVertex(glm::vec3(right, top, 0.0f), 1.0f, 0.0f),
        makeWEQuadVertex(glm::vec3(right, top, 0.0f), 1.0f, 0.0f),
        makeWEQuadVertex(glm::vec3(left, bottom, 0.0f), 0.0f, 1.0f),
        makeWEQuadVertex(glm::vec3(right, bottom, 0.0f), 1.0f, 1.0f),
    };
}

}  // namespace SceneRuntime
