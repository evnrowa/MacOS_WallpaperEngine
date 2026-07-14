#pragma once

// Pure geometry helpers for the deferred-final local-RT path in renderImageObjectImpl:
// a fullscreen quad-vertex builder for the local-RT composite and a local-ROI-scissor ->
// scene-scissor mapper. These were capture-free `[]` lambdas, so behavior is unchanged --
// only the declaration form changed from local lambdas to named functions.

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

#include <Metal/Metal.h>
#include <glm/glm.hpp>

#include "SceneRuntime/SceneRenderer.h"        // WEQuadVertex
#include "SceneRuntime/WEQuadGeometry.h"        // makeWEQuadVertex
#include "SceneRuntime/ScissorViewportUtils.h"  // clampScissorRect

namespace SceneRuntime {

struct CroppedAutosizeScenePlacement {
    glm::vec2 centerScreen = glm::vec2(0.0f);
    glm::vec2 scaledSize = glm::vec2(0.0f);
};

// A cropped autosize RT is already in the visible image's local space.  Its
// scene draw therefore pivots around the visible content center, not around
// the center of the reconstructed logical autosize canvas.  Rotating a
// subrect cut out of the logical-canvas quad rotates the crop offset as well,
// which displaces effect-bearing children whenever they have a non-zero Z
// angle (Amiya's right ponytail is the largest example).
inline CroppedAutosizeScenePlacement resolveCroppedAutosizeScenePlacement(
    const glm::vec2& authoredCanvasCenterScreen,
    const glm::vec2& logicalCanvasSize,
    const glm::vec2& visibleOffsetInLogical,
    const glm::vec2& croppedSize,
    const glm::vec2& drawScale,
    const glm::vec2& alignmentOffset = glm::vec2(0.0f)) {
    const glm::vec2 contentCenterInCanvas =
        visibleOffsetInLogical + (croppedSize * 0.5f);
    const glm::vec2 contentOffsetFromCanvasCenter =
        contentCenterInCanvas - (logicalCanvasSize * 0.5f);
    return {
        .centerScreen = authoredCanvasCenterScreen +
                        contentOffsetFromCanvasCenter * drawScale +
                        alignmentOffset,
        .scaledSize = croppedSize * drawScale,
    };
}

inline std::array<WEQuadVertex, 6> makeLocalDeferredFinalVertices(
    const std::array<WEQuadVertex, 6>& src) {
    return {
        makeWEQuadVertex(glm::vec3(-1.0f,  1.0f, 0.0f), src[0].u, src[0].v),
        makeWEQuadVertex(glm::vec3(-1.0f, -1.0f, 0.0f), src[1].u, src[1].v),
        makeWEQuadVertex(glm::vec3( 1.0f,  1.0f, 0.0f), src[2].u, src[2].v),
        makeWEQuadVertex(glm::vec3( 1.0f,  1.0f, 0.0f), src[3].u, src[3].v),
        makeWEQuadVertex(glm::vec3(-1.0f, -1.0f, 0.0f), src[4].u, src[4].v),
        makeWEQuadVertex(glm::vec3( 1.0f, -1.0f, 0.0f), src[5].u, src[5].v),
    };
}

inline std::optional<MTLScissorRect> mapLocalRoiScissorToScene(
    MTLScissorRect localRect,
    int localWidth,
    int localHeight,
    MTLScissorRect sceneBaseRect,
    id<MTLTexture> sceneTarget) {
    if (!sceneTarget || localWidth <= 0 || localHeight <= 0) return std::nullopt;
    const double sx = (double)sceneBaseRect.width / (double)localWidth;
    const double sy = (double)sceneBaseRect.height / (double)localHeight;
    const int guard = 2;
    const int x0 = (int)std::floor((double)sceneBaseRect.x + (double)localRect.x * sx) - guard;
    const int y0 = (int)std::floor((double)sceneBaseRect.y + (double)localRect.y * sy) - guard;
    const int x1 = (int)std::ceil((double)sceneBaseRect.x + (double)(localRect.x + localRect.width) * sx) + guard;
    const int y1 = (int)std::ceil((double)sceneBaseRect.y + (double)(localRect.y + localRect.height) * sy) + guard;
    return clampScissorRect(MTLScissorRect{
                                (NSUInteger)std::max(0, x0),
                                (NSUInteger)std::max(0, y0),
                                (NSUInteger)std::max(0, x1 - x0),
                                (NSUInteger)std::max(0, y1 - y0),
                            },
                            sceneTarget.width,
                            sceneTarget.height);
}

}  // namespace SceneRuntime
