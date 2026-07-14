#pragma once

// Coordinate-space conversions between WE authoring spaces: screen (top-left origin),
// centered (origin at center, Y up), normalized UV, and clip. Pure glm, no Metal. Pulled
// out of SceneRendererHelpers.h so space math is reusable on its own.
//
// NB: LayerEvaluator.cpp keeps its own file-local screenToCentered/centeredToScreen (it
// does not include this header); SceneRenderer.mm has distinct static
// visibleViewportOriginScene/scenePointToVisibleViewport overloads taking a
// RenderFrameContext& — both coexist with the glm overloads here, unchanged by this split.

#include <algorithm>

#include <glm/glm.hpp>

namespace SceneRuntime {

inline glm::vec2 centeredToUV(const glm::vec2& p, const glm::vec2& orthoSize) {
    const glm::vec2 safe(std::max(orthoSize.x, 1.0f), std::max(orthoSize.y, 1.0f));
    return glm::vec2((p.x + 0.5f * safe.x) / safe.x,
                     1.0f - ((p.y + 0.5f * safe.y) / safe.y));
}

inline glm::vec2 visibleViewportOriginScene(const glm::vec2& authoredOrthoSize,
                                            const glm::vec2& visibleOrthoSize) {
    return glm::max((authoredOrthoSize - visibleOrthoSize) * 0.5f, glm::vec2(0.0f));
}

inline glm::vec2 scenePointToVisibleViewport(const glm::vec2& p,
                                             const glm::vec2& authoredOrthoSize,
                                             const glm::vec2& visibleOrthoSize) {
    return p - visibleViewportOriginScene(authoredOrthoSize, visibleOrthoSize);
}

// Convert the host pointer, normalized over the actually visible output viewport,
// into Wallpaper Engine's authored world space (X right, Y up).  Cover rendering
// can crop the authored canvas on either axis, so multiplying the normalized input
// by the full authored size makes cursor-follow scripts drift toward the edges on
// non-matching aspect ratios.  Keep this mapping shared by script input and linked
// particle control points so both cursor domains stay coincident.
inline glm::vec2 cursorWorldPositionFromViewport01(const glm::vec2& cursor01,
                                                   const glm::vec2& authoredOrthoSize,
                                                   const glm::vec2& visibleOrthoSize) {
    const glm::vec2 authoredSafe(std::max(authoredOrthoSize.x, 1.0f),
                                 std::max(authoredOrthoSize.y, 1.0f));
    const glm::vec2 visibleSafe(std::min(std::max(visibleOrthoSize.x, 1.0f), authoredSafe.x),
                                std::min(std::max(visibleOrthoSize.y, 1.0f), authoredSafe.y));
    const glm::vec2 p(std::clamp(cursor01.x, 0.0f, 1.0f),
                      std::clamp(cursor01.y, 0.0f, 1.0f));
    const glm::vec2 origin = visibleViewportOriginScene(authoredSafe, visibleSafe);
    return glm::vec2(origin.x + p.x * visibleSafe.x,
                     origin.y + (1.0f - p.y) * visibleSafe.y);
}

inline glm::vec2 screenToCentered(const glm::vec2& p, const glm::vec2& orthoSize) {
    const glm::vec2 safe(std::max(orthoSize.x, 1.0f), std::max(orthoSize.y, 1.0f));
    return glm::vec2(p.x - 0.5f * safe.x,
                     0.5f * safe.y - p.y);
}

inline glm::vec2 centeredToScreen(const glm::vec2& p, const glm::vec2& orthoSize) {
    const glm::vec2 safe(std::max(orthoSize.x, 1.0f), std::max(orthoSize.y, 1.0f));
    return glm::vec2(p.x + 0.5f * safe.x,
                     0.5f * safe.y - p.y);
}

// Convert a displacement/vector rather than a point. Screen space is Y-down,
// while centered scene/world space is Y-up, so there is no origin translation
// and only the Y sign changes. Keeping this distinct from screenToCentered()
// prevents callers from either subtracting the viewport center from a vector
// or flipping the same displacement twice at successive projection boundaries.
inline glm::vec2 screenDeltaToCentered(const glm::vec2& delta) {
    return glm::vec2(delta.x, -delta.y);
}

inline glm::vec3 centeredToClip(const glm::vec3& p, const glm::vec2& orthoSize) {
    const glm::vec2 safe(std::max(orthoSize.x, 1.0f), std::max(orthoSize.y, 1.0f));
    return glm::vec3(p.x / (0.5f * safe.x),
                     p.y / (0.5f * safe.y),
                     p.z);
}

inline glm::vec2 sceneToUV(const glm::vec2& p, const glm::vec2& orthoSize) {
    const glm::vec2 safe(std::max(orthoSize.x, 1.0f), std::max(orthoSize.y, 1.0f));
    // NOTE: Scene JSON particle/object origins are in screen space where (0,0) is top-left.
    // Linux CParticle converts to centered space and uses an ortho projection, which is equivalent to:
    // uv.x = x / width
    // uv.y = 1 - y / height
    return glm::vec2(p.x / safe.x, 1.0f - (p.y / safe.y));
}

inline float sceneSizeToPixels(float sizeScene, const glm::vec2& resolution, const glm::vec2& orthoSize) {
    // Isotropic size: use X scale.
    const float denom = std::max(orthoSize.x, 1.0f);
    const float pxPerUnit = (resolution.x > 0.0f) ? (resolution.x / denom) : 1.0f;
    return std::max(0.0f, sizeScene * pxPerUnit);
}

}  // namespace SceneRuntime
