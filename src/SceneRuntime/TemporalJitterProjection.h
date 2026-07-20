// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <glm/glm.hpp>

#include "SceneRuntime/RenderResolutionPolicy.h"

namespace SceneRuntime {

[[nodiscard]] inline glm::vec2 temporalJitterClipOffset(
    const RenderResolutionContext& resolution) {
    return {
        resolution.temporalJitterClipX(),
        resolution.temporalJitterClipY(),
    };
}

// Preprojected 2-D quads use an identity MVP, so they need the same clip-space
// translation applied directly to their vertices. Keeping the inverse beside
// it prevents raster jitter from leaking into retained motion endpoints.
[[nodiscard]] inline glm::vec2 temporalJitteredClipPosition(
    const glm::vec2& referenceClip,
    const RenderResolutionContext& resolution) {
    return referenceClip + temporalJitterClipOffset(resolution);
}

[[nodiscard]] inline glm::vec2 temporalReferenceClipPosition(
    const glm::vec2& rasterClip,
    const RenderResolutionContext& resolution) {
    return rasterClip - temporalJitterClipOffset(resolution);
}

// Pre-multiplication translates post-projection clip coordinates by an amount
// proportional to w, so the helper is valid for both orthographic and
// perspective projections. The RenderResolutionContext stores raster-space
// pixels (positive y is down); Metal clip-space y is up.
[[nodiscard]] inline glm::mat4 temporalJitteredViewProjection(
    const glm::mat4& base,
    const RenderResolutionContext& resolution) {
    const glm::vec2 clipOffset = temporalJitterClipOffset(resolution);
    const float clipX = clipOffset.x;
    const float clipY = clipOffset.y;
    if (clipX == 0.0f && clipY == 0.0f) return base;

    glm::mat4 clipTranslation(1.0f);
    clipTranslation[3][0] = clipX;
    clipTranslation[3][1] = clipY;
    return clipTranslation * base;
}

} // namespace SceneRuntime
