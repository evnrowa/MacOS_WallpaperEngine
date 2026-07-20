// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <limits>

namespace SceneRuntime {

// Renderer-authored, resolution-independent geometry for one ordinary image
// layer. Corners are ordered TL, BL, TR, BR and use the exact Metal clip-space
// positions selected by the final scene composite. Keeping this type free of
// Metal/Objective-C objects lets the temporal history policy remain unit tested.
struct SceneObjectMotionClipPoint {
    float x = 0.0f;
    float y = 0.0f;

    bool operator==(const SceneObjectMotionClipPoint&) const = default;
};

// Coverage sources authored by the ordinary image path expose visible alpha
// in A. Deferred shader/Puppet composites may instead carry a dedicated R8
// coverage texture, while a few exact full-quad copies need no texture channel
// test at all. Keeping this mode in the Metal-neutral geometry makes the
// current-frame depth provider use the exact same ownership rule as the motion
// composite that produced the central guide.
enum class SceneObjectMotionCoverageMode : std::uint8_t {
    Alpha = 0,
    Red = 1,
    Opaque = 2,
};

struct SceneObjectMotionGeometry {
    int objectId = -1;
    int sceneIndex = 0;
    std::uint64_t topologyToken = 0;
    float contentWidth = 0.0f;
    float contentHeight = 0.0f;
    std::array<SceneObjectMotionClipPoint, 4> clipCorners{};

    // P3b coverage contract for the final visible object source. Motion is
    // rasterized only where this current-frame alpha texture is visible, so a
    // foreground sprite's transparent holes preserve the vector written by a
    // background object instead of overwriting it with the foreground vector.
    //
    // coverageTopologyToken describes the sampling semantics, not the current
    // MTLTexture identity (object ping-pong targets legitimately alternate).
    // Corners follow the same TL, BL, TR, BR order as clipCorners. The source
    // index refers to SceneRenderer's retained current-real-frame source array.
    std::uint64_t coverageTopologyToken = 0;
    std::array<SceneObjectMotionClipPoint, 4> coverageUvCorners{};
    float coverageAlphaScale = 1.0f;
    SceneObjectMotionCoverageMode coverageMode =
        SceneObjectMotionCoverageMode::Alpha;
    std::uint32_t coverageSourceIndex =
        std::numeric_limits<std::uint32_t>::max();

    bool operator==(const SceneObjectMotionGeometry&) const = default;
};

// The standard image quad always uses two triangles with stable corner
// correspondence. Future mesh/shape providers must use distinct tokens so a
// route/topology change cannot be interpreted as continuous transform motion.
inline constexpr std::uint64_t kSceneObjectMotionStandardQuadTopology = 1;

// Exact current-alpha sampling of the final object-local color source. Keep a
// distinct token for every future interpretation (mask-only, opaque constant,
// coverage atlas, and so on) so route changes first warm a new contract instead
// of being mistaken for continuous coverage.
inline constexpr std::uint64_t
    kSceneObjectMotionFinalAlphaCoverageTopology = 1;
inline constexpr std::uint64_t
    kSceneObjectMotionMotionCompositeCoverageTopology = 2;
inline constexpr std::uint32_t
    kInvalidSceneObjectMotionCoverageSourceIndex =
        std::numeric_limits<std::uint32_t>::max();

} // namespace SceneRuntime
