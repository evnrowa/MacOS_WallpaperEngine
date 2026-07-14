#pragma once

#include <algorithm>
#include <cstdint>

namespace SceneRuntime {

// Physical pixel dimensions used by the current render graph.  Keep this
// independent from glm/Metal so resolution policy can be shared by the host,
// headless renderer, and render-target allocator.
struct PixelExtent {
    int width = 0;
    int height = 0;

    [[nodiscard]] bool valid() const {
        return width > 0 && height > 0;
    }
};

enum class UpscalePath : uint8_t {
    Native = 0,
    MetalFXSpatial,
    MetalFXTemporalExperimental,
};

// The owner of a target's physical resolution.  This is deliberately
// separate from its shader-visible (logical/authored) resolution: lowering a
// physical allocation must not silently change pixel-valued effect uniforms.
enum class RenderResolutionDomain : uint8_t {
    AssetNative = 0,
    SceneInternal,
    ObjectInternal,
    MaskCoverage,
    DisplayOutput,
    AuthoredExact,
};

enum class ResolutionUniformSemantic : uint8_t {
    AuthoredLogical = 0,
    PhysicalStorage,
    SourceAsset,
};

struct RenderResolutionContext {
    PixelExtent displayExtent;
    PixelExtent internalExtent;
    UpscalePath upscalePath = UpscalePath::Native;
    uint64_t epoch = 0;

    [[nodiscard]] bool upscalingActive() const {
        if (upscalePath == UpscalePath::Native ||
            !displayExtent.valid() || !internalExtent.valid()) {
            return false;
        }
        return internalExtent.width < displayExtent.width ||
               internalExtent.height < displayExtent.height;
    }

    [[nodiscard]] float internalScaleX() const {
        return displayExtent.width > 0
            ? std::clamp(static_cast<float>(internalExtent.width) /
                             static_cast<float>(displayExtent.width),
                         0.0f, 1.0f)
            : 1.0f;
    }

    [[nodiscard]] float internalScaleY() const {
        return displayExtent.height > 0
            ? std::clamp(static_cast<float>(internalExtent.height) /
                             static_cast<float>(displayExtent.height),
                         0.0f, 1.0f)
            : 1.0f;
    }

    // Headless/direct callers do not need to manufacture a context.  Resolve
    // missing dimensions to the actual destination and keep that path native.
    [[nodiscard]] RenderResolutionContext resolvedFor(int fallbackWidth,
                                                      int fallbackHeight) const {
        RenderResolutionContext resolved = *this;
        const PixelExtent fallback{std::max(1, fallbackWidth),
                                   std::max(1, fallbackHeight)};
        if (!resolved.internalExtent.valid()) resolved.internalExtent = fallback;
        if (!resolved.displayExtent.valid()) resolved.displayExtent = resolved.internalExtent;
        if (resolved.upscalePath != UpscalePath::Native &&
            resolved.internalExtent.width >= resolved.displayExtent.width &&
            resolved.internalExtent.height >= resolved.displayExtent.height) {
            resolved.upscalePath = UpscalePath::Native;
        }
        return resolved;
    }
};

struct RenderTargetExtent {
    PixelExtent physical;
    PixelExtent logical;
    RenderResolutionDomain domain = RenderResolutionDomain::AuthoredExact;
    ResolutionUniformSemantic uniformSemantic =
        ResolutionUniformSemantic::AuthoredLogical;
    uint64_t resolutionEpoch = 0;

    [[nodiscard]] bool valid() const {
        return physical.valid() && logical.valid();
    }
};

} // namespace SceneRuntime
