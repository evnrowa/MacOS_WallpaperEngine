#pragma once

#include <array>
#include <cstdint>

#include <glm/glm.hpp>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace SceneRuntime {

// Renderer-owned state for Wallpaper Engine's directional three-cascade
// shadow atlas.  The original runtime stores three horizontal tiles and
// refreshes only the dirty cascade(s); keeping the state separate makes that
// lifetime explicit and prevents the model color path from owning shadow RTs.
struct SceneDirectionalShadowState {
    static constexpr uint32_t kCascadeCount = 3;
    static constexpr uint32_t kTileSize = 256;

#ifdef __OBJC__
    id<MTLRenderPipelineState> depthPipeline = nil;
    id<MTLDepthStencilState> depthState = nil;
    id<MTLSamplerState> comparisonSampler = nil;
    id<MTLTexture> atlas = nil;
    std::array<id<MTLTexture>, kCascadeCount> tiles = {nil, nil, nil};
#endif

    std::array<glm::mat4, kCascadeCount> projection = {
        glm::mat4(0.0f), glm::mat4(0.0f), glm::mat4(0.0f)};
    std::array<glm::vec4, kCascadeCount> atlasTransform = {
        glm::vec4(0.0f), glm::vec4(0.0f), glm::vec4(0.0f)};
    uint8_t validMask = 0;
    int directionalLightIndex = -1;
    const void* sceneIdentity = nullptr;
    bool initializationFailed = false;

    void invalidateCascades() {
        projection = {glm::mat4(0.0f), glm::mat4(0.0f), glm::mat4(0.0f)};
        validMask = 0;
        directionalLightIndex = -1;
    }

    void reset() {
#ifdef __OBJC__
        depthPipeline = nil;
        depthState = nil;
        comparisonSampler = nil;
        atlas = nil;
        tiles = {nil, nil, nil};
#endif
        invalidateCascades();
        atlasTransform = {glm::vec4(0.0f), glm::vec4(0.0f), glm::vec4(0.0f)};
        sceneIdentity = nullptr;
        initializationFailed = false;
    }
};

} // namespace SceneRuntime
