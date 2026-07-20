#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

#include <glm/glm.hpp>

namespace SceneRuntime {

struct PuppetEffectRuntimePlan;
struct ScenePass;

// Narrow renderer/executor boundary for the Experimental PUEC route. The
// engine/headless default remains off; the macOS Experimental settings surface
// owns its independently persisted default-on policy. The executor never
// mutates the caller's image cursor. It writes only into
// renderer-owned private textures and publishes `current` when the complete
// chain has compiled, validated and encoded successfully.
struct PuppetEffectCompactExecutionRequest {
    const PuppetEffectRuntimePlan* plan = nullptr;
#ifdef __OBJC__
    id<MTLTexture> source = nil;
    MTLPixelFormat destinationPixelFormat = MTLPixelFormatInvalid;
#endif
    std::string sourceName;
    const ScenePass* sourceMaterialPass = nullptr;
    float objectAlpha = 1.0f;
    glm::vec4 objectColor = glm::vec4(1.0f);
    bool routeEnabled = false;
    bool allowExperimentalCandidate = false;
    bool directSourceEmission = false;
    bool sourceTexturePreservesStraightAlpha = false;
    bool sourceIsStraightEffectSource = false;
    bool hasClipPasses = false;
    bool hasDeferredFinalPass = false;
    bool hasMotionOutput = false;
    bool usesSubrectCanvas = false;
};

struct PuppetEffectCompactExecutionResult {
    bool attempted = false;
    bool committed = false;
#ifdef __OBJC__
    id<MTLTexture> current = nil;
#endif
    std::string currentName;
    std::string reason;
    size_t activeDrawPasses = 0;
    size_t drawCursorAdvance = 0;
    size_t effectEncoders = 0;
    size_t groupDraws = 0;
    size_t sourceCopies = 0;
    size_t sourceDraws = 0;
    bool directSourceEmitted = false;
    uint64_t compactPixelPasses = 0;
    uint64_t fullPixelPasses = 0;
};

}  // namespace SceneRuntime
