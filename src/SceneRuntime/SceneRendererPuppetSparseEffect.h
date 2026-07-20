#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

#include <glm/glm.hpp>

namespace SceneRuntime {

struct PuppetSparseEffectPlan;

struct PuppetSparseEffectExecutionRequest {
    const PuppetSparseEffectPlan* plan = nullptr;
#ifdef __OBJC__
    id<MTLTexture> source = nil;
#endif
    std::string sourceName;
    uint64_t sourceGeneration = 0;
    float objectAlpha = 1.0f;
    glm::vec4 objectColor = glm::vec4(1.0f);
    bool routeEnabled = false;
    bool hasClipPasses = false;
    bool hasDeferredFinalPass = false;
    bool hasMotionOutput = false;
    bool usesSubrectCanvas = false;
    // Diagnostics-only geometry-domain facts. They are deliberately absent
    // from the effect generation tuple: bone motion still requires final
    // skinning, but does not by itself invalidate texture-space effects.
    uint32_t geometryBoneCount = 0;
    uint32_t changedBoneCount = 0;
};

struct PuppetSparseEffectExecutionResult {
    bool attempted = false;
    bool committed = false;
    bool wholeResultHit = false;
#ifdef __OBJC__
    id<MTLTexture> current = nil;
#endif
    std::string currentName;
    std::string reason;
    size_t prefixEndPassIndex = 0;
    size_t drawCursorAdvance = 0;
    size_t dirtyGroups = 0;
    size_t waves = 0;
    size_t effectEncoders = 0;
    size_t groupDraws = 0;
    size_t scissorDraws = 0;
    size_t seedCopies = 0;
    size_t patchCopies = 0;
    uint64_t fullPixelPasses = 0;
    uint64_t localPixelPasses = 0;
    uint64_t persistentBytes = 0;
};

}  // namespace SceneRuntime
