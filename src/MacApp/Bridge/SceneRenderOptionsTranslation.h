#pragma once

#include <cstdint>

#include "Metal/MetalRendererOptions.h"

namespace SceneMacOS {

struct RenderOptionsRequest {
    double maxFps = 0.0;
    bool adaptiveFrameRate = false;
    float metalfxScale = 0.75f;
    std::int64_t metalfxPolicy = 0;
    std::int64_t outputScalingMode = 2;
    bool aggressiveOptimization = false;
    std::int64_t dynamicDistortionQuality = 0;
    std::int64_t maskBoundaryReconstructionQuality = 0;
    std::int64_t antiAliasingSampleCount = 1;
    bool frameInterpolation = false;
    bool shaderMotionInjection = false;
    bool dynamicResolution = false;
    bool loadActionDontCare = false;
    bool godraysSamplePairing = false;
    bool deferredFinalRoi = false;
    bool lazyImagePingRts = false;
    bool puppetEffectCompaction = false;
    bool puppetSparseTemporalEffects = false;
    bool textSupersampling = false;
};

struct RenderOptionsEnvironment {
    bool frameInterpolationAvailable = false;
    bool sceneHasVideo = false;
};

struct RenderOptionsTranslation {
    Metal::MetalRendererOptions options;
    bool metalfxChanged = false;
    bool msaaChanged = false;
    bool frameInterpolationChanged = false;
    bool shouldLogMsaaWarning = false;
    bool shouldLogFrameInterpolationAfterUpscale = false;
};

RenderOptionsTranslation translateRenderOptions(
    const Metal::MetalRendererOptions& current,
    const RenderOptionsRequest& request,
    const RenderOptionsEnvironment& environment);

int rawMetalFXPolicy(Metal::MetalFXRoutingPolicy policy);
int rawOutputScalingMode(Metal::OutputScalingMode mode);
int rawDynamicDistortionQuality(Metal::DynamicDistortionQuality quality);
int rawMaskBoundaryReconstructionQuality(
    Metal::MaskBoundaryReconstructionQuality quality);

} // namespace SceneMacOS
