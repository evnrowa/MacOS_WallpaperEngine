#include "SceneRenderOptionsTranslation.h"

#include <algorithm>
#include <cmath>

namespace SceneMacOS {
namespace {

int normalizedSampleCount(std::int64_t rawValue) {
    switch (rawValue) {
        case 2:
        case 4:
        case 8:
            return rawValue;
        default:
            return 1;
    }
}

Metal::MetalFXRoutingPolicy normalizedMetalFXPolicy(std::int64_t rawValue) {
    switch (rawValue) {
        case 1:
            return Metal::MetalFXRoutingPolicy::Native;
        case 2:
            return Metal::MetalFXRoutingPolicy::Spatial;
        case 3:
            return Metal::MetalFXRoutingPolicy::Temporal;
        default:
            return Metal::MetalFXRoutingPolicy::Automatic;
    }
}

Metal::OutputScalingMode normalizedOutputScalingMode(std::int64_t rawValue) {
    switch (rawValue) {
        case 0:
            return Metal::OutputScalingMode::Stretch;
        case 1:
            return Metal::OutputScalingMode::Contain;
        default:
            return Metal::OutputScalingMode::Cover;
    }
}

Metal::DynamicDistortionQuality normalizedDynamicDistortionQuality(std::int64_t rawValue) {
    switch (rawValue) {
        case 1:
            return Metal::DynamicDistortionQuality::Balanced;
        case 2:
            return Metal::DynamicDistortionQuality::Aggressive;
        case 3:
            return Metal::DynamicDistortionQuality::Auto;
        default:
            return Metal::DynamicDistortionQuality::Off;
    }
}

Metal::MaskBoundaryReconstructionQuality normalizedMaskBoundaryQuality(std::int64_t rawValue) {
    switch (rawValue) {
        case 1:
            return Metal::MaskBoundaryReconstructionQuality::Balanced;
        case 2:
            return Metal::MaskBoundaryReconstructionQuality::Performance;
        default:
            return Metal::MaskBoundaryReconstructionQuality::Off;
    }
}

} // namespace

RenderOptionsTranslation translateRenderOptions(
    const Metal::MetalRendererOptions& current,
    const RenderOptionsRequest& request,
    const RenderOptionsEnvironment& environment) {
    RenderOptionsTranslation result;
    result.options = current;

    const int sampleCount = normalizedSampleCount(request.antiAliasingSampleCount);
    const Metal::MetalFXRoutingPolicy metalfxPolicy =
        normalizedMetalFXPolicy(request.metalfxPolicy);
    const bool frameInterpolation =
        request.frameInterpolation &&
        metalfxPolicy != Metal::MetalFXRoutingPolicy::Automatic &&
        environment.frameInterpolationAvailable &&
        !environment.sceneHasVideo;
    const bool manualUpscale =
        metalfxPolicy == Metal::MetalFXRoutingPolicy::Spatial ||
        metalfxPolicy == Metal::MetalFXRoutingPolicy::Temporal;

    result.metalfxChanged =
        current.metalfxPolicy != metalfxPolicy ||
        std::fabs(current.metalfxScale - request.metalfxScale) > 0.0001f;
    result.msaaChanged = current.msaaSampleCount != sampleCount;
    result.frameInterpolationChanged =
        current.enableFrameInterpolation != frameInterpolation;
    result.shouldLogMsaaWarning = result.msaaChanged && sampleCount > 1;
    result.shouldLogFrameInterpolationAfterUpscale =
        frameInterpolation && manualUpscale;

    result.options.maxFps = std::max(0.0, request.maxFps);
    result.options.enableAdaptiveFrameRate = request.adaptiveFrameRate;
    result.options.metalfxScale = request.metalfxScale;
    result.options.metalfxPolicy = metalfxPolicy;
    result.options.outputScalingMode =
        normalizedOutputScalingMode(request.outputScalingMode);
    result.options.enableAggressiveOptimization = request.aggressiveOptimization;
    result.options.dynamicDistortionQuality =
        normalizedDynamicDistortionQuality(request.dynamicDistortionQuality);
    result.options.maskBoundaryReconstructionQuality =
        normalizedMaskBoundaryQuality(request.maskBoundaryReconstructionQuality);
    result.options.msaaSampleCount = sampleCount;
    result.options.enableFrameInterpolation = frameInterpolation;
    result.options.enableShaderMotionInjection =
        metalfxPolicy == Metal::MetalFXRoutingPolicy::Temporal &&
        request.shaderMotionInjection;
    result.options.enableDynamicResolution =
        manualUpscale && request.dynamicResolution;
    result.options.enableLoadActionDontCare = request.loadActionDontCare;
    result.options.enableGodraysSamplePairing = request.godraysSamplePairing;
    result.options.enableDeferredFinalRoi = request.deferredFinalRoi;
    result.options.enableLazyImagePingRts = request.lazyImagePingRts;
    result.options.enablePuppetEffectCompaction =
        request.puppetEffectCompaction;
    result.options.enablePuppetSparseTemporalEffects =
        request.puppetSparseTemporalEffects;
    result.options.enableTextSupersampling = request.textSupersampling;
    return result;
}

int rawMetalFXPolicy(Metal::MetalFXRoutingPolicy policy) {
    switch (policy) {
        case Metal::MetalFXRoutingPolicy::Native:
            return 1;
        case Metal::MetalFXRoutingPolicy::Spatial:
            return 2;
        case Metal::MetalFXRoutingPolicy::Temporal:
            return 3;
        case Metal::MetalFXRoutingPolicy::Automatic:
        default:
            return 0;
    }
}

int rawOutputScalingMode(Metal::OutputScalingMode mode) {
    switch (mode) {
        case Metal::OutputScalingMode::Stretch:
            return 0;
        case Metal::OutputScalingMode::Contain:
            return 1;
        case Metal::OutputScalingMode::Cover:
        default:
            return 2;
    }
}

int rawDynamicDistortionQuality(Metal::DynamicDistortionQuality quality) {
    switch (quality) {
        case Metal::DynamicDistortionQuality::Auto:
            return 3;
        case Metal::DynamicDistortionQuality::Balanced:
            return 1;
        case Metal::DynamicDistortionQuality::Aggressive:
            return 2;
        case Metal::DynamicDistortionQuality::Off:
        default:
            return 0;
    }
}

int rawMaskBoundaryReconstructionQuality(
    Metal::MaskBoundaryReconstructionQuality quality) {
    switch (quality) {
        case Metal::MaskBoundaryReconstructionQuality::Balanced:
            return 1;
        case Metal::MaskBoundaryReconstructionQuality::Performance:
            return 2;
        case Metal::MaskBoundaryReconstructionQuality::Off:
        default:
            return 0;
    }
}

} // namespace SceneMacOS
