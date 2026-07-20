#include "EffectOptimizationMetalPreflight.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <map>
#include <optional>
#include <string>

#include "FrameUniformLiftLowering.h"
#include "Metal/WEEffectPipelineCache.h"
#include "SceneRuntime/SceneRuntime.h"
#include "WallpaperEngine/Assets/AssetLocator.h"

namespace SceneRuntime::EffectOptimization {
namespace {

struct CandidatePasses {
    const ScenePass* helper = nullptr;
    const ScenePass* main = nullptr;
};

[[nodiscard]] CandidatePasses findCandidatePasses(const SceneRuntime& scene) {
    CandidatePasses result;
    for (const auto& object : scene.objects) {
        for (const auto& pass : object.effectPasses) {
            if (pass.shaderName == "effects/333_blob_state") {
                if (result.helper != nullptr) return {};
                result.helper = &pass;
            } else if (pass.shaderName == "effects/333") {
                if (result.main != nullptr) return {};
                result.main = &pass;
            }
        }
    }
    return result;
}

[[nodiscard]] std::map<std::string, int> effectiveCombos(
    const ScenePass& pass,
    bool mainPass) {
    std::map<std::string, int> result = pass.combos;
    for (const auto& [key, value] : pass.overrideCombos) result[key] = value;
    if (mainPass) result["WE_FRAME_UNIFORM_LIFT_GPU"] = 1;
    // Renderer inference observes the helper target in slot 1 on the main
    // pass. Freezing the same value here makes preflight and first draw use
    // the same shader variant.
    if (!result.contains("MASK")) result["MASK"] = mainPass ? 1 : 0;
    return result;
}

[[nodiscard]] bool validPipeline(
    const Metal::WEPipeline* pipeline,
    std::string_view label,
    EffectOptimizationMetalPreflightResult* result) {
    if (pipeline == nullptr || !pipeline->ok) {
        result->detail = std::string(label) + " shader compile failed";
        if (pipeline != nullptr && !pipeline->error.empty()) {
            result->detail += ": " + pipeline->error;
        }
        return false;
    }
    result->shaderCompileSucceeded = true;
    if (!pipeline->pso) {
        result->detail = std::string(label) + " Metal pipeline is missing";
        return false;
    }
    return true;
}

}  // namespace

EffectOptimizationMetalPreflightResult preflightFrameUniformLiftCandidate(
    const SceneRuntime& scene,
    WallpaperEngine::Assets::AssetLocator& assets,
    id<MTLDevice> device,
    const EffectOptimizationMetalPreflightInjection& injection) {
    EffectOptimizationMetalPreflightResult result;
    if (device == nil) {
        result.detail = "Metal device is unavailable";
        return result;
    }
    const CandidatePasses passes = findCandidatePasses(scene);
    if (passes.helper == nullptr || passes.main == nullptr) {
        result.detail = "candidate helper/main passes are not unique";
        return result;
    }
    if (injection.shaderCompileFailure) {
        result.detail = "injected shader compile failure";
        return result;
    }

    Metal::WEEffectPipelineCache pipelines(device);
    const auto helperCombos = effectiveCombos(*passes.helper, false);
    const Metal::WEPipeline* helper = pipelines.get(
        passes.helper->shaderName,
        helperCombos,
        assets,
        MTLPixelFormatRGBA32Float,
        static_cast<uint8_t>(passes.helper->blending));
    if (!validPipeline(helper, "helper", &result)) return result;

    const auto mainCombos = effectiveCombos(*passes.main, true);
    const Metal::WEPipeline* main = pipelines.get(
        passes.main->shaderName,
        mainCombos,
        assets,
        MTLPixelFormatBGRA8Unorm,
        static_cast<uint8_t>(passes.main->blending));
    if (!validPipeline(main, "main candidate", &result)) return result;

    auto fallbackCombos = mainCombos;
    fallbackCombos["WE_FRAME_UNIFORM_LIFT_GPU"] = 0;
    const Metal::WEPipeline* fallback = pipelines.get(
        passes.main->shaderName,
        fallbackCombos,
        assets,
        MTLPixelFormatBGRA8Unorm,
        static_cast<uint8_t>(passes.main->blending));
    if (!validPipeline(fallback, "main runtime fallback", &result)) return result;
    result.shaderCompileSucceeded = true;
    if (injection.pipelineCreationFailure) {
        result.detail = "injected Metal pipeline creation failure";
        return result;
    }
    result.pipelineCreationSucceeded = true;

    if (injection.resourceAllocationFailure) {
        result.detail = "injected helper texture allocation failure";
        return result;
    }
    MTLTextureDescriptor* descriptor = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                 width:kFrameUniformLiftStateWidth
                                height:kFrameUniformLiftStateHeight
                             mipmapped:NO];
    descriptor.storageMode = MTLStorageModePrivate;
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    if (texture == nil || texture.width != kFrameUniformLiftStateWidth ||
        texture.height != kFrameUniformLiftStateHeight ||
        texture.pixelFormat != MTLPixelFormatRGBA32Float) {
        result.detail = "helper texture allocation/contract validation failed";
        return result;
    }
    texture.label = @"EffectOptimizer.FrameUniformLift.Preflight";
    result.resourceAllocationSucceeded = true;
    result.detail =
        "helper/candidate/fallback shaders, pipelines and 80x1 RGBA32F resource passed";
    return result;
}

}  // namespace SceneRuntime::EffectOptimization
