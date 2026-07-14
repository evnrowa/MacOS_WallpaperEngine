// SceneRendererEffectProfile.h — effect-pass CPU profiling, extracted from
// SceneRendererImageObject.mm (mechanical split, no behavior change).
//
// Gated behind SCENE_EFFECT_PROFILE=1; an atexit hook dumps a [EffectProfile]
// report. The stats map + mutex are function-local statics inside the .mm, so this
// is independent of clearImageObjectStaticCaches(). Only the two entry points the
// renderer calls are exposed with external linkage.
#pragma once

#import <Metal/Metal.h>

#include <cstdint>
#include <array>
#include <string>

#include "SceneObject.h"
#include "ScenePass.h"

namespace SceneRuntime {

struct SceneRuntime;

bool effectPassProfileEnabled();

void recordEffectPassProfile(const SceneObject& obj,
                             const ScenePass& pass,
                             size_t effectPassIndex,
                             const SceneRuntime& scene,
                             const std::string& dstName,
                             int width,
                             int height,
                             const std::array<id<MTLTexture>, 16>& textureSlots,
                             const std::array<std::string, 16>& textureNames,
                             id<MTLTexture> currentTexture,
                             id<MTLTexture> destinationTexture,
                             const MTLScissorRect* scissor,
                             bool explicitTarget,
                             bool distortionTarget,
                             bool fileMask,
                             bool fbFetch,
                             bool fallback,
                             uint32_t shaderDependencyMask,
                             uint64_t cpuNs);

// Optional targeted GPU timestamp sampling for R8. The filter is supplied via
// SCENE_EFFECT_GPU_PROFILE accepts "1"/"*" for all, legacy substring filters,
// or exact `id:`, `shader:`, and `key:<objectId>|<shader>` selectors.
// It remains independent from SCENE_EFFECT_PROFILE so ordinary dependency
// reports do not perturb encoder timing.
bool effectPassGpuProfileMatches(const SceneObject& obj, const ScenePass& pass);
id<MTLCounterSampleBuffer> makeEffectPassGpuSampleBuffer(
    id<MTLDevice> device,
    const SceneObject& obj,
    const ScenePass& pass);
void attachEffectPassGpuSamples(MTLRenderPassDescriptor* descriptor,
                                id<MTLCounterSampleBuffer> sampleBuffer);
void scheduleEffectPassGpuProfile(id<MTLCommandBuffer> commandBuffer,
                                  id<MTLCounterSampleBuffer> sampleBuffer,
                                  const SceneObject& obj,
                                  const ScenePass& pass,
                                  const std::string& dstName);
void recordEffectPassGpuProfileUnavailable(const SceneObject& obj,
                                           const ScenePass& pass,
                                           const std::string& reason);

} // namespace SceneRuntime
