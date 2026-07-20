#pragma once

#import <Metal/Metal.h>

#include <functional>
#include <optional>
#include <string>

namespace SceneRuntime {

struct FrameEncoderStats;

struct DeferredFinalRoiConfig {
    bool enabled = false;
    bool gpuReduction = true;
    bool trace = false;
    bool sceneScissor = false;
    bool backoff = true;
    int maxProbesPerFrame = 1;
    int probeInterval = 30;
    int minUsefulProbeInterval = 16;
    int warmupProbeInterval = 8;
    float motionThreshold = 0.0015f;
    int backoffMax = 600;
    int scanStep = 4;
    int threshold = 2;
    float maxUsefulRatio = 0.70f;
    float guardEnv = -1.0f;
};

struct DeferredFinalRoiPlan {
    std::optional<MTLScissorRect> scissor;
    bool probeThisFrame = false;
};

DeferredFinalRoiConfig deferredFinalRoiConfig(bool enabledByContext);

DeferredFinalRoiPlan planDeferredFinalRoi(
    const DeferredFinalRoiConfig& config,
    const std::string& roiKey,
    int width,
    int height,
    FrameEncoderStats& frameStats);

bool applyDeferredFinalRoiPlan(
    const DeferredFinalRoiConfig& config,
    const DeferredFinalRoiPlan& plan,
    const std::string& roiKey,
    FrameEncoderStats& frameStats,
    bool drawSucceeded);

bool scheduleDeferredFinalRoiReadback(
    const DeferredFinalRoiConfig& config,
    const std::string& roiKey,
    id<MTLDevice> device,
    id<MTLCommandBuffer> cmd,
    id<MTLTexture> localRT,
    int width,
    int height,
    FrameEncoderStats& frameStats,
    const std::function<void()>& endSceneEncoderForProbe);

void cancelDeferredFinalRoiProbe(const std::string& roiKey);
void clearDeferredFinalRoiState();

} // namespace SceneRuntime
