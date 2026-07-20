#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "EffectSampleReach.h"
#include "PuppetEffectDomainPlan.h"
#include "StaticMaskSupport.h"

namespace WallpaperEngine::Assets {
class AssetLocator;
}

namespace SceneRuntime {

struct SceneObject;

enum class PuppetEffectDependencyReason : uint8_t {
    None = 0,
    InvalidTopologyPlan,
    ReachUnsupported,
    MaskSupportUnavailable,
    InvalidMaskMapping,
    FootprintOverflow,
};

[[nodiscard]] const char* puppetEffectDependencyReasonName(
    PuppetEffectDependencyReason value) noexcept;

struct PuppetEffectDependencyStage {
    int effectInstanceId = -1;
    std::string effectName;
    std::vector<size_t> passIndices;
    bool localizedByMask = false;
    bool emptyMaskSupport = false;
    bool branchExpandsSupport = false;
    PuppetEffectPixelRect logicalMaskSupport;
    PuppetEffectPixelRect logicalInfluenceSupport;
    double primaryReachX = 0.0;
    double primaryReachY = 0.0;
    uint32_t serialSamplerGuardX = 0;
    uint32_t serialSamplerGuardY = 0;
    std::vector<StaticMaskSupport> maskProofs;
};

struct PuppetIslandDependencyFootprint {
    uint32_t islandIndex = 0;
    PuppetEffectPixelRect logicalCore;
    PuppetEffectPixelRect sourceFootprint;
    std::vector<uint32_t> intersectedStageIndices;
};

struct PuppetEffectDependencyPlan {
    bool supported = false;
    PuppetEffectDependencyReason reason =
        PuppetEffectDependencyReason::InvalidTopologyPlan;
    std::string detail;
    uint32_t logicalWidth = 0;
    uint32_t logicalHeight = 0;
    std::vector<PuppetEffectDependencyStage> stages;
    std::vector<PuppetIslandDependencyFootprint> islands;
};

[[nodiscard]] PuppetEffectDependencyPlan buildPuppetEffectDependencyPlan(
    const SceneObject& object,
    const PuppetEffectDomainPlan& topologyPlan,
    const EffectChainSampleReach& reach,
    WallpaperEngine::Assets::AssetLocator& assets);

}  // namespace SceneRuntime
