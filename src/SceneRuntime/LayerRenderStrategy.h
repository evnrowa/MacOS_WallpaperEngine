#pragma once

#include <cstddef>

#include <glm/glm.hpp>

#include "SceneObject.h"

namespace SceneRuntime {

struct LayerRenderStrategyData {
    int deferredFinalSceneEffectIndex = -1;
    int effectDrawPassCount = 0;
    bool directToSceneEligible = false;
    bool skipMaterialAndEffects = false;
    bool neutralOpacityBypassed = false;
};

struct LayerRenderStrategyObservation {
    bool deferredFinal = false;
    bool directToSceneEligible = false;
    bool skipMaterialAndEffects = false;
    bool basicSkipShape = false;
    bool singleDeferredGenericCandidate = false;
    bool materialCountOne = false;
    bool materialUntargeted = false;
    bool materialGeneric = false;
    bool colorBlendZero = false;
    bool neutralOpacityBypassed = false;
    int effectDrawPassCount = 0;
    int nonDeferredDrawPasses = 0;
};

struct LayerRenderStrategyResult {
    LayerRenderStrategyData strategy;
    LayerRenderStrategyObservation observation;
    bool cacheable = false;
};

struct LayerRenderStrategyCacheEntry {
    bool valid = false;
    const SceneObject* objectPtr = nullptr;
    const ScenePass* materialPassesData = nullptr;
    const ScenePass* effectPassesData = nullptr;
    std::size_t materialPassCount = 0;
    std::size_t effectPassCount = 0;
    int colorBlendMode = 0;
    bool autosize = false;
    glm::vec2 cropOffset = glm::vec2(0.0f);
    LayerRenderStrategyResult result;
};

[[nodiscard]] LayerRenderStrategyResult evaluateLayerRenderStrategy(const SceneObject& obj);
[[nodiscard]] bool layerRenderStrategyCacheEntryMatches(
    const LayerRenderStrategyCacheEntry& entry,
    const SceneObject& obj);
void storeLayerRenderStrategyCacheEntry(
    LayerRenderStrategyCacheEntry& entry,
    const SceneObject& obj,
    const LayerRenderStrategyResult& result);

} // namespace SceneRuntime
