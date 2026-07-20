#include "LayerRenderStrategy.h"
#include "EffectIdentityBypass.h"

#include <cmath>
#include <map>
#include <optional>

namespace SceneRuntime {
namespace {

bool passVisibilityCanChange(const ScenePass& pass) {
    return pass.effectVisible && pass.effectVisible->property != nullptr;
}

bool effectUsesVertexDisplacement(const ScenePass& pass) {
    // Deferred scene composite feeds NDC clip vertices. Effects that offset
    // vertex positions in object-pixel space must stay on the local ping path.
    if (pass.shaderName != "effects/foliagesway") return false;
    auto modeFromCombos = [](const std::map<std::string, int>& combos) -> std::optional<int> {
        auto it = combos.find("MODE");
        return it != combos.end() ? std::optional<int>(it->second) : std::nullopt;
    };
    if (auto mode = modeFromCombos(pass.overrideCombos)) return *mode != 0;
    if (auto mode = modeFromCombos(pass.combos)) return *mode != 0;
    return false;
}

bool effectWritesCoverageAlpha(const ScenePass& pass) {
    // Coverage-alpha effects need the object-local base composite; deferring
    // them after the base quad has hit the scene cannot "un-draw" coverage.
    return pass.shaderName.find("Simple_Audio_Bars") != std::string::npos;
}

bool effectNeedsLocalPingState(const ScenePass& pass) {
    auto bindingRequiresLocalPingState = [](const std::string& name) {
        return name != "previous" &&
               (name.rfind("_rt_", 0) == 0 || name.rfind("_alias_", 0) == 0);
    };
    if (pass.source.has_value() && bindingRequiresLocalPingState(*pass.source)) return true;
    for (const auto& binding : pass.textures) {
        if (bindingRequiresLocalPingState(binding.name)) return true;
    }
    for (const auto& [slot, name] : pass.binds) {
        (void)slot;
        if (bindingRequiresLocalPingState(name)) return true;
    }
    return false;
}

bool effectCanConsumeRawBaseTexture(const ScenePass& pass) {
    // tb.rdc: threebody's `sa3` glow renders genericimage4 into an object RT
    // first (baking g_Color4/object alpha), then the deferred `effects/pulse`
    // pass samples that materialized RT while compositing to the scene. Feeding
    // the raw texture directly drops the authored tint/alpha and collapses the
    // star halo.
    if (pass.shaderName == "effects/pulse") return false;
    return true;
}

bool renderStrategyCacheable(const SceneObject& obj) {
    for (const auto& pass : obj.materialPasses) {
        if (passVisibilityCanChange(pass)) return false;
    }
    for (const auto& pass : obj.effectPasses) {
        if (passVisibilityCanChange(pass)) return false;
    }
    return true;
}

} // namespace

LayerRenderStrategyResult evaluateLayerRenderStrategy(const SceneObject& obj) {
    LayerRenderStrategyResult result;
    LayerRenderStrategyData& strat = result.strategy;
    LayerRenderStrategyObservation& observation = result.observation;
    result.cacheable = renderStrategyCacheable(obj);
    const bool bypassNeutralOpacity = canBypassNeutralOpacityEffect(obj, 0);
    strat.neutralOpacityBypassed = bypassNeutralOpacity;
    observation.neutralOpacityBypassed = bypassNeutralOpacity;
    if (effectIdentityBypassEnabled() && !obj.effectPasses.empty() &&
        obj.effectPasses.front().certifiedIdentityClass !=
            ScenePass::CertifiedIdentityClass::None) {
        // The scalar can be mutated by property/script bindings before this
        // frame's evaluation. Re-evaluate the proof every frame.
        result.cacheable = false;
    }

    for (size_t passIndex = 0; passIndex < obj.effectPasses.size(); ++passIndex) {
        const auto& pass = obj.effectPasses[passIndex];
        if (bypassNeutralOpacity && passIndex == 0) continue;
        if (scenePassEffectVisible(pass) && pass.type != PassType::Swap &&
            !pass.auxiliary) {
            strat.effectDrawPassCount++;
        }
    }

    if (obj.colorBlendMode == 0) {
        for (std::size_t i = obj.effectPasses.size(); i > 0; --i) {
            const ScenePass& candidate = obj.effectPasses[i - 1];
            if (!scenePassEffectVisible(candidate)) continue;
            if (bypassNeutralOpacity && i - 1 == 0) continue;
            if (candidate.type == PassType::Swap) continue;
            if (candidate.auxiliary) continue;
            if (candidate.type == PassType::Material &&
                !candidate.source.has_value() &&
                !candidate.target.has_value() &&
                !effectUsesVertexDisplacement(candidate) &&
                !effectWritesCoverageAlpha(candidate) &&
                !effectNeedsLocalPingState(candidate)) {
                strat.deferredFinalSceneEffectIndex = static_cast<int>(i - 1);
            }
            break;
        }
    }

    strat.directToSceneEligible =
        obj.materialPasses.size() == 1 &&
        strat.effectDrawPassCount == 0 &&
        strat.deferredFinalSceneEffectIndex < 0 &&
        obj.colorBlendMode == 0 &&
        !obj.materialPasses[0].target.has_value();

    observation.materialCountOne = obj.materialPasses.size() == 1;
    observation.materialUntargeted =
        observation.materialCountOne && !obj.materialPasses[0].target.has_value();
    observation.materialGeneric =
        observation.materialCountOne &&
        (obj.materialPasses[0].shaderName.empty() ||
         obj.materialPasses[0].shaderName.rfind("genericimage", 0) == 0);
    observation.colorBlendZero = obj.colorBlendMode == 0;
    observation.basicSkipShape =
        strat.deferredFinalSceneEffectIndex >= 0 &&
        observation.materialCountOne &&
        observation.colorBlendZero &&
        observation.materialUntargeted &&
        observation.materialGeneric;

    if (observation.basicSkipShape) {
        for (std::size_t i = 0; i < obj.effectPasses.size(); ++i) {
            if (!scenePassEffectVisible(obj.effectPasses[i])) continue;
            if (bypassNeutralOpacity && i == 0) continue;
            if (obj.effectPasses[i].type == PassType::Swap) continue;
            if (static_cast<int>(i) == strat.deferredFinalSceneEffectIndex) continue;
            observation.nonDeferredDrawPasses++;
        }
        const bool restoresCroppedAutosizeCanvas =
            obj.autosize &&
            (std::abs(obj.cropOffset.x) > 0.001f ||
             std::abs(obj.cropOffset.y) > 0.001f);
        const ScenePass& deferredPass = obj.effectPasses[static_cast<std::size_t>(
            strat.deferredFinalSceneEffectIndex)];
        strat.skipMaterialAndEffects =
            (observation.nonDeferredDrawPasses == 0) &&
            !restoresCroppedAutosizeCanvas &&
            effectCanConsumeRawBaseTexture(deferredPass);
    }

    observation.deferredFinal = strat.deferredFinalSceneEffectIndex >= 0;
    observation.directToSceneEligible = strat.directToSceneEligible;
    observation.skipMaterialAndEffects = strat.skipMaterialAndEffects;
    observation.singleDeferredGenericCandidate =
        observation.basicSkipShape && observation.nonDeferredDrawPasses == 0;
    observation.effectDrawPassCount = strat.effectDrawPassCount;

    return result;
}

bool layerRenderStrategyCacheEntryMatches(
    const LayerRenderStrategyCacheEntry& entry,
    const SceneObject& obj)
{
    return entry.valid &&
           entry.result.cacheable &&
           entry.objectPtr == &obj &&
           entry.materialPassesData == obj.materialPasses.data() &&
           entry.effectPassesData == obj.effectPasses.data() &&
           entry.materialPassCount == obj.materialPasses.size() &&
           entry.effectPassCount == obj.effectPasses.size() &&
           entry.colorBlendMode == obj.colorBlendMode &&
           entry.autosize == obj.autosize &&
           entry.cropOffset == obj.cropOffset;
}

void storeLayerRenderStrategyCacheEntry(
    LayerRenderStrategyCacheEntry& entry,
    const SceneObject& obj,
    const LayerRenderStrategyResult& result)
{
    entry.valid = result.cacheable;
    entry.objectPtr = &obj;
    entry.materialPassesData = obj.materialPasses.data();
    entry.effectPassesData = obj.effectPasses.data();
    entry.materialPassCount = obj.materialPasses.size();
    entry.effectPassCount = obj.effectPasses.size();
    entry.colorBlendMode = obj.colorBlendMode;
    entry.autosize = obj.autosize;
    entry.cropOffset = obj.cropOffset;
    entry.result = result;
}

} // namespace SceneRuntime
