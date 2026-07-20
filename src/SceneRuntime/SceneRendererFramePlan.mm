#import "SceneRenderer.h"

#include "RenderTargetNames.h"
#include "RuntimeEnvOptions.h"
#include "SceneParallaxPolicy.h"
#include "SceneGraph.h"
#include "TransformResolver.h"
#include "WallpaperEngine/Assets/AssetLocator.h"

#include <algorithm>
#include <charconv>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace SceneRuntime {

const SceneGraph& SceneRenderer::sceneGraphForFrame(const SceneRuntime& scene) {
    const SceneObject* objectsData = scene.objects.empty() ? nullptr : scene.objects.data();
    const SceneModelObject* modelsData = scene.models.empty() ? nullptr : scene.models.data();
    const SceneParticleObject* particlesData = scene.particles.empty() ? nullptr : scene.particles.data();
    const SceneLight* lightsData = scene.lights.empty() ? nullptr : scene.lights.data();

    const bool cacheValid =
        m_sceneGraphCache.graph &&
        m_sceneGraphCache.scene == &scene &&
        m_sceneGraphCache.objectsData == objectsData &&
        m_sceneGraphCache.objectsSize == scene.objects.size() &&
        m_sceneGraphCache.modelsData == modelsData &&
        m_sceneGraphCache.modelsSize == scene.models.size() &&
        m_sceneGraphCache.particlesData == particlesData &&
        m_sceneGraphCache.particlesSize == scene.particles.size() &&
        m_sceneGraphCache.lightsData == lightsData &&
        m_sceneGraphCache.lightsSize == scene.lights.size() &&
        m_sceneGraphCache.nodeTransformSize == scene.nodeTransforms.size();
    if (!cacheValid) {
        m_sceneGraphCache.graph = std::make_unique<SceneGraph>(buildSceneGraph(scene));
        m_sceneGraphCache.scene = &scene;
        m_sceneGraphCache.objectsData = objectsData;
        m_sceneGraphCache.objectsSize = scene.objects.size();
        m_sceneGraphCache.modelsData = modelsData;
        m_sceneGraphCache.modelsSize = scene.models.size();
        m_sceneGraphCache.particlesData = particlesData;
        m_sceneGraphCache.particlesSize = scene.particles.size();
        m_sceneGraphCache.lightsData = lightsData;
        m_sceneGraphCache.lightsSize = scene.lights.size();
        m_sceneGraphCache.nodeTransformSize = scene.nodeTransforms.size();
    }
    return *m_sceneGraphCache.graph;
}

SceneRenderer::PreparedRenderPlanCache&
SceneRenderer::preparedRenderPlanForFrame(const SceneRuntime& scene) {
    static const bool kPreparedRenderPlan =
        envFlag("SCENE_PREPARED_RENDER_PLAN", true);
    const SceneObject* objectsData = scene.objects.empty() ? nullptr : scene.objects.data();
    const SceneModelObject* modelsData = scene.models.empty() ? nullptr : scene.models.data();
    const bool cacheValid = kPreparedRenderPlan &&
        m_preparedRenderPlan.valid &&
        m_preparedRenderPlan.scene == &scene &&
        m_preparedRenderPlan.objectsData == objectsData &&
        m_preparedRenderPlan.objectsSize == scene.objects.size() &&
        m_preparedRenderPlan.modelsData == modelsData &&
        m_preparedRenderPlan.modelsSize == scene.models.size();
    if (cacheValid) return m_preparedRenderPlan;

    auto& plan = m_preparedRenderPlan;
    plan.scene = &scene;
    plan.objectsData = objectsData;
    plan.objectsSize = scene.objects.size();
    plan.modelsData = modelsData;
    plan.modelsSize = scene.models.size();
    plan.dynamicFactsValid = false;
    plan.objectDynamicFacts.clear();
    plan.objectIndexById.clear();
    plan.objectIndexById.reserve(scene.objects.size());
    for (size_t i = 0; i < scene.objects.size(); ++i) {
        plan.objectIndexById.emplace(scene.objects[i].id, i);
    }

    plan.renderOrder.clear();
    plan.renderOrder.reserve(scene.objects.size());
    std::unordered_set<int> renderedIds;
    renderedIds.reserve(scene.objects.size());
    std::function<void(const SceneObject&)> addToRenderOrder;
    addToRenderOrder = [&](const SceneObject& obj) {
        for (const int dependencyId : obj.dependencies) {
            if (dependencyId == obj.id) continue;
            if (auto it = plan.objectIndexById.find(dependencyId);
                it != plan.objectIndexById.end()) {
                addToRenderOrder(scene.objects[it->second]);
            }
        }
        if (renderedIds.insert(obj.id).second) {
            plan.renderOrder.push_back(&obj);
        }
    };
    for (const auto& obj : scene.objects) addToRenderOrder(obj);

    static constexpr std::string_view kLayerCompositePrefix =
        "_rt_imageLayerComposite_";
    auto sourceObjectId = [](const std::string& name) -> std::optional<int> {
        if (name.size() <= kLayerCompositePrefix.size() ||
            name.compare(0, kLayerCompositePrefix.size(), kLayerCompositePrefix) != 0) {
            return std::nullopt;
        }
        const char* begin = name.data() + kLayerCompositePrefix.size();
        const char* end = std::find(begin, name.data() + name.size(), '_');
        if (end == name.data() + name.size() || end == begin) return std::nullopt;
        int objectId = -1;
        const auto parsed = std::from_chars(begin, end, objectId);
        if (parsed.ec != std::errc{} || parsed.ptr != end || objectId < 0) {
            return std::nullopt;
        }
        return objectId;
    };
    auto scanPasses = [&](const std::vector<ScenePass>& passes,
                          auto&& appendObjectId) {
        for (const auto& pass : passes) {
            for (const auto& binding : pass.textures) {
                if (auto objectId = sourceObjectId(binding.name)) appendObjectId(*objectId);
            }
            for (const auto& [slot, name] : pass.binds) {
                (void)slot;
                if (auto objectId = sourceObjectId(name)) appendObjectId(*objectId);
            }
        }
    };

    plan.imageLayerCompositeSourceIds.clear();
    for (const auto& obj : scene.objects) {
        auto append = [&](int objectId) {
            plan.imageLayerCompositeSourceIds.insert(objectId);
        };
        scanPasses(obj.materialPasses, append);
        scanPasses(obj.effectPasses, append);
    }

    plan.modelLayerCompositeSourceIds.clear();
    plan.modelLayerCompositeSourceIds.resize(scene.models.size());
    for (size_t i = 0; i < scene.models.size(); ++i) {
        std::unordered_set<int> uniqueIds;
        scanPasses(scene.models[i].materialPasses,
                   [&](int objectId) { uniqueIds.insert(objectId); });
        auto& ids = plan.modelLayerCompositeSourceIds[i];
        ids.assign(uniqueIds.begin(), uniqueIds.end());
        std::sort(ids.begin(), ids.end());
    }

    plan.valid = true;
    return plan;
}

void SceneRenderer::refreshPreparedDynamicFacts(
    const SceneRuntime& scene,
    WallpaperEngine::Assets::AssetLocator& assets,
    PreparedRenderPlanCache& preparedPlan) {
    auto shaderUsesDynamicInputs = [&](const std::string& shaderName) -> bool {
        if (shaderName.empty()) return false;
        if (auto it = m_shaderDynamicCache.find(shaderName); it != m_shaderDynamicCache.end()) {
            return it->second;
        }

        auto containsDynamicToken = [](const std::string& source) -> bool {
            static constexpr const char* kTokens[] = {
                "g_Time",
                "g_AudioSpectrum",
                "AUDIOPROCESSING",
                "g_Mouse",
                "g_Cursor",
                "linkMouse",
                "lockToPointer",
            };
            for (const char* token : kTokens) {
                if (source.find(token) != std::string::npos) return true;
            }
            return false;
        };

        bool dynamic = false;
        try {
            dynamic = dynamic || containsDynamicToken(assets.vertexShader(shaderName));
        } catch (...) {
        }
        try {
            dynamic = dynamic || containsDynamicToken(assets.fragmentShader(shaderName));
        } catch (...) {
        }
        m_shaderDynamicCache[shaderName] = dynamic;
        return dynamic;
    };

    auto textureBindingIsDynamic = [&](const std::string& name) -> bool {
        if (name.empty()) return false;
        if (name == "previous") return true;
        if (name == "$mediaPreviousThumbnail" || name == "$mediaThumbnail") return true;
        if (scene.videoControls.find(name) != scene.videoControls.end()) return true;
        return false;
    };

    auto shaderHasTemporalInputs = [&](const std::string& shaderName) -> bool {
        if (shaderName == "genericimage2" ||
            shaderName == "genericimage3" ||
            shaderName == "genericimage4") {
            return false;
        }
        return shaderUsesDynamicInputs(shaderName);
    };

    auto passHasDynamicInputs = [&](const ScenePass& pass) -> bool {
        if (pass.effectVisible && pass.effectVisible->property != nullptr) return true;
        if (shaderUsesDynamicInputs(pass.shaderName)) return true;
        if (pass.source.has_value() && textureBindingIsDynamic(*pass.source)) return true;
        if (pass.target.has_value() && textureBindingIsDynamic(*pass.target)) return true;
        for (const auto& tb : pass.textures) {
            if (textureBindingIsDynamic(tb.name)) return true;
        }
        for (const auto& [_, boundName] : pass.binds) {
            if (textureBindingIsDynamic(boundName)) return true;
        }
        return false;
    };

    auto passHasTemporalInputs = [&](const ScenePass& pass) -> bool {
        if (pass.effectVisible && pass.effectVisible->property != nullptr) return true;
        if (shaderHasTemporalInputs(pass.shaderName)) return true;
        if (pass.source.has_value() && textureBindingIsDynamic(*pass.source)) return true;
        if (pass.target.has_value() && textureBindingIsDynamic(*pass.target)) return true;
        for (const auto& tb : pass.textures) {
            if (textureBindingIsDynamic(tb.name)) return true;
        }
        for (const auto& [_, boundName] : pass.binds) {
            if (textureBindingIsDynamic(boundName)) return true;
        }
        return false;
    };

    // R4 Prepared Render Plan v2. Shader-source inspection and pass-binding
    // classification are scene-static. Keep only the two truly live checks
    // (resolved parallax depth and user-controlled effect visibility) on the
    // per-frame path.
    if (!preparedPlan.dynamicFactsValid) {
        preparedPlan.objectDynamicFacts.clear();
        preparedPlan.objectDynamicFacts.resize(scene.objects.size());
        for (size_t objectIndex = 0; objectIndex < scene.objects.size(); ++objectIndex) {
            const SceneObject& obj = scene.objects[objectIndex];
            auto& facts = preparedPlan.objectDynamicFacts[objectIndex];
            facts.parallaxCandidate =
                imageRootAcceptsCameraParallax(obj.fullscreen, obj.autosize);
            facts.baseDynamic =
                obj.puppetController != nullptr ||
                (obj.textLayer && !obj.textScript.empty()) ||
                obj.alphaAnimation.has_value() ||
                obj.colorBlendMode > 0;
            facts.baseTemporalDynamic =
                obj.puppetController != nullptr ||
                (obj.textLayer && !obj.textScript.empty()) ||
                obj.alphaAnimation.has_value();

            for (const auto& pass : obj.materialPasses) {
                if (pass.blending != WallpaperEngine::Data::Model::BlendingMode_Normal) {
                    facts.baseDynamic = true;
                }
                if (passHasDynamicInputs(pass)) facts.baseDynamic = true;
                if (passHasTemporalInputs(pass)) facts.baseTemporalDynamic = true;
            }
            for (size_t passIndex = 0; passIndex < obj.effectPasses.size(); ++passIndex) {
                const ScenePass& pass = obj.effectPasses[passIndex];
                if (pass.effectVisible && pass.effectVisible->property != nullptr) {
                    // A user property can toggle this pass at any time, so the
                    // object is dynamic even while the pass is currently hidden.
                    facts.baseDynamic = true;
                    facts.baseTemporalDynamic = true;
                    continue;
                }
                if (passHasDynamicInputs(pass)) {
                    facts.dynamicEffectPassIndices.push_back(passIndex);
                }
                if (passHasTemporalInputs(pass)) {
                    facts.temporalEffectPassIndices.push_back(passIndex);
                }
            }

            if (obj.materialPasses.size() == 1) {
                const ScenePass& pass = obj.materialPasses.front();
                facts.materialPrepassFactsValid = true;
                facts.materialBindingsStableExceptSpritesheets =
                    !pass.source.has_value() && !pass.target.has_value();
                auto classifyFixedBinding = [&](const std::string& name) {
                    if (name.empty()) return;
                    if (name == "previous" ||
                        name == "$mediaPreviousThumbnail" ||
                        name == "$mediaThumbnail" ||
                        isRtName(name) ||
                        scene.videoControls.find(name) != scene.videoControls.end()) {
                        facts.materialBindingsStableExceptSpritesheets = false;
                        return;
                    }
                    // TextureLoader learns spritesheet metadata lazily, after a
                    // texture has loaded. Preserve that live check, but avoid all
                    // other string/property classification on subsequent frames.
                    facts.materialSpritesheetCandidateNames.push_back(name);
                };
                for (const auto& binding : pass.textures) {
                    if (!binding.userTexturePropertyName.empty()) {
                        facts.materialBindingsNeedRuntimeResolution = true;
                        continue;
                    }
                    classifyFixedBinding(binding.name);
                }
                for (const auto& [slot, name] : pass.binds) {
                    (void)slot;
                    classifyFixedBinding(name);
                }
                facts.materialShaderCacheable =
                    pass.shaderName.empty() ||
                    pass.shaderName == "flat" ||
                    pass.shaderName == "genericimage2" ||
                    pass.shaderName == "genericimage3" ||
                    pass.shaderName == "genericimage4";
                facts.materialBlendCacheable =
                    pass.blending == WallpaperEngine::Data::Model::BlendingMode_Normal ||
                    pass.blending == WallpaperEngine::Data::Model::BlendingMode_Translucent ||
                    pass.blending == WallpaperEngine::Data::Model::BlendingMode_Additive;
            }
        }
        preparedPlan.dynamicFactsValid = true;
    }
}

bool SceneRenderer::preparedObjectIsDynamic(
    const SceneRuntime& scene,
    const SceneObject& obj,
    TransformResolver& transformResolver) const {
    const PreparedObjectFacts* facts = preparedObjectFactsFor(obj);
    if (!facts || facts->baseDynamic) return true;
    const glm::vec2 effectiveParallaxDepth =
        transformResolver.resolveObjectParallaxDepth(obj);
    if (scene.parallax.enabled && facts->parallaxCandidate &&
        (std::abs(effectiveParallaxDepth.x) > 0.0001f ||
         std::abs(effectiveParallaxDepth.y) > 0.0001f)) {
        return true;
    }
    for (const size_t passIndex : facts->dynamicEffectPassIndices) {
        if (passIndex < obj.effectPasses.size() &&
            scenePassEffectVisible(obj.effectPasses[passIndex])) {
            return true;
        }
    }
    return false;
}

bool SceneRenderer::preparedObjectHasTemporalDynamicInputs(
    const SceneRuntime& scene,
    const SceneObject& obj,
    TransformResolver& transformResolver) const {
    const PreparedObjectFacts* facts = preparedObjectFactsFor(obj);
    if (!facts || facts->baseTemporalDynamic) return true;
    const glm::vec2 effectiveParallaxDepth =
        transformResolver.resolveObjectParallaxDepth(obj);
    if (scene.parallax.enabled && facts->parallaxCandidate &&
        (std::abs(effectiveParallaxDepth.x) > 0.0001f ||
         std::abs(effectiveParallaxDepth.y) > 0.0001f)) {
        return true;
    }
    for (const size_t passIndex : facts->temporalEffectPassIndices) {
        if (passIndex < obj.effectPasses.size() &&
            scenePassEffectVisible(obj.effectPasses[passIndex])) {
            return true;
        }
    }
    return false;
}

const SceneRenderer::PreparedObjectFacts*
SceneRenderer::preparedObjectFactsFor(const SceneObject& obj) const {
    const auto it = m_preparedRenderPlan.objectIndexById.find(obj.id);
    if (it == m_preparedRenderPlan.objectIndexById.end() ||
        it->second >= m_preparedRenderPlan.objectDynamicFacts.size()) {
        return nullptr;
    }
    return &m_preparedRenderPlan.objectDynamicFacts[it->second];
}

} // namespace SceneRuntime
