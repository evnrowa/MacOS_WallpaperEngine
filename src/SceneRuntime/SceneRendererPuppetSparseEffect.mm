#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"
#import "SceneRendererPuppetSparseEffect.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "Assets/TextureLoader.h"
#include "Metal/PuppetSparseEffectCache.h"
#include "Metal/RenderTargetPool.h"
#include "Metal/SignpostScope.h"
#include "Metal/WEEffectPipelineCache.h"
#include "EffectIdentityBypass.h"
#include "PuppetEffectGenerationState.h"
#include "PuppetSparseEffectPlan.h"
#include "PuppetSparseEffectScheduler.h"
#include "RenderTargetNames.h"
#include "RuntimeEnvOptions.h"
#include "TextureBindingResolver.h"
#include "UserTextureBindings.h"
#include "WEQuadGeometry.h"

#include "WallpaperEngine/Logging/Log.h"

namespace SceneRuntime {
namespace {

enum class SparseBindingKind : uint8_t {
    Identity = 0,
    Main,
};

struct PreparedSparsePass {
    size_t index = 0;
    const ScenePass* pass = nullptr;
    std::array<id<MTLTexture>, 16> baseTextures = {};
    std::array<std::string, 16> textureNames = {};
    std::array<SparseBindingKind, 16> bindingKinds = {};
    std::map<std::string, int> combos;
    std::optional<MTLColorWriteMask> writeMask;
    const Metal::WEPipeline* pipeline = nullptr;
};

class StableHash64 {
  public:
    void bytes(const void* data, size_t size) {
        const auto* value = static_cast<const uint8_t*>(data);
        for (size_t index = 0; index < size; ++index) {
            m_value ^= value[index];
            m_value *= 1099511628211ull;
        }
    }
    template <typename T>
    void value(const T& item) {
        bytes(&item, sizeof(item));
    }
    void string(const std::string& item) {
        const uint64_t size = item.size();
        value(size);
        if (!item.empty()) bytes(item.data(), item.size());
    }
    [[nodiscard]] uint64_t finish() const noexcept {
        return m_value == 0 ? 1 : m_value;
    }

  private:
    uint64_t m_value = 1469598103934665603ull;
};

template <typename SettingPtr>
void hashSetting(StableHash64& hash, const SettingPtr& setting) {
    const bool present = setting != nullptr;
    hash.value(present);
    if (!setting) return;
    const bool hasProperty = setting->property != nullptr;
    const bool hasCondition = setting->condition.has_value();
    hash.value(hasProperty);
    hash.value(hasCondition);
    if (hasProperty) hash.string(setting->property->name);
    if (hasCondition) {
        hash.string(setting->condition->name);
        hash.string(setting->condition->condition);
    }
    if (!setting->value) return;

    using DynamicValue = WallpaperEngine::Data::Model::DynamicValue;
    const auto type = setting->value->getType();
    hash.value(type);
    switch (type) {
        case DynamicValue::UnderlyingType::IVec4: {
            const auto value = setting->value->getIVec4();
            hash.bytes(&value, sizeof(value));
        } break;
        case DynamicValue::UnderlyingType::IVec3: {
            const auto value = setting->value->getIVec3();
            hash.bytes(&value, sizeof(value));
        } break;
        case DynamicValue::UnderlyingType::IVec2: {
            const auto value = setting->value->getIVec2();
            hash.bytes(&value, sizeof(value));
        } break;
        case DynamicValue::UnderlyingType::Vec4: {
            const auto value = setting->value->getVec4();
            hash.bytes(&value, sizeof(value));
        } break;
        case DynamicValue::UnderlyingType::Vec3: {
            const auto value = setting->value->getVec3();
            hash.bytes(&value, sizeof(value));
        } break;
        case DynamicValue::UnderlyingType::Vec2: {
            const auto value = setting->value->getVec2();
            hash.bytes(&value, sizeof(value));
        } break;
        case DynamicValue::UnderlyingType::Float: {
            const float value = setting->value->getFloat();
            hash.value(value);
        } break;
        case DynamicValue::UnderlyingType::Int: {
            const int value = setting->value->getInt();
            hash.value(value);
        } break;
        case DynamicValue::UnderlyingType::Boolean: {
            const bool value = setting->value->getBool();
            hash.value(value);
        } break;
        case DynamicValue::UnderlyingType::String:
            hash.string(setting->value->getString());
            break;
        case DynamicValue::UnderlyingType::Null:
        default:
            break;
    }
}

uint64_t propertyGeneration(const ScenePass& pass,
                            const SceneRuntime& scene) {
    StableHash64 hash;
    hash.string(pass.shaderName);
    hash.value(pass.type);
    hash.value(pass.blending);
    hash.value(pass.cullmode);
    hash.value(pass.depthtest);
    hash.value(pass.depthwrite);
    hash.value(pass.alphaWriting);
    hash.value(pass.auxiliary);
    const bool visible = scenePassEffectVisible(pass);
    hash.value(visible);
    for (const auto& [key, value] : pass.combos) {
        hash.string(key);
        hash.value(value);
    }
    for (const auto& [key, value] : pass.overrideCombos) {
        hash.string(key);
        hash.value(value);
    }
    const auto hashMap = [&](const auto& values) {
        hash.value(values.size());
        for (const auto& [key, setting] : values) {
            hash.string(key);
            hashSetting(hash, setting);
        }
    };
    hashMap(pass.constants);
    hashMap(pass.overrideConstants);
    hash.value(pass.textures.size());
    for (const auto& binding : pass.textures) {
        hash.value(binding.index);
        hash.string(effectiveTextureBindingName(binding, &scene.properties));
        hash.string(effectiveTextureBindingFallbackName(binding,
                                                        &scene.properties));
        hash.string(binding.userTexturePropertyName);
    }
    hash.value(pass.binds.size());
    for (const auto& [slot, name] : pass.binds) {
        hash.value(slot);
        hash.string(name);
    }
    if (pass.source) hash.string(*pass.source);
    if (pass.target) hash.string(*pass.target);
    return hash.finish();
}

uint64_t scalarGeneration(float value) {
    StableHash64 hash;
    hash.value(value);
    return hash.finish();
}

uint64_t audioGeneration(const SceneRuntime& scene) {
    StableHash64 hash;
    hash.value(scene.audio.enabled);
    hash.bytes(scene.audio.spectrum16.data(),
               scene.audio.spectrum16.size() * sizeof(float));
    hash.bytes(scene.audio.spectrum32.data(),
               scene.audio.spectrum32.size() * sizeof(float));
    hash.bytes(scene.audio.spectrum64.data(),
               scene.audio.spectrum64.size() * sizeof(float));
    hash.value(scene.audio.level);
    return hash.finish();
}

uint64_t pointerGeneration(const SceneRuntime& scene) {
    StableHash64 hash;
    const bool hasCurrent = scene.mousePos01.has_value();
    const bool hasPrevious = scene.mousePos01Last.has_value();
    hash.value(hasCurrent);
    if (hasCurrent) hash.bytes(&*scene.mousePos01, sizeof(glm::vec2));
    hash.value(hasPrevious);
    if (hasPrevious) hash.bytes(&*scene.mousePos01Last, sizeof(glm::vec2));
    hash.value(scene.mouseInputActive);
    hash.value(scene.pointerButtonDown);
    hash.value(scene.pointerClickPulse);
    return hash.finish();
}

bool pipelineHasSamplerDefault(const Metal::WEPipeline& pipeline,
                               uint8_t slot) {
    return std::any_of(
        pipeline.parsedSamplerDefaults.begin(),
        pipeline.parsedSamplerDefaults.end(),
        [&](const auto& value) { return value.slot == slot; });
}

bool validRect(const PuppetEffectPixelRect& rect,
               uint32_t width,
               uint32_t height) {
    return !rect.empty() && rect.minX >= 0 && rect.minY >= 0 &&
           rect.maxX <= static_cast<int32_t>(width) &&
           rect.maxY <= static_cast<int32_t>(height);
}

}  // namespace

PuppetSparseEffectExecutionResult SceneRenderer::executePuppetSparseEffect(
    RenderFrameContext& ctx,
    const SceneObject& obj,
    ImageObjectRenderCursor& cur,
    const PuppetSparseEffectExecutionRequest& request) {
    Metal::SignpostScope psteCpuScope("pste.execute");
    PuppetSparseEffectExecutionResult result;
    Metal::PuppetSparseEffectCacheResources* activeCache = nullptr;
    bool cacheMutationStarted = false;
    auto fail = [&](std::string reason) {
        result.reason = std::move(reason);
        if (cacheMutationStarted && activeCache) {
            invalidatePuppetSparseEffectRuntimeState(activeCache->state);
        }
        m_activeEffectDomainTransform = nullptr;
        m_activeEffectDomainBatchVertices = nullptr;
        if (result.attempted) {
            ++ctx.frameStats.puppetSparseEffectFallbacks;
            if (envFlag("SCENE_PSTE_TRACE", false)) {
                static std::unordered_set<std::string> logged;
                const std::string plan = request.plan
                    ? request.plan->identitySha256
                    : std::string("no-plan");
                const std::string key = plan + ":" + result.reason;
                if (logged.insert(key).second) {
                    sLog.out("[PSTE] fallback obj=", obj.id,
                             " name=", obj.name,
                             " plan=", plan,
                             " reason=", result.reason);
                }
            }
        }
        return result;
    };

    if (!request.routeEnabled) return fail("disabled");
    result.attempted = true;
    ++ctx.frameStats.puppetSparseEffectAttempts;
    if (envFlag("SCENE_PUPPET_SPARSE_TEMPORAL_EFFECT_KILL", false)) {
        return fail("global_kill");
    }
    if (!request.plan) return fail("plan_unavailable");
    const PuppetSparseEffectPlan& plan = *request.plan;
    result.prefixEndPassIndex = plan.logicalSparsePrefixEndPassIndex;
    result.fullPixelPasses = plan.prefixFullPixelPasses;
    result.localPixelPasses = plan.prefixLocalPixelPasses;
    if (!plan.supported || !plan.logicalSparseEligible ||
        !plan.logicalSparsePrefixProofAvailable ||
        plan.identitySha256.size() != 64 || plan.groups.empty() ||
        plan.logicalSparsePrefixEndPassIndex == 0 ||
        plan.logicalSparsePrefixEndPassIndex > obj.effectPasses.size() ||
        plan.passes.size() != obj.effectPasses.size()) {
        return fail("plan_not_eligible");
    }
    if (envFlag("SCENE_PSTE_INJECT_PLAN_MISMATCH", false)) {
        return fail("cache_plan_mismatch");
    }
    if (!m_we || !m_puppetSparseEffectCache || !ctx.cmd || !ctx.assets ||
        !ctx.scene || !request.source || request.sourceGeneration == 0) {
        return fail("runtime_resource_unavailable");
    }
    if (request.hasClipPasses) return fail("clip_dependency_unknown");
    if (request.hasDeferredFinalPass &&
        plan.logicalSparsePrefixEndPassIndex == obj.effectPasses.size()) {
        return fail("deferred_final_dependency");
    }
    if (request.hasMotionOutput) return fail("motion_output_unmodeled");
    if (request.usesSubrectCanvas) return fail("subrect_canvas_unmodeled");
    if (request.source.sampleCount != 1 || request.source.width == 0 ||
        request.source.height == 0 ||
        request.source.pixelFormat == MTLPixelFormatInvalid) {
        return fail("source_extent_or_format_mismatch");
    }
    auto pstePhaseToken = Metal::detail::signpostCpuBeginManual();

    const uint32_t width = static_cast<uint32_t>(request.source.width);
    const uint32_t height = static_cast<uint32_t>(request.source.height);
    for (const auto& group : plan.groups) {
        if (group.groupIndex >= plan.groups.size() ||
            group.sourceFootprintRects.empty() ||
            group.logicalCoreRects.empty()) {
            return fail("group_shape_invalid");
        }
        for (const auto& rect : group.sourceFootprintRects) {
            if (!validRect(rect, width, height)) {
                return fail("footprint_out_of_bounds");
            }
        }
        for (const auto& rect : group.logicalCoreRects) {
            if (!validRect(rect, width, height)) {
                return fail("core_out_of_bounds");
            }
        }
    }

    Metal::PuppetSparseEffectCacheRequest cacheRequest;
    cacheRequest.objectId = obj.id;
    cacheRequest.planIdentitySha256 = plan.identitySha256;
    cacheRequest.width = width;
    cacheRequest.height = height;
    cacheRequest.pixelFormat = request.source.pixelFormat;
    cacheRequest.forceAllocationFailure =
        envFlag("SCENE_PSTE_INJECT_ALLOCATION_FAILURE", false);
    std::string allocationFailure;
    Metal::PuppetSparseEffectCacheResources* cache =
        m_puppetSparseEffectCache->acquire(cacheRequest, &allocationFailure);
    if (!cache || !cache->bank0 || !cache->bank1 || !cache->final) {
        return fail(allocationFailure.empty()
                        ? "cache_resource_unavailable"
                        : "cache_resource_unavailable:" + allocationFailure);
    }
    activeCache = cache;

    StableHash64 sourceGenerationHash;
    sourceGenerationHash.value(request.sourceGeneration);
    sourceGenerationHash.value(request.objectAlpha);
    sourceGenerationHash.bytes(&request.objectColor, sizeof(request.objectColor));
    for (const ScenePass& materialPass : obj.materialPasses) {
        sourceGenerationHash.value(
            propertyGeneration(materialPass, *ctx.scene));
    }
    const uint64_t effectiveSourceGeneration =
        sourceGenerationHash.finish();

    PuppetEffectGenerationInputs generationInputs;
    generationInputs.planIdentitySha256 = plan.identitySha256;
    generationInputs.resourceEpoch = cache->epoch;
    generationInputs.sourceGeneration = effectiveSourceGeneration;
    generationInputs.passes.resize(plan.passes.size());
    const uint64_t currentAudioGeneration = audioGeneration(*ctx.scene);
    const uint64_t currentPointerGeneration = pointerGeneration(*ctx.scene);
    for (size_t passIndex = 0; passIndex < plan.passes.size(); ++passIndex) {
        const ScenePass& pass = obj.effectPasses[passIndex];
        auto& input = generationInputs.passes[passIndex];
        input.property = propertyGeneration(pass, *ctx.scene);
        input.source = effectiveSourceGeneration ^ input.property;
        input.time = scalarGeneration(ctx.timeSeconds);
        input.frameTime = scalarGeneration(ctx.dtSeconds);
        input.audio = currentAudioGeneration;
        input.pointer = currentPointerGeneration;
        input.history = ctx.frameIndex + 1;
        input.namedTarget = ctx.frameIndex + 1;
        input.media = ctx.frameIndex + 1;
        input.visibility = scenePassEffectVisible(pass) ? 1 : 2;
        input.global = ctx.frameIndex + 1;
        input.unknown = ctx.frameIndex + 1;
    }
    const PuppetEffectGenerationSnapshot snapshot =
        buildPuppetEffectGenerationSnapshot(plan, generationInputs);
    if (!snapshot.valid) return fail("generation:" + snapshot.reason);
    const PuppetSparseEffectDirtyDecision dirty =
        evaluatePuppetEffectDirty(plan, snapshot, cache->state);
    if (!dirty.valid) return fail("dirty:" + dirty.reason);
    auto traceFrameDecision = [&](const char* outcome,
                                  uint64_t executedPixelPasses,
                                  size_t executedWaves,
                                  size_t logicalDraws,
                                  size_t physicalDraws) {
        if (!envFlag("SCENE_PSTE_FRAME_TRACE", false)) return;
        nlohmann::json groups = nlohmann::json::array();
        for (const auto& group : dirty.groups) {
            groups.push_back({
                {"group", group.groupIndex},
                {"dirty", group.dirty},
                {"reason", puppetEffectDirtyReasonName(group.reason)},
                {"firstChangedLocalStage", group.firstChangedLocalStage},
                {"executionStartLocalStage",
                 group.executionStartLocalStage},
                {"modeledPixelPasses", group.modeledPixelPasses},
            });
        }
        const auto ledger = m_puppetSparseEffectCache->ledger();
        nlohmann::json entry = {
            {"schema", "pste-frame-trace-v1"},
            {"frame", ctx.frameIndex},
            {"timeSeconds", ctx.timeSeconds},
            {"frameTimeSeconds", ctx.dtSeconds},
            {"objectId", obj.id},
            {"objectName", obj.name},
            {"planIdentitySha256", plan.identitySha256},
            {"resourceEpoch", snapshot.resourceEpoch},
            {"sourceGeneration", snapshot.sourceGeneration},
            {"wholeResultTuple", snapshot.wholeResultTuple},
            {"passInputTuples", snapshot.passInputTuples},
            {"geometryBoneCount", request.geometryBoneCount},
            {"changedBoneCount", request.changedBoneCount},
            {"wholeResultHit", dirty.wholeResultHit},
            {"outcome", outcome},
            {"prefixEndPassExclusive",
             plan.logicalSparsePrefixEndPassIndex},
            {"boundaryReason", plan.logicalSparseBoundaryReason},
            {"fullPixelPasses", plan.prefixFullPixelPasses},
            {"executedPixelPasses", executedPixelPasses},
            {"waves", executedWaves},
            {"logicalDraws", logicalDraws},
            {"physicalScissorDraws", physicalDraws},
            {"cacheBytes", ledger.textureBytes},
            {"cacheEpoch", ledger.epoch},
            {"cachePurges", ledger.purges},
            {"cacheRebuilds", ledger.transactionalRebuilds},
            {"groups", std::move(groups)},
        };
        sLog.out("[PSTE-Frame] ", entry.dump());
    };

    if (dirty.wholeResultHit) {
        Metal::detail::signpostCpuAddManual(
            "pste.generation", pstePhaseToken);
        result.committed = true;
        result.wholeResultHit = true;
        result.current = cache->final;
        result.currentName = "pste/" + std::to_string(obj.id) + "/final";
        result.reason = "whole_result_hit";
        result.drawCursorAdvance = plan.logicalSparsePrefixActiveDrawCount;
        const auto ledger = m_puppetSparseEffectCache->ledger();
        result.persistentBytes = ledger.textureBytes;
        ++ctx.frameStats.puppetSparseEffectCommits;
        ++ctx.frameStats.puppetSparseEffectWholeHits;
        ctx.frameStats.puppetSparseEffectPrefixDrawsSkipped +=
            static_cast<int>(result.drawCursorAdvance);
        ctx.frameStats.puppetSparseEffectFullPixelPasses +=
            result.fullPixelPasses;
        ctx.frameStats.puppetSparseEffectPersistentBytes =
            std::max(ctx.frameStats.puppetSparseEffectPersistentBytes,
                     result.persistentBytes);
        if (envFlag("SCENE_PSTE_TRACE", false)) {
            sLog.out("[PSTE] hit frame=", ctx.frameIndex,
                     " obj=", obj.id,
                     " name=", obj.name,
                     " plan=", plan.identitySha256,
                     " bytes=", result.persistentBytes);
        }
        traceFrameDecision("whole_result_hit", 0, 0, 0, 0);
        return result;
    }
    ++ctx.frameStats.puppetSparseEffectWholeMisses;
    if (dirty.dirtyGroups.empty()) {
        return fail("dirty_tuple_without_groups");
    }

    Metal::detail::signpostCpuAddManual(
        "pste.generation", pstePhaseToken);
    pstePhaseToken = Metal::detail::signpostCpuBeginManual();

    std::vector<PreparedSparsePass> prepared(plan.passes.size());
    auto resolveBinding = [&](const std::string& name,
                              const std::string& fallback,
                              id<MTLTexture> mainTexture,
                              SparseBindingKind& kind) -> id<MTLTexture> {
        if (name.empty()) return nil;
        if (name == "previous") {
            kind = SparseBindingKind::Main;
            return mainTexture;
        }
        if (isRtName(name)) return nil;
        kind = SparseBindingKind::Identity;
        return name.rfind("masks/", 0) == 0
            ? m_textures.tryLoadTexture(name, *ctx.assets)
            : resolveTextureBinding(m_rts, m_textures, *ctx.assets, name,
                                    ctx.timeSeconds, fallback);
    };

    size_t preparedDraws = 0;
    for (size_t passIndex = 0;
         passIndex < plan.logicalSparsePrefixEndPassIndex; ++passIndex) {
        const auto& passPlan = plan.passes[passIndex];
        const ScenePass& pass = obj.effectPasses[passIndex];
        if (passPlan.active != scenePassEffectVisible(pass)) {
            return fail("runtime_visibility_mismatch");
        }
        if (!passPlan.draw) continue;
        if (!passPlan.logicalV1Supported || pass.type != PassType::Material ||
            pass.shaderName.empty() || pass.auxiliary || pass.target ||
            (pass.source && *pass.source != "previous") ||
            pass.blending !=
                WallpaperEngine::Data::Model::BlendingMode_Normal ||
            std::abs(passPlan.targetScaleX - 1.0) > 1.0e-6 ||
            std::abs(passPlan.targetScaleY - 1.0) > 1.0e-6 ||
            canBypassNeutralOpacityEffect(obj, passIndex)) {
            return fail("runtime_pass_shape_mismatch");
        }

        PreparedSparsePass item;
        item.index = passIndex;
        item.pass = &pass;
        item.baseTextures[0] = cache->bank0;
        item.bindingKinds[0] = SparseBindingKind::Main;
        item.textureNames[0] = request.sourceName;
        if (pass.source) {
            item.baseTextures[0] = resolveBinding(
                *pass.source, std::string(), cache->bank0,
                item.bindingKinds[0]);
            item.textureNames[0] = *pass.source;
            if (!item.baseTextures[0]) return fail("source_binding_unavailable");
        }
        for (const auto& binding : pass.textures) {
            if (binding.index < 0 || binding.index >= 16) continue;
            const std::string name = effectiveTextureBindingName(
                binding, &ctx.scene->properties);
            const std::string fallback = effectiveTextureBindingFallbackName(
                binding, &ctx.scene->properties);
            SparseBindingKind kind = SparseBindingKind::Identity;
            id<MTLTexture> texture = resolveBinding(
                name, fallback, cache->bank0, kind);
            if (!texture) return fail("texture_binding_unavailable");
            item.baseTextures[binding.index] = texture;
            item.bindingKinds[binding.index] = kind;
            item.textureNames[binding.index] = name;
        }
        for (const auto& [slot, name] : pass.binds) {
            if (slot < 0 || slot >= 16) continue;
            SparseBindingKind kind = SparseBindingKind::Identity;
            id<MTLTexture> texture = resolveBinding(
                name, std::string(), cache->bank0, kind);
            if (!texture) return fail("bind_texture_unavailable");
            item.baseTextures[slot] = texture;
            item.bindingKinds[slot] = kind;
            item.textureNames[slot] = name;
        }
        applyLegacyMaskRemapCtx(
            ctx, pass.shaderName, item.baseTextures, item.textureNames);
        for (size_t slot = 0; slot < item.baseTextures.size(); ++slot) {
            if (item.baseTextures[slot] == cache->bank0 ||
                item.baseTextures[slot] == cache->bank1) {
                item.bindingKinds[slot] = SparseBindingKind::Main;
            }
        }

        item.combos = pass.combos;
        for (const auto& [key, value] : pass.overrideCombos) {
            item.combos[key] = value;
        }
        applySamplerComboDefaultsCtx(
            ctx, pass.shaderName, item.textureNames, item.combos);
        if (!item.combos.contains("MASK")) {
            const int maskSlot = samplerComboSlotCtx(
                ctx, pass.shaderName, "MASK", 1);
            item.combos["MASK"] =
                maskSlot >= 0 && maskSlot < 16 &&
                        item.baseTextures[maskSlot]
                    ? 1
                    : 0;
        }
        if (pass.shaderName == "effects/foliagesway" &&
            !item.combos.contains("MODE")) {
            item.combos["MODE"] = 0;
        }
        if (pass.shaderName == "effects/foliagesway" &&
            item.combos["MODE"] != 0) {
            return fail("vertex_displacement_unmodeled");
        }
        if (pass.shaderName == "effects/waterwaves" &&
            !item.combos.contains("TIMEOFFSET")) {
            item.combos["TIMEOFFSET"] = item.baseTextures[2] ? 1 : 0;
        }
        if (pass.shaderName == "effects/waterwaves" &&
            !item.combos.contains("PERSPECTIVE")) {
            item.combos["PERSPECTIVE"] = obj.perspective ? 1 : 0;
        }
        applyForceOpaqueAlphaComboCtx(
            pass, item.textureNames, item.combos, request.objectAlpha);
        item.combos["WE_FORCE_STRAIGHT_ALPHA_DOMAIN"] = 1;
        item.writeMask = effectiveWriteMaskCtx(ctx, pass);
        if (item.writeMask && *item.writeMask != MTLColorWriteMaskAll) {
            return fail("partial_write_mask_unmodeled");
        }
        item.pipeline = m_we->get(
            pass.shaderName, item.combos, *ctx.assets,
            request.source.pixelFormat,
            static_cast<uint8_t>(
                WallpaperEngine::Data::Model::BlendingMode_Normal),
            item.writeMask, -1, 1, false, false);
        if (!item.pipeline || !item.pipeline->ok || !item.pipeline->pso) {
            return fail("pipeline_failed");
        }
        if (item.pipeline->fragmentMayDiscard) {
            return fail("fragment_discard_unmodeled");
        }
        for (const uint8_t slot : item.pipeline->fsTextureBindings) {
            if (slot >= item.baseTextures.size()) continue;
            if (!item.baseTextures[slot] &&
                !pipelineHasSamplerDefault(*item.pipeline, slot)) {
                return fail("required_texture_unavailable");
            }
        }
        prepared[passIndex] = std::move(item);
        ++preparedDraws;
    }
    if (preparedDraws != plan.logicalSparsePrefixActiveDrawCount) {
        return fail("runtime_active_pass_mismatch");
    }
    Metal::detail::signpostCpuAddManual(
        "pste.prepare", pstePhaseToken);
    pstePhaseToken = Metal::detail::signpostCpuBeginManual();

    const std::string injectedEncodeFailure = [&]() {
        const char* value = cachedGetenv(
            "SCENE_PSTE_INJECT_ENCODE_FAILURE_STAGE");
        return value ? std::string(value) : std::string();
    }();
    if (injectedEncodeFailure == "preseed") {
        return fail("transaction_encode_failed:preseed");
    }

    const PuppetSparseEffectSchedule schedule =
        buildPuppetSparseEffectSchedule(plan, dirty.dirtyGroups);
    if (!schedule.valid) return fail("schedule:" + schedule.reason);

    if (cur.effectEnc) {
        [cur.effectEnc endEncoding];
        ctx.encoderBoundaryStats.noteClose(
            TrackedEncoderKind::Effect,
            EncoderBreakReason::SubsystemBoundary);
        cur.effectEnc = nil;
        cur.effectEncDst = nil;
        cur.effectEncMotionDst = nil;
        cur.effectEncMotionCoverageDst = nil;
        cur.effectBindings.reset();
    }
    endSceneEncoderCtx(ctx, EncoderBreakReason::SubsystemBoundary);

    cacheMutationStarted = true;
    id<MTLBlitCommandEncoder> seed = [ctx.cmd blitCommandEncoder];
    if (!seed) return fail("seed_encoder_failed");
    seed.label = @"pste/seed";
    size_t seedCopies = 0;
    for (const uint32_t groupIndex : schedule.dirtyGroupIndices) {
        const auto& group = plan.groups[groupIndex];
        for (const auto& rect : group.sourceFootprintRects) {
            [seed copyFromTexture:request.source
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(rect.minX, rect.minY, 0)
                       sourceSize:MTLSizeMake(rect.width(), rect.height(), 1)
                        toTexture:cache->bank0
                 destinationSlice:0
                 destinationLevel:0
                destinationOrigin:MTLOriginMake(rect.minX, rect.minY, 0)];
            ++seedCopies;
        }
    }
    [seed endEncoding];
    ++ctx.frameStats.blitEncoders;
    if (injectedEncodeFailure == "after_seed") {
        return fail("transaction_encode_failed:after_seed");
    }

    size_t effectEncoders = 0;
    size_t groupDraws = 0;
    size_t scissorDraws = 0;
    for (const auto& wave : schedule.waves) {
        if (wave.passIndex >= prepared.size() ||
            !prepared[wave.passIndex].pipeline) {
            return fail("scheduled_pass_unprepared");
        }
        const PreparedSparsePass& item = prepared[wave.passIndex];
        id<MTLTexture> sourceBank = cache->bank(wave.sourceBank);
        id<MTLTexture> destinationBank = cache->bank(wave.destinationBank);
        if (!sourceBank || !destinationBank || sourceBank == destinationBank) {
            return fail("bank_transition_invalid");
        }
        std::array<id<MTLTexture>, 16> textures = item.baseTextures;
        std::array<std::string, 16> textureNames = item.textureNames;
        for (size_t slot = 0; slot < textures.size(); ++slot) {
            if (item.bindingKinds[slot] == SparseBindingKind::Main) {
                textures[slot] = sourceBank;
                textureNames[slot] = request.sourceName;
            }
        }
        const auto samplers = buildSamplerSlotsCtx(textureNames);
        std::vector<MTLScissorRect> drawRects;
        for (const uint32_t groupIndex : wave.groupIndices) {
            if (groupIndex >= plan.groups.size()) {
                return fail("wave_group_invalid");
            }
            for (const auto& rect :
                 plan.groups[groupIndex].sourceFootprintRects) {
                drawRects.push_back(MTLScissorRect{
                    static_cast<NSUInteger>(rect.minX),
                    static_cast<NSUInteger>(rect.minY),
                    static_cast<NSUInteger>(rect.width()),
                    static_cast<NSUInteger>(rect.height()),
                });
            }
        }
        if (drawRects.empty()) return fail("wave_geometry_empty");

        MTLRenderPassDescriptor* descriptor =
            [MTLRenderPassDescriptor renderPassDescriptor];
        descriptor.colorAttachments[0].texture = destinationBank;
        descriptor.colorAttachments[0].loadAction = MTLLoadActionLoad;
        descriptor.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> encoder =
            [ctx.cmd renderCommandEncoderWithDescriptor:descriptor];
        if (!encoder) return fail("effect_encoder_failed");
        encoder.label = [NSString stringWithFormat:@"pste/%d/%zu/%u-%u",
                                                   obj.id, wave.passIndex,
                                                   wave.sourceBank,
                                                   wave.destinationBank];
        ctx.encoderBoundaryStats.noteStandaloneOpen(
            StandaloneEncoderSource::Puppet);
        EncoderBindings bindings;
        bindings.reset();
        // All rectangles in one wave use exactly the same pipeline, uniforms,
        // textures, samplers and baseline fullscreen geometry. Bind those once
        // through the canonical draw path, then only change Metal's scissor
        // and replay the already-bound six vertices. Besides avoiding repeated
        // uniform packing/ring allocations, this preserves the exact baseline
        // varying interpolation that the custom subrect-geometry experiment
        // could not reproduce byte-for-byte.
        bool drew = drawWEFullscreenIntoEncoder(
            encoder, *ctx.assets, *ctx.scene, *item.pass, destinationBank,
            textures, &textureNames, samplers, item.combos,
            std::optional<uint8_t>(static_cast<uint8_t>(
                WallpaperEngine::Data::Model::BlendingMode_Normal)),
            request.objectAlpha, request.objectColor, std::nullopt,
            std::nullopt, std::nullopt, drawRects.front(), std::nullopt,
            std::nullopt, WEQuadSpace::Pass, std::nullopt, ctx.timeSeconds,
            &bindings, item.writeMask, -1, 1.0f, std::nullopt, std::nullopt,
            1.0f, item.pipeline);
        ++scissorDraws;
        if (drew) {
            for (size_t rectIndex = 1; rectIndex < drawRects.size();
                 ++rectIndex) {
                [encoder setScissorRect:drawRects[rectIndex]];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle
                               vertexStart:0
                               vertexCount:6];
                ++scissorDraws;
            }
        }
        [encoder endEncoding];
        ctx.encoderBoundaryStats.noteStandaloneClose(
            StandaloneEncoderSource::Puppet);
        ++ctx.frameStats.renderEncoders;
        ++ctx.frameStats.effectEncoders;
        ctx.encoderBoundaryStats.noteLegacyStandalone(
            StandaloneEncoderSource::Puppet);
        ++effectEncoders;
        groupDraws += wave.groupIndices.size();
        if (!drew) return fail("effect_draw_failed");
        if (injectedEncodeFailure == "after_wave") {
            return fail("transaction_encode_failed:after_wave");
        }
    }

    id<MTLBlitCommandEncoder> patch = [ctx.cmd blitCommandEncoder];
    if (!patch) return fail("patch_encoder_failed");
    patch.label = @"pste/publish";
    size_t patchCopies = 0;
    for (const uint32_t groupIndex : schedule.dirtyGroupIndices) {
        const uint8_t bankIndex = schedule.finalBankByGroup[groupIndex];
        id<MTLTexture> sourceBank = cache->bank(bankIndex);
        // final aliases bank0. Even-parity groups are already consolidated;
        // a same-texture blit is unnecessary and rejected by validation.
        if (sourceBank == cache->final) continue;
        const auto& group = plan.groups[groupIndex];
        const auto& rects = plan.logicalSparsePartialPrefix
            ? group.sourceFootprintRects
            : group.logicalCoreRects;
        for (const auto& rect : rects) {
            [patch copyFromTexture:sourceBank
                       sourceSlice:0
                       sourceLevel:0
                      sourceOrigin:MTLOriginMake(rect.minX, rect.minY, 0)
                        sourceSize:MTLSizeMake(rect.width(), rect.height(), 1)
                         toTexture:cache->final
                  destinationSlice:0
                  destinationLevel:0
                 destinationOrigin:MTLOriginMake(rect.minX, rect.minY, 0)];
            ++patchCopies;
        }
    }
    [patch endEncoding];
    ++ctx.frameStats.blitEncoders;
    if (injectedEncodeFailure == "after_patch") {
        return fail("transaction_encode_failed:after_patch");
    }
    if (injectedEncodeFailure == "precommit") {
        return fail("transaction_encode_failed:precommit");
    }

    commitPuppetEffectDirtyDecision(plan, snapshot, dirty, cache->state);
    cacheMutationStarted = false;
    result.committed = true;
    result.current = cache->final;
    result.currentName = "pste/" + std::to_string(obj.id) + "/final";
    result.reason = plan.logicalSparsePartialPrefix
        ? "partial_prefix_committed"
        : "full_chain_committed";
    result.drawCursorAdvance = plan.logicalSparsePrefixActiveDrawCount;
    result.dirtyGroups = dirty.dirtyGroups.size();
    result.waves = schedule.waves.size();
    result.effectEncoders = effectEncoders;
    result.groupDraws = groupDraws;
    result.scissorDraws = scissorDraws;
    result.seedCopies = seedCopies;
    result.patchCopies = patchCopies;
    const auto ledger = m_puppetSparseEffectCache->ledger();
    result.persistentBytes = ledger.textureBytes;

    ++ctx.frameStats.puppetSparseEffectCommits;
    ctx.frameStats.puppetSparseEffectDirtyGroups +=
        static_cast<int>(result.dirtyGroups);
    ctx.frameStats.puppetSparseEffectWaves +=
        static_cast<int>(result.waves);
    ctx.frameStats.puppetSparseEffectGroupDraws +=
        static_cast<int>(result.groupDraws);
    ctx.frameStats.puppetSparseEffectScissorDraws +=
        static_cast<int>(result.scissorDraws);
    ctx.frameStats.puppetSparseEffectSeedCopies +=
        static_cast<int>(result.seedCopies);
    ctx.frameStats.puppetSparseEffectPatchCopies +=
        static_cast<int>(result.patchCopies);
    ctx.frameStats.puppetSparseEffectPrefixDrawsSkipped +=
        static_cast<int>(result.drawCursorAdvance);
    ctx.frameStats.puppetSparseEffectFullPixelPasses +=
        result.fullPixelPasses;
    ctx.frameStats.puppetSparseEffectPixelPasses +=
        dirty.modeledPixelPasses;
    ctx.frameStats.puppetSparseEffectPersistentBytes =
        std::max(ctx.frameStats.puppetSparseEffectPersistentBytes,
                 result.persistentBytes);

    if (envFlag("SCENE_PSTE_TRACE", false)) {
        sLog.out("[PSTE] commit frame=", ctx.frameIndex,
                 " obj=", obj.id,
                 " name=", obj.name,
                 " plan=", plan.identitySha256,
                 " prefixEnd=", result.prefixEndPassIndex,
                 " boundary=", plan.logicalSparseBoundaryReason,
                 " dirtyGroups=", result.dirtyGroups,
                 " waves=", result.waves,
                 " logicalDraws=", result.groupDraws,
                 " physicalScissorDraws=", result.scissorDraws,
                 " seedCopies=", result.seedCopies,
                 " patchCopies=", result.patchCopies,
                 " ppFull=", result.fullPixelPasses,
                 " ppLocal=", dirty.modeledPixelPasses,
                 " bytes=", result.persistentBytes);
    }
    traceFrameDecision(result.reason.c_str(), dirty.modeledPixelPasses,
                       result.waves, result.groupDraws,
                       result.scissorDraws);
    Metal::detail::signpostCpuAddManual(
        "pste.encode", pstePhaseToken);
    return result;
}

}  // namespace SceneRuntime
