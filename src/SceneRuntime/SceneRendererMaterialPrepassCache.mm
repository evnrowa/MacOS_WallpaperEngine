// SceneRendererMaterialPrepassCache.mm - material-prepass cache planning and hit commit.
#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"
#import "SceneRendererMaterialPrepassCache.h"

#include "ImageObjectPassReaders.h"
#include "SceneRendererHelpers.h"
#include "UserTextureBindings.h"
#include "Metal/RenderTargetPool.h"
#include "WallpaperEngine/Logging/Log.h"

#include <map>

namespace SceneRuntime {

static uint64_t materialPrepassContentHash(
    const SceneRuntime& scene,
    const SceneObject& obj,
    const ScenePass& pass,
    bool inCompose,
    int composeOwnerId,
    bool useStableDst,
    const std::string& baseTextureName,
    float objectAlpha,
    const glm::vec4& objectColor4,
    const EffectPassGeometry& geometry,
    vector_float2 baseTextureUvMax,
    bool useBaseTexturePlacement,
    vector_float2 objectPositionScale,
    vector_float2 objectPositionOffset,
    float mainScale,
    int scaledW,
    int scaledH,
    uint64_t resolutionEpoch) {
    uint64_t hash = 0xcbf29ce484222325ull;
    auto hashBytes = [&](const void* data, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            hash ^= (uint64_t)p[i];
            hash *= 1099511628211ull;
        }
    };
    auto hashValue = [&](const auto& value) { hashBytes(&value, sizeof(value)); };
    auto hashString = [&](const std::string& s) {
        const size_t n = s.size();
        hashValue(n);
        if (!s.empty()) hashBytes(s.data(), s.size());
    };
    auto hashStringMap = [&](const std::map<std::string, int>& m) {
        const size_t n = m.size();
        hashValue(n);
        for (const auto& [k, v] : m) {
            hashString(k);
            hashValue(v);
        }
    };
    auto hashSetting = [&](const WallpaperEngine::Data::Model::UserSettingUniquePtr& setting) {
        const bool hasSetting = (bool)setting;
        hashValue(hasSetting);
        if (!setting) return;
        const bool hasValue = (bool)setting->value;
        hashValue(hasValue);
        if (setting->condition.has_value()) {
            const bool hasCondition = true;
            hashValue(hasCondition);
            hashString(setting->condition->name);
            hashString(setting->condition->condition);
        } else {
            const bool hasCondition = false;
            hashValue(hasCondition);
        }
        if (!setting->value) return;

        using DynamicValue = WallpaperEngine::Data::Model::DynamicValue;
        const auto type = setting->value->getType();
        hashValue(type);
        switch (type) {
        case DynamicValue::UnderlyingType::IVec4: {
            const auto v = setting->value->getIVec4();
            hashBytes(&v, sizeof(v));
        } break;
        case DynamicValue::UnderlyingType::IVec3: {
            const auto v = setting->value->getIVec3();
            hashBytes(&v, sizeof(v));
        } break;
        case DynamicValue::UnderlyingType::IVec2: {
            const auto v = setting->value->getIVec2();
            hashBytes(&v, sizeof(v));
        } break;
        case DynamicValue::UnderlyingType::Vec4: {
            const auto v = setting->value->getVec4();
            hashBytes(&v, sizeof(v));
        } break;
        case DynamicValue::UnderlyingType::Vec3: {
            const auto v = setting->value->getVec3();
            hashBytes(&v, sizeof(v));
        } break;
        case DynamicValue::UnderlyingType::Vec2: {
            const auto v = setting->value->getVec2();
            hashBytes(&v, sizeof(v));
        } break;
        case DynamicValue::UnderlyingType::Float: {
            const float v = setting->value->getFloat();
            hashValue(v);
        } break;
        case DynamicValue::UnderlyingType::Int: {
            const int v = setting->value->getInt();
            hashValue(v);
        } break;
        case DynamicValue::UnderlyingType::Boolean: {
            const bool v = setting->value->getBool();
            hashValue(v);
        } break;
        case DynamicValue::UnderlyingType::String:
            hashString(setting->value->getString());
            break;
        case DynamicValue::UnderlyingType::Null:
        default:
            break;
        }
    };
    auto hashSettingMap = [&](const WallpaperEngine::Data::Model::ShaderConstantMap& m) {
        const size_t n = m.size();
        hashValue(n);
        for (const auto& [k, v] : m) {
            hashString(k);
            hashSetting(v);
        }
    };

    hashValue(inCompose);
    hashValue(composeOwnerId);
    hashValue(useStableDst);
    hashString(pass.shaderName);
    hashValue(pass.blending);
    hashValue(pass.alphaWriting);
    hashValue(obj.colorBlendMode);
    hashStringMap(pass.combos);
    hashStringMap(pass.overrideCombos);
    hashSettingMap(pass.constants);
    hashSettingMap(pass.overrideConstants);
    const size_t textureCount = pass.textures.size();
    hashValue(textureCount);
    for (const auto& tb : pass.textures) {
        hashValue(tb.index);
        hashString(effectiveTextureBindingName(tb, &scene.properties));
        hashString(effectiveTextureBindingFallbackName(tb, &scene.properties));
        hashString(tb.userTexturePropertyName);
    }
    const size_t bindCount = pass.binds.size();
    hashValue(bindCount);
    for (const auto& [slot, name] : pass.binds) {
        hashValue(slot);
        hashString(name);
    }
    hashString(baseTextureName);
    hashValue(objectAlpha);
    hashBytes(&objectColor4, sizeof(objectColor4));
    hashBytes(&geometry.effectCanvasSize, sizeof(geometry.effectCanvasSize));
    hashBytes(&geometry.croppedSize, sizeof(geometry.croppedSize));
    hashBytes(&geometry.visibleOffsetInLogical, sizeof(geometry.visibleOffsetInLogical));
    hashBytes(&geometry.effectGuardPadPx, sizeof(geometry.effectGuardPadPx));
    hashBytes(&baseTextureUvMax, sizeof(baseTextureUvMax));
    hashValue(useBaseTexturePlacement);
    hashBytes(&objectPositionScale, sizeof(objectPositionScale));
    hashBytes(&objectPositionOffset, sizeof(objectPositionOffset));
    hashValue(geometry.usesSubrectCanvas);
    hashValue(mainScale);
    hashValue(scaledW);
    hashValue(scaledH);
    hashValue(resolutionEpoch);
    return hash;
}

MaterialPrepassCachePlan SceneRenderer::prepareMaterialPrepassCacheCtx(
    RenderFrameContext& ctx,
    const SceneObject& obj,
    ImageObjectRenderCursor& cur,
    const PuppetRenderState& pstate,
    bool skipMaterialAndEffects,
    bool usePuppetFinalSkinning,
    bool textureSpaceEffectPuppetFinalCandidate,
    bool imageLayerCompositeSource,
    const std::optional<size_t>& deferredFinalSceneEffectIndex,
    bool pulseStraightEffectSource,
    const EffectPassGeometry& geometry,
    const std::string& baseTextureName,
    float objectAlpha,
    const glm::vec4& objectColor4,
    vector_float2 baseTextureUvMax,
    bool useBaseTexturePlacement,
    vector_float2 objectPositionScale,
    vector_float2 objectPositionOffset,
    float mainScale,
    int scaledW,
    int scaledH,
    int objW,
    int objH,
    const std::string& pingA,
    id<MTLTexture> __strong& maskSource,
    bool& currentIsStraightEffectSource) {
    MaterialPrepassCachePlan plan;
    const bool inCompose = ctx.activeComposeLayer.has_value();
    static const bool kMaterialPrepassCacheEnabled =
        envFlag("SCENE_MATERIAL_PREPASS_CACHE", true);
    static const bool kComposeMaterialPrepassCacheEnabled =
        envFlag("SCENE_COMPOSELAYER_FBO_MATERIAL_PREPASS_CACHE", true);
    static const bool kPreparedPassBindings =
        envFlag("SCENE_PREPARED_PASS_BINDINGS", true);
    static const bool kMaterialPrepassCacheTrace =
        envFlag("SCENE_MATERIAL_PREPASS_TRACE", false);
    static const bool kComposeMaterialPrepassCacheTrace =
        envFlag("SCENE_COMPOSELAYER_FBO_MATERIAL_PREPASS_TRACE", false);
    const bool cacheEnabled =
        kMaterialPrepassCacheEnabled &&
        (!inCompose || kComposeMaterialPrepassCacheEnabled);
    const bool cacheTrace =
        kMaterialPrepassCacheTrace ||
        (inCompose && kComposeMaterialPrepassCacheTrace);
    static const bool kPuppetTexturePrepassCache =
        envFlag("SCENE_PUPPET_TEXTURE_PREPASS_CACHE", true);
    const bool puppetTexturePrepassCacheSafe =
        kPuppetTexturePrepassCache &&
        obj.puppetController != nullptr &&
        usePuppetFinalSkinning &&
        textureSpaceEffectPuppetFinalCandidate &&
        !pstate.puppetAlbedoRendered;

    if (cacheTrace && !skipMaterialAndEffects && !obj.materialPasses.empty()) {
        sLog.out("[MaterialPrepassCacheTrace] obj=", obj.id, " stage=precheck",
                 " compose=", inCompose ? 1 : 0, " enabled=", cacheEnabled ? 1 : 0,
                 " matPasses=", (int)obj.materialPasses.size(), " colorBlend=", obj.colorBlendMode,
                 " puppet=", obj.puppetController != nullptr ? 1 : 0, " text=", obj.textLayer ? 1 : 0,
                 " alphaAnim=", obj.alphaAnimation.has_value() ? 1 : 0, " current=", cur.current != nil ? 1 : 0,
                 " pingA=", cur.pingTexA != nil ? 1 : 0, " pingB=", cur.pingTexB != nil ? 1 : 0);
    }
    if (skipMaterialAndEffects || !cacheEnabled || obj.materialPasses.size() != 1 ||
        (obj.puppetController != nullptr && !puppetTexturePrepassCacheSafe) ||
        obj.textLayer || pstate.puppetAlbedoRendered || obj.alphaAnimation.has_value() ||
        !cur.current || !cur.pingTexA) {
        return plan;
    }

    const ScenePass& pass = obj.materialPasses[0];
    const PreparedObjectFacts* preparedFacts =
        kPreparedPassBindings ? preparedObjectFactsFor(obj) : nullptr;
    const bool usePreparedMaterialFacts =
        preparedFacts && preparedFacts->materialPrepassFactsValid;
    auto textureBindingDynamicForCache = [&](const std::string& name) {
        if (name.empty()) return false;
        if (name == "previous") return true;
        if (name == "$mediaPreviousThumbnail" || name == "$mediaThumbnail") return true;
        if (isRtName(name)) return true;
        if (ctx.scene->videoControls.find(name) != ctx.scene->videoControls.end()) return true;
        if (m_textures.spritesheetInfo(name).has_value()) return true;
        return false;
    };

    bool bindingsStable = false;
    if (usePreparedMaterialFacts &&
        !preparedFacts->materialBindingsNeedRuntimeResolution) {
        bindingsStable = preparedFacts->materialBindingsStableExceptSpritesheets;
        if (bindingsStable) {
            for (const std::string& name : preparedFacts->materialSpritesheetCandidateNames) {
                if (m_textures.spritesheetInfo(name).has_value()) {
                    bindingsStable = false;
                    break;
                }
            }
        }
    } else {
        bindingsStable = !pass.source.has_value() && !pass.target.has_value();
        if (bindingsStable) {
            for (const auto& tb : pass.textures) {
                const std::string tbName =
                    effectiveTextureBindingName(tb, &ctx.scene->properties);
                if (textureBindingDynamicForCache(tbName)) {
                    bindingsStable = false;
                    break;
                }
            }
        }
        if (bindingsStable) {
            for (const auto& [slot, name] : pass.binds) {
                (void)slot;
                if (textureBindingDynamicForCache(name)) {
                    bindingsStable = false;
                    break;
                }
            }
        }
    }

    int untargetedNonDeferredEffectPasses = 0;
    bool effectsKeepPingAStable = true;
    bool stableDstCompatibleEffects = true;
    for (size_t effectPassIndex = 0; effectPassIndex < obj.effectPasses.size(); ++effectPassIndex) {
        const auto& effectPass = obj.effectPasses[effectPassIndex];
        if (!scenePassEffectVisible(effectPass)) continue;
        if (effectPass.type == PassType::Swap) {
            effectsKeepPingAStable = false;
            continue;
        }
        if (deferredFinalSceneEffectIndex.has_value() &&
            effectPassIndex == *deferredFinalSceneEffectIndex) {
            continue;
        }
        if (effectPass.source.has_value()) stableDstCompatibleEffects = false;
        if (effectPass.target.has_value()) {
            effectsKeepPingAStable = false;
            stableDstCompatibleEffects = false;
            break;
        }
        for (const auto& tb : effectPass.textures) {
            const std::string tbName =
                effectiveTextureBindingName(tb, &ctx.scene->properties);
            if (tbName != "previous" && isRtName(tbName)) {
                stableDstCompatibleEffects = false;
                break;
            }
        }
        for (const auto& [slot, name] : effectPass.binds) {
            (void)slot;
            if (name != "previous" && isRtName(name)) {
                stableDstCompatibleEffects = false;
                break;
            }
        }
        untargetedNonDeferredEffectPasses++;
        if (untargetedNonDeferredEffectPasses > 1) effectsKeepPingAStable = false;
    }

    const bool materialShaderCacheable = usePreparedMaterialFacts
        ? preparedFacts->materialShaderCacheable
        : (pass.shaderName.empty() || pass.shaderName == "flat" ||
           pass.shaderName == "genericimage2" || pass.shaderName == "genericimage3" ||
           pass.shaderName == "genericimage4");
    const bool blendCacheable = usePreparedMaterialFacts
        ? preparedFacts->materialBlendCacheable
        : (pass.blending == WallpaperEngine::Data::Model::BlendingMode_Normal ||
           pass.blending == WallpaperEngine::Data::Model::BlendingMode_Translucent ||
           pass.blending == WallpaperEngine::Data::Model::BlendingMode_Additive);
    const bool stableDstCacheEnabled =
        envFlag("SCENE_MATERIAL_PREPASS_CACHE_STABLE_RT", true);
    const bool layerCompositeSourceNeedsStableMaterialCache =
        imageLayerCompositeSource && untargetedNonDeferredEffectPasses > 0;
    const bool materialDstCacheable =
        (effectsKeepPingAStable && !layerCompositeSourceNeedsStableMaterialCache) ||
        (stableDstCacheEnabled && stableDstCompatibleEffects);
    plan.candidate =
        bindingsStable && materialDstCacheable && materialShaderCacheable && blendCacheable &&
        (!puppetTexturePrepassCacheSafe || effectsKeepPingAStable);

    if (cacheTrace) {
        sLog.out("[MaterialPrepassCacheTrace] obj=", obj.id, " stage=candidate",
                 " compose=", inCompose ? 1 : 0, " bindingsStable=", bindingsStable ? 1 : 0,
                 " effectsKeepPingAStable=", effectsKeepPingAStable ? 1 : 0,
                 " stableDstCache=", stableDstCacheEnabled ? 1 : 0,
                 " stableDstCompatibleEffects=", stableDstCompatibleEffects ? 1 : 0,
                 " layerSourceStable=", layerCompositeSourceNeedsStableMaterialCache ? 1 : 0,
                 " materialShaderCacheable=", materialShaderCacheable ? 1 : 0,
                 " blendCacheable=", blendCacheable ? 1 : 0, " shader=", pass.shaderName,
                 " effectPasses=", (int)obj.effectPasses.size(),
                 " untargetedNonDeferred=", untargetedNonDeferredEffectPasses);
    }
    if (!plan.candidate) return plan;

    plan.useStableDst =
        !effectsKeepPingAStable || layerCompositeSourceNeedsStableMaterialCache;
    if (plan.useStableDst) {
        plan.dstName = "_rt_imageLayerMaterialCache_" + std::to_string(obj.id);
        ctx.scene->rts.create(plan.dstName);
        m_rts.configureExtent(
            plan.dstName,
            RenderTargetExtent{
                .physical = {scaledW, scaledH},
                .logical = {objW, objH},
                .domain = (scaledW < objW || scaledH < objH)
                    ? RenderResolutionDomain::ObjectInternal
                    : RenderResolutionDomain::AuthoredExact,
                .uniformSemantic = ResolutionUniformSemantic::AuthoredLogical,
                .resolutionEpoch = ctx.resolution.epoch,
            });
        plan.dst = m_rts.getTexture(plan.dstName);
        if (!plan.dst) plan.candidate = false;
    } else {
        plan.dst = cur.pingTexA;
        plan.dstName = pingA;
    }
    if (!plan.candidate) return plan;

    const int composeOwnerId =
        inCompose ? ctx.activeComposeLayer->composeOwnerId : -1;
    plan.hash = materialPrepassContentHash(
        *ctx.scene, obj, pass, inCompose, composeOwnerId, plan.useStableDst,
        baseTextureName, objectAlpha, objectColor4, geometry, baseTextureUvMax,
        useBaseTexturePlacement, objectPositionScale, objectPositionOffset,
        mainScale, scaledW, scaledH, ctx.resolution.epoch);

    const auto cacheIt = m_materialPrepassCache.find(obj.id);
    plan.hit = cacheIt != m_materialPrepassCache.end() && cacheIt->second.valid &&
               cacheIt->second.hash == plan.hash &&
               cacheIt->second.width == (int)plan.dst.width &&
               cacheIt->second.height == (int)plan.dst.height;
    if (plan.hit) {
        ctx.frameStats.materialCacheHits++;
        if (inCompose) ctx.frameStats.composeMaterialCacheHits++;
        cur.current = plan.dst;
        cur.currentRtName = plan.dstName;
        currentIsStraightEffectSource =
            pulseStraightEffectSource &&
            !obj.materialPasses.empty() &&
            !obj.materialPasses.back().target.has_value() &&
            obj.materialPasses.back().shaderName.rfind("genericimage", 0) == 0;
        maskSource = cur.current;
        cur.mainPing.restoreCacheHit(
            plan.useStableDst
                ? MainPingCachePlacement::StableExternal
                : MainPingCachePlacement::SideA);
        cur.drawPassIndex += (int)obj.materialPasses.size();
        ctx.writtenRTs.insert((__bridge const void*)cur.current);
    } else {
        ctx.frameStats.materialCacheMisses++;
        if (inCompose) ctx.frameStats.composeMaterialCacheMisses++;
    }
    return plan;
}

} // namespace SceneRuntime
