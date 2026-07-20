// SceneRendererPassthroughSceneFetch.mm - passthrough scene framebuffer-fetch path extracted from SceneRendererImageObject.mm.
#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#import <Foundation/Foundation.h>
#import <CoreText/CoreText.h>

#include "Metal/RenderTargetPool.h"
#include "Metal/MetalPipelineCache.h"
#include "Metal/MetalRenderer.h"
#include "Metal/SignpostScope.h"
#include "Metal/WEEffectPipelineCache.h"
#include "Assets/TextureLoader.h"
#include "EvaluatedScene.h"
#include "TransformResolver.h"
#include "PuppetAnimationController.h"
#include "ViewportPlacement.h"
#include "PuppetPipeline.h"
#include "PuppetRenderPlan.h"

#include "WallpaperEngine/Logging/Log.h"
#include "WallpaperEngine/Data/Assets/Texture.h"

#include <unordered_set>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <vector>
#include <unordered_map>
#include <nlohmann/json.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "SceneFakeClock.h"
#include "DeferredFinalRoiMath.h"
#include "HashCombine.h"
#include "TextPropAccessors.h"
#include "TextLayerRasterScale.h"
#include "TextLayerRasterUtils.h"
#include "TextLayerRenderer.h"
#include "ImageObjectPassReaders.h"
#include "ImageObjectEffectPredicates.h"
#include "ImageObjectDeferredFinalGeom.h"
#include "ShaderMotionTextures.h"
#include "PuppetSkinDeltaStats.h"
#include "SceneBillboardProjection.h"
#include "SceneQuadAlignment.h"
#include "SceneRendererHelpers.h"
#include "SceneTextGeometry.h"
#include "SceneCompositeColorPolicy.h"
#include "SceneShaderPassPredicates.h"
#include "SceneShaderMetadata.h"
#include "SceneRendererEffectProfile.h"
#include "EffectInputJndProbe.h"
#include "Script/WEScriptRuntime.h"

namespace SceneRuntime {

bool SceneRenderer::tryRenderSinglePassPassthroughFetchCtx(
    RenderFrameContext& ctx,
    const SceneObject& obj,
    std::optional<size_t> skipEffectPassIndex,
    bool deferTerminalMaskReconstruction) {
    static const bool kEnabled =
        envFlag("SCENE_PASSTHROUGH_SCENE_FETCH", true);
    if (!kEnabled) return false;

    ctx.encoderBoundaryStats.notePassthroughSceneFetchAttempt();
    const auto reject = [&](PassthroughSceneFetchRejectReason reason) {
        ctx.encoderBoundaryStats.notePassthroughSceneFetchReject(reason);
        return false;
    };

    if (!m_we || !ctx.scene || !ctx.assets || !ctx.transformResolver ||
        skipEffectPassIndex.has_value() || deferTerminalMaskReconstruction) {
        return reject(PassthroughSceneFetchRejectReason::DeferredOrReconstruct);
    }

    const ScenePass* selected = nullptr;
    size_t selectedIndex = 0;
    for (size_t i = 0; i < obj.effectPasses.size(); ++i) {
        const ScenePass& candidate = obj.effectPasses[i];
        if (!scenePassEffectVisible(candidate) ||
            candidate.type == PassType::Swap ||
            candidate.shaderName.empty()) {
            continue;
        }
        if (selected) {
            return reject(PassthroughSceneFetchRejectReason::PassShape);
        }
        selected = &candidate;
        selectedIndex = i;
    }
    if (!selected) {
        return reject(PassthroughSceneFetchRejectReason::PassShape);
    }

    const ScenePass& pass = *selected;
    if (pass.type != PassType::Material || pass.source.has_value() ||
        pass.target.has_value() || !pass.textures.empty() ||
        !pass.binds.empty() ||
        pass.blending !=
            WallpaperEngine::Data::Model::BlendingMode_Normal) {
        return reject(PassthroughSceneFetchRejectReason::PassContract);
    }
    if (pass.depthtest !=
            WallpaperEngine::Data::Model::DepthtestMode_Disabled ||
        pass.depthwrite !=
            WallpaperEngine::Data::Model::DepthwriteMode_Disabled) {
        return reject(PassthroughSceneFetchRejectReason::Depth);
    }

    if (ctx.activeComposeLayer.has_value()) {
        return reject(PassthroughSceneFetchRejectReason::Compose);
    }
    for (const SceneObject& child : ctx.scene->objects) {
        if (child.composeLayerOwner < 0 ||
            child.composeLayerOwner >= (int)ctx.scene->objects.size()) {
            continue;
        }
        if (ctx.scene->objects[child.composeLayerOwner].id != obj.id) continue;
        if (ctx.transformResolver->resolveObjectVisible(child)) {
            return reject(PassthroughSceneFetchRejectReason::Compose);
        }
    }

    const bool isPrimary = ctx.full && ctx.full == ctx.fullPrimary;
    const bool isSecondary = ctx.full && ctx.full == ctx.fullSecondary;
    if (isPrimary == isSecondary) {
        return reject(PassthroughSceneFetchRejectReason::Attachment);
    }
    id<MTLTexture> other = isPrimary ? ctx.fullSecondary : ctx.fullPrimary;
    if (!other || other == ctx.full ||
        other.width != ctx.full.width || other.height != ctx.full.height ||
        other.pixelFormat != ctx.full.pixelFormat ||
        (isPrimary && ctx.fullRtName != "_rt_FullFrameBuffer") ||
        (isSecondary && ctx.fullRtName != "_rt_FullFrameBuffer_Copy") ||
        !ctx.sceneEnc || ctx.sceneEncDst != ctx.full) {
        return reject(PassthroughSceneFetchRejectReason::Attachment);
    }
    if (ctx.fullKnownEmpty) {
        return reject(PassthroughSceneFetchRejectReason::EmptyScene);
    }
    if (ctx.full.sampleCount != 1 || other.sampleCount != 1) {
        return reject(PassthroughSceneFetchRejectReason::Multisample);
    }
    if (ctx.sceneEncDepth != nil) {
        return reject(PassthroughSceneFetchRejectReason::Depth);
    }
    if (ctx.shaderMotionOutputEnabled ||
        !ctx.pendingTemporalMotionComposites.empty()) {
        return reject(PassthroughSceneFetchRejectReason::Motion);
    }
    if (!ctx.pendingColorBlendBatch.empty() || m_activeModelDraw != nullptr ||
        m_activePuppetSkinning != nullptr ||
        m_activeTextureAnimationDraw.has_value()) {
        return reject(PassthroughSceneFetchRejectReason::ActiveDrawState);
    }
    if (!m_activeSceneLights.pointColor.empty() ||
        !m_activeSceneLights.spotColor.empty() ||
        !m_activeSceneLights.tubeColor.empty() ||
        !m_activeSceneLights.directionalColor.empty() ||
        m_activeSceneLights.legacyCount != 0 ||
        !m_activeSceneLights.shadowProjection.empty() ||
        !m_activeSceneLights.shadowProjectionTransform.empty() ||
        m_activeSceneLights.directionalShadowAtlas != nil) {
        return reject(PassthroughSceneFetchRejectReason::SceneLights);
    }
    if (effectPassGpuProfileMatches(obj, pass)) {
        return reject(PassthroughSceneFetchRejectReason::GpuProfile);
    }

    const std::optional<MTLColorWriteMask> writeMask =
        effectiveWriteMaskCtx(ctx, pass);
    if (writeMask.value_or(MTLColorWriteMaskAll) != MTLColorWriteMaskAll) {
        return reject(PassthroughSceneFetchRejectReason::WriteMask);
    }
    if (!m_we->isFramebufferFetchEligible(pass.shaderName, *ctx.assets)) {
        return reject(PassthroughSceneFetchRejectReason::ShaderIneligible);
    }

    std::array<id<MTLTexture>, 16> texSlots{};
    std::array<std::string, 16> texNames{};
    texSlots[0] = ctx.full;
    texNames[0] = ctx.fullRtName;

    std::map<std::string, int> combos = pass.combos;
    for (const auto& [key, value] : pass.overrideCombos) {
        combos[key] = value;
    }
    applySamplerComboDefaultsCtx(ctx, pass.shaderName, texNames, combos);
    if (!combos.contains("MASK")) {
        const int maskSlot =
            samplerComboSlotCtx(ctx, pass.shaderName, "MASK", 1);
        combos["MASK"] =
            (maskSlot >= 0 && maskSlot < 16 && texSlots[maskSlot] != nil)
                ? 1
                : 0;
    }
    if (pass.shaderName == "effects/foliagesway" &&
        !combos.contains("MODE")) {
        combos["MODE"] = 0;
    }
    if (pass.shaderName == "effects/waterwaves" &&
        !combos.contains("TIMEOFFSET")) {
        combos["TIMEOFFSET"] = texSlots[2] ? 1 : 0;
    }
    if (pass.shaderName == "effects/waterwaves" &&
        !combos.contains("PERSPECTIVE")) {
        combos["PERSPECTIVE"] = obj.perspective ? 1 : 0;
    }

    const float objectAlpha =
        evalObjectAlpha(obj, ctx.timeSeconds, ctx.scriptAnimationEvents);
    const glm::vec4 objectColor4 = evalObjectColor4(obj);
    applyForceOpaqueAlphaComboCtx(pass, texNames, combos, objectAlpha);
    const auto samplers = buildSamplerSlotsCtx(texNames);

    const Metal::WEPipeline* preflight = m_we->get(
        pass.shaderName, combos, *ctx.assets, ctx.full.pixelFormat,
        static_cast<uint8_t>(pass.blending), writeMask,
        /*framebufferFetchTexSlot=*/0,
        /*sampleCount=*/1,
        /*hasMotionOutput=*/false,
        /*hasMotionCoverageOutput=*/false,
        /*stableCombosKey=*/nullptr,
        MTLPixelFormatInvalid);
    if (!preflight || !preflight->ok || !preflight->pso ||
        preflight->fragmentMayDiscard ||
        preflight->depthPixelFormat != MTLPixelFormatInvalid ||
        std::find(preflight->fsTextureBindings.begin(),
                  preflight->fsTextureBindings.end(), uint8_t{0}) !=
            preflight->fsTextureBindings.end()) {
        return reject(PassthroughSceneFetchRejectReason::Pipeline);
    }

    using SamplerDefaultKind = Metal::WESamplerDefault::Kind;
    const bool hasImplicitRenderTargetDefault = std::any_of(
        preflight->parsedSamplerDefaults.begin(),
        preflight->parsedSamplerDefaults.end(),
        [&](const Metal::WESamplerDefault& def) {
            return def.kind == SamplerDefaultKind::RenderTarget &&
                   def.slot < texSlots.size() && texSlots[def.slot] == nil;
        });
    if (hasImplicitRenderTargetDefault) {
        return reject(PassthroughSceneFetchRejectReason::SamplerDefault);
    }

    const bool profileThisPass = effectPassProfileEnabled();
    const uint32_t shaderDependencyMask = profileThisPass
        ? loadShaderRuntimeDependencyMask(pass.shaderName, *ctx.assets)
        : ShaderRuntimeDependencyNone;
    const auto profileStart = profileThisPass
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};

    // Force the existing scene encoder to restore fullscreen state even if
    // the previous draw left a narrower viewport/scissor or different PSO.
    ctx.sceneBindings.reset();
    const bool didDraw = drawWEFullscreenIntoEncoder(
        ctx.sceneEnc, *ctx.assets, *ctx.scene, pass, ctx.full,
        texSlots, &texNames, samplers, combos,
        std::optional<uint8_t>(static_cast<uint8_t>(pass.blending)),
        objectAlpha, objectColor4,
        std::nullopt, std::nullopt, std::nullopt,
        std::nullopt, std::nullopt, std::nullopt,
        WEQuadSpace::Pass, std::nullopt, ctx.timeSeconds,
        &ctx.sceneBindings, writeMask,
        /*framebufferFetchTexSlot=*/0,
        1.0f, std::nullopt, std::nullopt, 1.0f,
        preflight,
        /*hasMotionOutput=*/false,
        /*motionDeltaTime=*/0.0f,
        nil, std::nullopt);
    if (!didDraw) {
        return reject(PassthroughSceneFetchRejectReason::Draw);
    }

    if (profileThisPass) {
        const auto profileEnd = std::chrono::steady_clock::now();
        const uint64_t cpuNs =
            (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                profileEnd - profileStart).count();
        recordEffectPassProfile(
            obj, pass, selectedIndex, *ctx.scene,
            ctx.fullRtName, (int)ctx.full.width, (int)ctx.full.height,
            texSlots, texNames, ctx.full, ctx.full,
            nullptr,
            /*explicitTarget=*/false,
            /*distortionTarget=*/false,
            /*fileMask=*/false,
            /*fbFetch=*/true,
            /*fallback=*/false,
            shaderDependencyMask, cpuNs);
    }

    ctx.fullKnownEmpty = false;
    ctx.writtenRTs.insert((__bridge const void*)ctx.full);
    invalidateFullPingPongSyncCtx(ctx);
    ctx.modelSceneEncoder = nil;
    ctx.modelSceneEncoderDraws = 0;
    ctx.encoderBoundaryStats.noteFramebufferFetchOpportunity();
    ctx.encoderBoundaryStats.noteFramebufferFetchApplied();
    ctx.encoderBoundaryStats.notePassthroughSceneFetchApplied();
    return true;
}

} // namespace SceneRuntime
