// SceneRendererPuppetClipGraph.mm - puppet clip graph rendering extracted from SceneRendererImageObject.mm.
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

void SceneRenderer::applyPuppetCombosCtx(
    const std::optional<PuppetSkinningData>& puppetSkinning,
    std::map<std::string, int>& combos) {
    if (puppetSkinning.has_value()) {
        combos["SKINNING"] = 1;
        combos["BONECOUNT"] = puppetSkinning->boneCount;
        if (!puppetSkinning->boneAlphas.empty()) {
            combos["SKINNING_ALPHA"] = 1;
        }
    }
}

PuppetClipGraphDrawResult SceneRenderer::drawPuppetClipGraphCtx(
    RenderFrameContext& ctx,
    const SceneObject& obj,
    const PuppetClipGraphDrawRequest& request) {
    PuppetClipGraphDrawResult result;
    if (!request.plan || !request.plan->valid || !request.mesh ||
        !request.skinning || !request.pass || !request.colorTarget ||
        !request.textures[0] || !ctx.scene || !ctx.assets || !ctx.cmd) {
        return result;
    }
    const PuppetRenderPlan& plan = *request.plan;
    const auto& mesh = *request.mesh;
    if (plan.clipPasses.empty()) return result;

    auto& scene = *ctx.scene;
    auto& assets = *ctx.assets;
    auto& skinning = *request.skinning;
    auto applySkinningCombos = [&](std::map<std::string, int>& combos) {
        combos["SKINNING"] = 1;
        combos["BONECOUNT"] = skinning.boneCount;
        if (!skinning.boneAlphas.empty()) combos["SKINNING_ALPHA"] = 1;
    };

    endSceneEncoderCtx(ctx, EncoderBreakReason::MaskBoundary);
    const PuppetSkinningData* previousSkinning = m_activePuppetSkinning;
    m_activePuppetSkinning = &skinning;

    std::vector<id<MTLTexture>> clippingMasks;
    clippingMasks.reserve(plan.clipPasses.size());
    bool graphValid = true;
    for (const PuppetClipPassPlan& clipPlan : plan.clipPasses) {
        if (clipPlan.clipGroupIndex >= mesh.clipGroups.size()) {
            graphValid = false;
            break;
        }
        const auto& clip = mesh.clipGroups[clipPlan.clipGroupIndex];
        const std::string maskRtName =
            "_rt_PuppetClipMask_" + std::to_string(obj.id) + "_" +
            std::to_string(clipPlan.clipGroupIndex);
        RenderTargetRegistry::RenderTargetSpec maskSpec;
        maskSpec.pixelFormat = RenderTargetPixelFormat::R8Unorm;
        maskSpec.lifetimeClass = RenderTargetLifetimeClass::Frame;
        maskSpec.clearSemantics = RenderTargetClearSemantics::ClearTransparent;
        scene.rts.create(maskRtName, maskSpec);
        // Original WE renders Puppet clipping masks at half the destination
        // dimensions and samples them through normalized screen UVs.
        const int maskWidth = std::max(1, ((int)request.colorTarget.width + 1) / 2);
        const int maskHeight = std::max(1, ((int)request.colorTarget.height + 1) / 2);
        m_rts.setFixedSize(maskRtName, maskWidth, maskHeight);
        id<MTLTexture> maskRt = m_rts.getTexture(maskRtName);
        id<MTLTexture> authoredMask = m_textures.tryLoadTexture(clip.maskTexture, assets);
        if (!maskRt || !authoredMask) {
            graphValid = false;
            break;
        }

        ScenePass maskPass;
        maskPass.shaderName = "clippingmaskimage4";
        maskPass.blending = WallpaperEngine::Data::Model::BlendingMode_Translucent;
        maskPass.depthtest = WallpaperEngine::Data::Model::DepthtestMode_Disabled;
        maskPass.depthwrite = WallpaperEngine::Data::Model::DepthwriteMode_Disabled;

        std::array<id<MTLTexture>, 16> maskTextures = {};
        std::array<std::string, 16> maskNames = {};
        maskTextures[0] = request.textures[0];
        maskTextures[1] = authoredMask;
        maskNames[0] = request.textureNames[0];
        maskNames[1] = clip.maskTexture;
        std::map<std::string, int> maskCombos;
        applySkinningCombos(maskCombos);
        maskCombos["ALPHATOCOVERAGE"] = 0;
        const auto maskSamplers = buildSamplerSlotsCtx(maskNames);

        bool maskEmpty = true;
        for (const PuppetDrawSlice& source : clipPlan.maskSources) {
            skinning.selectVertices(source.indexOffset, source.indexCount);
            const bool drewMask = drawWEFullscreen(
                ctx.cmd, assets, scene, maskPass, maskRt,
                maskTextures, &maskNames, maskSamplers, maskCombos,
                (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent,
                1.0f, glm::vec4(1.0f),
                request.modelMatrix, std::nullopt, request.modelViewProjMatrix,
                std::nullopt, std::nullopt, std::nullopt,
                WEQuadSpace::Scene, std::nullopt,
                !maskEmpty, maskEmpty, ctx.timeSeconds,
                &ctx.encoderBoundaryStats, StandaloneEncoderSource::Puppet,
                maskEmpty
                    ? std::optional<MTLClearColor>(MTLClearColorMake(0, 0, 0, 0))
                    : std::nullopt);
            if (!drewMask) {
                graphValid = false;
                break;
            }
            maskEmpty = false;
            result.maskDraws++;
            ctx.frameStats.renderEncoders++;
            ctx.frameStats.maskEncoders++;
            ctx.encoderBoundaryStats.noteLegacyStandalone(
                StandaloneEncoderSource::Puppet);
        }
        if (!graphValid || maskEmpty) {
            graphValid = false;
            break;
        }
        if (request.dumpMasks && request.dumpIndex) {
            dumpObjectRtTextureCtx(ctx, obj, true, *request.dumpIndex, maskRt,
                                   "puppet_clip_mask_" +
                                       std::to_string(clipPlan.clipGroupIndex));
        }
        clippingMasks.push_back(maskRt);
    }

    auto drawColorSlice = [&](const PuppetDrawSlice& slice,
                              id<MTLTexture> clippingMask) -> bool {
        skinning.selectVertices(slice.indexOffset, slice.indexCount);
        auto sliceTextures = request.textures;
        auto sliceNames = request.textureNames;
        auto sliceCombos = request.combos;
        applySkinningCombos(sliceCombos);
        if (clippingMask) {
            sliceTextures[8] = clippingMask;
            sliceNames[8] = "_rt_PuppetClipMask";
            sliceCombos["CLIPPINGTARGET"] = 1;
            sliceCombos["CLIPPINGUVS"] = 1;
        }
        const auto sliceSamplers = buildSamplerSlotsCtx(sliceNames);
        const bool firstColorDraw = !result.colorModified;
        const bool drew = drawWEFullscreen(
            ctx.cmd, assets, scene, *request.pass, request.colorTarget,
            sliceTextures, &sliceNames, sliceSamplers, sliceCombos,
            request.blendOverride, request.objectAlpha, request.objectColor4,
            request.modelMatrix, std::nullopt, request.modelViewProjMatrix,
            request.scissor, request.uvScale, request.uvOffset,
            WEQuadSpace::Scene, std::nullopt,
            firstColorDraw ? request.preserveColor : true,
            firstColorDraw ? request.colorTargetKnownEmpty : false,
            ctx.timeSeconds,
            &ctx.encoderBoundaryStats, StandaloneEncoderSource::Puppet,
            firstColorDraw ? request.clearColor : std::nullopt,
            request.writeMask,
            nil,
            request.motionTarget,
            request.motionDeltaTime,
            request.previousMotionTexture,
            request.motionCoverageTarget,
            nullptr,
            false,
            std::nullopt,
            nullptr,
            nullptr,
            request.preserveMotionAttachments);
        if (drew) {
            result.colorModified = true;
            result.colorDraws++;
            ctx.frameStats.renderEncoders++;
            ctx.frameStats.sceneEncoders++;
            ctx.encoderBoundaryStats.noteLegacyStandalone(
                StandaloneEncoderSource::Puppet);
        }
        return drew;
    };

    if (graphValid) {
        for (const PuppetDrawSlice& source : plan.visibleMaskSources) {
            if (!drawColorSlice(source, nil)) {
                graphValid = false;
                break;
            }
        }
    }
    if (graphValid) {
        for (size_t clipIndex = 0; clipIndex < plan.clipPasses.size(); ++clipIndex) {
            if (clipIndex >= clippingMasks.size() ||
                !drawColorSlice(plan.clipPasses[clipIndex].target,
                                clippingMasks[clipIndex])) {
                graphValid = false;
                break;
            }
        }
    }
    if (graphValid) {
        for (const PuppetDrawSlice& ordinary : plan.ordinarySubmeshes) {
            if (!drawColorSlice(ordinary, nil)) {
                graphValid = false;
                break;
            }
        }
    }

    skinning.selectAllVertices();
    m_activePuppetSkinning = previousSkinning;
    result.success = graphValid && result.colorModified;
    if (envFlag("SCENE_PUPPET_CLIP_GRAPH_TRACE", false)) {
        sLog.out("[PuppetClipGraph] obj=", obj.id,
                 " name=", obj.name,
                 " stage=", request.stage ? request.stage : "unknown",
                 " success=", result.success ? 1 : 0,
                 " masks=", result.maskDraws,
                 " draws=", result.colorDraws,
                 " motion=", request.motionTarget ? 1 : 0,
                 " coverage=", request.motionCoverageTarget ? 1 : 0);
    }
    return result;
}

} // namespace SceneRuntime
