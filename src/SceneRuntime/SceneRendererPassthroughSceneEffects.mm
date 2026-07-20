// SceneRendererPassthroughSceneEffects.mm - passthrough scene-effect orchestration extracted from SceneRendererImageObject.mm.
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

namespace {

bool maskBoundaryReconstructTraceEnabled() {
    static const bool enabled =
        envFlag("SCENE_EFFECT_MASK_BOUNDARY_TRACE", false);
    return enabled;
}

} // namespace

struct SceneRenderer::PassthroughMaskBoundaryPlan {
    bool active = false;
    size_t firstPass = 0;
    size_t lastPass = 0;
    int maskSlot = -1;
    std::string shaderName;
    std::string maskName;
    std::string intermediateTarget;
    id<MTLTexture> fileMask = nil;
    id<MTLTexture> lowA = nil;
    id<MTLTexture> lowB = nil;
    std::string lowAName;
    std::string lowBName;
    float scale = 0.5f;
    std::string rejectReason = "disabled";
};

bool SceneRenderer::hasVisibleComposeImageChildrenCtx(
    const RenderFrameContext& ctx, const SceneObject& obj) const {
    const auto& scene = *ctx.scene;
    for (const auto& child : scene.objects) {
        if (child.composeLayerOwner < 0 ||
            child.composeLayerOwner >= (int)scene.objects.size()) {
            continue;
        }
        if (scene.objects[child.composeLayerOwner].id != obj.id) continue;
        if (ctx.transformResolver->resolveObjectVisible(child)) return true;
    }
    return false;
}

SceneRenderer::PassthroughMaskBoundaryPlan
SceneRenderer::buildPassthroughMaskBoundaryPlanCtx(
    RenderFrameContext& ctx, const SceneObject& obj,
    std::optional<size_t> skipEffectPassIndex) {
    auto& scene = *ctx.scene;
    auto& assets = *ctx.assets;
    auto& full = ctx.full;
    auto& fullPrimary = ctx.fullPrimary;
    auto& fullSecondary = ctx.fullSecondary;
    id<MTLTexture> currentScene = full;
    PassthroughMaskBoundaryPlan maskBoundaryPlan;
    const bool kMaskBoundaryReconstruct =
        !forceMetalFXEffectRtScale(ctx.resolution) &&
        (ctx.maskBoundaryReconstructionEnabled ||
         envFlag("SCENE_EFFECT_MASK_BOUNDARY_RECONSTRUCT", false));
    const bool kMaskBoundaryReconstructTrace =
        maskBoundaryReconstructTraceEnabled();
    const float kMaskBoundaryReconstructScale = [&]() {
        const char* s = ::getenv("SCENE_EFFECT_MASK_BOUNDARY_SCALE");
        if (!s || !*s) return ctx.maskBoundaryReconstructionScale;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v)) {
            return ctx.maskBoundaryReconstructionScale;
        }
        return std::clamp(v, 0.25f, 0.75f);
    }();
    maskBoundaryPlan.scale = kMaskBoundaryReconstructScale;

    if (kMaskBoundaryReconstruct) {
        std::vector<size_t> visiblePasses;
        for (size_t i = 0; i < obj.effectPasses.size(); ++i) {
            const ScenePass& candidate = obj.effectPasses[i];
            if (!scenePassEffectVisible(candidate) || candidate.type == PassType::Swap) continue;
            visiblePasses.push_back(i);
        }

        bool eligible = !skipEffectPassIndex.has_value() &&
                        fullPrimary != nil && fullSecondary != nil &&
                        !ctx.shaderMotionOutputEnabled &&
                        visiblePasses.size() == 2;
        if (skipEffectPassIndex.has_value()) {
            maskBoundaryPlan.rejectReason = "deferred_pass";
        } else if (fullPrimary == nil || fullSecondary == nil) {
            maskBoundaryPlan.rejectReason = "missing_full_ping";
        } else if (ctx.shaderMotionOutputEnabled) {
            maskBoundaryPlan.rejectReason = "shader_motion_output";
        } else if (visiblePasses.size() != 2) {
            maskBoundaryPlan.rejectReason = "visible_pass_shape";
        } else {
            maskBoundaryPlan.rejectReason = "structure";
        }
        if (eligible) {
            const ScenePass& first = obj.effectPasses[visiblePasses[0]];
            const ScenePass& last = obj.effectPasses[visiblePasses[1]];
            const auto sameEffectInstance = [&]() {
                return first.effectInstanceId.has_value() &&
                       last.effectInstanceId.has_value() &&
                       first.effectInstanceId == last.effectInstanceId;
            };
            eligible = first.type == PassType::Material &&
                       last.type == PassType::Material &&
                       first.source == std::nullopt &&
                       last.source == std::nullopt &&
                       first.target.has_value() &&
                       *first.target == "_rt_FullCompoBuffer1" &&
                       !last.target.has_value() &&
                       first.shaderName == last.shaderName &&
                       // Family identity alone is insufficient: the rest of
                       // this predicate certifies the exact terminal-mask
                       // two-pass export before the reduced route is armed.
                       isPreciseBlurShaderName(last.shaderName) &&
                       sameEffectInstance() &&
                       !passComboEnabled(first, "VERTICAL") &&
                       passComboEnabled(last, "VERTICAL") &&
                       passComboEnabled(last, "ENABLEMASK") &&
                       passComboValue(first, "BLURALPHA", 1) != 0 &&
                       passComboValue(last, "BLURALPHA", 1) != 0 &&
                       first.blending == WallpaperEngine::Data::Model::BlendingMode_Normal &&
                       last.blending == WallpaperEngine::Data::Model::BlendingMode_Normal &&
                       !m_we->isFramebufferFetchEligible(first.shaderName, assets) &&
                       !m_we->isFramebufferFetchEligible(last.shaderName, assets);
            if (!eligible) {
                maskBoundaryPlan.rejectReason = "terminal_semantics";
            } else {
                const auto bind0 = last.binds.find(0);
                const auto bind1 = last.binds.find(1);
                eligible = bind0 != last.binds.end() && bind0->second == *first.target &&
                           bind1 != last.binds.end() && bind1->second == "previous";
                if (!eligible) maskBoundaryPlan.rejectReason = "terminal_bindings";
            }

            if (eligible) {
                const int maskSlot = samplerComboSlotCtx(ctx, last.shaderName, "MASK", -1);
                const auto& samplerModes =
                    samplerModesForShaderCtx(ctx, last.shaderName);
                std::string maskName;
                for (const auto& tb : last.textures) {
                    if (tb.index == maskSlot) {
                        maskName = effectiveTextureBindingName(
                            tb, ctx.scene ? &ctx.scene->properties : nullptr);
                    }
                }
                if (const auto it = last.binds.find(maskSlot); it != last.binds.end()) {
                    maskName = it->second;
                }
                const auto explicitlyDisabled = [](const auto& combos) {
                    const auto it = combos.find("MASK");
                    return it != combos.end() && it->second == 0;
                };
                const auto modeIt = samplerModes.find(maskSlot);
                std::string firstMaskName;
                for (const auto& tb : first.textures) {
                    if (tb.index == maskSlot) {
                        firstMaskName = effectiveTextureBindingName(
                            tb, ctx.scene ? &ctx.scene->properties : nullptr);
                    }
                }
                if (const auto it = first.binds.find(maskSlot); it != first.binds.end()) {
                    firstMaskName = it->second;
                }
                eligible = maskSlot >= 0 && maskSlot < 16 &&
                           modeIt != samplerModes.end() && modeIt->second == "opacitymask" &&
                           firstMaskName.empty() &&
                           !passComboEnabled(first, "MASK") &&
                           !passComboEnabled(first, "ENABLEMASK") &&
                           !maskName.empty() && maskName != "previous" && !isRtName(maskName) &&
                           !explicitlyDisabled(last.combos) &&
                           !explicitlyDisabled(last.overrideCombos);
                if (!eligible) {
                    maskBoundaryPlan.rejectReason = "mask_contract";
                } else {
                    maskBoundaryPlan.firstPass = visiblePasses[0];
                    maskBoundaryPlan.lastPass = visiblePasses[1];
                    maskBoundaryPlan.maskSlot = maskSlot;
                    maskBoundaryPlan.shaderName = last.shaderName;
                    maskBoundaryPlan.maskName = maskName;
                    maskBoundaryPlan.intermediateTarget = *first.target;
                }
            }

            if (eligible) {
                for (const size_t passIndex : visiblePasses) {
                    const ScenePass& candidate = obj.effectPasses[passIndex];
                    std::map<std::string, int> preflightCombos = candidate.combos;
                    for (const auto& [key, value] : candidate.overrideCombos) {
                        preflightCombos[key] = value;
                    }
                    preflightCombos["MASK"] = 0;
                    const Metal::WEPipeline* preflight =
                        m_we->get(candidate.shaderName, preflightCombos, assets,
                                  full.pixelFormat, (uint8_t)candidate.blending);
                    if (!preflight || !preflight->ok || !preflight->pso) {
                        eligible = false;
                        maskBoundaryPlan.rejectReason = "mask_off_preflight";
                        break;
                    }
                }
            }

            if (eligible) {
                maskBoundaryPlan.fileMask =
                    m_textures.tryLoadTexture(maskBoundaryPlan.maskName, assets);
                eligible = maskBoundaryPlan.fileMask != nil;
                if (!eligible) maskBoundaryPlan.rejectReason = "mask_load";
            }

            if (eligible) {
                const int fullW = std::max(1, (int)currentScene.width);
                const int fullH = std::max(1, (int)currentScene.height);
                const int lowW = std::max(
                    1, (int)std::lround((float)fullW * maskBoundaryPlan.scale));
                const int lowH = std::max(
                    1, (int)std::lround((float)fullH * maskBoundaryPlan.scale));
                const std::string prefix =
                    "_rt_maskBoundaryPassthrough_" + std::to_string(obj.id) + "_" +
                    std::to_string(first.effectInstanceId.value_or((int)visiblePasses[0]));
                maskBoundaryPlan.lowAName = prefix + "_a";
                maskBoundaryPlan.lowBName = prefix + "_b";
                scene.rts.create(maskBoundaryPlan.lowAName);
                scene.rts.create(maskBoundaryPlan.lowBName);
                m_rts.setFixedSize(maskBoundaryPlan.lowAName, lowW, lowH);
                m_rts.setFixedSize(maskBoundaryPlan.lowBName, lowW, lowH);
                m_rts.setAuthoredSize(maskBoundaryPlan.lowAName, fullW, fullH);
                m_rts.setAuthoredSize(maskBoundaryPlan.lowBName, fullW, fullH);
                maskBoundaryPlan.lowA = m_rts.getTexture(maskBoundaryPlan.lowAName);
                maskBoundaryPlan.lowB = m_rts.getTexture(maskBoundaryPlan.lowBName);
                eligible = maskBoundaryPlan.lowA != nil && maskBoundaryPlan.lowB != nil;
                if (!eligible) maskBoundaryPlan.rejectReason = "low_rt_allocation";
            }
        }
        maskBoundaryPlan.active = eligible;
        if (eligible) maskBoundaryPlan.rejectReason = "none";
    }

    if (kMaskBoundaryReconstructTrace &&
        (maskBoundaryPlan.active ||
         std::any_of(obj.effectPasses.begin(), obj.effectPasses.end(), [](const ScenePass& pass) {
             return isPreciseBlurShaderName(pass.shaderName);
         }))) {
        sLog.out("[MaskBoundaryReconstructPassthrough] obj=", obj.id,
                 " name=", obj.name,
                 " active=", maskBoundaryPlan.active ? 1 : 0,
                 " reason=", maskBoundaryPlan.rejectReason,
                 " first=", maskBoundaryPlan.firstPass,
                 " last=", maskBoundaryPlan.lastPass,
                 " shader=", maskBoundaryPlan.shaderName,
                 " mask=", maskBoundaryPlan.maskName,
                 " scale=", maskBoundaryPlan.scale,
                 " low=", maskBoundaryPlan.lowA ? (int)maskBoundaryPlan.lowA.width : 0,
                 "x", maskBoundaryPlan.lowA ? (int)maskBoundaryPlan.lowA.height : 0,
                 " full=", currentScene ? (int)currentScene.width : 0,
                 "x", currentScene ? (int)currentScene.height : 0);
    }
    return maskBoundaryPlan;
}

id<MTLTexture> SceneRenderer::snapshotPassthroughSceneMotionCtx(
    RenderFrameContext& ctx, const SceneObject& obj,
    id<MTLTexture> motionDst, size_t effectPassIndex) {
    if (!motionDst || motionDst != ctx.temporalMotionTexture) return nil;
    clearTemporalMotionTextureIfNeededCtx(ctx, @"shaderMotionPassthroughPreClear");
    const std::string snapshotName =
        "_rt_shaderMotionSceneSnapshot_passthrough_" +
        std::to_string(obj.id) + "_" + std::to_string(effectPassIndex & 1u);
    id<MTLTexture> snapshot =
        snapshotShaderMotionTexture(ctx.cmd,
                                    m_device,
                                    m_shaderMotionLocalTextures,
                                    ctx.temporalMotionTexture,
                                    snapshotName,
                                    ctx.frameStats,
                                    @"shaderMotionPassthroughSnapshot");
    if (snapshot && envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
        static std::unordered_set<std::string> s_loggedPassthroughMotionSnapshot;
        const std::string key =
            std::to_string(obj.id) + ":" +
            std::to_string((int)snapshot.width) + "x" +
            std::to_string((int)snapshot.height);
        if (s_loggedPassthroughMotionSnapshot.insert(key).second) {
            sLog.out("[WE-Motion] passthrough_motion_snapshot owner=",
                     obj.id,
                     " name=", obj.name,
                     " size=", (int)snapshot.width, "x", (int)snapshot.height);
        }
    }
    return snapshot;
}

std::optional<SceneRenderer::MaskBoundaryCompositeSource>
SceneRenderer::finishPassthroughMaskBoundaryCtx(
    RenderFrameContext& ctx, const SceneObject& obj,
    const PassthroughMaskBoundaryPlan& plan,
    id<MTLTexture> sceneSample, id<MTLTexture> effectTexture,
    bool deferTerminalMaskReconstruction,
    bool dumpObjectRt, int& dumpObjectRtIndex) {
    auto& cmd = ctx.cmd;
    const float timeSeconds = ctx.timeSeconds;
    auto& frameStats = ctx.frameStats;
    auto& full = ctx.full;
    auto& fullRtName = ctx.fullRtName;
    auto& fullPrimary = ctx.fullPrimary;
    auto& fullSecondary = ctx.fullSecondary;
    auto& fullKnownEmpty = ctx.fullKnownEmpty;
    auto& writtenRTs = ctx.writtenRTs;
    id<MTLTexture> currentScene = full;
    const size_t effectPassIndex = plan.lastPass;
    const bool kMaskBoundaryReconstructTrace =
        maskBoundaryReconstructTraceEnabled();
    vector_float2 maskUvMax{1.0f, 1.0f};
    if (const auto tr = m_textures.texResolution(plan.maskName)) {
        if (tr->texWidth > 0.0f) {
            maskUvMax.x = std::clamp(
                tr->realWidth / tr->texWidth, 0.0f, 1.0f);
        }
        if (tr->texHeight > 0.0f) {
            maskUvMax.y = std::clamp(
                tr->realHeight / tr->texHeight, 0.0f, 1.0f);
        }
    }

    if (deferTerminalMaskReconstruction &&
        currentScene && effectTexture && plan.fileMask) {
        if (kMaskBoundaryReconstructTrace) {
            sLog.out("[MaskBoundaryReconstructPassthrough] defer_to_flush obj=",
                     obj.id,
                     " pass=", effectPassIndex,
                     " low=", (int)effectTexture.width, "x", (int)effectTexture.height,
                     " full=", (int)currentScene.width, "x",
                     (int)currentScene.height,
                     " mask=", plan.maskName);
        }
        return MaskBoundaryCompositeSource{
            sceneSample, effectTexture, plan.fileMask, maskUvMax};
    }

    id<MTLTexture> reconstructDst =
        (currentScene == fullPrimary) ? fullSecondary : fullPrimary;
    const std::string reconstructDstName =
        (reconstructDst == fullSecondary)
            ? "_rt_FullFrameBuffer_Copy"
            : "_rt_FullFrameBuffer";
    if (reconstructDst && reconstructDst != currentScene &&
        plan.fileMask) {
        std::array<id<MTLTexture>, 16> reconstructSlots = {
            sceneSample, effectTexture, plan.fileMask,
            nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil
        };
        const FragmentUniforms reconstructUniforms{
            timeSeconds,
            vector_float2{(float)reconstructDst.width,
                          (float)reconstructDst.height},
            0.0f,
            vector_float2{1.0f, 1.0f},
            vector_float2{0.0f, 0.0f}
        };
        FragmentUniforms paddedMaskUniforms = reconstructUniforms;
        paddedMaskUniforms.bloomParams0.z = maskUvMax.x;
        paddedMaskUniforms.bloomParams0.w = maskUvMax.y;
        const bool reconstructed = drawFullscreen(
            cmd, reconstructDst, reconstructSlots,
            Metal::ShaderKind::MaskedEffectReconstruct, 0,
            Metal::BlendMode::Disabled, paddedMaskUniforms,
            std::nullopt, false, true,
            std::optional<MTLClearColor>(
                MTLClearColorMake(0.0, 0.0, 0.0, 0.0)),
            "maskedEffectBoundaryReconstructPassthrough",
            &ctx.encoderBoundaryStats,
            StandaloneEncoderSource::Mask);
        if (reconstructed) {
            frameStats.renderEncoders++;
            frameStats.effectEncoders++;
            ctx.encoderBoundaryStats.noteLegacyStandalone(
                StandaloneEncoderSource::Mask);
            writtenRTs.insert((__bridge const void*)reconstructDst);
            full = reconstructDst;
            fullRtName = reconstructDstName;
            fullKnownEmpty = false;
            invalidateFullPingPongSyncCtx(ctx);
            if (kMaskBoundaryReconstructTrace) {
                sLog.out("[MaskBoundaryReconstructPassthrough] draw obj=", obj.id,
                         " pass=", effectPassIndex,
                         " low=", (int)effectTexture.width, "x", (int)effectTexture.height,
                         " full=", (int)reconstructDst.width, "x",
                         (int)reconstructDst.height,
                         " mask=", plan.maskName);
            }
            if (dumpObjectRt) {
                dumpObjectRtTextureCtx(
                    ctx, obj, dumpObjectRt, dumpObjectRtIndex,
                    reconstructDst, "mask_boundary_reconstruct");
            }
        } else {
            sLog.error("[MaskBoundaryReconstructPassthrough] draw failed obj=",
                       obj.id, " pass=", effectPassIndex);
        }
    } else {
        sLog.error("[MaskBoundaryReconstructPassthrough] missing reconstruction resource obj=",
                   obj.id, " pass=", effectPassIndex);
    }
    return std::nullopt;
}

std::optional<SceneRenderer::MaskBoundaryCompositeSource>
SceneRenderer::renderPassthroughSceneEffectPassesCtx(
    RenderFrameContext& ctx, const SceneObject& obj,
    const PassthroughMaskBoundaryPlan& plan,
    std::optional<size_t> skipEffectPassIndex,
    bool deferTerminalMaskReconstruction,
    bool dumpPassthroughRt, int& dumpPassthroughRtIndex) {
    auto& scene = *ctx.scene;
    auto& assets = *ctx.assets;
    auto& cmd = ctx.cmd;
    const float timeSeconds = ctx.timeSeconds;
    auto& frameStats = ctx.frameStats;
    auto& full = ctx.full;
    auto& fullRtName = ctx.fullRtName;
    auto& fullPrimary = ctx.fullPrimary;
    auto& fullSecondary = ctx.fullSecondary;
    auto& fullKnownEmpty = ctx.fullKnownEmpty;
    auto& writtenRTs = ctx.writtenRTs;
    id<MTLTexture> currentScene = full;
    std::string currentSceneName = fullRtName;
    if (currentSceneName.empty()) {
        currentSceneName = (currentScene == fullSecondary) ? "_rt_FullFrameBuffer_Copy" : "_rt_FullFrameBuffer";
    }
    const float objectAlpha = evalObjectAlpha(obj, timeSeconds, ctx.scriptAnimationEvents);
    const glm::vec4 objectColor4 = evalObjectColor4(obj);

    auto resolveMaskBoundaryAlias = [&](const std::string& name) -> std::string {
        if (plan.active && name == plan.intermediateTarget) {
            return plan.lowAName;
        }
        return name;
    };

    auto sampleableCurrentScene = [&]() -> id<MTLTexture> {
        return sampleableSceneTextureCtx(ctx, currentScene, currentSceneName);
    };
    auto bindSceneTexture = [&](const std::string& name) -> id<MTLTexture> {
        if (name == "previous" ||
            name == "_rt_FullFrameBuffer" ||
            name == "_rt_FullFrameBuffer_Copy") {
            return sampleableCurrentScene();
        }
        return resolveTextureBinding(m_rts, m_textures, assets, name, timeSeconds, std::string());
    };
    auto temporalMotionTargetForSceneDst = [&](id<MTLTexture> dst) -> id<MTLTexture> {
        id<MTLTexture> motion = ctx.temporalMotionTexture;
        if (!ctx.shaderMotionOutputEnabled || !dst || !motion) return nil;
        if (dst.width != motion.width ||
            dst.height != motion.height ||
            dst.sampleCount != motion.sampleCount ||
            motion.pixelFormat != MTLPixelFormatRG16Float) {
            return nil;
        }
        return motion;
    };
    std::optional<MaskBoundaryCompositeSource> deferredMaskComposite;
    for (size_t effectPassIndex = 0; effectPassIndex < obj.effectPasses.size(); ++effectPassIndex) {
        const auto& pass = obj.effectPasses[effectPassIndex];
        if (skipEffectPassIndex.has_value() && effectPassIndex == *skipEffectPassIndex) continue;
        if (!scenePassEffectVisible(pass)) continue;
        if (pass.type == PassType::Swap) continue;
        if (pass.shaderName.empty()) continue;

        id<MTLTexture> currentSceneSampleable = sampleableCurrentScene();
        if (!currentSceneSampleable) continue;

        std::array<id<MTLTexture>, 16> texSlots = {nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
        std::array<std::string, 16> texNames = {"", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""};
        if (pass.source.has_value()) {
            if (*pass.source == "previous" ||
                *pass.source == "_rt_FullFrameBuffer" ||
                *pass.source == "_rt_FullFrameBuffer_Copy") {
                texSlots[0] = currentSceneSampleable;
                texNames[0] = currentSceneName;
            } else {
                const std::string sourceName = resolveMaskBoundaryAlias(*pass.source);
                texSlots[0] = m_rts.getTexture(sourceName);
                texNames[0] = sourceName;
            }
        } else {
            texSlots[0] = currentSceneSampleable;
            texNames[0] = currentSceneName;
        }
        if (!texSlots[0]) continue;

        for (const auto& tb : pass.textures) {
            if (tb.index < 0 || tb.index >= 16) continue;
            if (tb.index == 0) continue;
            const std::string tbName = effectiveTextureBindingName(tb, ctx.scene ? &ctx.scene->properties : nullptr);
            if (tbName == "previous" ||
                tbName == "_rt_FullFrameBuffer" ||
                tbName == "_rt_FullFrameBuffer_Copy") {
                texSlots[tb.index] = currentSceneSampleable;
                texNames[tb.index] = currentSceneName;
                continue;
            }
            const std::string resolvedName = resolveMaskBoundaryAlias(tbName);
            const auto tex = bindSceneTexture(resolvedName);
            if (tex) texSlots[tb.index] = tex;
            texNames[tb.index] = resolvedName;
        }
        for (const auto& [slot, name] : pass.binds) {
            if (slot < 0 || slot >= 16) continue;
            if (name == "previous" ||
                name == "_rt_FullFrameBuffer" ||
                name == "_rt_FullFrameBuffer_Copy") {
                texSlots[slot] = currentSceneSampleable;
                texNames[slot] = currentSceneName;
                continue;
            }
            const std::string resolvedName = resolveMaskBoundaryAlias(name);
            const auto tex = bindSceneTexture(resolvedName);
            if (tex) texSlots[slot] = tex;
            texNames[slot] = resolvedName;
        }
        applyLegacyMaskRemapCtx(ctx, pass.shaderName, texSlots, texNames);

        id<MTLTexture> dst = nil;
        std::string dstName;
        bool dstKnownEmpty = true;
        if (pass.target.has_value()) {
            dst = m_rts.getTexture(*pass.target);
            dstName = *pass.target;
            dstKnownEmpty = !writtenRTs.contains((__bridge const void*)dst);
        } else if (currentScene == fullPrimary) {
            dst = fullSecondary;
            dstName = "_rt_FullFrameBuffer_Copy";
        } else {
            dst = fullPrimary;
            dstName = "_rt_FullFrameBuffer";
        }
        const bool maskBoundaryPass =
            plan.active &&
            effectPassIndex >= plan.firstPass &&
            effectPassIndex <= plan.lastPass;
        if (maskBoundaryPass) {
            if (effectPassIndex == plan.firstPass) {
                dst = plan.lowA;
                dstName = plan.lowAName;
            } else {
                dst = plan.lowB;
                dstName = plan.lowBName;
            }
            dstKnownEmpty = true;
        }
        if (!dst) continue;

        id<MTLTexture> passthroughResolveDst = nil;
        if (dst.sampleCount > 1) {
            passthroughResolveDst = m_rts.getResolveTexture(dstName);
            if (!passthroughResolveDst ||
                passthroughResolveDst.sampleCount != 1 ||
                passthroughResolveDst.width != dst.width ||
                passthroughResolveDst.height != dst.height ||
                passthroughResolveDst.pixelFormat != dst.pixelFormat) {
                continue;
            }
        }

        std::map<std::string, int> combos = pass.combos;
        for (const auto& [k, v] : pass.overrideCombos) combos[k] = v;
        applySamplerComboDefaultsCtx(ctx, pass.shaderName, texNames, combos);
        if (!combos.contains("MASK")) {
            const int maskSlot = samplerComboSlotCtx(ctx, pass.shaderName, "MASK", 1);
            combos["MASK"] = (maskSlot >= 0 && maskSlot < 16 && texSlots[maskSlot] != nil) ? 1 : 0;
        }
        if (pass.shaderName == "effects/foliagesway" && !combos.contains("MODE")) combos["MODE"] = 0;
        if (pass.shaderName == "effects/waterwaves" && !combos.contains("TIMEOFFSET")) combos["TIMEOFFSET"] = (texSlots[2] != nil) ? 1 : 0;
        if (pass.shaderName == "effects/waterwaves" && !combos.contains("PERSPECTIVE")) combos["PERSPECTIVE"] = obj.perspective ? 1 : 0;
        applyForceOpaqueAlphaComboCtx(pass, texNames, combos, objectAlpha);
        if (maskBoundaryPass) {
            combos["MASK"] = 0;
        }

            const auto samplers = buildSamplerSlotsCtx(texNames);
            id<MTLTexture> motionDst = temporalMotionTargetForSceneDst(dst);
            id<MTLTexture> previousMotion =
                snapshotPassthroughSceneMotionCtx(
                    ctx, obj, motionDst, effectPassIndex);
        const bool profileThisPass = effectPassProfileEnabled();
        const uint32_t shaderDependencyMask = profileThisPass
            ? loadShaderRuntimeDependencyMask(pass.shaderName, assets)
            : ShaderRuntimeDependencyNone;
        const auto profileStart = profileThisPass
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};
        const bool didDraw = drawWEFullscreen(
            cmd, assets, scene, pass, dst,
            texSlots, &texNames, samplers, combos,
            std::optional<uint8_t>((uint8_t)pass.blending),
            objectAlpha, objectColor4,
            std::nullopt, std::nullopt, std::nullopt,
            std::nullopt, std::nullopt, std::nullopt,
            WEQuadSpace::Pass, std::nullopt,
            pass.target.has_value() && !dstKnownEmpty,
            dstKnownEmpty,
            timeSeconds,
            &ctx.encoderBoundaryStats, StandaloneEncoderSource::Passthrough,
            std::nullopt,
            effectiveWriteMaskCtx(ctx, pass),
            passthroughResolveDst,
            motionDst,
            ctx.dtSeconds,
            previousMotion,
            nil,
            nullptr,
            false,
            std::nullopt,
            &obj,
            &dstName);

            if (!didDraw) continue;
            if (profileThisPass) {
                const auto profileEnd = std::chrono::steady_clock::now();
                const uint64_t cpuNs = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                    profileEnd - profileStart).count();
                bool fileMask = false;
                for (const auto& name : texNames) {
                    fileMask = fileMask || name.rfind("masks/", 0) == 0;
                }
                recordEffectPassProfile(obj,
                                        pass,
                                        effectPassIndex,
                                        scene,
                                        dstName,
                                        (int)dst.width,
                                        (int)dst.height,
                                        texSlots,
                                        texNames,
                                        currentSceneSampleable,
                                        dst,
                                        nullptr,
                                        pass.target.has_value(),
                                        false,
                                        fileMask,
                                        false,
                                        false,
                                        shaderDependencyMask,
                                        cpuNs);
            }
            if (motionDst == ctx.temporalMotionTexture) {
                ctx.temporalMotionTextureNeedsClear = false;
            }
            frameStats.renderEncoders++;
        frameStats.effectEncoders++;
        ctx.encoderBoundaryStats.noteLegacyStandalone(
            StandaloneEncoderSource::Passthrough);
        writtenRTs.insert((__bridge const void*)dst);

        if (dumpPassthroughRt) {
            std::ostringstream stage;
            stage << "passthrough" << effectPassIndex << "_" << pass.shaderName;
            dumpObjectRtTextureCtx(ctx, obj, dumpPassthroughRt, dumpPassthroughRtIndex,
                                   dst, stage.str());
        }

        if (maskBoundaryPass && effectPassIndex == plan.lastPass) {
            deferredMaskComposite = finishPassthroughMaskBoundaryCtx(
                ctx, obj, plan, currentSceneSampleable, dst,
                deferTerminalMaskReconstruction,
                dumpPassthroughRt, dumpPassthroughRtIndex);
            if (!deferredMaskComposite.has_value()) {
                currentScene = full;
                currentSceneName = fullRtName;
            }
            continue;
        }
        if (!maskBoundaryPass && !pass.target.has_value()) {
            currentScene = dst;
            currentSceneName = dstName;
            full = dst;
            fullRtName = dstName;
            fullKnownEmpty = false;
            invalidateFullPingPongSyncCtx(ctx);
        }
    }
    return deferredMaskComposite;
}

std::optional<SceneRenderer::MaskBoundaryCompositeSource>
SceneRenderer::renderPassthroughSceneEffectsCtx(
    RenderFrameContext& ctx,
    const SceneObject& obj,
    std::optional<size_t> skipEffectPassIndex,
    bool deferTerminalMaskReconstruction) {
    const bool signpostProfile = Metal::signpostProfileEnabled();
    auto& full = ctx.full;
    if (!obj.passthrough || obj.effectPasses.empty() || !m_we) return std::nullopt;
    if (!ctx.transformResolver->resolveObjectVisible(obj)) return std::nullopt;
    if (!full) return std::nullopt;

    static const std::string kDumpPassthroughRtFilter = []() {
        const char* s = ::getenv("SCENE_DUMP_OBJECT_RT");
        return std::string(s ? s : "");
    }();
    const bool dumpPassthroughRt = [&]() {
        if (const auto frame = envInt("SCENE_DUMP_OBJECT_RT_FRAME")) {
            if (*frame < 0 || ctx.frameIndex != (uint64_t)*frame) return false;
        }
        if (kDumpPassthroughRtFilter.empty()) return false;
        if (kDumpPassthroughRtFilter == "1" || kDumpPassthroughRtFilter == "all" ||
            kDumpPassthroughRtFilter == "*") {
            return true;
        }
        if (kDumpPassthroughRtFilter == std::to_string(obj.id)) return true;
        return obj.name.find(kDumpPassthroughRtFilter) != std::string::npos;
    }();
    int dumpPassthroughRtIndex = 0;
    if (obj.copybackgroundSpecified && !obj.copybackground &&
        !hasVisibleComposeImageChildrenCtx(ctx, obj) &&
        !passesUseImageLayerCompositeDependency(obj.effectPasses)) {
        // Explicit no-background compose layers only affect their own captured
        // content.  Treating an empty local layer as a full-scene post pass
        // turns local opacity/mask effects into a screen-wide matte.  A
        // childless owner that samples _rt_imageLayerComposite_* is still
        // self-contained: those textures are the captured content.
        return std::nullopt;
    }
    Metal::OptionalSignpostScope spPassthroughEffects(signpostProfile,
                                                      "image.passthrough_effects");

    flushPendingColorBlendBatchCtx(ctx);
    if (!dumpPassthroughRt &&
        tryRenderSinglePassPassthroughFetchCtx(
            ctx, obj, skipEffectPassIndex,
            deferTerminalMaskReconstruction)) {
        return std::nullopt;
    }
    endSceneEncoderCtx(ctx, EncoderBreakReason::ReadAfterWrite);

    PassthroughMaskBoundaryPlan maskBoundaryPlan =
        buildPassthroughMaskBoundaryPlanCtx(ctx, obj, skipEffectPassIndex);
    return renderPassthroughSceneEffectPassesCtx(
        ctx, obj, maskBoundaryPlan, skipEffectPassIndex,
        deferTerminalMaskReconstruction,
        dumpPassthroughRt, dumpPassthroughRtIndex);
}

} // namespace SceneRuntime
