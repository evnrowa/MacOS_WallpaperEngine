// SceneRendererPassthroughOwnerEffects.mm - passthrough owner effect orchestration extracted from SceneRendererImageObject.mm.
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

id<MTLTexture> SceneRenderer::snapshotPassthroughOwnerMotionCtx(
    RenderFrameContext& ctx,
    const SceneObject& obj,
    id<MTLTexture> motionDst,
    size_t effectPassIndex) {
    if (!motionDst || motionDst != ctx.temporalMotionTexture) return nil;
    clearTemporalMotionTextureIfNeededCtx(ctx, @"shaderMotionPassthroughPreClear");
    const std::string snapshotName =
        "_rt_shaderMotionSceneSnapshot_owner_" +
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

bool SceneRenderer::renderPassthroughOwnerEffectsCtx(RenderFrameContext& ctx, const SceneObject& obj) {
    if (!obj.passthrough || obj.effectPasses.empty() || !m_we) return false;

    auto& scene = *ctx.scene;
    auto& assets = *ctx.assets;
    auto& cmd = ctx.cmd;
    const float timeSeconds = ctx.timeSeconds;
    auto& frameStats = ctx.frameStats;
    auto& writtenRTs = ctx.writtenRTs;

    if (!ctx.transformResolver->resolveObjectVisible(obj)) return false;
    if (!ctx.full) return false;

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
        return false;
    }

    flushPendingColorBlendBatchCtx(ctx);
    endSceneEncoderCtx(ctx, EncoderBreakReason::ComposeBoundary);

    id<MTLTexture> currentSceneTarget = ctx.full;
    std::string currentSceneName = ctx.fullRtName;
    if (currentSceneName.empty()) {
        currentSceneName = (currentSceneTarget == ctx.fullSecondary) ? "_rt_FullFrameBuffer_Copy" : "_rt_FullFrameBuffer";
    }
    id<MTLTexture> currentSceneSample = sampleableSceneTextureCtx(ctx, currentSceneTarget, currentSceneName);
    if (!currentSceneSample) {
        sLog.out("[ComposeGroupFBO] owner_effect_skip id=", obj.id,
                 " reason=unsampleable_scene_source rt=", currentSceneName);
        return false;
    }

    const float objectAlpha = evalObjectAlpha(obj, timeSeconds, ctx.scriptAnimationEvents);
    const glm::vec4 objectColor4 = evalObjectColor4(obj);

    auto bindSceneTexture = [&](const std::string& name) -> id<MTLTexture> {
        if (isSceneTextureName(name)) {
            return currentSceneSample;
        }
        return resolveTextureBinding(m_rts, m_textures, assets, name, timeSeconds, std::string());
    };
    auto resolveSceneTarget = [&](id<MTLTexture> dst, const std::string& dstName) -> id<MTLTexture> {
        if (!dst || dst.sampleCount <= 1) return nil;
        if (dst == ctx.fullPrimary || dstName == "_rt_FullFrameBuffer") {
            return m_rts.getResolveTexture("_rt_FullFrameBuffer");
        }
        if (dst == ctx.fullSecondary || dstName == "_rt_FullFrameBuffer_Copy") {
            return m_rts.getResolveTexture("_rt_FullFrameBuffer_Copy");
        }
        return nil;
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
    bool drewAny = false;
    for (size_t effectPassIndex = 0; effectPassIndex < obj.effectPasses.size(); ++effectPassIndex) {
        const auto& pass = obj.effectPasses[effectPassIndex];
        if (!scenePassEffectVisible(pass)) continue;
        if (pass.type == PassType::Swap) continue;
        if (pass.shaderName.empty()) continue;

        std::array<id<MTLTexture>, 16> texSlots = {};
        std::array<std::string, 16> texNames = {};
        if (pass.source.has_value()) {
            if (isSceneTextureName(*pass.source)) {
                texSlots[0] = currentSceneSample;
                texNames[0] = currentSceneName;
            } else {
                texSlots[0] = m_rts.getTexture(*pass.source);
                texNames[0] = *pass.source;
            }
        } else {
            texSlots[0] = currentSceneSample;
            texNames[0] = currentSceneName;
        }
        if (!texSlots[0]) continue;

        for (const auto& tb : pass.textures) {
            if (tb.index < 0 || tb.index >= 16) continue;
            if (tb.index == 0) continue;
            const std::string tbName = effectiveTextureBindingName(tb, ctx.scene ? &ctx.scene->properties : nullptr);
            if (isSceneTextureName(tbName)) {
                texSlots[tb.index] = currentSceneSample;
                texNames[tb.index] = currentSceneName;
                continue;
            }
            const auto tex = bindSceneTexture(tbName);
            if (tex) texSlots[tb.index] = tex;
            texNames[tb.index] = tbName;
        }
        for (const auto& [slot, name] : pass.binds) {
            if (slot < 0 || slot >= 16) continue;
            if (isSceneTextureName(name)) {
                texSlots[slot] = currentSceneSample;
                texNames[slot] = currentSceneName;
                continue;
            }
            const auto tex = bindSceneTexture(name);
            if (tex) texSlots[slot] = tex;
            texNames[slot] = name;
        }
        applyLegacyMaskRemapCtx(ctx, pass.shaderName, texSlots, texNames);

        id<MTLTexture> dst = nil;
        std::string dstName;
        bool dstKnownEmpty = true;
        if (pass.target.has_value()) {
            dst = m_rts.getTexture(*pass.target);
            dstName = *pass.target;
            dstKnownEmpty = !writtenRTs.contains((__bridge const void*)dst);
        } else if (currentSceneTarget == ctx.fullPrimary) {
            dst = ctx.fullSecondary;
            dstName = "_rt_FullFrameBuffer_Copy";
        } else {
            dst = ctx.fullPrimary;
            dstName = "_rt_FullFrameBuffer";
        }
        if (!dst) continue;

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
        applyForceOpaqueAlphaComboCtx(pass, texNames, combos, 1.0f);

        const auto samplers = buildSamplerSlotsCtx(texNames);
        id<MTLTexture> resolveDst = resolveSceneTarget(dst, dstName);
        id<MTLTexture> motionDst = temporalMotionTargetForSceneDst(dst);
        id<MTLTexture> previousMotion =
            snapshotPassthroughOwnerMotionCtx(ctx, obj, motionDst, effectPassIndex);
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
            resolveDst,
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
                                        currentSceneSample,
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
	        drewAny = true;
	        frameStats.renderEncoders++;
        frameStats.effectEncoders++;
        ctx.encoderBoundaryStats.noteLegacyStandalone(
            StandaloneEncoderSource::Passthrough);
        writtenRTs.insert((__bridge const void*)dst);
        if (dumpPassthroughRt) {
            std::ostringstream stage;
            stage << "passthrough" << effectPassIndex << "_" << pass.shaderName;
            dumpObjectRtTextureCtx(ctx, obj, dumpPassthroughRt,
                                   dumpPassthroughRtIndex, dst, stage.str());
        }

        if (!pass.target.has_value()) {
            currentSceneTarget = dst;
            currentSceneName = dstName;
            currentSceneSample = sampleableSceneTextureCtx(ctx, currentSceneTarget, currentSceneName);
            if (!currentSceneSample) {
                sLog.out("[ComposeGroupFBO] owner_effect_stop id=", obj.id,
                         " reason=unsampleable_scene_output rt=", currentSceneName);
                return drewAny;
            }
            ctx.full = dst;
            ctx.fullRtName = dstName;
            ctx.fullKnownEmpty = false;
            invalidateFullPingPongSyncCtx(ctx);
        }
    }
    return drewAny;
}

} // namespace SceneRuntime
