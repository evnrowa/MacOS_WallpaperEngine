// SceneRendererPassthroughObjectSpace.mm - passthrough object-space routing extracted from SceneRendererImageObject.mm.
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

struct ScopedTransientRenderTargetPair {
    Metal::RenderTargetPool* pool = nullptr;
    std::string first;
    std::string second;
    bool active = false;

    ~ScopedTransientRenderTargetPair() {
        if (!active || !pool) return;
        pool->releaseTransientTexture(first);
        pool->releaseTransientTexture(second);
    }
};

std::optional<size_t> findDeferredPassthroughFinalEffectIndex(
    const SceneObject& obj,
    bool passthroughVisible,
    bool layerCompositeSource) {
    if (!passthroughVisible || layerCompositeSource) return std::nullopt;
    for (size_t i = obj.effectPasses.size(); i > 0; --i) {
        const ScenePass& candidate = obj.effectPasses[i - 1];
        if (!scenePassEffectVisible(candidate)) continue;
        if (candidate.type == PassType::Swap) continue;
        const bool maskLike =
            candidate.shaderName.find("opacity") != std::string::npos ||
            candidate.shaderName.find("clipping_mask") != std::string::npos;
        if (candidate.type == PassType::Material &&
            !candidate.source.has_value() &&
            !candidate.target.has_value() &&
            maskLike) {
            return i - 1;
        }
        break;
    }
    return std::nullopt;
}

} // namespace

void SceneRenderer::clearPassthroughObjectBaseCtx(
    RenderFrameContext& ctx,
    id<MTLTexture> texture,
    MTLClearColor clearColor,
    NSString* label) {
    endSceneEncoderCtx(ctx, EncoderBreakReason::ComposeBoundary);
    MTLRenderPassDescriptor* rpClr = [MTLRenderPassDescriptor renderPassDescriptor];
    rpClr.colorAttachments[0].texture = texture;
    rpClr.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpClr.colorAttachments[0].storeAction = MTLStoreActionStore;
    rpClr.colorAttachments[0].clearColor = clearColor;
    if (id<MTLRenderCommandEncoder> clrEnc =
            [ctx.cmd renderCommandEncoderWithDescriptor:rpClr]) {
        clrEnc.label = label;
        ctx.encoderBoundaryStats.noteStandaloneOpen(
            StandaloneEncoderSource::Compose);
        [clrEnc endEncoding];
        ctx.encoderBoundaryStats.noteStandaloneClose(
            StandaloneEncoderSource::Compose);
    }
}

bool SceneRenderer::tryRenderPassthroughObjectLocalEffectsCtx(
    RenderFrameContext& ctx, const SceneObject& obj, bool dumpObjectRt, int& dumpObjectRtIndex) {
    auto& scene = *ctx.scene;
    auto& full = ctx.full;
    auto& fullKnownEmpty = ctx.fullKnownEmpty;
    auto& writtenRTs = ctx.writtenRTs;
    auto& fullRtName = ctx.fullRtName;
    auto& fullPrimary = ctx.fullPrimary;
    auto& fullSecondary = ctx.fullSecondary;
    const auto& evaluatedScene = *ctx.evaluatedScene;
    const bool passthroughVisible = ctx.transformResolver->resolveObjectVisible(obj);
    const bool layerCompositeSource = m_layerCompositeSourceIds.count(obj.id) != 0;
    // OBJECT-SPACE passthrough effects:
    // WallpaperEngine renders local composelayer effects into a positioned
    // object-sized RT, then composites that RT back at the layer transform.
    // Running these passes full-screen maps their UVs to the drawable
    // instead of the object quad: rounded component masks cover the whole
    // scene, lost_cat clouds get mis-scaled, and over_seas' Defilement
    // scroll wraps a scene-wide strip into the sky. Prime the object RT
    // from the scene rect, run the normal pass loop over that RT, then
    // flush it back to the scene. Fullscreen passthrough layers keep the
    // legacy full-scene path below.
    static const bool kCloudObjSpace = []() {
        const char* s = ::getenv("SCENE_CLOUD_OBJECT_SPACE");
        return !(s && s[0] == '0' && s[1] == '\0');  // default ON
    }();
    static const bool kScrollObjSpace = []() {
        const char* s = ::getenv("SCENE_SCROLL_OBJECT_SPACE");
        return !(s && s[0] == '0' && s[1] == '\0');  // default ON
    }();
    static const float kCloudObjScale = []() {
        const char* s = ::getenv("SCENE_CLOUD_OBJECT_SPACE_SCALE");
        const float v = s ? (float)std::atof(s) : 0.5f;  // default 0.5x RT
        return (v >= 0.1f && v <= 1.0f) ? v : 0.5f;
    }();
    bool hasProceduralNoise = false;
    bool hasScroll = false;
    bool hasSimpleAudioBars = false;
    for (const auto& p : obj.effectPasses) {
        if (!scenePassEffectVisible(p)) continue;
        if (p.shaderName.find("procedural_noise") != std::string::npos) { hasProceduralNoise = true; break; }
    }
    for (const auto& p : obj.effectPasses) {
        if (!scenePassEffectVisible(p)) continue;
        if (isMotionEffectShaderName(p.shaderName, "effects/scroll")) { hasScroll = true; break; }
    }
    for (const auto& p : obj.effectPasses) {
        if (!scenePassEffectVisible(p)) continue;
        if (p.shaderName.find("Simple_Audio_Bars") != std::string::npos) {
            hasSimpleAudioBars = true;
            break;
        }
    }
    // Does this compose layer composite child objects over its base?  If so the base
    // MUST be the primed scene (children blend over the background, e.g. m3's matrix);
    // only childless self-contained panels (xy clock backplate) get a solid base.
    bool hasComposeChildren = false;
    for (const auto& child : scene.objects) {
        if (child.composeLayerOwner < 0 ||
            child.composeLayerOwner >= (int)scene.objects.size()) continue;
        if (scene.objects[child.composeLayerOwner].id == obj.id) { hasComposeChildren = true; break; }
    }
    bool hasVisiblePassthroughEffects = false;
    bool onlyMaskLikePassthroughEffects = true;
    bool passthroughEffectsUseLayerCompositeDependency = false;
    for (const auto& p : obj.effectPasses) {
        if (!scenePassEffectVisible(p)) continue;
        if (p.type == PassType::Swap) continue;
        hasVisiblePassthroughEffects = true;
        passthroughEffectsUseLayerCompositeDependency =
            passthroughEffectsUseLayerCompositeDependency ||
            passUsesImageLayerCompositeDependency(p);
        const bool maskLike =
            p.shaderName.find("clipping_mask") != std::string::npos ||
            p.shaderName.find("opacity") != std::string::npos;
        if (!maskLike) {
            onlyMaskLikePassthroughEffects = false;
            break;
        }
    }
    if (!hasComposeChildren && hasVisiblePassthroughEffects &&
        onlyMaskLikePassthroughEffects &&
        !passthroughEffectsUseLayerCompositeDependency &&
        !hasProceduralNoise && !hasScroll && !hasSimpleAudioBars) {
        return true;
    }
    const EvaluatedLayerNode* passthroughNode = evaluatedScene.findNode(obj.id);
    bool hasLocalPassthroughFootprint = false;
    if (passthroughNode &&
        passthroughNode->geometry.objSize.x > 0.0f &&
        passthroughNode->geometry.objSize.y > 0.0f) {
        const auto& g = passthroughNode->geometry;
        const glm::vec2 baseSize = g.restoreAutosizeCanvas ? g.logicalSize : g.objSize;
        const glm::vec2 scaled(baseSize.x * passthroughNode->transform.worldScale.x,
                               baseSize.y * passthroughNode->transform.worldScale.y);
        const glm::vec2 objSize(std::abs(scaled.x), std::abs(scaled.y));
        const bool coversScene =
            objSize.x >= ctx.orthoSafe.x * 0.98f &&
            objSize.y >= ctx.orthoSafe.y * 0.98f;
        hasLocalPassthroughFootprint = !obj.fullscreen && !coversScene;
    }
    const bool useObjectSpacePassthrough =
        hasLocalPassthroughFootprint ||
        (kCloudObjSpace && hasProceduralNoise) ||
        (kScrollObjSpace && hasScroll);
    const EvaluatedLayerNode* genNode =
        useObjectSpacePassthrough ? passthroughNode : nullptr;
    if (genNode && full && (passthroughVisible || layerCompositeSource) &&
        genNode->geometry.objSize.x > 0.0f && genNode->geometry.objSize.y > 0.0f) {
        const auto& g = genNode->geometry;
        const glm::vec2 baseSize = g.restoreAutosizeCanvas ? g.logicalSize : g.objSize;
        const glm::vec2 scaled(baseSize.x * genNode->transform.worldScale.x,
                               baseSize.y * genNode->transform.worldScale.y);
        const glm::vec2 objSize(std::abs(scaled.x), std::abs(scaled.y));
        // Inside a compose group the scene FB is the compose RT, whose
        // origin sits at composeTopLeft in scene coordinates.
        glm::vec2 authoredOrigin = g.authoredOriginScreen;
        if (ctx.activeComposeLayer.has_value()) {
            authoredOrigin = ctx.activeComposeLayer->scenePointToComposeLocal(
                authoredOrigin);
        }
        const glm::vec2 objTL = authoredOrigin - objSize * 0.5f;
        const float objRtScale = forceMetalFXEffectRtScale(ctx.resolution)
            ? 1.0f
            : (hasScroll ? 1.0f : (hasProceduralNoise ? kCloudObjScale : 1.0f));
        const bool worldRtSize = envFlag("SCENE_PASSTHROUGH_WORLD_RT_SIZE", false);
        const glm::vec2 rtFootprint = worldRtSize ? objSize : baseSize;
        const int rtW = std::clamp((int)std::lround((double)rtFootprint.x * (double)objRtScale), 1, 8192);
        const int rtH = std::clamp((int)std::lround((double)rtFootprint.y * (double)objRtScale), 1, 8192);
        const PixelExtent physicalRt =
            forceScaledEffectExtent(ctx.resolution, rtW, rtH);
        const int logicalRtW = (layerCompositeSource && objRtScale < 0.999f)
            ? std::max(1, (int)std::lround(objSize.x))
            : rtW;
        const int logicalRtH = (layerCompositeSource && objRtScale < 0.999f)
            ? std::max(1, (int)std::lround(objSize.y))
            : rtH;
        const auto* layerSourceRtNames =
            layerCompositeSource ? &getImageLayerRtNames(obj.id) : nullptr;
        const std::string objAName = layerSourceRtNames
            ? layerSourceRtNames->pingA
            : "_rt_PassthroughObjA_" + std::to_string(obj.id);
        const std::string objBName = layerSourceRtNames
            ? layerSourceRtNames->pingB
            : "_rt_PassthroughObjB_" + std::to_string(obj.id);
        if (layerSourceRtNames) {
            scene.rts.create(objAName);
            scene.rts.create(objBName);
        }
        const RenderTargetExtent objRtExtent{
            .physical = physicalRt,
            .logical = {logicalRtW, logicalRtH},
            .domain = (physicalRt.width < logicalRtW ||
                       physicalRt.height < logicalRtH)
                ? RenderResolutionDomain::ObjectInternal
                : RenderResolutionDomain::AuthoredExact,
            .uniformSemantic = ResolutionUniformSemantic::AuthoredLogical,
            .resolutionEpoch = ctx.resolution.epoch,
        };
        m_rts.configureExtent(objAName, objRtExtent);
        m_rts.configureExtent(objBName, objRtExtent);
        const bool scopeBoundTransient = layerSourceRtNames == nullptr;
        id<MTLTexture> objA = scopeBoundTransient
            ? m_rts.getTransientTexture(objAName)
            : m_rts.getTexture(objAName);
        id<MTLTexture> objB = scopeBoundTransient
            ? m_rts.getTransientTexture(objBName)
            : m_rts.getTexture(objBName);
        ScopedTransientRenderTargetPair transientPair{
            &m_rts, objAName, objBName, scopeBoundTransient};
        id<MTLTexture> objectSceneSource =
            sampleableSceneTextureCtx(ctx, full, fullRtName);
        if (objA && objB && objectSceneSource) {
            id<MTLTexture> savedFull = full;
            id<MTLTexture> savedPrimary = fullPrimary;
            id<MTLTexture> savedSecondary = fullSecondary;
            const std::string savedName = fullRtName;
            const float objRotRadZ = sceneAngleRadians(genNode->transform.worldAnglesDeg.z);
            // Prime object RT from the scene FB at the object's screen rect so
            // procedural_noise's g_Texture0 (=framebuffer) blends over the sky.
            std::optional<glm::vec4> sourceUvRect;
            if (hasScroll) {
                const float orthoH = std::max(ctx.orthoSafe.y, 1.0f);
                // The scene FBO can be wider than the final output on
                // non-16:9 viewports.  WE's scroll pass samples the visible
                // frame, so keep scroll sources out of the cropped side
                // gutters while preserving the composelayer's authored
                // vertical slice.
                sourceUvRect = glm::vec4(
                    ctx.viewportVisibleUvRect.x,
                    objTL.y / orthoH,
                    ctx.viewportVisibleUvRect.z,
                    (objTL.y + objSize.y) / orthoH);
            }
            // Self-contained UI panel compose layers (e.g. xy's media/clock backplate:
            // rounded_mask + blurprecise, local footprint) are FROSTED GLASS. They must
            // prime RGB from the scene FB so blur/tint samples the real background, and they
            // must keep scene alpha so the blur chain still has coverage. The authored
            // rounded_mask/ui_editor_properties_opacity then controls the final panel alpha.
            // Clearing alpha here made xy's backplate fully transparent.
            const bool selfContainedFrostedBase =
                !hasProceduralNoise && !hasScroll && !hasComposeChildren;
            const bool selfContainedComposeBase =
                selfContainedFrostedBase && envFlag("SCENE_COMPOSE_SOLID_BASE", false);
            const bool selfContainedGeneratorBase =
                hasSimpleAudioBars && !hasComposeChildren;
            if (selfContainedComposeBase) {
                clearPassthroughObjectBaseCtx(
                    ctx, objA, MTLClearColorMake(1.0, 1.0, 1.0, 1.0), @"composeSolidBaseClear");
            } else if (selfContainedGeneratorBase) {
                clearPassthroughObjectBaseCtx(
                    ctx, objA, MTLClearColorMake(0.0, 0.0, 0.0, 0.0), @"composeGeneratorTransparentBaseClear");
            } else {
                primeComposeLayerFromSceneCtx(ctx, objectSceneSource, objA, objTL, objSize, sourceUvRect,
                                              false /* zeroAlpha */);
            }
            // Run the (unmodified) effect loop onto the object RT pair.
            full = objA;
            fullPrimary = objA;
            fullSecondary = objB;
            fullRtName = objAName;
            fullKnownEmpty = false;
            const auto deferredFinalSceneEffectIndex = findDeferredPassthroughFinalEffectIndex(
                obj, passthroughVisible, layerCompositeSource);
            const bool deferTerminalMaskReconstruction =
                !deferredFinalSceneEffectIndex.has_value() &&
                passthroughVisible &&
                !layerCompositeSource &&
                envFlag("SCENE_EFFECT_MASK_BOUNDARY_FUSE_FLUSH", true);
            const auto deferredMaskComposite = renderPassthroughSceneEffectsCtx(
                ctx, obj, deferredFinalSceneEffectIndex,
                deferTerminalMaskReconstruction);
            id<MTLTexture> objResult = full;
            const std::string objResultName = fullRtName;
            // Composite the finished object RT back at the object transform.
            full = savedFull;
            fullPrimary = savedPrimary;
            fullSecondary = savedSecondary;
            if (layerCompositeSource && !passthroughVisible) {
                if (dumpObjectRt) {
                    dumpObjectRtTextureCtx(ctx, obj, dumpObjectRt, dumpObjectRtIndex,
                                           objResult, "passthrough_layer_source");
                }
                if (envFlag("SCENE_LAYER_COMPOSITE_SOURCE_TRACE", false)) {
                    sLog.out("[LayerCompositeSource] obj=", obj.id,
                             " name=", obj.name,
                             " rt=", objAName,
                             " size=", (int)objResult.width, "x", (int)objResult.height);
                }
                writtenRTs.insert((__bridge const void*)objResult);
                fullRtName = savedName;
                return true;
            }
            bool flushedWithDeferredFinal = false;
            if (deferredFinalSceneEffectIndex.has_value() &&
                *deferredFinalSceneEffectIndex < obj.effectPasses.size()) {
                flushedWithDeferredFinal =
                    flushPassthroughObjectDeferredFinalCtx(
                        ctx, obj, obj.effectPasses[*deferredFinalSceneEffectIndex],
                        objResult, objResultName, objTL, objSize, objRotRadZ);
            }
            if (!flushedWithDeferredFinal) {
                const bool flushedWithMaskComposite =
                    deferredMaskComposite.has_value() &&
                    flushMaskedEffectCompositeToSceneCtx(
                        ctx, *deferredMaskComposite, objTL, objSize,
                        objRotRadZ, glm::vec2(1.0f, 1.0f));
                if (!flushedWithMaskComposite) {
                    flushComposeLayerToSceneCtx(
                        ctx, objResult, objTL, objSize, objRotRadZ,
                        glm::vec2(1.0f, 1.0f), true /* alphaBlend */);
                }
            }
            fullRtName = savedName;
            fullKnownEmpty = false;
            return true;
        }
    }
    return false;
}

void SceneRenderer::renderPassthroughObjectSpaceEffectsCtx(
    RenderFrameContext& ctx, const SceneObject& obj,
    bool dumpObjectRt, int& dumpObjectRtIndex) {
    if (tryRenderPassthroughObjectLocalEffectsCtx(
            ctx, obj, dumpObjectRt, dumpObjectRtIndex)) {
        return;
    }

    auto& full = ctx.full;
    auto& fullKnownEmpty = ctx.fullKnownEmpty;
    auto& fullRtName = ctx.fullRtName;
    auto& fullPrimary = ctx.fullPrimary;
    auto& fullSecondary = ctx.fullSecondary;
    // OPT (env SCENE_GENERATOR_EFFECT_SCALE=<0.1..1.0>, default 1.0=off):
    // a passthrough generator effect (e.g. clouds' procedural_noise) runs
    // ALU-heavy full-screen passes that read+write the scene FB and
    // dominate fill cost.  Render the whole chain at reduced resolution by
    // downsampling the scene FB into a low-res ping-pong pair, running the
    // (unmodified) pass loop there, then upsampling back — reusing the
    // battle-tested compose prime/flush scaled-copy primitives.  Softens
    // the background *behind* the effect (low-freq → usually invisible);
    // off by default so normal rendering is byte-identical.
    static const float kGenEffectScale = []() {
        const char* s = ::getenv("SCENE_GENERATOR_EFFECT_SCALE");
        const float v = s ? (float)std::atof(s) : 1.0f;
        return (v >= 0.1f && v <= 1.0f) ? v : 1.0f;
    }();
    bool genEligible = false;
    if (kGenEffectScale < 0.999f && full && ctx.transformResolver->resolveObjectVisible(obj)) {
        for (const auto& p : obj.effectPasses) {
            if (!scenePassEffectVisible(p)) continue;
            if (p.shaderName.find("procedural_noise") != std::string::npos) { genEligible = true; break; }
        }
    }
    if (!genEligible) {
        renderPassthroughSceneEffectsCtx(ctx, obj);
        return;
    }
    // --- low-res wrap ---
    id<MTLTexture> savedFull = full;
    id<MTLTexture> savedPrimary = fullPrimary;
    id<MTLTexture> savedSecondary = fullSecondary;
    const std::string savedName = fullRtName;
    const glm::vec2 footprint = ctx.orthoSafe;
    const int loW = std::max(1, (int)std::lround((double)savedFull.width * (double)kGenEffectScale));
    const int loH = std::max(1, (int)std::lround((double)savedFull.height * (double)kGenEffectScale));
    const std::string loAName = "_rt_GenEffectLoA_" + std::to_string(obj.id);
    const std::string loBName = "_rt_GenEffectLoB_" + std::to_string(obj.id);
    m_rts.setFixedSize(loAName, loW, loH);
    m_rts.setFixedSize(loBName, loW, loH);
    id<MTLTexture> loA = m_rts.getTexture(loAName);
    id<MTLTexture> loB = m_rts.getTexture(loBName);
    if (!loA || !loB) {
        renderPassthroughSceneEffectsCtx(ctx, obj);
        return;
    }
    id<MTLTexture> generatorSceneSource =
        sampleableSceneTextureCtx(ctx, savedFull, savedName);
    if (!generatorSceneSource) {
        renderPassthroughSceneEffectsCtx(ctx, obj);
        return;
    }
    // Downsample current scene FB -> loA (scaled copy).
    primeComposeLayerFromSceneCtx(ctx, generatorSceneSource, loA,
                                  glm::vec2(0.0f, 0.0f), footprint);
    // Redirect the (unmodified) passthrough loop onto the low-res pair.
    full = loA;
    fullPrimary = loA;
    fullSecondary = loB;
    fullRtName = loAName;
    fullKnownEmpty = false;
    renderPassthroughSceneEffectsCtx(ctx, obj);
    id<MTLTexture> loResult = full;
    // Restore the real full FB as the flush destination, upsample back.
    full = savedFull;
    fullPrimary = savedPrimary;
    fullSecondary = savedSecondary;
    flushComposeLayerToSceneCtx(ctx, loResult, glm::vec2(0.0f, 0.0f), footprint, 0.0f, glm::vec2(1.0f, 1.0f));
    fullRtName = savedName;
    fullKnownEmpty = false;
    return;
}

} // namespace SceneRuntime
