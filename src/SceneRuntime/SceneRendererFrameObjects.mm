#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#include "Metal/SignpostScope.h"
#include "SceneRendererHelpers.h"
#include "TransformResolver.h"

#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace SceneRuntime {

// Frame-level image/particle scheduling and aggressive static-cache ownership.
uint64_t SceneRenderer::aggressiveStaticFrameHashCtx(
    const RenderFrameContext& ctx,
    const std::vector<const SceneObject*>& objects,
    const std::unordered_set<int>& activeNamedObjectAnimationIds) const {
    auto hashCombineBytes = [&](uint64_t& hash, const void* data, size_t len) {
        if (!data || len == 0) return;
        const uint64_t part = fnv1a64(data, len);
        hash ^= part + 0x9e3779b97f4a7c15ull + (hash << 6) + (hash >> 2);
    };
    auto hashCombineString = [&](uint64_t& hash, const std::string& value) {
        hashCombineBytes(hash, value.data(), value.size());
    };

    const auto& scene = *ctx.scene;
    uint64_t staticHash = 0xcbf29ce484222325ull;
    hashCombineBytes(staticHash, &ctx.outputSize, sizeof(ctx.outputSize));
    hashCombineBytes(staticHash, &scene.clearColor, sizeof(scene.clearColor));
    hashCombineBytes(staticHash, &scene.clearEnabled, sizeof(scene.clearEnabled));
    hashCombineBytes(staticHash, &scene.parallax.enabled, sizeof(scene.parallax.enabled));

    for (const SceneObject* objectPtr : objects) {
        const SceneObject& object = *objectPtr;
        const ResolvedTransform resolved =
            ctx.transformResolver->resolveObjectTransform(object);
        const bool isVisible =
            ctx.transformResolver->resolveObjectVisible(object) ||
            activeNamedObjectAnimationIds.contains(object.id);
        const float alpha = floatFromSetting(object.alpha).value_or(1.0f);
        const glm::vec4 color = evalObjectColor4(object);

        hashCombineBytes(staticHash, &object.id, sizeof(object.id));
        hashCombineBytes(staticHash, &object.sceneIndex, sizeof(object.sceneIndex));
        hashCombineString(staticHash, object.name);
        hashCombineBytes(staticHash, &isVisible, sizeof(isVisible));
        hashCombineBytes(staticHash, &resolved.origin, sizeof(resolved.origin));
        hashCombineBytes(staticHash, &resolved.scale, sizeof(resolved.scale));
        hashCombineBytes(staticHash, &resolved.anglesDeg, sizeof(resolved.anglesDeg));
        hashCombineBytes(staticHash, &alpha, sizeof(alpha));
        hashCombineBytes(staticHash, &color, sizeof(color));
        hashCombineBytes(staticHash, &object.size, sizeof(object.size));
        hashCombineBytes(staticHash, &object.cropOffset, sizeof(object.cropOffset));
        hashCombineBytes(staticHash, &object.fullscreen, sizeof(object.fullscreen));
        hashCombineBytes(staticHash, &object.solidLayer, sizeof(object.solidLayer));
        hashCombineBytes(staticHash, &object.autosize, sizeof(object.autosize));
        hashCombineBytes(staticHash, &object.colorBlendMode,
                         sizeof(object.colorBlendMode));
        hashCombineBytes(staticHash, &object.textLayer, sizeof(object.textLayer));
        if (object.textLayer) {
            hashCombineString(staticHash, object.text);
            hashCombineString(staticHash, object.textFont);
            hashCombineBytes(staticHash, &object.textPointSize,
                             sizeof(object.textPointSize));
            hashCombineBytes(staticHash, &object.textPadding,
                             sizeof(object.textPadding));
            hashCombineBytes(staticHash, &object.textLimitWidth,
                             sizeof(object.textLimitWidth));
            hashCombineBytes(staticHash, &object.textLimitUseEllipsis,
                             sizeof(object.textLimitUseEllipsis));
            hashCombineBytes(staticHash, &object.textBlockAlign,
                             sizeof(object.textBlockAlign));
            hashCombineBytes(staticHash, &object.textMaxWidth,
                             sizeof(object.textMaxWidth));
            hashCombineBytes(staticHash, &object.textMaxRows,
                             sizeof(object.textMaxRows));
            hashCombineString(staticHash, object.textAnchor);
            hashCombineString(staticHash, object.textHorizontalAlign);
            hashCombineString(staticHash, object.textVerticalAlign);
            hashCombineString(staticHash, object.textDepthTest);
            hashCombineBytes(staticHash, &object.textOpaqueBackground,
                             sizeof(object.textOpaqueBackground));
            hashCombineBytes(staticHash, &object.textBackgroundColor,
                             sizeof(object.textBackgroundColor));
        }

        for (const auto& pass : object.materialPasses) {
            hashCombineString(staticHash, pass.shaderName);
            hashCombineBytes(staticHash, &pass.type, sizeof(pass.type));
            hashCombineBytes(staticHash, &pass.blending, sizeof(pass.blending));
            for (const auto& binding : pass.textures) {
                hashCombineBytes(staticHash, &binding.index,
                                 sizeof(binding.index));
                hashCombineString(staticHash, binding.name);
            }
            for (const auto& [slot, name] : pass.binds) {
                hashCombineBytes(staticHash, &slot, sizeof(slot));
                hashCombineString(staticHash, name);
            }
        }
        for (const auto& pass : object.effectPasses) {
            if (!scenePassEffectVisible(pass)) continue;
            hashCombineString(staticHash, pass.shaderName);
            hashCombineBytes(staticHash, &pass.type, sizeof(pass.type));
            hashCombineBytes(staticHash, &pass.blending, sizeof(pass.blending));
            if (pass.source.has_value()) {
                hashCombineString(staticHash, *pass.source);
            }
            if (pass.target.has_value()) {
                hashCombineString(staticHash, *pass.target);
            }
        }
    }
    return staticHash;
}

void SceneRenderer::dumpFrameAfterObjectCtx(RenderFrameContext& ctx,
                                            const SceneObject& object,
                                            const char* tag) {
    if (!envFlag("SCENE_DUMP_FRAME_AFTER_OBJECTS", false)) return;
    if (const auto frame = envInt("SCENE_DUMP_FRAME_AFTER_OBJECTS_FRAME")) {
        if (*frame < 0 || ctx.frameIndex != (uint64_t)*frame) return;
    }
    if (const auto fromSceneIndex =
            envInt("SCENE_DUMP_FRAME_AFTER_OBJECTS_FROM_SCENEIDX")) {
        if (object.sceneIndex < *fromSceneIndex) return;
    }
    if (const auto objectId = envInt("SCENE_DUMP_FRAME_AFTER_OBJECTS_ID")) {
        if (object.id != *objectId) return;
    }
    flushPendingColorBlendBatchCtx(ctx);
    endSceneEncoderCtx(ctx, EncoderBreakReason::Debug);
    id<MTLTexture> texture =
        sampleableSceneTextureCtx(ctx, ctx.full, ctx.fullRtName);
    if (!texture) texture = ctx.full;
    std::ostringstream label;
    label << "frame_after_obj_" << object.sceneIndex << "_" << object.id
          << "_" << tag << "_" << object.name;
    scheduleObjectRtDump(ctx.cmd, texture, label.str());
}

void SceneRenderer::renderObjectParticlePhaseCtx(
    RenderFrameContext& ctx,
    bool composeFBOEnabled,
    const std::unordered_set<int>& activeNamedObjectAnimationIds) {
    auto& scene = *ctx.scene;
    std::unordered_set<int> handledComposeChildIds;
    std::unordered_set<int> firedComposeGroups;

    bool scriptDynamicLayersRendered = false;
    auto renderScriptDynamicLayersOnce = [&]() {
        if (scriptDynamicLayersRendered) return;
        scriptDynamicLayersRendered = true;
        renderScriptDynamicLayers(ctx);
    };
    auto renderImageObject = [&](const SceneObject& object) {
        if (object.passthrough && !object.effectPasses.empty()) {
            renderScriptDynamicLayersOnce();
        }
        if (dispatchComposeGroupForObjectCtx(
                ctx, object, composeFBOEnabled,
                handledComposeChildIds, firedComposeGroups,
                activeNamedObjectAnimationIds)) {
            return;
        }
        renderImageObjectImpl(ctx, object);
    };
    auto endSceneEncoder = [&]() {
        endSceneEncoderCtx(ctx, EncoderBreakReason::SubsystemBoundary);
    };
    auto flushPendingColorBlendBatch = [&]() {
        flushPendingColorBlendBatchCtx(ctx);
    };
    auto invalidateFullPingPongSync = [&]() {
        invalidateFullPingPongSyncCtx(ctx);
    };

    // Particles retain authored scene-index interleaving with image objects.
    auto interleavedParticleState = interleavedParticlesBegin(ctx);
    auto flushParticlesUpToSceneIndex = [&](int maxSceneIndex) {
        interleavedParticlesFlushUpTo(
            ctx, *interleavedParticleState, maxSceneIndex);
    };
    auto endParticleEncoder = [&]() {
        interleavedParticlesEnd(ctx, *interleavedParticleState);
    };

    Metal::OptionalSignpostScope signpost(
        Metal::signpostProfileEnabled(), "frame.encode.objects");
    bool usedAggressiveStaticCache = false;
    // Compose groups depend on frame-local transform evaluation. Keep the
    // aggressive whole-frame static cache disabled when compose FBO is active.
    // A cached full-frame composite has already resolved coverage at one
    // sample position; replaying it under a different MetalFX jitter offset
    // would lie to the scaler and prevent temporal AA convergence. Object-
    // local material caches remain valid because their final scene composite
    // still receives ctx.viewProj every phase.
    const bool temporalJitteredFrame =
        ctx.resolution.temporalJitterActive;
    if (temporalJitteredFrame) {
        m_aggressiveStaticCache.valid = false;
    }
    if (ctx.aggressiveOptimizationEnabled &&
        !composeFBOEnabled && scene.models.empty() &&
        !temporalJitteredFrame) {
        std::unordered_set<int> overlayIds;
        overlayIds.reserve(ctx.overlayAfterParticles.size());
        for (const SceneObject* object : ctx.overlayAfterParticles) {
            overlayIds.insert(object->id);
        }

        std::vector<const SceneObject*> staticBeforeParticles;
        std::vector<const SceneObject*> dynamicBeforeParticles;
        staticBeforeParticles.reserve(ctx.renderOrder.size());
        dynamicBeforeParticles.reserve(ctx.renderOrder.size());
        for (const SceneObject* object : ctx.renderOrder) {
            if (overlayIds.contains(object->id)) continue;
            if (preparedObjectIsDynamic(
                    scene, *object, *ctx.transformResolver)) {
                dynamicBeforeParticles.push_back(object);
            } else {
                staticBeforeParticles.push_back(object);
            }
        }

        if (!staticBeforeParticles.empty()) {
            const uint64_t staticHash = aggressiveStaticFrameHashCtx(
                ctx, staticBeforeParticles,
                activeNamedObjectAnimationIds);
            id<MTLTexture> staticTexture =
                m_rts.getTexture("_rt_AggressiveStaticComposite");
            const int staticWidth =
                staticTexture ? (int)staticTexture.width : 0;
            const int staticHeight =
                staticTexture ? (int)staticTexture.height : 0;
            const bool needsRebuild =
                !m_aggressiveStaticCache.valid ||
                m_aggressiveStaticCache.hash != staticHash ||
                m_aggressiveStaticCache.width != staticWidth ||
                m_aggressiveStaticCache.height != staticHeight;

            if (needsRebuild && staticTexture) {
                endSceneEncoder();
                ctx.full = staticTexture;
                ctx.fullRtName = "_rt_AggressiveStaticComposite";
                ctx.fullKnownEmpty = true;
                invalidateFullPingPongSync();
                ctx.writtenRTs.clear();
                for (const SceneObject* object : staticBeforeParticles) {
                    renderImageObject(*object);
                    dumpFrameAfterObjectCtx(ctx, *object, "static_rebuild");
                }
                flushPendingColorBlendBatch();
                endSceneEncoder();
                m_aggressiveStaticCache.hash = staticHash;
                m_aggressiveStaticCache.width = staticWidth;
                m_aggressiveStaticCache.height = staticHeight;
                m_aggressiveStaticCache.valid = !ctx.fullKnownEmpty;
            }

            if (!needsRebuild &&
                ctx.objectMotionGeometryOutputEnabled &&
                ctx.objectMotionGeometries != nullptr) {
                // A static-cache hit intentionally skips renderImageObjectImpl,
                // so carry forward the exact quad captured when that cache was
                // built. This keeps the P3 observation set complete without
                // recomputing renderer geometry or treating cached layers as
                // disappeared. Dynamic/hash-changed layers still render and
                // refresh their geometry normally.
                for (const SceneObject* object : staticBeforeParticles) {
                    if (!ctx.transformResolver->resolveObjectVisible(*object) &&
                        !activeNamedObjectAnimationIds.contains(object->id)) {
                        continue;
                    }
                    const bool stillTrackable =
                        (ctx.objectDepthGeometryOutputEnabled ||
                         (!object->fullscreen && !object->autosize &&
                          !(object->shape == "quad" &&
                            object->hasEffectQuadPoints))) &&
                        object->puppetController == nullptr &&
                        object->puppetFile.empty();
                    if (!stillTrackable) continue;
                    const auto cached =
                        m_objectMotionGeometryCache.find(object->id);
                    if (cached != m_objectMotionGeometryCache.end()) {
                        SceneObjectMotionGeometry geometry = cached->second;
                        geometry.coverageTopologyToken = 0;
                        geometry.coverageSourceIndex =
                            kInvalidSceneObjectMotionCoverageSourceIndex;
                        const auto coverage =
                            m_objectMotionCoverageCache.find(object->id);
                        if (coverage != m_objectMotionCoverageCache.end() &&
                            ctx.objectMotionCoverageSources != nullptr &&
                            ctx.objectMotionCoverageSources->size() <
                                static_cast<std::size_t>(
                                    std::numeric_limits<std::uint32_t>::max())) {
                            geometry.coverageTopologyToken =
                                kSceneObjectMotionFinalAlphaCoverageTopology;
                            geometry.coverageSourceIndex =
                                static_cast<std::uint32_t>(
                                    ctx.objectMotionCoverageSources->size());
                            ctx.objectMotionCoverageSources->push_back(
                                coverage->second);
                        }
                        ctx.objectMotionGeometries->push_back(geometry);
                    } else {
                        // Cache hits bypass all geometry evaluation. If the
                        // cache was built before P3b could observe this object,
                        // do not turn the missing candidate into a false
                        // "valid zero" interval.
                        ctx.invalidateObjectMotionObservation(
                            "static-cache-geometry-miss", object->id);
                    }
                }
            }

            if (staticTexture && m_aggressiveStaticCache.valid) {
                id<MTLTexture> workingFull = ctx.fullPrimary
                    ? ctx.fullPrimary
                    : m_rts.fullFramebuffer();
                if (workingFull &&
                    workingFull.width == staticTexture.width &&
                    workingFull.height == staticTexture.height) {
                    id<MTLBlitCommandEncoder> prefill =
                        [ctx.cmd blitCommandEncoder];
                    ctx.frameStats.blitEncoders++;
                    if (prefill) {
                        const MTLSize size = MTLSizeMake(
                            workingFull.width, workingFull.height, 1);
                        [prefill copyFromTexture:staticTexture
                                     sourceSlice:0
                                     sourceLevel:0
                                    sourceOrigin:MTLOriginMake(0, 0, 0)
                                      sourceSize:size
                                       toTexture:workingFull
                                destinationSlice:0
                                destinationLevel:0
                               destinationOrigin:MTLOriginMake(0, 0, 0)];
                        [prefill endEncoding];
                    }
                    ctx.full = workingFull;
                    ctx.fullRtName = "_rt_FullFrameBuffer";
                } else {
                    ctx.full = staticTexture;
                    ctx.fullRtName = "_rt_AggressiveStaticComposite";
                }
                ctx.fullKnownEmpty = false;
                invalidateFullPingPongSync();
                ctx.writtenRTs.clear();
                ctx.writtenRTs.insert((__bridge const void*)ctx.full);
                usedAggressiveStaticCache = true;
            }
        } else {
            m_aggressiveStaticCache.valid = false;
        }

        if (usedAggressiveStaticCache) {
            for (const SceneObject* object : dynamicBeforeParticles) {
                flushParticlesUpToSceneIndex(object->sceneIndex - 1);
                endParticleEncoder();
                renderImageObject(*object);
                dumpFrameAfterObjectCtx(ctx, *object, "dynamic");
            }
        } else {
            for (const SceneObject* object : ctx.renderOrder) {
                flushParticlesUpToSceneIndex(object->sceneIndex - 1);
                endParticleEncoder();
                renderImageObject(*object);
                dumpFrameAfterObjectCtx(ctx, *object, "ordered");
            }
        }
        flushPendingColorBlendBatch();
    } else {
        for (const SceneObject* object : ctx.renderOrder) {
            flushParticlesUpToSceneIndex(object->sceneIndex - 1);
            endParticleEncoder();
            renderImageObject(*object);
            dumpFrameAfterObjectCtx(ctx, *object, "ordered");
        }
        flushPendingColorBlendBatch();
    }

    flushParticlesUpToSceneIndex(std::numeric_limits<int>::max());
    endParticleEncoder();
    renderScriptDynamicLayersOnce();
    endSceneEncoderCtx(ctx, EncoderBreakReason::ScopeComplete);
    dumpFrameStageCtx(ctx, "after_objects");
}

} // namespace SceneRuntime
