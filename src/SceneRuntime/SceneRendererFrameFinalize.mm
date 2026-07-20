#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#include "Assets/TextureLoader.h"
#include "Metal/RenderTargetPool.h"
#include "SceneRendererHelpers.h"
#include "ViewportPlacement.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <sstream>

namespace SceneRuntime {

void SceneRenderer::dumpFrameStageCtx(RenderFrameContext& ctx,
                                      const std::string& stage) {
    if (!envFlag("SCENE_DUMP_FRAME_STAGES", false)) return;
    if (const auto frame = envInt("SCENE_DUMP_FRAME_STAGES_FRAME")) {
        if (*frame < 0 || ctx.frameIndex != (uint64_t)*frame) return;
    }
    endSceneEncoderCtx(ctx, EncoderBreakReason::Debug);
    id<MTLTexture> texture =
        sampleableSceneTextureCtx(ctx, ctx.full, ctx.fullRtName);
    if (!texture) texture = ctx.full;
    scheduleObjectRtDump(ctx.cmd, texture, "frame_stage_" + stage);
}

static constexpr std::array<const char*, EncoderBoundaryStats::kKindCount>
    kTrackedEncoderKindNames = {"scene", "material", "effect"};

static constexpr std::array<const char*, EncoderBoundaryStats::kReasonCount>
    kEncoderBreakReasonNames = {
        "scope_complete",
        "color_attachment",
        "depth_attachment",
        "mrt_attachments",
        "object_local_passes",
        "color_blend_batch",
        "color_blend_fetch",
        "compose_boundary",
        "motion_boundary",
        "mask_boundary",
        "reflection_snapshot",
        "scissor_preserve",
        "read_after_write",
        "subsystem_boundary",
        "probe",
        "debug",
        "unknown",
    };

static constexpr std::array<const char*, EncoderBoundaryStats::kFetchRejectCount>
    kFramebufferFetchRejectNames = {
        "current_attachment",
        "source_binding",
        "explicit_target",
        "distortion",
        "mask_boundary",
        "shape_direct",
        "motion_output",
        "blend_mode",
        "shader_ineligible",
    };

static constexpr std::array<
    const char*, EncoderBoundaryStats::kPassthroughSceneFetchRejectCount>
    kPassthroughSceneFetchRejectNames = {
        "deferred_or_reconstruct",
        "pass_shape",
        "pass_contract",
        "compose",
        "attachment",
        "empty_scene",
        "multisample",
        "depth",
        "motion",
        "active_draw_state",
        "scene_lights",
        "gpu_profile",
        "write_mask",
        "shader_ineligible",
        "sampler_default",
        "pipeline",
        "draw",
    };

static constexpr std::array<const char*, EncoderBoundaryStats::kStandaloneSourceCount>
    kStandaloneEncoderSourceNames = {
        "reflection",
        "compose",
        "motion",
        "puppet",
        "mask",
        "text",
        "effect_scissor",
        "passthrough",
        "color_blend",
        "deferred_final",
        "model",
        "shadow",
        "dynamic_layer",
        "particle",
        "bloom",
        "present",
        "clear",
        "debug",
        "fallback",
        "other",
    };

static void logEncoderBoundaryStats(const EncoderBoundaryStats& stats,
                                    int legacyRenderEncoders,
                                    uint64_t rendererInstanceId,
                                    uint64_t frameIndex) {
    if (!stats.enabled) return;

    uint32_t totalOpened = 0;
    uint32_t totalClosed = 0;
    uint32_t totalActive = 0;
    uint32_t totalCloseUnderflows = 0;
    bool trackedCursorBalanced = true;
    bool trackedReasonsBalanced = true;
    bool trackedSingleCursorBalanced = true;
    for (size_t kind = 0; kind < EncoderBoundaryStats::kKindCount; ++kind) {
        totalOpened += stats.opened[kind];
        totalClosed += stats.closed[kind];
        totalActive += stats.activeDepth[kind];
        totalCloseUnderflows += stats.closeUnderflows[kind];
        trackedCursorBalanced =
            trackedCursorBalanced && stats.opened[kind] == stats.closed[kind];
        trackedSingleCursorBalanced =
            trackedSingleCursorBalanced && stats.maxActiveDepth[kind] <= 1;
        uint32_t reasonTotal = 0;
        for (size_t reason = 0;
             reason < EncoderBoundaryStats::kReasonCount;
             ++reason) {
            reasonTotal += stats.breaks[kind][reason];
        }
        trackedReasonsBalanced =
            trackedReasonsBalanced && reasonTotal == stats.closed[kind];
    }
    const bool trackedCountBalanced =
        trackedCursorBalanced && trackedReasonsBalanced;
    const bool trackedLifecycleBalanced =
        trackedCountBalanced && totalActive == 0 && stats.activeTracked == 0 &&
        totalCloseUnderflows == 0 && trackedSingleCursorBalanced &&
        stats.maxActiveTracked <= 1;

    uint32_t standaloneOpened = 0;
    uint32_t standaloneClosed = 0;
    uint32_t standaloneActive = 0;
    uint32_t standaloneCloseUnderflows = 0;
    bool standaloneCursorBalanced = true;
    bool standaloneSingleCursorBalanced = true;
    for (size_t source = 0;
         source < EncoderBoundaryStats::kStandaloneSourceCount;
         ++source) {
        standaloneOpened += stats.standaloneOpenedBySource[source];
        standaloneClosed += stats.standaloneClosedBySource[source];
        standaloneActive += stats.standaloneActiveDepth[source];
        standaloneCloseUnderflows +=
            stats.standaloneCloseUnderflows[source];
        standaloneCursorBalanced =
            standaloneCursorBalanced &&
            stats.standaloneOpenedBySource[source] ==
                stats.standaloneClosedBySource[source];
        standaloneSingleCursorBalanced =
            standaloneSingleCursorBalanced &&
            stats.standaloneMaxActiveDepth[source] <= 1;
    }
    const bool standaloneLifecycleBalanced =
        standaloneCursorBalanced && standaloneActive == 0 &&
        standaloneCloseUnderflows == 0 && standaloneSingleCursorBalanced;
    const uint32_t factoryOpened = totalOpened + standaloneOpened;
    const uint32_t factoryClosed = totalClosed + standaloneClosed;
    const bool lifecycleBalanced =
        trackedLifecycleBalanced && standaloneLifecycleBalanced &&
        factoryOpened == factoryClosed && stats.activeRenderFactory == 0 &&
        stats.maxActiveRenderFactory <= 1;
    // Keep this signed: a negative value is useful evidence that the legacy
    // call-site counter trails the actual encoder cursor accounting.
    // The legacy counters are deliberately coarse and are not a closure
    // invariant; opened/closed and the per-reason totals below are.
    const int legacyDelta = legacyRenderEncoders - (int)totalOpened;
    uint32_t legacyStandaloneTotal = 0;
    for (uint32_t count : stats.legacyStandaloneBySource) {
        legacyStandaloneTotal += count;
    }
    const int legacyAccountingDelta =
        legacyRenderEncoders - (int)totalOpened -
        (int)legacyStandaloneTotal;
    sLog.out("[EncoderBreaks] renderer=", rendererInstanceId,
             " frame=", frameIndex,
             " legacyRender=", legacyRenderEncoders,
             " trackedOpened=", totalOpened,
             " trackedClosed=", totalClosed,
             " standaloneOpened=", standaloneOpened,
             " standaloneClosed=", standaloneClosed,
             " factoryOpened=", factoryOpened,
             " factoryClosed=", factoryClosed,
             " legacyStandalone=", legacyStandaloneTotal,
             " legacyDelta=", legacyDelta,
             " legacyAccountingDelta=", legacyAccountingDelta,
             " balanced=", lifecycleBalanced ? 1 : 0,
             " trackedBalanced=", trackedLifecycleBalanced ? 1 : 0,
             " standaloneBalanced=", standaloneLifecycleBalanced ? 1 : 0,
             " trackedCountBalanced=", trackedCountBalanced ? 1 : 0,
             " active=", totalActive,
             " activeTracked=", stats.activeTracked,
             " maxActiveTracked=", stats.maxActiveTracked,
             " activeStandalone=", standaloneActive,
             " activeFactory=", stats.activeRenderFactory,
             " maxActiveFactory=", stats.maxActiveRenderFactory,
             " closeUnderflow=", totalCloseUnderflows,
             " standaloneCloseUnderflow=", standaloneCloseUnderflows,
             " singleCursorBalanced=", trackedSingleCursorBalanced ? 1 : 0,
             " cursorBalanced=", trackedCursorBalanced ? 1 : 0,
             " reasonsBalanced=", trackedReasonsBalanced ? 1 : 0);

    for (size_t kind = 0; kind < EncoderBoundaryStats::kKindCount; ++kind) {
        std::ostringstream line;
        line << "[EncoderBreaks] renderer=" << rendererInstanceId
             << " frame=" << frameIndex
             << " kind=" << kTrackedEncoderKindNames[kind]
             << " opened=" << stats.opened[kind]
             << " closed=" << stats.closed[kind]
             << " active=" << stats.activeDepth[kind]
             << " maxActive=" << stats.maxActiveDepth[kind]
             << " closeUnderflow=" << stats.closeUnderflows[kind];
        for (size_t reason = 0; reason < EncoderBoundaryStats::kReasonCount; ++reason) {
            line << ' ' << kEncoderBreakReasonNames[reason]
                 << '=' << stats.breaks[kind][reason];
        }
        sLog.out(line.str());
    }

    std::ostringstream standaloneLine;
    standaloneLine << "[EncoderBreaks] renderer=" << rendererInstanceId
                   << " frame=" << frameIndex
                   << " legacy_standalone_sources total="
                   << legacyStandaloneTotal;
    for (size_t source = 0;
         source < EncoderBoundaryStats::kStandaloneSourceCount;
         ++source) {
        standaloneLine << ' ' << kStandaloneEncoderSourceNames[source]
                       << '=' << stats.legacyStandaloneBySource[source];
    }
    sLog.out(standaloneLine.str());

    std::ostringstream factoryStandaloneLine;
    factoryStandaloneLine << "[EncoderBreaks] renderer=" << rendererInstanceId
                          << " frame=" << frameIndex
                          << " factory_standalone_sources opened="
                          << standaloneOpened
                          << " closed=" << standaloneClosed
                          << " active=" << standaloneActive
                          << " format=open/close/active/max/underflow"
                          << " balanced="
                          << (standaloneLifecycleBalanced ? 1 : 0);
    for (size_t source = 0;
         source < EncoderBoundaryStats::kStandaloneSourceCount;
         ++source) {
        factoryStandaloneLine
            << ' ' << kStandaloneEncoderSourceNames[source]
            << '=' << stats.standaloneOpenedBySource[source]
            << '/' << stats.standaloneClosedBySource[source]
            << '/' << stats.standaloneActiveDepth[source]
            << '/' << stats.standaloneMaxActiveDepth[source]
            << '/' << stats.standaloneCloseUnderflows[source];
    }
    sLog.out(factoryStandaloneLine.str());

    std::ostringstream fetchLine;
    uint32_t fetchRejectTotal = 0;
    for (size_t reason = 0;
         reason < EncoderBoundaryStats::kFetchRejectCount;
         ++reason) {
        fetchRejectTotal += stats.framebufferFetchRejects[reason];
    }
    const bool fetchBalanced =
        stats.framebufferFetchOpportunities ==
        stats.framebufferFetchApplied + fetchRejectTotal;
    fetchLine << "[EncoderBreaks] renderer=" << rendererInstanceId
              << " frame=" << frameIndex
              << " framebuffer_fetch opportunities="
              << stats.framebufferFetchOpportunities
              << " applied=" << stats.framebufferFetchApplied
              << " balanced=" << (fetchBalanced ? 1 : 0);
    for (size_t reason = 0;
         reason < EncoderBoundaryStats::kFetchRejectCount;
         ++reason) {
        fetchLine << ' ' << kFramebufferFetchRejectNames[reason]
                  << '=' << stats.framebufferFetchRejects[reason];
    }
    sLog.out(fetchLine.str());

    std::ostringstream passthroughFetchLine;
    uint32_t passthroughFetchRejectTotal = 0;
    for (size_t reason = 0;
         reason < EncoderBoundaryStats::kPassthroughSceneFetchRejectCount;
         ++reason) {
        passthroughFetchRejectTotal +=
            stats.passthroughSceneFetchRejects[reason];
    }
    const bool passthroughFetchBalanced =
        stats.passthroughSceneFetchAttempts ==
        stats.passthroughSceneFetchApplied + passthroughFetchRejectTotal;
    passthroughFetchLine
        << "[EncoderBreaks] renderer=" << rendererInstanceId
        << " frame=" << frameIndex
        << " passthrough_scene_fetch attempts="
        << stats.passthroughSceneFetchAttempts
        << " applied=" << stats.passthroughSceneFetchApplied
        << " rejected=" << passthroughFetchRejectTotal
        << " balanced=" << (passthroughFetchBalanced ? 1 : 0);
    for (size_t reason = 0;
         reason < EncoderBoundaryStats::kPassthroughSceneFetchRejectCount;
         ++reason) {
        passthroughFetchLine
            << ' ' << kPassthroughSceneFetchRejectNames[reason]
            << '=' << stats.passthroughSceneFetchRejects[reason];
    }
    sLog.out(passthroughFetchLine.str());
}

static vector_float2 vectorFloat2(glm::vec2 v) {
    return vector_float2{v.x, v.y};
}

void SceneRenderer::ensureFrameHasContentCtx(RenderFrameContext& ctx) {
    SceneRuntime& scene = *ctx.scene;
    id<MTLCommandBuffer> cmd = ctx.cmd;
    const float timeSeconds = ctx.timeSeconds;

    // If nothing rendered into `ctx.full`, explicitly draw a fullscreen debug sample once.
    if (ctx.fullKnownEmpty) {
        std::array<id<MTLTexture>, 16> texSlots = {m_textures.debugTexture(), nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
        const FragmentUniforms u{timeSeconds, vector_float2{(float)ctx.full.width, (float)ctx.full.height}, sceneMaskFlipYDefaultOn(),
                     vector_float2{1.0f, 1.0f}, vector_float2{0.0f, 0.0f}};
        const std::optional<MTLClearColor> sceneClear = scene.clearEnabled
            ? std::optional<MTLClearColor>(MTLClearColorMake(scene.clearColor.x, scene.clearColor.y, scene.clearColor.z, 1.0))
            : std::nullopt;
        drawFullscreen(cmd, ctx.full, texSlots, Metal::ShaderKind::ImageSample, 0,
                       Metal::BlendMode::Normal, u, std::nullopt, false, true,
                       sceneClear, "fullFill", &ctx.encoderBoundaryStats,
                       StandaloneEncoderSource::Fallback);
        ctx.fullKnownEmpty = false;
        invalidateFullPingPongSyncCtx(ctx);
    }
}

void SceneRenderer::presentFrameCtx(RenderFrameContext& ctx) {
    id<MTLCommandBuffer> cmd = ctx.cmd;
    id<MTLTexture> drawableTexture = ctx.drawableTexture;
    const float timeSeconds = ctx.timeSeconds;

    // 最后 copy 到 drawable：按用户选择拉伸、适应或裁切。
    if (drawableTexture) {
        // When the scene FB is MSAA, sample the single-sample resolve
        // sibling instead of the multisample RT (which can't be sampled).
        // The resolve texture has the latest content because each scene
        // encoder endEncoding did StoreAndMultisampleResolve.
        id<MTLTexture> fullSampleable = sampleableSceneTextureCtx(ctx, ctx.full, ctx.fullRtName);
        if (!fullSampleable) fullSampleable = ctx.full;
        const bool dumpFinalPresentRt = [&]() {
            if (!envFlag("SCENE_DUMP_FINAL_PRESENT_RT", false)) return false;
            if (const auto frame = envInt("SCENE_DUMP_FINAL_PRESENT_FRAME")) {
                return *frame >= 0 && ctx.frameIndex == (uint64_t)*frame;
            }
            return true;
        }();
        if (dumpFinalPresentRt) {
            scheduleObjectRtDump(cmd, fullSampleable, "final_present_source");
        }
        std::array<id<MTLTexture>, 16> texSlots = {fullSampleable, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
        vector_float2 uvScale = {1.0f, 1.0f};
        vector_float2 uvOffset = {0.0f, 0.0f};
        vector_float2 posScale = {1.0f, 1.0f};
        vector_float2 posOffset = {0.0f, 0.0f};
        if (ctx.full && drawableTexture.width > 0 && drawableTexture.height > 0) {
            const ViewportPlacement placement = computeViewportPlacement(
                glm::vec2((float)ctx.full.width, (float)ctx.full.height),
                glm::vec2((float)drawableTexture.width, (float)drawableTexture.height),
                viewportScaleModeForOutput(ctx.outputScalingMode));
            uvScale = vectorFloat2(placement.uvScale);
            uvOffset = vectorFloat2(placement.uvOffset);
            posScale = vectorFloat2(placement.posScale);
            posOffset = vectorFloat2(placement.posOffset);
        }
        const FragmentUniforms u{timeSeconds, vector_float2{(float)drawableTexture.width, (float)drawableTexture.height}, sceneMaskFlipYDefaultOn(),
                                 uvScale, uvOffset, posScale, posOffset};
        drawFullscreen(cmd, drawableTexture, texSlots, Metal::ShaderKind::Copy, 0,
                       Metal::BlendMode::Disabled, u, std::nullopt, false, false,
                       std::nullopt, "presentCopy", &ctx.encoderBoundaryStats,
                       StandaloneEncoderSource::Present);
        if (dumpFinalPresentRt) {
            scheduleObjectRtDump(cmd, drawableTexture, "final_present_drawable");
        }
    }

    // Small, opt-in named-RT table dump for optimizer validation. It runs
    // after scene/present encoders have closed, so the blit observes the final
    // contents of an auxiliary target without inserting a mid-chain barrier.
    if (const char* namedRt = cachedGetenv("SCENE_DUMP_NAMED_RT");
        namedRt && namedRt[0]) {
        const int requestedFrame = envInt("SCENE_DUMP_NAMED_RT_FRAME").value_or(0);
        const char* outputPath = cachedGetenv("SCENE_DUMP_NAMED_RT_PATH");
        if (requestedFrame >= 0 && ctx.frameIndex == (uint64_t)requestedFrame &&
            outputPath && outputPath[0]) {
            id<MTLTexture> texture = m_rts.getTexture(namedRt);
            scheduleRgba32FloatJsonDump(
                cmd, texture, outputPath, std::string(namedRt));
        }
    }
}

void SceneRenderer::closeFrameCtx(RenderFrameContext& ctx,
                                  bool composeFBOChildStatsEnabled) {
    SceneRuntime& scene = *ctx.scene;
    const float timeSeconds = ctx.timeSeconds;

    if (scene.mousePos01.has_value()) {
        scene.mousePos01Last = scene.mousePos01;
    }
    scene.pointerClickPulse = 0.0f;

    // Log frame encoder statistics periodically (every ~10 seconds via time check).
    {
        static float s_lastEncoderStatsTime = -1.0f;
        static const bool perfEveryFrame = envFlag("SCENE_PERF_EVERY_FRAME", false);
        if (perfEveryFrame || s_lastEncoderStatsTime < 0.0f || (timeSeconds - s_lastEncoderStatsTime) >= 10.0f) {
            s_lastEncoderStatsTime = timeSeconds;
            sLog.out("[PERF] frame encoders render=", ctx.frameStats.renderEncoders,
                     " blit=", ctx.frameStats.blitEncoders,
                     " directToScene=", ctx.frameStats.directToSceneObjects,
                     " regularObjects=", ctx.frameStats.totalObjects,
                     " totalObjects=", (ctx.frameStats.directToSceneObjects + ctx.frameStats.totalObjects),
	                     " | scene=", ctx.frameStats.sceneEncoders,
	                     " material=", ctx.frameStats.materialEncoders,
	                     " materialCacheHits=", ctx.frameStats.materialCacheHits,
	                     " materialCacheMisses=", ctx.frameStats.materialCacheMisses,
                     " effect=", ctx.frameStats.effectEncoders,
                     " mask=", ctx.frameStats.maskEncoders,
                     " other=", ctx.frameStats.otherEncoders,
                     " roiProbe=", ctx.frameStats.deferredFinalRoiProbes,
                     " roiApply=", ctx.frameStats.deferredFinalRoiApplies,
                     " roiBudgetSkip=", ctx.frameStats.deferredFinalRoiProbeBudgetSkips,
                     " | composeGroups=", ctx.frameStats.composeGroups,
                     " composeChildren=", ctx.frameStats.composeChildren,
                     " composeChildStats=", composeFBOChildStatsEnabled ? 1 : 0,
                     " composeStaticChildren=", ctx.frameStats.composeStaticChildren,
                     " composeTemporalChildren=", ctx.frameStats.composeTemporalChildren,
                     " composePrime=", ctx.frameStats.composePrimeEncoders,
                     " composeFlush=", ctx.frameStats.composeFlushEncoders,
                     " composeCacheHits=", ctx.frameStats.composeCacheHits,
                     " composeCacheMisses=", ctx.frameStats.composeCacheMisses,
                     " composeCacheBypassed=", ctx.frameStats.composeCacheBypassed,
                     " composeCacheSkippedChildren=", ctx.frameStats.composeCacheSkippedChildren,
                     " composeDeferred=", ctx.frameStats.composeDeferredComposites,
	                     " composeDeferredFlushes=", ctx.frameStats.composeDeferredFlushes,
                     " composeMaterialCacheHits=", ctx.frameStats.composeMaterialCacheHits,
                     " composeMaterialCacheMisses=", ctx.frameStats.composeMaterialCacheMisses,
	                     " | puecAttempts=", ctx.frameStats.puppetEffectCompactAttempts,
	                     " puecCommits=", ctx.frameStats.puppetEffectCompactCommits,
	                     " puecFallbacks=", ctx.frameStats.puppetEffectCompactFallbacks,
	                     " puecSourceCopies=", ctx.frameStats.puppetEffectCompactSourceCopies,
	                     " puecSourceDirect=", ctx.frameStats.puppetEffectCompactDirectSourceEmissions,
	                     " puecSourceDraws=", ctx.frameStats.puppetEffectCompactDirectSourceDraws,
	                     " puecDraws=", ctx.frameStats.puppetEffectCompactGroupDraws,
	                     " puecFullPP=", ctx.frameStats.puppetEffectCompactFullPixelPasses,
	                     " puecCompactPP=", ctx.frameStats.puppetEffectCompactPixelPasses,
	                     " | psteAttempts=", ctx.frameStats.puppetSparseEffectAttempts,
	                     " psteCommits=", ctx.frameStats.puppetSparseEffectCommits,
	                     " psteFallbacks=", ctx.frameStats.puppetSparseEffectFallbacks,
	                     " psteWholeHits=", ctx.frameStats.puppetSparseEffectWholeHits,
	                     " psteWholeMisses=", ctx.frameStats.puppetSparseEffectWholeMisses,
	                     " psteDirtyGroups=", ctx.frameStats.puppetSparseEffectDirtyGroups,
	                     " psteWaves=", ctx.frameStats.puppetSparseEffectWaves,
	                     " psteLogicalDraws=", ctx.frameStats.puppetSparseEffectGroupDraws,
	                     " pstePhysicalDraws=", ctx.frameStats.puppetSparseEffectScissorDraws,
	                     " psteSeedCopies=", ctx.frameStats.puppetSparseEffectSeedCopies,
	                     " pstePatchCopies=", ctx.frameStats.puppetSparseEffectPatchCopies,
	                     " pstePrefixSkipped=", ctx.frameStats.puppetSparseEffectPrefixDrawsSkipped,
	                     " psteFullPP=", ctx.frameStats.puppetSparseEffectFullPixelPasses,
	                     " psteLocalPP=", ctx.frameStats.puppetSparseEffectPixelPasses,
	                     " pstePersistentBytes=", ctx.frameStats.puppetSparseEffectPersistentBytes,
	                     " | motionPreflight=", ctx.frameStats.shaderMotionPreflights,
	                     " motionHits=", ctx.frameStats.shaderMotionPreflightHits,
	                     " motionUnsupported=", ctx.frameStats.shaderMotionUnsupportedResets,
	                     " motionRtReq=", ctx.frameStats.shaderMotionLocalMotionRtRequests,
	                     " motionRtUse=", ctx.frameStats.shaderMotionLocalMotionRtUses,
	                     " coverageRtReq=", ctx.frameStats.shaderMotionLocalCoverageRtRequests,
	                     " coverageRtUse=", ctx.frameStats.shaderMotionLocalCoverageRtUses,
	                     " motionComposite=", ctx.frameStats.shaderMotionComposites,
	                     " coverageComposite=", ctx.frameStats.shaderMotionCoverageComposites,
	                     " coverageMrt=", ctx.frameStats.shaderMotionCoverageMrtComposites,
	                     " reactiveComposite=", ctx.frameStats.shaderMotionReactiveComposites,
	                     " reactiveZeroSource=", ctx.frameStats.shaderMotionReactiveZeroSources,
	                     " composeColorCoverage=", ctx.frameStats.shaderMotionComposeColorCoverageUses,
	                         " deferredCarry=", ctx.frameStats.shaderMotionDeferredFinalCarriesCurrent,
	                         " zeroSkip=", ctx.frameStats.shaderMotionZeroIntermediateSkips,
	                         " effectIdentitySkip=", ctx.frameStats.effectIdentitySkips,
	                         " effectIdentityBypassObjects=", ctx.frameStats.effectIdentityBypassObjects,
	                         " queuedComposite=", ctx.frameStats.shaderMotionQueuedComposites,
                         " motionBatch=", ctx.frameStats.shaderMotionCompositeBatches,
                         " temporalQueued=", ctx.frameStats.shaderMotionTemporalQueuedComposites,
                         " temporalBatch=", ctx.frameStats.shaderMotionTemporalCompositeBatches);
            static const bool pingProbe = envFlag("SCENE_PINGPONG_PROBE", false);
            if (pingProbe) {
                const auto& fs = ctx.frameStats;
                const long long deferredSidePixels = std::max(
                    0LL, fs.pingPayPixels - fs.mainPingRequestedPixels);
                sLog.out("[PERF-PINGPROBE] pingPayObjects=", fs.pingPayObjects,
                         " (single=", fs.pingPaySingleEffect,
                         " multi=", fs.pingPayMultiEffect,
                         " zeroEffect=", fs.pingPayZeroEffect, ")",
                         " plannedPairMP/frame=", (double)fs.pingPayPixels / 1.0e6,
                         " requestedSides=", fs.mainPingSidesRequested,
                         " (A=", fs.mainPingSideARequests,
                         " B=", fs.mainPingSideBRequests, ")",
                         " requestedMP=", (double)fs.mainPingRequestedPixels / 1.0e6,
                         " cursorDeferredMP=", (double)deferredSidePixels / 1.0e6,
                         " skipMatEff=", fs.pingSkipMatEffObjects,
                         " skippedUnused=", fs.pingSkippedUnused,
                         " skippedUnusedMP=", (double)fs.pingSkippedUnusedPixels / 1.0e6,
                         " directToScene=", fs.directToSceneObjects,
                         " regularObjs=", fs.totalObjects);
            }
            static const bool resolutionDomainStats =
                envFlag("SCENE_RESOLUTION_DOMAIN_STATS", false);
            if (resolutionDomainStats) {
                const auto& fs = ctx.frameStats;
                const double logicalMP =
                    (double)fs.objectInternalLogicalPixels / 1.0e6;
                const double physicalMP =
                    (double)fs.objectInternalPhysicalPixels / 1.0e6;
                const double savedPercent = fs.objectInternalLogicalPixels > 0
                    ? 100.0 * (1.0 -
                        (double)fs.objectInternalPhysicalPixels /
                        (double)fs.objectInternalLogicalPixels)
                    : 0.0;
                const char* path = "native";
                if (ctx.resolution.upscalePath == UpscalePath::MetalFXSpatial) {
                    path = "metalfx_spatial";
                } else if (ctx.resolution.upscalePath ==
                           UpscalePath::MetalFXTemporalExperimental) {
                    path = "metalfx_temporal";
                }
                sLog.out("[ResolutionDomains] path=", path,
                         " display=", ctx.resolution.displayExtent.width, "x",
                             ctx.resolution.displayExtent.height,
                         " internal=", ctx.resolution.internalExtent.width, "x",
                             ctx.resolution.internalExtent.height,
                         " epoch=", ctx.resolution.epoch,
                         " objectPairs=", fs.objectInternalRtPairs,
                         " objectSides=", fs.objectInternalRtSides,
                         " scaledPairs=", fs.objectInternalRtScaledPairs,
                         " scaledSides=", fs.objectInternalRtScaledSides,
                         " maskedPairs=", fs.objectInternalRtMaskedPairs,
                         " maskedSides=", fs.objectInternalRtMaskedSides,
                         " logicalMP=", logicalMP,
                         " physicalMP=", physicalMP,
                         " savedPercent=", savedPercent,
                         " rejectedMask=", fs.objectInternalRtRejectedMask,
                         " rejectedContract=", fs.objectInternalRtRejectedContract,
                         " rejectedGeometry=", fs.objectInternalRtRejectedGeometry);
            }
		        }
	    }

    // Encoder-boundary diagnostics are an explicit per-frame closure probe,
    // independent from the coarse 10-second PERF sampling cadence above.
    logEncoderBoundaryStats(ctx.encoderBoundaryStats,
                            ctx.frameStats.renderEncoders,
                            m_rendererInstanceId,
                            ctx.frameIndex);

    m_shaderMotionUnsupportedTemporalThisFrame =
        m_shaderMotionUnsupportedTemporalThisFrame ||
        ctx.shaderMotionUnsupportedTemporalThisFrame;
    m_lastFramePuppetMotionObservation = {
        .providerActive = ctx.puppetMotionProviderActive,
        .observationComplete =
            ctx.puppetMotionProviderActive &&
            ctx.puppetMotionObservationComplete,
        .shaderMotionUnsupported =
            ctx.shaderMotionUnsupportedTemporalThisFrame,
        .candidateObjects = static_cast<std::uint32_t>(std::min<std::size_t>(
            ctx.puppetMotionCandidateObjectIds.size(),
            std::numeric_limits<std::uint32_t>::max())),
        .poseReadyObjects = static_cast<std::uint32_t>(std::min<std::size_t>(
            ctx.puppetMotionPoseReadyObjectIds.size(),
            std::numeric_limits<std::uint32_t>::max())),
        .encodedObjects = static_cast<std::uint32_t>(std::min<std::size_t>(
            ctx.puppetMotionEncodedObjectIds.size(),
            std::numeric_limits<std::uint32_t>::max())),
    };
    m_lastFrameEncoderSummary = {
        ctx.frameStats.renderEncoders,
        ctx.frameStats.effectEncoders,
        ctx.frameStats.blitEncoders,
    };
    m_lastFrameObjectMotionObservationComplete =
        ctx.objectMotionGeometryOutputEnabled &&
        ctx.objectMotionObservationComplete;
    if (ctx.objectDepthGeometryOutputEnabled &&
        !ctx.objectMotionObservationComplete &&
        envFlag("SCENE_TEMPORAL_COMBINED_DEPTH_TRACE", false)) {
        sLog.out("[TemporalCombinedDepth] observation_incomplete reason=",
                 ctx.objectMotionObservationIncompleteReason
                     ? ctx.objectMotionObservationIncompleteReason
                     : "unknown",
                 " obj=", ctx.objectMotionObservationIncompleteObjectId);
    }
    m_rts.endFrame(ctx.frameIndex);
}

} // namespace SceneRuntime
