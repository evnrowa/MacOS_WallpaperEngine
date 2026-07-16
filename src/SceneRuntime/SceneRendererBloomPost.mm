#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#include "Metal/RenderTargetPool.h"
#include "RenderDiagnosticsDump.h"
#include "SceneRendererHelpers.h"

#include <algorithm>
#include <cstdlib>

namespace SceneRuntime {

static bool sceneBloomForcedOn() {
    const char* v = std::getenv("SCENE_GLOBAL_BLOOM");
    return v && v[0] == '1' && v[1] == '\0';
}

static bool sceneBloomDisabledByEnv() {
    const char* v = std::getenv("SCENE_GLOBAL_BLOOM");
    return v && v[0] == '0' && v[1] == '\0';
}

static bool shouldDumpSceneBloomStages(const RenderFrameContext& ctx) {
    if (!envFlag("SCENE_DUMP_BLOOM_STAGES", false)) return false;
    if (const auto frame = envInt("SCENE_DUMP_BLOOM_STAGES_FRAME")) {
        return *frame >= 0 && ctx.frameIndex == (uint64_t)*frame;
    }
    return true;
}

void SceneRenderer::applySceneBloomPostCtx(RenderFrameContext& ctx) {
    if (!ctx.scene || !ctx.cmd || !ctx.full || ctx.fullKnownEmpty) return;
    if (sceneBloomDisabledByEnv()) return;
    const bool enabled = ctx.scene->bloom.enabled || sceneBloomForcedOn();
    if (!enabled) return;

    const float strength = std::max(0.0f, ctx.scene->bloom.strength);
    if (strength <= 0.0f) return;

    endSceneEncoderCtx(ctx, EncoderBreakReason::SubsystemBoundary);

    id<MTLTexture> sceneSource = sampleableSceneTextureCtx(ctx, ctx.full, ctx.fullRtName);
    if (!sceneSource) sceneSource = ctx.full;
    if (!sceneSource) return;

    const bool activeIsPrimary = (ctx.full == ctx.fullPrimary || ctx.fullRtName == "_rt_FullFrameBuffer");
    id<MTLTexture> sceneCopy = activeIsPrimary ? ctx.fullSecondary : ctx.fullPrimary;
    const std::string sceneCopyName = activeIsPrimary ? "_rt_FullFrameBuffer_Copy" : "_rt_FullFrameBuffer";
    if (!sceneCopy || sceneCopy == ctx.full) return;

    FragmentUniforms copyUniforms{
        ctx.timeSeconds,
        vector_float2{(float)sceneSource.width, (float)sceneSource.height},
        sceneMaskFlipYDefaultOn(),
        vector_float2{1.0f, 1.0f},
        vector_float2{0.0f, 0.0f},
    };
    std::array<id<MTLTexture>, 16> copySlots = {
        sceneSource, nil, nil, nil, nil, nil, nil, nil,
        nil, nil, nil, nil, nil, nil, nil, nil
    };
    drawFullscreen(ctx.cmd, sceneCopy, copySlots, Metal::ShaderKind::Copy, 0,
                   Metal::BlendMode::Disabled, copyUniforms, std::nullopt,
                   false, true, std::nullopt, "sceneBloomCopy",
                   &ctx.encoderBoundaryStats, StandaloneEncoderSource::Bloom);

    id<MTLTexture> sceneSample = sampleableSceneTextureCtx(ctx, sceneCopy, sceneCopyName);
    if (!sceneSample) sceneSample = sceneCopy;
    if (!sceneSample) return;

    const bool dumpStages = shouldDumpSceneBloomStages(ctx);
    if (dumpStages) scheduleObjectRtDump(ctx.cmd, sceneSample, "scene_bloom_source");

    id<MTLTexture> quarter = m_rts.getTexture("_rt_4FrameBuffer");
    id<MTLTexture> eighth = m_rts.getTexture("_rt_8FrameBuffer");
    id<MTLTexture> bloom = m_rts.getTexture("_rt_Bloom");
    if (!quarter || !eighth || !bloom) return;

    const glm::vec3 tint = glm::clamp(ctx.scene->bloom.tint, glm::vec3(0.0f), glm::vec3(8.0f));
    FragmentUniforms bloomUniforms{
        ctx.timeSeconds,
        vector_float2{(float)ctx.full.width, (float)ctx.full.height},
        sceneMaskFlipYDefaultOn(),
        vector_float2{1.0f, 1.0f},
        vector_float2{0.0f, 0.0f},
    };
    bloomUniforms.bloomParams0 = vector_float4{
        strength,
        std::clamp(ctx.scene->bloom.threshold, 0.0f, 0.999f),
        tint.x,
        tint.y,
    };
    bloomUniforms.bloomParams1 = vector_float4{tint.z, 0.0f, 0.0f, 0.0f};

    std::array<id<MTLTexture>, 16> slots = {
        sceneSample, nil, nil, nil, nil, nil, nil, nil,
        nil, nil, nil, nil, nil, nil, nil, nil
    };
    drawFullscreen(ctx.cmd, quarter, slots, Metal::ShaderKind::BloomDownsample, 0,
                   Metal::BlendMode::Disabled, bloomUniforms, std::nullopt,
                   false, true, std::nullopt, "sceneBloomDownsample",
                   &ctx.encoderBoundaryStats, StandaloneEncoderSource::Bloom);
    if (dumpStages) scheduleObjectRtDump(ctx.cmd, quarter, "scene_bloom_quarter");

    slots[0] = quarter;
    drawFullscreen(ctx.cmd, eighth, slots, Metal::ShaderKind::BloomBlurHorizontal, 0,
                   Metal::BlendMode::Disabled, bloomUniforms, std::nullopt,
                   false, true, std::nullopt, "sceneBloomBlurH",
                   &ctx.encoderBoundaryStats, StandaloneEncoderSource::Bloom);
    if (dumpStages) scheduleObjectRtDump(ctx.cmd, eighth, "scene_bloom_blur_h");

    slots[0] = eighth;
    drawFullscreen(ctx.cmd, bloom, slots, Metal::ShaderKind::BloomBlurVertical, 0,
                   Metal::BlendMode::Disabled, bloomUniforms, std::nullopt,
                   false, true, std::nullopt, "sceneBloomBlurV",
                   &ctx.encoderBoundaryStats, StandaloneEncoderSource::Bloom);
    if (dumpStages) scheduleObjectRtDump(ctx.cmd, bloom, "scene_bloom_blur_v");

    std::array<id<MTLTexture>, 16> compositeSlots = {
        sceneSample, bloom, nil, nil, nil, nil, nil, nil,
        nil, nil, nil, nil, nil, nil, nil, nil
    };
    drawFullscreen(ctx.cmd, ctx.full, compositeSlots, Metal::ShaderKind::BloomComposite, 0,
                   Metal::BlendMode::Disabled, bloomUniforms, std::nullopt,
                   false, true, std::nullopt, "sceneBloomComposite",
                   &ctx.encoderBoundaryStats, StandaloneEncoderSource::Bloom);

    ctx.fullKnownEmpty = false;
    ctx.writtenRTs.insert((__bridge const void*)ctx.full);
    invalidateFullPingPongSyncCtx(ctx);
}

} // namespace SceneRuntime
