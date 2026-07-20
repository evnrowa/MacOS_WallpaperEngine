#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#include "Metal/RenderTargetPool.h"
#include "SceneRendererHelpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>

namespace SceneRuntime {
namespace {

glm::vec2 scenePointToVisibleViewport(const RenderFrameContext& ctx,
                                      glm::vec2 point) {
    return ::SceneRuntime::scenePointToVisibleViewport(
        point, ctx.orthoSize, ctx.orthoSafe);
}

} // namespace

id<MTLRenderCommandEncoder> SceneRenderer::primeComposeLayerFromSceneCtx(
    RenderFrameContext& ctx,
    id<MTLTexture> sceneSource,
    id<MTLTexture> composeRT,
    const glm::vec2& sceneTopLeftPx,
    const glm::vec2& composeSizePx,
    std::optional<glm::vec4> sourceUvRect,
    bool zeroAlpha,
    bool keepEncoderOpen)
{
    if (!sceneSource || !composeRT || !ctx.cmd) return nil;
    // Copy/CopyRGBAlphaZero declare a regular texture2d source.  Every
    // caller should resolve an MSAA scene attachment first; retain this
    // fail-closed guard so a missed call site cannot bind texture2d_ms and
    // trip Metal validation (or silently render undefined data).
    if (sceneSource.sampleCount > 1) {
        sLog.error("[ComposeGroupFBO] prime: multisample source was not resolved");
        return nil;
    }
    endSceneEncoderCtx(ctx, EncoderBreakReason::ComposeBoundary);

    const double srcW = (double)sceneSource.width;
    const double srcH = (double)sceneSource.height;
    const double dstW = (double)composeRT.width;
    const double dstH = (double)composeRT.height;
    if (srcW <= 0.0 || srcH <= 0.0 || dstW <= 0.0 || dstH <= 0.0) return nil;

    const double orthoW = (double)ctx.orthoSafe.x;
    const double orthoH = (double)ctx.orthoSafe.y;
    if (orthoW <= 0.0 || orthoH <= 0.0) return nil;

    // Compose rect in scene source (drawable) pixels, unclamped.
    const double pxScaleX = srcW / orthoW;
    const double pxScaleY = srcH / orthoH;
    const glm::vec2 viewportTopLeft = scenePointToVisibleViewport(ctx, sceneTopLeftPx);
    const double cX = (double)viewportTopLeft.x * pxScaleX;
    const double cY = (double)viewportTopLeft.y * pxScaleY;
    const double cW = (double)composeSizePx.x * pxScaleX;
    const double cH = (double)composeSizePx.y * pxScaleY;
    if (cW <= 0.0 || cH <= 0.0) return nil;

    if (!sourceUvRect.has_value() &&
        !zeroAlpha &&
        envFlag("SCENE_COMPOSELAYER_FBO_BLIT_PRIME", false) &&
        sceneSource.sampleCount <= 1 && composeRT.sampleCount <= 1) {
        const int rectX = (int)std::llround(cX);
        const int rectY = (int)std::llround(cY);
        const int rectW = (int)std::llround(cW);
        const int rectH = (int)std::llround(cH);
        const bool pixelAligned =
            std::abs(cX - (double)rectX) < 0.01 &&
            std::abs(cY - (double)rectY) < 0.01 &&
            std::abs(cW - (double)rectW) < 0.01 &&
            std::abs(cH - (double)rectH) < 0.01 &&
            rectW == (int)composeRT.width &&
            rectH == (int)composeRT.height;
        const bool fullyInsideSource =
            rectX >= 0 &&
            rectY >= 0 &&
            rectX + rectW <= (int)srcW &&
            rectY + rectH <= (int)srcH;
        if (pixelAligned && fullyInsideSource && rectW > 0 && rectH > 0) {
            id<MTLBlitCommandEncoder> blit = [ctx.cmd blitCommandEncoder];
            if (blit) {
                blit.label = @"composeLayerPrimeBlit";
                ctx.frameStats.blitEncoders++;
                ctx.frameStats.composePrimeEncoders++;
                m_rts.noteTextureRead(sceneSource, "compose.prime.blit");
                m_rts.noteTextureWrite(composeRT, "compose.prime.blit");
                [blit copyFromTexture:sceneSource
                           sourceSlice:0
                           sourceLevel:0
                          sourceOrigin:MTLOriginMake((NSUInteger)rectX, (NSUInteger)rectY, 0)
                            sourceSize:MTLSizeMake((NSUInteger)rectW, (NSUInteger)rectH, 1)
                             toTexture:composeRT
                      destinationSlice:0
                      destinationLevel:0
                     destinationOrigin:MTLOriginMake(0, 0, 0)];
                [blit endEncoding];
                return nil;
            }
        }
    }

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = composeRT;
    // DontCare: the fullscreen triangle covers the entire RT, so every
    // fragment is written by the prime shader — no load needed.
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [ctx.cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) return nil;
    enc.label = @"composeLayerPrime";
    ctx.frameStats.renderEncoders++;
    ctx.frameStats.composePrimeEncoders++;
    ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Compose);
    ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Compose);

    const MTLViewport viewport{0.0, 0.0, dstW, dstH, 0.0, 1.0};
    [enc setViewport:viewport];
    // No scissor — we want to fill the whole compose RT.

    const Metal::ShaderKind primeKind =
        zeroAlpha ? Metal::ShaderKind::CopyRGBAlphaZero : Metal::ShaderKind::Copy;
    id<MTLRenderPipelineState> pso = m_pso.pipeline(
        primeKind, 0, Metal::BlendMode::Disabled);
    if (!pso) {
        sLog.error("[ComposeGroupFBO] prime: no Copy pipeline");
        [enc endEncoding];
        ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
        return nil;
    }
    [enc setRenderPipelineState:pso];
    m_rts.noteTextureRead(sceneSource, "compose.prime.draw");
    m_rts.noteTextureWrite(composeRT, "compose.prime.draw");

    // UV remap: for a fullscreen triangle covering the RT, raw_uv at
    // compose RT pixel (rx, ry) is (rx/rtW, ry/rtH).  We want that to
    // sample the scene source at (cX + rx*cW/rtW, cY + ry*cH/rtH) in
    // scene pixels, i.e. scene UV ((cX + raw_uv_x*cW)/srcW, ...).
    // Expressed as raw_uv * uvScale + uvOffset:
    //   uvScale = cW / srcW   (and cH / srcH for Y)
    //   uvOffset = cX / srcW  (and cY / srcH)
    // Negative cY (compose rect above scene top) lets the sampler clamp
    // to the top row; the same for extending below.
    double uvScaleX = cW / srcW;
    double uvScaleY = cH / srcH;
    double uvOffsetX = cX / srcW;
    double uvOffsetY = cY / srcH;
    if (sourceUvRect.has_value()) {
        uvOffsetX = (double)sourceUvRect->x;
        uvOffsetY = (double)sourceUvRect->y;
        uvScaleX = (double)sourceUvRect->z - uvOffsetX;
        uvScaleY = (double)sourceUvRect->w - uvOffsetY;
    }

    FragmentUniforms u{
        ctx.timeSeconds,
        vector_float2{(float)dstW, (float)dstH},
        0.0f, // maskFlipY
        vector_float2{(float)uvScaleX, (float)uvScaleY}, // uvScale
        vector_float2{(float)uvOffsetX, (float)uvOffsetY}, // uvOffset
        vector_float2{1.0f, 1.0f}, // posScale
        vector_float2{0.0f, 0.0f}  // posOffset
    };
    [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [enc setFragmentTexture:sceneSource atIndex:0];
    [enc setFragmentSamplerState:m_samplerClamp atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    if (keepEncoderOpen) {
        return enc;
    }
    [enc endEncoding];
    ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
    return nil;
}

void SceneRenderer::flushComposeLayerToSceneCtx(
    RenderFrameContext& ctx,
    id<MTLTexture> composeRT,
    const glm::vec2& sceneTopLeftPx,
    const glm::vec2& composeSizePx,
    float rotRadiansZ,
    glm::vec2 scaleXY,
    bool alphaBlend,
    const glm::mat3* exactWorldMatrixYUp,
    float exactSceneHeight)
{
    if (!composeRT || !ctx.full || !ctx.cmd) return;
    endSceneEncoderCtx(ctx, EncoderBreakReason::ComposeBoundary);

    id<MTLTexture> dst = ctx.full;
    const double dstW = (double)dst.width;
    const double dstH = (double)dst.height;
    if (dstW <= 0.0 || dstH <= 0.0) return;

    // Compose layer coordinates are in ORTHO space; convert to drawable.
    const double orthoW = (double)ctx.orthoSafe.x;
    const double orthoH = (double)ctx.orthoSafe.y;
    if (orthoW <= 0.0 || orthoH <= 0.0) return;
    const double pxScaleX = dstW / orthoW;
    const double pxScaleY = dstH / orthoH;
    const glm::vec2 viewportTopLeft = scenePointToVisibleViewport(ctx, sceneTopLeftPx);
    const double composeRectX = (double)viewportTopLeft.x * pxScaleX;
    const double composeRectY = (double)viewportTopLeft.y * pxScaleY;
    const double composeRectW = (double)composeSizePx.x * pxScaleX;
    const double composeRectH = (double)composeSizePx.y * pxScaleY;
    if (composeRectW <= 0.0 || composeRectH <= 0.0) return;

    // Decide fast path vs. xform-quad path.  Identity transform keeps
    // the original scissor + fullscreen-blit so the v0.1 byte semantics
    // are preserved for compose owners with no puppet rotation/scale.
    const bool exactAffineTransform =
        exactWorldMatrixYUp != nullptr && exactSceneHeight > 0.0f;
    const bool identityTransform =
        !exactAffineTransform &&
        std::abs(rotRadiansZ) < 1e-5f &&
        std::abs(scaleXY.x - 1.0f) < 1e-4f &&
        std::abs(scaleXY.y - 1.0f) < 1e-4f;

    if (!alphaBlend &&
        envFlag("SCENE_COMPOSELAYER_FBO_BLIT_FLUSH", true) &&
        identityTransform && dst.sampleCount <= 1 && composeRT.sampleCount <= 1) {
        const int rectX = (int)std::llround(composeRectX);
        const int rectY = (int)std::llround(composeRectY);
        const int rectW = (int)std::llround(composeRectW);
        const int rectH = (int)std::llround(composeRectH);
        const bool pixelAligned =
            std::abs(composeRectX - (double)rectX) < 0.01 &&
            std::abs(composeRectY - (double)rectY) < 0.01 &&
            std::abs(composeRectW - (double)rectW) < 0.01 &&
            std::abs(composeRectH - (double)rectH) < 0.01 &&
            rectW == (int)composeRT.width &&
            rectH == (int)composeRT.height;
        if (pixelAligned) {
            const int scX = std::clamp(rectX, 0, (int)dstW);
            const int scY = std::clamp(rectY, 0, (int)dstH);
            const int scRight = std::clamp(rectX + rectW, 0, (int)dstW);
            const int scBottom = std::clamp(rectY + rectH, 0, (int)dstH);
            const int scW = scRight - scX;
            const int scH = scBottom - scY;
            if (scW <= 0 || scH <= 0) return;

            const int srcX = scX - rectX;
            const int srcY = scY - rectY;
            if (srcX >= 0 && srcY >= 0 &&
                srcX + scW <= (int)composeRT.width &&
                srcY + scH <= (int)composeRT.height) {
                id<MTLBlitCommandEncoder> blit = [ctx.cmd blitCommandEncoder];
                if (blit) {
                    blit.label = @"composeLayerFlushBlit";
                    ctx.frameStats.blitEncoders++;
                    ctx.frameStats.composeFlushEncoders++;
                    m_rts.noteTextureRead(composeRT, "compose.flush.blit");
                    m_rts.noteTextureWrite(dst, "compose.flush.blit");
                    [blit copyFromTexture:composeRT
                               sourceSlice:0
                               sourceLevel:0
                              sourceOrigin:MTLOriginMake((NSUInteger)srcX, (NSUInteger)srcY, 0)
                                sourceSize:MTLSizeMake((NSUInteger)scW, (NSUInteger)scH, 1)
                                 toTexture:dst
                          destinationSlice:0
                          destinationLevel:0
                         destinationOrigin:MTLOriginMake((NSUInteger)scX, (NSUInteger)scY, 0)];
                    [blit endEncoding];
                    ctx.fullKnownEmpty = false;
                    invalidateFullPingPongSyncCtx(ctx);
                    ctx.writtenRTs.insert((__bridge const void*)dst);
                    return;
                }
            }
        }
    }

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = dst;
    // A compose group can be the first writer to the scene RT this frame
    // (media's top-level projectlayer is one example). Loading in that case
    // reuses the previous frame as the blend destination, causing trails and
    // repeated translucent/premul accumulation.
    rp.colorAttachments[0].loadAction =
        ctx.fullKnownEmpty ? MTLLoadActionClear : MTLLoadActionLoad;
    rp.colorAttachments[0].clearColor = ctx.finalSceneClear.value_or(
        MTLClearColorMake(0.0, 0.0, 0.0, 0.0));
    if (dst.sampleCount > 1) {
        id<MTLTexture> resolveTex = nil;
        if (dst == ctx.fullPrimary) {
            resolveTex = m_rts.getResolveTexture("_rt_FullFrameBuffer");
        } else if (dst == ctx.fullSecondary) {
            resolveTex = m_rts.getResolveTexture("_rt_FullFrameBuffer_Copy");
        }
        if (resolveTex && resolveTex != dst) {
            rp.colorAttachments[0].resolveTexture = resolveTex;
            rp.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
        } else {
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        }
    } else {
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    }
    id<MTLRenderCommandEncoder> enc = [ctx.cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) return;
    enc.label = @"composeLayerFlush";
    ctx.frameStats.renderEncoders++;
    ctx.frameStats.composeFlushEncoders++;
    ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Compose);
    ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Compose);

    const MTLViewport viewport{0.0, 0.0, dstW, dstH, 0.0, 1.0};
    [enc setViewport:viewport];

    const uint8_t encSamples = (uint8_t)std::max<NSUInteger>(1u, dst.sampleCount);

    if (identityTransform) {
        // Fast path: scissor + fullscreen tri (v0.1 semantics preserved).
        const int scX = std::clamp((int)std::floor(composeRectX), 0, (int)dstW);
        const int scY = std::clamp((int)std::floor(composeRectY), 0, (int)dstH);
        const int scRight = std::clamp((int)std::ceil(composeRectX + composeRectW), 0, (int)dstW);
        const int scBottom = std::clamp((int)std::ceil(composeRectY + composeRectH), 0, (int)dstH);
        const int scW = scRight - scX;
        const int scH = scBottom - scY;
        if (scW <= 0 || scH <= 0) {
            [enc endEncoding];
            ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
            return;
        }
        const MTLScissorRect sc{(NSUInteger)scX, (NSUInteger)scY,
                                 (NSUInteger)scW, (NSUInteger)scH};
        [enc setScissorRect:sc];

        // Disabled blend = full overwrite.  Compose RT was primed with
        // scene FB so this overwrite is byte-correct for compose groups.
        // Local passthrough alpha masks request alphaBlend so transparent
        // regions preserve the scene instead of being copied over as black.
        id<MTLRenderPipelineState> pso = m_pso.pipeline(
            Metal::ShaderKind::Copy, 0,
            alphaBlend ? Metal::BlendMode::Translucent : Metal::BlendMode::Disabled,
            encSamples);
        if (!pso) {
            sLog.error("[ComposeGroupFBO] flush: no Copy pipeline");
            [enc endEncoding];
            ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
            return;
        }
        [enc setRenderPipelineState:pso];
        const double S_x = dstW / composeRectW;
        const double O_x = -composeRectX / composeRectW;
        const double S_y = dstH / composeRectH;
        const double O_y = -composeRectY / composeRectH;
        FragmentUniforms u{
            ctx.timeSeconds,
            vector_float2{(float)dstW, (float)dstH},
            0.0f,
            vector_float2{(float)S_x, (float)S_y},
            vector_float2{(float)O_x, (float)O_y},
            vector_float2{1.0f, 1.0f},
            vector_float2{0.0f, 0.0f},
            vector_float2{1.0f, 0.0f},
        };
        [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentTexture:composeRT atIndex:0];
        [enc setFragmentSamplerState:m_samplerClamp atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    } else {
        // Render a transformed quad centered at the compose rect center in
        // NDC. Owner-local passes can supply WE's exact Y-up affine matrix;
        // other compose groups retain the historical decomposed TRS path.
        const double centerXPx = composeRectX + composeRectW * 0.5;
        const double centerYPx = composeRectY + composeRectH * 0.5;
        const float ndcCenterX = (float)(2.0 * centerXPx / dstW - 1.0);
        // Drawable Y down → NDC Y up: flip by `1 - 2*y/h`.
        const float ndcCenterY = (float)(1.0 - 2.0 * centerYPx / dstH);
        // NDC half-extents (drawable px → NDC by dividing by half-size).
        const float ndcHalfX = (float)(composeRectW / dstW * (double)scaleXY.x);
        const float ndcHalfY = (float)(composeRectH / dstH * (double)scaleXY.y);
        // Y-flip: a CCW rotation in scene coords (positive Z) is a CW
        // rotation in NDC due to the Y axis flip — negate the angle.
        const float effRot = -rotRadiansZ;
        const float c = std::cos(effRot);
        const float s = std::sin(effRot);
        // No scissor for the xform-quad path: the rotated rect AABB is
        // larger than the original rect, so clipping it would crop the
        // rotated content.  Since we're using an explicit 6-vertex quad
        // (not an over-extended fullscreen tri), there's nothing to clip
        // outside the quad anyway.

        // Use Translucent (premul) blend so children's compositing onto
        // the primed scene-FB-equivalent compose RT preserves the rest
        // of the scene FB outside the rotated rect.  Because the
        // compose RT was primed with scene FB content under the
        // *original* axis-aligned rect, rotating to a new orientation
        // means areas of the scene now uncovered by the rotated quad
        // keep their existing scene FB pixels (we don't repaint them).
        // Areas now newly covered get the compose RT content composited
        // with translucent blend; the RT's alpha is 1 in regions
        // children painted (they wrote over the primed bg) and the
        // primed bg alpha elsewhere — so the visual result is "rotate
        // the compose layer's contribution as a unit."
        id<MTLRenderPipelineState> pso = m_pso.pipeline(
            Metal::ShaderKind::Copy, 0, Metal::BlendMode::Translucent,
            encSamples, /*hasMotionOutput*/ false,
            /*useXformQuadVS*/ true);
        if (!pso) {
            sLog.error("[ComposeGroupFBO] flush: no xform-quad Copy pipeline");
            [enc endEncoding];
            ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
            return;
        }
        [enc setRenderPipelineState:pso];
        FragmentUniforms u{
            ctx.timeSeconds,
            vector_float2{(float)dstW, (float)dstH},
            0.0f,
            vector_float2{1.0f, 1.0f},   // uvScale (full RT)
            vector_float2{0.0f, 0.0f},   // uvOffset
            vector_float2{ndcHalfX, ndcHalfY}, // posScale = NDC half-extents
            vector_float2{ndcCenterX, ndcCenterY}, // posOffset = NDC center
            vector_float2{c, s},
        };
        if (exactAffineTransform) {
            const auto localToClip = [&](const glm::vec2& localYUp) {
                const glm::vec3 world =
                    (*exactWorldMatrixYUp) * glm::vec3(localYUp, 1.0f);
                const glm::vec2 sceneScreen(world.x,
                                            exactSceneHeight - world.y);
                const glm::vec2 viewport =
                    scenePointToVisibleViewport(ctx, sceneScreen);
                return glm::vec2(
                    2.0f * viewport.x / (float)orthoW - 1.0f,
                    1.0f - 2.0f * viewport.y / (float)orthoH);
            };
            const glm::vec2 centerClip = localToClip(glm::vec2(0.0f));
            const glm::vec2 basisX =
                localToClip(glm::vec2(composeSizePx.x * 0.5f, 0.0f)) -
                centerClip;
            const glm::vec2 basisY =
                localToClip(glm::vec2(0.0f, composeSizePx.y * 0.5f)) -
                centerClip;
            u.posOffset = vector_float2{centerClip.x, centerClip.y};
            u.posAffineBasis = vector_float4{
                basisX.x, basisX.y, basisY.x, basisY.y};
        }
        [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [enc setFragmentTexture:composeRT atIndex:0];
        [enc setFragmentSamplerState:m_samplerClamp atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    }

    [enc endEncoding];
    ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
    ctx.fullKnownEmpty = false;
    invalidateFullPingPongSyncCtx(ctx);
    ctx.writtenRTs.insert((__bridge const void*)dst);
}

bool SceneRenderer::flushMaskedEffectCompositeToSceneCtx(
    RenderFrameContext& ctx,
    const MaskBoundaryCompositeSource& source,
    const glm::vec2& sceneTopLeftPx,
    const glm::vec2& composeSizePx,
    float rotRadiansZ,
    glm::vec2 scaleXY)
{
    if (!source.baseTexture || !source.effectTexture || !source.maskTexture ||
        !ctx.full || !ctx.cmd) {
        return false;
    }
    endSceneEncoderCtx(ctx, EncoderBreakReason::MaskBoundary);

    id<MTLTexture> dst = ctx.full;
    const double dstW = (double)dst.width;
    const double dstH = (double)dst.height;
    const double orthoW = (double)ctx.orthoSafe.x;
    const double orthoH = (double)ctx.orthoSafe.y;
    if (dstW <= 0.0 || dstH <= 0.0 || orthoW <= 0.0 || orthoH <= 0.0) {
        return false;
    }

    const double pxScaleX = dstW / orthoW;
    const double pxScaleY = dstH / orthoH;
    const glm::vec2 viewportTopLeft =
        scenePointToVisibleViewport(ctx, sceneTopLeftPx);
    const double composeRectX = (double)viewportTopLeft.x * pxScaleX;
    const double composeRectY = (double)viewportTopLeft.y * pxScaleY;
    const double composeRectW = (double)composeSizePx.x * pxScaleX;
    const double composeRectH = (double)composeSizePx.y * pxScaleY;
    if (composeRectW <= 0.0 || composeRectH <= 0.0) return false;

    const bool identityTransform =
        std::abs(rotRadiansZ) < 1e-5f &&
        std::abs(scaleXY.x - 1.0f) < 1e-4f &&
        std::abs(scaleXY.y - 1.0f) < 1e-4f;

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = dst;
    rp.colorAttachments[0].loadAction =
        ctx.fullKnownEmpty ? MTLLoadActionClear : MTLLoadActionLoad;
    rp.colorAttachments[0].clearColor = ctx.finalSceneClear.value_or(
        MTLClearColorMake(0.0, 0.0, 0.0, 0.0));
    if (dst.sampleCount > 1) {
        id<MTLTexture> resolveTex = nil;
        if (dst == ctx.fullPrimary) {
            resolveTex = m_rts.getResolveTexture("_rt_FullFrameBuffer");
        } else if (dst == ctx.fullSecondary) {
            resolveTex = m_rts.getResolveTexture("_rt_FullFrameBuffer_Copy");
        }
        if (resolveTex && resolveTex != dst) {
            rp.colorAttachments[0].resolveTexture = resolveTex;
            rp.colorAttachments[0].storeAction =
                MTLStoreActionStoreAndMultisampleResolve;
        } else {
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        }
    } else {
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    }

    id<MTLRenderCommandEncoder> enc =
        [ctx.cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) return false;
    ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Compose);
    enc.label = @"maskedEffectBoundaryReconstructFlush";
    [enc setViewport:MTLViewport{0.0, 0.0, dstW, dstH, 0.0, 1.0}];

    const uint8_t encSamples =
        (uint8_t)std::max<NSUInteger>(1u, dst.sampleCount);
    id<MTLRenderPipelineState> pso = m_pso.pipeline(
        Metal::ShaderKind::MaskedEffectReconstruct, 0,
        Metal::BlendMode::Translucent, encSamples,
        /*hasMotionOutput*/ false,
        /*useXformQuadVS*/ !identityTransform);
    if (!pso) {
        sLog.error("[MaskBoundaryReconstructPassthrough] no fused flush pipeline");
        [enc endEncoding];
        ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
        return false;
    }
    [enc setRenderPipelineState:pso];

    FragmentUniforms u{
        ctx.timeSeconds,
        vector_float2{(float)dstW, (float)dstH},
        0.0f,
        vector_float2{1.0f, 1.0f},
        vector_float2{0.0f, 0.0f},
    };
    u.bloomParams0.z = source.maskUvMax.x;
    u.bloomParams0.w = source.maskUvMax.y;

    NSUInteger vertexCount = 3;
    if (identityTransform) {
        const int scX =
            std::clamp((int)std::floor(composeRectX), 0, (int)dstW);
        const int scY =
            std::clamp((int)std::floor(composeRectY), 0, (int)dstH);
        const int scRight = std::clamp(
            (int)std::ceil(composeRectX + composeRectW), 0, (int)dstW);
        const int scBottom = std::clamp(
            (int)std::ceil(composeRectY + composeRectH), 0, (int)dstH);
        const int scW = scRight - scX;
        const int scH = scBottom - scY;
        if (scW <= 0 || scH <= 0) {
            [enc endEncoding];
            ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);
            return false;
        }
        [enc setScissorRect:MTLScissorRect{
            (NSUInteger)scX, (NSUInteger)scY,
            (NSUInteger)scW, (NSUInteger)scH}];
        u.uvScale = vector_float2{
            (float)(dstW / composeRectW),
            (float)(dstH / composeRectH)};
        u.uvOffset = vector_float2{
            (float)(-composeRectX / composeRectW),
            (float)(-composeRectY / composeRectH)};
    } else {
        const double centerXPx = composeRectX + composeRectW * 0.5;
        const double centerYPx = composeRectY + composeRectH * 0.5;
        const float effRot = -rotRadiansZ;
        u.posScale = vector_float2{
            (float)(composeRectW / dstW * (double)scaleXY.x),
            (float)(composeRectH / dstH * (double)scaleXY.y)};
        u.posOffset = vector_float2{
            (float)(2.0 * centerXPx / dstW - 1.0),
            (float)(1.0 - 2.0 * centerYPx / dstH)};
        u.posRotCS = vector_float2{std::cos(effRot), std::sin(effRot)};
        vertexCount = 6;
    }

    [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
    [enc setFragmentTexture:source.baseTexture atIndex:0];
    [enc setFragmentTexture:source.effectTexture atIndex:1];
    [enc setFragmentTexture:source.maskTexture atIndex:2];
    [enc setFragmentSamplerState:m_samplerClamp atIndex:0];
    m_rts.noteTextureRead(source.baseTexture, "compose.masked_reconstruct.base");
    m_rts.noteTextureRead(source.effectTexture, "compose.masked_reconstruct.effect");
    m_rts.noteTextureRead(source.maskTexture, "compose.masked_reconstruct.mask");
    m_rts.noteTextureWrite(dst, "compose.masked_reconstruct.flush");
    [enc drawPrimitives:MTLPrimitiveTypeTriangle
            vertexStart:0
            vertexCount:vertexCount];
    [enc endEncoding];
    ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Compose);

    ctx.frameStats.renderEncoders++;
    ctx.frameStats.effectEncoders++;
    ctx.frameStats.composeFlushEncoders++;
    ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Compose);
    ctx.fullKnownEmpty = false;
    invalidateFullPingPongSyncCtx(ctx);
    ctx.writtenRTs.insert((__bridge const void*)dst);
    return true;
}

void SceneRenderer::colorBlendComposeLayerToSceneCtx(
    RenderFrameContext& ctx,
    id<MTLTexture> composeRT,
    const glm::vec2& sceneTopLeftPx,
    const glm::vec2& composeSizePx,
    float rotRadiansZ,
    glm::vec2 scaleXY,
    int colorBlendMode)
{
    if (!composeRT || !ctx.full || !ctx.cmd || !m_we || colorBlendMode <= 0) return;

    id<MTLTexture> dst = ctx.full;
    const double dstW = (double)dst.width;
    const double dstH = (double)dst.height;
    if (dstW <= 0.0 || dstH <= 0.0) return;

    const double orthoW = (double)ctx.orthoSafe.x;
    const double orthoH = (double)ctx.orthoSafe.y;
    if (orthoW <= 0.0 || orthoH <= 0.0) return;

    const double pxScaleX = dstW / orthoW;
    const double pxScaleY = dstH / orthoH;
    const glm::vec2 viewportTopLeft = scenePointToVisibleViewport(ctx, sceneTopLeftPx);
    const double composeRectX = (double)viewportTopLeft.x * pxScaleX;
    const double composeRectY = (double)viewportTopLeft.y * pxScaleY;
    const double composeRectW = (double)composeSizePx.x * pxScaleX;
    const double composeRectH = (double)composeSizePx.y * pxScaleY;
    if (composeRectW <= 0.0 || composeRectH <= 0.0) return;

    const double centerXPx = composeRectX + composeRectW * 0.5;
    const double centerYPx = composeRectY + composeRectH * 0.5;
    const float ndcCenterX = (float)(2.0 * centerXPx / dstW - 1.0);
    const float ndcCenterY = (float)(1.0 - 2.0 * centerYPx / dstH);
    const float ndcHalfX = (float)(composeRectW / dstW * (double)scaleXY.x);
    const float ndcHalfY = (float)(composeRectH / dstH * (double)scaleXY.y);
    const float effRot = -rotRadiansZ;
    const float c = std::cos(effRot);
    const float s = std::sin(effRot);
    auto corner = [&](float x, float y) -> glm::vec3 {
        const float sx = x * ndcHalfX;
        const float sy = y * ndcHalfY;
        return glm::vec3(c * sx - s * sy + ndcCenterX,
                         s * sx + c * sy + ndcCenterY,
                         0.0f);
    };

    const glm::vec3 tl = corner(-1.0f, 1.0f);
    const glm::vec3 bl = corner(-1.0f, -1.0f);
    const glm::vec3 tr = corner(1.0f, 1.0f);
    const glm::vec3 br = corner(1.0f, -1.0f);
    std::array<WEQuadVertex, 6> clipQuadVertices = {
        makeWEQuadVertex(tl, 0.0f, 0.0f),
        makeWEQuadVertex(bl, 0.0f, 1.0f),
        makeWEQuadVertex(tr, 1.0f, 0.0f),
        makeWEQuadVertex(tr, 1.0f, 0.0f),
        makeWEQuadVertex(bl, 0.0f, 1.0f),
        makeWEQuadVertex(br, 1.0f, 1.0f),
    };
    std::optional<MTLScissorRect> scissor = scissorFromClipQuad(clipQuadVertices, dst);

    flushPendingColorBlendBatchCtx(ctx);

    PendingColorBlendComposite pending;
    pending.current = composeRT;
    pending.objectAlpha = 1.0f;
    pending.objectColor4 = glm::vec4(1.0f);
    pending.clipQuadVertices = clipQuadVertices;
    pending.scissor = scissor;
    pending.colorBlendMode = colorBlendMode;
    ctx.pendingColorBlendBatch.push_back(std::move(pending));
    ctx.pendingColorBlendBatchUnionScissor = scissor;
    flushPendingColorBlendBatchCtx(ctx);
}

void SceneRenderer::compositeComposeMotionToTemporalCtx(
    RenderFrameContext& ctx,
    id<MTLTexture> composeMotion,
    id<MTLTexture> composeCoverage,
    const glm::vec2& sceneTopLeftPx,
    const glm::vec2& composeSizePx,
    float rotRadiansZ,
    glm::vec2 scaleXY)
{
    id<MTLTexture> motionTarget = ctx.temporalMotionTexture;
    if (!ctx.shaderMotionOutputEnabled || !composeMotion || !motionTarget || !ctx.cmd) return;
    if (composeMotion.sampleCount != 1 || motionTarget.sampleCount != 1) return;
    if (composeMotion.pixelFormat != MTLPixelFormatRG16Float ||
        motionTarget.pixelFormat != MTLPixelFormatRG16Float) {
        return;
    }
    const bool useCoverageMask =
        composeCoverage &&
        composeCoverage.sampleCount == 1 &&
        composeCoverage.width == composeMotion.width &&
        composeCoverage.height == composeMotion.height;
    const float coverageMode =
        useCoverageMask
            ? (composeCoverage.pixelFormat == MTLPixelFormatR8Unorm ? 2.0f : 1.0f)
            : 0.0f;
    if (!envFlag("SCENE_SHADER_MOTION_COMPOSE_COPY", true)) {
        if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
            static bool s_loggedComposeMotionCopyDisabled = false;
            if (!s_loggedComposeMotionCopyDisabled) {
                s_loggedComposeMotionCopyDisabled = true;
                sLog.out("[WE-Motion] compose_motion_copy_disabled");
            }
        }
        return;
    }

    const bool identityTransform =
        std::abs(rotRadiansZ) < 1e-5f &&
        std::abs(scaleXY.x - 1.0f) < 1e-4f &&
        std::abs(scaleXY.y - 1.0f) < 1e-4f;
    if (!identityTransform) {
        ctx.shaderMotionUnsupportedTemporalThisFrame = true;
        if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
            static std::unordered_set<int> s_loggedTransformReset;
            const int ownerId = ctx.activeComposeLayer.has_value()
                ? ctx.activeComposeLayer->composeOwnerId
                : -1;
            if (s_loggedTransformReset.insert(ownerId).second) {
                sLog.out("[WE-Motion] compose_motion_transform_reset owner=", ownerId);
            }
        }
        return;
    }

    const double targetW = (double)motionTarget.width;
    const double targetH = (double)motionTarget.height;
    const double orthoW = (double)ctx.orthoSafe.x;
    const double orthoH = (double)ctx.orthoSafe.y;
    if (targetW <= 0.0 || targetH <= 0.0 || orthoW <= 0.0 || orthoH <= 0.0) return;

    const double pxScaleX = targetW / orthoW;
    const double pxScaleY = targetH / orthoH;
    const glm::vec2 viewportTopLeft = scenePointToVisibleViewport(ctx, sceneTopLeftPx);
    const double rectX = (double)viewportTopLeft.x * pxScaleX;
    const double rectY = (double)viewportTopLeft.y * pxScaleY;
    const double rectW = (double)composeSizePx.x * pxScaleX;
    const double rectH = (double)composeSizePx.y * pxScaleY;
    if (rectW <= 0.0 || rectH <= 0.0) return;

    const auto vertices = makeWEPassSubrectVertices(
        glm::vec2((float)targetW, (float)targetH),
        glm::vec2((float)rectX, (float)rectY),
        glm::vec2((float)rectW, (float)rectH));
    std::optional<MTLScissorRect> motionScissor =
        scissorFromClipQuad(vertices, motionTarget);
    if (!motionScissor.has_value() ||
        motionScissor->width == 0 || motionScissor->height == 0) {
        return;
    }

    const bool forceMotionCopy =
        envFlag("SCENE_SHADER_MOTION_COPY_FORCE", false);
    const bool debugMotionCopyUv =
        envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_UV", false);
    const bool debugMotionCopySource =
        envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_SOURCE", false);
    const bool debugMotionCopySourceRead =
        envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_SOURCE_READ", false);
    const bool debugMotionCopyTexSize =
        envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_TEXSIZE", false);
    const bool debugMotionCopyOccupancy =
        envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_OCCUPANCY", false);
	    const bool noMotionCopyDiscard =
	        envFlag("SCENE_SHADER_MOTION_COPY_NO_DISCARD", false);
	    const bool forceCoveredZeroDiscard =
	        envFlag("SCENE_SHADER_MOTION_COPY_DISCARD_COVERED_ZERO", false);
	    const bool discardZeroMotion =
	        !noMotionCopyDiscard &&
	        (!useCoverageMask || forceCoveredZeroDiscard);
	    std::array<float, 4> motionParams{{
	        (float)(rectW / std::max(1.0, (double)composeMotion.width)),
	        (float)(rectH / std::max(1.0, (double)composeMotion.height)),
	        coverageMode,
	        discardZeroMotion ? 1.0f : 0.0f,
	    }};
    if (debugMotionCopySourceRead) {
        motionParams = {{256.0f, 256.0f, 0.0f, -6.0f}};
    } else if (debugMotionCopyOccupancy) {
        motionParams = {{1.0e-8f, 0.0f, 0.0f, -5.0f}};
    } else if (debugMotionCopyTexSize) {
        motionParams = {{2048.0f, 2048.0f, 0.0f, -4.0f}};
    } else if (debugMotionCopySource) {
        motionParams = {{256.0f, 256.0f, 0.0f, -3.0f}};
    } else if (debugMotionCopyUv) {
        motionParams = {{1.0f, 1.0f, 0.0f, -2.0f}};
    } else if (forceMotionCopy) {
        motionParams = {{32.0f, 16.0f, 0.0f, -1.0f}};
    }
    const bool emitComposeReactiveMask =
        useCoverageMask &&
        ctx.temporalReactiveMaskTexture &&
        ctx.temporalReactiveMaskTexture.sampleCount == 1 &&
        ctx.temporalReactiveMaskTexture.pixelFormat == MTLPixelFormatR8Unorm &&
        envFlag("SCENE_METALFX_REACTIVE_MASK_FROM_COMPOSE_COVERAGE", false);
    const bool motionDumpActive = envFlag("SCENE_SHADER_MOTION_DUMP", false);
    const bool motionCopyDebugActive =
        (motionDumpActive &&
         !envFlag("SCENE_SHADER_MOTION_DUMP_ALLOW_BATCH", false)) ||
        forceMotionCopy ||
        debugMotionCopyUv ||
        debugMotionCopySource ||
        debugMotionCopySourceRead ||
        debugMotionCopyTexSize ||
        debugMotionCopyOccupancy;
    const bool queueTemporalMotionCopy =
        (envFlag("SCENE_SHADER_MOTION_DEFER_TEMPORAL_COPIES", false) ||
         ctx.objectDepthGeometryOutputEnabled) &&
        !emitComposeReactiveMask &&
        !motionCopyDebugActive;
    if (queueTemporalMotionCopy) {
        PendingShaderMotionComposite pending;
        pending.localMotion = composeMotion;
        pending.localCoverage = useCoverageMask ? composeCoverage : composeMotion;
        pending.vertices = vertices;
        pending.scissor = motionScissor;
        pending.params = motionParams;
        if (ctx.activeComposeLayer.has_value() && ctx.scene) {
            const int ownerIndex =
                ctx.activeComposeLayer->composeOwnerIndex;
            if (ownerIndex >= 0 &&
                static_cast<std::size_t>(ownerIndex) <
                    ctx.scene->objects.size()) {
                const auto& owner = ctx.scene->objects[
                    static_cast<std::size_t>(ownerIndex)];
                pending.depthOwnershipObjectId = owner.id;
                pending.depthOwnershipSceneIndex = owner.sceneIndex;
            }
        }
        ctx.pendingTemporalMotionComposites.push_back(std::move(pending));
        ctx.frameStats.shaderMotionTemporalQueuedComposites++;
        if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
            static std::unordered_set<std::string> s_loggedQueuedComposeMotionComposite;
            const std::string key =
                std::to_string((int)composeMotion.width) + "x" +
                std::to_string((int)composeMotion.height) + "->" +
                std::to_string((int)motionTarget.width) + "x" +
                std::to_string((int)motionTarget.height);
            if (s_loggedQueuedComposeMotionComposite.insert(key).second) {
                sLog.out("[WE-Motion] compose_motion_composite_queued local=",
                         (int)composeMotion.width, "x", (int)composeMotion.height,
                         " target=", (int)motionTarget.width, "x", (int)motionTarget.height,
                         " coverage=", useCoverageMask ? 1 : 0,
                         " coverage_mode=", coverageMode,
                         " discard_zero=", discardZeroMotion ? 1 : 0,
                         " rect=", (int)std::lround(rectX), ",", (int)std::lround(rectY),
                         " ", (int)std::lround(rectW), "x", (int)std::lround(rectH),
                         " scissor=", motionScissor->x, ",", motionScissor->y,
                         " ", motionScissor->width, "x", motionScissor->height);
            }
        }
        return;
    }

    if (ctx.objectDepthGeometryOutputEnabled) {
        ctx.invalidateObjectMotionObservation(
            "unretained-compose-motion",
            ctx.activeComposeLayer.has_value()
                ? ctx.activeComposeLayer->composeOwnerId
                : -1);
    }

    id<MTLRenderPipelineState> pso =
        m_pso.pipeline(Metal::ShaderKind::MotionCopy,
                       0,
                       Metal::BlendMode::Disabled,
                       1);
    if (!pso) return;

    endSceneEncoderCtx(ctx, EncoderBreakReason::MotionBoundary);
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = motionTarget;
    const bool clearTemporalMotionOnThisPass = ctx.temporalMotionTextureNeedsClear;
    rp.colorAttachments[0].loadAction =
        clearTemporalMotionOnThisPass ? MTLLoadActionClear : MTLLoadActionLoad;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    id<MTLRenderCommandEncoder> enc = [ctx.cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) return;
    enc.label = @"composeShaderMotionComposite";
    ctx.frameStats.renderEncoders++;
    ctx.frameStats.otherEncoders++;
    ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Motion);
    ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Motion);
    bindViewportAndScissor(enc, motionTarget, motionScissor, nullptr);
    [enc setRenderPipelineState:pso];
    [enc setVertexBytes:vertices.data()
                 length:sizeof(WEQuadVertex) * vertices.size()
                atIndex:0];
    [enc setFragmentBytes:motionParams.data()
                    length:sizeof(float) * motionParams.size()
                   atIndex:0];
    [enc setFragmentTexture:composeMotion atIndex:0];
    [enc setFragmentTexture:(useCoverageMask ? composeCoverage : composeMotion) atIndex:1];
    [enc setFragmentSamplerState:m_samplerClamp atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    [enc endEncoding];
    ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Motion);
    if (clearTemporalMotionOnThisPass) {
        ctx.temporalMotionTextureNeedsClear = false;
    }
    if (emitComposeReactiveMask) {
        id<MTLRenderPipelineState> coveragePso =
            m_pso.pipeline(Metal::ShaderKind::MotionCoverage,
                           0,
                           Metal::BlendMode::Maximum,
                           1);
        if (coveragePso) {
            MTLRenderPassDescriptor* rrp = [MTLRenderPassDescriptor renderPassDescriptor];
            rrp.colorAttachments[0].texture = ctx.temporalReactiveMaskTexture;
            rrp.colorAttachments[0].loadAction = MTLLoadActionLoad;
            rrp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> renc = [ctx.cmd renderCommandEncoderWithDescriptor:rrp];
            if (renc) {
                renc.label = @"composeShaderMotionReactiveComposite";
                ctx.frameStats.renderEncoders++;
                ctx.frameStats.otherEncoders++;
                ctx.encoderBoundaryStats.noteLegacyStandalone(
                    StandaloneEncoderSource::Motion);
                ctx.encoderBoundaryStats.noteStandaloneOpen(
                    StandaloneEncoderSource::Motion);
                bindViewportAndScissor(renc, ctx.temporalReactiveMaskTexture, motionScissor, nullptr);
                [renc setRenderPipelineState:coveragePso];
                [renc setVertexBytes:vertices.data()
                               length:sizeof(WEQuadVertex) * vertices.size()
                              atIndex:0];
                std::array<float, 4> coverageParams{{1.0f, 1.0f, coverageMode, 0.0f}};
                [renc setFragmentBytes:coverageParams.data()
                                 length:sizeof(float) * coverageParams.size()
                                atIndex:0];
                [renc setFragmentTexture:composeCoverage atIndex:0];
                [renc setFragmentSamplerState:m_samplerClamp atIndex:0];
                [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                [renc endEncoding];
                ctx.encoderBoundaryStats.noteStandaloneClose(
                    StandaloneEncoderSource::Motion);
            }
        }
    }
    const std::string composeMotionLabel =
        composeMotion.label ? std::string([composeMotion.label UTF8String]) : std::string("compose_motion");
    scheduleMotionVectorDump(ctx.cmd, composeMotion,
                             "compose_copy_source_" + composeMotionLabel);
    if (useCoverageMask) {
        scheduleCoverageDump(ctx.cmd, composeCoverage,
                             "compose_copy_coverage_" + composeMotionLabel);
    }
    scheduleMotionVectorDump(ctx.cmd, motionTarget,
                             "compose_copy_target_" + composeMotionLabel);
    if (emitComposeReactiveMask) {
        scheduleCoverageDump(ctx.cmd, ctx.temporalReactiveMaskTexture,
                             "compose_copy_reactive_" + composeMotionLabel);
    }

    if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
        static std::unordered_set<std::string> s_loggedComposeMotionComposite;
        const std::string key =
            std::to_string((int)composeMotion.width) + "x" +
            std::to_string((int)composeMotion.height) + "->" +
            std::to_string((int)motionTarget.width) + "x" +
            std::to_string((int)motionTarget.height);
        if (s_loggedComposeMotionComposite.insert(key).second) {
	            sLog.out("[WE-Motion] compose_motion_composite local=",
	                     (int)composeMotion.width, "x", (int)composeMotion.height,
	                     " target=", (int)motionTarget.width, "x", (int)motionTarget.height,
	                     " coverage=", useCoverageMask ? 1 : 0,
	                     " coverage_mode=", coverageMode,
	                     " discard_zero=", discardZeroMotion ? 1 : 0,
	                     " rect=", (int)std::lround(rectX), ",", (int)std::lround(rectY),
                     " ", (int)std::lround(rectW), "x", (int)std::lround(rectH),
                     " scissor=", motionScissor->x, ",", motionScissor->y,
                     " ", motionScissor->width, "x", motionScissor->height);
        }
    }
}

} // namespace SceneRuntime
