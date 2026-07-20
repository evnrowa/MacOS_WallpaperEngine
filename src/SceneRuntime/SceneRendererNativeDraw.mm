// SceneRendererNativeDraw.mm — Native fullscreen draw helpers extracted from SceneRendererDraw.mm.
#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#import <Foundation/Foundation.h>

#include "Assets/TextureLoader.h"
#include "Metal/RenderTargetPool.h"
#include "ScissorViewportUtils.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <optional>

namespace SceneRuntime {

bool SceneRenderer::drawFullscreen(id<MTLCommandBuffer> cmd,
                                  id<MTLTexture> dst,
                                  const std::array<id<MTLTexture>, 16>& textures,
                                  Metal::ShaderKind kind,
                                  Metal::ComboMask comboMask,
                                  Metal::BlendMode blend,
                                  const FragmentUniforms& uniforms,
                                  std::optional<MTLScissorRect> scissor,
                                  bool preserveDestination,
                                  bool destinationKnownEmpty,
                                  std::optional<MTLClearColor> clearColor,
                                  const char* debugLabel,
                                  EncoderBoundaryStats* boundaryStats,
                                  StandaloneEncoderSource source) {
    if (!cmd || !dst || !textures[0]) return false;

    // Ensure predictable bindings across passes.
    std::array<id<MTLTexture>, 16> texSlots = textures;

    // Our minimal Metal shaders for these effects expect a mask in texture(1).
    // If the scene doesn't provide one, default to black (=no effect) to avoid
    // full-screen animation when mask resources are missing.
    if ((kind == Metal::ShaderKind::WaterWaves || kind == Metal::ShaderKind::FoliageSway) && !texSlots[1]) {
        const char* forceFullMask = ::getenv("SCENE_FORCE_FULL_EFFECT");
        if (forceFullMask && forceFullMask[0] == '1' && forceFullMask[1] == '\0') {
            texSlots[1] = m_textures.whiteTexture();
        } else {
            texSlots[1] = m_textures.blackTexture();
        }
    }

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = dst;
    const bool needsBlendLoad = (blend == Metal::BlendMode::Translucent) || (blend == Metal::BlendMode::Additive);
    const bool fullOverwriteNoDiscard =
        scissorCoversTarget(scissor, dst.width, dst.height) &&
        kind != Metal::ShaderKind::Particles;
    rp.colorAttachments[0].loadAction = colorLoadActionForDraw(
        preserveDestination, needsBlendLoad, destinationKnownEmpty, fullOverwriteNoDiscard);
    if (clearColor.has_value()) {
        rp.colorAttachments[0].clearColor = *clearColor;
    } else {
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    }
    // MSAA dst: populate pool's resolve sibling on endEncoding so
    // downstream samplers see up-to-date content.  Only scene-FB RTs
    // have a registered resolve sibling; other MSAA RTs (if any) just
    // store samples.
    if (dst.sampleCount > 1) {
        id<MTLTexture> resolveTex = nil;
        if (dst == m_rts.getTexture("_rt_FullFrameBuffer")) {
            resolveTex = m_rts.getResolveTexture("_rt_FullFrameBuffer");
        } else if (dst == m_rts.getTexture("_rt_FullFrameBuffer_Copy")) {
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

    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) return false;
    if (boundaryStats) boundaryStats->noteStandaloneOpen(source);
    if (debugLabel && debugLabel[0]) {
        enc.label = [NSString stringWithFormat:@"drawFullscreen/%s", debugLabel];
    } else {
        enc.label = @"drawFullscreen";
    }
    EncoderBindings bindings;
    bindings.reset();
    const bool drew = drawFullscreenIntoEncoder(
        enc, dst, texSlots, kind, comboMask, blend, uniforms, scissor, &bindings);
    [enc endEncoding];
    if (boundaryStats) boundaryStats->noteStandaloneClose(source);
    return drew;
}

bool SceneRenderer::drawFullscreenIntoEncoder(id<MTLRenderCommandEncoder> enc,
                                             id<MTLTexture> dst,
                                             const std::array<id<MTLTexture>, 16>& textures,
                                             Metal::ShaderKind kind,
                                             Metal::ComboMask comboMask,
                                             Metal::BlendMode blend,
                                             const FragmentUniforms& uniforms,
                                             std::optional<MTLScissorRect> scissor,
                                             EncoderBindings* bindings) {
    if (!enc || !textures[0] || !dst) return false;
    if (bindings && !bindings->valid) bindings->reset();

    bindViewportAndScissor(enc, dst, scissor, bindings);

    const uint8_t drawSampleCount = (uint8_t)std::max<NSUInteger>(1u, dst.sampleCount);
    id<MTLRenderPipelineState> pso = m_pso.pipeline(kind, comboMask, blend, drawSampleCount);
    if (!pso) return false;
    m_rts.noteTextureWrite(dst, "builtin.draw");
    if (!bindings || bindings->pipelineState != pso) {
        [enc setRenderPipelineState:pso];
        if (bindings) bindings->pipelineState = pso;
    }

    if (!bindings || shouldBindBytes(*bindings, true, 0, &uniforms, sizeof(FragmentUniforms))) {
        [enc setVertexBytes:&uniforms length:sizeof(FragmentUniforms) atIndex:0];
    }
    if (!bindings || shouldBindBytes(*bindings, false, 0, &uniforms, sizeof(FragmentUniforms))) {
        [enc setFragmentBytes:&uniforms length:sizeof(FragmentUniforms) atIndex:0];
    }

    auto bindTexture = [&](uint8_t index, id<MTLTexture> tex) {
        m_rts.noteTextureRead(tex, "builtin.sample");
        if (bindings && index < EncoderBindings::kMaxFragmentTextures) {
            if (bindings->fsTextures[index] == tex) return;
            bindings->fsTextures[index] = tex;
        }
        [enc setFragmentTexture:tex atIndex:index];
    };

    auto bindSampler = [&](uint8_t index, id<MTLSamplerState> sampler) {
        if (bindings && index < EncoderBindings::kMaxFragmentTextures) {
            if (bindings->fsSamplers[index] == sampler) return;
            bindings->fsSamplers[index] = sampler;
        }
        [enc setFragmentSamplerState:sampler atIndex:index];
    };

    // Bind only the textures actually used by the shader kind to avoid redundant bindings.
    switch (kind) {
        case Metal::ShaderKind::WaterWaves:
        case Metal::ShaderKind::FoliageSway:
            bindTexture(0, textures[0]);
            bindTexture(1, textures[1]);
            break;
        case Metal::ShaderKind::ImageSample:
        case Metal::ShaderKind::Copy:
        case Metal::ShaderKind::CopyRGBAlphaZero:
        case Metal::ShaderKind::BloomDownsample:
        case Metal::ShaderKind::BloomBlurHorizontal:
        case Metal::ShaderKind::BloomBlurVertical:
        case Metal::ShaderKind::MaskAlpha:
        case Metal::ShaderKind::MaskFoliageNear:
        case Metal::ShaderKind::MaskFoliageFar:
        case Metal::ShaderKind::MaskWater:
        default:
            bindTexture(0, textures[0]);
            break;
        case Metal::ShaderKind::BloomComposite:
            bindTexture(0, textures[0]);
            bindTexture(1, textures[1]);
            break;
        case Metal::ShaderKind::MaskedEffectReconstruct:
            bindTexture(0, textures[0]);
            bindTexture(1, textures[1]);
            bindTexture(2, textures[2]);
            break;
    }

    const bool bloomPass =
        kind == Metal::ShaderKind::BloomDownsample ||
        kind == Metal::ShaderKind::BloomBlurHorizontal ||
        kind == Metal::ShaderKind::BloomBlurVertical ||
        kind == Metal::ShaderKind::BloomComposite;
    bindSampler(0, bloomPass && m_samplerBloom ? m_samplerBloom : m_sampler);

    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    return true;
}

} // namespace SceneRuntime
