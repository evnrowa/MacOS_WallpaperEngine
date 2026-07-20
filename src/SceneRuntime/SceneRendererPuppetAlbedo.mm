// SceneRendererPuppetAlbedo.mm - puppet albedo render route extracted from SceneRendererImageObject.mm.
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

bool puppetAlbedoAlphaTestEnabled(Assets::TextureLoader& textures,
                                  const std::string& baseTextureName) {
    // Enable PUPPET_ALBEDO_ALPHATEST for the puppet albedo pass only
    // on block-compressed textures.
    // Many puppet base textures are DXT5-compressed (Long Island
    // 0-树.tex is format=4 DXT5), whose decompression produces
    // semi-transparent "halo" alpha (~0.5-0.7) in interior
    // regions the artist intended to be fully transparent.  When
    // overlapping mesh triangles write these halos into the
    // albedo RT via Normal alpha blending, the RT accumulates
    // alpha to ~0.8-0.9; during final composite that accumulated
    // alpha darkens the sky visible through the canopy gaps.
    //
    // ALPHATOCOVERAGE (the shader's built-in sharpening +
    // discard<0.5 path) doesn't help here: the halos are a flat
    // ~0.57 region (fwidth ≈ 0) which the sharpening formula
    // promotes to fully opaque.  A hard cutoff above the DXT5
    // halo plateau is what's actually needed.
    //
    // Do not apply it to uncompressed/ImageIO-decoded character art:
    // hard thresholding those soft edges causes temporal shimmer on
    // animated puppets.
    static const bool kDisableAlphaTest = []() {
        const char* s = ::getenv("SCENE_PUPPET_DISABLE_ALPHATEST");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    static const bool kForceAlphaTest = []() {
        const char* s = ::getenv("SCENE_PUPPET_FORCE_ALPHATEST");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    const auto isCompressedAlphaTexture = [](int fmt) {
        return fmt == 4 ||  // TextureFormat_DXT5
               fmt == 6 ||  // TextureFormat_DXT3
               fmt == 7 ||  // TextureFormat_DXT1
               fmt == 12;   // TextureFormat_BC7
    };
    bool shouldAlphaTest = kForceAlphaTest;
    if (!shouldAlphaTest) {
        if (const auto fmt = textures.texFormat(baseTextureName)) {
            shouldAlphaTest = isCompressedAlphaTexture(*fmt);
        }
    }
    return !kDisableAlphaTest && shouldAlphaTest;
}

void dumpPuppetAlbedoIfRequested(id<MTLCommandBuffer> cmd,
                                 int objectId,
                                 id<MTLTexture> dumpSrc) {
    // SCENE_DUMP_ALBEDO=<objectId> — one-shot PNG of the sampleable albedo RT.
    static const int kDumpAlbedoObjId = []() {
        const char* s = ::getenv("SCENE_DUMP_ALBEDO");
        if (!s || !s[0]) return -1;
        try { return std::stoi(std::string(s)); } catch (...) { return -1; }
    }();
    static std::unordered_set<int> s_dumpedAlbedo;
    if (kDumpAlbedoObjId < 0 || objectId != kDumpAlbedoObjId ||
        !dumpSrc || !s_dumpedAlbedo.insert(objectId).second) {
        return;
    }

    const NSUInteger w = dumpSrc.width;
    const NSUInteger h = dumpSrc.height;
    if (w == 0 || h == 0) return;

    MTLTextureDescriptor* sdesc = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:dumpSrc.pixelFormat
                                     width:w
                                    height:h
                                 mipmapped:NO];
    sdesc.storageMode = MTLStorageModeShared;
    sdesc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> staging = [dumpSrc.device newTextureWithDescriptor:sdesc];
    id<MTLBlitCommandEncoder> be = [cmd blitCommandEncoder];
    [be copyFromTexture:dumpSrc sourceSlice:0 sourceLevel:0
            sourceOrigin:MTLOriginMake(0, 0, 0)
              sourceSize:MTLSizeMake(w, h, 1)
               toTexture:staging destinationSlice:0
        destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0)];
    [be endEncoding];
    const int dumpObjId = objectId;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer> _) {
        const NSUInteger bpr = w * 4;
        NSMutableData* buf = [NSMutableData dataWithLength:bpr * h];
        [staging getBytes:buf.mutableBytes bytesPerRow:bpr
               fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGBitmapInfo info =
            kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaPremultipliedFirst;
        CGContextRef bitmap =
            CGBitmapContextCreate(buf.mutableBytes, w, h, 8, bpr, cs, info);
        CGColorSpaceRelease(cs);
        if (!bitmap) return;
        CGImageRef img = CGBitmapContextCreateImage(bitmap);
        CGContextRelease(bitmap);
        if (!img) return;
        NSString* outPath =
            [NSString stringWithFormat:@"/tmp/scene_albedo_%d.png", dumpObjId];
        NSURL* url = [NSURL fileURLWithPath:outPath];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
            (__bridge CFURLRef)url, kUTTypePNG, 1, NULL);
        if (dst) {
            CGImageDestinationAddImage(dst, img, NULL);
            CGImageDestinationFinalize(dst);
            CFRelease(dst);
            NSLog(@"[DumpAlbedo] wrote %@ (%lux%lu)",
                  outPath, (unsigned long)w, (unsigned long)h);
        }
        CGImageRelease(img);
    }];
}

} // namespace

void SceneRenderer::renderPuppetAlbedoRouteCtx(RenderFrameContext& ctx, const SceneObject& obj,
                                               ImageObjectRenderCursor& cur,
                                               PuppetRenderState& pstate,
                                               bool usePuppetFinalSkinning,
                                               const glm::vec2& objSize,
                                               const glm::vec2& puppetAlbedoPad,
                                               const std::string& baseTextureName) {
    // Per-object render-state aliases (cursor + puppet field-groups).
    auto& current = cur.current;
    auto& currentRtName = cur.currentRtName;
    auto& baseTexture = pstate.baseTexture;
    auto& puppetAlbedoMotionRT = pstate.puppetAlbedoMotionRT;
    auto& puppetAlbedoRendered = pstate.puppetAlbedoRendered;
    auto& puppetSkinning = pstate.puppetSkinning;

    // Re-aliased frame-context state used by the moved body.
    auto& scene = *ctx.scene;
    auto& assets = *ctx.assets;
    auto& cmd = ctx.cmd;
    auto& frameStats = ctx.frameStats;
    auto& writtenRTs = ctx.writtenRTs;
    auto& pendingColorBlendBatch = ctx.pendingColorBlendBatch;
    const auto& nearZ = ctx.nearZ;
    const auto& farZ = ctx.farZ;
    const float timeSeconds = ctx.timeSeconds;
    const bool signpostProfile = Metal::signpostProfileEnabled();

    // Thin wrapper lambdas the moved body calls (mirror renderImageObjectImpl).
    auto endSceneEncoder = [&]() {
        endSceneEncoderCtx(ctx, EncoderBreakReason::SubsystemBoundary);
    };
    auto flushPendingColorBlendBatch = [&]() { flushPendingColorBlendBatchCtx(ctx); };
    auto buildSamplerSlots = [&](const std::array<std::string, 16>& names) {
        return buildSamplerSlotsCtx(names);
    };
    auto applyPuppetCombos = [&](std::map<std::string, int>& combos) {
        applyPuppetCombosCtx(puppetSkinning, combos);
    };

    if (puppetSkinning.has_value() && !usePuppetFinalSkinning && m_we && baseTexture) {
        Metal::OptionalSignpostScope spPuppetAlbedo(signpostProfile, "image.puppet_albedo");
        // End any active scene encoder before creating the albedo RT encoder.
        if (!pendingColorBlendBatch.empty()) flushPendingColorBlendBatch();
        endSceneEncoder();

        const std::string albedoRtName = "_rt_imageLayerAlbedo_" + std::to_string(obj.id);

        // The raw animation extent can be unreliable when the .mdl stores
        // keyframes in a different coord space than the bone rest (observed:
        // fantasy SHIP reads ~1876 px, far exceeding the 87x78 texture).  The
        // shared helper clamps the pad to half the source extent and mirrors
        // the same basis into the final display quad above.
        const glm::vec2 puppetPad = puppetAlbedoPad;
        const int albedoW = std::max(1, (int)std::lround(objSize.x + 2.0f * puppetPad.x));
        const int albedoH = std::max(1, (int)std::lround(objSize.y + 2.0f * puppetPad.y));
        const float halfW = objSize.x * 0.5f + puppetPad.x;
        const float halfH = objSize.y * 0.5f + puppetPad.y;
        const PixelExtent albedoPhysical =
            forceScaledEffectExtent(ctx.resolution, albedoW, albedoH);
        scene.rts.create(albedoRtName);
        m_rts.configureExtent(
            albedoRtName,
            RenderTargetExtent{
                .physical = albedoPhysical,
                .logical = {albedoW, albedoH},
                .domain = (albedoPhysical.width < albedoW ||
                           albedoPhysical.height < albedoH)
                    ? RenderResolutionDomain::ObjectInternal
                    : RenderResolutionDomain::AuthoredExact,
                .uniformSemantic = ResolutionUniformSemantic::AuthoredLogical,
                .resolutionEpoch = ctx.resolution.epoch,
            });
        // NOTE: we DO NOT enable MSAA on the puppet albedo RT.  Empirical
        // testing shows the puppet mesh subdivision is too fine: most
        // pixels are covered by thin triangles that touch only 1-2 of 4
        // MSAA samples.  Resolve averages these partial-coverage samples
        // with the (0,0,0,0) clear color, producing a uniformly dim /
        // washed-out albedo (e.g. at 4x MSAA a fully-opaque leaf pixel
        // resolves to alpha=0.25 because only 1 of 4 samples was
        // covered).  For MSAA to work here we'd need the material shader
        // to output premultiplied alpha and a matching blend state —
        // deferred as future work.  The RenderTargetPool MSAA machinery
        // is in place; this call site just doesn't opt in.
        id<MTLTexture> albedoRT = m_rts.getTexture(albedoRtName);
        id<MTLTexture> albedoResolveRT = albedoRT;
        const bool albedoIsMSAA = false;

        if (albedoRT) {
            glm::mat4 albedoProj = glm::ortho(-halfW, halfW, -halfH, halfH, nearZ, farZ);
            glm::mat4 albedoDepthClip(1.0f);
            albedoDepthClip[2][2] = 0.5f;
            albedoDepthClip[3][2] = 0.5f;
            const glm::mat4 albedoMvp = albedoDepthClip * albedoProj;

            ScenePass albedoPass;
            albedoPass.shaderName = !obj.materialPasses.empty() && !obj.materialPasses[0].shaderName.empty()
                ? obj.materialPasses[0].shaderName : "genericimage2";
            albedoPass.type = PassType::Material;
            albedoPass.blending = WallpaperEngine::Data::Model::BlendingMode_Normal;

            std::array<id<MTLTexture>, 16> albedoTexSlots = {};
            std::array<std::string, 16> albedoTexNames = {};
            albedoTexSlots[0] = baseTexture;
            albedoTexNames[0] = baseTextureName;

            std::map<std::string, int> albedoCombos;
            applyPuppetCombos(albedoCombos);
            if (puppetAlbedoAlphaTestEnabled(m_textures, baseTextureName)) {
                albedoCombos["PUPPET_ALBEDO_ALPHATEST"] = 1;
            }
            const auto albedoSamplers = buildSamplerSlots(albedoTexNames);

            const bool puppetAlbedoMotionEnabled =
                ctx.shaderMotionOutputEnabled &&
                ctx.temporalMotionTexture != nil &&
                envFlag("SCENE_SHADER_MOTION_LOCAL_RTS", true) &&
                albedoRT.sampleCount == 1;
            id<MTLTexture> albedoMotionRT = nil;
            if (puppetAlbedoMotionEnabled) {
                const std::string motionRtName = "_rt_shaderMotion_" + albedoRtName;
                albedoMotionRT = ensureShaderMotionLocalTexture(m_device,
                                                                m_shaderMotionLocalTextures,
                                                                motionRtName,
                                                                albedoRT.width,
                                                                albedoRT.height);
                if (albedoMotionRT) {
                    const Metal::WEPipeline* motionPreflight =
                        m_we->get(albedoPass.shaderName,
                                  albedoCombos,
                                  assets,
                                  albedoRT.pixelFormat,
                                  (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Normal,
                                  std::nullopt,
                                  -1,
                                  1,
                                  true);
                    const bool motionWrites =
                        motionPreflight &&
                        motionPreflight->ok &&
                        motionPreflight->pso &&
                        motionPreflight->writesMotionOutput;
                    if (!motionWrites) {
                        albedoMotionRT = nil;
                    }
                }
            }

            m_activePuppetSkinning = &*puppetSkinning;
            if (puppetSkinTraceObjectId() >= 0 && obj.id == puppetSkinTraceObjectId()) {
                sLog.out("[PuppetSkinTrace] frame=", ctx.frameIndex,
                         " obj=", obj.id, " route=albedo");
            }
            const bool didRender = drawWEFullscreen(
                cmd, assets, scene, albedoPass, albedoRT,
                albedoTexSlots, &albedoTexNames, albedoSamplers, albedoCombos,
                std::optional<uint8_t>((uint8_t)WallpaperEngine::Data::Model::BlendingMode_Normal),
                1.0f, glm::vec4(1.0f),
                glm::mat4(1.0f),       // model = identity
                std::nullopt,           // viewProj
                albedoMvp,              // MVP
                std::nullopt,           // scissor
                std::nullopt,           // uvScale
                std::nullopt,           // uvOffset
                WEQuadSpace::Scene,     // ignored when SKINNING active
                std::nullopt,           // customVertices (puppet mesh via skinning)
                false,                  // preserveDestination
                true,                   // destinationKnownEmpty
                timeSeconds,
                &ctx.encoderBoundaryStats,
                StandaloneEncoderSource::Puppet,
                MTLClearColorMake(0.0, 0.0, 0.0, 0.0),
                std::nullopt,
                // MSAA resolve target (nil when single-sample): the
                // render pass will resolve the multisample content into
                // this texture, which downstream effect passes sample
                // via baseTexture.
                albedoIsMSAA ? albedoResolveRT : nil,
                albedoMotionRT,
                ctx.dtSeconds);
            m_activePuppetSkinning = nullptr;

            if (didRender) {
                // Downstream material/effect passes read the albedo RT
                // as a sampled texture, so when MSAA is on we must hand
                // them the RESOLVED single-sample texture rather than
                // the multisample target (the latter is not sampleable
                // in Metal).  albedoResolveRT aliases albedoRT when MSAA
                // is off.
                id<MTLTexture> sampleableAlbedo =
                    albedoIsMSAA ? albedoResolveRT : albedoRT;
                dumpPuppetAlbedoIfRequested(cmd, obj.id, sampleableAlbedo);
                current = sampleableAlbedo;
                currentRtName = albedoRtName;
                baseTexture = sampleableAlbedo;
                // Keep the original baseTextureName so that downstream
                // g_Texture0Resolution still reports the correct
                // real-vs-padded dimensions for the content.
                writtenRTs.insert((__bridge const void*)sampleableAlbedo);
                puppetAlbedoMotionRT = albedoMotionRT;
                // Clear puppetSkinning so subsequent material/effect passes
                // don't attempt to skin again — the albedo RT already contains
                // the deformed content.
                puppetSkinning.reset();
                puppetAlbedoRendered = true;
                frameStats.renderEncoders++;
                ctx.encoderBoundaryStats.noteLegacyStandalone(
                    StandaloneEncoderSource::Puppet);
            }
        }
    }
}

} // namespace SceneRuntime
