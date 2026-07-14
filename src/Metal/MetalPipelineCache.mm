#import "MetalPipelineCache.h"

#import <Foundation/Foundation.h>

#include "MetalShaderLibrary.h"
#include "PremulAlphaMode.h"

namespace Metal {

static void applyBlendMode(MTLRenderPipelineColorAttachmentDescriptor* ca, BlendMode blend) {
    if (!ca) return;

    const bool premul = WE::premulAlphaEnabled();

    switch (blend) {
        case BlendMode::Translucent:
            ca.blendingEnabled = YES;
            ca.rgbBlendOperation = MTLBlendOperationAdd;
            ca.alphaBlendOperation = MTLBlendOperationAdd;
            // premul-alpha: source RGB is already scaled by alpha, so use
            // One for source and the canonical 1-SrcA for dest.
            ca.sourceRGBBlendFactor = premul ? MTLBlendFactorOne : MTLBlendFactorSourceAlpha;
            ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            ca.sourceAlphaBlendFactor = premul ? MTLBlendFactorOne : MTLBlendFactorSourceAlpha;
            ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            break;
        case BlendMode::Additive:
            ca.blendingEnabled = YES;
            ca.rgbBlendOperation = MTLBlendOperationAdd;
            ca.alphaBlendOperation = MTLBlendOperationAdd;
            // premul-alpha additive: RGB already scaled by alpha → just add.
            ca.sourceRGBBlendFactor = premul ? MTLBlendFactorOne : MTLBlendFactorSourceAlpha;
            ca.destinationRGBBlendFactor = MTLBlendFactorOne;
            ca.sourceAlphaBlendFactor = premul ? MTLBlendFactorOne : MTLBlendFactorSourceAlpha;
            ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
            break;
        case BlendMode::Maximum:
            ca.blendingEnabled = YES;
            ca.rgbBlendOperation = MTLBlendOperationMax;
            ca.alphaBlendOperation = MTLBlendOperationMax;
            ca.sourceRGBBlendFactor = MTLBlendFactorOne;
            ca.destinationRGBBlendFactor = MTLBlendFactorOne;
            ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
            ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
            break;
        case BlendMode::Normal:
            // Match GL_ONE, GL_ZERO.
            ca.blendingEnabled = YES;
            ca.rgbBlendOperation = MTLBlendOperationAdd;
            ca.alphaBlendOperation = MTLBlendOperationAdd;
            ca.sourceRGBBlendFactor = MTLBlendFactorOne;
            ca.destinationRGBBlendFactor = MTLBlendFactorZero;
            ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
            ca.destinationAlphaBlendFactor = MTLBlendFactorZero;
            break;
        case BlendMode::Disabled:
        default:
            ca.blendingEnabled = NO;
            break;
    }
}

static id<MTLLibrary> buildLibrary(id<MTLDevice> device) {
    NSError* error = nil;
    NSString* src = [NSString stringWithUTF8String:MetalShaderLibrary::combinedSource().c_str()];
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_0;

    id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&error];
    if (!lib) {
        NSLog(@"Metal library compile failed: %@", error);
    }
    return lib;
}

MetalPipelineCache::MetalPipelineCache(id<MTLDevice> device)
    : m_device(device), m_library(buildLibrary(device)) {}

static ShaderKind mapUnknownShaderToFallback(const std::string& shaderName) {
    // v0.1 显式映射（更多 shader 后续扩充）
    if (shaderName == "commands/copy") return ShaderKind::Copy;
    return ShaderKind::ImageSample;
}

id<MTLRenderPipelineState> MetalPipelineCache::pipeline(ShaderKind kind, ComboMask comboMask, BlendMode blend, uint8_t sampleCount, bool hasMotionOutput, bool useXformQuadVS) {
    (void)comboMask; // v0.1：mask 仅参与 cache key，暂不做 MSL 宏差分
    if (sampleCount < 1) sampleCount = 1;

    PipelineKey key{.kind = kind, .comboMask = comboMask, .blend = blend, .sampleCount = sampleCount, .hasMotionOutput = hasMotionOutput, .useXformQuadVS = useXformQuadVS};
    if (auto it = m_cache.find(key); it != m_cache.end()) return it->second;

    NSString* vsName;
    if (kind == ShaderKind::Particles) {
        vsName = @"vs_particle_sprites";
    } else if (kind == ShaderKind::MotionCopy ||
               kind == ShaderKind::MotionCopyCoverage ||
               kind == ShaderKind::MotionCoverage) {
        vsName = @"vs_motion_copy_quad";
    } else if (useXformQuadVS) {
        vsName = @"vs_xform_quad";
    } else {
        vsName = @"vs_fullscreen_triangle";
    }
    id<MTLFunction> vs = [m_library newFunctionWithName:vsName];

    const bool invertMask = []() {
        const char* s = ::getenv("SCENE_MASK_INVERT");
        if (!s) return false; // default: NOT inverted
        return s[0] == '1' && s[1] == '\0';
    }();

    NSString* fsName = nil;
    switch (kind) {
        case ShaderKind::ImageSample: fsName = @"fs_image_sample"; break;
        case ShaderKind::Copy: fsName = @"fs_copy"; break;
        case ShaderKind::CopyRGBAlphaZero: fsName = @"fs_copy_rgb_alpha_zero"; break;
        case ShaderKind::WaterWaves: fsName = invertMask ? @"fs_water_waves_inv" : @"fs_water_waves"; break;
        case ShaderKind::FoliageSway: fsName = invertMask ? @"fs_foliage_sway_inv" : @"fs_foliage_sway"; break;
        case ShaderKind::MaskAlpha: fsName = @"fs_mask_alpha"; break;
        case ShaderKind::MaskFoliageNear: fsName = @"fs_mask_foliage_near"; break;
        case ShaderKind::MaskFoliageFar: fsName = @"fs_mask_foliage_far"; break;
        case ShaderKind::MaskWater: fsName = @"fs_mask_water"; break;
        case ShaderKind::Particles: fsName = @"fs_particle_sprites"; break;
        case ShaderKind::DebugMaskGreen: fsName = @"fs_debug_mask_green"; break;
        case ShaderKind::MotionCopy: fsName = @"fs_motion_copy"; break;
        case ShaderKind::MotionCoverage: fsName = @"fs_motion_coverage"; break;
        case ShaderKind::MotionCopyCoverage: fsName = @"fs_motion_copy_coverage"; break;
        case ShaderKind::BloomDownsample: fsName = @"fs_bloom_downsample"; break;
        case ShaderKind::BloomBlurHorizontal: fsName = @"fs_bloom_blur_h"; break;
        case ShaderKind::BloomBlurVertical: fsName = @"fs_bloom_blur_v"; break;
        case ShaderKind::BloomComposite: fsName = @"fs_bloom_composite"; break;
        case ShaderKind::MaskedEffectReconstruct: fsName = @"fs_masked_effect_reconstruct"; break;
    }

    id<MTLFunction> fs = [m_library newFunctionWithName:fsName];

    MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
    desc.vertexFunction = vs;
    desc.fragmentFunction = fs;
    desc.colorAttachments[0].pixelFormat =
        (kind == ShaderKind::MotionCopy ||
         kind == ShaderKind::MotionCopyCoverage) ? MTLPixelFormatRG16Float :
        (kind == ShaderKind::MotionCoverage) ? MTLPixelFormatR8Unorm :
        MTLPixelFormatBGRA8Unorm;
    applyBlendMode(desc.colorAttachments[0],
                   (kind == ShaderKind::MotionCopy ||
                    kind == ShaderKind::MotionCopyCoverage) ? BlendMode::Disabled : blend);
    if (sampleCount > 1) {
        desc.rasterSampleCount = sampleCount;
    }
    if (kind == ShaderKind::MotionCopyCoverage) {
        desc.colorAttachments[1].pixelFormat = MTLPixelFormatR8Unorm;
        desc.colorAttachments[1].writeMask = MTLColorWriteMaskAll;
        desc.colorAttachments[1].blendingEnabled = NO;
    } else if (hasMotionOutput) {
        // Phase 2 MRT infrastructure.  Attachment 1 carries a
        // screen-space motion vector for MTLFXFrameInterpolator.
        // Existing shaders only return [[color(0)]] so we clamp the
        // write mask here — Metal would otherwise complain about a
        // dangling attachment with an uninitialized write.  When
        // phase 2.3 introduces motion-writing shader variants, they
        // will pass hasMotionOutput=true through a separate PSO
        // variant (different cache entry) that also enables writes.
        desc.colorAttachments[1].pixelFormat = MTLPixelFormatRG16Float;
        desc.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
        desc.colorAttachments[1].blendingEnabled = NO;
    }

    NSError* error = nil;
    id<MTLRenderPipelineState> pso = [m_device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!pso) {
        NSLog(@"Failed to create pipeline %@: %@", fsName, error);
    }

    m_cache.emplace(key, pso);
    return pso;
}

} // namespace Metal
