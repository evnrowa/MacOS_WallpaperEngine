#pragma once

#include <cstdint>
#include <map>
#include <string>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Metal {

// v0.1：combos 只进 pipeline key（comboMask），且只允许 0/1。
using ComboMask = uint32_t;

enum class ShaderKind : uint8_t {
    ImageSample = 0,
    Copy = 1,
    CopyRGBAlphaZero = 2,
    WaterWaves = 3,
    FoliageSway = 4,
    MaskAlpha = 5,
    MaskFoliageNear = 6,
    MaskFoliageFar = 7,
    MaskWater = 8,
    Particles = 9,
    DebugMaskGreen = 10,
    MotionCopy = 11,
    MotionCoverage = 12,
    MotionCopyCoverage = 13,
    BloomDownsample = 14,
    BloomBlurHorizontal = 15,
    BloomBlurVertical = 16,
    BloomComposite = 17,
    MaskedEffectReconstruct = 18,
};

// Matches Linux OpenGL blending behavior in CPass::setupRenderFramebuffer.
enum class BlendMode : uint8_t {
  Disabled = 0,
  Normal = 1,
  Translucent = 2,
  Additive = 3,
  Maximum = 4,
};

struct PipelineKey {
    ShaderKind kind;
    ComboMask comboMask;
  BlendMode blend;
  // MSAA sample count the pipeline is compiled for.  Metal requires
  // the pipeline's rasterSampleCount to match the color attachment's
  // texture sample count at bind time; mixing single-sample and MSAA
  // pipelines needs separate PSO entries in the cache.
  uint8_t sampleCount = 1;
  // Phase 2 MRT infrastructure: when true, the PSO is compiled with
  // a second color attachment (RG16Float motion vector).  For now,
  // the attachment's writeMask is forced to None so existing
  // fragment shaders (which only return [[color(0)]]) can be bound
  // to an MRT render pass without undefined-write validation
  // errors.  Phase 2.3+ will introduce motion-writing shader variants
  // that override this and actually populate the motion RT.
  //
  // Existing call sites default to false → cache key and PSO
  // layout unchanged, no behavior difference on the "FI off" path.
  bool hasMotionOutput = false;
  // When true, the PSO uses vs_xform_quad (6-vertex rotated/scaled
  // quad) instead of vs_fullscreen_triangle.  Currently only the
  // compose-layer flush (Route A+ Phase X.2) sets this; default false
  // preserves all existing call sites byte-for-byte.
  bool useXformQuadVS = false;

    bool operator<(const PipelineKey& other) const {
        if (kind != other.kind) return kind < other.kind;
    if (comboMask != other.comboMask) return comboMask < other.comboMask;
    if (blend != other.blend) return blend < other.blend;
    if (sampleCount != other.sampleCount) return sampleCount < other.sampleCount;
    if (hasMotionOutput != other.hasMotionOutput) return (int)hasMotionOutput < (int)other.hasMotionOutput;
    return (int)useXformQuadVS < (int)other.useXformQuadVS;
    }
};

class MetalPipelineCache {
  public:
#ifdef __OBJC__
    MetalPipelineCache(id<MTLDevice> device);

    id<MTLRenderPipelineState> pipeline(ShaderKind kind, ComboMask comboMask, BlendMode blend = BlendMode::Disabled,
                                        uint8_t sampleCount = 1, bool hasMotionOutput = false,
                                        bool useXformQuadVS = false);

    size_t pipelineCount() const { return m_cache.size(); }

  private:
    id<MTLDevice> m_device;
    id<MTLLibrary> m_library;
    std::map<PipelineKey, id<MTLRenderPipelineState>> m_cache;
#endif
};

} // namespace Metal
