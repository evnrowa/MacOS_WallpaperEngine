#import "SceneRenderer.h"

#include "Assets/TextureLoader.h"
#include "Metal/WEEffectPipelineCache.h"
#include "Metal/PuppetEffectCompactAtlas.h"
#include "Metal/PuppetSparseEffectCache.h"
#include "SceneGraph.h"
#include "SceneRendererHelpers.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <memory>

namespace SceneRuntime {

static std::atomic<uint64_t> s_nextRendererInstanceId{1};

// Defined in SceneRendererImageObject.mm / SceneRendererDraw.mm.
void clearImageObjectStaticCaches();
void clearDrawStaticCaches();

void SceneRenderer::clearStaticCaches() {
    clearImageObjectStaticCaches();
    clearDrawStaticCaches();
}

SceneRenderer::SceneRenderer(id<MTLDevice> device, Metal::RenderTargetPool& rts, Metal::MetalPipelineCache& pso, Assets::TextureLoader& textures)
    : m_device(device), m_rts(rts), m_pso(pso), m_textures(textures), m_we(nullptr), m_fullscreenVB(nil), m_sampler(nil), m_samplerClamp(nil), m_samplerBloom(nil), m_samplerRepeat(nil), m_samplerParticle(nil), m_depthNoWrite(nil) {

    m_rendererInstanceId =
        s_nextRendererInstanceId.fetch_add(1, std::memory_order_relaxed);

    sLog.out("[MARKER] COPILOT_SCENERENDERER_MARKER");

    {
        const char* rawDbg = ::getenv("SCENE_PARTICLE_DEBUG");
        const char* rawBurst = ::getenv("SCENE_PARTICLE_FORCE_BURST");
        if (rawDbg || rawBurst) {
            sLog.out("[Particle] SceneRenderer ctor rawDebug=", rawDbg ? rawDbg : "(null)",
                     " rawBurst=", rawBurst ? rawBurst : "(null)");
        }
    }
    {
        const char* slotDebug = ::getenv("SCENE_WE_SLOT_DEBUG");
        if (slotDebug) {
            sLog.out("[WE] env SCENE_WE_SLOT_DEBUG=", slotDebug);
        }
    }
    {
        const char* dpProbe = ::getenv("SCENE_PROOF_DEPTHPARALLAX");
        if (dpProbe) {
            sLog.out("[WE] env SCENE_PROOF_DEPTHPARALLAX=", dpProbe);
        }
    }

    // Fullscreen quad for WE-compiled shaders (a_Position/a_TexCoord attributes).
    // Keep UVs in Metal's top-left texture space; OpenGL-style texture sampling
    // compatibility is handled in WEEffectPipelineCache::shaderHeader().
    struct V { float px, py, pz; float u, v; };
    const V verts[6] = {
        {-1.f, -1.f, 0.f, 0.f, 1.f},
        { 1.f, -1.f, 0.f, 1.f, 1.f},
        {-1.f,  1.f, 0.f, 0.f, 0.f},
        { 1.f, -1.f, 0.f, 1.f, 1.f},
        { 1.f,  1.f, 0.f, 1.f, 0.f},
        {-1.f,  1.f, 0.f, 0.f, 0.f},
    };
    m_fullscreenVB = [m_device newBufferWithBytes:verts length:sizeof(verts) options:MTLResourceStorageModeShared];

    // Uniform/vertex ring buffer for large (>4KB inline limit) UBO and skin
    // vertex data.  4 MB per slot × 2 in-flight = 8 MB total.  Slot rotation
    // gated by m_inflightSemaphore + commandBuffer.addCompletedHandler.
    m_uniformRing = std::make_unique<Metal::UniformRing>(m_device, 4u * 1024u * 1024u, kInflightFrames);
    m_inflightSemaphore = dispatch_semaphore_create(kInflightFrames);

    const bool enableWE = []() {
        const char* s = ::getenv("SCENE_USE_OUTPUT_WE_SHADERS");
        if (!s) return true; // default ON in our macOS-only tool
        return s[0] == '1' && s[1] == '\0';
    }();
    if (enableWE) {
        // Each SceneRenderer owns its own WEEffectPipelineCache so that
        // destroying a renderer fully releases all compiled pipelines and
        // shader sources from the old wallpaper — no cross-renderer
        // accumulation via the former device-keyed singleton.
        m_we = std::make_shared<Metal::WEEffectPipelineCache>(m_device);
        m_puppetEffectCompactAtlas =
            std::make_unique<Metal::PuppetEffectCompactAtlas>(m_device);
        m_puppetSparseEffectCache =
            std::make_unique<Metal::PuppetSparseEffectCache>(m_device);
        if (cacheDebugEnabled() && m_we) {
            sLog.out("[CacheDebug] SceneRenderer ctor ownedWE pipelines=", m_we->pipelineCount());
        }
    }

    MTLSamplerDescriptor* sampDesc = [[MTLSamplerDescriptor alloc] init];
    sampDesc.minFilter = MTLSamplerMinMagFilterLinear;
    sampDesc.magFilter = MTLSamplerMinMagFilterLinear;
    sampDesc.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sampDesc.tAddressMode = MTLSamplerAddressModeClampToEdge;
    m_samplerClamp = [m_device newSamplerStateWithDescriptor:sampDesc];

    MTLSamplerDescriptor* sampBloom = [[MTLSamplerDescriptor alloc] init];
    sampBloom.minFilter = MTLSamplerMinMagFilterLinear;
    sampBloom.magFilter = MTLSamplerMinMagFilterLinear;
    sampBloom.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sampBloom.tAddressMode = MTLSamplerAddressModeClampToEdge;
    m_samplerBloom = [m_device newSamplerStateWithDescriptor:sampBloom];

    MTLSamplerDescriptor* sampText = [[MTLSamplerDescriptor alloc] init];
    sampText.minFilter = MTLSamplerMinMagFilterLinear;
    sampText.magFilter = MTLSamplerMinMagFilterLinear;
    sampText.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sampText.tAddressMode = MTLSamplerAddressModeClampToEdge;
    m_samplerText = [m_device newSamplerStateWithDescriptor:sampText];

    // Particle-only sampler: also linear on MINIFICATION.  Rope ribbons emit
    // sub-quads at ~1 screen pixel per sub-quad while sampling a brush V
    // slice spanning multiple texels — the default Nearest minFilter
    // point-samples ONE brush texel per fragment, so high-frequency alpha
    // noise in the brush (transparent/opaque alternations every few rows)
    // shows up as alternating visible/invisible sub-quads (the "材质不
    // 连续" pattern in long_island vapor).  Linear minification averages
    // 2x2 texels per fragment → smooths the noise → continuous ribbon.
    //
    // Scoped to particles so non-particle textures keep their original
    // minification behavior (preserves chill_ocean md5 baseline + avoids
    // changing image / effect rendering).
    MTLSamplerDescriptor* sampParticle = [[MTLSamplerDescriptor alloc] init];
    sampParticle.minFilter = MTLSamplerMinMagFilterLinear;
    sampParticle.magFilter = MTLSamplerMinMagFilterLinear;
    // Trilinear mip filtering: when the ribbon minifies the brush
    // (sub-quad covers many texels per fragment), the sampler picks a
    // downsampled mip level so 1 fragment averages MANY brush texels
    // instead of 4.  Without this, an 11x cross-ribbon minification
    // (350-px brush onto 30-px ribbon) only averages 2x2 texels = 80%
    // of brush texels missed → U-direction aliasing → inter-particle
    // gaps in long_island vapor.  TextureLoader only generates mip
    // chains for "particle/" prefix — other textures don't have mips
    // so this filter is a no-op for them.
    sampParticle.mipFilter = MTLSamplerMipFilterLinear;
    sampParticle.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sampParticle.tAddressMode = MTLSamplerAddressModeClampToEdge;
    m_samplerParticle = [m_device newSamplerStateWithDescriptor:sampParticle];

    MTLSamplerDescriptor* sampRepeat = [[MTLSamplerDescriptor alloc] init];
    sampRepeat.minFilter = MTLSamplerMinMagFilterLinear;
    sampRepeat.magFilter = MTLSamplerMinMagFilterLinear;
    sampRepeat.sAddressMode = MTLSamplerAddressModeRepeat;
    sampRepeat.tAddressMode = MTLSamplerAddressModeRepeat;
    m_samplerRepeat = [m_device newSamplerStateWithDescriptor:sampRepeat];

    // Direct 3-D models commonly view large authored textures at steep,
    // continuously changing angles. Preserve their TEX mip chains with
    // trilinear minification, and keep anisotropy independently tunable so
    // image/effect quads retain their established sampling contract.
    const NSUInteger modelAnisotropy = []() -> NSUInteger {
        const char* raw = ::getenv("SCENE_MODEL_ANISOTROPY");
        if (!raw || !raw[0]) return 1u;
        return (NSUInteger)std::clamp(std::atoi(raw), 1, 16);
    }();
    auto makeModelSampler = [&](MTLSamplerAddressMode addressMode) {
        MTLSamplerDescriptor* descriptor = [[MTLSamplerDescriptor alloc] init];
        descriptor.minFilter = MTLSamplerMinMagFilterLinear;
        descriptor.magFilter = MTLSamplerMinMagFilterLinear;
        descriptor.mipFilter = MTLSamplerMipFilterLinear;
        descriptor.maxAnisotropy = modelAnisotropy;
        descriptor.sAddressMode = addressMode;
        descriptor.tAddressMode = addressMode;
        return [m_device newSamplerStateWithDescriptor:descriptor];
    };
    m_samplerModelClamp = makeModelSampler(MTLSamplerAddressModeClampToEdge);
    m_samplerModelRepeat = makeModelSampler(MTLSamplerAddressModeRepeat);

    m_sampler = m_samplerClamp;

    MTLDepthStencilDescriptor* depthDesc = [[MTLDepthStencilDescriptor alloc] init];
    depthDesc.depthWriteEnabled = NO;
    depthDesc.depthCompareFunction = MTLCompareFunctionAlways;
    m_depthNoWrite = [m_device newDepthStencilStateWithDescriptor:depthDesc];
}

SceneRenderer::~SceneRenderer() {
    @autoreleasepool {
        // Drain any in-flight frames before tearing down the uniform ring.
        // Borrow every permit so pending command-buffer completion handlers
        // must have returned their slots, then restore the permits before
        // releasing the dispatch semaphore. libdispatch traps if a semaphore
        // is deallocated with current value below its original value.
        if (m_inflightSemaphore) {
            for (int i = 0; i < kInflightFrames; ++i) {
                dispatch_semaphore_wait(m_inflightSemaphore, DISPATCH_TIME_FOREVER);
            }
            for (int i = 0; i < kInflightFrames; ++i) {
                dispatch_semaphore_signal(m_inflightSemaphore);
            }
        }
        m_uniformRing.reset();
        m_inflightSemaphore = nil;

        // Clear file-scope static caches that accumulate shader data across wallpapers.
        clearStaticCaches();

        // Clear WE pipeline cache (compiled MTLLibrary + MTLRenderPipelineState
        // objects from the old wallpaper).
        if (m_we) {
            m_we->clearCaches();
            m_we.reset();
        }
        m_activeEffectDomainTransform = nullptr;
        m_puppetEffectCompactAtlas.reset();
        m_puppetSparseEffectCache.reset();

        // Release particle instance buffers.
        m_particleSystems.clear();
        m_textTextureCache.clear();
        m_imageLayerRtNames.clear();
        m_shaderMotionLocalTextures.clear();
        m_particleReactiveMasks = {nil, nil};
        m_particleReactivePreviousIndex = -1;
        m_particleReactivePreviousHasCoverage = false;
        m_particleReactiveLastCurrentIndex = -1;
        m_particleReactiveLastPreviousIndex = -1;
        m_particleReactiveUnionPipeline = nil;
        m_puppetSkinVertexCache.clear();
        m_modelMeshCache.clear();
        m_directionalShadow.reset();
        m_modelDepthTexture = nil;
        m_modelDepthWidth = 0;
        m_modelDepthHeight = 0;
        m_modelDepthSampleCount = 1;
        m_modelDepthClearedFrame = UINT64_MAX;
        m_composeFboCache.clear();
        m_materialPrepassCache.clear();
        m_sceneGraphCache.graph.reset();

        // Release Metal state objects.
        m_dsCache.clear();
        m_samplerSlotCache.clear();
        m_fullscreenVB = nil;
        m_sampler = nil;
        m_samplerClamp = nil;
        m_samplerBloom = nil;
        m_samplerRepeat = nil;
        m_samplerParticle = nil;
        m_depthNoWrite = nil;
        m_device = nil;
    }
}

void SceneRenderer::purgePuppetSparseEffectCache() {
    if (m_puppetSparseEffectCache) {
        m_puppetSparseEffectCache->purgeAll();
    }
}


void SceneRenderer::flushPipelineArchive() {
    if (m_we) {
        m_we->flushBinaryArchive();
    }
}

void SceneRenderer::setGodraysSamplePairingEnabled(bool enabled) {
    if (m_we) {
        m_we->setGodraysSamplePairingEnabled(enabled);
    }
}

void SceneRenderer::setShaderMotionInjectionEnabled(bool enabled) {
    if (m_we) {
        m_we->setShaderMotionInjectionEnabled(enabled);
    }
}

ShaderMotionTextureMemoryStats
SceneRenderer::shaderMotionTextureMemoryStats() const {
    ShaderMotionTextureMemoryStats stats;
    std::unordered_set<const void*> uniqueTextures;
    uniqueTextures.reserve(m_shaderMotionLocalTextures.size());
    for (const auto& [name, texture] : m_shaderMotionLocalTextures) {
        (void)name;
        if (!texture) continue;
        const void* identity = (__bridge const void*)texture;
        if (!uniqueTextures.insert(identity).second) continue;

        std::uint64_t bytesPerPixel = 0;
        switch (texture.pixelFormat) {
            case MTLPixelFormatRG16Float:
                bytesPerPixel = 4;
                break;
            case MTLPixelFormatR8Unorm:
                bytesPerPixel = 1;
                break;
            default:
                break;
        }
        const std::uint64_t width =
            static_cast<std::uint64_t>(texture.width);
        const std::uint64_t height =
            static_cast<std::uint64_t>(texture.height);
        if (bytesPerPixel != 0 &&
            width <= std::numeric_limits<std::uint64_t>::max() /
                         std::max<std::uint64_t>(height, 1) &&
            width * height <=
                std::numeric_limits<std::uint64_t>::max() / bytesPerPixel) {
            stats.logicalBytes += width * height * bytesPerPixel;
        }
        stats.allocatedBytes +=
            static_cast<std::uint64_t>(texture.allocatedSize);
    }
    for (id<MTLTexture> texture : m_particleReactiveMasks) {
        if (!texture) continue;
        const void* identity = (__bridge const void*)texture;
        if (!uniqueTextures.insert(identity).second) continue;
        const std::uint64_t width =
            static_cast<std::uint64_t>(texture.width);
        const std::uint64_t height =
            static_cast<std::uint64_t>(texture.height);
        if (width <= std::numeric_limits<std::uint64_t>::max() /
                         std::max<std::uint64_t>(height, 1)) {
            stats.logicalBytes += width * height;
        }
        stats.allocatedBytes +=
            static_cast<std::uint64_t>(texture.allocatedSize);
    }
    stats.uniqueTextureCount = uniqueTextures.size();
    return stats;
}

void SceneRenderer::setVideoPlaybackPaused(bool paused) {
    m_videoPlaybackPausedOverride = paused;
    m_textures.setGlobalPaused(paused);
}

void SceneRenderer::beginCommandBuffer(id<MTLCommandBuffer> cmd) {
    if (!m_uniformRing || !m_inflightSemaphore || cmd == nil) return;
    static const bool serializeEffectGpuProfile = []() {
        const char* s = ::getenv("SCENE_EFFECT_GPU_PROFILE");
        return s && s[0] && !(s[0] == '0' && s[1] == '\0');
    }();
    if (serializeEffectGpuProfile) {
        // Per-pass timestamp spans are only useful as work estimates when a
        // neighboring in-flight frame cannot overlap the sampled fragment
        // stage. Drain the normal three-deep queue only for the explicit R8
        // profiling mode, then restore its semaphore count before reserving
        // this frame's usual slot below.
        for (int i = 0; i < kInflightFrames; ++i) {
            dispatch_semaphore_wait(m_inflightSemaphore, DISPATCH_TIME_FOREVER);
        }
        for (int i = 0; i < kInflightFrames; ++i) {
            dispatch_semaphore_signal(m_inflightSemaphore);
        }
    }
    dispatch_semaphore_wait(m_inflightSemaphore, DISPATCH_TIME_FOREVER);
    m_uniformRing->beginFrame();
    dispatch_semaphore_t sema = m_inflightSemaphore;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
        dispatch_semaphore_signal(sema);
    }];
}

} // namespace SceneRuntime
