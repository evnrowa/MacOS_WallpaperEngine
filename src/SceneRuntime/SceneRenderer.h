#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <glm/glm.hpp>

#ifdef __OBJC__
#import <Metal/Metal.h>
#import <simd/simd.h>
#endif

#include "SceneRuntime/SceneRuntime.h"
#include "SceneRuntime/SceneObjectMotionGeometry.h"
#include "SceneRuntime/SceneObjectMotionCoverage.h"
#include "SceneRuntime/ParticleMotionPlan.h"
#include "SceneRuntime/RenderResolutionPolicy.h"
#include "SceneRuntime/SceneParticleRandom.h"
#include "SceneRuntime/SceneDirectionalShadow.h"

#include "Metal/MetalPipelineCache.h"
#include "Metal/TemporalPuppetMotion.h"
#include "Metal/UniformRing.h"

namespace WallpaperEngine::Assets { class AssetLocator; }
namespace Assets { class TextureLoader; }
namespace Metal { class RenderTargetPool; }
namespace Metal { class WEEffectPipelineCache; }
namespace Metal { struct WEPipeline; }
namespace Metal { struct WEPlainUniform; }
namespace Metal { struct WEUniformLayout; }
namespace Metal { struct EffectDomainDrawTransform; }
namespace Metal { class PuppetEffectCompactAtlas; }
namespace Metal { class PuppetSparseEffectCache; }
namespace Metal { enum class OutputScalingMode : uint8_t; }
namespace Metal { enum class DynamicDistortionQuality : uint8_t; }

namespace SceneRuntime {

struct RenderFrameContext;  // Defined in SceneRendererFrameContext.h
struct ComposeLayerRenderCtx; // Defined in SceneRendererFrameContext.h
struct PendingComposeSceneComposite; // Defined in SceneRendererFrameContext.h
struct ImageObjectRenderCursor; // Defined in SceneRendererFrameContext.h
struct ImageDirectSceneInputs; // Defined in SceneRendererImageDirectScene.h
struct MaterialPrepassCachePlan; // Defined in SceneRendererMaterialPrepassCache.h
struct EncoderBoundaryStats; // Defined in SceneRendererFrameContext.h
enum class EncoderBreakReason : uint8_t; // Defined in SceneRendererFrameContext.h
struct MainPingWritePlan; // Defined in MainPingCursorPolicy.h
struct PuppetRenderState;   // Defined in SceneRendererFrameContext.h
struct PuppetClipGraphDrawRequest; // Defined in SceneRendererFrameContext.h
struct PuppetClipGraphDrawResult;  // Defined in SceneRendererFrameContext.h
struct EffectPassGeometry;  // Defined in SceneRendererFrameContext.h
struct PuppetEffectCompactExecutionRequest;
struct PuppetEffectCompactExecutionResult;
struct PuppetSparseEffectExecutionRequest;
struct PuppetSparseEffectExecutionResult;
struct ParticleRenderState; // Defined in SceneRendererParticles.mm
struct SceneGraph;          // Defined in SceneGraph.h
class TransformResolver;    // Defined in TransformResolver.h
class EffectInputJndProbe;  // Defined in EffectInputJndProbe.h

struct WEQuadVertex {
    float px;
    float py;
    float pz;
    float u;
    float v;
};

/// Vertex layout for puppet-skinned images: position + texcoord + blend indices/weights.
struct WESkinVertex {
    float px, py, pz;
    float u, v;
    uint32_t blendIndices[4];
    float blendWeights[4];
};

/// Transient puppet skinning data set per-object before draw calls.
struct PuppetSkinningData {
    std::vector<WESkinVertex> vertices;          // owned fallback vertices
    const std::vector<WESkinVertex>* cachedVertices = nullptr; // static mesh cache
    std::vector<float> boneMatrices;             // flat float array: N bones × 16 floats (mat4x3 in std140: 4 cols × vec4-padded)
    std::vector<float> previousBoneMatrices;     // same packing, evaluated before the latest animation update
    std::vector<float> boneAlphas;               // N floats for g_BonesAlpha when SKINNING_ALPHA is active
    int boneCount = 0;
    bool triangleStrip = false;
    size_t selectedVertexOffset = 0;
    size_t selectedVertexCount = 0; // 0 means the complete stream

    const std::vector<WESkinVertex>& vertexData() const {
        return cachedVertices ? *cachedVertices : vertices;
    }
    bool hasVertices() const {
        return selectedCount() > 0;
    }
    size_t selectedOffset() const {
        return std::min(selectedVertexOffset, vertexData().size());
    }
    size_t selectedCount() const {
        const size_t available = vertexData().size() - selectedOffset();
        return selectedVertexCount == 0
            ? available
            : std::min(selectedVertexCount, available);
    }
    const WESkinVertex* selectedData() const {
        return hasVertices() ? vertexData().data() + selectedOffset() : nullptr;
    }
    void selectVertices(size_t offset, size_t count) {
        selectedVertexOffset = offset;
        selectedVertexCount = count;
    }
    void selectAllVertices() {
        selectedVertexOffset = 0;
        selectedVertexCount = 0;
    }
};

#ifdef __OBJC__
struct SceneModelDrawData {
    id<MTLBuffer> vertexBuffer = nil;
    id<MTLBuffer> indexBuffer = nil;
    NSUInteger indexCount = 0;
    bool depthTest = true;
    bool depthWrite = true;
};
#endif

enum class WEQuadSpace : uint8_t {
    Scene,
    Copy,
    Pass,
};

// Semantic source of a render encoder that is not one of the reusable
// scene/material/effect cursors. EncoderBoundaryStats keeps historical
// call-site accounting and successful Metal factory lifecycle accounting in
// separate arrays keyed by this enum.
enum class StandaloneEncoderSource : uint8_t {
    Reflection,
    Compose,
    Motion,
    Puppet,
    Mask,
    Text,
    EffectScissor,
    Passthrough,
    ColorBlend,
    DeferredFinal,
    Model,
    Shadow,
    DynamicLayer,
    Particle,
    Bloom,
    Present,
    Clear,
    Debug,
    Fallback,
    Other,
    Count,
};

// Renderer-owned motion intermediates are intentionally separate from the
// RenderTargetPool because their format/lifetime follows injected shader
// variants.  Expose a unique-identity ledger so Temporal/FI accounting does
// not incorrectly report the display bridge as the whole P4 memory cost.
struct ShaderMotionTextureMemoryStats {
    std::size_t uniqueTextureCount = 0;
    std::uint64_t logicalBytes = 0;
    std::uint64_t allocatedBytes = 0;
};

// Compact, renderer-owned copy of the per-frame counters needed by the
// effect-quality auto calibration. Keeping this type here avoids exposing the
// full RenderFrameContext (which already includes SceneRenderer.h).
struct FrameEncoderSummary {
    int renderEncoders = 0;
    int effectEncoders = 0;
    int blitEncoders = 0;
};

// P5e renderer-authored proof that every visible history particle was routed
// through the zero-motion/reactive MRT variant.  `complete` is deliberately
// stronger than "a mask texture existed": MetalRenderer may retain Temporal
// history only when resources, routing, shader injection and the current plus
// previous footprint union all succeeded for the frame.
struct TemporalParticleReactiveObservation {
    bool requested = false;
    bool resourcesReady = false;
    bool complete = false;
    std::uint32_t candidateSystems = 0;
    std::uint32_t visibleSystems = 0;
    std::uint32_t visitedVisibleSystems = 0;
    std::uint32_t encodedSystems = 0;
    std::uint32_t noDrawSystems = 0;
    bool shaderUnsupported = false;
};

// Experimental FI proof for the sparse particle vertex-motion stream. Exact
// quads have a stable particle identity and a translation-equivalent
// previous/current projection. Birth/death, trail geometry and other changing
// footprints remain explicit fallback quads rather than being mislabeled as
// exact. FI admission is allowed only when the renderer visited every visible
// system and the fallback fraction stays bounded.
struct TemporalParticleMotionObservation {
    bool requested = false;
    bool resourcesReady = false;
    bool complete = false;
    std::uint32_t candidateSystems = 0;
    std::uint32_t visibleSystems = 0;
    std::uint32_t visitedVisibleSystems = 0;
    std::uint32_t encodedSystems = 0;
    std::uint32_t noDrawSystems = 0;
    std::uint64_t currentQuads = 0;
    std::uint64_t exactQuads = 0;
    std::uint64_t fallbackQuads = 0;
    std::uint64_t deathQuads = 0;
    std::uint64_t uploadedVertexBytes = 0;
    std::uint64_t residentVertexBufferBytes = 0;
    std::uint64_t retainedSnapshotEntries = 0;
    bool shaderUnsupported = false;

    [[nodiscard]] double fallbackFraction() const noexcept {
        const std::uint64_t total = currentQuads + deathQuads;
        if (total == 0) return 0.0;
        return static_cast<double>(fallbackQuads + deathQuads) /
               static_cast<double>(total);
    }

    [[nodiscard]] bool proofReady() const noexcept {
        return requested && resourcesReady && complete &&
               !shaderUnsupported;
    }

    [[nodiscard]] bool representable(
        double maxFallbackFraction = 0.30) const noexcept {
        return proofReady() &&
               fallbackFraction() <= maxFallbackFraction;
    }
};

// Step-2：最小 SceneRenderer（只支持 image object）。
class SceneRenderer {
  public:
#ifdef __OBJC__
    SceneRenderer(id<MTLDevice> device, Metal::RenderTargetPool& rts, Metal::MetalPipelineCache& pso, Assets::TextureLoader& textures);

    ~SceneRenderer();

    /// Clear all file-scope static caches that accumulate across wallpaper switches.
    static void clearStaticCaches();

    // render(scene, drawableTexture)：
    // - objects 顺序渲染到 _rt_FullFrameBuffer
    // - 最后把 _rt_FullFrameBuffer copy 到 drawable
    void render(SceneRuntime& scene,
                WallpaperEngine::Assets::AssetLocator& assets,
                id<MTLCommandBuffer> cmd,
                id<MTLTexture> drawableTexture,
                float timeSeconds,
                Metal::OutputScalingMode outputScalingMode,
                bool aggressiveOptimizationEnabled,
                Metal::DynamicDistortionQuality dynamicDistortionQuality,
                int msaaSampleCount = 1,
                bool deferredFinalRoiEnabled = false,
                bool lazyImagePingRtsEnabled = true,
                bool puppetEffectCompactionEnabled = false,
                bool puppetSparseTemporalEffectsEnabled = false,
                id<MTLTexture> temporalMotionTexture = nil,
                bool shaderMotionOutputEnabled = false,
                bool puppetMotionProviderActive = false,
                bool objectMotionGeometryOutputEnabled = false,
                bool objectDepthGeometryOutputEnabled = false,
                id<MTLTexture> temporalReactiveMaskTexture = nil,
                // Playback speed of the animation clock: 1.0 = normal,
                // 0.0 = frozen (used for smooth pause/resume from the GUI).
                // At < 1.0 the simulation dt floor drops to 0 so a paused
                // wallpaper fully stops; the headless/normal path passes 1.0
                // and is byte-identical to before.
                float playbackTimeScale = 1.0f,
                float textSupersampleScale = 1.0f,
                bool maskBoundaryReconstructionEnabled = false,
                float maskBoundaryReconstructionScale = 0.5f,
                RenderResolutionContext resolutionContext = {},
                bool preserveSimulationElapsedTime = false,
                std::span<const int> lateParticleOverlayIds = {},
                std::span<const int> temporalParticleReactiveIds = {});

    // P5c transient split: render the compatible topmost particle suffix
    // directly into the already upscaled/interpolated display texture. This
    // method advances only particle simulation; scripts, object animation,
    // Puppet physics and the real-frame motion history remain untouched.
    bool renderLateParticleOverlay(
        SceneRuntime& scene,
        WallpaperEngine::Assets::AssetLocator& assets,
        id<MTLCommandBuffer> cmd,
        id<MTLTexture> displayTexture,
        float timeSeconds,
        float dtSeconds,
        Metal::OutputScalingMode outputScalingMode,
        std::span<const int> lateParticleOverlayIds,
        RenderResolutionContext resolutionContext = {});

    // Call once per frame immediately after the host creates the
    // MTLCommandBuffer.  Waits on the in-flight semaphore (CPU stalls if
    // more than kInflightFrames frames are queued ahead of the GPU), then
    // advances the uniform ring slot and registers a completion handler on
    // `cmd` that releases the slot when the GPU finishes the frame.
    void beginCommandBuffer(id<MTLCommandBuffer> cmd);

    // A retained Temporal output can be presented without evaluating the
    // scene. Keep the renderer's input-clock anchor current so the first real
    // frame after a pointer/property change consumes one display interval
    // rather than an arbitrarily long retained-output residency.
    void noteRetainedOutputPresentation(float timeSeconds);

    // R7 framebuffer-only present experiment: copy an already display-sized
    // color texture into a CAMetalDrawable through a render pass. Unlike a
    // blit, this remains legal when the layer's drawable textures are
    // framebuffer-only and lets Core Animation use its optimized display
    // surface layout. The source and destination must have equal dimensions.
    void presentDisplayTexture(id<MTLCommandBuffer> cmd,
                               id<MTLTexture> sourceTexture,
                               id<MTLTexture> drawableTexture);

    // The renderer-authored field is in internal/source pixels. MetalFX FI
    // consumes display pixels, so unequal extents require one RG16Float
    // resample plus endpoint scaling; equal extents use a direct blit.
    bool rescaleTemporalMotionToDisplay(id<MTLCommandBuffer> cmd,
                                        id<MTLTexture> sourceTexture,
                                        id<MTLTexture> destinationTexture,
                                        const char* label = nullptr);

    // Flush the WE PSO binary archive to disk.  Hosts that exit via
    // exit() / NSApp terminate (bypassing C++ stack destructors) must
    // invoke this before terminating so the cold-start PSO compilation
    // captured during this run isn't lost.
    void flushPipelineArchive();

    void setGodraysSamplePairingEnabled(bool enabled);
    void setShaderMotionInjectionEnabled(bool enabled);
    // Embedded scene-video decoders run independently from the scene animation
    // clock. Hosts must propagate their effective pause state explicitly so a
    // frozen wallpaper does not leave AVPlayer-backed material textures running.
    void setVideoPlaybackPaused(bool paused);
    // Explicit product/lifecycle boundary for the renderer-owned PSTE cache.
    // Safe to call with no cache entries; increments no epoch on a no-op.
    void purgePuppetSparseEffectCache();
    bool shaderMotionUnsupportedTemporalThisFrame() const {
        return m_shaderMotionUnsupportedTemporalThisFrame;
    }
    Metal::TemporalPuppetMotionFrameObservation
    lastFramePuppetMotionObservation() const {
        return m_lastFramePuppetMotionObservation;
    }
    ShaderMotionTextureMemoryStats shaderMotionTextureMemoryStats() const;
    FrameEncoderSummary lastFrameEncoderSummary() const {
        return m_lastFrameEncoderSummary;
    }
    const std::vector<SceneObjectMotionGeometry>&
    lastFrameObjectMotionGeometries() const {
        return m_lastFrameObjectMotionGeometries;
    }
    const std::vector<SceneObjectMotionCoverageSource>&
    lastFrameObjectMotionCoverageSources() const {
        return m_lastFrameObjectMotionCoverageSources;
    }
    bool lastFrameObjectMotionObservationComplete() const {
        return m_lastFrameObjectMotionObservationComplete;
    }
    TemporalParticleReactiveObservation
    lastFrameTemporalParticleReactiveObservation() const {
        return m_lastFrameTemporalParticleReactiveObservation;
    }
    TemporalParticleMotionObservation
    lastFrameTemporalParticleMotionObservation() const {
        return m_lastFrameTemporalParticleMotionObservation;
    }
    // Diagnostic-only handles for the exact P5e current/previous particle
    // footprints that formed the latest real-frame reactive union. They are
    // retained through an FI replay tick, but are nil whenever the provider
    // was disabled, incomplete, or had no corresponding coverage.
    id<MTLTexture> lastFrameTemporalParticleCurrentReactiveMask() const {
        return m_particleReactiveLastCurrentIndex >= 0 &&
                       m_particleReactiveLastCurrentIndex < 2
            ? m_particleReactiveMasks[
                  static_cast<std::size_t>(
                      m_particleReactiveLastCurrentIndex)]
            : nil;
    }
    id<MTLTexture> lastFrameTemporalParticlePreviousReactiveMask() const {
        return m_particleReactiveLastPreviousIndex >= 0 &&
                       m_particleReactiveLastPreviousIndex < 2
            ? m_particleReactiveMasks[
                  static_cast<std::size_t>(
                      m_particleReactiveLastPreviousIndex)]
            : nil;
    }

  private:
    id<MTLDevice> m_device;
    Metal::RenderTargetPool& m_rts;
    Metal::MetalPipelineCache& m_pso;
    Assets::TextureLoader& m_textures;
    std::optional<bool> m_videoPlaybackPausedOverride;

    std::shared_ptr<Metal::WEEffectPipelineCache> m_we;
    std::unique_ptr<Metal::PuppetEffectCompactAtlas> m_puppetEffectCompactAtlas;
    std::unique_ptr<Metal::PuppetSparseEffectCache> m_puppetSparseEffectCache;
    // Non-owning draw-local state, installed only while encoding a proven
    // compact rect or final Puppet run.
    const Metal::EffectDomainDrawTransform* m_activeEffectDomainTransform = nullptr;
    // Transient PUEC main-atlas geometry.  Non-null only while one batched
    // effect draw is being encoded; the vector is owned by the caller's stack.
    const std::vector<WEQuadVertex>* m_activeEffectDomainBatchVertices = nullptr;
    id<MTLBuffer> m_fullscreenVB;
    bool m_shaderMotionUnsupportedTemporalThisFrame = false;
    Metal::TemporalPuppetMotionFrameObservation
        m_lastFramePuppetMotionObservation;
    FrameEncoderSummary m_lastFrameEncoderSummary;
    // Capacity is retained across real frames. Geometry is populated only when
    // the host explicitly requests the experimental P3 provider, so the
    // default renderer path performs no per-object temporal allocation/work.
    std::vector<SceneObjectMotionGeometry> m_lastFrameObjectMotionGeometries;
    std::vector<SceneObjectMotionCoverageSource>
        m_lastFrameObjectMotionCoverageSources;
    std::unordered_map<int, SceneObjectMotionGeometry>
        m_objectMotionGeometryCache;
    std::unordered_map<int, SceneObjectMotionCoverageSource>
        m_objectMotionCoverageCache;
    bool m_lastFrameObjectMotionObservationComplete = false;
    TemporalParticleReactiveObservation
        m_lastFrameTemporalParticleReactiveObservation;
    TemporalParticleMotionObservation
        m_lastFrameTemporalParticleMotionObservation;

    // Matches the 3-deep CAMetalLayer drawable pool so the CPU can stay up to
    // two frames ahead of the GPU instead of one — fewer CPU/GPU sync stalls
    // under load.  Sizes both the uniform ring and the in-flight semaphore.
    static constexpr int kInflightFrames = 3;
    std::unique_ptr<Metal::UniformRing> m_uniformRing;
    dispatch_semaphore_t m_inflightSemaphore = nil;

    /// Transient puppet skinning data, set per-object during rendering.
    const PuppetSkinningData* m_activePuppetSkinning = nullptr;
    const SceneModelDrawData* m_activeModelDraw = nullptr;
    struct ActiveTextureAnimationDraw {
      std::string textureName;
      float frame = 0.0f;
    };
    std::optional<ActiveTextureAnimationDraw> m_activeTextureAnimationDraw;

    /// MSAA sample count for MSAA-eligible RTs (puppet albedo).
    /// 1 = single-sample (default / MSAA disabled).  Updated each frame
    /// from MetalRenderer::render() via the render() signature.
    int m_msaaSampleCount = 1;

    bool m_wePrewarmed = false;
    float m_lastTimeSeconds = -1.0f;
    float m_smoothedDeltaTime = 1.0f / 60.0f;
    bool m_preservedSimulationElapsedTimeLastFrame = false;
    uint64_t m_rendererInstanceId = 0;
    uint64_t m_frameCounter = 0;
    uint64_t m_lateParticleFrameCounter = 0;
    uint32_t m_effectOptimizerDisplayWidth = 0;
    uint32_t m_effectOptimizerDisplayHeight = 0;

    struct AggressiveStaticCacheState {
      uint64_t hash = 0;
      int width = 0;
      int height = 0;
      bool valid = false;
    } m_aggressiveStaticCache;

    struct ComposeFboCacheState {
      uint64_t hash = 0;
      int width = 0;
      int height = 0;
      bool valid = false;
    };
    std::unordered_map<int, ComposeFboCacheState> m_composeFboCache;

    struct SceneGraphCache {
      const SceneRuntime* scene = nullptr;
      const SceneObject* objectsData = nullptr;
      size_t objectsSize = 0;
      const SceneModelObject* modelsData = nullptr;
      size_t modelsSize = 0;
      const SceneParticleObject* particlesData = nullptr;
      size_t particlesSize = 0;
      const SceneLight* lightsData = nullptr;
      size_t lightsSize = 0;
      size_t nodeTransformSize = 0;
      std::unique_ptr<SceneGraph> graph;
    };
    SceneGraphCache m_sceneGraphCache;
    const SceneGraph& sceneGraphForFrame(const SceneRuntime& scene);

    // R4 Prepared Render Plan v1-v3. These structures depend only on the loaded
    // scene topology and pass bindings, but were previously rebuilt/scanned on
    // every frame. Pointer/size identity matches the scene-graph cache's
    // invalidation contract and also catches runtime vector reallocation.
    struct PreparedObjectFacts {
      bool baseDynamic = false;
      bool baseTemporalDynamic = false;
      bool parallaxCandidate = false;
      std::vector<size_t> dynamicEffectPassIndices;
      std::vector<size_t> temporalEffectPassIndices;
      bool materialPrepassFactsValid = false;
      bool materialBindingsNeedRuntimeResolution = false;
      bool materialBindingsStableExceptSpritesheets = false;
      bool materialShaderCacheable = false;
      bool materialBlendCacheable = false;
      std::vector<std::string> materialSpritesheetCandidateNames;
    };
    struct PreparedRenderPlanCache {
      const SceneRuntime* scene = nullptr;
      const SceneObject* objectsData = nullptr;
      size_t objectsSize = 0;
      const SceneModelObject* modelsData = nullptr;
      size_t modelsSize = 0;
      bool valid = false;
      std::unordered_map<int, size_t> objectIndexById;
      std::vector<const SceneObject*> renderOrder;
      std::unordered_set<int> imageLayerCompositeSourceIds;
      std::vector<std::vector<int>> modelLayerCompositeSourceIds;
      bool dynamicFactsValid = false;
      std::vector<PreparedObjectFacts> objectDynamicFacts;
    };
    PreparedRenderPlanCache m_preparedRenderPlan;
    PreparedRenderPlanCache& preparedRenderPlanForFrame(const SceneRuntime& scene);
    void refreshPreparedDynamicFacts(
        const SceneRuntime& scene,
        WallpaperEngine::Assets::AssetLocator& assets,
        PreparedRenderPlanCache& preparedPlan);
    bool preparedObjectIsDynamic(
        const SceneRuntime& scene,
        const SceneObject& obj,
        TransformResolver& transformResolver) const;
    bool preparedObjectHasTemporalDynamicInputs(
        const SceneRuntime& scene,
        const SceneObject& obj,
        TransformResolver& transformResolver) const;
    const PreparedObjectFacts* preparedObjectFactsFor(const SceneObject& obj) const;

    struct MaterialPrepassCacheState {
      uint64_t hash = 0;
      int width = 0;
      int height = 0;
      bool valid = false;
    };
    std::unordered_map<int, MaterialPrepassCacheState> m_materialPrepassCache;
    // Default-off, observation-only per-effect input/output JND probe. Kept
    // behind an incomplete shared_ptr so the renderer header stays free of
    // probe implementation and Metal compute details.
    std::shared_ptr<EffectInputJndProbe> m_effectInputJndProbe;

    std::unordered_map<std::string, bool> m_shaderDynamicCache;
    std::unordered_set<std::string> m_readyAlignedMasks;
    struct TextCacheKey {
      std::string resolvedText;
      std::string font;
      std::string anchor;
      std::string horizontalAlign;
      std::string verticalAlign;
      std::string depthTest;
      float rasterScale = 0.0f;
      float pointSize = 0.0f;
      float padding = 0.0f;
      float effectPaddingX = 0.0f;
      float limitWidth = 0.0f;
      float maxWidth = 0.0f;
      int limitUseEllipsis = 0;
      int blockAlign = 0;
      int maxRows = 0;
      int width = 0;
      int height = 0;
      bool opaqueBackground = false;
      float bgR = 0.0f;
      float bgG = 0.0f;
      float bgB = 0.0f;
      bool operator==(const TextCacheKey&) const = default;
    };
    struct TextTextureCacheEntry {
      TextCacheKey key;
      id<MTLTexture> texture = nil;
      int width = 0;
      int height = 0;
    };
    std::unordered_map<int, TextTextureCacheEntry> m_textTextureCache;

    // Per-image-object cached ping/distort RT names.  Names depend only on
    // obj.id, so build once on first access and reuse — avoids 4 string +
    // std::to_string allocations per object per frame.  Cleared on scene
    // reload alongside m_textTextureCache.
    struct ImageLayerRtNames {
      std::string pingA;
      std::string pingB;
      std::string distortPingA;
      std::string distortPingB;
    };
    std::unordered_map<int, ImageLayerRtNames> m_imageLayerRtNames;
    const ImageLayerRtNames& getImageLayerRtNames(int objId);
    // Object ids that are sampled as `_rt_imageLayerComposite_<id>_*` texture
    // sources by another object's material/effect pass (e.g. lost_cat's
    // invisible 4x4 "(necessary for layered clouds)" feeds the Clouds LAYER2
    // g_Texture3).  Such objects must run their local material/effect chain to
    // populate their composite RT even when invisible — so they are exempt
    // from the blanket invisible-object early-out.  Rebuilt each frame.
    std::unordered_set<int> m_layerCompositeSourceIds;
    std::unordered_map<std::string, id<MTLTexture>> m_shaderMotionLocalTextures;
    // Two R8 masks retain exactly one prior real-frame particle footprint.
    // The current and previous masks are max-composited into MetalFX's central
    // reactive target, covering births, deaths and disocclusions without
    // accumulating an unbounded history trail.
    std::array<id<MTLTexture>, 2> m_particleReactiveMasks = {nil, nil};
    int m_particleReactivePreviousIndex = -1;
    bool m_particleReactivePreviousHasCoverage = false;
    int m_particleReactiveLastCurrentIndex = -1;
    int m_particleReactiveLastPreviousIndex = -1;
    id<MTLRenderPipelineState> m_particleReactiveUnionPipeline = nil;

    // Parsed puppet meshes are static for an object.  Cache the expanded,
    // sanitized WESkinVertex stream so each frame only updates dynamic bone
    // matrices instead of rebuilding all mesh vertices from MDL indices.
    struct PuppetSkinVertexCacheState {
      const void* meshVerticesPtr = nullptr;
      const void* meshIndicesPtr = nullptr;
      size_t meshVertexCount = 0;
      size_t meshIndexCount = 0;
      int boneCount = 0;
      bool valid = false;
      std::vector<WESkinVertex> vertices;
    };
    std::unordered_map<int, PuppetSkinVertexCacheState> m_puppetSkinVertexCache;

    struct SceneModelMeshCacheState {
      SceneModelMesh mesh;
      id<MTLBuffer> vertexBuffer = nil;
      id<MTLBuffer> indexBuffer = nil;
      uint32_t indexCount = 0;
      bool valid = false;
      bool failed = false;
    };
    std::unordered_map<std::string, SceneModelMeshCacheState> m_modelMeshCache;
    SceneModelMeshCacheState* ensureModelMeshCache(
        WallpaperEngine::Assets::AssetLocator& assets,
        const SceneModelObject& model);
    id<MTLTexture> m_modelDepthTexture = nil;
    NSUInteger m_modelDepthWidth = 0;
    NSUInteger m_modelDepthHeight = 0;
    NSUInteger m_modelDepthSampleCount = 1;
    uint64_t m_modelDepthClearedFrame = UINT64_MAX;
    id<MTLTexture> modelDepthTextureForColorTarget(id<MTLTexture> colorTexture);

    id<MTLSamplerState> m_sampler;
    id<MTLSamplerState> m_samplerClamp;
    // Scene Bloom downsamples sub-pixel highlights, so it needs linear
    // minification without changing the legacy sampler used by other passes.
    id<MTLSamplerState> m_samplerBloom;
    id<MTLSamplerState> m_samplerRepeat;
    id<MTLSamplerState> m_samplerText;
    id<MTLSamplerState> m_samplerModelClamp;
    id<MTLSamplerState> m_samplerModelRepeat;
    // Particle-only sampler: linear on minification (clamp-to-edge).  See
    // SceneRenderer.mm for rationale (rope-ribbon V noise smoothing).
    id<MTLSamplerState> m_samplerParticle;
    id<MTLDepthStencilState> m_depthNoWrite;
    std::unordered_map<uint32_t, id<MTLDepthStencilState>> m_dsCache;

    struct SamplerSlotCacheEntry {
      uint64_t hash = 0;
      std::array<std::string, 16> names;
      std::array<id<MTLSamplerState>, 16> samplers;
    };
    std::unordered_map<uint64_t, SamplerSlotCacheEntry> m_samplerSlotCache;

    struct ActiveSceneLights {
      std::vector<glm::vec4> pointColor;
      std::vector<glm::vec4> pointOrigin;
      std::vector<glm::vec4> spotColor;
      std::vector<glm::vec4> spotOrigin;
      std::vector<glm::vec4> spotDirection;
      std::vector<glm::vec4> tubeColor;
      std::vector<glm::vec4> tubeOriginA;
      std::vector<glm::vec4> tubeOriginB;
      std::vector<glm::vec4> directionalColor;
      std::vector<glm::vec4> directionalDirection;
      std::vector<glm::mat4> shadowProjection;
      std::vector<glm::vec4> shadowProjectionTransform;
      id<MTLTexture> directionalShadowAtlas = nil;
      id<MTLSamplerState> directionalShadowSampler = nil;
      std::array<glm::vec3, 4> legacyPositions = {
          glm::vec3(0.0f), glm::vec3(0.0f), glm::vec3(0.0f), glm::vec3(0.0f)};
      std::array<glm::vec4, 3> legacyColorPremultiplied = {
          glm::vec4(0.0f), glm::vec4(0.0f), glm::vec4(0.0f)};
      std::array<glm::vec4, 4> legacyColorRadius = {
          glm::vec4(0.0f), glm::vec4(0.0f), glm::vec4(0.0f), glm::vec4(0.0f)};
      uint32_t legacyCount = 0;

      void clear() {
        pointColor.clear();
        pointOrigin.clear();
        spotColor.clear();
        spotOrigin.clear();
        spotDirection.clear();
        tubeColor.clear();
        tubeOriginA.clear();
        tubeOriginB.clear();
        directionalColor.clear();
        directionalDirection.clear();
        shadowProjection.clear();
        shadowProjectionTransform.clear();
        directionalShadowAtlas = nil;
        directionalShadowSampler = nil;
        legacyPositions = {glm::vec3(0.0f), glm::vec3(0.0f), glm::vec3(0.0f), glm::vec3(0.0f)};
        legacyColorPremultiplied = {glm::vec4(0.0f), glm::vec4(0.0f), glm::vec4(0.0f)};
        legacyColorRadius = {glm::vec4(0.0f), glm::vec4(0.0f), glm::vec4(0.0f), glm::vec4(0.0f)};
        legacyCount = 0;
      }
    } m_activeSceneLights;
    SceneDirectionalShadowState m_directionalShadow;

    struct ParticleCPU {
      struct ChildCPU {
        struct Instance {
          vector_float3 posScene = vector_float3{0.0f, 0.0f, 0.0f};
          vector_float3 velScene = vector_float3{0.0f, 0.0f, 0.0f};
          vector_float3 followOffsetScene = vector_float3{0.0f, 0.0f, 0.0f};
          bool followParent = false;
          float age = 1.0f;
          float lifetime = 0.0f;
          float sizeScene = 0.0f;
          float sizeSceneInit = 0.0f;
          vector_float3 rotation = vector_float3{0.0f, 0.0f, 0.0f};
          vector_float3 angularVelocity = vector_float3{0.0f, 0.0f, 0.0f};
          float baseAlpha = 1.0f;
          float baseAlphaInit = 1.0f;
          float oscPosFreq = 0.0f;
          float oscPosPhase = 0.0f;
          float oscPosScale = 0.0f;
          float oscAlphaFreq = 0.0f;
          float oscAlphaPhase = 0.0f;
          float oscAlphaScaleMin = 1.0f;
          float oscAlphaScaleMax = 1.0f;
          float oscSizeFreq = 0.0f;
          float oscSizePhase = 0.0f;
          float oscSizeScaleMin = 1.0f;
          float oscSizeScaleMax = 1.0f;
          vector_float4 color = vector_float4{1.0f, 1.0f, 1.0f, 1.0f};
          float frame = 0.0f;
          float frameTimer = 0.0f;
          float randomScalar = 0.0f;
          uint32_t spawnSeed = 0;
        };

        bool enabled = false;
        float emitterAccumulator = 0.0f;
	        uint32_t emitterInstantRemaining = 0;
	        uint32_t respawnCount = 0;
	        uint32_t baseSeed = 0;
	        SceneParticleRandom rng;
	        std::vector<Instance> instances;
	      };

      vector_float3 posScene;
      vector_float3 posSpawn = vector_float3{0.0f, 0.0f, 0.0f};
      vector_float3 velScene;
      // Immutable spawn state for age-addressable motion. These fields are
      // populated after every authored initializer has consumed RNG, so the
      // analytic path preserves the existing spawn distribution and random
      // sequence while avoiding per-frame temporal integration.
      vector_float3 motionInitialVelocity = vector_float3{0.0f, 0.0f, 0.0f};
      vector_float3 motionInitialRotation = vector_float3{0.0f, 0.0f, 0.0f};
      float age;
      float lifetime;
      float sizeScene;
      float sizeSceneInit;
      vector_float3 rotation;
      vector_float3 angularVelocity;
      float baseAlpha;
      float baseAlphaInit;
      float oscPosFreq;
      float oscPosPhase;
      float oscPosScale;
      float oscAlphaFreq;
      float oscAlphaPhase;
      float oscAlphaScaleMin;
      float oscAlphaScaleMax;
      float oscSizeFreq;
      float oscSizePhase;
      float oscSizeScaleMin;
      float oscSizeScaleMax;

      vector_float4 color;
      float frame;
      float frameTimer;
      float randomScalar = 0.0f;
      uint32_t spawnSeed = 0;
      // Per-particle state for the per-frame `turbulence` operator.
      // turbOpPhase advances each frame by dt*timescale; turbOpSpeed is a
      // random per-particle speed in [speedmin, speedmax].
      float turbOpPhase = 0.0f;
      float turbOpSpeed = 0.0f;
      // Per-particle state for the `turbulentvelocityrandom` initializer
      // when used as a continuous flow field (rope renderer path).  At
      // spawn we sample a random speed in [turbulentSpeedMin, Max] and a
      // phase offset in [0, turbulentPhaseMax]; every substep velocity is
      // overwritten with (flow-field direction) × turbulentSpeed so all
      // particles at the same (pos, time) follow the same streamline.
      float turbulentSpeed = 0.0f;
      float turbulentPhase = 0.0f;
      // Position history for rope-renderer ribbon tessellation.  Stores
      // the last K positions (K = subdivision+1) so we can draw a smooth
      // ribbon connecting them.  Only populated for rope renderer.
      std::vector<vector_float3> posHistory;
      float posHistoryTimer = 0.0f;
      // Number of populated slots at the tail of posHistory (grows as
      // the ribbon ages).  Slots [K - posHistoryCount .. K-1] are valid;
      // earlier slots are still set to the spawn position.  Segments are
      // only emitted for consecutive valid slots, so the ribbon grows
      // smoothly from the spawn point rather than popping into existence
      // with K zero-length segments.
      int posHistoryCount = 0;
      struct TrailHistoryPoint {
        vector_float3 position{0.0f, 0.0f, 0.0f};
        float timeSeconds = 0.0f;
      };
      // RopeTrail is a per-particle trajectory history. It is separate from
      // Rope's cross-particle chain: the live particle is the trail head and
      // older samples form the tail.
      std::vector<TrailHistoryPoint> trailHistory;
      std::vector<ChildCPU> childParticles;
    };

    struct ParticleSystemState {
      static constexpr size_t kUniformFrameSignatureSize = 26;
      struct TemporalMotionSnapshot {
        glm::vec3 position{0.0f};
        glm::vec3 rotation{0.0f};
        float halfSize = 0.0f;
      };
      struct PreparedDrawPlan {
        const SceneParticleObject* object = nullptr;
        bool useRopeShader = false;
        bool useTrail = false;
        uint32_t featureMask = 0;
        int blendingMode = 0;
        uint64_t targetPixelFormat = 0;
        uint8_t targetSampleCount = 1;
        std::string texture0Name;
        std::string normalmapName;
        std::string composeMaskName;
        id<MTLTexture> texture0 = nullptr;
        id<MTLTexture> normalmap = nullptr;
        id<MTLTexture> composeMask = nullptr;
        int spritesheetCols = 0;
        int spritesheetRows = 0;
        int spritesheetFrames = 0;
        bool spritesheetNpot = false;
        float spritesheetFrameWidth = 0.0f;
        float spritesheetFrameHeight = 0.0f;
        float textureRatio = 1.0f;
        glm::vec4 textureResolution0{1.0f};
        float textureFormat = 0.0f;
        float normalmapFormat = 0.0f;
        uint8_t weBlendMode = 0;
        const Metal::WEPipeline* pipeline = nullptr;
      };
      std::vector<ParticleCPU> particles;
      ParticleMotionPlan motionPlan;
      const SceneParticleObject* motionPlanObject = nullptr;
      bool motionPlanInitialized = false;
      std::vector<float> emitterAccumulators;
      std::vector<uint32_t> emitterInstantRemaining;
      float lastTimeSeconds = -1.0f;
      // WE instanceoverride.rate is a particle-system clock rate, not merely
      // an emitter-count multiplier.  Keep an integrated local clock so
      // scripted rate changes remain continuous and time-driven operators use
      // the same domain as age, movement, and emission.
      float simulationTimeSeconds = 0.0f;
      // RopeTrail uses one system-wide snapshot clock. At each tick every
      // live particle copies its current position into a fixed-size history
      // ring; the interval is renderer.length / renderer.segments.
      float ropeTrailSampleTimer = 0.0f;
      float ropeTrailSampleInterval = 0.0f;
      std::vector<float> ropeTrailSampleTimes;
      bool didInitialBurst = false;
      bool didInitialPrewarm = false;
      SceneParticleRandom rng;
      id<MTLBuffer> instanceBuffer;
      size_t instanceCapacity = 0;
      id<MTLBuffer> temporalMotionBuffer;
      size_t temporalMotionCapacity = 0;
      std::unordered_map<std::uint64_t, TemporalMotionSnapshot>
          previousTemporalMotionSnapshots;
      std::unordered_map<std::uint64_t, TemporalMotionSnapshot>
          currentTemporalMotionSnapshots;
      std::uint64_t temporalMotionSnapshotFrame = UINT64_MAX;
      glm::mat4 temporalMotionPreviousMvp{1.0f};
      bool temporalMotionPreviousMvpValid = false;
      // Cached transform-only particle uniform state. The signature includes
      // every input used to build these matrices/eye values; dynamic shader
      // values such as time and particle material properties are not cached.
      bool uniformFrameCacheValid = false;
      std::array<float, kUniformFrameSignatureSize> uniformFrameSignature{};
      glm::mat4 uniformFrameModel{1.0f};
      glm::mat4 uniformFrameMvp{1.0f};
      glm::mat4 uniformFrameModelInv{1.0f};
      glm::vec3 uniformFrameEye{0.0f};
      std::vector<PreparedDrawPlan> preparedDrawPlans;
    };

    std::unordered_map<int, ParticleSystemState> m_particleSystems;
  std::vector<uint8_t> m_vsUniformScratch;
  std::vector<uint8_t> m_fsUniformScratch;
  std::vector<uint8_t> m_particleVsUniformScratch;
  std::vector<uint8_t> m_particleFsUniformScratch;
  std::vector<uint8_t> m_plainUniformScratch;
  std::vector<uint8_t> m_particlePlainUniformScratch;

    Metal::ComboMask comboMaskForPass(const ScenePass& pass) const;

  public:
    struct FragmentUniforms {
      float time;
      vector_float2 resolution;
      float maskFlipY;
      vector_float2 uvScale;
      vector_float2 uvOffset;
      vector_float2 posScale = {1.0f, 1.0f};
      vector_float2 posOffset = {0.0f, 0.0f};
      // posRotCS = (cos, sin) of an in-plane (Z-axis) rotation applied
      // to (pos - posOffset), then translated back by posOffset.  Default
      // (1, 0) = identity.  Currently honored by vs_xform_quad only — the
      // fullscreen triangle ignores it for backward compatibility.
      vector_float2 posRotCS = {1.0f, 0.0f};
      vector_float4 bloomParams0 = {0.0f, 0.0f, 1.0f, 1.0f};
      vector_float4 bloomParams1 = {1.0f, 0.0f, 0.0f, 0.0f};
      // Optional exact clip-space affine half-basis used by transformed
      // compose-owner flushes: xy = local +X, zw = local +Y. A zero vector
      // keeps the historical scale+rotation interpretation above.
      vector_float4 posAffineBasis = {0.0f, 0.0f, 0.0f, 0.0f};
    };

    enum class BufferBindingKind : uint8_t {
      None = 0,
      Bytes,
      Buffer,
    };

    struct EncoderBindings {
      static constexpr size_t kMaxBuffers = 32;
      static constexpr size_t kMaxFragmentTextures = 32;
      std::array<id<MTLTexture>, kMaxFragmentTextures> fsTextures = {};
      std::array<id<MTLSamplerState>, kMaxFragmentTextures> fsSamplers = {};
      std::array<uint64_t, kMaxBuffers> vsBytesHash = {};
      std::array<uint64_t, kMaxBuffers> fsBytesHash = {};
      std::array<uint32_t, kMaxBuffers> vsBytesSize = {};
      std::array<uint32_t, kMaxBuffers> fsBytesSize = {};
      std::array<BufferBindingKind, kMaxBuffers> vsBindingKinds = {};
      std::array<BufferBindingKind, kMaxBuffers> fsBindingKinds = {};
      std::array<id<MTLBuffer>, kMaxBuffers> vsBuffers = {};
      std::array<NSUInteger, kMaxBuffers> vsBufferOffsets = {};
      std::array<id<MTLBuffer>, kMaxBuffers> fsBuffers = {};
      std::array<NSUInteger, kMaxBuffers> fsBufferOffsets = {};
      id<MTLDepthStencilState> depthState = nil;
      id<MTLRenderPipelineState> pipelineState = nil;
      int cullMode = -1;
      MTLViewport viewport = {};
      MTLScissorRect scissor = {};
      bool hasViewport = false;
      bool hasScissor = false;
      bool valid = false;

      void reset() {
        fsTextures.fill(nil);
        fsSamplers.fill(nil);
        vsBytesHash.fill(0);
        fsBytesHash.fill(0);
        vsBytesSize.fill(0);
        fsBytesSize.fill(0);
        vsBindingKinds.fill(BufferBindingKind::None);
        fsBindingKinds.fill(BufferBindingKind::None);
        vsBuffers.fill(nil);
        vsBufferOffsets.fill(0);
        fsBuffers.fill(nil);
        fsBufferOffsets.fill(0);
        depthState = nil;
        pipelineState = nil;
        cullMode = -1;
        hasViewport = false;
        hasScissor = false;
        valid = true;
      }
    };

  private:
    static uint64_t fnv1a64(const void* data, size_t len);
    static bool shouldBindBytes(EncoderBindings& bindings,
                                bool isVertexStage,
                                uint32_t index,
                                const void* data,
                                size_t len);
    static void bindViewportAndScissor(id<MTLRenderCommandEncoder> enc,
                       id<MTLTexture> dst,
                       std::optional<MTLScissorRect> scissor,
                       EncoderBindings* bindings);
    static bool shouldBindVertexBuffer(EncoderBindings& bindings,
                                       uint32_t index,
                                       id<MTLBuffer> buffer,
                                       NSUInteger offset);
    static bool shouldBindFragmentBuffer(EncoderBindings& bindings,
                                         uint32_t index,
                                         id<MTLBuffer> buffer,
                                         NSUInteger offset);

    bool drawFullscreenIntoEncoder(id<MTLRenderCommandEncoder> enc,
          id<MTLTexture> dst,
          const std::array<id<MTLTexture>, 16>& textures,
              Metal::ShaderKind kind,
              Metal::ComboMask comboMask,
              Metal::BlendMode blend,
              const FragmentUniforms& uniforms,
              std::optional<MTLScissorRect> scissor,
              EncoderBindings* bindings = nullptr);

    bool drawFullscreen(id<MTLCommandBuffer> cmd,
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
              StandaloneEncoderSource source);

    void prepareWETextureSamplerBindingsCtx(
        WallpaperEngine::Assets::AssetLocator& assets,
        const Metal::WEPipeline& pipeline,
        const std::string& shaderBase,
        const std::map<std::string, int>& pipelineCombos,
        const std::array<std::string, 16>* textureNames,
        float timeSeconds,
        std::array<id<MTLTexture>, 16>& texSlots,
        std::array<id<MTLSamplerState>, 16>& effectiveSamplers);
    void bindWETextureSamplerBindingsCtx(
        id<MTLRenderCommandEncoder> enc,
        const Metal::WEPipeline& pipeline,
        const std::array<id<MTLTexture>, 16>& texSlots,
        const std::array<id<MTLSamplerState>, 16>& effectiveSamplers,
        bool hasMotionOutput,
        id<MTLTexture> previousMotionTexture,
        EncoderBindings* bindings);
    std::optional<glm::vec4> bindWEVertexGeometryCtx(
        id<MTLRenderCommandEncoder> enc,
        const Metal::WEPipeline& pipeline,
        const std::string& shaderBase,
        const std::array<std::string, 16>* textureNames,
        float timeSeconds,
        std::optional<vector_float2> uvScale,
        std::optional<vector_float2> uvOffset,
        WEQuadSpace quadSpace,
        const std::optional<std::array<WEQuadVertex, 6>>& customVertices,
        bool pipelineHasSkinning,
        EncoderBindings* bindings);
    bool drawWEBoundGeometryCtx(
        id<MTLRenderCommandEncoder> enc,
        const Metal::WEPipeline& pipeline,
        bool pipelineHasSkinning,
        EncoderBindings* bindings);
    const glm::vec4& resolveWETextureResolutionCtx(
        int slot,
        const std::array<id<MTLTexture>, 16>& texSlots,
        const std::array<std::string, 16>* textureNames,
        std::array<glm::vec4, 16>& textureResolutionCache,
        std::array<bool, 16>& textureResolutionReady);
    void applyWEPackedBuiltinUniformsCtx(
        const Metal::WEUniformLayout& layout,
        std::vector<uint8_t>& ubo,
        const Metal::WEPipeline& pipeline,
        const SceneRuntime& scene,
        float shaderTimeSeconds,
        float timeSeconds,
        float motionDeltaTime,
        float objectAlpha,
        const glm::vec4& objectColor4,
        const glm::vec4& foldedObjectColor4,
        const std::optional<glm::mat4>& modelMatrix,
        const std::optional<glm::mat4>& modelViewProjMatrix,
        const glm::mat4& effectTexProjection,
        const glm::mat4& effectTexProjectionInverse,
        const glm::vec2& mousePos,
        const glm::vec2& mousePosLast,
        const glm::vec4& pointerState,
        id<MTLTexture> dst,
        const std::optional<glm::mat4>& viewProjMatrix,
        const std::optional<glm::vec4>& activeSpritesheetUv,
        const std::array<id<MTLTexture>, 16>& texSlots,
        const std::array<std::string, 16>* textureNames,
        std::array<glm::vec4, 16>& textureResolutionCache,
        std::array<bool, 16>& textureResolutionReady);
    void writeWEPlainUniformCtx(
        id<MTLRenderCommandEncoder> enc,
        const Metal::WEPlainUniform& uniform,
        bool isVertexStage,
        const Metal::WEPipeline& pipeline,
        const std::vector<uint8_t>& vsUBO,
        const std::vector<uint8_t>& fsUBO,
        const SceneRuntime& scene,
        const std::string& shaderBase,
        float shaderTimeSeconds,
        float timeSeconds,
        float motionDeltaTime,
        bool overridesLightshaftsShaderTime,
        float objectAlpha,
        const glm::vec4& objectColor4,
        const glm::vec4& foldedObjectColor4,
        const std::optional<glm::mat4>& modelMatrix,
        const std::optional<glm::mat4>& modelViewProjMatrix,
        const glm::mat4& effectTexProjection,
        const glm::mat4& effectTexProjectionInverse,
        const glm::vec2& mousePos,
        const glm::vec2& mousePosLast,
        const glm::vec4& pointerState,
        id<MTLTexture> dst,
        const std::optional<glm::mat4>& viewProjMatrix,
        const std::optional<glm::vec4>& activeSpritesheetUv,
        const WallpaperEngine::Data::Model::UserSettingUniquePtr* materialSetting,
        const std::optional<float>& materialFloatValue,
        const std::optional<glm::vec4>& foldedMaterialColor4,
        float waterwavesStrengthScale,
        float shakeStrengthScale,
        float lightshaftsRenderingIntensityScale,
        bool remapsAutoSwaySpace,
        const std::optional<vector_float2>& textureSpacePositionScale,
        const std::optional<vector_float2>& textureSpacePositionOffset,
        float autoSwayScalarScale,
        const std::array<id<MTLTexture>, 16>& texSlots,
        const std::array<std::string, 16>* textureNames,
        std::array<glm::vec4, 16>& textureResolutionCache,
        std::array<bool, 16>& textureResolutionReady,
        EncoderBindings* bindings);

    bool drawWEFullscreenIntoEncoder(id<MTLRenderCommandEncoder> enc,
                                     WallpaperEngine::Assets::AssetLocator& assets,
                                     SceneRuntime& scene,
                                     const ScenePass& pass,
                                     id<MTLTexture> dst,
                                     const std::array<id<MTLTexture>, 16>& textures,
                                     const std::array<std::string, 16>* textureNames,
                const std::array<id<MTLSamplerState>, 16>& samplers,
                const std::map<std::string, int>& combos,
                std::optional<uint8_t> blendModeOverride,
                float objectAlpha,
                const glm::vec4& objectColor4,
                std::optional<glm::mat4> modelMatrix,
                std::optional<glm::mat4> viewProjMatrix,
                std::optional<glm::mat4> modelViewProjMatrix,
                std::optional<MTLScissorRect> scissor,
                std::optional<vector_float2> uvScale,
                std::optional<vector_float2> uvOffset,
                WEQuadSpace quadSpace,
                std::optional<std::array<WEQuadVertex, 6>> customVertices,
                float timeSeconds,
                EncoderBindings* bindings = nullptr,
                std::optional<MTLColorWriteMask> writeMaskOverride = std::nullopt,
                int8_t framebufferFetchTexSlot = -1,
                float textureSpaceStrengthScale = 1.0f,
                std::optional<vector_float2> textureSpacePositionScale = std::nullopt,
                std::optional<vector_float2> textureSpacePositionOffset = std::nullopt,
                float textureSpaceScalarScale = 1.0f,
                const Metal::WEPipeline* preflightPipeline = nullptr,
                bool hasMotionOutput = false,
                float motionDeltaTime = 0.0f,
                id<MTLTexture> previousMotionTexture = nil,
                std::optional<glm::mat4> effectTextureProjectionMatrix = std::nullopt);

    bool drawWEFullscreen(id<MTLCommandBuffer> cmd,
                WallpaperEngine::Assets::AssetLocator& assets,
                SceneRuntime& scene,
                const ScenePass& pass,
                id<MTLTexture> dst,
                const std::array<id<MTLTexture>, 16>& textures,
            const std::array<std::string, 16>* textureNames,
                const std::array<id<MTLSamplerState>, 16>& samplers,
                const std::map<std::string, int>& combos,
                std::optional<uint8_t> blendModeOverride,
                float objectAlpha,
                const glm::vec4& objectColor4,
                std::optional<glm::mat4> modelMatrix,
                std::optional<glm::mat4> viewProjMatrix,
                std::optional<glm::mat4> modelViewProjMatrix,
                std::optional<MTLScissorRect> scissor,
                std::optional<vector_float2> uvScale,
                std::optional<vector_float2> uvOffset,
                WEQuadSpace quadSpace,
                std::optional<std::array<WEQuadVertex, 6>> customVertices,
                bool preserveDestination,
                bool destinationKnownEmpty,
                float timeSeconds,
                EncoderBoundaryStats* boundaryStats,
                StandaloneEncoderSource source,
          std::optional<MTLClearColor> clearColor = std::nullopt,
                std::optional<MTLColorWriteMask> writeMaskOverride = std::nullopt,
                // MSAA support: when `dst` is a multisample texture
                // (sampleCount > 1), provide a single-sample `resolveDst`
                // of the same size; the render pass will resolve the
                // multisample result into it on endEncoding.  Callers
                // that don't use MSAA pass nil.
		                id<MTLTexture> resolveDst = nil,
		                id<MTLTexture> motionDst = nil,
		                float motionDeltaTime = 0.0f,
		                id<MTLTexture> previousMotionTexture = nil,
		                id<MTLTexture> motionCoverageDst = nil,
		                const Metal::WEPipeline* motionPreflightPipeline = nullptr,
		                bool motionStoreDontCare = false,
		                std::optional<glm::mat4> effectTextureProjectionMatrix = std::nullopt,
                        const SceneObject* gpuProfileObject = nullptr,
                        const std::string* gpuProfileDstName = nullptr,
                        bool preserveMotionAttachments = false);

    // --- Extracted sub-methods of render() (S3/S4 split) -------------------
    // Utility methods that operate on the per-frame context.
    void endSceneEncoderCtx(RenderFrameContext& ctx, EncoderBreakReason reason);
    void invalidateFullPingPongSyncCtx(RenderFrameContext& ctx);
    id<MTLRenderCommandEncoder> ensureSceneEncoderCtx(
        RenderFrameContext& ctx,
        const ScenePass& pass,
        id<MTLTexture> dst,
        const std::map<std::string, int>& combos,
        std::optional<uint8_t> blendModeOverride,
        bool preserveDestination,
        bool destinationKnownEmpty,
        std::optional<MTLClearColor> clearColor,
        std::optional<MTLColorWriteMask> writeMaskOverride,
        const Metal::WEPipeline** outPreflightPipeline = nullptr,
        // Optional cache-hit shortcut. The caller must supply a pipeline from
        // the exact same full get() key; only depth is cheaply rechecked here.
        const Metal::WEPipeline* preflightPipelineHint = nullptr);
    void flushPendingColorBlendBatchCtx(RenderFrameContext& ctx);
    std::array<id<MTLSamplerState>, 16> buildSamplerSlotsCtx(
        const std::array<std::string, 16>& names);
    id<MTLTexture> sampleableSceneTextureCtx(RenderFrameContext& ctx,
                                              id<MTLTexture> texture,
                                              const std::string& textureName);
    void ensureFrameHasContentCtx(RenderFrameContext& ctx);
    void presentFrameCtx(RenderFrameContext& ctx);
    void closeFrameCtx(RenderFrameContext& ctx,
                       bool composeFBOChildStatsEnabled);
    RenderFrameContext makeFrameTargetContext(
        SceneRuntime& scene,
        WallpaperEngine::Assets::AssetLocator& assets,
        id<MTLCommandBuffer> cmd,
        id<MTLTexture> drawableTexture,
        float timeSeconds,
        Metal::OutputScalingMode outputScalingMode,
        bool aggressiveOptimizationEnabled,
        Metal::DynamicDistortionQuality dynamicDistortionQuality,
        bool deferredFinalRoiEnabled,
        bool lazyImagePingRtsEnabled,
        bool puppetEffectCompactionEnabled,
        bool puppetSparseTemporalEffectsEnabled,
        id<MTLTexture> temporalMotionTexture,
        bool shaderMotionOutputEnabled,
        id<MTLTexture> temporalReactiveMaskTexture,
        float textSupersampleScale,
        bool maskBoundaryReconstructionEnabled,
        float maskBoundaryReconstructionScale,
        RenderResolutionContext resolutionContext);
    void prepareFrameResources(
        SceneRuntime& scene,
        WallpaperEngine::Assets::AssetLocator& assets,
        float playbackTimeScale);
    float advanceFrameInputAndClock(
        SceneRuntime& scene,
        float timeSeconds,
        float playbackTimeScale,
        bool preserveSimulationElapsedTime);
    void updateFrameParallax(SceneRuntime& scene, float dtSeconds);
    void updateActiveSceneLights(
        const SceneRuntime& scene,
        TransformResolver& transformResolver);
    void refreshLayerCompositeSourceIds(
        const SceneRuntime& scene,
        TransformResolver& transformResolver,
        const PreparedRenderPlanCache& preparedPlan);
    uint64_t aggressiveStaticFrameHashCtx(
        const RenderFrameContext& ctx,
        const std::vector<const SceneObject*>& objects,
        const std::unordered_set<int>& activeNamedObjectAnimationIds) const;
    void dumpFrameStageCtx(RenderFrameContext& ctx, const std::string& stage);
    void dumpFrameAfterObjectCtx(RenderFrameContext& ctx,
                                 const SceneObject& object,
                                 const char* tag);
    void renderObjectParticlePhaseCtx(
        RenderFrameContext& ctx,
        bool composeFBOEnabled,
        const std::unordered_set<int>& activeNamedObjectAnimationIds);

    // Image-object render helpers extracted from renderImageObjectImpl /
    // renderPassthroughOwnerEffectsCtx (behavior-preserving; defined in
    // SceneRendererImageObject.mm so they can see the file-static combo caches).
    // AutoSway subrect-canvas position/scalar remaps for a single effect pass
    // (geometry captured by the original [&] lambdas → explicit params).
    std::optional<vector_float2> autoSwayPositionScaleForPassCtx(
        const ScenePass& pass, bool usesSubrectCanvas,
        const glm::vec2& croppedSize, const glm::vec2& effectCanvasSize);
    std::optional<vector_float2> autoSwayPositionOffsetForPassCtx(
        const ScenePass& pass, bool usesSubrectCanvas, const glm::vec2& effectCanvasSize,
        const glm::vec2& visibleOffsetInLogical, const glm::vec2& effectGuardPadPx);
    float autoSwayScalarScaleForPassCtx(
        const ScenePass& pass, bool usesSubrectCanvas,
        const glm::vec2& croppedSize, const glm::vec2& effectCanvasSize);
    float textureSpaceStrengthScaleForPassCtx(
        const ScenePass& pass, const SceneObject& obj, bool usesSubrectCanvas,
        const glm::vec2& croppedSize, const glm::vec2& effectCanvasSize);
    void logAutoSwayRemapForPassCtx(
        const ScenePass& pass, const SceneObject& obj, bool usesSubrectCanvas,
        const glm::vec2& croppedSize, const glm::vec2& effectCanvasSize,
        const glm::vec2& visibleOffsetInLogical, const glm::vec2& effectGuardPadPx);
    float effectTargetBaseScaleForNameCtx(RenderFrameContext& ctx, const std::string& name);
    std::string resolveLocalizedEffectTargetCtx(
        const ScenePass& pass, const std::string& targetName,
        const std::unordered_map<std::string, std::string>& localizedEffectTargetAliases);
    bool ensureTextEffectPingTargetsCtx(RenderFrameContext& ctx, const SceneObject& obj,
                                        ImageObjectRenderCursor& cur);
    std::string textEffectPingNameForCtx(const SceneObject& obj, id<MTLTexture> tex,
                                         ImageObjectRenderCursor& cur);
    bool ensureDistortPingTargetsCtx(RenderFrameContext& ctx,
                                     ImageObjectRenderCursor& cur,
                                     float distortionScaleX,
                                     float distortionScaleY,
                                     int objW, int objH,
                                     const std::string& distortPingA,
                                     const std::string& distortPingB,
                                     bool resolutionPolicyRequested,
                                     bool maskedObject);
    float viewportEffectGuardForDstCtx(RenderFrameContext& ctx, id<MTLTexture> dstRef);
    // Mask-scissor cluster (subrect-canvas effect placement). Hoisted from the
    // renderImageObjectImpl [&] lambdas; geometry + static env flags become params.
    glm::vec2 authoredTargetSizeForDstCtx(id<MTLTexture> dstRef);
    bool dstUsesSubrectMaskPlacementCtx(id<MTLTexture> dstRef, bool usesSubrectCanvas,
                                        const glm::vec2& effectCanvasSize);
    std::optional<MTLScissorRect> subrectEffectScissorForDstCtx(
        id<MTLTexture> dstRef, bool kSubrectEffectScissor, bool usesSubrectCanvas,
        const glm::vec2& croppedSize, const glm::vec2& effectCanvasSize,
        const glm::vec2& visibleOffsetInLogical, const glm::vec2& effectGuardPadPx,
        float kSubrectEffectScissorPadPx);
    void applyMaskScissorForBindingCtx(
        const std::string& maskName, id<MTLTexture> fileMask, id<MTLTexture> boundMask,
        id<MTLTexture> dstRef, std::optional<MTLScissorRect>& outScissor,
        bool enableMaskScissor, bool usesSubrectCanvas, const glm::vec2& effectCanvasSize);
    void drawEffectMaskDebugOverlayCtx(
        RenderFrameContext& ctx, bool debugEffectMaskGreen, id<MTLTexture> dstRef,
        const ScenePass& pass, const std::array<id<MTLTexture>, 16>& slots,
        const std::map<std::string, int>* combos, std::optional<MTLScissorRect> scissor);
    // Shader-motion local-RT helpers. Hoisted from the renderImageObjectImpl [&]
    // lambdas; captured bools become params, frameStats/assets re-alias from ctx.
    id<MTLTexture> localMotionTextureForColorTargetCtx(
        RenderFrameContext& ctx, const SceneObject& obj, bool localShaderMotionRtEnabled,
        bool composeLocalShaderMotionEnabled, const std::string& colorRtName,
        id<MTLTexture> colorTarget);
    id<MTLTexture> localMotionCoverageTextureForColorTargetCtx(
        RenderFrameContext& ctx, const SceneObject& obj, bool localShaderMotionRtEnabled,
        bool composeLocalShaderMotionEnabled, bool temporalCoverageRtDisabled,
        const std::string& colorRtName, id<MTLTexture> colorTarget);
    const Metal::WEPipeline* preflightMotionPipelineCtx(
        RenderFrameContext& ctx, bool localShaderMotionRtEnabled, bool temporalCoverageRtDisabled,
        const std::string& shaderName, const std::map<std::string, int>& preflightCombos,
        id<MTLTexture> colorTarget, uint8_t blendMode, std::optional<MTLColorWriteMask> writeMask,
        int8_t framebufferFetchTexSlot, uint8_t sampleCount, bool requestCoverage,
        const char* stage, bool requireCoverage = false);
    std::string alignedMaskNameForObjectCtx(
        const std::string& maskName, id<MTLTexture> dstRef, bool usesSubrectCanvas,
        const glm::vec2& croppedSize, const glm::vec2& visibleOffsetInLogical,
        const glm::vec2& effectGuardPadPx);
    // Shine-effect viewport-guard geometry cluster. Hoisted from the
    // renderImageObjectImpl [&] lambdas (capture only obj + free fns + each other).
    float shineGaussianRadiusPxCtx(const ScenePass& pass);
    float shineRayLengthForPassChainCtx(const SceneObject& obj, const ScenePass& pass);
    float shineRayRadiusPxCtx(const SceneObject& obj, const ScenePass& pass, id<MTLTexture> dstRef);
    std::optional<float> shineViewportEffectGuardForPassCtx(
        const SceneObject& obj, const ScenePass& pass, id<MTLTexture> dstRef);
    bool nextMainEffectPassWritesNonReactiveMotionCtx(
        const SceneObject& obj, const std::optional<size_t>& deferredFinalSceneEffectIndex,
        size_t effectPassIndex);
    // Effect-pass loop sub-phase: resolve this pass's texture bindings into texSlots.
    // MEDIA-adjacent (delegates to resolveTextureBinding for $media bindings); moved
    // verbatim so the media resolution is byte-identical — LIVE-VALIDATION PENDING.
    void resolveEffectPassBindingsCtx(
        RenderFrameContext& ctx, const SceneObject& obj, ImageObjectRenderCursor& cur,
        const EffectPassGeometry& geom, const ScenePass& pass, id<MTLTexture> dst,
        id<MTLTexture> maskSource, bool enableMaskScissor,
        std::unordered_map<std::string, std::string>& localizedEffectTargetAliases,
        std::unordered_set<std::string>& generatedMasks,
        std::unordered_set<std::string>& generatedAlignedMasks,
        std::array<id<MTLTexture>, 16>& texSlots, std::array<std::string, 16>& texNames,
        bool& passUsesFileMask, std::optional<MTLScissorRect>& passScissor);
    // Effect-pass loop sub-phase: post-draw finalize (debug overlay + cursor advance).
    void finalizeEffectPassDrawCtx(
        RenderFrameContext& ctx, const SceneObject& obj, ImageObjectRenderCursor& cur,
        const ScenePass& pass, id<MTLTexture> dst, const std::string& dstName,
        const std::array<id<MTLTexture>, 16>& texSlots,
        const std::optional<MTLScissorRect>& passScissor, bool distortionEligible,
        bool useTextEffectLocalPingForPass,
        bool framebufferFetchInPlace,
        const MainPingWritePlan* mainPingWritePlan,
        bool debugEffectMaskGreen);
    // Effect-pass loop sub-phase: non-WE (Metal-native) fallback effect draw.
    void drawEffectPassFallbackCtx(
        RenderFrameContext& ctx, ImageObjectRenderCursor& cur, bool useCopyScissoredEffectPass,
        Metal::ShaderKind kind, id<MTLTexture> dst, const std::array<id<MTLTexture>, 16>& texSlots,
        Metal::ComboMask mask, const FragmentUniforms& u, bool isFirstDrawPass, uint8_t effectiveBlend,
        const std::optional<MTLScissorRect>& passScissor,
        const std::optional<MTLScissorRect>& effectDrawScissor);
    // Effect-pass loop sub-phase: text-effect local-RT destination override.
    void maybeApplyTextEffectLocalRTCtx(
        RenderFrameContext& ctx, const SceneObject& obj, ImageObjectRenderCursor& cur,
        const ScenePass& pass, size_t effectPassIndex,
        std::unordered_map<std::string, std::string>& localizedEffectTargetAliases,
        std::string& dstName);
    // Effect-pass loop sub-phase: precise-blur local-RT destination override.
    void maybeApplyPreciseBlurLocalRTCtx(
        RenderFrameContext& ctx, const SceneObject& obj, ImageObjectRenderCursor& cur,
        const ScenePass& pass, size_t effectPassIndex,
        std::unordered_map<std::string, std::string>& localizedEffectTargetAliases,
        std::string& dstName);
    // Effect-pass loop sub-phase: shine local-RT destination override.
    void maybeApplyShineLocalRTCtx(
        RenderFrameContext& ctx, const SceneObject& obj, ImageObjectRenderCursor& cur,
        const ScenePass& pass, size_t effectPassIndex, float shineRTScale,
        std::unordered_map<std::string, std::string>& localizedEffectTargetAliases,
        std::string& dstName);
    // Effect-pass loop sub-phase: refine this pass's scissor (subrect + viewport).
    void applyEffectPassScissorsCtx(
        RenderFrameContext& ctx, const SceneObject& obj, const EffectPassGeometry& geom,
        const ScenePass& pass, size_t effectPassIndex, id<MTLTexture> dst,
        const std::string& dstName, bool useAspectFit, bool kSubrectEffectScissor,
        float kSubrectEffectScissorPadPx, std::optional<MTLScissorRect>& passScissor,
        bool& passUsesSubrectScissor, bool& passUsesViewportScissor);
    id<MTLTexture> alignedMaskTextureForObjectCtx(
        RenderFrameContext& ctx, ImageObjectRenderCursor& cur,
        std::unordered_set<std::string>& generatedAlignedMasks,
        bool usesSubrectCanvas, const glm::vec2& croppedSize, const glm::vec2& effectCanvasSize,
        const glm::vec2& visibleOffsetInLogical, const glm::vec2& effectGuardPadPx,
        const std::string& maskName, id<MTLTexture> fileMask, id<MTLTexture> dstRef,
        std::string* outAlignedName = nullptr);
    void traceEffectPassCtx(const SceneObject& obj, bool effectPassTraceObject,
                            size_t effectPassIndex, const ScenePass& pass,
                            const char* stage, const std::string& extra = std::string());
    std::optional<MTLColorWriteMask> effectiveWriteMaskCtx(RenderFrameContext& ctx,
                                                           const ScenePass& pass);
    void applyForceOpaqueAlphaComboCtx(const ScenePass& pass,
                                       const std::array<std::string, 16>& names,
                                       std::map<std::string, int>& combos,
                                       float alphaForOpaque);
    void applySamplerComboDefaultsCtx(RenderFrameContext& ctx,
                                      const std::string& shaderName,
                                      const std::array<std::string, 16>& names,
                                      std::map<std::string, int>& combos);
    int samplerComboSlotCtx(RenderFrameContext& ctx,
                            const std::string& shaderName,
                            const std::string& combo,
                            int fallbackSlot);
    const std::map<int, std::string>& samplerModesForShaderCtx(
        RenderFrameContext& ctx, const std::string& shaderName);
    void applyLegacyMaskRemapCtx(RenderFrameContext& ctx,
                                 const std::string& shaderName,
                                 std::array<id<MTLTexture>, 16>& texSlots,
                                 std::array<std::string, 16>& texNames);
    bool shaderAllowsDeferredFinalLocalRTCtx(RenderFrameContext& ctx,
                                             const std::string& shaderName);
    void applyPuppetCombosCtx(const std::optional<PuppetSkinningData>& puppetSkinning,
                              std::map<std::string, int>& combos);
    PuppetEffectCompactExecutionResult executePuppetEffectCompact(
        RenderFrameContext& ctx,
        const SceneObject& obj,
        ImageObjectRenderCursor& cur,
        const PuppetEffectCompactExecutionRequest& request);
    PuppetSparseEffectExecutionResult executePuppetSparseEffect(
        RenderFrameContext& ctx,
        const SceneObject& obj,
        ImageObjectRenderCursor& cur,
        const PuppetSparseEffectExecutionRequest& request);
    void populatePuppetSkinGeometryCtx(const SceneObject& obj, int boneCount,
                                       const glm::vec2& objSize,
                                       PuppetSkinningData& skin);
    void buildPuppetSkinningCtx(RenderFrameContext& ctx, const SceneObject& obj,
                                const glm::vec2& authoredOriginScreen,
                                const glm::vec2& objSize,
                                const glm::mat4& puppetMvp,
                                id<MTLTexture> baseTexture,
                                std::optional<PuppetSkinningData>& puppetSkinning);
    void renderPuppetAlbedoRouteCtx(RenderFrameContext& ctx, const SceneObject& obj,
                                    ImageObjectRenderCursor& cur,
                                    PuppetRenderState& pstate,
                                    bool usePuppetFinalSkinning,
                                    const glm::vec2& objSize,
                                    const glm::vec2& puppetAlbedoPad,
                                    const std::string& baseTextureName);
    PuppetClipGraphDrawResult drawPuppetClipGraphCtx(
        RenderFrameContext& ctx, const SceneObject& obj,
        const PuppetClipGraphDrawRequest& request);
    void dumpObjectRtTextureCtx(RenderFrameContext& ctx, const SceneObject& obj,
                                bool dumpObjectRt, int& dumpObjectRtIndex,
                                id<MTLTexture> tex, const std::string& stage);
    std::optional<MTLScissorRect> intersectWithViewportScissorCtx(
        const RenderFrameContext& ctx, std::optional<MTLScissorRect> scissor,
        id<MTLTexture> target, bool enabled, float guardPx) const;
    bool queueComposeSceneCompositeCtx(
        RenderFrameContext& ctx, bool deferComposeSceneComposites,
        PendingComposeSceneComposite&& pending);
    bool registerObjectMotionCoverageCtx(
        RenderFrameContext& ctx,
        int objectId,
        std::size_t geometryIndex,
        id<MTLTexture> coverageTexture,
        const std::array<WEQuadVertex, 6>& coverageQuad,
        float alphaScale,
        SceneObjectMotionCoverageMode coverageMode =
            SceneObjectMotionCoverageMode::Alpha);
    bool registerStandaloneObjectDepthCoverageCtx(
        RenderFrameContext& ctx,
        int objectId,
        int sceneIndex,
        id<MTLTexture> coverageTexture,
        const std::array<WEQuadVertex, 6>& coverageQuad,
        SceneObjectMotionCoverageMode coverageMode);
    bool renderImageDirectToSceneCtx(
        RenderFrameContext& ctx, const SceneObject& obj,
        ImageObjectRenderCursor& cur, PuppetRenderState& pstate,
        const ImageDirectSceneInputs& inputs);
    MaterialPrepassCachePlan prepareMaterialPrepassCacheCtx(
        RenderFrameContext& ctx, const SceneObject& obj, ImageObjectRenderCursor& cur,
        const PuppetRenderState& pstate, bool skipMaterialAndEffects,
        bool usePuppetFinalSkinning, bool textureSpaceEffectPuppetFinalCandidate,
        bool imageLayerCompositeSource, const std::optional<size_t>& deferredFinalSceneEffectIndex,
        bool pulseStraightEffectSource, const EffectPassGeometry& geometry,
        const std::string& baseTextureName, float objectAlpha, const glm::vec4& objectColor4,
        vector_float2 baseTextureUvMax, bool useBaseTexturePlacement,
        vector_float2 objectPositionScale, vector_float2 objectPositionOffset,
        float mainScale, int scaledW, int scaledH, int objW, int objH,
        const std::string& pingA, id<MTLTexture> __strong& maskSource,
        bool& currentIsStraightEffectSource);

    // --- Extracted render sub-sections ---
    void renderImageObjectImpl(RenderFrameContext& ctx, const SceneObject& obj,
                               bool compositeToScene = true);
    void renderModelObject(RenderFrameContext& ctx, const SceneModelObject& model);
    void renderDirectionalShadowPhase(RenderFrameContext& ctx);
    void renderModelPhase(RenderFrameContext& ctx);
    void renderScriptDynamicLayers(RenderFrameContext& ctx);
    void clearPassthroughObjectBaseCtx(RenderFrameContext& ctx,
                                       id<MTLTexture> texture,
                                       MTLClearColor clearColor,
                                       NSString* label);
    bool tryRenderPassthroughObjectLocalEffectsCtx(RenderFrameContext& ctx,
                                                   const SceneObject& obj,
                                                   bool dumpObjectRt,
                                                   int& dumpObjectRtIndex);
    void renderPassthroughObjectSpaceEffectsCtx(RenderFrameContext& ctx,
                                                const SceneObject& obj,
                                                bool dumpObjectRt,
                                                int& dumpObjectRtIndex);
    struct PassthroughMaskBoundaryPlan;
    struct MaskBoundaryCompositeSource {
        id<MTLTexture> baseTexture = nil;
        id<MTLTexture> effectTexture = nil;
        id<MTLTexture> maskTexture = nil;
        vector_float2 maskUvMax = {1.0f, 1.0f};
    };
    bool hasVisibleComposeImageChildrenCtx(
        const RenderFrameContext& ctx, const SceneObject& obj) const;
    PassthroughMaskBoundaryPlan buildPassthroughMaskBoundaryPlanCtx(
        RenderFrameContext& ctx, const SceneObject& obj,
        std::optional<size_t> skipEffectPassIndex);
    id<MTLTexture> snapshotPassthroughSceneMotionCtx(
        RenderFrameContext& ctx, const SceneObject& obj,
        id<MTLTexture> motionDst, size_t effectPassIndex);
    std::optional<MaskBoundaryCompositeSource> finishPassthroughMaskBoundaryCtx(
        RenderFrameContext& ctx, const SceneObject& obj,
        const PassthroughMaskBoundaryPlan& plan,
        id<MTLTexture> sceneSample, id<MTLTexture> effectTexture,
        bool deferTerminalMaskReconstruction,
        bool dumpObjectRt, int& dumpObjectRtIndex);
    std::optional<MaskBoundaryCompositeSource> renderPassthroughSceneEffectPassesCtx(
        RenderFrameContext& ctx, const SceneObject& obj,
        const PassthroughMaskBoundaryPlan& plan,
        std::optional<size_t> skipEffectPassIndex,
        bool deferTerminalMaskReconstruction,
        bool dumpPassthroughRt, int& dumpPassthroughRtIndex);
    bool tryRenderSinglePassPassthroughFetchCtx(
        RenderFrameContext& ctx,
        const SceneObject& obj,
        std::optional<size_t> skipEffectPassIndex,
        bool deferTerminalMaskReconstruction);
    std::optional<MaskBoundaryCompositeSource> renderPassthroughSceneEffectsCtx(
        RenderFrameContext& ctx,
        const SceneObject& obj,
        std::optional<size_t> skipEffectPassIndex = std::nullopt,
        bool deferTerminalMaskReconstruction = false);
    bool flushPassthroughObjectDeferredFinalCtx(RenderFrameContext& ctx,
                                                const SceneObject& obj,
                                                const ScenePass& finalPass,
                                                id<MTLTexture> objectTexture,
                                                const std::string& objectTextureName,
                                                const glm::vec2& sceneTopLeftPx,
                                                const glm::vec2& composeSizePx,
                                                float rotRadiansZ);
    id<MTLTexture> snapshotPassthroughOwnerMotionCtx(
        RenderFrameContext& ctx,
        const SceneObject& obj,
        id<MTLTexture> motionDst,
        size_t effectPassIndex);
    bool renderPassthroughOwnerEffectsCtx(RenderFrameContext& ctx, const SceneObject& obj);
    bool tryDrawComposeDeferredMotionCompositeCtx(
        RenderFrameContext& ctx,
        ComposeLayerRenderCtx& composeLayer,
        const PendingComposeSceneComposite& pending,
        bool preserveDestination,
        bool destinationKnownEmpty);
    void flushComposeDeferredSceneCompositesCtx(RenderFrameContext& ctx);
    void flushComposePendingMotionCompositesCtx(RenderFrameContext& ctx);
    void flushPendingTemporalMotionCompositesCtx(RenderFrameContext& ctx);
    void clearTemporalMotionTextureIfNeededCtx(RenderFrameContext& ctx, NSString* label);
    void applySceneBloomPostCtx(RenderFrameContext& ctx);

    // Script cursor hit-testing and event delivery.
    bool evaluatedObjectViewportBoundsCtx(const RenderFrameContext& ctx,
                                          const SceneObject& obj,
                                          glm::vec2& outLo,
                                          glm::vec2& outHi) const;
    void dispatchCursorEventsCtx(
        RenderFrameContext& ctx,
        const std::unordered_set<int>& activeNamedObjectAnimationIds);

    // --- Experimental compose-layer FBO path (SCENE_COMPOSELAYER_FBO=1) ----
    bool evaluatedObjectBoundsCtx(const RenderFrameContext& ctx,
                                  int objectId,
                                  glm::vec2& outTL,
                                  glm::vec2& outBR) const;
    uint64_t admitComposeGroupCacheCtx(
        RenderFrameContext& ctx,
        const SceneRuntime::SceneRuntime::ComposeGroup& group,
        const std::unordered_set<int>& activeNamedObjectAnimationIds);
    bool dispatchComposeGroupForObjectCtx(
        RenderFrameContext& ctx,
        const SceneObject& obj,
        bool composeFBOEnabled,
        std::unordered_set<int>& handledComposeChildIds,
        std::unordered_set<int>& firedComposeGroups,
        const std::unordered_set<int>& activeNamedObjectAnimationIds);
    // Returns true if the group was rendered via the FBO path. When
    // renderedChildIds is left empty, the caller should mark all children as
    // handled; diagnostic child filters fill it with the subset rendered via
    // FBO so the remaining children can fall back to the legacy path.
    bool renderComposeGroupCtx(RenderFrameContext& ctx,
                                const SceneRuntime::SceneRuntime::ComposeGroup& group,
                                bool cacheEligible = false,
                                uint64_t cacheHash = 0,
                                std::vector<int>* renderedChildIds = nullptr);
    struct ComposeGroupPlan;
    bool prepareComposeGroupOwnerCtx(RenderFrameContext& ctx,
                                     ComposeGroupPlan& plan);
    bool validateComposeGroupChildrenCtx(RenderFrameContext& ctx,
                                         const ComposeGroupPlan& plan);
    bool prepareComposeGroupRenderTargetCtx(RenderFrameContext& ctx,
                                            ComposeGroupPlan& plan);
    bool flushCachedComposeGroupIfHitCtx(RenderFrameContext& ctx,
                                        ComposeGroupPlan& plan);
    bool renderComposeGroupChildrenCtx(RenderFrameContext& ctx,
                                       ComposeGroupPlan& plan);
    void flushComposeGroupResultCtx(RenderFrameContext& ctx,
                                    ComposeGroupPlan& plan);
    void dumpComposeGroupTextureCtx(RenderFrameContext& ctx,
                                    ComposeGroupPlan& plan,
                                    id<MTLTexture> texture,
                                    const char* stage);
    // Copies the current scene-FB rectangle at (sceneTopLeftPx, composeSizePx)
    // into composeRT, scaling to the RT's native resolution.  Called at the
    // start of a compose pass to give children a valid background to blend
    // onto — without this, compose RT alpha stays at the clear value (0)
    // because most WE passes have alphaWriting=Disabled.
    // When keepEncoderOpen is true and the render-prime path succeeds, the
    // caller owns the returned encoder and must end it.  Existing callers use
    // the default and retain the original one-pass/one-encoder behaviour.
    id<MTLRenderCommandEncoder> primeComposeLayerFromSceneCtx(
                                        RenderFrameContext& ctx,
                                        id<MTLTexture> sceneSource,
                                        id<MTLTexture> composeRT,
                                        const glm::vec2& sceneTopLeftPx,
                                        const glm::vec2& composeSizePx,
                                        std::optional<glm::vec4> sourceUvRect = std::nullopt,
                                        bool zeroAlpha = false,
                                        bool keepEncoderOpen = false);
    // Composite composeRT onto the scene FB.  When `rotRadiansZ` is
    // non-zero or `scaleXY` differs from (1,1), the compose RT is drawn
    // as a transformed quad rotated/scaled around the compose-rect
    // center, so parent transforms apply to the composed children as a
    // single layer.  Identity transform
    // (rot=0, scale=(1,1)) keeps the original axis-aligned scissor +
    // fullscreen-blit fast path unless alphaBlend is requested.
    void flushComposeLayerToSceneCtx(RenderFrameContext& ctx,
                                      id<MTLTexture> composeRT,
                                      const glm::vec2& sceneTopLeftPx,
                                      const glm::vec2& composeSizePx,
                                      float rotRadiansZ = 0.0f,
                                      glm::vec2 scaleXY = glm::vec2(1.0f, 1.0f),
                                      bool alphaBlend = false,
                                      const glm::mat3* exactWorldMatrixYUp = nullptr,
                                      float exactSceneHeight = 0.0f);
    bool flushMaskedEffectCompositeToSceneCtx(
        RenderFrameContext& ctx,
        const MaskBoundaryCompositeSource& source,
        const glm::vec2& sceneTopLeftPx,
        const glm::vec2& composeSizePx,
        float rotRadiansZ = 0.0f,
        glm::vec2 scaleXY = glm::vec2(1.0f, 1.0f));
    void colorBlendComposeLayerToSceneCtx(RenderFrameContext& ctx,
                                          id<MTLTexture> composeRT,
                                          const glm::vec2& sceneTopLeftPx,
                                          const glm::vec2& composeSizePx,
                                          float rotRadiansZ,
                                          glm::vec2 scaleXY,
                                          int colorBlendMode);
    void compositeComposeMotionToTemporalCtx(RenderFrameContext& ctx,
                                             id<MTLTexture> composeMotion,
                                             id<MTLTexture> composeCoverage,
                                             const glm::vec2& sceneTopLeftPx,
                                             const glm::vec2& composeSizePx,
                                             float rotRadiansZ = 0.0f,
                                             glm::vec2 scaleXY = glm::vec2(1.0f, 1.0f));

    void renderParticlesImpl(RenderFrameContext& ctx);
    void renderSingleParticleObject(RenderFrameContext& ctx,
                                     const SceneParticleObject& pobj,
                                     ParticleRenderState& prs);

    // Interleaved particle rendering: call these from the image loop to
    // emit particles at their author sceneIndex.  Internally manages a
    // persistent ParticleRenderState so encoder/PSO reuse works across
    // flushes.  Call End at the conclusion to close the final encoder.
    // Opaque pimpl — struct defined in SceneRendererParticles.mm.
    struct InterleavedParticleState;
    struct InterleavedParticleStateDeleter { void operator()(InterleavedParticleState* p) const; };
    using InterleavedParticleStatePtr = std::unique_ptr<InterleavedParticleState, InterleavedParticleStateDeleter>;
    InterleavedParticleStatePtr interleavedParticlesBegin(RenderFrameContext& ctx);
    void interleavedParticlesFlushUpTo(RenderFrameContext& ctx,
                                         InterleavedParticleState& state,
                                         int maxSceneIndex);
    void interleavedParticlesEnd(RenderFrameContext& ctx,
                                 InterleavedParticleState& state);
    void beginTemporalParticleReactiveFrame(RenderFrameContext& ctx);
    void finalizeTemporalParticleReactiveFrame(RenderFrameContext& ctx);
#endif
};

} // namespace SceneRuntime
