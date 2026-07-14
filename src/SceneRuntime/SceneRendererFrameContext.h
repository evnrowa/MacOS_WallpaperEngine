// SceneRendererFrameContext.h — Per-frame mutable state shared between
// SceneRenderer::render() and its extracted sub-methods
// (renderImageObjectImpl, renderParticlesImpl, etc.).
#pragma once

#import <Metal/Metal.h>

#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <glm/glm.hpp>

#include "SceneRuntime/SceneRenderer.h"    // WEQuadVertex, EncoderBindings
#include "SceneRuntime/EvaluatedScene.h"
#include "SceneRuntime/PuppetRenderPlan.h"

namespace WallpaperEngine::Assets { class AssetLocator; }
namespace Metal { enum class OutputScalingMode : uint8_t; }
namespace Metal { enum class DynamicDistortionQuality : uint8_t; }

namespace SceneRuntime {

class TransformResolver;
struct SceneObject;
struct SceneGraph;
struct ScriptAnimationEventState;

// ---------------------------------------------------------------------------
// Frame-level encoder statistics for performance tracking.
// ---------------------------------------------------------------------------
struct FrameEncoderStats {
    int renderEncoders = 0;
    int blitEncoders = 0;
    int directToSceneObjects = 0;
    int totalObjects = 0;
    int diagLogged = 0;
    int sceneEncoders = 0;
    int materialEncoders = 0;
    int materialCacheHits = 0;
    int materialCacheMisses = 0;
    int effectEncoders = 0;
    int maskEncoders = 0;
    int otherEncoders = 0;
    int deferredFinalRoiProbes = 0;
    int deferredFinalRoiApplies = 0;
    int deferredFinalRoiProbeBudgetSkips = 0;
    int composeGroups = 0;
    int composeChildren = 0;
    int composeStaticChildren = 0;
    int composeTemporalChildren = 0;
    int composePrimeEncoders = 0;
    int composeFlushEncoders = 0;
    int composeCacheHits = 0;
    int composeCacheMisses = 0;
    int composeCacheBypassed = 0;
    int composeCacheSkippedChildren = 0;
    int composeDeferredComposites = 0;
    int composeDeferredFlushes = 0;
    int composeMaterialCacheHits = 0;
    int composeMaterialCacheMisses = 0;
    int shaderMotionPreflights = 0;
    int shaderMotionPreflightHits = 0;
    int shaderMotionUnsupportedResets = 0;
    int shaderMotionLocalMotionRtRequests = 0;
    int shaderMotionLocalMotionRtUses = 0;
    int shaderMotionLocalCoverageRtRequests = 0;
    int shaderMotionLocalCoverageRtUses = 0;
    int shaderMotionComposites = 0;
    int shaderMotionCoverageComposites = 0;
    int shaderMotionCoverageMrtComposites = 0;
    int shaderMotionReactiveComposites = 0;
    int shaderMotionReactiveZeroSources = 0;
    int shaderMotionComposeColorCoverageUses = 0;
    int shaderMotionDeferredFinalCarriesCurrent = 0;
    int shaderMotionZeroIntermediateSkips = 0;
    int shaderMotionQueuedComposites = 0;
    int shaderMotionCompositeBatches = 0;
    int shaderMotionTemporalQueuedComposites = 0;
    int shaderMotionTemporalCompositeBatches = 0;
    // Ping-pong RT footprint probe (SCENE_PINGPONG_PROBE=1 prints; counted always,
    // read-only — does not change rendering). Measures the RESIDUAL ping-pong RT
    // bandwidth the scene commits per object that is NOT already optimized away by
    // skipMaterialAndEffects / directToScene. This is the ceiling for the
    // "single-effect skip ping-pong" (CPU+GPU) and "cross-object RT pool" (GPU) wins.
    int pingPayObjects = 0;             // objects that allocate per-object main ping A/B
    long long pingPayPixels = 0;        // Σ scaledW*scaledH*2 (A+B) over pingPayObjects
    int pingPaySingleEffect = 0;        // of pingPayObjects: effectDrawPassCount == 1
    int pingPayMultiEffect = 0;         // effectDrawPassCount > 1
    int pingPayZeroEffect = 0;          // effectDrawPassCount == 0 (material-only into ping)
    int pingSkipMatEffObjects = 0;      // already optimized (skipMaterialAndEffects)
    int pingSkippedUnused = 0;          // SCENE_SKIP_UNUSED_PING: provably-unused ping reclaimed
    long long pingSkippedUnusedPixels = 0;

    // MetalFX resolution-domain probe.  Counts only RT pairs actually
    // materialized through the object-local main/distort paths.
    int objectInternalRtPairs = 0;
    int objectInternalRtScaledPairs = 0;
    int objectInternalRtMaskedPairs = 0;
    int objectInternalRtRejectedMask = 0;
    int objectInternalRtRejectedContract = 0;
    int objectInternalRtRejectedGeometry = 0;
    long long objectInternalLogicalPixels = 0;
    long long objectInternalPhysicalPixels = 0;
};

// ---------------------------------------------------------------------------
// A deferred color-blend composite queued for batched flushing.
// ---------------------------------------------------------------------------
struct PendingColorBlendComposite {
    id<MTLTexture> current = nil;
    float objectAlpha = 1.0f;
    glm::vec4 objectColor4 = glm::vec4(1.0f);
    std::array<WEQuadVertex, 6> clipQuadVertices = {};
    std::optional<MTLScissorRect> scissor;
    int colorBlendMode = 0;
};

struct PendingComposeSceneComposite {
    const ScenePass* pass = nullptr;
    id<MTLTexture> dst = nil;
    std::array<id<MTLTexture>, 16> texSlots = {};
    std::array<std::string, 16> texNames = {};
    std::array<id<MTLSamplerState>, 16> samplers = {};
    std::map<std::string, int> combos;
    std::optional<uint8_t> blendOverride;
    float objectAlpha = 1.0f;
    glm::vec4 objectColor4 = glm::vec4(1.0f);
    std::optional<MTLScissorRect> scissor;
    std::array<WEQuadVertex, 6> clipQuadVertices = {};
    std::optional<MTLColorWriteMask> writeMask;
    int8_t framebufferFetchTexSlot = -1;
    float textureSpaceStrengthScale = 1.0f;
    std::optional<vector_float2> textureSpacePositionScale;
    std::optional<vector_float2> textureSpacePositionOffset;
    float textureSpaceScalarScale = 1.0f;
    int debugObjectId = -1;
    std::string debugObjectName;
};

struct PendingShaderMotionComposite {
    id<MTLTexture> localMotion = nil;
    id<MTLTexture> localCoverage = nil;
    std::array<WEQuadVertex, 6> vertices = {};
    std::optional<MTLScissorRect> scissor;
    std::array<float, 4> params = {};
};

// ---------------------------------------------------------------------------
// ComposeLayerRenderCtx — marker + data carried while rendering children into
// a compose layer's dedicated FBO (experimental SCENE_COMPOSELAYER_FBO path).
//
// renderImageObjectImpl keeps using the scene-space evaluated geometry, then
// subtracts composeTopLeft from authoredOriginScreen while this context is
// active.  The compose layer's own fields (full, fullPrimary, fullSecondary,
// orthoSize, orthoSafe) are swapped on the main
// RenderFrameContext via the ComposeTargetSnapshot helper in SceneRenderer.mm
// — this struct does NOT hold the render target itself.
// ---------------------------------------------------------------------------
struct ComposeLayerRenderCtx {
    int composeOwnerId = -1;
    int composeOwnerIndex = -1;
    glm::vec2 composeTopLeft = glm::vec2(0.0f);
    bool ownerLocalRt = false;
    bool ownerWorldMatrixAuthoritative = false;
    glm::mat3 ownerWorldMatrixYUp = glm::mat3(1.0f);
    glm::mat3 ownerWorldInverseYUp = glm::mat3(1.0f);
    float ownerSceneHeight = 1.0f;
    glm::vec2 ownerLocalFrameSize = glm::vec2(1.0f);
    id<MTLTexture> motionTexture = nil;
    bool motionTextureCleared = false;
    id<MTLTexture> motionCoverageTexture = nil;
    bool motionCoverageTextureCleared = false;
    bool hasMotionCoverage = false;
    bool hasMotionOutput = false;
    std::vector<PendingComposeSceneComposite> pendingSceneComposites;
    std::vector<PendingShaderMotionComposite> pendingMotionComposites;

    [[nodiscard]] glm::vec2 scenePointToComposeLocal(const glm::vec2& point) const {
        if (!ownerLocalRt) return point - composeTopLeft;
        if (!ownerWorldMatrixAuthoritative) return point - composeTopLeft;

        // WE keeps the complete parent matrix stack in Y-up space.  Mapping
        // through its affine inverse preserves the shear generated by a
        // rotated child under a non-uniformly scaled parent; subtracting
        // decomposed angles/scales cannot represent that transform.
        const glm::vec3 worldYUp(point.x, ownerSceneHeight - point.y, 1.0f);
        const glm::vec3 localYUp = ownerWorldInverseYUp * worldYUp;
        return ownerLocalFrameSize * 0.5f +
            glm::vec2(localYUp.x, -localYUp.y);
    }

    [[nodiscard]] glm::mat3 childWorldToOwnerLocal(
        const glm::mat3& childWorldYUp) const {
        return ownerWorldMatrixAuthoritative
            ? ownerWorldInverseYUp * childWorldYUp
            : childWorldYUp;
    }
};

// ---------------------------------------------------------------------------
// ImageObjectRenderCursor — the per-object WORKING cursor threaded through
// renderImageObjectImpl (and, eventually, its extracted albedo-route and
// effect-pass-loop sub-methods).  Unlike RenderFrameContext (per-frame, shared
// across objects) this is a short-lived per-object aggregate.  Method-locals
// are migrated onto it one field-group per refactor slice via reference
// aliases (`auto& current = cur.current;`) so the method body stays
// byte-identical while the state becomes passable to extracted methods.
// ---------------------------------------------------------------------------
struct ImageObjectRenderCursor {
    id<MTLTexture> current = nil;     // working texture handle threaded through the pipeline
    std::string currentRtName;        // name of the RT `current` lives in ("" = plain texture)
    int drawPassIndex = 0;            // running material+effect draw-pass counter
    // Motion-vector cursor companions to `current` (shader-motion output chain).
    id<MTLTexture> currentMotion = nil;
    id<MTLTexture> currentMotionCoverage = nil;
    bool currentMotionPrefersReactiveMask = false;
    // Persistent effect-pass render encoder + its bound destinations, reused
    // across material/effect draw passes (shared by both pass loops).
    id<MTLRenderCommandEncoder> effectEnc = nil;
    id<MTLTexture> effectEncDst = nil;
    id<MTLTexture> effectEncMotionDst = nil;
    id<MTLTexture> effectEncMotionCoverageDst = nil;
    SceneRenderer::EncoderBindings effectBindings;
    // Ping-pong texture handles for the effect chain (main / text-effect / distort)
    // plus the text-effect local-RT activation flag.
    bool textEffectLocalRTActive = false;
    id<MTLTexture> nextPing = nil;
    id<MTLTexture> pingTexA = nil;
    id<MTLTexture> pingTexB = nil;
    id<MTLTexture> nextTextEffectPing = nil;
    id<MTLTexture> textEffectPingTexA = nil;
    id<MTLTexture> textEffectPingTexB = nil;
    id<MTLTexture> nextDistortPing = nil;
    id<MTLTexture> distortTexA = nil;
    id<MTLTexture> distortTexB = nil;
};

// ---------------------------------------------------------------------------
// EffectPassGeometry — the per-object subrect-canvas geometry the effect-pass
// loop's sub-phases share (scissor placement, RT sizing, mask alignment).
// Computed once before the loop, passed by const-ref to the extracted sub-phase
// methods so each keeps a narrow interface instead of threading 5 loose params.
// ---------------------------------------------------------------------------
struct EffectPassGeometry {
    bool usesSubrectCanvas = false;
    // Puppet effect islands keep their authored file masks at native
    // resolution and sample them in normalized UV space. Other image paths
    // may still need placement into a larger logical/subrect canvas.
    bool bindsNativeFileMasks = false;
    glm::vec2 croppedSize{0.0f};
    glm::vec2 effectCanvasSize{0.0f};
    glm::vec2 visibleOffsetInLogical{0.0f};
    glm::vec2 effectGuardPadPx{0.0f};
};

// ---------------------------------------------------------------------------
// PuppetRenderState — the per-object puppet albedo-route state produced while
// rendering a puppet object (the `if (puppetSkinning.has_value() && ...)`
// composite-skin block).  Migrated onto its own struct (separate from the
// working cursor) so the albedo route can later be extracted as a method
// taking (cur&, pstate&).  Same one-field-group-per-slice alias pattern.
// ---------------------------------------------------------------------------
struct PuppetRenderState {
    std::optional<PuppetSkinningData> puppetSkinning;  // per-vertex blend + bone data
    id<MTLTexture> baseTexture = nil;                  // resolved base albedo texture
    bool puppetAlbedoRendered = false;                 // albedo RT route taken this object
    id<MTLTexture> puppetAlbedoMotionRT = nil;         // motion RT produced by the albedo route
};

// One execution request for the MDLV clipping graph.  The graph traversal and
// mask construction are shared by direct-scene and final-skin draws; callers
// only choose the color/motion destinations and the material inputs.
struct PuppetClipGraphDrawRequest {
    const PuppetRenderPlan* plan = nullptr;
    const WallpaperEngine::Data::Model::PuppetMesh* mesh = nullptr;
    PuppetSkinningData* skinning = nullptr;
    const ScenePass* pass = nullptr;
    id<MTLTexture> colorTarget = nil;
    std::array<id<MTLTexture>, 16> textures = {};
    std::array<std::string, 16> textureNames = {};
    std::map<std::string, int> combos;
    std::optional<uint8_t> blendOverride;
    float objectAlpha = 1.0f;
    glm::vec4 objectColor4 = glm::vec4(1.0f);
    std::optional<glm::mat4> modelMatrix;
    std::optional<glm::mat4> modelViewProjMatrix;
    std::optional<MTLScissorRect> scissor;
    std::optional<vector_float2> uvScale;
    std::optional<vector_float2> uvOffset;
    std::optional<MTLColorWriteMask> writeMask;
    bool preserveColor = false;
    bool colorTargetKnownEmpty = false;
    std::optional<MTLClearColor> clearColor;

    id<MTLTexture> motionTarget = nil;
    id<MTLTexture> motionCoverageTarget = nil;
    id<MTLTexture> previousMotionTexture = nil;
    float motionDeltaTime = 0.0f;
    // Multi-slice graphs clear their motion attachments once before execution
    // and then load them for every slice.
    bool preserveMotionAttachments = false;

    const char* stage = "unknown";
    bool dumpMasks = false;
    int* dumpIndex = nullptr;
};

struct PuppetClipGraphDrawResult {
    bool success = false;
    bool colorModified = false;
    size_t maskDraws = 0;
    size_t colorDraws = 0;
};

// ---------------------------------------------------------------------------
// RenderFrameContext – all per-frame state shared across extracted methods.
//
// Created on the stack at the start of SceneRenderer::render() and passed
// by reference to renderImageObjectImpl(), renderParticlesImpl(), and the
// various utility Ctx methods.
// ---------------------------------------------------------------------------
struct RenderFrameContext {
    // --- Method parameters (pointers to caller data, never null) -----------
    SceneRuntime* scene = nullptr;
    WallpaperEngine::Assets::AssetLocator* assets = nullptr;
    id<MTLCommandBuffer> cmd = nil;
    id<MTLTexture> drawableTexture = nil;
    float timeSeconds = 0.0f;
    Metal::OutputScalingMode outputScalingMode{};
    bool aggressiveOptimizationEnabled = false;
    Metal::DynamicDistortionQuality dynamicDistortionQuality{};
    bool deferredFinalRoiEnabled = false;
    bool lazyImagePingRtsEnabled = true;
    bool maskBoundaryReconstructionEnabled = false;
    float maskBoundaryReconstructionScale = 0.5f;
    RenderResolutionContext resolution;
    id<MTLTexture> temporalMotionTexture = nil;
    id<MTLTexture> temporalReactiveMaskTexture = nil;
    bool shaderMotionOutputEnabled = false;
    bool shaderMotionUnsupportedTemporalThisFrame = false;
    bool temporalMotionTextureNeedsClear = false;
    float textSupersampleScale = 1.0f;
    const ScriptAnimationEventState* scriptAnimationEvents = nullptr;
    uint64_t frameIndex = 0;

    // --- Frame statistics -------------------------------------------------
    FrameEncoderStats frameStats;

    // --- Debug flags ------------------------------------------------------
    bool finalQuadDebug = false;
    std::optional<int> finalQuadDebugObject;

    // --- Frame buffer state -----------------------------------------------
    bool fullKnownEmpty = true;
    std::unordered_set<const void*> writtenRTs;

    // --- Geometry ---------------------------------------------------------
    glm::vec2 orthoSize{0.0f};
    glm::vec2 orthoSafe{1.0f};
    glm::vec2 outputSize{0.0f};
    glm::vec2 compSize{0.0f};
    bool viewportCropActive = false;
    bool viewportSceneScissorEnabled = false;
    bool viewportEffectScissorEnabled = false;
    glm::vec4 viewportVisibleUvRect{0.0f, 0.0f, 1.0f, 1.0f};
    float viewportSceneScissorGuardPx = 0.0f;
    float viewportEffectScissorGuardPx = 0.0f;
    float nearZ = 0.0f;
    float farZ = 1000.0f;
    glm::mat4 viewProj{1.0f};

    // --- Render targets ---------------------------------------------------
    id<MTLTexture> fullPrimary = nil;
    id<MTLTexture> fullSecondary = nil;
    id<MTLTexture> full = nil;
    std::string fullRtName = "_rt_FullFrameBuffer";
    bool fullPingPongDirtyValid = false;
    std::optional<MTLScissorRect> fullPingPongDirtyRect;
    std::optional<MTLClearColor> finalSceneClear;
    std::optional<MTLColorWriteMask> finalSceneWriteMask;

    // --- Scene encoder state ----------------------------------------------
    id<MTLRenderCommandEncoder> sceneEnc = nil;
    id<MTLTexture> sceneEncDst = nil;
    id<MTLTexture> sceneEncDepth = nil;
    SceneRenderer::EncoderBindings sceneBindings;

    // --- Color blend batch ------------------------------------------------
    std::vector<PendingColorBlendComposite> pendingColorBlendBatch;
    std::optional<MTLScissorRect> pendingColorBlendBatchUnionScissor;
    std::vector<PendingShaderMotionComposite> pendingTemporalMotionComposites;

    // --- Timing -----------------------------------------------------------
    float dtSeconds = 0.0f;

    // --- Scene evaluation (pointers to render()-stack objects) -------------
    const EvaluatedScene* evaluatedScene = nullptr;
    const SceneGraph* sceneGraph = nullptr;
    TransformResolver* transformResolver = nullptr;
    const std::unordered_map<int, size_t>* renderObjectIndexById = nullptr;

    // --- Render ordering --------------------------------------------------
    std::span<const SceneObject* const> renderOrder;
    // Image dependencies prepared before the model phase. Invisible source
    // layers can skip their duplicate render-order visit later in the frame.
    std::unordered_set<int> preparedImageSourceIds;
    int maxVisibleParticleSceneIndex = std::numeric_limits<int>::min();
    bool hasVisibleParticles = false;
    std::vector<const SceneObject*> overlayAfterParticles;
    std::unordered_set<int> overlayAfterParticleIds;

    // --- Compose layer FBO (experimental, SCENE_COMPOSELAYER_FBO=1) -------
    // Populated by renderComposeGroupCtx() while the compose pass is active;
    // reset to std::nullopt before returning to the main render loop.
    std::optional<ComposeLayerRenderCtx> activeComposeLayer;
};

} // namespace SceneRuntime
