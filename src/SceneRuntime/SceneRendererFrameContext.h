// SceneRendererFrameContext.h — Per-frame mutable state shared between
// SceneRenderer::render() and its extracted sub-methods
// (renderImageObjectImpl, renderParticlesImpl, etc.).
#pragma once

#import <Metal/Metal.h>

#include <algorithm>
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
#include "SceneRuntime/MainPingCursorPolicy.h"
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
// PERF-43: attribution for the three render encoders whose lifetime is
// intentionally reused across draws.  Keep this separate from
// FrameEncoderStats: ObjectEncoderTrace snapshots that compact aggregate once
// per image object, while these arrays are only useful for an explicitly
// enabled frame-level diagnostic.
// ---------------------------------------------------------------------------
enum class TrackedEncoderKind : uint8_t {
    Scene,
    Material,
    Effect,
    Count,
};

enum class EncoderBreakReason : uint8_t {
    ScopeComplete,
    ColorAttachment,
    DepthAttachment,
    MrtAttachments,
    ObjectLocalPasses,
    ColorBlendBatch,
    ColorBlendFetch,
    ComposeBoundary,
    MotionBoundary,
    MaskBoundary,
    ReflectionSnapshot,
    ScissorPreserve,
    ReadAfterWrite,
    SubsystemBoundary,
    Probe,
    Debug,
    Unknown,
    Count,
};

enum class FramebufferFetchRejectReason : uint8_t {
    CurrentAttachment,
    SourceBinding,
    ExplicitTarget,
    Distortion,
    MaskBoundary,
    ShapeDirect,
    MotionOutput,
    BlendMode,
    ShaderIneligible,
    Count,
};

enum class PassthroughSceneFetchRejectReason : uint8_t {
    DeferredOrReconstruct,
    PassShape,
    PassContract,
    Compose,
    Attachment,
    EmptyScene,
    Multisample,
    Depth,
    Motion,
    ActiveDrawState,
    SceneLights,
    GpuProfile,
    WriteMask,
    ShaderIneligible,
    SamplerDefault,
    Pipeline,
    Draw,
    Count,
};

struct EncoderBoundaryStats {
    static constexpr size_t kKindCount =
        static_cast<size_t>(TrackedEncoderKind::Count);
    static constexpr size_t kReasonCount =
        static_cast<size_t>(EncoderBreakReason::Count);
    static constexpr size_t kFetchRejectCount =
        static_cast<size_t>(FramebufferFetchRejectReason::Count);
    static constexpr size_t kPassthroughSceneFetchRejectCount =
        static_cast<size_t>(PassthroughSceneFetchRejectReason::Count);
    static constexpr size_t kStandaloneSourceCount =
        static_cast<size_t>(StandaloneEncoderSource::Count);

    bool enabled = false;
    std::array<uint32_t, kKindCount> opened{};
    std::array<uint32_t, kKindCount> closed{};
    std::array<uint32_t, kKindCount> activeDepth{};
    std::array<uint32_t, kKindCount> maxActiveDepth{};
    std::array<uint32_t, kKindCount> closeUnderflows{};
    uint32_t activeTracked = 0;
    uint32_t maxActiveTracked = 0;
    std::array<std::array<uint32_t, kReasonCount>, kKindCount> breaks{};
    uint32_t framebufferFetchOpportunities = 0;
    uint32_t framebufferFetchApplied = 0;
    std::array<uint32_t, kFetchRejectCount> framebufferFetchRejects{};
    uint32_t passthroughSceneFetchAttempts = 0;
    uint32_t passthroughSceneFetchApplied = 0;
    std::array<uint32_t, kPassthroughSceneFetchRejectCount>
        passthroughSceneFetchRejects{};
    std::array<uint32_t, kStandaloneSourceCount> legacyStandaloneBySource{};
    std::array<uint32_t, kStandaloneSourceCount> standaloneOpenedBySource{};
    std::array<uint32_t, kStandaloneSourceCount> standaloneClosedBySource{};
    std::array<uint32_t, kStandaloneSourceCount> standaloneActiveDepth{};
    std::array<uint32_t, kStandaloneSourceCount> standaloneMaxActiveDepth{};
    std::array<uint32_t, kStandaloneSourceCount> standaloneCloseUnderflows{};
    // Whole-render-factory cursor: reusable tracked encoders and standalone
    // encoders both participate. Metal permits only one active render command
    // encoder on a command buffer, so maxActiveRenderFactory > 1 is a useful
    // instrumentation/ownership failure even when each individual source is
    // locally balanced.
    uint32_t activeRenderFactory = 0;
    uint32_t maxActiveRenderFactory = 0;

    void noteOpen(TrackedEncoderKind kind) noexcept {
        if (!enabled) return;
        const size_t kindIndex = static_cast<size_t>(kind);
        ++opened[kindIndex];
        ++activeDepth[kindIndex];
        maxActiveDepth[kindIndex] =
            std::max(maxActiveDepth[kindIndex], activeDepth[kindIndex]);
        ++activeTracked;
        maxActiveTracked = std::max(maxActiveTracked, activeTracked);
        ++activeRenderFactory;
        maxActiveRenderFactory =
            std::max(maxActiveRenderFactory, activeRenderFactory);
    }

    void noteClose(TrackedEncoderKind kind, EncoderBreakReason reason) noexcept {
        if (!enabled) return;
        const size_t kindIndex = static_cast<size_t>(kind);
        ++closed[kindIndex];
        ++breaks[kindIndex][static_cast<size_t>(reason)];
        if (activeDepth[kindIndex] == 0) {
            ++closeUnderflows[kindIndex];
        } else {
            --activeDepth[kindIndex];
            if (activeTracked > 0) {
                --activeTracked;
            }
            if (activeRenderFactory > 0) {
                --activeRenderFactory;
            }
        }
    }

    void noteStandaloneOpen(StandaloneEncoderSource source) noexcept {
        if (!enabled) return;
        const size_t sourceIndex = static_cast<size_t>(source);
        ++standaloneOpenedBySource[sourceIndex];
        ++standaloneActiveDepth[sourceIndex];
        standaloneMaxActiveDepth[sourceIndex] = std::max(
            standaloneMaxActiveDepth[sourceIndex],
            standaloneActiveDepth[sourceIndex]);
        ++activeRenderFactory;
        maxActiveRenderFactory =
            std::max(maxActiveRenderFactory, activeRenderFactory);
    }

    void noteStandaloneClose(StandaloneEncoderSource source) noexcept {
        if (!enabled) return;
        const size_t sourceIndex = static_cast<size_t>(source);
        ++standaloneClosedBySource[sourceIndex];
        if (standaloneActiveDepth[sourceIndex] == 0) {
            ++standaloneCloseUnderflows[sourceIndex];
            return;
        }
        --standaloneActiveDepth[sourceIndex];
        if (activeRenderFactory > 0) {
            --activeRenderFactory;
        }
    }

    void noteFramebufferFetchOpportunity() noexcept {
        if (!enabled) return;
        ++framebufferFetchOpportunities;
    }

    void noteFramebufferFetchApplied() noexcept {
        if (!enabled) return;
        ++framebufferFetchApplied;
    }

    void noteFramebufferFetchReject(FramebufferFetchRejectReason reason) noexcept {
        if (!enabled) return;
        ++framebufferFetchRejects[static_cast<size_t>(reason)];
    }

    void notePassthroughSceneFetchAttempt() noexcept {
        if (!enabled) return;
        ++passthroughSceneFetchAttempts;
    }

    void notePassthroughSceneFetchApplied() noexcept {
        if (!enabled) return;
        ++passthroughSceneFetchApplied;
    }

    void notePassthroughSceneFetchReject(
        PassthroughSceneFetchRejectReason reason) noexcept {
        if (!enabled) return;
        ++passthroughSceneFetchRejects[static_cast<size_t>(reason)];
    }

    void noteLegacyStandalone(StandaloneEncoderSource source) noexcept {
        if (!enabled) return;
        ++legacyStandaloneBySource[static_cast<size_t>(source)];
    }
};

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
    int effectIdentitySkips = 0;
    int puppetEffectCompactAttempts = 0;
    int puppetEffectCompactCommits = 0;
    int puppetEffectCompactFallbacks = 0;
    int puppetEffectCompactSourceCopies = 0;
    int puppetEffectCompactDirectSourceEmissions = 0;
    int puppetEffectCompactDirectSourceDraws = 0;
    int puppetEffectCompactGroupDraws = 0;
    uint64_t puppetEffectCompactFullPixelPasses = 0;
    uint64_t puppetEffectCompactPixelPasses = 0;
    int puppetSparseEffectAttempts = 0;
    int puppetSparseEffectCommits = 0;
    int puppetSparseEffectFallbacks = 0;
    int puppetSparseEffectWholeHits = 0;
    int puppetSparseEffectWholeMisses = 0;
    int puppetSparseEffectDirtyGroups = 0;
    int puppetSparseEffectWaves = 0;
    int puppetSparseEffectGroupDraws = 0;
    int puppetSparseEffectScissorDraws = 0;
    int puppetSparseEffectSeedCopies = 0;
    int puppetSparseEffectPatchCopies = 0;
    int puppetSparseEffectPrefixDrawsSkipped = 0;
    uint64_t puppetSparseEffectFullPixelPasses = 0;
    uint64_t puppetSparseEffectPixelPasses = 0;
    uint64_t puppetSparseEffectPersistentBytes = 0;
    int effectIdentityBypassObjects = 0;
    int shaderMotionQueuedComposites = 0;
    int shaderMotionCompositeBatches = 0;
    int shaderMotionTemporalQueuedComposites = 0;
    int shaderMotionTemporalCompositeBatches = 0;
    // Ping-pong RT footprint probe (SCENE_PINGPONG_PROBE=1 prints; counted always,
    // read-only — does not change rendering). Measures the RESIDUAL ping-pong RT
    // pair contract the scene would commit per object that is NOT already optimized
    // away by skipMaterialAndEffects / directToScene. mainPingRequestedPixels is
    // the footprint requested through the owner cursor after side-lazy
    // materialization; TextureStats remains authoritative for total RT inventory
    // because an explicit name binding can resolve a sibling outside that cursor.
    int pingPayObjects = 0;             // objects that require a per-object main ping contract
    long long pingPayPixels = 0;        // Σ scaledW*scaledH*2 planned A+B footprint
    int pingPaySingleEffect = 0;        // of pingPayObjects: effectDrawPassCount == 1
    int pingPayMultiEffect = 0;         // effectDrawPassCount > 1
    int pingPayZeroEffect = 0;          // effectDrawPassCount == 0 (material-only into ping)
    int pingSkipMatEffObjects = 0;      // already optimized (skipMaterialAndEffects)
    int pingSkippedUnused = 0;          // SCENE_SKIP_UNUSED_PING: provably-unused ping reclaimed
    long long pingSkippedUnusedPixels = 0;
    int mainPingSideARequests = 0;      // owner-cursor render invocations requesting A
    int mainPingSideBRequests = 0;      // owner-cursor render invocations requesting B
    int mainPingSidesRequested = 0;     // A+B request count, not pair contracts
    long long mainPingRequestedPixels = 0;

    // MetalFX resolution-domain probe. Pair counts require both sides; side and
    // pixel counts reflect the surfaces actually materialized/used this frame.
    int objectInternalRtPairs = 0;
    int objectInternalRtScaledPairs = 0;
    int objectInternalRtMaskedPairs = 0;
    int objectInternalRtSides = 0;
    int objectInternalRtScaledSides = 0;
    int objectInternalRtMaskedSides = 0;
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
    // Current-frame depth can reuse this exact central-composite quad and
    // coverage when an object (notably Puppet or a compose owner) is outside
    // the rigid P3 history provider. Scene index retains global painter order.
    std::optional<int> depthOwnershipObjectId;
    int depthOwnershipSceneIndex = -1;
    // A Puppet is counted as represented only after this deferred item has
    // actually reached the central Temporal target.  Keeping the id on the
    // queued draw prevents an allocation/PSO/encoder failure from turning a
    // merely scheduled item into a false-positive FI capability proof.
    std::optional<int> puppetObjectId;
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
    MainPingCursorPolicy mainPing;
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
    bool puppetEffectCompactionEnabled = false;
    bool puppetSparseTemporalEffectsEnabled = false;
    bool maskBoundaryReconstructionEnabled = false;
    float maskBoundaryReconstructionScale = 0.5f;
    RenderResolutionContext resolution;
    id<MTLTexture> temporalMotionTexture = nil;
    id<MTLTexture> temporalReactiveMaskTexture = nil;
    bool shaderMotionOutputEnabled = false;
    // P4 object-level proof ledger. These sets are populated only when the
    // dedicated/global renderer-motion path asks SceneRenderer to prove that
    // every visible Puppet reached the central motion texture with matching
    // current/previous skinning data.
    bool puppetMotionProviderActive = false;
    bool puppetMotionObservationComplete = false;
    std::unordered_set<int> puppetMotionCandidateObjectIds;
    std::unordered_set<int> puppetMotionPoseReadyObjectIds;
    std::unordered_set<int> puppetMotionEncodedObjectIds;
    bool objectMotionGeometryOutputEnabled = false;
    bool objectDepthGeometryOutputEnabled = false;
    std::vector<SceneObjectMotionGeometry>* objectMotionGeometries = nullptr;
    std::vector<SceneObjectMotionCoverageSource>*
        objectMotionCoverageSources = nullptr;
    bool objectMotionObservationComplete = false;
    const char* objectMotionObservationIncompleteReason = nullptr;
    int objectMotionObservationIncompleteObjectId = -1;
    void invalidateObjectMotionObservation(const char* reason,
                                           int objectId = -1) {
        objectMotionObservationComplete = false;
        if (objectMotionObservationIncompleteReason == nullptr) {
            objectMotionObservationIncompleteReason = reason;
            objectMotionObservationIncompleteObjectId = objectId;
        }
    }
    bool shaderMotionUnsupportedTemporalThisFrame = false;
    bool temporalMotionTextureNeedsClear = false;
    float textSupersampleScale = 1.0f;
    const ScriptAnimationEventState* scriptAnimationEvents = nullptr;
    uint64_t frameIndex = 0;

    // --- Frame statistics -------------------------------------------------
    FrameEncoderStats frameStats;
    EncoderBoundaryStats encoderBoundaryStats;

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
    id<MTLRenderCommandEncoder> modelSceneEncoder = nil;
    uint32_t modelSceneEncoderDraws = 0;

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
    // Sorted particle ids routed out of the base pass. P5c may own only a
    // painter-order suffix; remaining interleaved particles stay in history.
    std::span<const int> lateParticleOverlayIds;
    bool lateParticleOverlayPass = false;
    // P5e local discard plus the opt-in P5f sparse FI motion stream. IDs are
    // base/history particle systems (late-overlay systems are excluded). Live
    // geometry writes motion plus a current R8 footprint through MRT; the
    // renderer unions that footprint with the immediately previous real frame.
    std::span<const int> temporalParticleReactiveIds;
    id<MTLTexture> temporalParticleReactiveCurrentMask = nil;
    bool temporalParticleReactiveCurrentMaskInitialized = false;
    std::unordered_set<int> temporalParticleReactiveVisibleIds;
    std::unordered_set<int> temporalParticleReactiveVisitedIds;
    std::unordered_set<int> temporalParticleReactiveEncodedIds;
    std::unordered_set<int> temporalParticleReactiveNoDrawIds;
    bool temporalParticleReactiveResourcesReady = false;
    bool temporalParticleReactiveShaderUnsupported = false;
    bool temporalParticleMotionRequested = false;
    bool temporalParticleMotionResourcesReady = false;
    std::unordered_set<int> temporalParticleMotionEncodedIds;
    std::uint64_t temporalParticleMotionCurrentQuads = 0;
    std::uint64_t temporalParticleMotionExactQuads = 0;
    std::uint64_t temporalParticleMotionFallbackQuads = 0;
    std::uint64_t temporalParticleMotionDeathQuads = 0;
    std::uint64_t temporalParticleMotionUploadedVertexBytes = 0;
    bool temporalParticleMotionShaderUnsupported = false;

    // --- Compose layer FBO (experimental, SCENE_COMPOSELAYER_FBO=1) -------
    // Populated by renderComposeGroupCtx() while the compose pass is active;
    // reset to std::nullopt before returning to the main render loop.
    std::optional<ComposeLayerRenderCtx> activeComposeLayer;
};

} // namespace SceneRuntime
