#pragma once

#include <chrono>
#include <cstddef>

#include "EvaluatedScene.h"
#include "SceneGraph.h"
#include "SceneObject.h"

namespace SceneRuntime::LayerEvaluatorProfile {

enum class Phase {
    Evaluation,
    NodeLocal,
    NodeFlags,
    NodeTransform,
    ImageGeometry,
    RenderStrategy,
    ResolveVisible,
    ResolveAttachmentSpace,
    ResolveNodeRootedBasis,
    ResolveParallax,
    ResolveWorldTransform,
    ResolveWorldMatrixYUp,
    AttachmentProjection,
    AttachmentTransform,
    Count
};

enum class Cache {
    Visibility,
    AttachmentSpace,
    NodeRootedBasis,
    InheritedParallax,
    EffectiveParallax,
    WorldTransform,
    WorldMatrixYUp,
    RenderStrategy,
    BaseWorldTransform,
    Count
};

struct StrategyObservation {
    bool deferredFinal = false;
    bool directToSceneEligible = false;
    bool skipMaterialAndEffects = false;
    bool basicSkipShape = false;
    bool singleDeferredGenericCandidate = false;
    bool restoresCroppedAutosizeCanvas = false;
    bool materialCountOne = false;
    bool materialUntargeted = false;
    bool materialGeneric = false;
    bool colorBlendZero = false;
    int effectDrawPassCount = 0;
    int nonDeferredDrawPasses = 0;
};

struct StaticCandidateObservation {
    LayerKind kind = LayerKind::Node;

    bool localTransformEligible = false;
    bool imageGeometryEligible = false;
    bool renderStrategyEligible = false;
    bool evaluatedNodeEligible = false;

    bool blockedByUnsupportedKind = false;
    bool blockedByAttachment = false;
    bool blockedByPuppet = false;
    bool blockedByTextScript = false;
    bool blockedByScriptRuntime = false;
    bool blockedByScriptSharedState = false;
    bool blockedByAudio = false;
    bool blockedByTimeStage = false;
    bool blockedByKeyframe = false;
    bool blockedByParallax = false;
    bool blockedByComposeOwner = false;
    bool blockedByEffectVisibility = false;
    bool blockedByPassAnimation = false;
    bool blockedByDynamicTexture = false;
    bool blockedByBackdropBlend = false;
};

class Scope {
  public:
    explicit Scope(Phase phase);
    ~Scope();

    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

  private:
    Phase m_phase;
    bool m_active = false;
    std::chrono::steady_clock::time_point m_wallStart;
    double m_cpuStartMs = 0.0;
};

[[nodiscard]] bool enabled();

void recordEvaluation(std::size_t nodeCount);
void recordNodeKind(LayerKind kind);
void recordCache(Cache cache, bool hit);
void recordImageGeometry(const SceneObject& obj, const EvaluatedImageGeometry& geometry);
void recordStrategy(const StrategyObservation& observation);
[[nodiscard]] StaticCandidateObservation analyzeStaticCandidate(
    const SceneGraphNode& node,
    const EvaluatedLayerNode& evaluatedNode,
    const ::SceneRuntime::SceneRuntime* runtime);
void recordStaticCandidate(const StaticCandidateObservation& observation);

} // namespace SceneRuntime::LayerEvaluatorProfile
