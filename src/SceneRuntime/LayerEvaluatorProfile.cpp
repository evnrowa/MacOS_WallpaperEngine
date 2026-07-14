#include "LayerEvaluatorProfile.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>

namespace SceneRuntime::LayerEvaluatorProfile {
namespace {

struct TimedAcc {
    double wallMs = 0.0;
    double cpuMs = 0.0;
    std::uint64_t count = 0;
};

struct CacheAcc {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
};

struct Counters {
    std::uint64_t evaluations = 0;
    std::uint64_t nodes = 0;
    std::uint64_t imageNodes = 0;
    std::uint64_t modelNodes = 0;
    std::uint64_t nodeNodes = 0;
    std::uint64_t lightNodes = 0;
    std::uint64_t particleNodes = 0;

    std::uint64_t imageGeometryCalls = 0;
    std::uint64_t autosizeImages = 0;
    std::uint64_t croppedAutosizeImages = 0;
    std::uint64_t restoreAutosizeCanvas = 0;
    std::uint64_t restoreAutosizeFinalQuad = 0;
    std::uint64_t fullscreenImages = 0;
    std::uint64_t solidLayerImages = 0;
    std::uint64_t textImages = 0;
    std::uint64_t puppetImages = 0;
    std::uint64_t perspectiveImages = 0;
    std::uint64_t composeOwnerImages = 0;

    std::uint64_t strategyCalls = 0;
    std::uint64_t deferredFinal = 0;
    std::uint64_t directToScene = 0;
    std::uint64_t skipMaterialAndEffects = 0;
    std::uint64_t basicSkipShape = 0;
    std::uint64_t singleDeferredGeneric = 0;
    std::uint64_t autosizeDeferredBlocked = 0;
    std::uint64_t nonDeferredEffectBlocked = 0;
    std::uint64_t materialCountBlocked = 0;
    std::uint64_t materialTargetBlocked = 0;
    std::uint64_t materialShaderBlocked = 0;
    std::uint64_t colorBlendBlocked = 0;

    std::uint64_t staticCandidates = 0;
    std::uint64_t staticImageCandidates = 0;
    std::uint64_t staticNodeCandidates = 0;
    std::uint64_t staticTransformEligible = 0;
    std::uint64_t staticImageGeometryEligible = 0;
    std::uint64_t staticRenderStrategyEligible = 0;
    std::uint64_t staticEvaluatedNodeEligible = 0;
    std::uint64_t staticUnsupportedKindBlocked = 0;
    std::uint64_t staticAttachmentBlocked = 0;
    std::uint64_t staticPuppetBlocked = 0;
    std::uint64_t staticTextScriptBlocked = 0;
    std::uint64_t staticScriptRuntimeBlocked = 0;
    std::uint64_t staticScriptSharedStateBlocked = 0;
    std::uint64_t staticAudioBlocked = 0;
    std::uint64_t staticTimeStageBlocked = 0;
    std::uint64_t staticKeyframeBlocked = 0;
    std::uint64_t staticParallaxBlocked = 0;
    std::uint64_t staticComposeOwnerBlocked = 0;
    std::uint64_t staticEffectVisibilityBlocked = 0;
    std::uint64_t staticPassAnimationBlocked = 0;
    std::uint64_t staticDynamicTextureBlocked = 0;
    std::uint64_t staticBackdropBlendBlocked = 0;
};

struct State {
    std::mutex mutex;
    std::array<TimedAcc, static_cast<std::size_t>(Phase::Count)> phases{};
    std::array<CacheAcc, static_cast<std::size_t>(Cache::Count)> caches{};
    Counters counters;
};

State& state() {
    static auto* s = new State();
    return *s;
}

const char* phaseName(Phase phase) {
    switch (phase) {
        case Phase::Evaluation: return "eval.total";
        case Phase::NodeLocal: return "eval.node.local";
        case Phase::NodeFlags: return "eval.node.flags";
        case Phase::NodeTransform: return "eval.node.transform";
        case Phase::ImageGeometry: return "eval.image.geometry";
        case Phase::RenderStrategy: return "eval.image.strategy";
        case Phase::ResolveVisible: return "eval.resolve.visible";
        case Phase::ResolveAttachmentSpace: return "eval.resolve.attach_space";
        case Phase::ResolveNodeRootedBasis: return "eval.resolve.node_basis";
        case Phase::ResolveParallax: return "eval.resolve.parallax";
        case Phase::ResolveWorldTransform: return "eval.resolve.world";
        case Phase::ResolveWorldMatrixYUp: return "eval.resolve.world_matrix";
        case Phase::AttachmentProjection: return "eval.attach.project_quad";
        case Phase::AttachmentTransform: return "eval.attach.transform";
        case Phase::Count: break;
    }
    return "eval.unknown";
}

const char* cacheName(Cache cache) {
    switch (cache) {
        case Cache::Visibility: return "visibility";
        case Cache::AttachmentSpace: return "attachment_space";
        case Cache::NodeRootedBasis: return "node_rooted_basis";
        case Cache::InheritedParallax: return "inherited_parallax";
        case Cache::EffectiveParallax: return "effective_parallax";
        case Cache::WorldTransform: return "world_transform";
        case Cache::WorldMatrixYUp: return "world_matrix_y_up";
        case Cache::RenderStrategy: return "render_strategy";
        case Cache::BaseWorldTransform: return "base_world_transform";
        case Cache::Count: break;
    }
    return "unknown";
}

bool textureBindingIsDynamic(const std::string& name,
                             const ::SceneRuntime::SceneRuntime* runtime) {
    if (name.empty()) return false;
    if (name == "previous") return true;
    if (name == "$mediaPreviousThumbnail" || name == "$mediaThumbnail") return true;
    return runtime && runtime->videoControls.find(name) != runtime->videoControls.end();
}

bool passUsesDynamicTexture(const ScenePass& pass,
                            const ::SceneRuntime::SceneRuntime* runtime) {
    if (pass.source.has_value() && textureBindingIsDynamic(*pass.source, runtime)) return true;
    if (pass.target.has_value() && textureBindingIsDynamic(*pass.target, runtime)) return true;
    for (const auto& binding : pass.textures) {
        if (textureBindingIsDynamic(binding.name, runtime)) return true;
    }
    for (const auto& [slot, name] : pass.binds) {
        (void)slot;
        if (textureBindingIsDynamic(name, runtime)) return true;
    }
    return false;
}

bool passVisibilityCanChange(const ScenePass& pass) {
    return pass.effectVisible && pass.effectVisible->property != nullptr;
}

bool passHasRuntimeAnimation(const ScenePass& pass) {
    return !pass.constantAnimations.empty() ||
           !pass.timeStageConstantNames.empty() ||
           !pass.scriptSharedColorBindings.empty();
}

bool objectHasCapturedScript(int id, const ::SceneRuntime::SceneRuntime* runtime) {
    if (!runtime) return false;
    for (const auto& script : runtime->capturedScripts) {
        if (script.objId == id) return true;
    }
    return false;
}

bool effectiveParallaxCanChange(const SceneGraphNode& node,
                                const EvaluatedLayerNode& evaluatedNode,
                                const ::SceneRuntime::SceneRuntime* runtime) {
    if (!runtime || !runtime->parallax.enabled) return false;
    if (node.object && node.object->fullscreen) return false;
    const glm::vec2 depth = evaluatedNode.inherited.parallaxDepth;
    return std::abs(depth.x) > 0.0001f || std::abs(depth.y) > 0.0001f;
}

double threadCpuMs() {
#if defined(CLOCK_THREAD_CPUTIME_ID)
    struct timespec ts;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
#else
    return 0.0;
#endif
}

bool profileEnabledEnv() {
    const char* s = std::getenv("SCENE_LAYER_EVAL_PROFILE");
    return s && s[0] == '1' && s[1] == '\0';
}

void printReport() {
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    const auto& c = s.counters;
    if (c.evaluations == 0) return;

    const double evals = static_cast<double>(std::max<std::uint64_t>(1, c.evaluations));
    std::fprintf(stderr,
                 "[LayerEvalProfile] evals=%llu nodes=%.1f/eval image=%.1f model=%.1f node=%.1f light=%.1f particle=%.1f\n",
                 (unsigned long long)c.evaluations,
                 c.nodes / evals,
                 c.imageNodes / evals,
                 c.modelNodes / evals,
                 c.nodeNodes / evals,
                 c.lightNodes / evals,
                 c.particleNodes / evals);

    std::fprintf(stderr,
                 "[LayerEvalProfile] images/eval geom=%.1f autosize=%.1f croppedAutosize=%.1f RAC=%.1f RACFinal=%.1f fullscreen=%.1f solid=%.1f text=%.1f puppet=%.1f persp=%.1f composeOwner=%.1f\n",
                 c.imageGeometryCalls / evals,
                 c.autosizeImages / evals,
                 c.croppedAutosizeImages / evals,
                 c.restoreAutosizeCanvas / evals,
                 c.restoreAutosizeFinalQuad / evals,
                 c.fullscreenImages / evals,
                 c.solidLayerImages / evals,
                 c.textImages / evals,
                 c.puppetImages / evals,
                 c.perspectiveImages / evals,
                 c.composeOwnerImages / evals);

    std::fprintf(stderr,
                 "[LayerEvalProfile] strategy/eval calls=%.1f deferred=%.1f d2s=%.1f skipMat=%.1f basicSkipShape=%.1f singleDeferredGeneric=%.1f autosizeDeferredBlocked=%.1f nonDeferredBlocked=%.1f matCountBlocked=%.1f matTargetBlocked=%.1f matShaderBlocked=%.1f colorBlendBlocked=%.1f\n",
                 c.strategyCalls / evals,
                 c.deferredFinal / evals,
                 c.directToScene / evals,
                 c.skipMaterialAndEffects / evals,
                 c.basicSkipShape / evals,
                 c.singleDeferredGeneric / evals,
                 c.autosizeDeferredBlocked / evals,
                 c.nonDeferredEffectBlocked / evals,
                 c.materialCountBlocked / evals,
                 c.materialTargetBlocked / evals,
                 c.materialShaderBlocked / evals,
                 c.colorBlendBlocked / evals);

    std::fprintf(stderr,
                 "[LayerEvalProfile] static/eval obs=%.1f image=%.1f node=%.1f transformLocal=%.1f imageGeom=%.1f strategy=%.1f evaluatedNode=%.1f\n",
                 c.staticCandidates / evals,
                 c.staticImageCandidates / evals,
                 c.staticNodeCandidates / evals,
                 c.staticTransformEligible / evals,
                 c.staticImageGeometryEligible / evals,
                 c.staticRenderStrategyEligible / evals,
                 c.staticEvaluatedNodeEligible / evals);

    std::fprintf(stderr,
                 "[LayerEvalProfile] static-block/eval kind=%.1f attach=%.1f puppet=%.1f textScript=%.1f script=%.1f shared=%.1f audio=%.1f timeStage=%.1f keyframe=%.1f parallax=%.1f composeOwner=%.1f effectVis=%.1f passAnim=%.1f dynTex=%.1f backdrop=%.1f\n",
                 c.staticUnsupportedKindBlocked / evals,
                 c.staticAttachmentBlocked / evals,
                 c.staticPuppetBlocked / evals,
                 c.staticTextScriptBlocked / evals,
                 c.staticScriptRuntimeBlocked / evals,
                 c.staticScriptSharedStateBlocked / evals,
                 c.staticAudioBlocked / evals,
                 c.staticTimeStageBlocked / evals,
                 c.staticKeyframeBlocked / evals,
                 c.staticParallaxBlocked / evals,
                 c.staticComposeOwnerBlocked / evals,
                 c.staticEffectVisibilityBlocked / evals,
                 c.staticPassAnimationBlocked / evals,
                 c.staticDynamicTextureBlocked / evals,
                 c.staticBackdropBlendBlocked / evals);

    std::fprintf(stderr, "[LayerEvalProfile] phases totalMs avgUs calls:\n");
    for (std::size_t i = 0; i < static_cast<std::size_t>(Phase::Count); ++i) {
        const auto& p = s.phases[i];
        if (p.count == 0) continue;
        const double avgUs = (p.wallMs * 1000.0) / static_cast<double>(p.count);
        std::fprintf(stderr,
                     "  %-28s wall %.3f cpu %.3f avg %.2fus calls=%llu\n",
                     phaseName(static_cast<Phase>(i)),
                     p.wallMs,
                     p.cpuMs,
                     avgUs,
                     (unsigned long long)p.count);
    }

    std::fprintf(stderr, "[LayerEvalProfile] caches hits misses hitRate:\n");
    for (std::size_t i = 0; i < static_cast<std::size_t>(Cache::Count); ++i) {
        const auto& cache = s.caches[i];
        const std::uint64_t total = cache.hits + cache.misses;
        if (total == 0) continue;
        const double hitRate = 100.0 * static_cast<double>(cache.hits) /
                               static_cast<double>(total);
        std::fprintf(stderr,
                     "  %-20s hits=%llu misses=%llu hitRate=%.1f%%\n",
                     cacheName(static_cast<Cache>(i)),
                     (unsigned long long)cache.hits,
                     (unsigned long long)cache.misses,
                     hitRate);
    }
}

void registerReport() {
    static std::once_flag once;
    std::call_once(once, []() {
        std::atexit(printReport);
    });
}

} // namespace

bool enabled() {
    static const bool on = profileEnabledEnv();
    if (on) registerReport();
    return on;
}

Scope::Scope(Phase phase)
    : m_phase(phase)
    , m_active(enabled()) {
    if (!m_active) return;
    m_wallStart = std::chrono::steady_clock::now();
    m_cpuStartMs = threadCpuMs();
}

Scope::~Scope() {
    if (!m_active) return;
    const double wallMs = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - m_wallStart).count();
    const double cpuMs = threadCpuMs() - m_cpuStartMs;

    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    auto& phase = s.phases[static_cast<std::size_t>(m_phase)];
    phase.wallMs += wallMs;
    phase.cpuMs += cpuMs;
    phase.count += 1;
}

void recordEvaluation(std::size_t nodeCount) {
    if (!enabled()) return;
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.counters.evaluations += 1;
    s.counters.nodes += nodeCount;
}

void recordNodeKind(LayerKind kind) {
    if (!enabled()) return;
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    switch (kind) {
        case LayerKind::Image: s.counters.imageNodes += 1; break;
        case LayerKind::Model: s.counters.modelNodes += 1; break;
        case LayerKind::Node: s.counters.nodeNodes += 1; break;
        case LayerKind::Light: s.counters.lightNodes += 1; break;
        case LayerKind::Particle: s.counters.particleNodes += 1; break;
    }
}

void recordCache(Cache cache, bool hit) {
    if (!enabled()) return;
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    auto& entry = s.caches[static_cast<std::size_t>(cache)];
    if (hit) entry.hits += 1;
    else entry.misses += 1;
}

void recordImageGeometry(const SceneObject& obj, const EvaluatedImageGeometry& geometry) {
    if (!enabled()) return;
    const bool croppedAutosize =
        obj.autosize &&
        (std::abs(obj.cropOffset.x) > 0.001f ||
         std::abs(obj.cropOffset.y) > 0.001f);

    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    auto& c = s.counters;
    c.imageGeometryCalls += 1;
    if (obj.autosize) c.autosizeImages += 1;
    if (croppedAutosize) c.croppedAutosizeImages += 1;
    if (geometry.restoreAutosizeCanvas) c.restoreAutosizeCanvas += 1;
    if (geometry.restoreAutosizeFinalQuad) c.restoreAutosizeFinalQuad += 1;
    if (obj.fullscreen) c.fullscreenImages += 1;
    if (obj.solidLayer) c.solidLayerImages += 1;
    if (obj.textLayer) c.textImages += 1;
    if (obj.puppetController != nullptr) c.puppetImages += 1;
    if (obj.perspective) c.perspectiveImages += 1;
    if (obj.composeLayerOwner >= 0) c.composeOwnerImages += 1;
}

void recordStrategy(const StrategyObservation& observation) {
    if (!enabled()) return;
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    auto& c = s.counters;
    c.strategyCalls += 1;
    if (observation.deferredFinal) c.deferredFinal += 1;
    if (observation.directToSceneEligible) c.directToScene += 1;
    if (observation.skipMaterialAndEffects) c.skipMaterialAndEffects += 1;
    if (observation.basicSkipShape) c.basicSkipShape += 1;
    if (observation.singleDeferredGenericCandidate) c.singleDeferredGeneric += 1;

    if (observation.singleDeferredGenericCandidate &&
        observation.restoresCroppedAutosizeCanvas &&
        !observation.skipMaterialAndEffects) {
        c.autosizeDeferredBlocked += 1;
    }
    if (observation.basicSkipShape &&
        observation.nonDeferredDrawPasses > 0 &&
        !observation.skipMaterialAndEffects) {
        c.nonDeferredEffectBlocked += 1;
    }
    if (observation.deferredFinal && !observation.materialCountOne) {
        c.materialCountBlocked += 1;
    }
    if (observation.deferredFinal &&
        observation.materialCountOne &&
        !observation.materialUntargeted) {
        c.materialTargetBlocked += 1;
    }
    if (observation.deferredFinal &&
        observation.materialCountOne &&
        observation.materialUntargeted &&
        !observation.materialGeneric) {
        c.materialShaderBlocked += 1;
    }
    if (observation.deferredFinal && !observation.colorBlendZero) {
        c.colorBlendBlocked += 1;
    }
}

StaticCandidateObservation analyzeStaticCandidate(
    const SceneGraphNode& node,
    const EvaluatedLayerNode& evaluatedNode,
    const ::SceneRuntime::SceneRuntime* runtime)
{
    StaticCandidateObservation observation;
    observation.kind = node.kind;

    const bool hasScriptRuntime = objectHasCapturedScript(node.id, runtime);
    const bool hasAttachment = !node.attachment.empty() || evaluatedNode.flags.usesAttachmentSpace;
    const bool hasParallax = effectiveParallaxCanChange(node, evaluatedNode, runtime);

    observation.blockedByScriptRuntime = hasScriptRuntime;
    observation.blockedByAttachment = hasAttachment;
    observation.blockedByParallax = hasParallax;

    bool localDynamic = hasScriptRuntime;
    bool transformDynamic = hasScriptRuntime || hasAttachment || hasParallax;
    bool geometryDynamic = false;
    bool strategyDynamic = false;

    switch (node.kind) {
        case LayerKind::Node: {
            const auto* transform = node.nodeTransform;
            if (transform) {
                const bool hasAudio = transform->audioScale.has_value();
                const bool hasTimeStage =
                    transform->timeStageVisibility != TimeStageVisibilityBinding::None;
                const bool hasKeyframe =
                    transform->originAnimation.has_value() ||
                    transform->scaleAnimation.has_value() ||
                    transform->canvasPositionScriptOrigin;

                observation.blockedByAudio = hasAudio;
                observation.blockedByTimeStage = hasTimeStage;
                observation.blockedByKeyframe = hasKeyframe;

                localDynamic = localDynamic || hasTimeStage;
                transformDynamic = transformDynamic || hasAudio || hasTimeStage || hasKeyframe;
            }
            break;
        }

        case LayerKind::Image: {
            const SceneObject* obj = node.object;
            if (!obj) {
                observation.blockedByUnsupportedKind = true;
                break;
            }

            const bool hasPuppet = obj->puppetController != nullptr;
            const bool hasTextScript = obj->textLayer && !obj->textScript.empty();
            const bool hasScriptShared =
                obj->scriptSharedBackgroundColorController;
            const bool hasTransformAudio =
                obj->audioScale.has_value() ||
                obj->audioAnglesZ.has_value();
            const bool hasAudio =
                hasTransformAudio ||
                !obj->audioConstantBindings.empty();
            const bool hasTimeStage =
                obj->timeStageVisibility != TimeStageVisibilityBinding::None ||
                obj->timeStageAlpha != TimeStageAlphaBinding::None;
            const bool hasKeyframe =
                obj->alphaAnimation.has_value() ||
                obj->originAnimation.has_value() ||
                obj->scaleAnimation.has_value();
            const bool hasComposeOwner = obj->composeLayerOwner >= 0;

            bool hasEffectVisibility = false;
            bool hasPassAnimation = false;
            bool hasDynamicTexture = false;
            for (const auto& pass : obj->materialPasses) {
                hasEffectVisibility = hasEffectVisibility || passVisibilityCanChange(pass);
                hasPassAnimation = hasPassAnimation || passHasRuntimeAnimation(pass);
                hasDynamicTexture = hasDynamicTexture || passUsesDynamicTexture(pass, runtime);
            }
            for (const auto& pass : obj->effectPasses) {
                hasEffectVisibility = hasEffectVisibility || passVisibilityCanChange(pass);
                hasPassAnimation = hasPassAnimation || passHasRuntimeAnimation(pass);
                hasDynamicTexture = hasDynamicTexture || passUsesDynamicTexture(pass, runtime);
            }

            bool hasBackdropBlend = obj->colorBlendMode > 0;
            for (const auto& pass : obj->materialPasses) {
                if (pass.blending != WallpaperEngine::Data::Model::BlendingMode_Normal) {
                    hasBackdropBlend = true;
                    break;
                }
            }

            observation.blockedByPuppet = hasPuppet;
            observation.blockedByTextScript = hasTextScript;
            observation.blockedByScriptSharedState = hasScriptShared;
            observation.blockedByAudio = hasAudio;
            observation.blockedByTimeStage = hasTimeStage;
            observation.blockedByKeyframe = hasKeyframe;
            observation.blockedByComposeOwner = hasComposeOwner;
            observation.blockedByEffectVisibility = hasEffectVisibility;
            observation.blockedByPassAnimation = hasPassAnimation;
            observation.blockedByDynamicTexture = hasDynamicTexture;
            observation.blockedByBackdropBlend = hasBackdropBlend;

            localDynamic = localDynamic ||
                hasScriptShared ||
                hasTimeStage ||
                obj->alphaAnimation.has_value();
            transformDynamic = transformDynamic ||
                hasTransformAudio ||
                hasTimeStage ||
                obj->originAnimation.has_value() ||
                obj->scaleAnimation.has_value();
            geometryDynamic = transformDynamic ||
                hasPuppet ||
                hasTextScript ||
                hasScriptRuntime ||
                hasComposeOwner;
            strategyDynamic = hasScriptRuntime || hasEffectVisibility;
            break;
        }

        case LayerKind::Light:
        case LayerKind::Model:
        case LayerKind::Particle:
            observation.blockedByUnsupportedKind = true;
            break;
    }

    observation.localTransformEligible =
        !observation.blockedByUnsupportedKind &&
        !localDynamic &&
        !transformDynamic;

    observation.imageGeometryEligible =
        node.kind == LayerKind::Image &&
        !geometryDynamic;

    observation.renderStrategyEligible =
        node.kind == LayerKind::Image &&
        !strategyDynamic;

    observation.evaluatedNodeEligible =
        !observation.blockedByUnsupportedKind &&
        !localDynamic &&
        !transformDynamic &&
        (node.kind != LayerKind::Image ||
         (observation.imageGeometryEligible && observation.renderStrategyEligible));

    return observation;
}

void recordStaticCandidate(const StaticCandidateObservation& observation) {
    if (!enabled()) return;
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    auto& c = s.counters;
    c.staticCandidates += 1;
    if (observation.kind == LayerKind::Image) c.staticImageCandidates += 1;
    if (observation.kind == LayerKind::Node) c.staticNodeCandidates += 1;
    if (observation.localTransformEligible) c.staticTransformEligible += 1;
    if (observation.imageGeometryEligible) c.staticImageGeometryEligible += 1;
    if (observation.renderStrategyEligible) c.staticRenderStrategyEligible += 1;
    if (observation.evaluatedNodeEligible) c.staticEvaluatedNodeEligible += 1;
    if (observation.blockedByUnsupportedKind) c.staticUnsupportedKindBlocked += 1;
    if (observation.blockedByAttachment) c.staticAttachmentBlocked += 1;
    if (observation.blockedByPuppet) c.staticPuppetBlocked += 1;
    if (observation.blockedByTextScript) c.staticTextScriptBlocked += 1;
    if (observation.blockedByScriptRuntime) c.staticScriptRuntimeBlocked += 1;
    if (observation.blockedByScriptSharedState) c.staticScriptSharedStateBlocked += 1;
    if (observation.blockedByAudio) c.staticAudioBlocked += 1;
    if (observation.blockedByTimeStage) c.staticTimeStageBlocked += 1;
    if (observation.blockedByKeyframe) c.staticKeyframeBlocked += 1;
    if (observation.blockedByParallax) c.staticParallaxBlocked += 1;
    if (observation.blockedByComposeOwner) c.staticComposeOwnerBlocked += 1;
    if (observation.blockedByEffectVisibility) c.staticEffectVisibilityBlocked += 1;
    if (observation.blockedByPassAnimation) c.staticPassAnimationBlocked += 1;
    if (observation.blockedByDynamicTexture) c.staticDynamicTextureBlocked += 1;
    if (observation.blockedByBackdropBlend) c.staticBackdropBlendBlocked += 1;
}

} // namespace SceneRuntime::LayerEvaluatorProfile
