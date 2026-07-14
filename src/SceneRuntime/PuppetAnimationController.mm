#define GLM_ENABLE_EXPERIMENTAL
#include "PuppetAnimationController.h"
#include "PuppetAnimationClockPolicy.h"
#include "WallpaperEngine/Logging/Log.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <unordered_map>

using namespace WallpaperEngine::SceneRuntime;
using namespace WallpaperEngine::Data::Model;

namespace {

double initialSampleTimeForProgress(double duration, float progress) {
    if (duration <= 0.0) return 0.0;
    const double clamped = std::clamp(static_cast<double>(progress), 0.0, 1.0);
    return duration * clamped;
}

bool puppetLayerTraceEnabled(const PuppetData* puppet) {
    static const std::string filter = []() {
        const char* value = ::getenv("SCENE_PUPPET_LAYER_TRACE");
        return std::string(value ? value : "");
    }();
    if (filter.empty() || !puppet) return false;
    return filter == "1" || puppet->sourceFilename.find(filter) != std::string::npos;
}

}

PuppetAnimationController::PuppetAnimationController() = default;
PuppetAnimationController::~PuppetAnimationController() = default;

void PuppetAnimationController::loadPuppet(std::shared_ptr<PuppetData> data) {
    m_puppet = std::move(data);
    m_layers.clear();
    m_initialBoneWorld.clear();
    m_initialBoneWorld3D.clear();
    m_initialBoneWorldInverse3D.clear();
    m_initialBoneWorldAsMat4.clear();
    m_initialBoneWorldInverseAsMat4.clear();
    m_restPoses.clear();
    m_restBoneWorld.clear();
    m_restBoneWorld3D.clear();
    m_restBoneWorldInverse3D.clear();
    m_restBoneWorldAsMat4.clear();
    m_restBoneWorldInverseAsMat4.clear();
    m_currentBoneWorld.clear();
    m_currentBoneWorldAsMat4.clear();
    m_currentBoneWorld3D.clear();
    m_currentBoneWorldValid = false;
    m_previousBoneWorldAsMat4.clear();
    m_previousBoneWorld3D.clear();
    m_previousBoneWorldValid = false;
    m_initialCaptured = false;
    m_usesBoneAlpha = false;
    m_uses3DBoneTransforms = false;
    m_animationExtent = glm::vec2(0.0f);
    m_physics.reset(nullptr, {});
    m_physicsFrame = 0;

    if (m_puppet) {
        m_usesBoneAlpha = m_puppet->usesBoneAlpha();
        m_uses3DBoneTransforms = m_puppet->uses3DBoneTransforms();
        rebuildStaticPoseCaches();
        m_physics.reset(m_puppet.get(), m_restBoneWorld);

        if (const char* trace3D = ::getenv("SCENE_PUPPET_3D_TRACE");
            trace3D && trace3D[0] == '1' && trace3D[1] == '\0' &&
            m_uses3DBoneTransforms) {
            constexpr float epsilon = 0.0001f;
            constexpr float twoPi = 6.28318530717958647692f;
            for (const auto& bone : m_puppet->bones) {
                const bool nonDefaultPose =
                    std::abs(bone.positionZ) > epsilon ||
                    std::abs(std::remainder(bone.rotationXY.x, twoPi)) > epsilon ||
                    std::abs(std::remainder(bone.rotationXY.y, twoPi)) > epsilon ||
                    std::abs(bone.scaleZ - 1.0f) > epsilon;
                const bool nonPlanarMatrix = bone.hasLocalTransform3D &&
                    (std::abs(bone.localTransform3D[0][2]) > epsilon ||
                     std::abs(bone.localTransform3D[1][2]) > epsilon ||
                     std::abs(bone.localTransform3D[2][0]) > epsilon ||
                     std::abs(bone.localTransform3D[2][1]) > epsilon ||
                     std::abs(bone.localTransform3D[3][2]) > epsilon ||
                     std::abs(bone.localTransform3D[2][2] - 1.0f) > epsilon);
                if (!nonDefaultPose && !nonPlanarMatrix) {
                    continue;
                }
                std::fprintf(stderr,
                             "[Puppet3DSignal] source=%s bone=%d z=%g "
                             "rotationXY=%g,%g scaleZ=%g matrixZ=%g,%g,%g,%g,%g,%g\n",
                             m_puppet->sourceFilename.c_str(), bone.id,
                             bone.positionZ, bone.rotationXY.x, bone.rotationXY.y,
                             bone.scaleZ, bone.localTransform3D[0][2],
                             bone.localTransform3D[1][2], bone.localTransform3D[2][0],
                             bone.localTransform3D[2][1], bone.localTransform3D[2][2],
                             bone.localTransform3D[3][2]);
            }
            for (const auto& animation : m_puppet->animations) {
                for (size_t key = 0; key < animation.keyframes.size(); ++key) {
                    const auto& frame = animation.keyframes[key];
                    if (std::abs(frame.positionZ) <= epsilon &&
                        std::abs(std::remainder(frame.rotationXY.x, twoPi)) <= epsilon &&
                        std::abs(std::remainder(frame.rotationXY.y, twoPi)) <= epsilon &&
                        std::abs(frame.scaleZ - 1.0f) <= epsilon) {
                        continue;
                    }
                    std::fprintf(stderr,
                                 "[Puppet3DSignal] source=%s animation=%d bone=%d "
                                 "key=%zu z=%g rotationXY=%g,%g scaleZ=%g\n",
                                 m_puppet->sourceFilename.c_str(), animation.id,
                                 animation.boneId, key, frame.positionZ,
                                 frame.rotationXY.x, frame.rotationXY.y, frame.scaleZ);
                    break;
                }
            }
        }

        sLog.out("PuppetAnimationController: Loaded puppet with ",
                 m_puppet->bones.size(), " bones and ",
                 m_puppet->animations.size(), " animation tracks");

        // Pre-compute the animation extent: max |Δposition| in any
        // keyframe, relative to the bone's rest position.  Used by the
        // renderer to pad the puppet albedo RT so animation translations
        // beyond the texture envelope don't clip at the RT edges
        // (e.g. fantasy SHIP sways past its 87×78 bounds).
        float maxAbsX = 0.0f, maxAbsY = 0.0f;
        for (const auto& anim : m_puppet->animations) {
            const PuppetBone* bone = m_puppet->findBone(anim.boneId);
            const glm::vec2 rest = bone ? bone->position : glm::vec2(0.0f);
            for (const auto& kf : anim.keyframes) {
                const glm::vec2 delta = kf.position - rest;
                maxAbsX = std::max(maxAbsX, std::fabs(delta.x));
                maxAbsY = std::max(maxAbsY, std::fabs(delta.y));
            }
        }
        m_animationExtent = glm::vec2(maxAbsX, maxAbsY);
    }
}

void PuppetAnimationController::updatePhysics(double deltaTime,
                                              const glm::mat3& objectWorld) {
    if (!m_puppet || !m_physics.active()) return;
    static const bool kPhysicsEnabled = []() {
        const char* value = ::getenv("SCENE_PUPPET_PHYSICS");
        return !(value && value[0] == '0' && value[1] == '\0');
    }();
    if (!kPhysicsEnabled) return;

    // Preserve the pre-physics pose as the motion-vector source.  Ordinary
    // animation clocks do this in update(); physics-only puppets have no
    // animation layers, so they need the equivalent snapshot here.
    rebuildCurrentPoseCache();
    m_previousBoneWorldAsMat4 = m_currentBoneWorldAsMat4;
    m_previousBoneWorld3D = m_currentBoneWorld3D;
    m_previousBoneWorldValid = !m_previousBoneWorldAsMat4.empty() ||
                               !m_previousBoneWorld3D.empty();

    std::vector<glm::mat3> targetLocalTransforms(m_puppet->bones.size());
    for (size_t i = 0; i < m_puppet->bones.size(); ++i) {
        const BonePose pose = blendBonePose(static_cast<int>(i));
        targetLocalTransforms[i] = createTransform(
            pose.position, pose.rotation, pose.scale);
    }
    m_physics.advance(deltaTime, objectWorld, targetLocalTransforms);
    invalidateCurrentPoseCache();

    ++m_physicsFrame;
    static const std::string kTraceFilter = []() {
        const char* value = ::getenv("SCENE_PUPPET_PHYSICS_TRACE");
        return std::string(value ? value : "");
    }();
    if (!kTraceFilter.empty() &&
        (kTraceFilter == "1" ||
         m_puppet->sourceFilename.find(kTraceFilter) != std::string::npos) &&
        (m_physicsFrame <= 8 || (m_physicsFrame % 30) == 0)) {
        float maxOffset = 0.0f;
        int maxBone = -1;
        const auto& offsets = m_physics.rotationOffsets();
        for (size_t i = 0; i < offsets.size(); ++i) {
            if (std::abs(offsets[i]) <= std::abs(maxOffset)) continue;
            maxOffset = offsets[i];
            maxBone = static_cast<int>(i);
        }
        std::fprintf(stderr,
                     "[PuppetPhysics] source=%s frame=%llu bones=%zu maxBone=%d "
                     "maxOffsetDeg=%.4f\n",
                     m_puppet->sourceFilename.c_str(),
                     static_cast<unsigned long long>(m_physicsFrame),
                     physicsBoneCount(), maxBone,
                     glm::degrees(maxOffset));
    }
}

void PuppetAnimationController::setAnimationLayers(
    const std::vector<::SceneRuntime::SceneObject::PuppetAnimationLayer>& layers) {
    const auto sameLayerStructure = [&]() -> bool {
        if (m_layers.size() != layers.size()) return false;
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto& lhs = m_layers[i];
            const auto& rhs = layers[i];
            if (lhs.id != rhs.id ||
                lhs.name != rhs.name ||
                lhs.animationId != rhs.animation ||
                lhs.additive != rhs.additive) {
                return false;
            }
        }
        return true;
    };

    if (sameLayerStructure()) {
        bool poseChanged = false;
        bool motionDiscontinuity = false;
        bool configChanged = false;
        for (size_t i = 0; i < layers.size(); ++i) {
            AnimationLayer& current = m_layers[i];
            const auto& incoming = layers[i];
            const float incomingProgress =
                std::clamp(incoming.initialProgress, 0.0f, 1.0f);
            const bool authoredSeek =
                std::fabs(current.initialProgress - incomingProgress) > 0.0001f;
            const bool frameSeek = current.seekRevision != incoming.seekRevision;
            const bool seekRequested = authoredSeek || frameSeek;
            const bool contributionChanged =
                current.visible != incoming.visible ||
                std::fabs(current.blend - incoming.blend) > 0.000001f ||
                current.blendIn != incoming.blendIn ||
                current.blendOut != incoming.blendOut ||
                std::fabs(current.blendTime - incoming.blendTime) > 0.000001f;
            const bool rateChanged =
                std::fabs(current.rate - incoming.rate) > 0.000001f;
            const bool dynamicChanged =
                contributionChanged || seekRequested ||
                rateChanged;
            if (!dynamicChanged) continue;

            current.rate = incoming.rate;
            current.blend = incoming.blend;
            current.visible = incoming.visible;
            if (current.blendIn != incoming.blendIn) {
                current.blendRuntime.blendInActive = incoming.blendIn;
            }
            if (current.blendOut != incoming.blendOut) {
                // A live property update occurs after original layer
                // construction, so it can explicitly enable blend-out even
                // on a non-mirrored clip. Only initial construction applies
                // the mirrored-playback gate.
                current.blendRuntime.blendOutActive = incoming.blendOut;
            }
            current.blendIn = incoming.blendIn;
            current.blendOut = incoming.blendOut;
            current.blendTime = incoming.blendTime;
            current.initialProgress = incomingProgress;
            if (seekRequested) {
                const double targetTime = frameSeek
                    ? puppetAnimationTime(incoming.requestedFrame, current.fps)
                    : initialSampleTimeForProgress(current.duration, current.initialProgress);
                if (incoming.externallyDrivenClock && frameSeek) {
                    current.pendingTime = targetTime;
                    current.pendingTimeDiscontinuous = incoming.seekDiscontinuous;
                } else {
                    current.time = targetTime;
                    current.sampleTime = current.time;
                }
                current.seekRevision = incoming.seekRevision;
            }
            current.externallyDrivenClock = incoming.externallyDrivenClock;
            poseChanged = poseChanged || contributionChanged ||
                (seekRequested && !current.pendingTime.has_value());
            motionDiscontinuity = motionDiscontinuity || contributionChanged ||
                authoredSeek || (frameSeek && incoming.seekDiscontinuous);
            configChanged = configChanged || contributionChanged || rateChanged ||
                authoredSeek || (frameSeek && incoming.seekDiscontinuous);
        }
        if (poseChanged) {
            invalidateCurrentPoseCache();
        }
        if (motionDiscontinuity) {
            // A visibility/blend/seek edge is a discontinuous authored state
            // change. Let update() capture that new pose as the motion baseline
            // instead of emitting a one-frame deformation spike.
            m_previousBoneWorldAsMat4.clear();
            m_previousBoneWorld3D.clear();
            m_previousBoneWorldValid = false;
        }
        if (configChanged && puppetLayerTraceEnabled(m_puppet.get())) {
            sLog.out("[PuppetLayerConfig] source=", m_puppet->sourceFilename,
                     " update=dynamic layers=", m_layers.size());
        }
        return;
    }

    struct PreviousClock {
        double time = 0.0;
        bool reversed = false;
        bool ended = false;
    };
    std::unordered_map<int, PreviousClock> previousClocks;
    std::unordered_map<int, float> previousInitialProgress;
    previousClocks.reserve(m_layers.size());
    previousInitialProgress.reserve(m_layers.size());
    for (const auto& layer : m_layers) {
        previousClocks[layer.id] = {
            .time = layer.time,
            .reversed = layer.reversed,
            .ended = layer.ended,
        };
        previousInitialProgress[layer.id] = layer.initialProgress;
    }

    m_layers.clear();
    m_layers.reserve(layers.size());

    for (const auto& layer : layers) {
        AnimationLayer animLayer;
        animLayer.id = layer.id;
        animLayer.name = layer.name;
        animLayer.animationId = layer.animation;
        animLayer.rate = layer.rate;
        animLayer.blend = layer.blend;
        animLayer.visible = layer.visible;
        animLayer.additive = layer.additive;
        animLayer.blendIn = layer.blendIn;
        animLayer.blendOut = layer.blendOut;
        animLayer.blendTime = layer.blendTime;
        animLayer.initialProgress = std::clamp(layer.initialProgress, 0.0f, 1.0f);
        animLayer.duration = m_puppet ? m_puppet->getAnimationDuration(layer.animation) : 0.0;
        animLayer.fps = m_puppet ? m_puppet->getAnimationFPS(layer.animation) : 0.0;
        animLayer.frameCount = m_puppet ? m_puppet->getAnimationFrameCount(layer.animation) : 0;
        animLayer.seekRevision = layer.seekRevision;
        animLayer.externallyDrivenClock = layer.externallyDrivenClock;
        animLayer.playbackMode = m_puppet ? m_puppet->getAnimationPlaybackMode(layer.animation)
                                          : Data::Model::PuppetPlaybackMode::Loop;
        animLayer.blendRuntime = makePuppetLayerBlendRuntimeState(
            animLayer.blendIn,
            animLayer.blendOut,
            animLayer.playbackMode == Data::Model::PuppetPlaybackMode::PingPong);
        rebuildLayerCaches(animLayer);
        const double initialTime = initialSampleTimeForProgress(animLayer.duration, animLayer.initialProgress);
        const auto prevProgress = previousInitialProgress.find(layer.id);
        const bool initialProgressChanged =
            prevProgress != previousInitialProgress.end() &&
            std::fabs(prevProgress->second - animLayer.initialProgress) > 0.0001f;
        const auto previousClock = previousClocks.find(layer.id);
        if (previousClock != previousClocks.end() && !initialProgressChanged) {
            animLayer.time = previousClock->second.time;
            animLayer.reversed = previousClock->second.reversed;
            animLayer.ended = previousClock->second.ended;
        } else {
            animLayer.time = initialTime;
        }
        if (layer.seekRevision != 0) {
            animLayer.time = puppetAnimationTime(layer.requestedFrame, animLayer.fps);
        }
        animLayer.sampleTime = animLayer.time;
        m_layers.push_back(animLayer);
    }
    invalidateCurrentPoseCache();
    m_previousBoneWorldAsMat4.clear();
    m_previousBoneWorld3D.clear();
    m_previousBoneWorldValid = false;

    sLog.out("PuppetAnimationController: Set ", m_layers.size(), " animation layers");
    static const bool kAnimDump = []() {
        const char* s = ::getenv("SCENE_PUPPET_ANIM_DUMP");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    if (kAnimDump) {
        for (const auto& layer : m_layers) {
            size_t decodedKeys = 0;
            if (m_puppet) {
                for (const auto& track : m_puppet->animations) {
                    if (track.id == layer.animationId) {
                        decodedKeys = std::max(decodedKeys, track.keyframes.size());
                    }
                }
            }
            sLog.out("  layer id=", layer.id,
                     " anim=", layer.animationId,
                     " fps=", layer.fps,
                     " frameCount=", layer.frameCount,
                     " decodedKeys=", decodedKeys,
                     " duration=", layer.duration,
                     " initialProgress=", layer.initialProgress,
                     " time=", layer.time,
                     " rate=", layer.rate,
                     " blend=", layer.blend,
                     " effectiveBlend=", effectiveLayerBlend(layer),
                     " blendIn=", layer.blendIn ? 1 : 0,
                     " blendInActive=", layer.blendRuntime.blendInActive ? 1 : 0,
                     " blendOut=", layer.blendOut ? 1 : 0,
                     " blendOutActive=", layer.blendRuntime.blendOutActive ? 1 : 0,
                     " blendTime=", layer.blendTime,
                     " additive=", layer.additive ? 1 : 0,
                     " visible=", layer.visible ? 1 : 0);
        }
    }
}

double PuppetAnimationController::animationDuration(int animationId) const {
    return m_puppet ? m_puppet->getAnimationDuration(animationId) : 0.0;
}

double PuppetAnimationController::animationFPS(int animationId) const {
    return m_puppet ? m_puppet->getAnimationFPS(animationId) : 0.0;
}

uint32_t PuppetAnimationController::animationFrameCount(int animationId) const {
    return m_puppet ? m_puppet->getAnimationFrameCount(animationId) : 0;
}

PuppetPlaybackMode PuppetAnimationController::animationPlaybackMode(int animationId) const {
    return m_puppet ? m_puppet->getAnimationPlaybackMode(animationId)
                    : PuppetPlaybackMode::Loop;
}

void PuppetAnimationController::update(double deltaTime) {
    if (!m_puppet || m_layers.empty()) return;

    // Capture the initial animated bone world transforms once.  This is the
    // pose the mesh was authored in (all layers evaluated at their starting
    // time offset, after setAnimationLayers applied 'percentage' seeks).
    // Using this as the inverse-bind matrix guarantees that at t=0 the
    // skinning matrix is identity and no unintended deformation occurs.
    if (!m_initialCaptured) {
        m_initialCaptured = true;
        rebuildCurrentPoseCache();
        m_initialBoneWorld = m_currentBoneWorld;
        m_initialBoneWorld3D = m_currentBoneWorld3D;
        m_initialBoneWorldInverse3D.clear();
        m_initialBoneWorldInverse3D.reserve(m_initialBoneWorld3D.size());
        for (const glm::mat4& matrix : m_initialBoneWorld3D) {
            m_initialBoneWorldInverse3D.push_back(glm::inverse(matrix));
        }
        m_initialBoneWorldAsMat4.clear();
        m_initialBoneWorldAsMat4.reserve(m_initialBoneWorld.size());
        m_initialBoneWorldInverseAsMat4.clear();
        m_initialBoneWorldInverseAsMat4.reserve(m_initialBoneWorld.size());
        for (const glm::mat3& m : m_initialBoneWorld) {
            const glm::mat4 m4 = mat3ToMat4(m);
            m_initialBoneWorldAsMat4.push_back(m4);
            m_initialBoneWorldInverseAsMat4.push_back(glm::inverse(m4));
        }
    }

    rebuildCurrentPoseCache();
    m_previousBoneWorldAsMat4 = m_currentBoneWorldAsMat4;
    m_previousBoneWorld3D = m_currentBoneWorld3D;
    m_previousBoneWorldValid = !m_previousBoneWorldAsMat4.empty() ||
                               !m_previousBoneWorld3D.empty();

    bool motionDiscontinuity = false;
    for (auto& layer : m_layers) {
        // Visibility controls pose contribution only. Playback is independent:
        // WEScriptRuntime advances a playing animation layer even while it is
        // invisible, and WE exposes play/stop/rate separately from visible.
        // Pausing here desynchronised a hidden layer from its script frame and
        // made it resume from stale time when toggled visible.
        if (layer.pendingTime.has_value()) {
            layer.time = *layer.pendingTime;
            layer.sampleTime = layer.time;
            motionDiscontinuity = motionDiscontinuity || layer.pendingTimeDiscontinuous;
            layer.pendingTime.reset();
            layer.pendingTimeDiscontinuous = false;
        } else if (!layer.externallyDrivenClock) {
            PuppetAnimationClockState clock{
                .time = layer.time,
                .reversed = layer.reversed,
                .ended = layer.ended,
            };
            advancePuppetAnimationClock(
                clock,
                deltaTime * layer.rate,
                layer.duration,
                layer.playbackMode);
            layer.time = clock.time;
            layer.reversed = clock.reversed;
            layer.ended = clock.ended;
        }
        layer.sampleTime = layer.time;
    }
    invalidateCurrentPoseCache();
    if (motionDiscontinuity) {
        m_previousBoneWorldAsMat4.clear();
        m_previousBoneWorld3D.clear();
        m_previousBoneWorldValid = false;
    }

    if (puppetLayerTraceEnabled(m_puppet.get())) {
        for (const auto& layer : m_layers) {
            sLog.out("[PuppetLayerTrace] source=", m_puppet->sourceFilename,
                     " id=", layer.id,
                     " anim=", layer.animationId,
                     " visible=", layer.visible ? 1 : 0,
                     " rate=", layer.rate,
                     " blend=", layer.blend,
                     " effectiveBlend=", effectiveLayerBlend(layer),
                     " blendInActive=", layer.blendRuntime.blendInActive ? 1 : 0,
                     " blendOutActive=", layer.blendRuntime.blendOutActive ? 1 : 0,
                     " time=", layer.time,
                     " sample=", layer.sampleTime);
        }
    }

    // Diagnostic
    if (m_puppet->bones.size() == 8 && m_layers.size() == 1) {
        static int s_f = 0; s_f++;
    }
}

std::vector<glm::mat3> PuppetAnimationController::getBoneTransforms() const {
    std::vector<glm::mat3> transforms;
    if (!m_puppet) return transforms;

    // SCENE_PUPPET_DISABLE_ANIM=1 — force rest/bind pose for ALL puppets.
    // SCENE_PUPPET_FREEZE_NAME=<substr> — freeze only puppets whose source
    // filename contains <substr> (substring match, e.g. "身体" or "眼睛").
    // Use to bisect detachment: freeze parent only, or child only, and watch
    // which side stops moving.
    static const bool kDisableAnim = []() {
        const char* s = ::getenv("SCENE_PUPPET_DISABLE_ANIM");
        return (s && s[0] == '1' && s[1] == '\0');
    }();
    static const char* kFreezeName = ::getenv("SCENE_PUPPET_FREEZE_NAME");
    const bool freezeThis = kDisableAnim ||
        (kFreezeName && kFreezeName[0] != '\0' &&
         m_puppet->sourceFilename.find(kFreezeName) != std::string::npos);
    if (freezeThis && !m_initialBoneWorld.empty()) {
        return m_initialBoneWorld;
    }

    rebuildCurrentPoseCache();
    return m_currentBoneWorld;
}

std::vector<glm::mat4> PuppetAnimationController::getBoneTransformsAsMat4() const {
    const auto& transforms = getBoneTransformsAsMat4Ref();
    return std::vector<glm::mat4>(transforms.begin(), transforms.end());
}

const std::vector<glm::mat4>& PuppetAnimationController::getBoneTransformsAsMat4Ref() const {
    static const std::vector<glm::mat4> empty;
    if (!m_puppet) return empty;

    static const bool kDisableAnim = []() {
        const char* s = ::getenv("SCENE_PUPPET_DISABLE_ANIM");
        return (s && s[0] == '1' && s[1] == '\0');
    }();
    static const char* kFreezeName = ::getenv("SCENE_PUPPET_FREEZE_NAME");
    const bool freezeThis = kDisableAnim ||
        (kFreezeName && kFreezeName[0] != '\0' &&
         m_puppet->sourceFilename.find(kFreezeName) != std::string::npos);
    if (freezeThis && !m_initialBoneWorldAsMat4.empty()) {
        return m_initialBoneWorldAsMat4;
    }

    rebuildCurrentPoseCache();
    return m_currentBoneWorldAsMat4;
}

const std::vector<glm::mat4>& PuppetAnimationController::getPreviousBoneTransformsAsMat4Ref() const {
    static const std::vector<glm::mat4> empty;
    if (!m_puppet) return empty;

    static const bool kDisableAnim = []() {
        const char* s = ::getenv("SCENE_PUPPET_DISABLE_ANIM");
        return (s && s[0] == '1' && s[1] == '\0');
    }();
    static const char* kFreezeName = ::getenv("SCENE_PUPPET_FREEZE_NAME");
    const bool freezeThis = kDisableAnim ||
        (kFreezeName && kFreezeName[0] != '\0' &&
         m_puppet->sourceFilename.find(kFreezeName) != std::string::npos);
    if (freezeThis && !m_initialBoneWorldAsMat4.empty()) {
        return m_initialBoneWorldAsMat4;
    }

    if (m_previousBoneWorldValid && !m_previousBoneWorldAsMat4.empty()) {
        return m_previousBoneWorldAsMat4;
    }
    return getBoneTransformsAsMat4Ref();
}

std::vector<glm::mat4> PuppetAnimationController::getBoneTransforms3D() const {
    const auto& transforms = getBoneTransforms3DRef();
    return std::vector<glm::mat4>(transforms.begin(), transforms.end());
}

const std::vector<glm::mat4>& PuppetAnimationController::getBoneTransforms3DRef() const {
    static const std::vector<glm::mat4> empty;
    if (!m_puppet) return empty;

    static const bool kDisableAnim = []() {
        const char* s = ::getenv("SCENE_PUPPET_DISABLE_ANIM");
        return (s && s[0] == '1' && s[1] == '\0');
    }();
    static const char* kFreezeName = ::getenv("SCENE_PUPPET_FREEZE_NAME");
    const bool freezeThis = kDisableAnim ||
        (kFreezeName && kFreezeName[0] != '\0' &&
         m_puppet->sourceFilename.find(kFreezeName) != std::string::npos);
    if (freezeThis && !m_initialBoneWorld3D.empty()) {
        return m_initialBoneWorld3D;
    }

    rebuildCurrentPoseCache();
    return m_currentBoneWorld3D;
}

const std::vector<glm::mat4>& PuppetAnimationController::getPreviousBoneTransforms3DRef() const {
    static const std::vector<glm::mat4> empty;
    if (!m_puppet) return empty;

    static const bool kDisableAnim = []() {
        const char* s = ::getenv("SCENE_PUPPET_DISABLE_ANIM");
        return (s && s[0] == '1' && s[1] == '\0');
    }();
    static const char* kFreezeName = ::getenv("SCENE_PUPPET_FREEZE_NAME");
    const bool freezeThis = kDisableAnim ||
        (kFreezeName && kFreezeName[0] != '\0' &&
         m_puppet->sourceFilename.find(kFreezeName) != std::string::npos);
    if (freezeThis && !m_initialBoneWorld3D.empty()) {
        return m_initialBoneWorld3D;
    }

    if (m_previousBoneWorldValid && !m_previousBoneWorld3D.empty()) {
        return m_previousBoneWorld3D;
    }
    return getBoneTransforms3DRef();
}

std::vector<float> PuppetAnimationController::getBoneAlphas() const {
    std::vector<float> alphas;
    if (!m_puppet) return alphas;

    alphas.resize(m_puppet->bones.size(), 1.0f);
    for (size_t i = 0; i < m_puppet->bones.size(); ++i) {
        alphas[i] = std::clamp(blendBonePose(static_cast<int>(i)).alpha, 0.0f, 1.0f);
    }
    return alphas;
}

std::vector<glm::mat3> PuppetAnimationController::getRestBoneWorldTransforms() const {
    std::vector<glm::mat3> transforms;
    if (!m_puppet) return transforms;
    if (!m_restBoneWorld.empty()) return m_restBoneWorld;

    transforms.resize(m_puppet->bones.size());
    std::vector<glm::mat3> localTransforms(m_puppet->bones.size());
    for (size_t i = 0; i < m_puppet->bones.size(); ++i) {
        const BonePose rest = restPose(static_cast<int>(i));
        localTransforms[i] = createTransform(rest.position, rest.rotation, rest.scale);
    }
    return calculateWorldTransforms(localTransforms);
}

std::vector<glm::mat4> PuppetAnimationController::getRestBoneWorldTransforms3D() const {
    std::vector<glm::mat4> transforms;
    if (!m_puppet) return transforms;
    if (!m_restBoneWorld3D.empty()) return m_restBoneWorld3D;

    transforms.resize(m_puppet->bones.size());
    std::vector<glm::mat4> localTransforms(m_puppet->bones.size());
    for (size_t i = 0; i < m_puppet->bones.size(); ++i) {
        localTransforms[i] = createTransform3D(restPose(static_cast<int>(i)));
    }
    return calculateWorldTransforms3D(localTransforms);
}

std::optional<glm::mat3> PuppetAnimationController::getAttachmentTransform(const std::string& name) const {
    if (!m_puppet) return std::nullopt;
    const PuppetAttachment* attachment = m_puppet->findAttachment(name);
    if (!attachment) return std::nullopt;
    if (attachment->boneId < 0 || attachment->boneId >= static_cast<int>(m_puppet->bones.size())) {
        return std::nullopt;
    }

    // SCENE_PUPPET_DISABLE_ANIM=1 (all) or SCENE_PUPPET_FREEZE_NAME=<substr>
    // — return rest-pose attachment for diagnostics.
    static const bool kDisableAnim = []() {
        const char* s = ::getenv("SCENE_PUPPET_DISABLE_ANIM");
        return (s && s[0] == '1' && s[1] == '\0');
    }();
    static const char* kFreezeName = ::getenv("SCENE_PUPPET_FREEZE_NAME");
    const bool freezeThis = kDisableAnim ||
        (kFreezeName && kFreezeName[0] != '\0' &&
         m_puppet->sourceFilename.find(kFreezeName) != std::string::npos);
    if (freezeThis && !m_initialBoneWorld.empty() &&
        (size_t)attachment->boneId < m_initialBoneWorld.size()) {
        return m_initialBoneWorld[attachment->boneId] * attachment->localTransform;
    }

    rebuildCurrentPoseCache();
    if ((size_t)attachment->boneId >= m_currentBoneWorld.size()) {
        return std::nullopt;
    }
    const glm::mat3 boneWorld = m_currentBoneWorld[attachment->boneId];
    return boneWorld * attachment->localTransform;
}

std::optional<glm::mat4> PuppetAnimationController::getAttachmentTransform3D(const std::string& name) const {
    if (!m_puppet) return std::nullopt;
    const PuppetAttachment* attachment = m_puppet->findAttachment(name);
    if (!attachment) return std::nullopt;
    if (attachment->boneId < 0 || attachment->boneId >= static_cast<int>(m_puppet->bones.size())) {
        return std::nullopt;
    }

    static const bool kDisableAnim = []() {
        const char* s = ::getenv("SCENE_PUPPET_DISABLE_ANIM");
        return (s && s[0] == '1' && s[1] == '\0');
    }();
    static const char* kFreezeName = ::getenv("SCENE_PUPPET_FREEZE_NAME");
    const bool freezeThis = kDisableAnim ||
        (kFreezeName && kFreezeName[0] != '\0' &&
         m_puppet->sourceFilename.find(kFreezeName) != std::string::npos);
    if (freezeThis && !m_initialBoneWorld3D.empty() &&
        (size_t)attachment->boneId < m_initialBoneWorld3D.size()) {
        return m_initialBoneWorld3D[attachment->boneId] * attachment->localTransform3D;
    }

    const std::vector<glm::mat4>& worldTransforms = getBoneTransforms3DRef();
    if ((size_t)attachment->boneId >= worldTransforms.size()) return std::nullopt;
    return worldTransforms[attachment->boneId] * attachment->localTransform3D;
}

std::optional<glm::mat4> PuppetAnimationController::getPreviousAttachmentTransform3D(
    const std::string& name) const {
    if (!m_puppet) return std::nullopt;
    const PuppetAttachment* attachment = m_puppet->findAttachment(name);
    if (!attachment || attachment->boneId < 0 ||
        attachment->boneId >= static_cast<int>(m_puppet->bones.size())) {
        return std::nullopt;
    }
    const std::vector<glm::mat4>& worldTransforms =
        getPreviousBoneTransforms3DRef();
    if ((size_t)attachment->boneId >= worldTransforms.size()) return std::nullopt;
    return worldTransforms[attachment->boneId] * attachment->localTransform3D;
}

std::optional<glm::mat4> PuppetAnimationController::getRestAttachmentTransform3D(const std::string& name) const {
    if (!m_puppet) return std::nullopt;
    const PuppetAttachment* attachment = m_puppet->findAttachment(name);
    if (!attachment) return std::nullopt;
    if (attachment->boneId < 0 || attachment->boneId >= static_cast<int>(m_puppet->bones.size())) {
        return std::nullopt;
    }

    if ((size_t)attachment->boneId >= m_restBoneWorld3D.size()) return std::nullopt;
    return m_restBoneWorld3D[attachment->boneId] * attachment->localTransform3D;
}

bool PuppetAnimationController::uses3DBoneTransforms() const {
    return m_puppet && m_uses3DBoneTransforms;
}

const std::vector<VertexWeight>& PuppetAnimationController::getVertexWeights() const {
    static std::vector<VertexWeight> empty;
    if (!m_puppet) return empty;
    return m_puppet->vertexWeights;
}

const PuppetMesh& PuppetAnimationController::getPuppetMesh() const {
    static PuppetMesh empty;
    if (!m_puppet) return empty;
    return m_puppet->mesh;
}

bool PuppetAnimationController::usesBoneAlpha() const {
    return m_puppet && m_usesBoneAlpha;
}

bool PuppetAnimationController::usesBonePhysics() const {
    return m_puppet && m_puppet->usesBonePhysics();
}

size_t PuppetAnimationController::physicsBoneCount() const {
    if (!m_puppet) return 0;
    return static_cast<size_t>(std::count_if(
        m_puppet->bones.begin(), m_puppet->bones.end(),
        [](const PuppetBone& bone) { return bone.physics.enabled(); }));
}

PuppetAnimationController::BonePose PuppetAnimationController::restPose(int boneId) const {
    if (!m_puppet) return {};
    if (boneId >= 0 && boneId < static_cast<int>(m_restPoses.size())) {
        return m_restPoses[boneId];
    }
    const PuppetBone* bone = m_puppet->findBone(boneId);
    if (!bone) return {};
    return BonePose{
        .position = bone->position,
        .positionZ = bone->positionZ,
        .rotationXY = bone->rotationXY,
        .rotation = bone->rotation,
        .scale = bone->scale,
        .scaleZ = bone->scaleZ,
        .alpha = bone->alpha,
    };
}

PuppetAnimationController::BonePose PuppetAnimationController::interpolateBone(int boneId, int animationId, double time) const {
    if (!m_puppet || animationId < 0) return restPose(boneId);
    return interpolateTrackPose(boneId, m_puppet->findAnimationTrack(animationId, boneId), time);
}

PuppetAnimationController::BonePose PuppetAnimationController::interpolateTrackPose(
    int boneId, const BoneAnimation* track, double time) const {
    const BonePose rest = restPose(boneId);
    if (!track) return rest;
    const BoneKeyframe kf = interpolateKeyframes(track->keyframes, time);
    return BonePose{
        .position = kf.position,
        .positionZ = kf.positionZ,
        .rotationXY = kf.rotationXY,
        .rotation = kf.rotation,
        .scale = kf.scale,
        .scaleZ = kf.scaleZ,
        .alpha = kf.alpha,
    };
}

BoneKeyframe PuppetAnimationController::interpolateKeyframes(
    const std::vector<BoneKeyframe>& keyframes, double time) const {
    if (keyframes.empty()) {
        BoneKeyframe kf;
        kf.position = glm::vec2(0.0f);
        kf.rotation = 0.0f;
        kf.scale = glm::vec2(1.0f);
        kf.scaleZ = 1.0f;
        return kf;
    }

    if (keyframes.size() == 1 || time <= keyframes.front().time) {
        return keyframes.front();
    }
    if (time >= keyframes.back().time) {
        return keyframes.back();
    }

    for (size_t i = 0; i + 1 < keyframes.size(); ++i) {
        const BoneKeyframe& kf0 = keyframes[i];
        const BoneKeyframe& kf1 = keyframes[i + 1];
        if (time < kf0.time || time > kf1.time) continue;

        const float t = static_cast<float>((time - kf0.time) / (kf1.time - kf0.time));
        BoneKeyframe result;
        result.time = time;
        result.position = glm::mix(kf0.position, kf1.position, t);
        result.positionZ = glm::mix(kf0.positionZ, kf1.positionZ, t);
        result.rotationXY.x = wrapAngle(
            kf0.rotationXY.x +
            shortestAngleDelta(kf0.rotationXY.x, kf1.rotationXY.x) * t);
        result.rotationXY.y = wrapAngle(
            kf0.rotationXY.y +
            shortestAngleDelta(kf0.rotationXY.y, kf1.rotationXY.y) * t);
        result.rotation = wrapAngle(kf0.rotation + shortestAngleDelta(kf0.rotation, kf1.rotation) * t);
        result.scale = glm::mix(kf0.scale, kf1.scale, t);
        result.scaleZ = glm::mix(kf0.scaleZ, kf1.scaleZ, t);
        result.alpha = glm::mix(kf0.alpha, kf1.alpha, t);
        return result;
    }

    return keyframes.back();
}

PuppetAnimationController::BonePose PuppetAnimationController::blendBonePose(int boneId) const {
    const BonePose rest = restPose(boneId);
    if (m_layers.empty()) {
        return rest;
    }

    glm::vec2 absolutePosSum(0.0f);
    float absolutePosZSum = 0.0f;
    glm::vec2 absoluteScaleSum(0.0f);
    float absoluteScaleZSum = 0.0f;
    float absoluteAlphaSum = 0.0f;
    float absoluteRotSin = 0.0f;
    float absoluteRotCos = 0.0f;
    float absoluteRotXSin = 0.0f;
    float absoluteRotXCos = 0.0f;
    float absoluteRotYSin = 0.0f;
    float absoluteRotYCos = 0.0f;
    float absoluteWeight = 0.0f;

    glm::vec2 additivePos(0.0f);
    float additivePosZ = 0.0f;
    glm::vec2 additiveScale(0.0f);
    float additiveScaleZ = 0.0f;
    float additiveAlpha = 0.0f;
    float additiveRot = 0.0f;
    glm::vec2 additiveRotXY(0.0f);

    for (const auto& layer : m_layers) {
        if (!layer.visible) continue;
        const float weight = effectiveLayerBlend(layer);
        if (weight <= 0.0f) continue;

        const BoneAnimation* track = trackForLayerBone(layer, boneId);
        const BonePose pose = interpolateTrackPose(boneId, track, layer.sampleTime);
        if (layer.additive) {
            // Additive layers add the animation's delta from its OWN baseline
            // (t=0 keyframe), not from the MDLS bind pose.  Using the MDLS
            // rest pose would inject a permanent offset equal to the gap
            // between the bind pose and the animation's first keyframe,
            // causing exaggerated motion.
            //
            // One-shot entry layers are different: artists author the start
            // keyframe as the offset pose and the last keyframe as the
            // settled pose.  Subtracting t=0 cancels the entrance frame and
            // makes the layer move away from rest as it plays.  Use the rest
            // pose as the additive origin for Once/Single clips.
            const bool oneShotAdditive =
                layer.playbackMode == Data::Model::PuppetPlaybackMode::Once;
            const BonePose baseline = oneShotAdditive
                ? rest
                : ((boneId >= 0 && boneId < static_cast<int>(layer.baselinePoses.size()))
                    ? layer.baselinePoses[boneId]
                    : interpolateTrackPose(boneId, track, 0.0));
            additivePos += (pose.position - baseline.position) * weight;
            additivePosZ += (pose.positionZ - baseline.positionZ) * weight;
            additiveScale += (pose.scale - baseline.scale) * weight;
            additiveScaleZ += (pose.scaleZ - baseline.scaleZ) * weight;
            additiveAlpha += (pose.alpha - baseline.alpha) * weight;
            additiveRot += shortestAngleDelta(baseline.rotation, pose.rotation) * weight;
            additiveRotXY.x += shortestAngleDelta(baseline.rotationXY.x, pose.rotationXY.x) * weight;
            additiveRotXY.y += shortestAngleDelta(baseline.rotationXY.y, pose.rotationXY.y) * weight;
            continue;
        }

        absolutePosSum += pose.position * weight;
        absolutePosZSum += pose.positionZ * weight;
        absoluteScaleSum += pose.scale * weight;
        absoluteScaleZSum += pose.scaleZ * weight;
        absoluteAlphaSum += pose.alpha * weight;
        absoluteRotSin += std::sin(pose.rotation) * weight;
        absoluteRotCos += std::cos(pose.rotation) * weight;
        absoluteRotXSin += std::sin(pose.rotationXY.x) * weight;
        absoluteRotXCos += std::cos(pose.rotationXY.x) * weight;
        absoluteRotYSin += std::sin(pose.rotationXY.y) * weight;
        absoluteRotYCos += std::cos(pose.rotationXY.y) * weight;
        absoluteWeight += weight;
    }

    BonePose result = rest;
    if (absoluteWeight <= 0.0f) {
        // MDLA stores complete local bone poses, even for layers marked
        // additive.  When a stack has no contributing absolute layer, the
        // first looping additive clip supplies the shared reference pose and
        // every additive layer contributes only its delta from its own first
        // sample.  Starting from MDLS instead leaves atlas-authored rigs in
        // their packed texture layout (Elaina); adding every complete first
        // sample instead applies that reference pose N times.  One-shot clips
        // retain the separate rest-relative entrance semantics above.
        for (const auto& layer : m_layers) {
            if (!layer.additive ||
                layer.playbackMode == Data::Model::PuppetPlaybackMode::Once ||
                boneId < 0 ||
                boneId >= static_cast<int>(layer.baselinePoses.size()) ||
                trackForLayerBone(layer, boneId) == nullptr) {
                continue;
            }
            result = layer.baselinePoses[boneId];
            break;
        }
    }
    if (absoluteWeight > 0.0f) {
        const glm::vec2 avgPos = absolutePosSum / absoluteWeight;
        const float avgPosZ = absolutePosZSum / absoluteWeight;
        const glm::vec2 avgScale = absoluteScaleSum / absoluteWeight;
        const float avgScaleZ = absoluteScaleZSum / absoluteWeight;
        const float avgAlpha = absoluteAlphaSum / absoluteWeight;
        const float alpha = std::clamp(absoluteWeight, 0.0f, 1.0f);
        result.position = glm::mix(rest.position, avgPos, alpha);
        result.positionZ = glm::mix(rest.positionZ, avgPosZ, alpha);
        result.scale = glm::mix(rest.scale, avgScale, alpha);
        result.scaleZ = glm::mix(rest.scaleZ, avgScaleZ, alpha);
        result.alpha = glm::mix(rest.alpha, avgAlpha, alpha);
        result.rotation = blendAngleSums(rest.rotation, absoluteRotSin, absoluteRotCos, absoluteWeight);
        result.rotationXY.x = blendAngleSums(rest.rotationXY.x, absoluteRotXSin, absoluteRotXCos, absoluteWeight);
        result.rotationXY.y = blendAngleSums(rest.rotationXY.y, absoluteRotYSin, absoluteRotYCos, absoluteWeight);
    }

    result.position += additivePos;
    result.positionZ += additivePosZ;
    result.scale += additiveScale;
    result.scaleZ += additiveScaleZ;
    result.alpha = std::clamp(result.alpha + additiveAlpha, 0.0f, 1.0f);
    result.rotation = wrapAngle(result.rotation + additiveRot);
    result.rotationXY.x = wrapAngle(result.rotationXY.x + additiveRotXY.x);
    result.rotationXY.y = wrapAngle(result.rotationXY.y + additiveRotXY.y);
    return result;
}

glm::mat3 PuppetAnimationController::blendBoneTransforms(int boneId) const {
    const BonePose pose = blendBonePose(boneId);
    return createTransform(pose.position, pose.rotation, pose.scale);
}

glm::mat4 PuppetAnimationController::blendBoneTransforms3D(int boneId) const {
    return createTransform3D(blendBonePose(boneId));
}

const BoneAnimation* PuppetAnimationController::trackForLayerBone(const AnimationLayer& layer, int boneId) const {
    if (boneId >= 0 && boneId < static_cast<int>(layer.tracksByBone.size())) {
        return layer.tracksByBone[boneId];
    }
    return m_puppet ? m_puppet->findAnimationTrack(layer.animationId, boneId) : nullptr;
}

void PuppetAnimationController::rebuildLayerCaches(AnimationLayer& layer) const {
    layer.tracksByBone.clear();
    layer.baselinePoses.clear();
    if (!m_puppet) return;

    const size_t boneCount = m_puppet->bones.size();
    layer.tracksByBone.resize(boneCount, nullptr);
    layer.baselinePoses.resize(boneCount);
    for (size_t i = 0; i < boneCount; ++i) {
        const int boneId = static_cast<int>(i);
        const BoneAnimation* track = m_puppet->findAnimationTrack(layer.animationId, boneId);
        layer.tracksByBone[i] = track;
        layer.baselinePoses[i] = interpolateTrackPose(boneId, track, 0.0);
    }
}

void PuppetAnimationController::rebuildStaticPoseCaches() {
    m_restPoses.clear();
    m_restBoneWorld.clear();
    m_restBoneWorld3D.clear();
    m_restBoneWorldInverse3D.clear();
    m_restBoneWorldAsMat4.clear();
    m_restBoneWorldInverseAsMat4.clear();
    if (!m_puppet) return;

    const size_t boneCount = m_puppet->bones.size();
    m_restPoses.resize(boneCount);
    std::vector<glm::mat3> localTransforms(boneCount);
    std::vector<glm::mat4> localTransforms3D(boneCount);
    for (size_t i = 0; i < boneCount; ++i) {
        BonePose pose;
        if (const PuppetBone* bone = m_puppet->findBone(static_cast<int>(i))) {
            pose.position = bone->position;
            pose.positionZ = bone->positionZ;
            pose.rotationXY = bone->rotationXY;
            pose.rotation = bone->rotation;
            pose.scale = bone->scale;
            pose.scaleZ = bone->scaleZ;
            pose.alpha = bone->alpha;
        }
        m_restPoses[i] = pose;
        localTransforms[i] = createTransform(pose.position, pose.rotation, pose.scale);
        const PuppetBone* bone = m_puppet->findBone(static_cast<int>(i));
        localTransforms3D[i] = bone && bone->hasLocalTransform3D
            ? bone->localTransform3D
            : createTransform3D(pose);
    }

    m_restBoneWorld = calculateWorldTransforms(localTransforms);
    m_restBoneWorld3D = calculateWorldTransforms3D(localTransforms3D);
    m_restBoneWorldInverse3D.reserve(m_restBoneWorld3D.size());
    for (const glm::mat4& matrix : m_restBoneWorld3D) {
        m_restBoneWorldInverse3D.push_back(glm::inverse(matrix));
    }
    m_restBoneWorldAsMat4.reserve(m_restBoneWorld.size());
    m_restBoneWorldInverseAsMat4.reserve(m_restBoneWorld.size());
    for (const glm::mat3& m : m_restBoneWorld) {
        const glm::mat4 m4 = mat3ToMat4(m);
        m_restBoneWorldAsMat4.push_back(m4);
        m_restBoneWorldInverseAsMat4.push_back(glm::inverse(m4));
    }
}

void PuppetAnimationController::invalidateCurrentPoseCache() {
    m_currentBoneWorldValid = false;
}

void PuppetAnimationController::rebuildCurrentPoseCache() const {
    if (m_currentBoneWorldValid) return;

    m_currentBoneWorld.clear();
    m_currentBoneWorldAsMat4.clear();
    m_currentBoneWorld3D.clear();
    if (!m_puppet) {
        m_currentBoneWorldValid = true;
        return;
    }

    const size_t boneCount = m_puppet->bones.size();
    std::vector<glm::mat3> localTransforms(boneCount);
    std::vector<glm::mat4> localTransforms3D(boneCount);
    for (size_t i = 0; i < boneCount; ++i) {
        const int boneId = static_cast<int>(i);
        BonePose pose = blendBonePose(boneId);
        const auto& physicsOffsets = m_physics.rotationOffsets();
        if (i < physicsOffsets.size()) {
            pose.rotation = wrapAngle(pose.rotation + physicsOffsets[i]);
        }
        localTransforms[i] = createTransform(pose.position, pose.rotation, pose.scale);

        bool hasAnimatedTrack = false;
        for (const AnimationLayer& layer : m_layers) {
            PuppetLayerBlendRuntimeState blendState = layer.blendRuntime;
            const float weight = evaluatePuppetLayerBlend(
                layer.blend,
                layer.duration,
                layer.sampleTime,
                layer.blendTime,
                layer.playbackMode == Data::Model::PuppetPlaybackMode::PingPong,
                blendState);
            if (layer.visible && weight > 0.0f &&
                trackForLayerBone(layer, boneId) != nullptr) {
                hasAnimatedTrack = true;
                break;
            }
        }
        const PuppetBone* bone = m_puppet->findBone(boneId);
        const bool hasPhysicsOffset =
            i < physicsOffsets.size() && std::abs(physicsOffsets[i]) > 1.0e-7f;
        localTransforms3D[i] = !hasAnimatedTrack && !hasPhysicsOffset &&
            bone && bone->hasLocalTransform3D
                ? bone->localTransform3D
                : createTransform3D(pose);
    }

    m_currentBoneWorld = calculateWorldTransforms(localTransforms);
    m_currentBoneWorld3D = calculateWorldTransforms3D(localTransforms3D);
    m_currentBoneWorldAsMat4.clear();
    m_currentBoneWorldAsMat4.reserve(boneCount);
    for (const glm::mat3& worldTransform : m_currentBoneWorld) {
        m_currentBoneWorldAsMat4.push_back(mat3ToMat4(worldTransform));
    }
    m_currentBoneWorldValid = true;
}

std::vector<glm::mat3> PuppetAnimationController::calculateWorldTransforms(
    const std::vector<glm::mat3>& localTransforms) const {
    std::vector<glm::mat3> world(localTransforms.size(), glm::mat3(1.0f));
    if (!m_puppet) return world;

    std::vector<unsigned char> state(localTransforms.size(), 0);
    auto compute = [&](auto&& self, int boneId) -> glm::mat3 {
        if (boneId < 0 || boneId >= static_cast<int>(localTransforms.size()) ||
            boneId >= static_cast<int>(m_puppet->bones.size())) {
            return glm::mat3(1.0f);
        }
        if (state[boneId] == 2) return world[boneId];
        if (state[boneId] == 1) return localTransforms[boneId];

        state[boneId] = 1;
        glm::mat3 result = localTransforms[boneId];
        const int parent = m_puppet->bones[boneId].parent;
        if (parent >= 0 && parent < static_cast<int>(localTransforms.size()) &&
            parent < static_cast<int>(m_puppet->bones.size()) &&
            parent != boneId) {
            result = self(self, parent) * result;
        }
        world[boneId] = result;
        state[boneId] = 2;
        return result;
    };

    for (size_t i = 0; i < localTransforms.size(); ++i) {
        (void)compute(compute, static_cast<int>(i));
    }
    return world;
}

std::vector<glm::mat4> PuppetAnimationController::calculateWorldTransforms3D(
    const std::vector<glm::mat4>& localTransforms) const {
    std::vector<glm::mat4> world(localTransforms.size(), glm::mat4(1.0f));
    if (!m_puppet) return world;

    std::vector<unsigned char> state(localTransforms.size(), 0);
    auto compute = [&](auto&& self, int boneId) -> glm::mat4 {
        if (boneId < 0 || boneId >= static_cast<int>(localTransforms.size()) ||
            boneId >= static_cast<int>(m_puppet->bones.size())) {
            return glm::mat4(1.0f);
        }
        if (state[boneId] == 2) return world[boneId];
        if (state[boneId] == 1) return localTransforms[boneId];

        state[boneId] = 1;
        glm::mat4 result = localTransforms[boneId];
        const int parent = m_puppet->bones[boneId].parent;
        if (parent >= 0 && parent < static_cast<int>(localTransforms.size()) &&
            parent < static_cast<int>(m_puppet->bones.size()) &&
            parent != boneId) {
            result = self(self, parent) * result;
        }
        world[boneId] = result;
        state[boneId] = 2;
        return result;
    };

    for (size_t i = 0; i < localTransforms.size(); ++i) {
        (void)compute(compute, static_cast<int>(i));
    }
    return world;
}

glm::mat3 PuppetAnimationController::createTransform(
    const glm::vec2& translation, float rotation, const glm::vec2& scale) const {
    const float c = std::cos(rotation);
    const float s = std::sin(rotation);

    glm::mat3 mat(1.0f);
    mat[0][0] = scale.x * c;
    mat[0][1] = scale.x * s;
    mat[1][0] = -scale.y * s;
    mat[1][1] = scale.y * c;
    mat[2][0] = translation.x;
    mat[2][1] = translation.y;
    return mat;
}

glm::mat4 PuppetAnimationController::createTransform3D(const BonePose& pose) const {
    glm::mat4 mat(1.0f);
    mat = glm::translate(mat, glm::vec3(pose.position, pose.positionZ));
    mat = glm::rotate(mat, pose.rotation, glm::vec3(0.0f, 0.0f, 1.0f));
    mat = glm::rotate(mat, pose.rotationXY.y, glm::vec3(0.0f, 1.0f, 0.0f));
    mat = glm::rotate(mat, pose.rotationXY.x, glm::vec3(1.0f, 0.0f, 0.0f));
    mat = glm::scale(mat, glm::vec3(pose.scale, pose.scaleZ));
    return mat;
}

glm::mat4 PuppetAnimationController::mat3ToMat4(const glm::mat3& m) {
    glm::mat4 out(1.0f);
    out[0][0] = m[0][0]; out[0][1] = m[0][1];
    out[1][0] = m[1][0]; out[1][1] = m[1][1];
    out[3][0] = m[2][0]; out[3][1] = m[2][1];
    return out;
}

float PuppetAnimationController::wrapAngle(float angle) {
    constexpr float kTau = 6.28318530717958647692f;
    while (angle > glm::pi<float>()) angle -= kTau;
    while (angle < -glm::pi<float>()) angle += kTau;
    return angle;
}

float PuppetAnimationController::shortestAngleDelta(float from, float to) {
    return wrapAngle(to - from);
}

float PuppetAnimationController::blendAngleSums(
    float rest, float sinSum, float cosSum, float totalWeight) {
    if (totalWeight <= 0.0f) return rest;
    const float alpha = std::clamp(totalWeight, 0.0f, 1.0f);
    const float avg = std::atan2(sinSum, cosSum);
    return wrapAngle(rest + shortestAngleDelta(rest, avg) * alpha);
}

float PuppetAnimationController::effectiveLayerBlend(const AnimationLayer& layer) {
    return evaluatePuppetLayerBlend(
        layer.blend,
        layer.duration,
        layer.sampleTime,
        layer.blendTime,
        layer.playbackMode == Data::Model::PuppetPlaybackMode::PingPong,
        layer.blendRuntime);
}
