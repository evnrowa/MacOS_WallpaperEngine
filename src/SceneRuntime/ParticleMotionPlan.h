#pragma once

#include <array>
#include <cmath>
#include <cstdint>

#include "SceneParticleObject.h"

namespace SceneRuntime {

// A particle system is classified from parsed structure and typed runtime
// dependencies. Names, preset paths, materials, and texture names are never
// inputs to this decision.
enum class ParticleMotionBackend : uint8_t {
    LiveSimulation = 0,
    AnalyticByAge,
    RecordedRelative,
    RecordedAnchored,
};

enum class ParticleMotionReason : uint32_t {
    None                    = 0,
    PointerControlPoint     = 1u << 0,
    AudioReactiveMotion     = 1u << 1,
    ScriptedMotion          = 1u << 2,
    CoupledSpawner          = 1u << 3,
    UnknownEmitter          = 1u << 4,
    ControlPointForce       = 1u << 5,
    ContinuousTurbulence    = 1u << 6,
    NonLinearMovement       = 1u << 7,
    NonLinearAngularMotion  = 1u << 8,
    RopeStreamline          = 1u << 9,
    AgeAnalytic             = 1u << 10,
    LiveChildren            = 1u << 11,
};

constexpr ParticleMotionReason operator|(ParticleMotionReason lhs,
                                         ParticleMotionReason rhs) {
    return static_cast<ParticleMotionReason>(
        static_cast<uint32_t>(lhs) | static_cast<uint32_t>(rhs));
}

constexpr ParticleMotionReason& operator|=(ParticleMotionReason& lhs,
                                           ParticleMotionReason rhs) {
    lhs = lhs | rhs;
    return lhs;
}

constexpr bool particleMotionHasReason(ParticleMotionReason reasons,
                                       ParticleMotionReason reason) {
    return (static_cast<uint32_t>(reasons) & static_cast<uint32_t>(reason)) != 0u;
}

struct ParticleMotionAnalysisContext {
    // True when a typed script binding can alter a motion parameter. The
    // first implementation is deliberately conservative: it keeps the whole
    // system live until semantic external-input tracking is available.
    bool hasScriptedMotion = false;

    // The optional rope streamline samples system time every frame and is not
    // the ordinary spawn-time turbulent-velocity initializer.
    bool ropeStreamlineEnabled = false;
};

struct ParticleMotionPlan {
    ParticleMotionBackend backend = ParticleMotionBackend::LiveSimulation;
    ParticleMotionReason reasons = ParticleMotionReason::None;
    bool keepChildrenLive = false;
    bool transformSensitive = false;

    bool usesAnalyticExecution() const {
        return backend == ParticleMotionBackend::AnalyticByAge;
    }
};

inline const char* particleMotionBackendName(ParticleMotionBackend backend) {
    switch (backend) {
        case ParticleMotionBackend::LiveSimulation: return "live";
        case ParticleMotionBackend::AnalyticByAge: return "analytic-age";
        case ParticleMotionBackend::RecordedRelative: return "recorded-relative";
        case ParticleMotionBackend::RecordedAnchored: return "recorded-anchored";
    }
    return "live";
}

namespace ParticleMotionDetail {

constexpr int kControlPointCount = 8;

inline bool isPointerControlPoint(const SceneParticleObject::ControlPoint& cp) {
    return (cp.flags & 1u) != 0u || cp.lockToPointer;
}

inline bool vectorHasMagnitude(const glm::vec3& value) {
    constexpr float kEpsilon = 1.0e-7f;
    return std::abs(value.x) > kEpsilon ||
           std::abs(value.y) > kEpsilon ||
           std::abs(value.z) > kEpsilon;
}

struct ControlPointUsage {
    std::array<bool, kControlPointCount> effectivePointerSource{};
    std::array<bool, kControlPointCount> used{};
};

inline ControlPointUsage collectControlPointUsage(const SceneParticleObject& object) {
    ControlPointUsage result;
    std::array<bool, kControlPointCount> authoredPointerSource{};

    for (const auto& cp : object.controlPoints) {
        if (cp.id < 0 || cp.id >= kControlPointCount) continue;
        const bool pointer = isPointerControlPoint(cp);
        authoredPointerSource[static_cast<size_t>(cp.id)] = pointer;
        result.effectivePointerSource[static_cast<size_t>(cp.id)] = pointer;
    }

    // Matches SceneRendererParticles: scene instance control points are
    // applied after authored points and replace their effective source.
    for (const auto& cp : object.instanceControlPoints) {
        if (cp.id < 0 || cp.id >= kControlPointCount) continue;
        result.effectivePointerSource[static_cast<size_t>(cp.id)] =
            isPointerControlPoint(cp);
    }

    auto markUsed = [&](int controlPoint) {
        if (controlPoint < 0 || controlPoint >= kControlPointCount) return;
        result.used[static_cast<size_t>(controlPoint)] = true;
    };

    for (const auto& emitter : object.emitters) {
        int controlPoint = emitter.controlPoint;
        // This is the renderer's structural CP0 fallback. It is selected from
        // the authored declaration, while the value source is read from the
        // effective table after instance overrides.
        if (controlPoint == -1 && authoredPointerSource[0]) controlPoint = 0;
        markUsed(controlPoint);
    }

    if (!object.controlPointAttractOps.empty()) {
        for (const auto& op : object.controlPointAttractOps) {
            markUsed(op.controlPoint);
        }
    } else if (object.opControlPointAttract) {
        markUsed(object.controlPoint);
    }

    for (const auto& op : object.vortexOps) markUsed(op.controlPoint);

    return result;
}

inline bool usesPointerControlPoint(const SceneParticleObject& object) {
    const ControlPointUsage usage = collectControlPointUsage(object);
    for (size_t i = 0; i < usage.used.size(); ++i) {
        if (usage.used[i] && usage.effectivePointerSource[i]) return true;
    }
    return false;
}

inline bool hasUnknownEmitter(const SceneParticleObject& object) {
    if (object.emitters.empty()) {
        return object.emitterType == SceneParticleObject::EmitterType::Unknown;
    }
    for (const auto& emitter : object.emitters) {
        if (emitter.type == SceneParticleObject::EmitterType::Unknown) return true;
    }
    return false;
}

inline bool hasAudioReactiveMotion(const SceneParticleObject& object) {
    if (object.opTurbulenceContinuous && object.turbOpAudioProcessingMode > 0) {
        return true;
    }
    for (const auto& vortex : object.vortexOps) {
        if (vortex.audioProcessingMode > 0) return true;
    }
    return false;
}

} // namespace ParticleMotionDetail

inline ParticleMotionPlan analyzeParticleMotion(
    const SceneParticleObject& object,
    const ParticleMotionAnalysisContext& context = {}) {
    ParticleMotionPlan plan;
    plan.keepChildrenLive = !object.children.empty();
    plan.transformSensitive = object.usesWorldSpaceSimulation();
    if (plan.keepChildrenLive) plan.reasons |= ParticleMotionReason::LiveChildren;

    if (ParticleMotionDetail::usesPointerControlPoint(object)) {
        plan.reasons |= ParticleMotionReason::PointerControlPoint;
    }
    if (ParticleMotionDetail::hasAudioReactiveMotion(object)) {
        plan.reasons |= ParticleMotionReason::AudioReactiveMotion;
    }
    if (context.hasScriptedMotion) {
        plan.reasons |= ParticleMotionReason::ScriptedMotion;
    }
    if (object.emitAtSpawnerParents) {
        plan.reasons |= ParticleMotionReason::CoupledSpawner;
    }
    if (ParticleMotionDetail::hasUnknownEmitter(object)) {
        plan.reasons |= ParticleMotionReason::UnknownEmitter;
    }
    if (context.ropeStreamlineEnabled &&
        object.rendererType == SceneParticleObject::RendererType::Rope &&
        object.hasTurbulentVelocityRandom && object.turbulentOffset == 0.0f) {
        plan.reasons |= ParticleMotionReason::RopeStreamline;
    }

    constexpr uint32_t kHardLiveReasons =
        static_cast<uint32_t>(ParticleMotionReason::PointerControlPoint) |
        static_cast<uint32_t>(ParticleMotionReason::AudioReactiveMotion) |
        static_cast<uint32_t>(ParticleMotionReason::ScriptedMotion) |
        static_cast<uint32_t>(ParticleMotionReason::CoupledSpawner) |
        static_cast<uint32_t>(ParticleMotionReason::UnknownEmitter) |
        static_cast<uint32_t>(ParticleMotionReason::RopeStreamline);
    if ((static_cast<uint32_t>(plan.reasons) & kHardLiveReasons) != 0u) {
        plan.backend = ParticleMotionBackend::LiveSimulation;
        return plan;
    }

    if (object.opControlPointAttract || object.opVortex) {
        plan.backend = ParticleMotionBackend::RecordedAnchored;
        plan.reasons |= ParticleMotionReason::ControlPointForce;
        return plan;
    }

    if (object.opTurbulenceContinuous) {
        // Continuous turbulence samples absolute position and system time, so
        // the conservative recording form retains the authored local anchor.
        plan.backend = ParticleMotionBackend::RecordedAnchored;
        plan.reasons |= ParticleMotionReason::ContinuousTurbulence;
        return plan;
    }

    const bool nonlinearMovement =
        object.opMovement &&
        (std::abs(object.drag) > 1.0e-7f ||
         ParticleMotionDetail::vectorHasMagnitude(object.gravity));
    const bool nonlinearAngular =
        object.opAngularMovement &&
        (std::abs(object.angularDrag) > 1.0e-7f ||
         ParticleMotionDetail::vectorHasMagnitude(object.angularForce));
    if (nonlinearMovement || nonlinearAngular) {
        plan.backend = ParticleMotionBackend::RecordedRelative;
        if (nonlinearMovement) plan.reasons |= ParticleMotionReason::NonLinearMovement;
        if (nonlinearAngular) {
            plan.reasons |= ParticleMotionReason::NonLinearAngularMotion;
        }
        return plan;
    }

    plan.backend = ParticleMotionBackend::AnalyticByAge;
    plan.reasons |= ParticleMotionReason::AgeAnalytic;
    return plan;
}

} // namespace SceneRuntime
