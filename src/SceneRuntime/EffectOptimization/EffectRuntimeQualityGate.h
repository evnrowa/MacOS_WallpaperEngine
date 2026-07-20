#pragma once

#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>

#include "FrameUniformLiftLowering.h"
#include "SceneRuntime/ScenePass.h"
#include "SceneRuntime/UserSettingAccessors.h"

namespace SceneRuntime::EffectOptimization {

inline constexpr std::string_view kFrameUniformLiftRuntimeCombo =
    "WE_FRAME_UNIFORM_LIFT_GPU";
inline constexpr std::string_view kFrameUniformLiftSphereCountMaterial =
    "球体数量";
inline constexpr std::string_view kFrameUniformLiftFusionMaterial =
    "液体融合度";
inline constexpr std::string_view kFrameUniformLiftMinBlobSizeMaterial =
    "球体最小尺寸限制";
inline constexpr std::string_view kFrameUniformLiftAnimationSpeedMaterial =
    "动画速度";
inline constexpr std::string_view kFrameUniformLiftLiquidSizeMaterial =
    "液体大小";
inline constexpr std::string_view kFrameUniformLiftMotionRangeMaterial =
    "运动范围";

inline constexpr float kFrameUniformLiftMaximumQualifiedFusion = 2.0f;
inline constexpr float kFrameUniformLiftMinimumQualifiedMinBlobSize = 0.0f;
inline constexpr float kFrameUniformLiftMaximumQualifiedMinBlobSize = 0.12f;
inline constexpr float kFrameUniformLiftMinimumQualifiedAnimationSpeed = 0.1f;
inline constexpr float kFrameUniformLiftMaximumQualifiedAnimationSpeed = 1.0f;
inline constexpr float kFrameUniformLiftMinimumQualifiedLiquidSize = 0.0f;
inline constexpr float kFrameUniformLiftMaximumQualifiedLiquidSize = 1.8f;
inline constexpr float kFrameUniformLiftMinimumQualifiedMotionRange = 0.1f;
inline constexpr float kFrameUniformLiftMaximumQualifiedMotionRange = 1.9f;
inline constexpr uint32_t kFrameUniformLiftMaximumQualifiedDisplayWidth = 1920;
inline constexpr uint32_t kFrameUniformLiftMaximumQualifiedDisplayHeight = 1080;

// The v1 candidate was qualified only for this bounded live-property and
// displayed-output extent class. Project properties and display extents remain
// live after scene load, so the immutable load plan alone cannot enforce the
// visual-error envelope. This per-draw decision keeps
// the derived helper resident but selects the original shader branch whenever
// a current value leaves the measured class.
enum class FrameUniformLiftRuntimeGateReason {
    NotCandidate = 0,
    Qualified,
    MissingSphereCount,
    MissingFusion,
    MissingMinBlobSize,
    MissingAnimationSpeed,
    MissingLiquidSize,
    MissingMotionRange,
    NonFinite,
    SphereCountMismatch,
    FusionOutOfRange,
    MinBlobSizeOutOfRange,
    AnimationSpeedOutOfRange,
    LiquidSizeOutOfRange,
    MotionRangeOutOfRange,
    MissingDisplayExtent,
    DisplayExtentOutOfRange,
};

struct FrameUniformLiftRuntimeGateDecision {
    bool candidateRequested = false;
    bool candidateAllowed = false;
    FrameUniformLiftRuntimeGateReason reason =
        FrameUniformLiftRuntimeGateReason::NotCandidate;
    std::optional<float> sphereCount;
    std::optional<float> fusion;
    std::optional<float> minBlobSize;
    std::optional<float> animationSpeed;
    std::optional<float> liquidSize;
    std::optional<float> motionRange;
    uint32_t displayWidth = 0;
    uint32_t displayHeight = 0;
};

[[nodiscard]] inline std::string_view toString(
    FrameUniformLiftRuntimeGateReason reason) noexcept {
    switch (reason) {
        case FrameUniformLiftRuntimeGateReason::NotCandidate:
            return "not_candidate";
        case FrameUniformLiftRuntimeGateReason::Qualified:
            return "qualified";
        case FrameUniformLiftRuntimeGateReason::MissingSphereCount:
            return "missing_sphere_count";
        case FrameUniformLiftRuntimeGateReason::MissingFusion:
            return "missing_fusion";
        case FrameUniformLiftRuntimeGateReason::MissingMinBlobSize:
            return "missing_min_blob_size";
        case FrameUniformLiftRuntimeGateReason::MissingAnimationSpeed:
            return "missing_animation_speed";
        case FrameUniformLiftRuntimeGateReason::MissingLiquidSize:
            return "missing_liquid_size";
        case FrameUniformLiftRuntimeGateReason::MissingMotionRange:
            return "missing_motion_range";
        case FrameUniformLiftRuntimeGateReason::NonFinite:
            return "non_finite";
        case FrameUniformLiftRuntimeGateReason::SphereCountMismatch:
            return "sphere_count_mismatch";
        case FrameUniformLiftRuntimeGateReason::FusionOutOfRange:
            return "fusion_out_of_range";
        case FrameUniformLiftRuntimeGateReason::MinBlobSizeOutOfRange:
            return "min_blob_size_out_of_range";
        case FrameUniformLiftRuntimeGateReason::AnimationSpeedOutOfRange:
            return "animation_speed_out_of_range";
        case FrameUniformLiftRuntimeGateReason::LiquidSizeOutOfRange:
            return "liquid_size_out_of_range";
        case FrameUniformLiftRuntimeGateReason::MotionRangeOutOfRange:
            return "motion_range_out_of_range";
        case FrameUniformLiftRuntimeGateReason::MissingDisplayExtent:
            return "missing_display_extent";
        case FrameUniformLiftRuntimeGateReason::DisplayExtentOutOfRange:
            return "display_extent_out_of_range";
    }
    return "unknown";
}

[[nodiscard]] inline std::optional<float> frameUniformLiftMaterialFloat(
    const ScenePass& pass,
    std::string_view key) {
    const auto read = [key](
        const WallpaperEngine::Data::Model::ShaderConstantMap& values)
        -> std::optional<float> {
        const auto found = values.find(std::string(key));
        if (found == values.end()) return std::nullopt;
        return floatFromSetting(found->second);
    };
    if (const auto value = read(pass.overrideConstants)) return value;
    return read(pass.constants);
}

[[nodiscard]] inline FrameUniformLiftRuntimeGateDecision
frameUniformLiftRuntimeGate(
    const ScenePass& pass,
    const std::map<std::string, int>& combos,
    uint32_t displayWidth,
    uint32_t displayHeight) {
    FrameUniformLiftRuntimeGateDecision result;
    result.displayWidth = displayWidth;
    result.displayHeight = displayHeight;
    const auto combo = combos.find(std::string(kFrameUniformLiftRuntimeCombo));
    result.candidateRequested =
        pass.shaderName == "effects/333" &&
        combo != combos.end() && combo->second == 1;
    if (!result.candidateRequested) return result;

    result.sphereCount = frameUniformLiftMaterialFloat(
        pass, kFrameUniformLiftSphereCountMaterial);
    if (!result.sphereCount) {
        result.reason = FrameUniformLiftRuntimeGateReason::MissingSphereCount;
        return result;
    }
    result.fusion = frameUniformLiftMaterialFloat(
        pass, kFrameUniformLiftFusionMaterial);
    if (!result.fusion) {
        result.reason = FrameUniformLiftRuntimeGateReason::MissingFusion;
        return result;
    }
    result.minBlobSize = frameUniformLiftMaterialFloat(
        pass, kFrameUniformLiftMinBlobSizeMaterial);
    if (!result.minBlobSize) {
        result.reason = FrameUniformLiftRuntimeGateReason::MissingMinBlobSize;
        return result;
    }
    result.animationSpeed = frameUniformLiftMaterialFloat(
        pass, kFrameUniformLiftAnimationSpeedMaterial);
    if (!result.animationSpeed) {
        result.reason = FrameUniformLiftRuntimeGateReason::MissingAnimationSpeed;
        return result;
    }
    result.liquidSize = frameUniformLiftMaterialFloat(
        pass, kFrameUniformLiftLiquidSizeMaterial);
    if (!result.liquidSize) {
        result.reason = FrameUniformLiftRuntimeGateReason::MissingLiquidSize;
        return result;
    }
    result.motionRange = frameUniformLiftMaterialFloat(
        pass, kFrameUniformLiftMotionRangeMaterial);
    if (!result.motionRange) {
        result.reason = FrameUniformLiftRuntimeGateReason::MissingMotionRange;
        return result;
    }

    if (!std::isfinite(*result.sphereCount) ||
        !std::isfinite(*result.fusion) ||
        !std::isfinite(*result.minBlobSize) ||
        !std::isfinite(*result.animationSpeed) ||
        !std::isfinite(*result.liquidSize) ||
        !std::isfinite(*result.motionRange)) {
        result.reason = FrameUniformLiftRuntimeGateReason::NonFinite;
        return result;
    }
    if (std::fabs(*result.sphereCount - 33.0f) > 1.0e-4f) {
        result.reason = FrameUniformLiftRuntimeGateReason::SphereCountMismatch;
        return result;
    }
    if (*result.fusion < 0.0f ||
        *result.fusion > kFrameUniformLiftMaximumQualifiedFusion) {
        result.reason = FrameUniformLiftRuntimeGateReason::FusionOutOfRange;
        return result;
    }
    if (*result.minBlobSize < kFrameUniformLiftMinimumQualifiedMinBlobSize ||
        *result.minBlobSize > kFrameUniformLiftMaximumQualifiedMinBlobSize) {
        result.reason = FrameUniformLiftRuntimeGateReason::MinBlobSizeOutOfRange;
        return result;
    }
    if (*result.animationSpeed <
            kFrameUniformLiftMinimumQualifiedAnimationSpeed ||
        *result.animationSpeed >
            kFrameUniformLiftMaximumQualifiedAnimationSpeed) {
        result.reason = FrameUniformLiftRuntimeGateReason::AnimationSpeedOutOfRange;
        return result;
    }
    if (*result.liquidSize < kFrameUniformLiftMinimumQualifiedLiquidSize ||
        *result.liquidSize > kFrameUniformLiftMaximumQualifiedLiquidSize) {
        result.reason = FrameUniformLiftRuntimeGateReason::LiquidSizeOutOfRange;
        return result;
    }
    if (*result.motionRange < kFrameUniformLiftMinimumQualifiedMotionRange ||
        *result.motionRange > kFrameUniformLiftMaximumQualifiedMotionRange) {
        result.reason = FrameUniformLiftRuntimeGateReason::MotionRangeOutOfRange;
        return result;
    }
    if (result.displayWidth == 0 || result.displayHeight == 0) {
        result.reason = FrameUniformLiftRuntimeGateReason::MissingDisplayExtent;
        return result;
    }
    if (result.displayWidth > kFrameUniformLiftMaximumQualifiedDisplayWidth ||
        result.displayHeight > kFrameUniformLiftMaximumQualifiedDisplayHeight) {
        result.reason = FrameUniformLiftRuntimeGateReason::DisplayExtentOutOfRange;
        return result;
    }

    result.candidateAllowed = true;
    result.reason = FrameUniformLiftRuntimeGateReason::Qualified;
    return result;
}

}  // namespace SceneRuntime::EffectOptimization
