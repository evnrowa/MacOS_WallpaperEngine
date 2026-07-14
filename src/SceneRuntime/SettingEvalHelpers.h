#pragma once

// Render-side eval helpers over authored settings + object animation: object alpha (incl.
// keyframe + script-event tracks), animated origin/scale, and the Metal color-write mask for a
// pass alpha-writing mode. The pure UserSetting -> optional<T> accessors live in the Metal-free
// UserSettingAccessors.h (included below) so .cpp TUs can share them.

#include <optional>

#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>

#include <glm/glm.hpp>

#include "SceneRuntime/UserSettingAccessors.h"   // floatFromSetting / vecNFromSetting / boolFromSetting
#include "SceneRuntime/SceneRenderer.h"         // SceneObject, ScenePass
#include "SceneRuntime/SceneAnimation.h"        // sampleKeyframeTrack1D / ...AtFrame
#include "SceneRuntime/SceneScriptAnimation.h"  // resolveScriptAnimationFrame, ScriptAnimationEventState

namespace SceneRuntime {

inline float evalObjectAlpha(const SceneObject& obj,
                             float timeSeconds,
                             const ScriptAnimationEventState* scriptAnimationEvents = nullptr) {
    const float baseAlpha = floatFromSetting(obj.alpha).value_or(1.0f);
    if (!obj.alphaAnimation.has_value()) return baseAlpha;
    // WE 的 value 是动画轨道默认/种子值；实际渲染 alpha = 轨道采样值（忽略 baseAlpha）。
    if (obj.alphaAnimationFrameOverride) {
        return sampleKeyframeTrackAtFrame(*obj.alphaAnimation, *obj.alphaAnimationFrameOverride);
    }
    if (scriptAnimationEvents) {
        if (const auto frame = resolveScriptAnimationFrame(*obj.alphaAnimation, *scriptAnimationEvents)) {
            return sampleKeyframeTrackAtFrame(*obj.alphaAnimation, *frame);
        }
    }
    return sampleKeyframeTrack1D(*obj.alphaAnimation, timeSeconds);
}

inline float evalObjectBrightness(const SceneObject& obj) {
    const float brightness = floatFromSetting(obj.brightness).value_or(1.0f);
    return std::isfinite(brightness) ? std::max(0.0f, brightness) : 1.0f;
}

inline glm::vec4 evalObjectColor4(const SceneObject& obj) {
    glm::vec4 color = vec4FromSetting(obj.color).value_or(glm::vec4(1.0f));
    if (obj.textLayer) {
        const float maxRgb = std::max(color.r, std::max(color.g, color.b));
        if (maxRgb > 0.0f && maxRgb <= (1.0f / 255.0f + 0.0001f)) {
            color.r = std::clamp(color.r * 255.0f, 0.0f, 1.0f);
            color.g = std::clamp(color.g * 255.0f, 0.0f, 1.0f);
            color.b = std::clamp(color.b * 255.0f, 0.0f, 1.0f);
        }
    }
    const float brightness = evalObjectBrightness(obj);
    color.r *= brightness;
    color.g *= brightness;
    color.b *= brightness;
    return color;
}

// origin 关键帧动画在给定秒时刻的有效位置：每个有关键帧的轴用采样值（relative 时叠加到
// base），无关键帧的轴保持 base。over_seas 火车靠此从屏外滚入可见区。
inline glm::vec3 evalAnimatedOrigin(const SceneObject::OriginKeyframeAnimation& a, float timeSeconds) {
    glm::vec3 r = a.base;
    if (!a.x.keys.empty()) { const float s = sampleKeyframeTrack1D(a.x, timeSeconds); r.x = a.relative ? a.base.x + s : s; }
    if (!a.y.keys.empty()) { const float s = sampleKeyframeTrack1D(a.y, timeSeconds); r.y = a.relative ? a.base.y + s : s; }
    if (!a.z.keys.empty()) { const float s = sampleKeyframeTrack1D(a.z, timeSeconds); r.z = a.relative ? a.base.z + s : s; }
    return r;
}

inline glm::vec3 evalAnimatedScale(const SceneObject::ScaleKeyframeAnimation& a, float timeSeconds) {
    glm::vec3 r = a.base;
    if (!a.x.keys.empty()) { const float s = sampleKeyframeTrack1D(a.x, timeSeconds); r.x = a.relative ? a.base.x + s : s; }
    if (!a.y.keys.empty()) { const float s = sampleKeyframeTrack1D(a.y, timeSeconds); r.y = a.relative ? a.base.y + s : s; }
    if (!a.z.keys.empty()) { const float s = sampleKeyframeTrack1D(a.z, timeSeconds); r.z = a.relative ? a.base.z + s : s; }
    return r;
}

// vec2FromSetting / vec3FromSetting / vec4FromSetting / boolFromSetting (and floatFromSetting)
// now live in UserSettingAccessors.h, included above.

inline std::optional<MTLColorWriteMask> writeMaskForAlphaWriting(ScenePass::AlphaWritingMode mode) {
    switch (mode) {
        case ScenePass::AlphaWritingMode::Enabled:
            return (MTLColorWriteMask)(MTLColorWriteMaskRed | MTLColorWriteMaskGreen | MTLColorWriteMaskBlue | MTLColorWriteMaskAlpha);
        case ScenePass::AlphaWritingMode::Disabled:
            return (MTLColorWriteMask)(MTLColorWriteMaskRed | MTLColorWriteMaskGreen | MTLColorWriteMaskBlue);
        case ScenePass::AlphaWritingMode::Default:
        default:
            return std::nullopt;
    }
}

}  // namespace SceneRuntime
