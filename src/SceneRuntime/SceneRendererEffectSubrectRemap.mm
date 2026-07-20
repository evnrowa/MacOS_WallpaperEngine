// SceneRendererEffectSubrectRemap.mm - effect subrect remapping extracted from SceneRendererImageObject.mm.
#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#import <Foundation/Foundation.h>
#import <CoreText/CoreText.h>

#include "Metal/RenderTargetPool.h"
#include "Metal/MetalPipelineCache.h"
#include "Metal/MetalRenderer.h"
#include "Metal/SignpostScope.h"
#include "Metal/WEEffectPipelineCache.h"
#include "Assets/TextureLoader.h"
#include "EvaluatedScene.h"
#include "TransformResolver.h"
#include "PuppetAnimationController.h"
#include "ViewportPlacement.h"
#include "PuppetPipeline.h"
#include "PuppetRenderPlan.h"

#include "WallpaperEngine/Logging/Log.h"
#include "WallpaperEngine/Data/Assets/Texture.h"

#include <unordered_set>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <vector>
#include <unordered_map>
#include <nlohmann/json.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "SceneFakeClock.h"
#include "DeferredFinalRoiMath.h"
#include "HashCombine.h"
#include "TextPropAccessors.h"
#include "TextLayerRasterScale.h"
#include "TextLayerRasterUtils.h"
#include "TextLayerRenderer.h"
#include "ImageObjectPassReaders.h"
#include "ImageObjectEffectPredicates.h"
#include "ImageObjectDeferredFinalGeom.h"
#include "ShaderMotionTextures.h"
#include "PuppetSkinDeltaStats.h"
#include "SceneBillboardProjection.h"
#include "SceneQuadAlignment.h"
#include "SceneRendererHelpers.h"
#include "SceneTextGeometry.h"
#include "SceneCompositeColorPolicy.h"
#include "SceneShaderPassPredicates.h"
#include "SceneShaderMetadata.h"
#include "SceneRendererEffectProfile.h"
#include "EffectInputJndProbe.h"
#include "Script/WEScriptRuntime.h"

namespace SceneRuntime {

// AutoSway subrect-canvas remaps for a single effect pass. Hoisted verbatim from
// the renderImageObjectImpl [&] lambdas (captured geometry → explicit params).
std::optional<vector_float2> SceneRenderer::autoSwayPositionScaleForPassCtx(
    const ScenePass& pass, bool usesSubrectCanvas,
    const glm::vec2& croppedSize, const glm::vec2& effectCanvasSize) {
    if (!isAutoSwayShaderName(pass.shaderName) ||
        !usesSubrectCanvas ||
        croppedSize.x <= 0.0f || croppedSize.y <= 0.0f ||
        effectCanvasSize.x <= 0.0f || effectCanvasSize.y <= 0.0f) {
        return std::nullopt;
    }
    return vector_float2{
        croppedSize.x / effectCanvasSize.x,
        croppedSize.y / effectCanvasSize.y
    };
}
std::optional<vector_float2> SceneRenderer::autoSwayPositionOffsetForPassCtx(
    const ScenePass& pass, bool usesSubrectCanvas, const glm::vec2& effectCanvasSize,
    const glm::vec2& visibleOffsetInLogical, const glm::vec2& effectGuardPadPx) {
    if (!isAutoSwayShaderName(pass.shaderName) ||
        !usesSubrectCanvas ||
        effectCanvasSize.x <= 0.0f || effectCanvasSize.y <= 0.0f) {
        return std::nullopt;
    }
    const glm::vec2 visibleOffset = visibleOffsetInLogical + effectGuardPadPx;
    return vector_float2{
        visibleOffset.x / effectCanvasSize.x,
        visibleOffset.y / effectCanvasSize.y
    };
}
float SceneRenderer::autoSwayScalarScaleForPassCtx(
    const ScenePass& pass, bool usesSubrectCanvas,
    const glm::vec2& croppedSize, const glm::vec2& effectCanvasSize) {
    if (!isAutoSwayShaderName(pass.shaderName) ||
        !usesSubrectCanvas ||
        croppedSize.y <= 0.0f ||
        effectCanvasSize.y <= 0.0f) {
        return 1.0f;
    }
    return std::clamp(croppedSize.y / effectCanvasSize.y, 0.05f, 1.0f);
}
// AutoSway remap debug logger (env-gated; behavior-neutral). Hoisted from the
// renderImageObjectImpl [&] lambda; the 3 autoSway wrapper calls become direct
// *Ctx calls (the wrappers just forwarded to these).
void SceneRenderer::logAutoSwayRemapForPassCtx(
    const ScenePass& pass, const SceneObject& obj, bool usesSubrectCanvas,
    const glm::vec2& croppedSize, const glm::vec2& effectCanvasSize,
    const glm::vec2& visibleOffsetInLogical, const glm::vec2& effectGuardPadPx) {
    static const bool kAutoSwayRemapDebug =
        envFlag("SCENE_AUTOSWAY_REMAP_DEBUG", false);
    static const bool kTextureSpaceStrengthDebug =
        envFlag("SCENE_TEXTURE_SPACE_STRENGTH_DEBUG", false);
    if (!kAutoSwayRemapDebug && !kTextureSpaceStrengthDebug) {
        return;
    }
    const auto posScale = autoSwayPositionScaleForPassCtx(pass, usesSubrectCanvas, croppedSize, effectCanvasSize);
    const auto posOffset = autoSwayPositionOffsetForPassCtx(pass, usesSubrectCanvas, effectCanvasSize,
                                                            visibleOffsetInLogical, effectGuardPadPx);
    if (!posScale.has_value() || !posOffset.has_value()) return;

    static std::unordered_set<std::string> s_loggedAutoSwayRemap;
    const std::string logKey =
        std::to_string(obj.id) + ":" + std::to_string(pass.effectInstanceId.value_or(-1)) +
        ":" + pass.shaderName;
    if (s_loggedAutoSwayRemap.insert(logKey).second) {
        sLog.out("[AutoSwayRemap] obj=", obj.id,
                 " name=", obj.name,
                 " shader=", pass.shaderName,
                 " cropped=", croppedSize.x, "x", croppedSize.y,
                 " effectCanvas=", effectCanvasSize.x, "x", effectCanvasSize.y,
                 " visibleOffset=", (visibleOffsetInLogical + effectGuardPadPx).x,
                 ",", (visibleOffsetInLogical + effectGuardPadPx).y,
                 " positionScale=", posScale->x, ",", posScale->y,
                 " positionOffset=", posOffset->x, ",", posOffset->y,
                 " scalarScale=", autoSwayScalarScaleForPassCtx(pass, usesSubrectCanvas, croppedSize, effectCanvasSize));
    }
}

float SceneRenderer::textureSpaceStrengthScaleForPassCtx(
    const ScenePass& pass, const SceneObject& obj, bool usesSubrectCanvas,
    const glm::vec2& croppedSize, const glm::vec2& effectCanvasSize) {
        const bool isWaterwaves = pass.shaderName == "effects/waterwaves";
        const bool isShake = pass.shaderName == "effects/shake";
        if ((!isWaterwaves && !isShake) ||
            !usesSubrectCanvas ||
            croppedSize.x <= 0.0f || croppedSize.y <= 0.0f ||
            effectCanvasSize.x <= 0.0f || effectCanvasSize.y <= 0.0f) {
            return 1.0f;
        }

        float direction = 0.0f;
        float currentPixels = 0.0f;
        float authoredPixels = 0.0f;
        if (isWaterwaves) {
            direction = readPassFloatConstant(pass, "direction", 0.0f);
            const float offsetX = std::cos(direction);
            const float offsetY = std::sin(direction);
            currentPixels = std::hypot(offsetX * effectCanvasSize.x,
                                       offsetY * effectCanvasSize.y);
            authoredPixels = std::hypot(offsetX * croppedSize.x,
                                        offsetY * croppedSize.y);
        } else {
            currentPixels = std::hypot(effectCanvasSize.x, effectCanvasSize.y);
            authoredPixels = std::hypot(croppedSize.x, croppedSize.y);
        }
        if (currentPixels <= 0.001f ||
            authoredPixels <= 0.001f ||
            authoredPixels >= currentPixels - 0.25f) {
            return 1.0f;
        }

        const float strengthScale = std::clamp(std::sqrt(authoredPixels / currentPixels), 0.05f, 1.0f);
        static std::unordered_set<std::string> s_loggedTextureSpaceStrengthScale;
        static const bool kTextureSpaceStrengthDebug =
            envFlag("SCENE_TEXTURE_SPACE_STRENGTH_DEBUG", false);
        static const bool kWaterwavesStrengthDebug =
            envFlag("SCENE_WATERWAVES_STRENGTH_DEBUG", false);
        static const bool kShakeStrengthDebug =
            envFlag("SCENE_SHAKE_STRENGTH_DEBUG", false);
        const bool debugStrengthScale =
            kTextureSpaceStrengthDebug ||
            (isWaterwaves && kWaterwavesStrengthDebug) ||
            (isShake && kShakeStrengthDebug);
        if (debugStrengthScale) {
            const std::string logKey =
                std::to_string(obj.id) + ":" + std::to_string(pass.effectInstanceId.value_or(-1)) +
                ":" + pass.shaderName + ":" + std::to_string(direction);
            if (s_loggedTextureSpaceStrengthScale.insert(logKey).second) {
                if (isWaterwaves) {
                    sLog.out("[TextureSpaceStrengthScale] obj=", obj.id,
                             " name=", obj.name,
                             " shader=", pass.shaderName,
                             " cropped=", croppedSize.x, "x", croppedSize.y,
                             " effectCanvas=", effectCanvasSize.x, "x", effectCanvasSize.y,
                             " authoredPixels=", authoredPixels,
                             " currentPixels=", currentPixels,
                             " direction=", direction,
                             " scale=", strengthScale);
                } else {
                    sLog.out("[TextureSpaceStrengthScale] obj=", obj.id,
                             " name=", obj.name,
                             " shader=", pass.shaderName,
                             " cropped=", croppedSize.x, "x", croppedSize.y,
                             " effectCanvas=", effectCanvasSize.x, "x", effectCanvasSize.y,
                             " authoredPixels=", authoredPixels,
                             " currentPixels=", currentPixels,
                             " scale=", strengthScale);
                }
            }
        }
        return strengthScale;
}

} // namespace SceneRuntime
