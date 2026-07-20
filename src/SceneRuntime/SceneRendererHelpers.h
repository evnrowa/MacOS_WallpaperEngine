// SceneRendererHelpers.h — Pure/static helper functions extracted from SceneRenderer.mm.
// All functions are inline so this header can be included from multiple .mm TUs.
#pragma once

#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <simd/simd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <nlohmann/json.hpp>

#include "SceneRuntime/SceneRenderer.h"
#include "SceneRuntime/SceneAngleUnits.h"
#include "SceneRuntime/SceneEnv.h"
#include "SceneRuntime/SceneScriptAnimation.h"
#include "SceneRuntime/NowPlayingState.h"
#include "SceneRuntime/MetalTextureQuery.h"
#include "SceneRuntime/RenderDiagnosticsDump.h"
#include "SceneRuntime/RenderTargetNames.h"
#include "SceneRuntime/RuntimeEnvOptions.h"
#include "SceneRuntime/SamplerCombos.h"
#include "SceneRuntime/SceneMathUtils.h"
#include "SceneRuntime/SettingEvalHelpers.h"
#include "SceneRuntime/SceneRuntimeFlags.h"
#include "SceneRuntime/SceneSpaceUtils.h"
#include "SceneRuntime/ColorTransformUtils.h"
#include "SceneRuntime/ScissorViewportUtils.h"
#include "SceneRuntime/TextureBindingResolver.h"
#include "SceneRuntime/WEQuadGeometry.h"
#include "SceneRuntime/UniformWrite.h"
#include "SceneRuntime/ViewportPlacement.h"
#include "Metal/MetalRendererOptions.h"
#include "Metal/WEEffectPipelineCache.h"
#include "Metal/RenderTargetPool.h"
#include "Assets/TextureLoader.h"
#include "WallpaperEngine/Logging/Log.h"

namespace SceneRuntime {

inline ViewportScaleMode viewportScaleModeForOutput(Metal::OutputScalingMode mode) {
    switch (mode) {
        case Metal::OutputScalingMode::Stretch:
            return ViewportScaleMode::Stretch;
        case Metal::OutputScalingMode::Contain:
            return ViewportScaleMode::Contain;
        case Metal::OutputScalingMode::Cover:
            return ViewportScaleMode::Cover;
    }
    return ViewportScaleMode::Cover;
}

// MetalFX Spatial renders the scene framebuffer at the user-selected internal
// scale.  Keep every object-local effect surface in that same resolution
// domain: an authored WxH effect RT becomes W*scaleX by H*scaleY physically,
// while shaders continue to observe the authored dimensions.  This is a
// deliberately forceful policy (including masks, text, puppets, shapes,
// compose children, and explicit RT users); set SCENE_METALFX_OBJECT_RT_SCALE=0
// only for rollback/A-B diagnosis.
inline bool forceMetalFXEffectRtScale(const RenderResolutionContext& resolution) {
    static const bool kEnabled = envFlag("SCENE_METALFX_OBJECT_RT_SCALE", true);
    return kEnabled &&
           resolution.upscalingActive() &&
           resolution.upscalePath == UpscalePath::MetalFXSpatial;
}

inline PixelExtent forceScaledEffectExtent(const RenderResolutionContext& resolution,
                                           int logicalWidth,
                                           int logicalHeight) {
    const int safeWidth = std::max(1, logicalWidth);
    const int safeHeight = std::max(1, logicalHeight);
    if (!forceMetalFXEffectRtScale(resolution)) {
        return PixelExtent{safeWidth, safeHeight};
    }
    return PixelExtent{
        std::max(1, (int)std::lround((double)safeWidth *
                                    (double)resolution.internalScaleX())),
        std::max(1, (int)std::lround((double)safeHeight *
                                    (double)resolution.internalScaleY())),
    };
}

// Environment-flag parsing (cachedGetenv / envFlag / envInt / cacheDebugEnabled) and
// the TransparentString* cache helpers now live in RuntimeEnvOptions.h, included above.

inline const std::map<std::string, int>& colorBlendCombosForMode(int mode) {
    static thread_local std::unordered_map<int, std::map<std::string, int>> s_cache;
    auto it = s_cache.find(mode);
    if (it != s_cache.end()) return it->second;

    std::map<std::string, int> combos;
    combos["BLENDMODE"] = mode;
    combos["WE_COLORBLEND_STRAIGHTEN"] = 1;
    auto [insertedIt, _] = s_cache.emplace(mode, std::move(combos));
    return insertedIt->second;
}

// Named SCENE_* flag accessors (particleDebugEnabled, prewarmWEEnabled,
// sceneMaskFlipYDefaultOn, …) now live in SceneRuntimeFlags.h, included above.

// ─── String / name helpers ─────────────────────────────────────────────────

// isRuntimeTextureBinding + the media artwork / resolveTextureBinding cluster now
// live in TextureBindingResolver.h, included above.

inline Metal::ShaderKind mapShaderName(const std::string& shaderName) {
    if (shaderName == "commands/copy") return Metal::ShaderKind::Copy;
    if (shaderName == "effects/waterwaves") return Metal::ShaderKind::WaterWaves;
    if (shaderName == "effects/foliagesway") return Metal::ShaderKind::FoliageSway;
    // v0.1：未知 shader fallback
    return Metal::ShaderKind::ImageSample;
}

inline Metal::ShaderKind pickMaskShaderKind() {
    return Metal::ShaderKind::MaskAlpha;
}

// Math utilities (lerp1 / clamp01 / smoothstep01 / fadeValue, the xorshift32 PRNG +
// rand helpers, and the particleAlphaFade* curves) now live in SceneMathUtils.h,
// included above.

// Coordinate-space helpers (centeredToUV / screenToCentered / centeredToScreen /
// centeredToClip / sceneToUV / sceneSizeToPixels / visibleViewport*) now live in
// SceneSpaceUtils.h, included above.

// Quad geometry builders (makeWEQuadVertex / makeWEFullscreenVertices /
// makeWEPassSubrectVertices) now live in WEQuadGeometry.h, included above.

// Viewport / scissor geometry + color load-action policy (sameViewport, clampScissorRect,
// scissorFromUvRect/MaskBounds/ClipQuad, intersect/union, colorLoadActionForDraw,
// loadActionDontCare*) now live in ScissorViewportUtils.h, included above.

// textureHasAlpha / texResolution (generic Metal texture queries) now live in
// MetalTextureQuery.h, included above.

// (media artwork + texture binding cluster moved to TextureBindingResolver.h)

// Diagnostics dumping (scheduleTextureProbe + object-RT / motion-vector / coverage PNG
// dumps) now lives in RenderDiagnosticsDump.h, included above.

// Setting / JSON eval helpers (floatFromSetting / vecNFromSetting / boolFromSetting /
// evalObjectAlpha / evalAnimatedOrigin+Scale / writeMaskForAlphaWriting) now live in
// SettingEvalHelpers.h, included above.

// parseFlowmaskSlots / parseSamplerComboSlots now live in SamplerCombos.h, included above.

// Uniform-buffer write helpers (writeUniform / writeUniformDefaultValues /
// writeUniformVec4Array / writeUniformVec3ArrayStd140 / writeUniformArray) now live in
// UniformWrite.h, included above.

// Color / transform helpers (normalizeAuthoredColor, rotationMatrixXYZDegrees,
// rotatedUnitVector, coneCosineFromDegrees) now live in ColorTransformUtils.h, included above.

// ─── Cache singletons ──────────────────────────────────────────────────────

inline std::shared_ptr<Metal::WEEffectPipelineCache> sharedWEPipelineCacheForDevice(id<MTLDevice> device) {
    static std::mutex s_mutex;
    static std::unordered_map<void*, std::weak_ptr<Metal::WEEffectPipelineCache>> s_caches;

    if (!device) return nullptr;

    const void* key = (__bridge void*)device;
    std::lock_guard<std::mutex> lock(s_mutex);
    if (auto it = s_caches.find((void*)key); it != s_caches.end()) {
        if (auto shared = it->second.lock()) return shared;
    }

    auto created = std::make_shared<Metal::WEEffectPipelineCache>(device);
    s_caches[(void*)key] = created;
    return created;
}

inline std::vector<uint8_t>& prepareZeroedScratch(std::vector<uint8_t>& scratch, size_t size) {
    scratch.resize(size);
    std::memset(scratch.data(), 0, size);
    return scratch;
}

// ---------------------------------------------------------------------------
// objectTouchesRuntimeRTs — check if any pass in an object references an RT.
// ---------------------------------------------------------------------------
inline bool objectTouchesRuntimeRTs(const SceneObject& obj) {
    auto passTouchesRt = [](const ScenePass& pass) {
        if (pass.source.has_value() && isRtName(*pass.source)) return true;
        if (pass.target.has_value() && isRtName(*pass.target)) return true;
        for (const auto& tb : pass.textures) {
            if (isRtName(tb.name)) return true;
        }
        for (const auto& [_, name] : pass.binds) {
            if (isRtName(name)) return true;
        }
        return false;
    };
    for (const auto& pass : obj.materialPasses) {
        if (passTouchesRt(pass)) return true;
    }
    for (const auto& pass : obj.effectPasses) {
        if (!scenePassEffectVisible(pass)) continue;
        if (passTouchesRt(pass)) return true;
    }
    return false;
}

} // namespace SceneRuntime
