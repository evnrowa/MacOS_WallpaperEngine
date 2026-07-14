#pragma once

// Leaf utilities for text-layer rasterization, pulled out of SceneRendererImageObject.mm as the
// first (headless-safe) slice of the TextLayerRenderer collaborator: a std::string -> CFString
// bridge, the WE system-font alias map, the horizontal-alignment string -> CTTextAlignment mapping,
// and the raster / effect-guard padding math. All pure (no SceneRenderer member state, no font /
// measure caches, no media). Obj-C++ (CoreText/CoreGraphics/CoreFoundation) -> .mm-only header.
// The font caches (createTextLayerFont / cachedTextLayerCgFont), measure machinery, and the texture
// builder remain in the .mm for a later slice; they call back into these via this include.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <string>

#import <CoreText/CoreText.h>

#include "SceneObject.h"
#include "SceneTextGeometry.h"  // lowerAsciiCopy

namespace SceneRuntime {

inline CFStringRef cfStringFromStd(const std::string& value) {
    return CFStringCreateWithBytes(kCFAllocatorDefault,
                                   reinterpret_cast<const UInt8*>(value.data()),
                                   value.size(),
                                   kCFStringEncodingUTF8,
                                   false);
}

inline const char* weSystemFontAliasName(const std::string& fontName) {
    const std::string key = lowerAsciiCopy(fontName);
    if (key == "systemfont_arial") return "Arial";
    if (key == "systemfont_comicsans") return "Comic Sans MS";
    return nullptr;
}

inline CTTextAlignment textAlignmentFromString(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return (char)std::tolower(c);
    });
    if (value == "center") return kCTTextAlignmentCenter;
    if (value == "right") return kCTTextAlignmentRight;
    return kCTTextAlignmentLeft;
}

inline CGFloat textLayerRasterPadding(const SceneObject& obj) {
    if (obj.textOpaqueBackground || obj.textLimitWidth || obj.textBlockAlign) {
        return std::max<CGFloat>(0.0, obj.textPadding);
    }
    return std::max<CGFloat>(2.0, std::ceil(std::max<CGFloat>(1.0, obj.textPointSize) * 0.02));
}

inline CGFloat textLayerEffectPaddingX(const SceneObject& obj, float supersampleScale) {
    if (!obj.textLayer || obj.effectPasses.empty()) return 0.0;

    const char* configured = std::getenv("SCENE_TEXT_EFFECT_GUARD_PAD");
    if (configured && configured[0]) {
        char* end = nullptr;
        const float parsed = std::strtof(configured, &end);
        if (end != configured && *end == '\0' && std::isfinite(parsed)) {
            if (parsed <= 0.0f) return 0.0;
            if (parsed > 1.0f) {
                return std::clamp<CGFloat>((CGFloat)parsed * std::max(1.0f, supersampleScale), 0.0, 512.0);
            }
        }
    }

    const CGFloat authoredPad = std::max<CGFloat>(0.0, obj.textPadding);
    const CGFloat desiredPad = std::max<CGFloat>(
        16.0,
        std::ceil(std::max<CGFloat>(1.0, obj.textPointSize) * 0.25));
    const CGFloat extraPad = std::max<CGFloat>(0.0, desiredPad - authoredPad);
    return std::clamp<CGFloat>(extraPad * std::max(1.0f, supersampleScale), 0.0, 512.0);
}

}  // namespace SceneRuntime
