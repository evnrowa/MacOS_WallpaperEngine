#pragma once

// Per-text-layer glyph raster scale: the font-unit scale (CoreText pixels per em, IDA-derived)
// plus an optional legacy parent-scale compensation path. Pulled out of
// SceneRendererImageObject.mm.

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "EvaluatedScene.h"

namespace SceneRuntime {

inline float textLayerRasterScale(const EvaluatedLayerNode* evalNode) {
    static const float fontUnitScale = []() {
        const char* value = std::getenv("SCENE_TEXT_RASTER_UNIT_SCALE");
        if (value && value[0]) {
            char* end = nullptr;
            const float parsed = std::strtof(value, &end);
            if (end != value && std::isfinite(parsed) && parsed > 0.0f) {
                return std::clamp(parsed, 0.125f, 16.0f);
            }
        }
        // IDA-derived from the Wallpaper Engine Windows binary:
        //   sub_14017B3E0 calls FT_Request_Size (sub_140289A40) with
        //     (char_width=0, char_height=a5*64, h_dpi=300, v_dpi=300)
        //   where a5 is the text layer's effective pixel size computed at
        //   sub_14017D860:0x14017d950..0x14017d986 as:
        //     a5 = clamp(pointsize × (scaleByViewport ? viewportH/768 : 1),
        //                1.0, 256.0)
        //   The FT_SIZE_REQUEST_TYPE_NOMINAL request sets each glyph's em
        //   square to (a5 × 300 / 72) ≈ a5 × 4.166… pixels in the atlas.
        //   Layout positions (text bbox at layout_cache + 80) are accumulated
        //   from FT 26.6 advances divided by 64, i.e. in those same atlas
        //   pixels — no later /4.167 scale-down anywhere in sub_14017D860,
        //   so the on-screen text size for orthoSize == viewport is exactly
        //   `pointsize × 4.167` pixels per em.
        //
        //   For user text the "scaleByViewport" flag (layout cache byte at
        //   +16) is hardcoded to 0 in sub_14020BC90 (v58 = 0), so the
        //   viewport ratio is *not* applied. (The flag is only set to 1 for
        //   internal compiler-backdrop text at sub_14015D800.)
        //
        // The previous 1.5× default under-sized text by ~2.78×.  CoreText's
        // user unit equals one pixel at default DPI, so passing
        // `pointSize × 300/72` to CTFontCreateWithName matches WE's atlas
        // pixel size for the same JSON pointsize.
        return 300.0f / 72.0f;
    }();

    static const bool legacyCompensationEnabled = []() {
        const char* value = std::getenv("SCENE_TEXT_PARENT_SCALE_COMPENSATION");
        return value && value[0] == '1' && value[1] == '\0';
    }();

    if (!legacyCompensationEnabled || !evalNode) return fontUnitScale;

    auto parentAxisScale = [](float worldScale, float localScale) {
        const float localAbs = std::abs(localScale);
        if (localAbs < 0.0001f) return 1.0f;
        return std::abs(worldScale) / localAbs;
    };

    const float parentX = parentAxisScale(evalNode->transform.worldScale.x, evalNode->local.scale.x);
    const float parentY = parentAxisScale(evalNode->transform.worldScale.y, evalNode->local.scale.y);
    if (!std::isfinite(parentX) || !std::isfinite(parentY) || parentX <= 0.0001f || parentY <= 0.0001f) {
        return 1.0f;
    }

    // Diagnostic compatibility path for the previous Metal behavior, which
    // folded parent/group scale back into the glyph raster size.
    const float parentUniform = std::sqrt(parentX * parentY);
    return std::clamp(1.0f / parentUniform, 0.125f, 16.0f);
}

}  // namespace SceneRuntime
