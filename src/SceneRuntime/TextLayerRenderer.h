#pragma once

// TextLayerRenderer: CoreText-backed rasterization of WE text-layer objects into Metal textures,
// plus measurement (with caching) of the required texture size. This collaborator owns the font
// (CGFont/CTFont) and measure caches, which are private to its .mm. Extracted from
// SceneRendererImageObject.mm.
//
// Boundary: text-CONTENT resolution (clock / media / script — resolveTextLayerContent etc.) stays in
// the renderer and is NOT part of this collaborator. These entry points take already-resolved text
// as input, so they are pure rasterization/measurement (headless-validatable; no media).

#include <string>

#import <CoreGraphics/CoreGraphics.h>
#import <Metal/Metal.h>

namespace WallpaperEngine::Assets { class AssetLocator; }

namespace SceneRuntime {

struct SceneObject;

struct TextLayerTextureSize {
    int width = 1;
    int height = 1;
};

// Measure the texture size needed to rasterize `content` for `obj`, cached on the text attributes
// (font / alignment / point size / padding / wrap settings).
TextLayerTextureSize measureTextLayerTextureSizeCached(WallpaperEngine::Assets::AssetLocator& assets,
                                                       const SceneObject& obj,
                                                       const std::string& content,
                                                       CGFloat effectPaddingX);

// Rasterize `content` for `obj` into a width x height premultiplied BGRA8 Metal texture.
id<MTLTexture> createTextLayerTexture(id<MTLDevice> device,
                                      WallpaperEngine::Assets::AssetLocator& assets,
                                      const SceneObject& obj,
                                      const std::string& content,
                                      int width,
                                      int height,
                                      CGFloat effectPaddingX);

// Release (CFRelease/CGFontRelease) and clear the font + measure caches owned by this module.
void clearTextLayerCaches();

}  // namespace SceneRuntime
