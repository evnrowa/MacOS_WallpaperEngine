// SceneRendererImageAlphaPolicy.mm - image-pass alpha write and opacity policy extracted from SceneRendererImageObject.mm.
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

std::optional<MTLColorWriteMask> SceneRenderer::effectiveWriteMaskCtx(
    RenderFrameContext& ctx, const ScenePass& pass) {
    if (ctx.activeComposeLayer.has_value() &&
        ctx.activeComposeLayer->ownerLocalRt &&
        pass.alphaWriting == ScenePass::AlphaWritingMode::Disabled) {
        return (MTLColorWriteMask)(MTLColorWriteMaskRed |
                                   MTLColorWriteMaskGreen |
                                   MTLColorWriteMaskBlue |
                                   MTLColorWriteMaskAlpha);
    }
    return writeMaskForAlphaWriting(pass.alphaWriting);
}

void SceneRenderer::applyForceOpaqueAlphaComboCtx(
    const ScenePass& pass,
    const std::array<std::string, 16>& names,
    std::map<std::string, int>& combos,
    float alphaForOpaque) {
    if (combos.contains("FORCE_OPAQUE_ALPHA")) return;
    if (pass.shaderName != "genericimage2" &&
        pass.shaderName != "genericimage3" &&
        pass.shaderName != "genericimage4") {
        return;
    }
    if (alphaForOpaque < 0.999f) return;
    if (names[0].empty() || isRuntimeTextureBinding(m_rts, names[0])) return;
    if (auto hasAlpha = m_textures.hasAlpha(names[0]); hasAlpha.has_value() && !*hasAlpha) {
        combos["FORCE_OPAQUE_ALPHA"] = 1;
    }
}

} // namespace SceneRuntime
