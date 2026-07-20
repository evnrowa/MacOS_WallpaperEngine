// SceneRendererWETextureBindings.mm — WE texture/sampler ownership extracted from SceneRendererDraw.mm.
#import "SceneRenderer.h"

#import <Foundation/Foundation.h>

#include "Assets/TextureLoader.h"
#include "Metal/RenderTargetPool.h"
#include "Metal/WEEffectPipelineCache.h"
#include "RuntimeEnvOptions.h"
#include "SamplerCombos.h"

#include "WallpaperEngine/Assets/AssetLocator.h"
#include "WallpaperEngine/Logging/Log.h"

#include <array>
#include <map>
#include <string>
#include <unordered_map>

namespace SceneRuntime {

// File-scope static cache for shader combo slot lookups.
static std::unordered_map<std::string, std::map<std::string, int>> s_drawComboSlotCache;

void clearDrawStaticCaches() {
    s_drawComboSlotCache.clear();
}

void SceneRenderer::prepareWETextureSamplerBindingsCtx(
    WallpaperEngine::Assets::AssetLocator& assets,
    const Metal::WEPipeline& pipeline,
    const std::string& shaderBase,
    const std::map<std::string, int>& pipelineCombos,
    const std::array<std::string, 16>* textureNames,
    float timeSeconds,
    std::array<id<MTLTexture>, 16>& texSlots,
    std::array<id<MTLSamplerState>, 16>& effectiveSamplers) {
    // Apply shader-provided sampler defaults for missing slots.
    static const bool debugDefaults = envFlag("SCENE_WE_DEFAULTS_DEBUG", false);
    using SamplerDefaultKind = Metal::WESamplerDefault::Kind;
    for (const auto& def : pipeline.parsedSamplerDefaults) {
        const int slot = static_cast<int>(def.slot);
        const bool wantsWhite = (def.kind == SamplerDefaultKind::White);
        const bool wantsBlack = (def.kind == SamplerDefaultKind::Black);
        const bool wantsTransparent = (def.kind == SamplerDefaultKind::Transparent);
        if (texSlots[slot] != nil) {
            if (wantsWhite && texSlots[slot] == m_textures.blackTexture()) {
                texSlots[slot] = nil;
            } else if (wantsTransparent && texSlots[slot] == m_textures.blackTexture()) {
                texSlots[slot] = nil;
            } else if (wantsBlack) {
                // Keep existing binding; black defaults shouldn't override provided textures.
                continue;
            } else {
                if (debugDefaults) {
                    sLog.out("[WE] defaults keep slot", slot, " shader=", shaderBase,
                             " def=", def.name, " norm=", def.normalizedName);
                }
                continue;
            }
        }
        id<MTLTexture> t = nil;
        if (wantsWhite) t = m_textures.whiteTexture();
        else if (wantsBlack) t = m_textures.blackTexture();
        else if (wantsTransparent) t = m_textures.transparentTexture();
        else if (def.kind == SamplerDefaultKind::RenderTarget) t = m_rts.getTexture(def.resolvedName);
        if (!t) {
            t = m_textures.loadTextureAtTime(def.name, assets, timeSeconds);
        }
        if (t) {
            texSlots[slot] = t;
            if (def.kind == SamplerDefaultKind::Texture) {
                if (auto clamp = m_textures.clampUVs(def.name)) {
                    effectiveSamplers[slot] = *clamp ? m_samplerClamp : m_samplerRepeat;
                }
            }
            if (debugDefaults) {
                sLog.out("[WE] defaults set slot", slot, " shader=", shaderBase,
                         " def=", def.name, " norm=", def.normalizedName,
                         " tex=", (__bridge void*)texSlots[slot]);
            }
        } else if (debugDefaults) {
            sLog.out("[WE] defaults failed slot", slot, " shader=", shaderBase,
                     " def=", def.name, " norm=", def.normalizedName);
        }
    }

    // If a shader explicitly enables MASK but no mask texture is bound,
    // apply a fallback texture on the sampler slot actually controlled by MASK.
    // Some effects (for example depthparallax) use MASK on g_Texture2 rather than
    // g_Texture1, so assuming slot1 corrupts other inputs.
    if (auto it = pipelineCombos.find("MASK"); it != pipelineCombos.end() && it->second != 0) {
        int maskSlot = 1;
        {
            auto cit = s_drawComboSlotCache.find(shaderBase);
            if (cit == s_drawComboSlotCache.end()) {
                try {
                    const std::string fsSrc = assets.fragmentShader(shaderBase);
                    cit = s_drawComboSlotCache.emplace(shaderBase, parseSamplerComboSlots(fsSrc)).first;
                } catch (...) {
                    cit = s_drawComboSlotCache.emplace(shaderBase, std::map<std::string, int>{}).first;
                }
            }
            if (cit->second.contains("MASK")) maskSlot = cit->second.at("MASK");
        }
        if (maskSlot >= 0 && maskSlot < 16) {
            const bool hasName = (textureNames && !(*textureNames)[maskSlot].empty());
            if (!hasName && (!texSlots[maskSlot] || texSlots[maskSlot] == m_textures.blackTexture())) {
                // Mask-driven motion effects should default to "no influence" when mask is missing,
                // otherwise the effect leaks to full-screen area.
                if (shaderBase == "effects/foliagesway" || shaderBase == "effects/waterwaves") {
                    texSlots[maskSlot] = m_textures.blackTexture();
                } else {
                    texSlots[maskSlot] = m_textures.whiteTexture();
                }
            }
        }
    }

    // Final safety defaults.
    for (int i = 0; i < 16; ++i) {
        if (!texSlots[i]) texSlots[i] = m_textures.blackTexture();
    }
}

void SceneRenderer::bindWETextureSamplerBindingsCtx(
    id<MTLRenderCommandEncoder> enc,
    const Metal::WEPipeline& pipeline,
    const std::array<id<MTLTexture>, 16>& texSlots,
    const std::array<id<MTLSamplerState>, 16>& effectiveSamplers,
    bool hasMotionOutput,
    id<MTLTexture> previousMotionTexture,
    EncoderBindings* bindings) {
    auto bindTexture = [&](uint8_t index, id<MTLTexture> tex) {
        m_rts.noteTextureRead(tex, "we.sample");
        if (bindings && index < EncoderBindings::kMaxFragmentTextures) {
            if (bindings->fsTextures[index] == tex) return;
            bindings->fsTextures[index] = tex;
        }
        [enc setFragmentTexture:tex atIndex:index];
    };

    auto bindSampler = [&](uint8_t index, id<MTLSamplerState> sampler) {
        if (bindings && index < EncoderBindings::kMaxFragmentTextures) {
            if (bindings->fsSamplers[index] == sampler) return;
            bindings->fsSamplers[index] = sampler;
        }
        [enc setFragmentSamplerState:sampler atIndex:index];
    };

    // Bind textures + samplers (only those actually used by the shader)
    if (!pipeline.fsTextureBindings.empty()) {
        bool hasSlot0 = false;
        for (const uint8_t b : pipeline.fsTextureBindings) {
            if (b == 0) hasSlot0 = true;
            const bool isPreviousMotionBinding =
                hasMotionOutput &&
                pipeline.previousMotionTextureBinding >= 0 &&
                b == static_cast<uint8_t>(pipeline.previousMotionTextureBinding);
            if (isPreviousMotionBinding) {
                bindTexture(b, previousMotionTexture ? previousMotionTexture : m_textures.blackTexture());
                bindSampler(b, m_samplerClamp);
                continue;
            }
            if (b < texSlots.size()) {
                bindTexture(b, texSlots[b]);
                bindSampler(b, effectiveSamplers[b] ? effectiveSamplers[b] : m_samplerClamp);
            } else {
                bindTexture(b, m_textures.blackTexture());
                bindSampler(b, m_samplerClamp);
            }
        }
        // Safety: if reflection missed g_Texture0, still bind slot0 so sampling won't read nil.
        if (!hasSlot0) {
            bindTexture(0, texSlots[0]);
            bindSampler(0, effectiveSamplers[0] ? effectiveSamplers[0] : m_samplerClamp);
        }
    } else {
        // Fallback: bind slot0 only if reflection missed bindings.
        bindTexture(0, texSlots[0]);
        bindSampler(0, effectiveSamplers[0] ? effectiveSamplers[0] : m_samplerClamp);
    }
}

} // namespace SceneRuntime
