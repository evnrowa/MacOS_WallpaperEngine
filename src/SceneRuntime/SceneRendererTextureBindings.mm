#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#include "Assets/TextureLoader.h"
#include "Metal/RenderTargetPool.h"

#include <array>
#include <cstdint>
#include <string>

namespace SceneRuntime {

static uint64_t samplerSlotNamesHash(const std::array<std::string, 16>& names) {
    uint64_t h = 1469598103934665603ULL;
    for (const std::string& name : names) {
        h ^= (uint64_t)name.size();
        h *= 1099511628211ULL;
        for (unsigned char c : name) {
            h ^= (uint64_t)c;
            h *= 1099511628211ULL;
        }
        h ^= 0xffU;
        h *= 1099511628211ULL;
    }
    return h;
}

std::array<id<MTLSamplerState>, 16> SceneRenderer::buildSamplerSlotsCtx(
    const std::array<std::string, 16>& names) {
    bool allEmpty = true;
    for (const std::string& name : names) {
        if (!name.empty()) {
            allEmpty = false;
            break;
        }
    }
    if (allEmpty) {
        std::array<id<MTLSamplerState>, 16> samplers;
        samplers.fill(m_samplerClamp);
        return samplers;
    }

    const uint64_t hash = samplerSlotNamesHash(names);
    if (auto it = m_samplerSlotCache.find(hash);
        it != m_samplerSlotCache.end() && it->second.names == names) {
        return it->second.samplers;
    }

    std::array<id<MTLSamplerState>, 16> samplers;
    for (int i = 0; i < 16; ++i) {
        const bool textRt =
            names[i].rfind("_text_", 0) == 0 ||
            names[i].rfind("_rt_textEffect", 0) == 0 ||
            names[i].rfind("_rt_localText", 0) == 0;
        if (textRt) {
            samplers[i] = m_samplerText ? m_samplerText : m_samplerClamp;
            continue;
        }
        bool clamp = true;
        if (!names[i].empty()) {
            if (auto c = m_textures.clampUVs(names[i])) clamp = *c;
        }
        samplers[i] = clamp ? m_samplerClamp : m_samplerRepeat;
    }

    static constexpr size_t kMaxSamplerSlotCacheEntries = 2048;
    if (m_samplerSlotCache.size() >= kMaxSamplerSlotCacheEntries) {
        m_samplerSlotCache.clear();
    }
    m_samplerSlotCache.insert_or_assign(hash, SamplerSlotCacheEntry{hash, names, samplers});
    return samplers;
}

id<MTLTexture> SceneRenderer::sampleableSceneTextureCtx(
    RenderFrameContext& ctx,
    id<MTLTexture> texture,
    const std::string& textureName) {
    if (!texture) return nil;
    if (texture.sampleCount <= 1) return texture;

    if (texture == ctx.fullPrimary || textureName == "_rt_FullFrameBuffer") {
        return m_rts.getResolveTexture("_rt_FullFrameBuffer");
    }
    if (texture == ctx.fullSecondary || textureName == "_rt_FullFrameBuffer_Copy") {
        return m_rts.getResolveTexture("_rt_FullFrameBuffer_Copy");
    }
    return nil;
}

} // namespace SceneRuntime
