// SceneRendererDraw.mm — Draw/pipeline helper methods extracted from SceneRenderer.mm.
#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#import <Foundation/Foundation.h>

#include "Metal/RenderTargetPool.h"
#include "Metal/MetalPipelineCache.h"
#include "Metal/WEEffectPipelineCache.h"
#include "Metal/PremulAlphaMode.h"
#include "Metal/WEEffectAlphaDomainPolicy.h"
#include "Assets/TextureLoader.h"

#include "WallpaperEngine/Logging/Log.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <unordered_set>
#include <nlohmann/json.hpp>

#include "SceneRendererHelpers.h"
#include "SceneRendererEffectProfile.h"
#include "SceneClockUniforms.h"
#include "ScenePassDepthPolicy.h"

namespace SceneRuntime {

// File-scope static cache for shader combo slot lookups.
static std::unordered_map<std::string, std::map<std::string, int>> s_drawComboSlotCache;

static bool drawShaderNameHasSuffix(const std::string& shaderName, const char* suffix) {
    const size_t suffixLen = std::strlen(suffix);
    return shaderName.size() >= suffixLen &&
           shaderName.compare(shaderName.size() - suffixLen, suffixLen, suffix) == 0;
}

static bool drawIsAutoSwayShaderName(const std::string& shaderName) {
    return shaderName == "workshop/3235948233/effects/auto_sway" ||
           drawShaderNameHasSuffix(shaderName, "/effects/auto_sway");
}

static bool drawHasPrefixAndDigits(const std::string& value, const char* prefix) {
    const size_t prefixLen = std::strlen(prefix);
    if (value.size() <= prefixLen || value.compare(0, prefixLen, prefix) != 0) return false;
    for (size_t i = prefixLen; i < value.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(value[i]))) return false;
    }
    return true;
}

static bool drawTraceFilterMatches(const char* filter, const std::string& value) {
    return !filter || !filter[0] || value.find(filter) != std::string::npos;
}

static bool drawComboEnabled(const std::map<std::string, int>& combos, const char* name) {
    const auto it = combos.find(name);
    return it != combos.end() && it->second > 0;
}

static float drawEnvFloatClamped(const char* name, float defaultValue, float minValue, float maxValue) {
    const char* raw = std::getenv(name);
    if (!raw || !raw[0]) return defaultValue;

    char* end = nullptr;
    const float value = std::strtof(raw, &end);
    if (end == raw || !std::isfinite(value)) return defaultValue;
    return std::clamp(value, minValue, maxValue);
}

static std::string drawSettingValueString(const WallpaperEngine::Data::Model::UserSettingUniquePtr& setting) {
    if (!setting || !setting->value) return "(null)";

    using DynamicValue = WallpaperEngine::Data::Model::DynamicValue;
    std::ostringstream out;
    const auto type = setting->value->getType();
    switch (type) {
        case DynamicValue::UnderlyingType::Boolean:
            out << (setting->value->getBool() ? "true" : "false");
            break;
        case DynamicValue::UnderlyingType::Int:
            out << setting->value->getInt();
            break;
        case DynamicValue::UnderlyingType::Float:
            out << setting->value->getFloat();
            break;
        case DynamicValue::UnderlyingType::Vec2: {
            const auto v = setting->value->getVec2();
            out << v.x << "," << v.y;
        } break;
        case DynamicValue::UnderlyingType::Vec3: {
            const auto v = setting->value->getVec3();
            out << v.x << "," << v.y << "," << v.z;
        } break;
        case DynamicValue::UnderlyingType::Vec4: {
            const auto v = setting->value->getVec4();
            out << v.x << "," << v.y << "," << v.z << "," << v.w;
        } break;
        case DynamicValue::UnderlyingType::IVec2: {
            const auto v = setting->value->getIVec2();
            out << v.x << "," << v.y;
        } break;
        case DynamicValue::UnderlyingType::IVec3: {
            const auto v = setting->value->getIVec3();
            out << v.x << "," << v.y << "," << v.z;
        } break;
        case DynamicValue::UnderlyingType::IVec4: {
            const auto v = setting->value->getIVec4();
            out << v.x << "," << v.y << "," << v.z << "," << v.w;
        } break;
        case DynamicValue::UnderlyingType::String:
            out << setting->value->getString();
            break;
        case DynamicValue::UnderlyingType::Null:
        default:
            out << "(unsupported)";
            break;
    }
    return out.str();
}

static glm::vec4 drawFoldObjectAlphaIntoColor4(glm::vec4 color, float objectAlpha,
                                                bool preserveStraightRgb = false) {
    static const bool kPremulC4Fold = [](){
        const char* s = ::getenv("SCENE_PREMUL_C4_FOLD");
        return !s || s[0] != '0';
    }();
    if (WE::premulAlphaEnabled() && kPremulC4Fold && !preserveStraightRgb) {
        color *= objectAlpha;
    } else {
        color.w *= objectAlpha;
    }
    return color;
}

void clearDrawStaticCaches() {
    s_drawComboSlotCache.clear();
}

void SceneRenderer::bindViewportAndScissor(id<MTLRenderCommandEncoder> enc,
                                           id<MTLTexture> dst,
                                           std::optional<MTLScissorRect> scissor,
                                           EncoderBindings* bindings) {
    if (!enc || !dst) return;
    const MTLViewport viewport{0.0, 0.0, (double)dst.width, (double)dst.height, 0.0, 1.0};
    if (!bindings || !bindings->hasViewport || !sameViewport(bindings->viewport, viewport)) {
        [enc setViewport:viewport];
        if (bindings) {
            bindings->viewport = viewport;
            bindings->hasViewport = true;
        }
    }

    MTLScissorRect targetRect{0, 0, dst.width, dst.height};

    if (scissor.has_value()) {
        if (auto clamped = clampScissorRect(*scissor, dst.width, dst.height)) {
            targetRect = *clamped;
        }
    }

    if (!bindings || !bindings->hasScissor || !sameScissorRect(bindings->scissor, targetRect)) {
        [enc setScissorRect:targetRect];
        if (bindings) {
            bindings->scissor = targetRect;
            bindings->hasScissor = true;
        }
    }
}


uint64_t SceneRenderer::fnv1a64(const void* data, size_t len) {
    const uint8_t* bytes = static_cast<const uint8_t*>(data);
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < len; ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

bool SceneRenderer::shouldBindBytes(EncoderBindings& bindings,
                                    bool isVertexStage,
                                    uint32_t index,
                                    const void* data,
                                    size_t len) {
    if (!bindings.valid) return true;
    if (index >= SceneRenderer::EncoderBindings::kMaxBuffers) return true;
    auto& hashes = isVertexStage ? bindings.vsBytesHash : bindings.fsBytesHash;
    auto& sizes = isVertexStage ? bindings.vsBytesSize : bindings.fsBytesSize;
    auto& kinds = isVertexStage ? bindings.vsBindingKinds : bindings.fsBindingKinds;
    const uint64_t hash = fnv1a64(data, len);
    if (kinds[index] == BufferBindingKind::Bytes && sizes[index] == len && hashes[index] == hash) {
        return false;
    }
    sizes[index] = static_cast<uint32_t>(len);
    hashes[index] = hash;
    kinds[index] = BufferBindingKind::Bytes;
    if (isVertexStage) {
        bindings.vsBuffers[index] = nil;
        bindings.vsBufferOffsets[index] = 0;
    }
    return true;
}

bool SceneRenderer::shouldBindVertexBuffer(EncoderBindings& bindings,
                                           uint32_t index,
                                           id<MTLBuffer> buffer,
                                           NSUInteger offset) {
    if (!bindings.valid) return true;
    if (index >= SceneRenderer::EncoderBindings::kMaxBuffers) return true;
    if (bindings.vsBindingKinds[index] == BufferBindingKind::Buffer &&
        bindings.vsBuffers[index] == buffer &&
        bindings.vsBufferOffsets[index] == offset) {
        return false;
    }
    bindings.vsBindingKinds[index] = BufferBindingKind::Buffer;
    bindings.vsBuffers[index] = buffer;
    bindings.vsBufferOffsets[index] = offset;
    bindings.vsBytesHash[index] = 0;
    bindings.vsBytesSize[index] = 0;
    return true;
}

bool SceneRenderer::shouldBindFragmentBuffer(EncoderBindings& bindings,
                                             uint32_t index,
                                             id<MTLBuffer> buffer,
                                             NSUInteger offset) {
    if (!bindings.valid) return true;
    if (index >= SceneRenderer::EncoderBindings::kMaxBuffers) return true;
    if (bindings.fsBindingKinds[index] == BufferBindingKind::Buffer &&
        bindings.fsBuffers[index] == buffer &&
        bindings.fsBufferOffsets[index] == offset) {
        return false;
    }
    bindings.fsBindingKinds[index] = BufferBindingKind::Buffer;
    bindings.fsBuffers[index] = buffer;
    bindings.fsBufferOffsets[index] = offset;
    bindings.fsBytesHash[index] = 0;
    bindings.fsBytesSize[index] = 0;
    return true;
}

Metal::ComboMask SceneRenderer::comboMaskForPass(const ScenePass& pass) const {
    // v0.1：只允许 0/1，并且只做 cache key。
    // 简化：不做复杂白名单映射，遇到任何 combos/overrideCombos 就把 bit0 置 1（但仅当 value==1）。
    Metal::ComboMask mask = 0;
    static std::unordered_set<std::string> s_seenNonBool;
    for (const auto& [k, v] : pass.combos) {
        if (v == 1) mask |= 1;
        else if (v != 0) {
            const std::string sig = k + "=" + std::to_string(v);
            if (s_seenNonBool.insert(sig).second) {
                sLog.out("[WARN] non-boolean combo ignored (v0.2): ", k, "=", v, " COPILOT_TEST_SCENERENDERER_LOG");
            }
        }
    }
    for (const auto& [k, v] : pass.overrideCombos) {
        if (v == 1) mask |= 1;
        else if (v != 0) {
            const std::string sig = std::string("override:") + k + "=" + std::to_string(v);
            if (s_seenNonBool.insert(sig).second) {
                sLog.out("[WARN] non-boolean override combo ignored (v0.2): ", k, "=", v);
            }
        }
    }
    return mask;
}

bool SceneRenderer::drawFullscreen(id<MTLCommandBuffer> cmd,
                                  id<MTLTexture> dst,
                                  const std::array<id<MTLTexture>, 16>& textures,
                                  Metal::ShaderKind kind,
                                  Metal::ComboMask comboMask,
                                  Metal::BlendMode blend,
                                  const FragmentUniforms& uniforms,
                                  std::optional<MTLScissorRect> scissor,
                                  bool preserveDestination,
                                  bool destinationKnownEmpty,
                                  std::optional<MTLClearColor> clearColor,
                                  const char* debugLabel,
                                  EncoderBoundaryStats* boundaryStats,
                                  StandaloneEncoderSource source) {
    if (!cmd || !dst || !textures[0]) return false;

    // Ensure predictable bindings across passes.
    std::array<id<MTLTexture>, 16> texSlots = textures;

    // Our minimal Metal shaders for these effects expect a mask in texture(1).
    // If the scene doesn't provide one, default to black (=no effect) to avoid
    // full-screen animation when mask resources are missing.
    if ((kind == Metal::ShaderKind::WaterWaves || kind == Metal::ShaderKind::FoliageSway) && !texSlots[1]) {
        const char* forceFullMask = ::getenv("SCENE_FORCE_FULL_EFFECT");
        if (forceFullMask && forceFullMask[0] == '1' && forceFullMask[1] == '\0') {
            texSlots[1] = m_textures.whiteTexture();
        } else {
            texSlots[1] = m_textures.blackTexture();
        }
    }

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = dst;
    const bool needsBlendLoad = (blend == Metal::BlendMode::Translucent) || (blend == Metal::BlendMode::Additive);
    const bool fullOverwriteNoDiscard =
        scissorCoversTarget(scissor, dst.width, dst.height) &&
        kind != Metal::ShaderKind::Particles;
    rp.colorAttachments[0].loadAction = colorLoadActionForDraw(
        preserveDestination, needsBlendLoad, destinationKnownEmpty, fullOverwriteNoDiscard);
    if (clearColor.has_value()) {
        rp.colorAttachments[0].clearColor = *clearColor;
    } else {
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    }
    // MSAA dst: populate pool's resolve sibling on endEncoding so
    // downstream samplers see up-to-date content.  Only scene-FB RTs
    // have a registered resolve sibling; other MSAA RTs (if any) just
    // store samples.
    if (dst.sampleCount > 1) {
        id<MTLTexture> resolveTex = nil;
        if (dst == m_rts.getTexture("_rt_FullFrameBuffer")) {
            resolveTex = m_rts.getResolveTexture("_rt_FullFrameBuffer");
        } else if (dst == m_rts.getTexture("_rt_FullFrameBuffer_Copy")) {
            resolveTex = m_rts.getResolveTexture("_rt_FullFrameBuffer_Copy");
        }
        if (resolveTex && resolveTex != dst) {
            rp.colorAttachments[0].resolveTexture = resolveTex;
            rp.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
        } else {
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        }
    } else {
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    }

    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) return false;
    if (boundaryStats) boundaryStats->noteStandaloneOpen(source);
    if (debugLabel && debugLabel[0]) {
        enc.label = [NSString stringWithFormat:@"drawFullscreen/%s", debugLabel];
    } else {
        enc.label = @"drawFullscreen";
    }
    EncoderBindings bindings;
    bindings.reset();
    const bool drew = drawFullscreenIntoEncoder(
        enc, dst, texSlots, kind, comboMask, blend, uniforms, scissor, &bindings);
    [enc endEncoding];
    if (boundaryStats) boundaryStats->noteStandaloneClose(source);
    return drew;
}

bool SceneRenderer::drawFullscreenIntoEncoder(id<MTLRenderCommandEncoder> enc,
                                             id<MTLTexture> dst,
                                             const std::array<id<MTLTexture>, 16>& textures,
                                             Metal::ShaderKind kind,
                                             Metal::ComboMask comboMask,
                                             Metal::BlendMode blend,
                                             const FragmentUniforms& uniforms,
                                             std::optional<MTLScissorRect> scissor,
                                             EncoderBindings* bindings) {
    if (!enc || !textures[0] || !dst) return false;
    if (bindings && !bindings->valid) bindings->reset();

    bindViewportAndScissor(enc, dst, scissor, bindings);

    const uint8_t drawSampleCount = (uint8_t)std::max<NSUInteger>(1u, dst.sampleCount);
    id<MTLRenderPipelineState> pso = m_pso.pipeline(kind, comboMask, blend, drawSampleCount);
    if (!pso) return false;
    m_rts.noteTextureWrite(dst, "builtin.draw");
    if (!bindings || bindings->pipelineState != pso) {
        [enc setRenderPipelineState:pso];
        if (bindings) bindings->pipelineState = pso;
    }

    if (!bindings || shouldBindBytes(*bindings, true, 0, &uniforms, sizeof(FragmentUniforms))) {
        [enc setVertexBytes:&uniforms length:sizeof(FragmentUniforms) atIndex:0];
    }
    if (!bindings || shouldBindBytes(*bindings, false, 0, &uniforms, sizeof(FragmentUniforms))) {
        [enc setFragmentBytes:&uniforms length:sizeof(FragmentUniforms) atIndex:0];
    }

    auto bindTexture = [&](uint8_t index, id<MTLTexture> tex) {
        m_rts.noteTextureRead(tex, "builtin.sample");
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

    // Bind only the textures actually used by the shader kind to avoid redundant bindings.
    switch (kind) {
        case Metal::ShaderKind::WaterWaves:
        case Metal::ShaderKind::FoliageSway:
            bindTexture(0, textures[0]);
            bindTexture(1, textures[1]);
            break;
        case Metal::ShaderKind::ImageSample:
        case Metal::ShaderKind::Copy:
        case Metal::ShaderKind::CopyRGBAlphaZero:
        case Metal::ShaderKind::BloomDownsample:
        case Metal::ShaderKind::BloomBlurHorizontal:
        case Metal::ShaderKind::BloomBlurVertical:
        case Metal::ShaderKind::MaskAlpha:
        case Metal::ShaderKind::MaskFoliageNear:
        case Metal::ShaderKind::MaskFoliageFar:
        case Metal::ShaderKind::MaskWater:
        default:
            bindTexture(0, textures[0]);
            break;
        case Metal::ShaderKind::BloomComposite:
            bindTexture(0, textures[0]);
            bindTexture(1, textures[1]);
            break;
        case Metal::ShaderKind::MaskedEffectReconstruct:
            bindTexture(0, textures[0]);
            bindTexture(1, textures[1]);
            bindTexture(2, textures[2]);
            break;
    }

    const bool bloomPass =
        kind == Metal::ShaderKind::BloomDownsample ||
        kind == Metal::ShaderKind::BloomBlurHorizontal ||
        kind == Metal::ShaderKind::BloomBlurVertical ||
        kind == Metal::ShaderKind::BloomComposite;
    bindSampler(0, bloomPass && m_samplerBloom ? m_samplerBloom : m_sampler);

    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    return true;
}

bool SceneRenderer::drawWEFullscreenIntoEncoder(id<MTLRenderCommandEncoder> enc,
                                               WallpaperEngine::Assets::AssetLocator& assets,
                                               SceneRuntime& scene,
                                               const ScenePass& pass,
                                               id<MTLTexture> dst,
                                               const std::array<id<MTLTexture>, 16>& textures,
                                               const std::array<std::string, 16>* textureNames,
                                               const std::array<id<MTLSamplerState>, 16>& samplers,
                                               const std::map<std::string, int>& combos,
                                               std::optional<uint8_t> blendModeOverride,
                                               float objectAlpha,
                                               const glm::vec4& objectColor4,
                                               std::optional<glm::mat4> modelMatrix,
                                               std::optional<glm::mat4> viewProjMatrix,
                                               std::optional<glm::mat4> modelViewProjMatrix,
                                               std::optional<MTLScissorRect> scissor,
                                               std::optional<vector_float2> uvScale,
                                               std::optional<vector_float2> uvOffset,
                                               WEQuadSpace quadSpace,
                                               std::optional<std::array<WEQuadVertex, 6>> customVertices,
                                               float timeSeconds,
                                               EncoderBindings* bindings,
                                               std::optional<MTLColorWriteMask> writeMaskOverride,
                                               int8_t framebufferFetchTexSlot,
                                               float textureSpaceStrengthScaleOverride,
                                               std::optional<vector_float2> textureSpacePositionScale,
                                               std::optional<vector_float2> textureSpacePositionOffset,
                                               float textureSpaceScalarScale,
                                               const Metal::WEPipeline* preflightPipeline,
                                               bool hasMotionOutput,
                                               float motionDeltaTime,
                                               id<MTLTexture> previousMotionTexture,
                                               std::optional<glm::mat4> effectTextureProjectionMatrix) {
    static const bool debugDraw = envFlag("SCENE_WE_DRAW_DEBUG", false);
    if (!m_we || !dst || !m_fullscreenVB) {
        if (debugDraw) {
            sLog.out("[WE] draw skip shader=", pass.shaderName,
                     " we=", (m_we != nullptr),
                     " dst=", (__bridge void*)dst,
                     " t0=", (__bridge void*)textures[0],
                     " vb=", (__bridge void*)m_fullscreenVB);
        }
        return false;
    }
    // For framebuffer fetch on tex0, texture[0] is read from the framebuffer, not from a texture binding.
    if (framebufferFetchTexSlot != 0 && !textures[0]) {
        if (debugDraw) {
            sLog.out("[WE] draw skip (no tex0) shader=", pass.shaderName);
        }
        return false;
    }
    if (bindings && !bindings->valid) bindings->reset();

    const std::string& shaderBase = pass.shaderName;
    uint8_t blendMode = blendModeOverride.has_value() ? *blendModeOverride : (uint8_t)pass.blending;
    bool alphaDomainChangesBlendMode = false;
    if (WE::premulAlphaEnabled() && textureNames && !(*textureNames)[0].empty()) {
        if (m_textures.requiresStraightAlphaBlend((*textureNames)[0])) {
            if (blendMode == (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent) {
                blendMode = Metal::kWEBlendModeStraightTranslucent;
                alphaDomainChangesBlendMode = true;
            }
        }
    }
    const bool hasSceneLightCombos =
        !m_activeSceneLights.pointColor.empty() ||
        !m_activeSceneLights.spotColor.empty() ||
        !m_activeSceneLights.tubeColor.empty() ||
        !m_activeSceneLights.directionalColor.empty();
    std::map<std::string, int> resolvedPipelineCombos;
    const std::map<std::string, int>* pipelineCombosPtr = &combos;
    bool decoratedPipelineCombos = false;
    const auto lightComboMatches = [&](const char* name, size_t count) {
        const auto it = combos.find(name);
        return count > 0
            ? (it != combos.end() && it->second == (int)count)
            : (it == combos.end() || it->second == 0);
    };
    const bool lightCombosAlreadyResolved =
        lightComboMatches("LIGHTS_POINT", m_activeSceneLights.pointColor.size()) &&
        lightComboMatches("LIGHTS_SPOT", m_activeSceneLights.spotColor.size()) &&
        lightComboMatches("LIGHTS_TUBE", m_activeSceneLights.tubeColor.size()) &&
        lightComboMatches("LIGHTS_DIRECTIONAL",
                          m_activeSceneLights.directionalColor.size());
    if (hasSceneLightCombos && !lightCombosAlreadyResolved) {
        if (!decoratedPipelineCombos) resolvedPipelineCombos = combos;
        if (!m_activeSceneLights.pointColor.empty()) {
            resolvedPipelineCombos["LIGHTS_POINT"] = (int)m_activeSceneLights.pointColor.size();
        }
        if (!m_activeSceneLights.spotColor.empty()) {
            resolvedPipelineCombos["LIGHTS_SPOT"] = (int)m_activeSceneLights.spotColor.size();
        }
        if (!m_activeSceneLights.tubeColor.empty()) {
            resolvedPipelineCombos["LIGHTS_TUBE"] = (int)m_activeSceneLights.tubeColor.size();
        }
        if (!m_activeSceneLights.directionalColor.empty()) {
            resolvedPipelineCombos["LIGHTS_DIRECTIONAL"] = (int)m_activeSceneLights.directionalColor.size();
        }
        pipelineCombosPtr = &resolvedPipelineCombos;
        decoratedPipelineCombos = true;
    }
    const std::map<std::string, int>& pipelineCombos = *pipelineCombosPtr;
    const bool preserveStraightEffectSource =
        Metal::preservesStraightEffectSource(pipelineCombos);
    const uint8_t drawSampleCount = (uint8_t)std::max<NSUInteger>(1u, dst.sampleCount);
    // A caller-provided preflight was compiled from the undecorated material
    // combo set. Resolve the texture alpha-domain combo centrally here and
    // compile/select the matching PSO when it differs.
    const Metal::WEPipeline* prog =
        (decoratedPipelineCombos || alphaDomainChangesBlendMode) ? nullptr : preflightPipeline;
    if (!prog) {
        const bool modelDepthAttachment =
            m_activeModelDraw &&
            (pass.depthtest ==
                 WallpaperEngine::Data::Model::DepthtestMode_Enabled ||
             pass.depthwrite ==
                 WallpaperEngine::Data::Model::DepthwriteMode_Enabled);
        const MTLPixelFormat drawDepthPixelFormat = preflightPipeline
            ? preflightPipeline->depthPixelFormat
            : (modelDepthAttachment
                ? MTLPixelFormatDepth32Float
                : MTLPixelFormatInvalid);
        prog = m_we->get(
            shaderBase, pipelineCombos, assets, dst.pixelFormat, blendMode,
            writeMaskOverride, framebufferFetchTexSlot, drawSampleCount,
            hasMotionOutput, false, nullptr,
            drawDepthPixelFormat);
    }
    if (!prog || !prog->ok || !prog->pso) {
        static std::unordered_set<std::string> s_loggedNullProg;
        if (s_loggedNullProg.insert(shaderBase).second) {
            sLog.error("[WE] draw skipped base=", shaderBase,
                       " reason=", !prog ? "null_prog" : (!prog->ok ? "not_ok" : "no_pso"),
                       " err=", prog ? prog->error : std::string("(null)"));
        }
        return false;
    }

    m_rts.noteTextureWrite(dst, "we.draw");

    // Prepare texture slots. Keep nil until we've applied shader-provided defaults.
    std::array<id<MTLTexture>, 16> texSlots = textures;

    // Apply Render State (Depth/Stencil/Cull)
    {
        using namespace WallpaperEngine::Data::Model;
        auto getDepthState = [&](DepthtestMode tm, DepthwriteMode wm, bool lessEqual = false) -> id<MTLDepthStencilState> {
            if (tm == DepthtestMode_Unknown) tm = DepthtestMode_Disabled;
            if (wm == DepthwriteMode_Unknown) wm = DepthwriteMode_Disabled;

            if (tm == DepthtestMode_Disabled && wm == DepthwriteMode_Disabled) return nil;

            const uint32_t key = (uint32_t(tm) << 16) | uint32_t(wm) | (lessEqual ? 0x80000000u : 0u);
            if (auto it = m_dsCache.find(key); it != m_dsCache.end()) return it->second;

            MTLDepthStencilDescriptor* d = [[MTLDepthStencilDescriptor alloc] init];
            d.depthWriteEnabled = (wm == DepthwriteMode_Enabled);
            if (tm == DepthtestMode_Enabled) d.depthCompareFunction = lessEqual ? MTLCompareFunctionLessEqual : MTLCompareFunctionLess;
            else d.depthCompareFunction = MTLCompareFunctionAlways;

            id<MTLDepthStencilState> s = [m_device newDepthStencilStateWithDescriptor:d];
            m_dsCache[key] = s;
            return s;
        };

        DepthtestMode depthTest = pass.depthtest;
        DepthwriteMode depthWrite = effectiveScenePassDepthWrite(
            pass.depthwrite,
            blendMode,
            quadSpace == WEQuadSpace::Scene,
            m_activeModelDraw != nullptr);
        bool lessEqualDepth = false;
        if (quadSpace != WEQuadSpace::Scene && m_activeModelDraw == nullptr) {
            depthTest = DepthtestMode_Disabled;
            depthWrite = DepthwriteMode_Disabled;
        }
        if (m_activeModelDraw != nullptr) {
            depthTest = m_activeModelDraw->depthTest ? DepthtestMode_Enabled : DepthtestMode_Disabled;
            depthWrite = m_activeModelDraw->depthWrite ? DepthwriteMode_Enabled : DepthwriteMode_Disabled;
            lessEqualDepth = m_activeModelDraw->depthTest;
        } else if (quadSpace == WEQuadSpace::Scene &&
                   depthTest == DepthtestMode_Enabled) {
            lessEqualDepth = true;
        }
        id<MTLDepthStencilState> depthState = getDepthState(depthTest, depthWrite, lessEqualDepth);
        if (!bindings || bindings->depthState != depthState) {
            [enc setDepthStencilState:depthState];
            if (bindings) bindings->depthState = depthState;
        }

        auto getCullMode = [&](CullingMode cm) -> MTLCullMode {
            // WE's direct-model vertex convention has the opposite winding
            // from the renderer-generated image quads.  Saturn's ring is the
            // clearest contract: front culling preserves its authored face,
            // while applying that globally breaks ordinary 2-D materials.
            if (cm == CullingMode_Normal) {
                return m_activeModelDraw ? MTLCullModeFront : MTLCullModeBack;
            }
            // Metal default is usually None, but we should set explicit
            return MTLCullModeNone;
        };
        MTLCullMode cullMode = getCullMode(pass.cullmode);
        // Puppet skinning meshes are planar deforming meshes, not closed
        // solids.  A mirrored part (negative-scale model — 486's 243 left
        // eyelid under SCENE_DECOMPOSE_NEG_DET) flips ALL triangle winding;
        // blink-time skin deformation then flips individual triangles back,
        // so back-face culling drops a scattered subset and the lash shatters
        // into strips.  WE uses a full matrix and does not winding-cull puppet
        // meshes — force None when skinning is active.  For positive-scale
        // puppet meshes this is a no-op (their front faces the camera either
        // way).  SCENE_PUPPET_SKIN_CULL_NONE=0 reverts for A/B.
        if (m_activePuppetSkinning != nullptr &&
            envFlag("SCENE_PUPPET_SKIN_CULL_NONE", true)) {
            cullMode = MTLCullModeNone;
        }
        // Copy/Pass draws are renderer-generated quads used to populate a local
        // texture/effect RT.  Material cull modes describe authored meshes; if
        // applied to these helper quads, Metal can back-face-cull the whole
        // first material pass and leave the object RT transparent.
        if (quadSpace != WEQuadSpace::Scene && m_activePuppetSkinning == nullptr) {
            cullMode = MTLCullModeNone;
        }
        if (!bindings || bindings->cullMode != (int)cullMode) {
            [enc setCullMode:cullMode];
            if (bindings) bindings->cullMode = (int)cullMode;
        }
    }

    // Apply shader-provided sampler defaults for missing slots.
    auto effectiveSamplers = samplers;
    static const bool debugDefaults = envFlag("SCENE_WE_DEFAULTS_DEBUG", false);
    using SamplerDefaultKind = Metal::WESamplerDefault::Kind;
    for (const auto& def : prog->parsedSamplerDefaults) {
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

    std::array<glm::vec4, 16> textureResolutionCache{};
    std::array<bool, 16> textureResolutionReady{};
    auto textureResolutionForSlot = [&](int slot) -> const glm::vec4& {
        const int i = (slot >= 0 && slot < 16) ? slot : 0;
        if (!textureResolutionReady[i]) {
            glm::vec4 r = texResolution(texSlots[i]);
            if (textureNames && !(*textureNames)[i].empty()) {
                if (auto tr = m_textures.texResolution((*textureNames)[i])) {
                    r = glm::vec4(tr->texWidth, tr->texHeight, tr->realWidth, tr->realHeight);
                }
            }
            if (auto authSz = m_rts.authoredSizeFor(texSlots[i])) {
                r = glm::vec4((float)authSz->first, (float)authSz->second,
                              (float)authSz->first, (float)authSz->second);
            }
            textureResolutionCache[i] = r;
            textureResolutionReady[i] = true;
        }
        return textureResolutionCache[i];
    };
    auto textureMipMapInfoForSlot = [&](int slot) -> float {
        const int i = (slot >= 0 && slot < 16) ? slot : 0;
        id<MTLTexture> tex = texSlots[i];
        if (!tex || tex.mipmapLevelCount <= 1) return 0.0f;
        return (float)(tex.mipmapLevelCount - 1);
    };

    if (debugDraw) {
        static std::unordered_set<std::string> s_logged;
        std::string comboKey;
        for (const auto& [k, v] : pipelineCombos) {
            comboKey += k;
            comboKey += "=";
            comboKey += std::to_string(v);
            comboKey += ";";
        }
        const std::string sig = shaderBase + "|" + comboKey;
        if (s_logged.insert(sig).second) {
            sLog.out("[WE] draw shader=", shaderBase,
                     " combos=", comboKey,
                     " blend=", (int)blendMode,
                     " dst=", (__bridge void*)dst, " dstSize=", (int)dst.width, "x", (int)dst.height,
                     " t0=", (__bridge void*)texSlots[0],
                     " t4=", (__bridge void*)texSlots[4],
                     " fsSlots=", (int)prog->fsTextureBindings.size());
        }
    }
    if (const char* traceShader = std::getenv("SCENE_WE_DRAW_TRACE_SHADER");
        traceShader && *traceShader && drawTraceFilterMatches(traceShader, shaderBase)) {
        static int s_traceCount = 0;
        static const int kTraceLimit = envInt("SCENE_WE_DRAW_TRACE_LIMIT").value_or(200);
        if (s_traceCount++ < kTraceLimit) {
            std::string comboKey;
            for (const auto& [k, v] : pipelineCombos) {
                comboKey += k;
                comboKey += "=";
                comboKey += std::to_string(v);
                comboKey += ";";
            }
            sLog.out("[WEDrawTrace] shader=", shaderBase,
                     " alpha=", objectAlpha,
                     " color=", objectColor4.r, ",", objectColor4.g, ",", objectColor4.b, ",", objectColor4.a,
                     " blend=", (int)blendMode,
                     " dst=", (__bridge void*)dst,
                     " dstSize=", (int)dst.width, "x", (int)dst.height,
                     " tex0=", (textureNames ? (*textureNames)[0] : std::string()),
                     " tex0Ptr=", (__bridge void*)texSlots[0],
                     " tex0Size=", textureResolutionForSlot(0).x, "x", textureResolutionForSlot(0).y,
                     " tex1=", (textureNames ? (*textureNames)[1] : std::string()),
                     " tex1Size=", textureResolutionForSlot(1).x, "x", textureResolutionForSlot(1).y,
                     " tex2=", (textureNames ? (*textureNames)[2] : std::string()),
                     " tex2Size=", textureResolutionForSlot(2).x, "x", textureResolutionForSlot(2).y,
                     " tex3=", (textureNames ? (*textureNames)[3] : std::string()),
                     " tex3Size=", textureResolutionForSlot(3).x, "x", textureResolutionForSlot(3).y,
                     " quadSpace=", static_cast<int>(quadSpace),
                     " depth=", (int)pass.depthtest, "/", (int)pass.depthwrite,
                     " activeModel=", m_activeModelDraw != nullptr ? 1 : 0,
                     " activeSkin=", m_activePuppetSkinning != nullptr ? 1 : 0,
                     " skinVertices=", m_activePuppetSkinning != nullptr
                         ? (int)m_activePuppetSkinning->selectedCount()
                         : 0,
                     " combos=", comboKey);
        }
    }
    bindViewportAndScissor(enc, dst, scissor, bindings);

    if (!bindings || bindings->pipelineState != prog->pso) {
        [enc setRenderPipelineState:prog->pso];
        if (bindings) bindings->pipelineState = prog->pso;
    }
    // When puppet skinning is active AND the current pipeline was compiled with
    // SKINNING, use the skinned vertex layout.  Effect passes don't set SKINNING
    // so their pipeline expects the standard 5-float stride — we must not bind
    // the wider WESkinVertex buffer for those.
    const auto skinningCombo = pipelineCombos.find("SKINNING");
    const bool pipelineHasSkinning = skinningCombo != pipelineCombos.end() && skinningCombo->second != 0;
    struct SpritesheetUvRect {
        float u0 = 0.0f;
        float v0 = 0.0f;
        float du = 1.0f;
        float dv = 1.0f;
    };
    const auto resolveSpritesheetUv = [&]() -> std::optional<SpritesheetUvRect> {
        if (!textureNames || (*textureNames)[0].empty()) return std::nullopt;
        const auto info = m_textures.spritesheetInfo((*textureNames)[0]);
        if (!info || info->cols <= 0 || info->rows <= 0 || info->frames <= 0) {
            return std::nullopt;
        }

        const int frames = std::max(1, info->frames);
        int timelineFrame = 0;
        if (m_activeTextureAnimationDraw.has_value() &&
            m_activeTextureAnimationDraw->textureName == (*textureNames)[0]) {
            timelineFrame = (int)std::floor(m_activeTextureAnimationDraw->frame);
        } else if (info->duration > 0.0f) {
            float timelineTime = std::fmod(timeSeconds, info->duration);
            if (timelineTime < 0.0f) timelineTime += info->duration;
            if (info->frameDurations.size() == (size_t)frames) {
                float accumulated = 0.0f;
                for (int i = 0; i < frames; ++i) {
                    accumulated += std::max(0.0f, info->frameDurations[(size_t)i]);
                    if (timelineTime < accumulated || i == frames - 1) {
                        timelineFrame = i;
                        break;
                    }
                }
            } else {
                timelineFrame = (int)std::floor(timelineTime / info->duration * frames);
            }
        }
        timelineFrame = std::clamp(timelineFrame, 0, frames - 1);

        int atlasCell = timelineFrame;
        if (info->sequenceCells.size() == (size_t)frames) {
            atlasCell = info->sequenceCells[(size_t)timelineFrame];
        }
        const int cols = std::max(1, info->cols);
        const int rows = std::max(1, info->rows);
        atlasCell = std::clamp(atlasCell, 0, cols * rows - 1);
        return SpritesheetUvRect{
            (float)(atlasCell % cols) / (float)cols,
            (float)(atlasCell / cols) / (float)rows,
            1.0f / (float)cols,
            1.0f / (float)rows,
        };
    };
    const std::optional<SpritesheetUvRect> activeSpritesheetUv = resolveSpritesheetUv();
    std::optional<SpritesheetUvRect> vertexSpritesheetUv;
    if (textureNames && !(*textureNames)[0].empty()) {
        if (const auto info = m_textures.spritesheetInfo((*textureNames)[0])) {
            // Exported shaders may expose g_Texture0Translation/Rotation as
            // either packed UBO members or standalone uniforms and perform the
            // atlas transform themselves. Other shaders need the selected cell
            // baked into the quad UVs. Choose exactly one owner so the transform
            // can never be applied twice.
            const auto hasPlainTextureTransform = [](const auto& uniforms) {
                return std::any_of(uniforms.begin(), uniforms.end(), [](const auto& uniform) {
                    return uniform.name == "g_Texture0Translation" ||
                           uniform.name == "g_Texture0Rotation";
                });
            };
            const bool shaderOwnsTextureTransform =
                prog->vsUniforms.find("g_Texture0Translation") ||
                prog->fsUniforms.find("g_Texture0Translation") ||
                prog->vsUniforms.find("g_Texture0Rotation") ||
                prog->fsUniforms.find("g_Texture0Rotation") ||
                hasPlainTextureTransform(prog->vsPlainUniforms) ||
                hasPlainTextureTransform(prog->fsPlainUniforms);
            if (!shaderOwnsTextureTransform) {
                vertexSpritesheetUv = activeSpritesheetUv;
            }
            if (envFlag("SCENE_TEXTURE_ANIMATION_DRAW_TRACE", false) &&
                m_activeTextureAnimationDraw.has_value() &&
                m_activeTextureAnimationDraw->textureName == (*textureNames)[0]) {
                sLog.out("[TextureAnimationDraw] shader=", shaderBase,
                         " texture=", (*textureNames)[0],
                         " owner=", shaderOwnsTextureTransform ? "uniform" : "vertex",
                         " frame=", m_activeTextureAnimationDraw->frame,
                         " uv=", vertexSpritesheetUv ? vertexSpritesheetUv->u0 : -1.0f,
                         ",", vertexSpritesheetUv ? vertexSpritesheetUv->v0 : -1.0f,
                         "+", vertexSpritesheetUv ? vertexSpritesheetUv->du : -1.0f,
                         ",", vertexSpritesheetUv ? vertexSpritesheetUv->dv : -1.0f);
            }
        }
    }
    auto applyVertexSpritesheetUv = [&](std::array<WEQuadVertex, 6>& vertices) {
        if (!vertexSpritesheetUv.has_value()) return;
        for (WEQuadVertex& vertex : vertices) {
            vertex.u = vertexSpritesheetUv->u0 + vertex.u * vertexSpritesheetUv->du;
            vertex.v = vertexSpritesheetUv->v0 + vertex.v * vertexSpritesheetUv->dv;
        }
    };
    if (m_activeModelDraw && m_activeModelDraw->vertexBuffer && m_activeModelDraw->indexBuffer) {
        if (!bindings || shouldBindVertexBuffer(*bindings, prog->vertexBufferIndex,
                                                 m_activeModelDraw->vertexBuffer, 0)) {
            [enc setVertexBuffer:m_activeModelDraw->vertexBuffer
                           offset:0
                          atIndex:prog->vertexBufferIndex];
        }
    } else if (pipelineHasSkinning && m_activePuppetSkinning && m_activePuppetSkinning->hasVertices()) {
        const WESkinVertex* skinVerts = m_activePuppetSkinning->selectedData();
        const size_t skinVertexCount = m_activePuppetSkinning->selectedCount();
        const size_t vertexBytesLen = sizeof(WESkinVertex) * skinVertexCount;
        if (vertexBytesLen <= 4096) {
            [enc setVertexBytes:skinVerts
                         length:vertexBytesLen
                        atIndex:prog->vertexBufferIndex];
        } else {
            auto alloc = m_uniformRing ? m_uniformRing->allocate(vertexBytesLen) : Metal::UniformRing::Allocation{};
            if (alloc.valid()) {
                ::memcpy(alloc.ptr, skinVerts, vertexBytesLen);
                if (!bindings || shouldBindVertexBuffer(*bindings, prog->vertexBufferIndex, alloc.buffer, alloc.offset)) {
                    [enc setVertexBuffer:alloc.buffer offset:alloc.offset atIndex:prog->vertexBufferIndex];
                }
            } else {
                id<MTLBuffer> vb = [m_device newBufferWithBytes:skinVerts
                                                         length:vertexBytesLen
                                                        options:MTLResourceStorageModeShared];
                [enc setVertexBuffer:vb offset:0 atIndex:prog->vertexBufferIndex];
            }
        }
    } else if (customVertices.has_value()) {
        std::array<WEQuadVertex, 6> vertices = *customVertices;
        applyVertexSpritesheetUv(vertices);
        const size_t vertexBytesLen = sizeof(WEQuadVertex) * vertices.size();
        if (!bindings || shouldBindBytes(*bindings, true, prog->vertexBufferIndex, vertices.data(), vertexBytesLen)) {
            [enc setVertexBytes:vertices.data()
                         length:vertexBytesLen
                        atIndex:prog->vertexBufferIndex];
        }
    } else {
        const vector_float2 scale = uvScale.value_or(vector_float2{1.0f, 1.0f});
        const vector_float2 offset = uvOffset.value_or(vector_float2{0.0f, 0.0f});
        const bool useCustomQuad = (quadSpace != WEQuadSpace::Scene) ||
                                   (scale.x != 1.0f) || (scale.y != 1.0f) ||
                                   (offset.x != 0.0f) || (offset.y != 0.0f);
        if (useCustomQuad) {
            // D3D11 and Metal both sample normalized UVs at pixel centers;
            // effect-pass quads therefore use the full [0,1] range. The old
            // 0.15-pixel inset resampled an otherwise identity pass on every
            // ping-pong hop, accumulating blurred halo edges and exposing the
            // semitransparent color islands around puppet facial parts.
            auto verts = makeWEFullscreenVertices(quadSpace, scale, offset);
            applyVertexSpritesheetUv(verts);
            if (!bindings || shouldBindBytes(*bindings, true, prog->vertexBufferIndex, verts.data(), sizeof(verts))) {
                [enc setVertexBytes:verts.data() length:sizeof(verts) atIndex:prog->vertexBufferIndex];
            }
        } else if (vertexSpritesheetUv.has_value()) {
            auto verts = makeWEFullscreenVertices(
                WEQuadSpace::Scene,
                vector_float2{1.0f, 1.0f},
                vector_float2{0.0f, 0.0f});
            applyVertexSpritesheetUv(verts);
            if (!bindings || shouldBindBytes(*bindings, true, prog->vertexBufferIndex,
                                              verts.data(), sizeof(verts))) {
                [enc setVertexBytes:verts.data()
                             length:sizeof(verts)
                            atIndex:prog->vertexBufferIndex];
            }
        } else {
            if (!bindings || shouldBindVertexBuffer(*bindings, prog->vertexBufferIndex, m_fullscreenVB, 0)) {
                [enc setVertexBuffer:m_fullscreenVB offset:0 atIndex:prog->vertexBufferIndex];
            }
        }
    }

    // Build uniform buffers using SPIRV-Cross reflection.
    auto& vsUBO = prepareZeroedScratch(m_vsUniformScratch, prog->vsUniforms.byteSize);
    auto& fsUBO = prepareZeroedScratch(m_fsUniformScratch, prog->fsUniforms.byteSize);

    auto applyUniformDefaults = [&](const Metal::WEUniformLayout& layout, std::vector<uint8_t>& ubo) {
        for (const uint32_t memberIndex : layout.defaultMemberIndices) {
            if ((size_t)memberIndex >= layout.members.size()) continue;
            writeUniformDefaultValues(ubo, layout.members[memberIndex]);
        }
    };

    const glm::vec2 mousePos = scene.mousePos01.value_or(glm::vec2(0.5f, 0.5f));
    const glm::vec2 mousePosLast = scene.mousePos01Last.value_or(mousePos);
    const float pointerPress = (scene.pointerButtonDown || scene.pointerClickPulse > 0.0f) ? 1.0f : 0.0f;
    const glm::vec4 pointerState(0.0f, 0.0f, pointerPress, 0.0f);
    const glm::mat4 effectTexProjection = effectTextureProjectionMatrix.value_or(glm::mat4(1.0f));
    auto mat4Finite = [](const glm::mat4& matrix) {
        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                if (!std::isfinite(matrix[col][row])) return false;
            }
        }
        return true;
    };
    const glm::mat4 effectTexProjectionInverse = [&]() {
        if (!effectTextureProjectionMatrix.has_value()) return glm::mat4(1.0f);
        const glm::mat4 inverse = glm::inverse(effectTexProjection);
        return mat4Finite(inverse) ? inverse : glm::mat4(1.0f);
    }();
    // Diagnostic-only: isolate Wallpaper Engine lightshaft noise time from scene pose time.
    static const float kLightshaftsShaderTimeOverride =
        drawEnvFloatClamped("SCENE_LIGHTSHAFT_SHADER_TIME", -1.0f, -1.0f, 100000.0f);
    const bool overridesLightshaftsShaderTime =
        shaderBase == "effects/lightshafts" &&
        kLightshaftsShaderTimeOverride >= 0.0f;
    const float shaderTimeSeconds =
        overridesLightshaftsShaderTime ? kLightshaftsShaderTimeOverride : timeSeconds;
    auto applyBuiltins = [&](const Metal::WEUniformLayout& layout, std::vector<uint8_t>& ubo) {
        auto writeFloatArrayMember = [&](const Metal::WEUniformMember* m, const float* values, size_t count) {
            if (!m || values == nullptr || count == 0) return;
            if (m->size >= count * 16) {
                for (size_t i = 0; i < count; ++i) {
                    const size_t offset = (size_t)m->offset + i * 16;
                    if (offset + sizeof(float) > ubo.size()) break;
                    ::memcpy(ubo.data() + offset, values + i, sizeof(float));
                }
                return;
            }
            writeUniform(ubo, *m, values, std::min((size_t)m->size, count * sizeof(float)));
        };
        writeFloatArrayMember(layout.findBuiltin(Metal::BuiltinSlot::g_AudioSpectrum16Left),  scene.audio.spectrum16.data(), scene.audio.spectrum16.size());
        writeFloatArrayMember(layout.findBuiltin(Metal::BuiltinSlot::g_AudioSpectrum16Right), scene.audio.spectrum16.data(), scene.audio.spectrum16.size());
        writeFloatArrayMember(layout.findBuiltin(Metal::BuiltinSlot::g_AudioSpectrum32Left),  scene.audio.spectrum32.data(), scene.audio.spectrum32.size());
        writeFloatArrayMember(layout.findBuiltin(Metal::BuiltinSlot::g_AudioSpectrum32Right), scene.audio.spectrum32.data(), scene.audio.spectrum32.size());
        writeFloatArrayMember(layout.findBuiltin(Metal::BuiltinSlot::g_AudioSpectrum64Left),  scene.audio.spectrum64.data(), scene.audio.spectrum64.size());
        writeFloatArrayMember(layout.findBuiltin(Metal::BuiltinSlot::g_AudioSpectrum64Right), scene.audio.spectrum64.data(), scene.audio.spectrum64.size());

        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Time)) {
            const float v = shaderTimeSeconds;
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Frametime)) {
            const float v = std::max(0.0f, motionDeltaTime);
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Daytime)) {
            const float v = sceneDaytimeFraction(timeSeconds);
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_MotionDeltaTime)) {
            const float v = std::max(0.0f, motionDeltaTime);
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Brightness)) {
            const float v = 1.0f;
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_UserAlpha)) {
            const float v = objectAlpha;
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Alpha)) {
            const float v = objectAlpha;
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Color)) {
            const glm::vec3 v(objectColor4.x, objectColor4.y, objectColor4.z);
            writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LightAmbientColor)) {
            writeUniform(ubo, *m, &scene.lightAmbient[0], sizeof(float) * 3);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LightSkylightColor)) {
            writeUniform(ubo, *m, &scene.lightSkylight[0], sizeof(float) * 3);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LPoint_Color)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.pointColor);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LPoint_Origin)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.pointOrigin);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LSpot_Color)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.spotColor);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LSpot_Origin)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.spotOrigin);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LSpot_Direction)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.spotDirection);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LTube_Color)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.tubeColor);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LTube_OriginA)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.tubeOriginA);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LTube_OriginB)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.tubeOriginB);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LDirectional_Color)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.directionalColor);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LDirectional_Direction)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.directionalDirection);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LFeature_ShadowProjection)) {
            writeUniformMat4Array(ubo, *m, m_activeSceneLights.shadowProjection);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LFeature_ShadowProjectionTransform)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.shadowProjectionTransform);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Texture6Texel)) {
            if (m_activeSceneLights.directionalShadowAtlas) {
                const float width = std::max<float>(
                    1.0f, (float)m_activeSceneLights.directionalShadowAtlas.width);
                const float height = std::max<float>(
                    1.0f, (float)m_activeSceneLights.directionalShadowAtlas.height);
                const glm::vec4 texel(1.0f / width, 1.0f / height, width, height);
                writeUniform(ubo, *m, &texel[0], sizeof(texel));
            }
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LightsPosition)) {
            writeUniformVec3ArrayStd140(ubo, *m, m_activeSceneLights.legacyPositions, m_activeSceneLights.legacyCount);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LightsColorPremultiplied)) {
            writeUniformArray(ubo, *m, m_activeSceneLights.legacyColorPremultiplied, (size_t)3);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LightsColorRadius)) {
            writeUniformArray(ubo, *m, m_activeSceneLights.legacyColorRadius, m_activeSceneLights.legacyCount);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ModelViewProjectionMatrix)) {
            const glm::mat4 v = modelViewProjMatrix.value_or(glm::mat4(1.0f));
            writeUniform(ubo, *m, &v[0][0], sizeof(float) * 16);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ModelViewProjectionMatrixInverse)) {
            const glm::mat4 v = modelViewProjMatrix.has_value() ? glm::inverse(*modelViewProjMatrix) : glm::mat4(1.0f);
            writeUniform(ubo, *m, &v[0][0], sizeof(float) * 16);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ModelMatrix)) {
            const glm::mat4 v = modelMatrix.value_or(glm::mat4(1.0f));
            writeUniform(ubo, *m, &v[0][0], sizeof(float) * 16);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ModelMatrixInverse)) {
            const glm::mat4 v = modelMatrix.has_value() ? glm::inverse(*modelMatrix) : glm::mat4(1.0f);
            writeUniform(ubo, *m, &v[0][0], sizeof(float) * 16);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_EffectTextureProjectionMatrix)) {
            writeUniform(ubo, *m, &effectTexProjection[0][0], sizeof(float) * 16);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_EffectTextureProjectionMatrixInverse)) {
            writeUniform(ubo, *m, &effectTexProjectionInverse[0][0], sizeof(float) * 16);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ParallaxPosition)) {
            // real-WE g_ParallaxPosition = 0.5 + disp (range
            // [0.5 - m/2, 0.5 + m/2]).  Previously we divided by m to
            // expand to [0, 1], which overshoots and makes the
            // depthparallax shift 1/m× bigger than the per-object
            // camera parallax translation (they're supposed to match
            // at depth=0 / horizon).
            // SCENE_DEPTHPARALLAX=0 pins to (0.5, 0.5) = disabled.
            // SCENE_DEPTHPARALLAX=raw uses raw mousePos01 (old behavior).
            static const int kDepthParallaxMode = []() {
                const char* s = std::getenv("SCENE_DEPTHPARALLAX");
                if (!s || !*s) return 1;  // default: smoothed disp (shader active)
                if (std::string_view(s) == "0") return 0;
                if (std::string_view(s) == "raw") return 2;
                return 1;
            }();
            glm::vec2 v(0.5f, 0.5f);
            if (kDepthParallaxMode == 1) {
                v = glm::vec2(
                    std::clamp(scene.parallaxDisplacement.x + 0.5f, 0.0f, 1.0f),
                    std::clamp(scene.parallaxDisplacement.y + 0.5f, 0.0f, 1.0f));
            } else if (kDepthParallaxMode == 2) {
                v = scene.mousePos01.value_or(glm::vec2(0.5f, 0.5f));
            }
            writeUniform(ubo, *m, &v[0], sizeof(float) * 2);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_PointerPosition)) {
            writeUniform(ubo, *m, &mousePos[0], sizeof(float) * 2);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_PointerPositionLast)) {
            writeUniform(ubo, *m, &mousePosLast[0], sizeof(float) * 2);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_PointerState)) {
            writeUniform(ubo, *m, &pointerState[0], sizeof(float) * 4);
        }
        if (!prog->hasDefaultGScale) {
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Scale)) {
                const glm::vec2 v(1.0f, 1.0f);
                writeUniform(ubo, *m, &v[0], sizeof(float) * 2);
            }
        }
        if (!prog->hasDefaultGSensitivity) {
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Sensitivity)) {
                const float v = 1.0f;
                writeUniform(ubo, *m, &v, sizeof(float));
            }
        }
        if (!prog->hasDefaultGCenter) {
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Center)) {
                const float v = 0.3f;
                writeUniform(ubo, *m, &v, sizeof(float));
            }
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Screen)) {
            const glm::vec3 v((float)dst.width, (float)dst.height, (float)dst.height / std::max(1.0f, (float)dst.width));
            writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ViewProjectionMatrix)) {
            const glm::mat4 v = viewProjMatrix.value_or(glm::mat4(1.0f));
            writeUniform(ubo, *m, &v[0][0], sizeof(float) * 16);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_EyePosition)) {
            const glm::vec3 v = scene.cameraEye;
            writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
        }
        if (const auto* m = layout.find("g_Texture3MipMapInfo")) {
            const float v = textureMipMapInfoForSlot(3);
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Color4)) {
            // 乘入 objectAlpha 到 alpha 通道：某些 WE shader（如 genericimage4）
            // 只有 g_Color4 承载 alpha，没有单独的 g_Alpha / g_UserAlpha 读取。
            // 不乘则动画化的 alpha（如火焰 flipbook）不会可见。
            //
            // In premul mode the whole vec4 must scale — otherwise RGB stays
            // bright while only the alpha field shrinks, breaking
            // premul invariant downstream.
            glm::vec4 c4 = drawFoldObjectAlphaIntoColor4(
                objectColor4, objectAlpha, preserveStraightEffectSource);
            writeUniform(ubo, *m, &c4[0], sizeof(float) * 4);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_CompositeColor)) {
            const glm::vec3 v(objectColor4.x, objectColor4.y, objectColor4.z);
            writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_TexelSize)) {
            const glm::vec2 v(1.0f / std::max(1.0f, scene.orthoSize.x), 1.0f / std::max(1.0f, scene.orthoSize.y));
            writeUniform(ubo, *m, &v[0], sizeof(float) * 2);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_TexelSizeHalf)) {
            const glm::vec2 v(0.5f / std::max(1.0f, scene.orthoSize.x), 0.5f / std::max(1.0f, scene.orthoSize.y));
            writeUniform(ubo, *m, &v[0], sizeof(float) * 2);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Texture0Translation)) {
            const glm::vec2 v = activeSpritesheetUv
                ? glm::vec2(activeSpritesheetUv->u0, activeSpritesheetUv->v0)
                : glm::vec2(0.0f, 0.0f);
            writeUniform(ubo, *m, &v[0], sizeof(float) * 2);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Texture0Rotation)) {
            const glm::vec4 v = activeSpritesheetUv
                ? glm::vec4(activeSpritesheetUv->du, 0.0f, 0.0f, activeSpritesheetUv->dv)
                : glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            writeUniform(ubo, *m, &v[0], sizeof(float) * 4);
        }
        for (int i = 0; i < 16; ++i) {
            const auto slot = (Metal::BuiltinSlot)((int)Metal::BuiltinSlot::g_TextureResolution_0 + i);
            if (const auto* m = layout.findBuiltin(slot)) {
                const glm::vec4& r = textureResolutionForSlot(i);
                writeUniform(ubo, *m, &r[0], sizeof(float) * 4);
            }
        }
        // Note: g_Bones is handled as a separate buffer binding below, not via UBO.
    };

    applyUniformDefaults(prog->vsUniforms, vsUBO);
    applyUniformDefaults(prog->fsUniforms, fsUBO);

    applyBuiltins(prog->vsUniforms, vsUBO);
    applyBuiltins(prog->fsUniforms, fsUBO);

    const bool scalesTextureSpaceStrength =
        shaderBase == "effects/waterwaves" ||
        shaderBase == "effects/shake";
    const float textureSpaceStrengthScale =
        (scalesTextureSpaceStrength && textureSpaceStrengthScaleOverride > 0.0f)
            ? std::clamp(textureSpaceStrengthScaleOverride, 0.05f, 1.0f)
            : 1.0f;
    const float waterwavesStrengthScale =
        shaderBase == "effects/waterwaves" ? textureSpaceStrengthScale : 1.0f;
    const float shakeStrengthScale =
        shaderBase == "effects/shake" ? textureSpaceStrengthScale : 1.0f;
    // Diagnostic-only until the D3D lightshafts cbuffer/blend semantics are confirmed.
    static const float kLightshaftsRenderingIntensityEnvScale =
        drawEnvFloatClamped("SCENE_LIGHTSHAFT_RENDERING_INTENSITY_SCALE", 1.0f, 0.05f, 4.0f);
    const bool scalesLightshaftsRenderingIntensity =
        shaderBase == "effects/lightshafts" &&
        kLightshaftsRenderingIntensityEnvScale != 1.0f &&
        drawComboEnabled(combos, "DIRECTDRAW") &&
        drawComboEnabled(combos, "RENDERING") &&
        !drawComboEnabled(combos, "RAYCORNER");
    const float lightshaftsRenderingIntensityScale =
        scalesLightshaftsRenderingIntensity ? kLightshaftsRenderingIntensityEnvScale : 1.0f;
    const bool isAutoSwayShader = drawIsAutoSwayShaderName(shaderBase);
    const bool remapsAutoSwaySpace =
        isAutoSwayShader &&
        textureSpacePositionScale.has_value() &&
        textureSpacePositionOffset.has_value();
    const float autoSwayScalarScale =
        isAutoSwayShader && textureSpaceScalarScale > 0.0f
            ? std::clamp(textureSpaceScalarScale, 0.05f, 1.0f)
            : 1.0f;

    auto isAutoSwayPositionUniform = [](const std::string& name) -> bool {
        return drawHasPrefixAndDigits(name, "g_SpinCenter") ||
               drawHasPrefixAndDigits(name, "g_Point");
    };
    auto isAutoSwaySizeUniform = [](const std::string& name) -> bool {
        return drawHasPrefixAndDigits(name, "g_Size");
    };
    auto remapAutoSwayPosition = [&](glm::vec2 v) -> glm::vec2 {
        if (!remapsAutoSwaySpace) return v;
        return glm::vec2(
            v.x * textureSpacePositionScale->x + textureSpacePositionOffset->x,
            v.y * textureSpacePositionScale->y + textureSpacePositionOffset->y);
    };
    auto remapAutoSwayUniforms = [&](const Metal::WEUniformLayout& layout,
                                     std::vector<uint8_t>& ubo) {
        if ((!remapsAutoSwaySpace && autoSwayScalarScale == 1.0f) || ubo.empty()) return;
        for (const auto& member : layout.members) {
            if (member.kind == Metal::WEUniformMember::Kind::Vec2 &&
                remapsAutoSwaySpace &&
                isAutoSwayPositionUniform(member.name)) {
                if ((size_t)member.offset + sizeof(float) * 2 > ubo.size()) continue;
                glm::vec2 v(0.0f);
                std::memcpy(&v[0], ubo.data() + member.offset, sizeof(float) * 2);
                v = remapAutoSwayPosition(v);
                std::memcpy(ubo.data() + member.offset, &v[0], sizeof(float) * 2);
            } else if (member.kind == Metal::WEUniformMember::Kind::Float &&
                       autoSwayScalarScale != 1.0f &&
                       isAutoSwaySizeUniform(member.name)) {
                if ((size_t)member.offset + sizeof(float) > ubo.size()) continue;
                float v = 0.0f;
                std::memcpy(&v, ubo.data() + member.offset, sizeof(float));
                v *= autoSwayScalarScale;
                std::memcpy(ubo.data() + member.offset, &v, sizeof(float));
            }
        }
    };

    auto floatFromMaterialSetting = [&](bool rad2deg,
                                        const WallpaperEngine::Data::Model::UserSettingUniquePtr& setting)
        -> std::optional<float> {
        auto v = floatFromSetting(setting);
        if (!v) return std::nullopt;
        if (rad2deg && setting && setting->property) {
            return *v * 0.017453292519943295f;
        }
        return v;
    };

    // Material constants -> uniforms mapping: resolve pass keys once per draw
    // against pipeline-reflected caches. Constants are appended before
    // overrideConstants so later writes keep the existing override-wins behavior.
    static constexpr uint32_t kNoMaterialPlainIndex = ~uint32_t{0};
    struct MappedMaterialConstant {
        const std::string* key = nullptr;
        const WallpaperEngine::Data::Model::UserSettingUniquePtr* setting = nullptr;
        bool rad2deg = false;
        const Metal::WEUniformMember* vsMember = nullptr;
        const Metal::WEUniformMember* fsMember = nullptr;
        uint32_t vsPlainUniformIndex = kNoMaterialPlainIndex;
        uint32_t fsPlainUniformIndex = kNoMaterialPlainIndex;
    };

    auto materialPlainIndex = [](const std::unordered_map<std::string, uint32_t>& indices,
                                 const std::string& key) -> uint32_t {
        const auto it = indices.find(key);
        return it == indices.end() ? kNoMaterialPlainIndex : it->second;
    };

    thread_local std::vector<MappedMaterialConstant> mappedMaterialConstants;
    mappedMaterialConstants.clear();
    const size_t materialConstantCount = pass.constants.size() + pass.overrideConstants.size();
    if (mappedMaterialConstants.capacity() < materialConstantCount) {
        mappedMaterialConstants.reserve(materialConstantCount);
    }
    auto appendMappedMaterialConstants = [&](const auto& constants) {
        for (const auto& [k, v] : constants) {
            mappedMaterialConstants.push_back(MappedMaterialConstant{
                &k,
                &v,
                prog->materialRad2DegKeys.find(k) != prog->materialRad2DegKeys.end(),
                prog->vsUniforms.findMaterial(k),
                prog->fsUniforms.findMaterial(k),
                materialPlainIndex(prog->vsMaterialPlainUniformIndices, k),
                materialPlainIndex(prog->fsMaterialPlainUniformIndices, k)});
        }
    };
    appendMappedMaterialConstants(pass.constants);
    appendMappedMaterialConstants(pass.overrideConstants);

    static const bool kWEConstantTrace = envFlag("SCENE_WE_CONSTANT_TRACE", false);
    if (kWEConstantTrace) {
        const char* shaderFilter = std::getenv("SCENE_WE_CONSTANT_TRACE_SHADER");
        const char* keyFilter = std::getenv("SCENE_WE_CONSTANT_TRACE_KEY");
        if (drawTraceFilterMatches(shaderFilter, shaderBase)) {
            for (const auto& c : mappedMaterialConstants) {
                if (!c.key || !drawTraceFilterMatches(keyFilter, *c.key)) continue;
                const std::string vsName = c.vsMember ? c.vsMember->name : std::string("-");
                const std::string fsName = c.fsMember ? c.fsMember->name : std::string("-");
                const std::string vsPlain = c.vsPlainUniformIndex == kNoMaterialPlainIndex
                    ? std::string("-")
                    : std::to_string(c.vsPlainUniformIndex);
                const std::string fsPlain = c.fsPlainUniformIndex == kNoMaterialPlainIndex
                    ? std::string("-")
                    : std::to_string(c.fsPlainUniformIndex);
                sLog.out("[WEConst] shader=", shaderBase,
                         " t=", timeSeconds,
                         " effect=", pass.effectInstanceId.value_or(-1),
                         " key=", *c.key,
                         " value=", c.setting ? drawSettingValueString(*c.setting) : std::string("(null)"),
                         " rad2deg=", c.rad2deg ? 1 : 0,
                         " vs=", vsName,
                         " fs=", fsName,
                         " vsPlain=", vsPlain,
                         " fsPlain=", fsPlain);
            }
        }
    }

    thread_local std::vector<const MappedMaterialConstant*> mappedVsPlainMaterialConstants;
    thread_local std::vector<const MappedMaterialConstant*> mappedFsPlainMaterialConstants;
    mappedVsPlainMaterialConstants.clear();
    mappedFsPlainMaterialConstants.clear();
    if (materialConstantCount > 0 &&
        (!prog->vsMaterialPlainUniformIndices.empty() || !prog->fsMaterialPlainUniformIndices.empty())) {
        mappedVsPlainMaterialConstants.assign(prog->vsPlainUniforms.size(), nullptr);
        mappedFsPlainMaterialConstants.assign(prog->fsPlainUniforms.size(), nullptr);
        for (const auto& c : mappedMaterialConstants) {
            if (c.setting &&
                c.vsPlainUniformIndex != kNoMaterialPlainIndex &&
                c.vsPlainUniformIndex < mappedVsPlainMaterialConstants.size()) {
                mappedVsPlainMaterialConstants[c.vsPlainUniformIndex] = &c;
            }
            if (c.setting &&
                c.fsPlainUniformIndex != kNoMaterialPlainIndex &&
                c.fsPlainUniformIndex < mappedFsPlainMaterialConstants.size()) {
                mappedFsPlainMaterialConstants[c.fsPlainUniformIndex] = &c;
            }
        }
    }

    // Material constants -> uniforms mapping: in exported shaders the uniform comments carry "material":"...".
    // We fill both constants and overrideConstants (override wins).
    auto fillConstants = [&](bool isVertexStage, std::vector<uint8_t>& ubo) {
        const Metal::WEUniformLayout& layout = isVertexStage ? prog->vsUniforms : prog->fsUniforms;
        auto writeMaterialMember = [&](const Metal::WEUniformMember* m, const MappedMaterialConstant& c) {
            if (!m) return;
            if (!c.setting) return;

            switch (m->kind) {
                case Metal::WEUniformMember::Kind::Float: {
                    if (auto v = floatFromMaterialSetting(c.rad2deg, *c.setting)) writeUniform(ubo, *m, &(*v), sizeof(float));
                } break;
                case Metal::WEUniformMember::Kind::Vec2: {
                    if (auto v = vec2FromSetting(*c.setting)) writeUniform(ubo, *m, &(*v)[0], sizeof(float) * 2);
                } break;
                case Metal::WEUniformMember::Kind::Vec3: {
                    if (auto v = vec3FromSetting(*c.setting)) writeUniform(ubo, *m, &(*v)[0], sizeof(float) * 3);
                } break;
                case Metal::WEUniformMember::Kind::Vec4: {
                    if (auto v = vec4FromSetting(*c.setting)) {
                        glm::vec4 out = *v;
                        if (m == layout.findBuiltin(Metal::BuiltinSlot::g_Color4)) {
                            out = drawFoldObjectAlphaIntoColor4(
                                out, objectAlpha, preserveStraightEffectSource);
                        }
                        writeUniform(ubo, *m, &out[0], sizeof(float) * 4);
                    }
                } break;
                default:
                    break;
            }
        };

        for (const auto& c : mappedMaterialConstants) {
            if (c.key && c.setting) writeMaterialMember(isVertexStage ? c.vsMember : c.fsMember, c);
        }
    };

    fillConstants(true, vsUBO);
    fillConstants(false, fsUBO);
    remapAutoSwayUniforms(prog->vsUniforms, vsUBO);
    remapAutoSwayUniforms(prog->fsUniforms, fsUBO);

    auto multiplyFloatUniform = [](const Metal::WEUniformLayout& layout,
                                   std::vector<uint8_t>& ubo,
                                   const char* uniformName,
                                   float scale) {
        if (scale == 1.0f || ubo.empty()) return;
        const auto* m = layout.find(uniformName);
        if (!m || m->kind != Metal::WEUniformMember::Kind::Float) return;
        if ((size_t)m->offset + sizeof(float) > ubo.size()) return;

        float v = 0.0f;
        std::memcpy(&v, ubo.data() + m->offset, sizeof(float));
        v *= scale;
        std::memcpy(ubo.data() + m->offset, &v, sizeof(float));
    };
    multiplyFloatUniform(prog->vsUniforms, vsUBO, "g_Strength", waterwavesStrengthScale);
    multiplyFloatUniform(prog->fsUniforms, fsUBO, "g_Strength", waterwavesStrengthScale);
    multiplyFloatUniform(prog->vsUniforms, vsUBO, "g_Amp", shakeStrengthScale);
    multiplyFloatUniform(prog->fsUniforms, fsUBO, "g_Amp", shakeStrengthScale);
    multiplyFloatUniform(prog->vsUniforms, vsUBO, "g_Intensity", lightshaftsRenderingIntensityScale);
    multiplyFloatUniform(prog->fsUniforms, fsUBO, "g_Intensity", lightshaftsRenderingIntensityScale);

    // Metal limits setVertexBytes/setFragmentBytes to 4096 bytes.
    // For large UBOs (e.g. many puppet bones), fall back to a managed buffer.
    static constexpr size_t kMetalInlineBytesLimit = 4096;
    if (!vsUBO.empty()) {
        if (vsUBO.size() <= kMetalInlineBytesLimit) {
            if (!bindings || shouldBindBytes(*bindings, true, prog->vsUniforms.mslBufferIndex, vsUBO.data(), vsUBO.size())) {
                [enc setVertexBytes:vsUBO.data() length:vsUBO.size() atIndex:prog->vsUniforms.mslBufferIndex];
            }
        } else {
            // Large UBO path: bypass shouldBindBytes (would FNV-hash the
            // entire buffer every frame).  Ring buffer offsets are
            // unique-per-allocation so identity comparison via
            // shouldBindVertexBuffer is sufficient.
            auto alloc = m_uniformRing ? m_uniformRing->allocate(vsUBO.size()) : Metal::UniformRing::Allocation{};
            if (alloc.valid()) {
                ::memcpy(alloc.ptr, vsUBO.data(), vsUBO.size());
                if (!bindings || shouldBindVertexBuffer(*bindings, prog->vsUniforms.mslBufferIndex, alloc.buffer, alloc.offset)) {
                    [enc setVertexBuffer:alloc.buffer offset:alloc.offset atIndex:prog->vsUniforms.mslBufferIndex];
                }
            } else {
                id<MTLBuffer> buf = [m_device newBufferWithBytes:vsUBO.data() length:vsUBO.size() options:MTLResourceStorageModeShared];
                [enc setVertexBuffer:buf offset:0 atIndex:prog->vsUniforms.mslBufferIndex];
            }
        }
    }
    if (!fsUBO.empty()) {
        if (fsUBO.size() <= kMetalInlineBytesLimit) {
            if (!bindings || shouldBindBytes(*bindings, false, prog->fsUniforms.mslBufferIndex, fsUBO.data(), fsUBO.size())) {
                [enc setFragmentBytes:fsUBO.data() length:fsUBO.size() atIndex:prog->fsUniforms.mslBufferIndex];
            }
        } else {
            auto alloc = m_uniformRing ? m_uniformRing->allocate(fsUBO.size()) : Metal::UniformRing::Allocation{};
            if (alloc.valid()) {
                ::memcpy(alloc.ptr, fsUBO.data(), fsUBO.size());
                if (!bindings || shouldBindFragmentBuffer(*bindings, prog->fsUniforms.mslBufferIndex, alloc.buffer, alloc.offset)) {
                    [enc setFragmentBuffer:alloc.buffer offset:alloc.offset atIndex:prog->fsUniforms.mslBufferIndex];
                }
            } else {
                id<MTLBuffer> buf = [m_device newBufferWithBytes:fsUBO.data() length:fsUBO.size() options:MTLResourceStorageModeShared];
                [enc setFragmentBuffer:buf offset:0 atIndex:prog->fsUniforms.mslBufferIndex];
            }
        }
    }

    auto writePlainUniform = [&](const Metal::WEPlainUniform& u,
                                 bool isVertexStage,
                                 uint32_t plainUniformIndex) {
        const bool overlapsPackedUBO =
            (isVertexStage && !vsUBO.empty() && u.mslBufferIndex == prog->vsUniforms.mslBufferIndex) ||
            (!isVertexStage && !fsUBO.empty() && u.mslBufferIndex == prog->fsUniforms.mslBufferIndex);
        if (overlapsPackedUBO) return;

        auto& buf = prepareZeroedScratch(m_plainUniformScratch, u.byteSize);

        auto write = [&](const void* data, size_t len) {
            if (len > buf.size()) len = buf.size();
            ::memcpy(buf.data(), data, len);
        };

        if (u.role == Metal::WEPlainUniform::Role::BonesAlpha) {
            const size_t floatCount = buf.size() / sizeof(float);
            float* out = reinterpret_cast<float*>(buf.data());
            std::fill(out, out + floatCount, 1.0f);
            if (m_activePuppetSkinning && !m_activePuppetSkinning->boneAlphas.empty()) {
                const size_t n = std::min(floatCount, m_activePuppetSkinning->boneAlphas.size());
                ::memcpy(out, m_activePuppetSkinning->boneAlphas.data(), n * sizeof(float));
            }
        }

        auto writeAudioPlain = [&](const float* values, size_t count) -> bool {
            if (values == nullptr || count == 0) return false;
            write(values, std::min(buf.size(), count * sizeof(float)));
            return true;
        };
        auto writeVec4Plain = [&](const std::vector<glm::vec4>& values) -> bool {
            if (values.empty()) return false;
            write(values.data(), std::min(buf.size(), values.size() * sizeof(glm::vec4)));
            return true;
        };
        auto writeMat4Plain = [&](const std::vector<glm::mat4>& values) -> bool {
            if (values.empty()) return false;
            write(values.data(), std::min(buf.size(), values.size() * sizeof(glm::mat4)));
            return true;
        };
        switch (u.builtinSlot) {
            case Metal::BuiltinSlot::g_AudioSpectrum16Left:
            case Metal::BuiltinSlot::g_AudioSpectrum16Right:
                (void)writeAudioPlain(scene.audio.spectrum16.data(), scene.audio.spectrum16.size());
                break;
            case Metal::BuiltinSlot::g_AudioSpectrum32Left:
            case Metal::BuiltinSlot::g_AudioSpectrum32Right:
                (void)writeAudioPlain(scene.audio.spectrum32.data(), scene.audio.spectrum32.size());
                break;
            case Metal::BuiltinSlot::g_AudioSpectrum64Left:
            case Metal::BuiltinSlot::g_AudioSpectrum64Right:
                (void)writeAudioPlain(scene.audio.spectrum64.data(), scene.audio.spectrum64.size());
                break;
            default:
                break;
        }

        if (u.hasDefaultValues && !u.defaultValues.empty()) {
            const auto& vals = u.defaultValues;
            switch (u.kind) {
                case Metal::WEUniformMember::Kind::Float: {
                    const float v = vals[0];
                    write(&v, sizeof(float));
                } break;
                case Metal::WEUniformMember::Kind::Int:
                case Metal::WEUniformMember::Kind::Bool: {
                    const int v = (int)vals[0];
                    write(&v, sizeof(int));
                } break;
                case Metal::WEUniformMember::Kind::Vec2: {
                    const float v[2] = {vals[0], vals.size() > 1 ? vals[1] : 0.0f};
                    write(v, sizeof(float) * 2);
                } break;
                case Metal::WEUniformMember::Kind::Vec3: {
                    const float v[3] = {vals[0], vals.size() > 1 ? vals[1] : 0.0f, vals.size() > 2 ? vals[2] : 0.0f};
                    write(v, sizeof(float) * 3);
                } break;
                case Metal::WEUniformMember::Kind::Vec4: {
                    const float v[4] = {vals[0], vals.size() > 1 ? vals[1] : 0.0f, vals.size() > 2 ? vals[2] : 0.0f, vals.size() > 3 ? vals[3] : 0.0f};
                    write(v, sizeof(float) * 4);
                } break;
                default:
                    break;
            }
        }

        // Builtins
        switch (u.builtinSlot) {
            case Metal::BuiltinSlot::g_Time: {
                if (u.kind == Metal::WEUniformMember::Kind::Float) {
                    const float v = shaderTimeSeconds;
                    static const bool kLightshaftsUniformTrace =
                        envFlag("SCENE_LIGHTSHAFT_UNIFORM_TRACE", false);
                    if (kLightshaftsUniformTrace &&
                        shaderBase.find("lightshafts") != std::string::npos) {
                        static int s_traceCount = 0;
                        if (s_traceCount++ < 16) {
                            sLog.out("[LightshaftsUniform] shader=", shaderBase,
                                     " stage=", isVertexStage ? "vs" : "fs",
                                     " slot=", (int)u.mslBufferIndex,
                                     " time=", v,
                                     " sceneTime=", timeSeconds,
                                     " override=", overridesLightshaftsShaderTime ? 1 : 0);
                        }
                    }
                    write(&v, sizeof(float));
                }
            } break;
            case Metal::BuiltinSlot::g_Frametime: {
                if (u.kind == Metal::WEUniformMember::Kind::Float) {
                    const float v = std::max(0.0f, motionDeltaTime);
                    write(&v, sizeof(float));
                }
            } break;
            case Metal::BuiltinSlot::g_Daytime: {
                if (u.kind == Metal::WEUniformMember::Kind::Float) {
                    const float v = sceneDaytimeFraction(timeSeconds);
                    write(&v, sizeof(float));
                }
            } break;
            case Metal::BuiltinSlot::g_MotionDeltaTime: {
                if (u.kind == Metal::WEUniformMember::Kind::Float) {
                    const float v = std::max(0.0f, motionDeltaTime);
                    write(&v, sizeof(float));
                }
            } break;
            case Metal::BuiltinSlot::g_ModelViewProjectionMatrix: {
                if (u.kind == Metal::WEUniformMember::Kind::Mat4) {
                    const glm::mat4 v = modelViewProjMatrix.value_or(glm::mat4(1.0f));
                    write(&v[0][0], sizeof(float) * 16);
                }
            } break;
            case Metal::BuiltinSlot::g_ModelViewProjectionMatrixInverse: {
                if (u.kind == Metal::WEUniformMember::Kind::Mat4) {
                    const glm::mat4 v = modelViewProjMatrix.has_value() ? glm::inverse(*modelViewProjMatrix) : glm::mat4(1.0f);
                    write(&v[0][0], sizeof(float) * 16);
                }
            } break;
            case Metal::BuiltinSlot::g_ModelMatrix: {
                if (u.kind == Metal::WEUniformMember::Kind::Mat4) {
                    const glm::mat4 v = modelMatrix.value_or(glm::mat4(1.0f));
                    write(&v[0][0], sizeof(float) * 16);
                }
            } break;
            case Metal::BuiltinSlot::g_ModelMatrixInverse: {
                if (u.kind == Metal::WEUniformMember::Kind::Mat4) {
                    const glm::mat4 v = modelMatrix.has_value() ? glm::inverse(*modelMatrix) : glm::mat4(1.0f);
                    write(&v[0][0], sizeof(float) * 16);
                }
            } break;
            case Metal::BuiltinSlot::g_ViewProjectionMatrix: {
                if (u.kind == Metal::WEUniformMember::Kind::Mat4) {
                    const glm::mat4 v = viewProjMatrix.value_or(glm::mat4(1.0f));
                    write(&v[0][0], sizeof(float) * 16);
                }
            } break;
            case Metal::BuiltinSlot::g_EyePosition: {
                if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                    const glm::vec3 v = scene.cameraEye;
                    write(&v[0], sizeof(float) * 3);
                }
            } break;
            case Metal::BuiltinSlot::g_EffectTextureProjectionMatrix: {
                if (u.kind == Metal::WEUniformMember::Kind::Mat4) {
                    write(&effectTexProjection[0][0], sizeof(float) * 16);
                }
            } break;
            case Metal::BuiltinSlot::g_EffectTextureProjectionMatrixInverse: {
                if (u.kind == Metal::WEUniformMember::Kind::Mat4) {
                    write(&effectTexProjectionInverse[0][0], sizeof(float) * 16);
                }
            } break;
            case Metal::BuiltinSlot::g_Brightness: {
                if (u.kind == Metal::WEUniformMember::Kind::Float) {
                    const float v = 1.0f;
                    write(&v, sizeof(float));
                }
            } break;
            case Metal::BuiltinSlot::g_UserAlpha:
            case Metal::BuiltinSlot::g_Alpha: {
                if (u.kind == Metal::WEUniformMember::Kind::Float) {
                    const float v = objectAlpha;
                    write(&v, sizeof(float));
                }
            } break;
            case Metal::BuiltinSlot::g_Color: {
                if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                    const glm::vec3 v(objectColor4.x, objectColor4.y, objectColor4.z);
                    write(&v[0], sizeof(float) * 3);
                }
            } break;
            case Metal::BuiltinSlot::g_Color4: {
                if (u.kind == Metal::WEUniformMember::Kind::Vec4) {
                    glm::vec4 c4 = drawFoldObjectAlphaIntoColor4(
                        objectColor4, objectAlpha, preserveStraightEffectSource);
                    write(&c4[0], sizeof(float) * 4);
                }
            } break;
            case Metal::BuiltinSlot::g_CompositeColor: {
                if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                    const glm::vec3 v(objectColor4.x, objectColor4.y, objectColor4.z);
                    write(&v[0], sizeof(float) * 3);
                }
            } break;
            case Metal::BuiltinSlot::g_ParallaxPosition: {
                if (u.kind == Metal::WEUniformMember::Kind::Vec2) {
                    // Mirror of layout-path branch: g_ParallaxPosition = 0.5 + disp
                    // (real-WE range [0.5-m/2, 0.5+m/2]).  Must NOT divide by m or
                    // the depthparallax shift becomes 1/m× larger than per-object
                    // quad translation.
                    static const int kDepthParallaxMode = []() {
                        const char* s = std::getenv("SCENE_DEPTHPARALLAX");
                        if (!s || !*s) return 1;  // default: smoothed disp (shader active)
                        if (std::string_view(s) == "0") return 0;
                        if (std::string_view(s) == "raw") return 2;
                        return 1;
                    }();
                    glm::vec2 v(0.5f, 0.5f);
                    if (kDepthParallaxMode == 1) {
                        v = glm::vec2(
                            std::clamp(scene.parallaxDisplacement.x + 0.5f, 0.0f, 1.0f),
                            std::clamp(scene.parallaxDisplacement.y + 0.5f, 0.0f, 1.0f));
                    } else if (kDepthParallaxMode == 2) {
                        v = scene.mousePos01.value_or(glm::vec2(0.5f, 0.5f));
                    }
                    write(&v[0], sizeof(float) * 2);
                }
            } break;
            case Metal::BuiltinSlot::g_PointerPosition: {
                if (u.kind == Metal::WEUniformMember::Kind::Vec2) {
                    write(&mousePos[0], sizeof(float) * 2);
                }
            } break;
            case Metal::BuiltinSlot::g_PointerPositionLast: {
                if (u.kind == Metal::WEUniformMember::Kind::Vec2) {
                    write(&mousePosLast[0], sizeof(float) * 2);
                }
            } break;
            case Metal::BuiltinSlot::g_PointerState: {
                if (u.kind == Metal::WEUniformMember::Kind::Vec4) {
                    write(&pointerState[0], sizeof(float) * 4);
                }
            } break;
            case Metal::BuiltinSlot::g_TexelSize: {
                if (u.kind == Metal::WEUniformMember::Kind::Vec2) {
                    const glm::vec2 v(1.0f / std::max(1.0f, scene.orthoSize.x), 1.0f / std::max(1.0f, scene.orthoSize.y));
                    write(&v[0], sizeof(float) * 2);
                }
            } break;
            case Metal::BuiltinSlot::g_TexelSizeHalf: {
                if (u.kind == Metal::WEUniformMember::Kind::Vec2) {
                    const glm::vec2 v(0.5f / std::max(1.0f, scene.orthoSize.x), 0.5f / std::max(1.0f, scene.orthoSize.y));
                    write(&v[0], sizeof(float) * 2);
                }
            } break;
            case Metal::BuiltinSlot::g_Texture0Translation: {
                if (u.kind == Metal::WEUniformMember::Kind::Vec2) {
                    const glm::vec2 v = activeSpritesheetUv
                        ? glm::vec2(activeSpritesheetUv->u0, activeSpritesheetUv->v0)
                        : glm::vec2(0.0f, 0.0f);
                    write(&v[0], sizeof(float) * 2);
                }
            } break;
            case Metal::BuiltinSlot::g_Texture0Rotation: {
                if (u.kind == Metal::WEUniformMember::Kind::Vec4) {
                    const glm::vec4 v = activeSpritesheetUv
                        ? glm::vec4(activeSpritesheetUv->du, 0.0f, 0.0f, activeSpritesheetUv->dv)
                        : glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
                    write(&v[0], sizeof(float) * 4);
                }
            } break;
            case Metal::BuiltinSlot::g_Screen: {
                if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                    const glm::vec3 v((float)dst.width, (float)dst.height, (float)dst.height / std::max(1.0f, (float)dst.width));
                    write(&v[0], sizeof(float) * 3);
                }
            } break;
            case Metal::BuiltinSlot::g_LightAmbientColor: {
                if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                    write(&scene.lightAmbient[0], sizeof(float) * 3);
                }
            } break;
            case Metal::BuiltinSlot::g_LightSkylightColor: {
                if (u.kind == Metal::WEUniformMember::Kind::Vec3) {
                    write(&scene.lightSkylight[0], sizeof(float) * 3);
                }
            } break;
            case Metal::BuiltinSlot::g_LPoint_Color:
                (void)writeVec4Plain(m_activeSceneLights.pointColor);
                break;
            case Metal::BuiltinSlot::g_LPoint_Origin:
                (void)writeVec4Plain(m_activeSceneLights.pointOrigin);
                break;
            case Metal::BuiltinSlot::g_LSpot_Color:
                (void)writeVec4Plain(m_activeSceneLights.spotColor);
                break;
            case Metal::BuiltinSlot::g_LSpot_Origin:
                (void)writeVec4Plain(m_activeSceneLights.spotOrigin);
                break;
            case Metal::BuiltinSlot::g_LSpot_Direction:
                (void)writeVec4Plain(m_activeSceneLights.spotDirection);
                break;
            case Metal::BuiltinSlot::g_LTube_Color:
                (void)writeVec4Plain(m_activeSceneLights.tubeColor);
                break;
            case Metal::BuiltinSlot::g_LTube_OriginA:
                (void)writeVec4Plain(m_activeSceneLights.tubeOriginA);
                break;
            case Metal::BuiltinSlot::g_LTube_OriginB:
                (void)writeVec4Plain(m_activeSceneLights.tubeOriginB);
                break;
            case Metal::BuiltinSlot::g_LDirectional_Color:
                (void)writeVec4Plain(m_activeSceneLights.directionalColor);
                break;
            case Metal::BuiltinSlot::g_LDirectional_Direction:
                (void)writeVec4Plain(m_activeSceneLights.directionalDirection);
                break;
            case Metal::BuiltinSlot::g_LFeature_ShadowProjection:
                (void)writeMat4Plain(m_activeSceneLights.shadowProjection);
                break;
            case Metal::BuiltinSlot::g_LFeature_ShadowProjectionTransform:
                (void)writeVec4Plain(m_activeSceneLights.shadowProjectionTransform);
                break;
            case Metal::BuiltinSlot::g_Texture6Texel:
                if (u.kind == Metal::WEUniformMember::Kind::Vec4 &&
                    m_activeSceneLights.directionalShadowAtlas) {
                    const float width = std::max<float>(
                        1.0f, (float)m_activeSceneLights.directionalShadowAtlas.width);
                    const float height = std::max<float>(
                        1.0f, (float)m_activeSceneLights.directionalShadowAtlas.height);
                    const glm::vec4 texel(1.0f / width, 1.0f / height, width, height);
                    write(&texel[0], sizeof(texel));
                }
                break;
            default:
                break;
        }

        if (u.textureResolutionSlot >= 0 &&
            u.kind == Metal::WEUniformMember::Kind::Vec4) {
            const int i = (int)u.textureResolutionSlot;
            const glm::vec4& r = textureResolutionForSlot(i);
            write(&r[0], sizeof(float) * 4);
        }
        if (u.name == "g_Texture3MipMapInfo" &&
            u.kind == Metal::WEUniformMember::Kind::Float) {
            const float v = textureMipMapInfoForSlot(3);
            write(&v, sizeof(float));
        }

        auto applySetting = [&](bool rad2deg,
                                const WallpaperEngine::Data::Model::UserSettingUniquePtr& setting) {
            switch (u.kind) {
                case Metal::WEUniformMember::Kind::Float: {
                    if (auto v = floatFromMaterialSetting(rad2deg, setting)) write(&(*v), sizeof(float));
                } break;
                case Metal::WEUniformMember::Kind::Vec2: {
                    if (auto v = vec2FromSetting(setting)) write(&(*v)[0], sizeof(float) * 2);
                } break;
                case Metal::WEUniformMember::Kind::Vec3: {
                    if (auto v = vec3FromSetting(setting)) write(&(*v)[0], sizeof(float) * 3);
                } break;
                case Metal::WEUniformMember::Kind::Vec4: {
                    if (auto v = vec4FromSetting(setting)) {
                        glm::vec4 out = *v;
                        if (u.builtinSlot == Metal::BuiltinSlot::g_Color4) {
                            out = drawFoldObjectAlphaIntoColor4(
                                out, objectAlpha, preserveStraightEffectSource);
                        }
                        write(&out[0], sizeof(float) * 4);
                    }
                } break;
                default:
                    break;
            }
        };

        const MappedMaterialConstant* plainMaterialConstant = nullptr;
        if (isVertexStage) {
            if (plainUniformIndex < mappedVsPlainMaterialConstants.size()) {
                plainMaterialConstant = mappedVsPlainMaterialConstants[plainUniformIndex];
            }
        } else if (plainUniformIndex < mappedFsPlainMaterialConstants.size()) {
            plainMaterialConstant = mappedFsPlainMaterialConstants[plainUniformIndex];
        }
        if (plainMaterialConstant && plainMaterialConstant->setting) {
            applySetting(plainMaterialConstant->rad2deg, *plainMaterialConstant->setting);
        }

        if (u.role == Metal::WEPlainUniform::Role::Strength &&
            u.kind == Metal::WEUniformMember::Kind::Float &&
            waterwavesStrengthScale != 1.0f) {
            float fv = 0.0f;
            std::memcpy(&fv, buf.data(), sizeof(float));
            fv *= waterwavesStrengthScale;
            std::memcpy(buf.data(), &fv, sizeof(float));
        }
        if (u.role == Metal::WEPlainUniform::Role::Amp &&
            u.kind == Metal::WEUniformMember::Kind::Float &&
            shakeStrengthScale != 1.0f) {
            float fv = 0.0f;
            std::memcpy(&fv, buf.data(), sizeof(float));
            fv *= shakeStrengthScale;
            std::memcpy(buf.data(), &fv, sizeof(float));
        }
        if (u.name == "g_Intensity" &&
            u.kind == Metal::WEUniformMember::Kind::Float &&
            lightshaftsRenderingIntensityScale != 1.0f) {
            float fv = 0.0f;
            std::memcpy(&fv, buf.data(), sizeof(float));
            fv *= lightshaftsRenderingIntensityScale;
            std::memcpy(buf.data(), &fv, sizeof(float));
        }
        if (u.kind == Metal::WEUniformMember::Kind::Vec2 &&
            remapsAutoSwaySpace &&
            u.role == Metal::WEPlainUniform::Role::AutoSwayPosition) {
            glm::vec2 v(0.0f);
            std::memcpy(&v[0], buf.data(), std::min(buf.size(), sizeof(float) * 2));
            v = remapAutoSwayPosition(v);
            std::memcpy(buf.data(), &v[0], std::min(buf.size(), sizeof(float) * 2));
        }
        if (u.kind == Metal::WEUniformMember::Kind::Float &&
            autoSwayScalarScale != 1.0f &&
            u.role == Metal::WEPlainUniform::Role::AutoSwaySize) {
            float fv = 0.0f;
            std::memcpy(&fv, buf.data(), std::min(buf.size(), sizeof(float)));
            fv *= autoSwayScalarScale;
            std::memcpy(buf.data(), &fv, std::min(buf.size(), sizeof(float)));
        }

        // SCENE_WAVE_AMP_BOOST=<float> multiplies shake/waterflow strength
        // uniforms (g_Amp, g_FlowAmp) for visual debugging.
        // SCENE_WAVE_SHAKE_BOOST and SCENE_WAVE_FLOW_BOOST allow targeting
        // each independently for diagnosing artifacts (e.g. set FLOW=0 to
        // see if dark bands come from waterflow vs shake).
        static const float kWaveAmpBoost = []() {
            const char* s = ::getenv("SCENE_WAVE_AMP_BOOST");
            if (!s || !s[0]) return 1.0f;
            try { return std::stof(std::string(s)); } catch (...) { return 1.0f; }
        }();
        static const float kShakeBoost = []() {
            const char* s = ::getenv("SCENE_WAVE_SHAKE_BOOST");
            if (!s || !s[0]) return 1.0f;
            try { return std::stof(std::string(s)); } catch (...) { return 1.0f; }
        }();
        static const float kFlowBoost = []() {
            const char* s = ::getenv("SCENE_WAVE_FLOW_BOOST");
            if (!s || !s[0]) return 1.0f;
            try { return std::stof(std::string(s)); } catch (...) { return 1.0f; }
        }();
        if (u.kind == Metal::WEUniformMember::Kind::Float) {
            float scale = 1.0f;
            if (u.role == Metal::WEPlainUniform::Role::Amp) scale = kWaveAmpBoost * kShakeBoost;
            else if (u.role == Metal::WEPlainUniform::Role::FlowAmp) scale = kWaveAmpBoost * kFlowBoost;
            if (scale != 1.0f) {
                float fv = 0;
                std::memcpy(&fv, buf.data(), sizeof(float));
                fv *= scale;
                std::memcpy(buf.data(), &fv, sizeof(float));
            }
        }

        // Bind the buffer even if value remains zero; Metal validation requires it.
        if (isVertexStage) {
            if (!bindings || shouldBindBytes(*bindings, true, u.mslBufferIndex, buf.data(), buf.size())) {
                [enc setVertexBytes:buf.data() length:buf.size() atIndex:u.mslBufferIndex];
            }
        } else {
            if (!bindings || shouldBindBytes(*bindings, false, u.mslBufferIndex, buf.data(), buf.size())) {
                [enc setFragmentBytes:buf.data() length:buf.size() atIndex:u.mslBufferIndex];
            }
        }
    };

    for (uint32_t i = 0; i < prog->vsPlainUniforms.size(); ++i) {
        const auto& u = prog->vsPlainUniforms[i];
        // Skip bone matrix arrays — handled separately via dedicated buffer bindings below.
        if (u.role == Metal::WEPlainUniform::Role::Bones ||
            u.role == Metal::WEPlainUniform::Role::PreviousBones) continue;
        writePlainUniform(u, true, i);
    }
    for (uint32_t i = 0; i < prog->fsPlainUniforms.size(); ++i) {
        writePlainUniform(prog->fsPlainUniforms[i], false, i);
    }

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
    if (!prog->fsTextureBindings.empty()) {
        bool hasSlot0 = false;
        for (const uint8_t b : prog->fsTextureBindings) {
            if (b == 0) hasSlot0 = true;
            const bool isPreviousMotionBinding =
                hasMotionOutput &&
                prog->previousMotionTextureBinding >= 0 &&
                b == static_cast<uint8_t>(prog->previousMotionTextureBinding);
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

    auto bindSkinningMatrixBuffer = [&](const std::vector<float>& matrices,
                                        int32_t bufferIndex,
                                        uint32_t bufferSize) {
        if (bufferIndex < 0 || matrices.empty() || bufferSize == 0) return;
        const size_t boneBytes = matrices.size() * sizeof(float);
        const size_t needed = std::min(boneBytes, (size_t)bufferSize);
        if (needed > 0) {
            if (needed <= kMetalInlineBytesLimit) {
                [enc setVertexBytes:matrices.data()
                             length:needed
                            atIndex:(NSUInteger)bufferIndex];
            } else {
                auto alloc = m_uniformRing ? m_uniformRing->allocate(needed) : Metal::UniformRing::Allocation{};
                if (alloc.valid()) {
                    ::memcpy(alloc.ptr, matrices.data(), needed);
                    if (!bindings || shouldBindVertexBuffer(*bindings, (uint32_t)bufferIndex, alloc.buffer, alloc.offset)) {
                        [enc setVertexBuffer:alloc.buffer offset:alloc.offset atIndex:(NSUInteger)bufferIndex];
                    }
                } else {
                    id<MTLBuffer> buf = [m_device newBufferWithBytes:matrices.data()
                                                             length:needed
                                                            options:MTLResourceStorageModeShared];
                    [enc setVertexBuffer:buf offset:0 atIndex:(NSUInteger)bufferIndex];
                }
            }
        }
    };

    // Bind puppet bone transforms to dedicated buffers if the pipeline has skinning.
    if (pipelineHasSkinning && m_activePuppetSkinning && m_activePuppetSkinning->boneCount > 0) {
        bindSkinningMatrixBuffer(m_activePuppetSkinning->boneMatrices,
                                 prog->bonesBufferIndex,
                                 prog->bonesBufferSize);
        const std::vector<float>& previousDefault =
            m_activePuppetSkinning->previousBoneMatrices.empty()
                ? m_activePuppetSkinning->boneMatrices
                : m_activePuppetSkinning->previousBoneMatrices;
        bindSkinningMatrixBuffer(previousDefault,
                                 prog->previousBonesBufferIndex,
                                 prog->previousBonesBufferSize);
    }
    if (m_activeModelDraw && m_activeModelDraw->indexBuffer && m_activeModelDraw->indexCount > 0) {
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                         indexCount:m_activeModelDraw->indexCount
                          indexType:MTLIndexTypeUInt32
                        indexBuffer:m_activeModelDraw->indexBuffer
                  indexBufferOffset:0];
        return true;
    }

    // Puppet skinning meshes may have more than 6 vertices (subdivided mesh).
    const NSUInteger vertexCount = (pipelineHasSkinning && m_activePuppetSkinning && m_activePuppetSkinning->hasVertices())
        ? (NSUInteger)m_activePuppetSkinning->selectedCount()
        : 6;
    const MTLPrimitiveType primitiveType =
        (pipelineHasSkinning && m_activePuppetSkinning &&
         m_activePuppetSkinning->triangleStrip)
            ? MTLPrimitiveTypeTriangleStrip
            : MTLPrimitiveTypeTriangle;
    [enc drawPrimitives:primitiveType vertexStart:0 vertexCount:vertexCount];
    return true;
}

bool SceneRenderer::drawWEFullscreen(id<MTLCommandBuffer> cmd,
                                    WallpaperEngine::Assets::AssetLocator& assets,
                                    SceneRuntime& scene,
                                    const ScenePass& pass,
                                    id<MTLTexture> dst,
                                    const std::array<id<MTLTexture>, 16>& textures,
                                    const std::array<std::string, 16>* textureNames,
                                    const std::array<id<MTLSamplerState>, 16>& samplers,
                                    const std::map<std::string, int>& combos,
                                    std::optional<uint8_t> blendModeOverride,
                                    float objectAlpha,
                                    const glm::vec4& objectColor4,
                                    std::optional<glm::mat4> modelMatrix,
                                    std::optional<glm::mat4> viewProjMatrix,
                                    std::optional<glm::mat4> modelViewProjMatrix,
                                    std::optional<MTLScissorRect> scissor,
                                    std::optional<vector_float2> uvScale,
                                    std::optional<vector_float2> uvOffset,
                                    WEQuadSpace quadSpace,
                                    std::optional<std::array<WEQuadVertex, 6>> customVertices,
                                    bool preserveDestination,
                                    bool destinationKnownEmpty,
                                    float timeSeconds,
		                            EncoderBoundaryStats* boundaryStats,
		                            StandaloneEncoderSource source,
		                std::optional<MTLClearColor> clearColor,
	                                    std::optional<MTLColorWriteMask> writeMaskOverride,
		                                    id<MTLTexture> resolveDst,
		                                    id<MTLTexture> motionDst,
		                                    float motionDeltaTime,
		                                    id<MTLTexture> previousMotionTexture,
		                                    id<MTLTexture> motionCoverageDst,
		                                    const Metal::WEPipeline* motionPreflightPipeline,
		                                    bool motionStoreDontCare,
		                                    std::optional<glm::mat4> effectTextureProjectionMatrix,
		                const SceneObject* gpuProfileObject,
		                const std::string* gpuProfileDstName,
		                bool preserveMotionAttachments) {
    if (!m_we || !dst || !textures[0] || !m_fullscreenVB) return false;

    const uint8_t sampleCount = (uint8_t)std::max<NSUInteger>(1u, dst.sampleCount);
    uint8_t blendMode = blendModeOverride.has_value() ? *blendModeOverride : (uint8_t)pass.blending;
    if (WE::premulAlphaEnabled() &&
        blendMode == (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent &&
        textureNames && !(*textureNames)[0].empty()) {
        if (m_textures.requiresStraightAlphaBlend((*textureNames)[0])) {
            blendMode = Metal::kWEBlendModeStraightTranslucent;
        }
    }
    const bool hasSceneLightCombos =
        !m_activeSceneLights.pointColor.empty() ||
        !m_activeSceneLights.spotColor.empty() ||
        !m_activeSceneLights.tubeColor.empty() ||
        !m_activeSceneLights.directionalColor.empty();
    std::map<std::string, int> preflightCombosWithLights;
    const std::map<std::string, int>* preflightCombosPtr = &combos;
    if (hasSceneLightCombos) {
        preflightCombosWithLights = combos;
        if (!m_activeSceneLights.pointColor.empty()) {
            preflightCombosWithLights["LIGHTS_POINT"] = (int)m_activeSceneLights.pointColor.size();
        }
        if (!m_activeSceneLights.spotColor.empty()) {
            preflightCombosWithLights["LIGHTS_SPOT"] = (int)m_activeSceneLights.spotColor.size();
        }
        if (!m_activeSceneLights.tubeColor.empty()) {
            preflightCombosWithLights["LIGHTS_TUBE"] = (int)m_activeSceneLights.tubeColor.size();
        }
        if (!m_activeSceneLights.directionalColor.empty()) {
            preflightCombosWithLights["LIGHTS_DIRECTIONAL"] = (int)m_activeSceneLights.directionalColor.size();
        }
        preflightCombosPtr = &preflightCombosWithLights;
    }
    auto motionTargetCompatible = [](id<MTLTexture> color, id<MTLTexture> motion) -> bool {
        return color && motion &&
               color.width == motion.width &&
               color.height == motion.height &&
               color.sampleCount == motion.sampleCount &&
               motion.pixelFormat == MTLPixelFormatRG16Float;
    };
    auto motionCoverageTargetCompatible = [](id<MTLTexture> color, id<MTLTexture> coverage) -> bool {
        return color && coverage &&
               color.width == coverage.width &&
               color.height == coverage.height &&
               color.sampleCount == coverage.sampleCount &&
               coverage.pixelFormat == MTLPixelFormatR8Unorm;
    };
    const bool motionTargetAvailable = motionTargetCompatible(dst, motionDst);
    const bool motionCoverageTargetAvailable =
        motionTargetAvailable && motionCoverageTargetCompatible(dst, motionCoverageDst);
    const bool reuseMotionPreflight =
        envFlag("SCENE_SHADER_MOTION_PREFLIGHT_REUSE", false);
    const Metal::WEPipeline* motionPreflight = nullptr;
    if (motionTargetAvailable) {
        const bool canUseMotionPreflight =
            reuseMotionPreflight &&
            motionPreflightPipeline &&
            motionPreflightPipeline->ok &&
            motionPreflightPipeline->pso &&
            motionPreflightPipeline->writesMotionOutput &&
            (!motionPreflightPipeline->writesMotionCoverageOutput ||
             motionCoverageTargetAvailable);
        motionPreflight = canUseMotionPreflight
            ? motionPreflightPipeline
            : m_we->get(pass.shaderName, *preflightCombosPtr, assets,
                        dst.pixelFormat, blendMode, writeMaskOverride,
                        -1, sampleCount, true, motionCoverageTargetAvailable);
    }
    const bool useMotionOutput =
        motionPreflight && motionPreflight->ok && motionPreflight->pso &&
        motionPreflight->writesMotionOutput;
    const bool useMotionCoverageOutput =
        useMotionOutput &&
        motionCoverageTargetAvailable &&
        motionPreflight->writesMotionCoverageOutput;
    if (motionPreflight && motionPreflight->ok && !useMotionOutput &&
        motionPreflight->temporalUnsafeWithoutMotion) {
        m_shaderMotionUnsupportedTemporalThisFrame = true;
        static std::unordered_set<std::string> s_loggedTemporalUnsafeMotion;
        if (envFlag("SCENE_SHADER_MOTION_TRACE", false) &&
            s_loggedTemporalUnsafeMotion.insert(pass.shaderName).second) {
            sLog.out("[WE-Motion] temporal_reset_unsupported shader=", pass.shaderName);
        }
    }
    const Metal::WEPipeline* preflight = useMotionOutput
        ? motionPreflight
        : m_we->get(pass.shaderName, *preflightCombosPtr, assets,
                    dst.pixelFormat, blendMode, writeMaskOverride, -1, sampleCount);
    if (!preflight || !preflight->ok || !preflight->pso) return false;
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = dst;
    const bool needsBlendLoad = (blendMode == (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent) ||
                                (blendMode == (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Additive) ||
                                (blendMode == Metal::kWEBlendModeSrcAlphaAdditive) ||
                                (blendMode == Metal::kWEBlendModeStraightTranslucent);
    const auto vec2IsIdentity = [](std::optional<vector_float2> v, float x, float y) {
        return !v.has_value() || (v->x == x && v->y == y);
    };
    const bool usesSkinningVertices = m_activePuppetSkinning && m_activePuppetSkinning->hasVertices();
    const bool fullOverwriteNoDiscard =
        scissorCoversTarget(scissor, dst.width, dst.height) &&
        !customVertices.has_value() &&
        !usesSkinningVertices &&
        vec2IsIdentity(uvScale, 1.0f, 1.0f) &&
        vec2IsIdentity(uvOffset, 0.0f, 0.0f) &&
        preflight && !preflight->fragmentMayDiscard;
    rp.colorAttachments[0].loadAction = colorLoadActionForDraw(
        preserveDestination, needsBlendLoad, destinationKnownEmpty, fullOverwriteNoDiscard);
    if (clearColor.has_value()) {
        rp.colorAttachments[0].clearColor = *clearColor;
    } else {
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    }
    // Resolve for downstream sampling while retaining the multisample
    // attachment: a later scene encoder may load and continue blending into
    // the same dst before the frame ends.
    if (sampleCount > 1 && resolveDst != nil) {
        rp.colorAttachments[0].resolveTexture = resolveDst;
        rp.colorAttachments[0].storeAction =
            MTLStoreActionStoreAndMultisampleResolve;
    } else {
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    }
    const bool clearMotionAttachments =
        envFlag("SCENE_SHADER_MOTION_MRT_CLEAR", true);
    if (useMotionOutput) {
        rp.colorAttachments[1].texture = motionDst;
        rp.colorAttachments[1].loadAction = preserveMotionAttachments
            ? MTLLoadActionLoad
            : (clearMotionAttachments ? MTLLoadActionClear :
                                       (destinationKnownEmpty ? MTLLoadActionClear : MTLLoadActionLoad));
        rp.colorAttachments[1].storeAction =
            motionStoreDontCare ? MTLStoreActionDontCare : MTLStoreActionStore;
        rp.colorAttachments[1].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    }
    if (useMotionCoverageOutput) {
        rp.colorAttachments[2].texture = motionCoverageDst;
        rp.colorAttachments[2].loadAction = preserveMotionAttachments
            ? MTLLoadActionLoad
            : (clearMotionAttachments ? MTLLoadActionClear :
                                       (destinationKnownEmpty ? MTLLoadActionClear : MTLLoadActionLoad));
        rp.colorAttachments[2].storeAction = MTLStoreActionStore;
        rp.colorAttachments[2].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    }

    id<MTLCounterSampleBuffer> effectGpuSampleBuffer = nil;
    if (gpuProfileObject && effectPassGpuProfileMatches(*gpuProfileObject, pass)) {
        effectGpuSampleBuffer =
            makeEffectPassGpuSampleBuffer(m_device, *gpuProfileObject, pass);
        attachEffectPassGpuSamples(rp, effectGpuSampleBuffer);
    }

    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) return false;
    if (boundaryStats) boundaryStats->noteStandaloneOpen(source);
    enc.label = [NSString stringWithFormat:@"drawWEFullscreen/%s",
                 pass.shaderName.empty() ? "(unnamed)" : pass.shaderName.c_str()];
    EncoderBindings bindings;
    bindings.reset();
    const bool didDraw = drawWEFullscreenIntoEncoder(enc, assets, scene, pass, dst, textures, textureNames, samplers, combos, blendMode, objectAlpha, objectColor4, modelMatrix, viewProjMatrix, modelViewProjMatrix, scissor, uvScale, uvOffset, quadSpace, customVertices, timeSeconds, &bindings, writeMaskOverride, -1, 1.0f, std::nullopt, std::nullopt, 1.0f, preflight, useMotionOutput, motionDeltaTime, previousMotionTexture, effectTextureProjectionMatrix);
    [enc endEncoding];
    if (boundaryStats) boundaryStats->noteStandaloneClose(source);
    if (effectGpuSampleBuffer && gpuProfileObject) {
        static const std::string kUnnamedProfileDst = "<unnamed>";
        scheduleEffectPassGpuProfile(cmd,
                                     effectGpuSampleBuffer,
                                     *gpuProfileObject,
                                     pass,
                                     gpuProfileDstName ? *gpuProfileDstName
                                                       : kUnnamedProfileDst);
    }
    return didDraw;
}


} // namespace SceneRuntime
