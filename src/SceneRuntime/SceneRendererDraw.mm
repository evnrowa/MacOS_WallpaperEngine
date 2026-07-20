// SceneRendererDraw.mm — Draw/pipeline helper methods extracted from SceneRenderer.mm.
#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#import <Foundation/Foundation.h>

#include "Metal/RenderTargetPool.h"
#include "Metal/MetalPipelineCache.h"
#include "Metal/WEEffectPipelineCache.h"
#include "Metal/EffectDomainTransform.h"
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
#include "EffectOptimization/EffectRuntimeQualityGate.h"

namespace SceneRuntime {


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

    // The load plan is immutable, but bound project properties stay live.
    // Fail closed to the original main-shader branch when the current values
    // leave EC1's versioned quality domain. The 80x1 helper remains isolated
    // and harmless; only its consumer combo changes.
    const auto runtimeQualityGate =
        EffectOptimization::frameUniformLiftRuntimeGate(
            pass, combos,
            m_effectOptimizerDisplayWidth,
            m_effectOptimizerDisplayHeight);
    if (runtimeQualityGate.candidateRequested &&
        !runtimeQualityGate.candidateAllowed) {
        resolvedPipelineCombos = combos;
        resolvedPipelineCombos[std::string(
            EffectOptimization::kFrameUniformLiftRuntimeCombo)] = 0;
        pipelineCombosPtr = &resolvedPipelineCombos;
        decoratedPipelineCombos = true;

        static std::unordered_set<std::string> loggedRuntimeFallbackReasons;
        const std::string reason(EffectOptimization::toString(
            runtimeQualityGate.reason));
        if (loggedRuntimeFallbackReasons.insert(reason).second) {
            sLog.out(
                "[EffectOptimizerRuntimeGate] candidate=",
                EffectOptimization::kFrameUniformLiftCandidateId,
                " runtimeVariant=baseline reason=", reason,
                " sphereCount=",
                runtimeQualityGate.sphereCount.value_or(-1.0f),
                " fusion=", runtimeQualityGate.fusion.value_or(-1.0f),
                " minBlobSize=",
                runtimeQualityGate.minBlobSize.value_or(-1.0f),
                " animationSpeed=",
                runtimeQualityGate.animationSpeed.value_or(-1.0f),
                " liquidSize=",
                runtimeQualityGate.liquidSize.value_or(-1.0f),
                " motionRange=",
                runtimeQualityGate.motionRange.value_or(-1.0f),
                " display=", runtimeQualityGate.displayWidth, "x",
                runtimeQualityGate.displayHeight);
        }
    }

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

    // PUEC correctness is fail-closed at the final compiled variant as well
    // as at executor preflight.  Draw-time combo decoration (lights, runtime
    // quality gates, alpha-domain blend selection) may select another PSO;
    // every sampled compact binding in that exact variant must still carry
    // the logical-UV -> storage-UV lowering marker.
    if (m_activeEffectDomainTransform &&
        m_activeEffectDomainTransform->active) {
        uint16_t requiredEffectDomainMask = 0;
        for (const uint8_t slot : prog->fsTextureBindings) {
            if (slot >= Metal::kEffectDomainTextureSlotCount) continue;
            if (m_activeEffectDomainTransform->logicalTextureResolution[slot]) {
                requiredEffectDomainMask |= static_cast<uint16_t>(1u << slot);
            }
        }
        if ((prog->effectDomainRemappedTextureMask & requiredEffectDomainMask) !=
            requiredEffectDomainMask) {
            static std::unordered_set<std::string> s_loggedPuecRemapReject;
            if (s_loggedPuecRemapReject.insert(shaderBase).second) {
                sLog.error("[PUEC] draw rejected shader=", shaderBase,
                           " requiredMask=", requiredEffectDomainMask,
                           " compiledMask=", prog->effectDomainRemappedTextureMask);
            }
            return false;
        }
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

    auto effectiveSamplers = samplers;
    prepareWETextureSamplerBindingsCtx(
        assets, *prog, shaderBase, pipelineCombos, textureNames, timeSeconds,
        texSlots, effectiveSamplers);

    std::array<glm::vec4, 16> textureResolutionCache{};
    std::array<bool, 16> textureResolutionReady{};
    auto textureResolutionForSlot = [&](int slot) -> const glm::vec4& {
        return resolveWETextureResolutionCtx(
            slot, texSlots, textureNames,
            textureResolutionCache, textureResolutionReady);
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
    const std::optional<glm::vec4> activeSpritesheetUv =
        bindWEVertexGeometryCtx(
            enc, *prog, shaderBase, textureNames, timeSeconds, uvScale, uvOffset,
            quadSpace, customVertices, pipelineHasSkinning, bindings);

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
    applyUniformDefaults(prog->vsUniforms, vsUBO);
    applyUniformDefaults(prog->fsUniforms, fsUBO);

    const glm::vec4 foldedObjectColor4 = drawFoldObjectAlphaIntoColor4(
        objectColor4, objectAlpha, preserveStraightEffectSource);
    applyWEPackedBuiltinUniformsCtx(
        prog->vsUniforms, vsUBO, *prog, scene,
        shaderTimeSeconds, timeSeconds, motionDeltaTime, objectAlpha,
        objectColor4, foldedObjectColor4, modelMatrix, modelViewProjMatrix,
        effectTexProjection, effectTexProjectionInverse,
        mousePos, mousePosLast, pointerState, dst, viewProjMatrix,
        activeSpritesheetUv, texSlots, textureNames,
        textureResolutionCache, textureResolutionReady);
    applyWEPackedBuiltinUniformsCtx(
        prog->fsUniforms, fsUBO, *prog, scene,
        shaderTimeSeconds, timeSeconds, motionDeltaTime, objectAlpha,
        objectColor4, foldedObjectColor4, modelMatrix, modelViewProjMatrix,
        effectTexProjection, effectTexProjectionInverse,
        mousePos, mousePosLast, pointerState, dst, viewProjMatrix,
        activeSpritesheetUv, texSlots, textureNames,
        textureResolutionCache, textureResolutionReady);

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

    auto writeEffectDomainTransforms = [&](const Metal::WEUniformLayout& layout,
                                           std::vector<uint8_t>& ubo) {
        if (!m_activeEffectDomainTransform ||
            !m_activeEffectDomainTransform->active || ubo.empty()) {
            return;
        }
        for (uint32_t slot = 0; slot < Metal::kEffectDomainTextureSlotCount;
             ++slot) {
            const auto* member = layout.find(
                Metal::effectDomainTransformUniformName(slot));
            if (!member || member->kind != Metal::WEUniformMember::Kind::Vec4) {
                continue;
            }
            const glm::vec4& value =
                m_activeEffectDomainTransform->textureUvTransform[slot];
            writeUniform(ubo, *member, &value[0], sizeof(float) * 4);
            if (const auto* extentMember = layout.find(
                    Metal::effectDomainExtentUniformName(slot));
                extentMember &&
                extentMember->kind == Metal::WEUniformMember::Kind::Vec4 &&
                m_activeEffectDomainTransform->logicalStorageExtent[slot]) {
                const glm::vec4& extent =
                    *m_activeEffectDomainTransform->logicalStorageExtent[slot];
                writeUniform(ubo, *extentMember, &extent[0], sizeof(float) * 4);
            }
        }
        if (m_activeEffectDomainTransform->batchGroupCount > 0) {
            if (const auto* rectsMember = layout.find(
                    Metal::effectDomainBatchRectsUniformName());
                rectsMember) {
                writeUniform(
                    ubo, *rectsMember,
                    m_activeEffectDomainTransform->batchStorageRects.data(),
                    sizeof(m_activeEffectDomainTransform->batchStorageRects));
            }
            if (const auto* transformsMember = layout.find(
                    Metal::effectDomainBatchTransformsUniformName());
                transformsMember) {
                writeUniform(
                    ubo, *transformsMember,
                    m_activeEffectDomainTransform
                        ->batchTextureTransforms.data(),
                    sizeof(m_activeEffectDomainTransform
                               ->batchTextureTransforms));
            }
        }
    };
    writeEffectDomainTransforms(prog->vsUniforms, vsUBO);
    writeEffectDomainTransforms(prog->fsUniforms, fsUBO);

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

    for (uint32_t i = 0; i < prog->vsPlainUniforms.size(); ++i) {
        const auto& uniform = prog->vsPlainUniforms[i];
        if (uniform.role == Metal::WEPlainUniform::Role::Bones ||
            uniform.role == Metal::WEPlainUniform::Role::PreviousBones) continue;
        if (!vsUBO.empty() && uniform.mslBufferIndex == prog->vsUniforms.mslBufferIndex) continue;
        const auto* material = i < mappedVsPlainMaterialConstants.size() ? mappedVsPlainMaterialConstants[i] : nullptr;
        const auto* setting = material ? material->setting : nullptr;
        const std::optional<float> materialFloat = setting && uniform.kind == Metal::WEUniformMember::Kind::Float
            ? floatFromMaterialSetting(material->rad2deg, *setting) : std::nullopt;
        std::optional<glm::vec4> foldedMaterialColor4;
        if (setting && uniform.kind == Metal::WEUniformMember::Kind::Vec4 &&
            uniform.builtinSlot == Metal::BuiltinSlot::g_Color4) {
            if (auto value = vec4FromSetting(*setting)) {
                foldedMaterialColor4 = drawFoldObjectAlphaIntoColor4(
                    *value, objectAlpha, preserveStraightEffectSource);
            }
        }
        writeWEPlainUniformCtx(
            enc, uniform, true, *prog, vsUBO, fsUBO, scene, shaderBase,
            shaderTimeSeconds, timeSeconds, motionDeltaTime, overridesLightshaftsShaderTime,
            objectAlpha, objectColor4, foldedObjectColor4, modelMatrix, modelViewProjMatrix,
            effectTexProjection, effectTexProjectionInverse, mousePos, mousePosLast,
            pointerState, dst, viewProjMatrix, activeSpritesheetUv, setting, materialFloat,
            foldedMaterialColor4, waterwavesStrengthScale, shakeStrengthScale,
            lightshaftsRenderingIntensityScale, remapsAutoSwaySpace,
            textureSpacePositionScale, textureSpacePositionOffset, autoSwayScalarScale,
            texSlots, textureNames, textureResolutionCache, textureResolutionReady, bindings);
    }
    for (uint32_t i = 0; i < prog->fsPlainUniforms.size(); ++i) {
        const auto& uniform = prog->fsPlainUniforms[i];
        if (!fsUBO.empty() && uniform.mslBufferIndex == prog->fsUniforms.mslBufferIndex) continue;
        const auto* material = i < mappedFsPlainMaterialConstants.size() ? mappedFsPlainMaterialConstants[i] : nullptr;
        const auto* setting = material ? material->setting : nullptr;
        const std::optional<float> materialFloat = setting && uniform.kind == Metal::WEUniformMember::Kind::Float
            ? floatFromMaterialSetting(material->rad2deg, *setting) : std::nullopt;
        std::optional<glm::vec4> foldedMaterialColor4;
        if (setting && uniform.kind == Metal::WEUniformMember::Kind::Vec4 &&
            uniform.builtinSlot == Metal::BuiltinSlot::g_Color4) {
            if (auto value = vec4FromSetting(*setting)) {
                foldedMaterialColor4 = drawFoldObjectAlphaIntoColor4(
                    *value, objectAlpha, preserveStraightEffectSource);
            }
        }
        writeWEPlainUniformCtx(
            enc, uniform, false, *prog, vsUBO, fsUBO, scene, shaderBase,
            shaderTimeSeconds, timeSeconds, motionDeltaTime, overridesLightshaftsShaderTime,
            objectAlpha, objectColor4, foldedObjectColor4, modelMatrix, modelViewProjMatrix,
            effectTexProjection, effectTexProjectionInverse, mousePos, mousePosLast,
            pointerState, dst, viewProjMatrix, activeSpritesheetUv, setting, materialFloat,
            foldedMaterialColor4, waterwavesStrengthScale, shakeStrengthScale,
            lightshaftsRenderingIntensityScale, remapsAutoSwaySpace,
            textureSpacePositionScale, textureSpacePositionOffset, autoSwayScalarScale,
            texSlots, textureNames, textureResolutionCache, textureResolutionReady, bindings);
    }
    bindWETextureSamplerBindingsCtx(
        enc, *prog, texSlots, effectiveSamplers, hasMotionOutput,
        previousMotionTexture, bindings);

    return drawWEBoundGeometryCtx(
        enc, *prog, pipelineHasSkinning, bindings);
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
