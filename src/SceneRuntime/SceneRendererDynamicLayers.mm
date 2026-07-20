#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <unordered_map>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>

#include "Assets/TextureLoader.h"
#include "Metal/RenderTargetPool.h"
#include "Metal/WEEffectPipelineCache.h"
#include "RenderDiagnosticsDump.h"
#include "RuntimeEnvOptions.h"
#include "SceneCameraMatrices.h"
#include "TemporalJitterProjection.h"
#include "SceneRuntime/Script/WEScriptRuntime.h"
#include "TextureBindingResolver.h"
#include "WallpaperEngine/Data/Model/Material.h"
#include "WEQuadGeometry.h"

namespace SceneRuntime {
namespace {

glm::vec3 toGlm(const ScriptVec3& v) {
    return glm::vec3((float)v.x, (float)v.y, (float)v.z);
}

float finiteOr(float value, float fallback) {
    return std::isfinite(value) ? value : fallback;
}

float dynamicLayerEnvFloat(const char* name, float fallback) {
    const char* s = cachedGetenv(name);
    if (!s || !*s) return fallback;
    char* end = nullptr;
    const float value = std::strtof(s, &end);
    return (end && *end == '\0' && std::isfinite(value)) ? value : fallback;
}

glm::mat4 dynamicLayerViewProj(const SceneRuntime& scene, id<MTLTexture> dst) {
    const float width = dst ? std::max<float>((float)dst.width, 1.0f) : 1.0f;
    const float height = dst ? std::max<float>((float)dst.height, 1.0f) : 1.0f;
    return perspectiveViewProjection(scene, width, height);
}

glm::mat4 billboardModelMatrix(const SceneRuntime& scene,
                               const ScriptDynamicLayerState& layer,
                               const glm::vec2& baseSize,
                               float sizeScale) {
    const glm::vec3 forward = safeCameraForward(scene);
    const glm::vec3 right = safeCameraRight(scene);
    const glm::vec3 up = safeCameraUp(scene);

    const glm::vec3 scale = toGlm(layer.scale);
    const float sx = std::abs(finiteOr(scale.x, 1.0f)) * std::max(baseSize.x, 1.0f) * sizeScale;
    const float sy = std::abs(finiteOr(scale.y, scale.x)) * std::max(baseSize.y, 1.0f) * sizeScale;

    glm::mat4 model(1.0f);
    model[0] = glm::vec4(right * sx, 0.0f);
    model[1] = glm::vec4(up * sy, 0.0f);
    model[2] = glm::vec4(-forward, 0.0f);
    model[3] = glm::vec4(toGlm(layer.origin), 1.0f);
    return model;
}

std::string basenameWithoutExtension(std::string path) {
    const size_t slash = path.find_last_of("/\\");
    if (slash != std::string::npos) path = path.substr(slash + 1);
    const size_t dot = path.find_last_of('.');
    if (dot != std::string::npos) path.resize(dot);
    return path;
}

void mergeDynamicLayerCombos(const ScenePass& pass, std::map<std::string, int>& combos) {
    combos = pass.comboDefaults;
    for (const auto& [key, value] : pass.combos) {
        combos[key] = value;
    }
}

std::array<WEQuadVertex, 6> dynamicLayerUnitQuad() {
    return {
        makeWEQuadVertex(glm::vec3(-0.5f, -0.5f, 0.0f), 0.0f, 1.0f),
        makeWEQuadVertex(glm::vec3( 0.5f, -0.5f, 0.0f), 1.0f, 1.0f),
        makeWEQuadVertex(glm::vec3(-0.5f,  0.5f, 0.0f), 0.0f, 0.0f),
        makeWEQuadVertex(glm::vec3( 0.5f, -0.5f, 0.0f), 1.0f, 1.0f),
        makeWEQuadVertex(glm::vec3( 0.5f,  0.5f, 0.0f), 1.0f, 0.0f),
        makeWEQuadVertex(glm::vec3(-0.5f,  0.5f, 0.0f), 0.0f, 0.0f),
    };
}

ScenePass makeDynamicLayerPass(const ScenePass& src) {
    ScenePass pass;
    pass.shaderName = src.shaderName;
    pass.textures = src.textures;
    pass.combos = src.combos;
    pass.comboDefaults = src.comboDefaults;
    pass.overrideCombos = src.overrideCombos;
    pass.binds = src.binds;
    pass.source = src.source;
    pass.target = src.target;
    pass.type = src.type;
    pass.blending = src.blending;
    pass.cullmode = src.cullmode;
    pass.depthtest = src.depthtest;
    pass.depthwrite = src.depthwrite;
    pass.alphaWriting = src.alphaWriting;
    pass.effectName = src.effectName;
    pass.effectInstanceId = src.effectInstanceId;
    return pass;
}

} // namespace

void SceneRenderer::renderScriptDynamicLayers(RenderFrameContext& ctx) {
    if (!ctx.scene || !ctx.scene->scriptRuntime || !ctx.assets || !ctx.cmd || !ctx.full || !m_we) return;

    std::vector<ScriptDynamicLayerState> layers = ctx.scene->scriptRuntime->dynamicLayerStates();
    if (layers.empty()) return;

    std::unordered_map<std::string, const SceneObject*> templateByImage;
    std::unordered_map<std::string, const SceneObject*> templateByName;
    templateByImage.reserve(ctx.scene->objects.size());
    templateByName.reserve(ctx.scene->objects.size());
    for (const SceneObject& obj : ctx.scene->objects) {
        if (!obj.imageModelFile.empty() && !obj.materialPasses.empty()) {
            templateByImage.emplace(obj.imageModelFile, &obj);
        }
        if (!obj.name.empty() && !obj.materialPasses.empty()) {
            templateByName.emplace(obj.name, &obj);
        }
    }

    struct DrawItem {
        ScriptDynamicLayerState layer;
        const SceneObject* templ = nullptr;
        float viewZ = 0.0f;
    };
    std::vector<DrawItem> drawItems;
    drawItems.reserve(layers.size());

    const glm::mat4 view = perspectiveCameraMatrices(*ctx.scene,
                                                     ctx.full ? (float)ctx.full.width : 1.0f,
                                                     ctx.full ? (float)ctx.full.height : 1.0f).view;
    for (const auto& layer : layers) {
        if (!layer.visible || layer.alpha <= 0.0001 || layer.image.empty()) continue;
        const SceneObject* templ = nullptr;
        if (auto it = templateByImage.find(layer.image); it != templateByImage.end()) {
            templ = it->second;
        } else {
            const std::string base = basenameWithoutExtension(layer.image);
            if (auto it = templateByName.find(base); it != templateByName.end()) {
                templ = it->second;
            }
        }
        if (!templ || templ->materialPasses.empty()) continue;
        const glm::vec4 viewPos = view * glm::vec4(toGlm(layer.origin), 1.0f);
        drawItems.push_back(DrawItem{layer, templ, viewPos.z});
    }
    if (drawItems.empty()) return;

    std::stable_sort(drawItems.begin(), drawItems.end(), [](const DrawItem& a, const DrawItem& b) {
        if (a.layer.hasSortOrder || b.layer.hasSortOrder) {
            const double ao = a.layer.hasSortOrder ? a.layer.sortOrder : 0.0;
            const double bo = b.layer.hasSortOrder ? b.layer.sortOrder : 0.0;
            if (ao != bo) return ao < bo;
        }
        return a.viewZ < b.viewZ;
    });

    flushPendingColorBlendBatchCtx(ctx);
    endSceneEncoderCtx(ctx, EncoderBreakReason::SubsystemBoundary);

    id<MTLTexture> depthTexture = modelDepthTextureForColorTarget(ctx.full);
    const MTLPixelFormat depthPixelFormat = depthTexture ? MTLPixelFormatDepth32Float : MTLPixelFormatInvalid;

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = ctx.full;
    rp.colorAttachments[0].loadAction = ctx.fullKnownEmpty ? MTLLoadActionClear : MTLLoadActionLoad;
    rp.colorAttachments[0].clearColor = ctx.finalSceneClear.value_or(MTLClearColorMake(0.0, 0.0, 0.0, 0.0));
    if (ctx.full.sampleCount > 1) {
        id<MTLTexture> resolveTex = m_rts.getResolveTexture(ctx.fullRtName);
        rp.colorAttachments[0].resolveTexture = resolveTex;
        rp.colorAttachments[0].storeAction = resolveTex
            ? MTLStoreActionStoreAndMultisampleResolve
            : MTLStoreActionStore;
    } else {
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    }
    const bool clearDepth =
        depthTexture && m_modelDepthClearedFrame != ctx.frameIndex;
    if (depthTexture) {
        rp.depthAttachment.texture = depthTexture;
        rp.depthAttachment.loadAction = clearDepth ? MTLLoadActionClear : MTLLoadActionLoad;
        rp.depthAttachment.clearDepth = 1.0;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
    }

    id<MTLRenderCommandEncoder> enc = [ctx.cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) return;
    ctx.encoderBoundaryStats.noteStandaloneOpen(
        StandaloneEncoderSource::DynamicLayer);
    if (clearDepth) {
        m_modelDepthClearedFrame = ctx.frameIndex;
    }
    enc.label = @"renderScriptDynamicLayers";

    EncoderBindings bindings;
    bindings.reset();
    const glm::mat4 viewProj = temporalJitteredViewProjection(
        dynamicLayerViewProj(*ctx.scene, ctx.full),
        ctx.resolution);
    const auto unitQuad = dynamicLayerUnitQuad();
    const float sizeScale = dynamicLayerEnvFloat("SCENE_DYNAMIC_LAYER_SIZE_SCALE", 1.0f);
    const bool preserveBlend = envFlag("SCENE_DYNAMIC_LAYER_PRESERVE_BLEND", false);
    const bool preserveDepthWrite = envFlag("SCENE_DYNAMIC_LAYER_PRESERVE_DEPTHWRITE", false);
    bool drewAny = false;
    int dumpIndex = 0;

    for (const DrawItem& item : drawItems) {
        const SceneObject& templ = *item.templ;
        const ScenePass& templatePass = templ.materialPasses.front();
        if (templatePass.shaderName.empty()) continue;

        ScenePass pass = makeDynamicLayerPass(templatePass);
        if (!preserveBlend &&
            pass.blending == WallpaperEngine::Data::Model::BlendingMode_Normal) {
            pass.blending = WallpaperEngine::Data::Model::BlendingMode_Translucent;
        }
        if (!preserveDepthWrite) {
            pass.depthwrite = WallpaperEngine::Data::Model::DepthwriteMode_Disabled;
        }

        std::array<id<MTLTexture>, 16> texSlots = {};
        std::array<std::string, 16> texNames = {};
        for (const auto& tb : pass.textures) {
            const std::string tbName = effectiveTextureBindingName(tb, &ctx.scene->properties);
            if (tb.index < 0 || tb.index >= 16 || tbName.empty()) continue;
            id<MTLTexture> tex = resolveTextureBinding(m_rts, m_textures, *ctx.assets,
                                                       tb, &ctx.scene->properties,
                                                       ctx.timeSeconds, "dynamicLayer");
            if (tex) {
                texSlots[tb.index] = tex;
                texNames[tb.index] = tbName;
            }
        }
        if (!texSlots[0]) texSlots[0] = m_textures.whiteTexture();
        std::array<id<MTLSamplerState>, 16> samplers = buildSamplerSlotsCtx(texNames);
        if (!samplers[0]) samplers[0] = m_samplerClamp;

        std::map<std::string, int> combos;
        mergeDynamicLayerCombos(pass, combos);

        const uint8_t blendMode = static_cast<uint8_t>(pass.blending);
        const Metal::WEPipeline* preflight = m_we->get(pass.shaderName, combos, *ctx.assets,
                                                       ctx.full.pixelFormat, blendMode,
                                                       std::nullopt, -1,
                                                       (uint8_t)std::max<NSUInteger>(1u, ctx.full.sampleCount),
                                                       false, false, nullptr, depthPixelFormat);
        if (!preflight || !preflight->ok || !preflight->pso) continue;

        glm::vec2 baseSize = templ.size;
        if (item.layer.size.x > 0.0 && item.layer.size.y > 0.0) {
            baseSize = glm::vec2((float)item.layer.size.x, (float)item.layer.size.y);
        }
        const glm::mat4 model = billboardModelMatrix(*ctx.scene, item.layer, baseSize, sizeScale);
        const glm::mat4 mvp = viewProj * model;
        glm::vec4 color((float)item.layer.color.x,
                        (float)item.layer.color.y,
                        (float)item.layer.color.z,
                        1.0f);
        if (color.r > 1.0f || color.g > 1.0f || color.b > 1.0f) {
            color.r /= 255.0f;
            color.g /= 255.0f;
            color.b /= 255.0f;
        }

        const bool drew = drawWEFullscreenIntoEncoder(enc, *ctx.assets, *ctx.scene, pass, ctx.full,
                                                      texSlots, &texNames, samplers, combos,
                                                      std::nullopt, (float)item.layer.alpha, color,
                                                      model, viewProj, mvp,
                                                      std::nullopt, std::nullopt, std::nullopt,
                                                      WEQuadSpace::Scene, unitQuad,
                                                      ctx.timeSeconds, &bindings,
                                                      ctx.finalSceneWriteMask,
                                                      -1, 1.0f, std::nullopt, std::nullopt, 1.0f,
                                                      preflight, false, 0.0f, nil,
                                                      std::nullopt);
        drewAny = drewAny || drew;
        if (drew && envFlag("SCENE_DUMP_DYNAMIC_LAYER_RT", false) && dumpIndex++ < 12) {
            scheduleObjectRtDump(ctx.cmd, ctx.full,
                                 "dynamic_layer_" + std::to_string(item.layer.objId) + "_" + item.layer.name);
        }
    }

    [enc endEncoding];
    ctx.encoderBoundaryStats.noteStandaloneClose(
        StandaloneEncoderSource::DynamicLayer);
    ctx.frameStats.renderEncoders++;
    ctx.frameStats.materialEncoders++;
    ctx.encoderBoundaryStats.noteLegacyStandalone(
        StandaloneEncoderSource::DynamicLayer);
    if (drewAny) {
        ctx.fullKnownEmpty = false;
        ctx.writtenRTs.insert((__bridge const void*)ctx.full);
    }

    if (envFlag("SCENE_DYNAMIC_LAYER_TRACE", false)) {
        static uint64_t s_lastFrame = UINT64_MAX;
        if (s_lastFrame != ctx.frameIndex) {
            s_lastFrame = ctx.frameIndex;
            std::fprintf(stderr, "[DynamicLayer] frame=%llu total=%zu drawn=%zu\n",
                         (unsigned long long)ctx.frameIndex,
                         layers.size(),
                         drawItems.size());
        }
    }
}

} // namespace SceneRuntime
