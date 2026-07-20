#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <sstream>
#include <unordered_set>

#include <glm/gtc/matrix_transform.hpp>

#include "Assets/TextureLoader.h"
#include "Metal/RenderTargetPool.h"
#include "Metal/WEEffectPipelineCache.h"
#include "RenderDiagnosticsDump.h"
#include "RuntimeEnvOptions.h"
#include "SceneAngleUnits.h"
#include "SceneCameraMatrices.h"
#include "TemporalJitterProjection.h"
#include "SceneModelGeometry.h"
#include "SceneModelMaterialCombos.h"
#include "SceneReflectionCapture.h"
#include "SceneGraph.h"
#include "TextureBindingResolver.h"
#include "TransformResolver.h"
#include "UserSettingAccessors.h"
#include "WallpaperEngine/Assets/AssetLocator.h"
#include "WallpaperEngine/Data/Assets/Texture.h"
#include "WallpaperEngine/Logging/Log.h"

namespace SceneRuntime {
namespace {

glm::mat4 modelMatrixFromResolved(const ResolvedTransform& transform) {
    return resolvedModelWorldMatrix(transform);
}

glm::mat4 modelPerspectiveViewProj(const SceneRuntime& scene, id<MTLTexture> dst) {
    const float width = dst ? std::max<float>((float)dst.width, 1.0f) : 1.0f;
    const float height = dst ? std::max<float>((float)dst.height, 1.0f) : 1.0f;
    return perspectiveViewProjection(scene, width, height);
}

bool comboEnabled(const std::map<std::string, int>& combos, const char* name) {
    const auto it = combos.find(name);
    return it != combos.end() && it->second != 0;
}

bool shaderUsesMipMappedReflection(const std::string& shaderName) {
    return shaderName == "generic3" ||
           shaderName == "generic4" ||
           shaderName == "foliage4" ||
           shaderName == "fur4" ||
           shaderName == "chroma4";
}

bool modelEncoderReuseEnabled() {
    static const bool enabled = envFlag("SCENE_MODEL_ENCODER_REUSE", true);
    return enabled;
}

uint32_t modelEncoderReuseMaxDraws() {
    static const uint32_t maxDraws = [] {
        const std::optional<int> configured =
            envInt("SCENE_MODEL_ENCODER_REUSE_MAX_DRAWS");
        // Long model runs were measurably slower on Apple Silicon even though
        // they opened fewer encoders.  Four draws is the measured knee: it
        // keeps encoder savings while avoiding the >=8-draw GPU regression.
        // An explicit value <=0 retains the unlimited diagnostic mode.
        if (!configured.has_value()) return 4u;
        return *configured > 0
            ? (uint32_t)std::clamp(*configured, 1, 1024)
            : 0u;
    }();
    return maxDraws;
}

} // namespace

id<MTLTexture> SceneRenderer::modelDepthTextureForColorTarget(id<MTLTexture> colorTexture) {
    if (!colorTexture || !m_device) return nil;

    const NSUInteger width = std::max<NSUInteger>(1u, colorTexture.width);
    const NSUInteger height = std::max<NSUInteger>(1u, colorTexture.height);
    const NSUInteger sampleCount = std::max<NSUInteger>(1u, colorTexture.sampleCount);
    if (m_modelDepthTexture &&
        m_modelDepthWidth == width &&
        m_modelDepthHeight == height &&
        m_modelDepthSampleCount == sampleCount) {
        return m_modelDepthTexture;
    }

    MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
    desc.textureType = sampleCount > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
    desc.pixelFormat = MTLPixelFormatDepth32Float;
    desc.width = width;
    desc.height = height;
    desc.depth = 1;
    desc.mipmapLevelCount = 1;
    desc.sampleCount = sampleCount;
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageRenderTarget;

    m_modelDepthTexture = [m_device newTextureWithDescriptor:desc];
    if (m_modelDepthTexture) {
        m_modelDepthTexture.label = @"SceneModelDepth";
        m_modelDepthWidth = width;
        m_modelDepthHeight = height;
        m_modelDepthSampleCount = sampleCount;
        m_modelDepthClearedFrame = UINT64_MAX;
    } else {
        m_modelDepthWidth = 0;
        m_modelDepthHeight = 0;
        m_modelDepthSampleCount = 1;
    }
    return m_modelDepthTexture;
}

void SceneRenderer::renderModelPhase(RenderFrameContext& ctx) {
    if (!ctx.scene) return;

    // Declare model sampling requirements before resolving any model
    // dependency or material texture. TextureLoader can then preserve the
    // packaged mip hierarchy only for assets that a direct 3-D draw will use,
    // avoiding a global 33% mip-memory increase for ordinary 2-D images.
    for (const SceneModelObject& model : ctx.scene->models) {
        for (const ScenePass& pass : model.materialPasses) {
            for (const TextureBinding& binding : pass.textures) {
                const std::string name = effectiveTextureBindingName(
                    binding, &ctx.scene->properties);
                if (!name.empty() && !isRtName(name)) {
                    m_textures.requestAuthoredMipChain(name);
                }
            }
        }
    }

    std::unordered_set<int> renderedModels;
    std::unordered_set<int> preparedImages;
    std::unordered_set<int> visiting;

    std::function<void(int)> prepareDependency;
    prepareDependency = [&](int id) {
        if (!ctx.sceneGraph || id < 0 || !visiting.insert(id).second) return;
        const SceneGraphNode* node = ctx.sceneGraph->findNode(id);
        if (!node) {
            visiting.erase(id);
            return;
        }
        if (node->kind == LayerKind::Model && node->model &&
            ctx.transformResolver &&
            !ctx.transformResolver->resolveModelVisible(*node->model)) {
            visiting.erase(id);
            return;
        }

        for (int dependencyId : node->dependencies) {
            if (dependencyId != id) prepareDependency(dependencyId);
        }

        if (node->kind == LayerKind::Image && node->object) {
            if (preparedImages.insert(id).second) {
                // A model pass may have left the shared scene encoder open.
                // Image dependencies can create local render/compute/blit
                // encoders, so establish an explicit subsystem boundary.
                if (modelEncoderReuseEnabled()) {
                    endSceneEncoderCtx(ctx, EncoderBreakReason::SubsystemBoundary);
                    ctx.modelSceneEncoder = nil;
                    ctx.modelSceneEncoderDraws = 0;
                }
                renderImageObjectImpl(ctx, *node->object, false);
                ctx.preparedImageSourceIds.insert(id);
            }
        } else if (node->kind == LayerKind::Model && node->model) {
            if (renderedModels.insert(id).second) {
                flushPendingColorBlendBatchCtx(ctx);
                if (!modelEncoderReuseEnabled()) {
                    endSceneEncoderCtx(ctx, EncoderBreakReason::SubsystemBoundary);
                }
                renderModelObject(ctx, *node->model);
            }
        }
        visiting.erase(id);
    };

    for (const SceneModelObject& model : ctx.scene->models) {
        if (ctx.transformResolver && !ctx.transformResolver->resolveModelVisible(model)) continue;
        for (int dependencyId : model.dependencies) {
            if (dependencyId != model.id) prepareDependency(dependencyId);
        }
        if (renderedModels.insert(model.id).second) {
            flushPendingColorBlendBatchCtx(ctx);
            if (!modelEncoderReuseEnabled()) {
                endSceneEncoderCtx(ctx, EncoderBreakReason::SubsystemBoundary);
            }
            renderModelObject(ctx, model);
        }
    }
}

SceneRenderer::SceneModelMeshCacheState* SceneRenderer::ensureModelMeshCache(
    WallpaperEngine::Assets::AssetLocator& assets,
    const SceneModelObject& model) {
    if (model.modelFile.empty()) return nullptr;

    auto& cache = m_modelMeshCache[model.modelFile];
    if (cache.failed) return nullptr;
    if (!cache.valid) {
        try {
            const bool modelTrace = envFlag("SCENE_MODEL_TRACE", false);
            const bool releaseCpuGeometry =
                envFlag("SCENE_MODEL_RELEASE_CPU_GEOMETRY", true);
            const bool directMetalDecode =
                envFlag("SCENE_MODEL_DIRECT_METAL_DECODE", true) &&
                releaseCpuGeometry && !modelTrace;

            std::optional<WallpaperEngine::Data::Utils::ReadOnlyFileView> fileView;
            std::string ownedContent;
            std::string_view content;
            if (envFlag("SCENE_FILE_BACKED_ASSET_VIEWS", true)) {
                fileView = assets.readFileView(model.modelFile);
            }
            if (fileView && *fileView) {
                content = std::string_view(fileView->data, fileView->size);
            } else {
                ownedContent = assets.readString(model.modelFile);
                content = ownedContent;
            }

            if (directMetalDecode) {
                id<MTLBuffer> decodedVertexBuffer = nil;
                id<MTLBuffer> decodedIndexBuffer = nil;
                auto metadata = parseSceneModelMeshIntoStorage(
                    content,
                    model.modelFile,
                    [&](uint32_t vertexCount,
                        uint32_t indexCount) -> std::optional<SceneModelMeshStorage> {
                        if (vertexCount == 0 || indexCount == 0 ||
                            static_cast<size_t>(vertexCount) >
                                std::numeric_limits<size_t>::max() / sizeof(SceneModelVertex) ||
                            static_cast<size_t>(indexCount) >
                                std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
                            return std::nullopt;
                        }
                        decodedVertexBuffer = [m_device
                            newBufferWithLength:static_cast<NSUInteger>(vertexCount) *
                                                sizeof(SceneModelVertex)
                                       options:MTLResourceStorageModeShared];
                        decodedIndexBuffer = [m_device
                            newBufferWithLength:static_cast<NSUInteger>(indexCount) *
                                                sizeof(uint32_t)
                                       options:MTLResourceStorageModeShared];
                        if (!decodedVertexBuffer || !decodedIndexBuffer ||
                            !decodedVertexBuffer.contents || !decodedIndexBuffer.contents) {
                            decodedVertexBuffer = nil;
                            decodedIndexBuffer = nil;
                            return std::nullopt;
                        }
                        return SceneModelMeshStorage{
                            static_cast<SceneModelVertex*>(decodedVertexBuffer.contents),
                            vertexCount,
                            static_cast<uint32_t*>(decodedIndexBuffer.contents),
                            indexCount,
                        };
                    });
                if (!metadata || !decodedVertexBuffer || !decodedIndexBuffer ||
                    metadata->vertexCount == 0 || metadata->indexCount == 0) {
                    cache.failed = true;
                    return nullptr;
                }
                cache.mesh.materialFiles = std::move(metadata->materialFiles);
                cache.mesh.boundsMin = metadata->boundsMin;
                cache.mesh.boundsMax = metadata->boundsMax;
                cache.mesh.valid = true;
                cache.vertexBuffer = decodedVertexBuffer;
                cache.indexBuffer = decodedIndexBuffer;
                cache.indexCount = metadata->indexCount;
                cache.valid = true;
            } else {
                auto parsed = parseSceneModelMeshFromMdl(content, model.modelFile);
                if (!parsed || !parsed->valid ||
                    parsed->vertices.empty() || parsed->indices.empty()) {
                    cache.failed = true;
                    return nullptr;
                }
                cache.mesh = std::move(*parsed);
                cache.indexCount = static_cast<uint32_t>(cache.mesh.indices.size());
                if (modelTrace) {
                    glm::vec3 normalMin(std::numeric_limits<float>::max());
                    glm::vec3 normalMax(std::numeric_limits<float>::lowest());
                    glm::vec3 normalMean(0.0f);
                    for (const SceneModelVertex& vertex : cache.mesh.vertices) {
                        const glm::vec3 normal(vertex.nx, vertex.ny, vertex.nz);
                        normalMin = glm::min(normalMin, normal);
                        normalMax = glm::max(normalMax, normal);
                        normalMean += normal;
                    }
                    normalMean /= static_cast<float>(cache.mesh.vertices.size());
                    sLog.out("[SceneModelMeshTrace] file=", model.modelFile,
                             " vertices=", cache.mesh.vertices.size(),
                             " indices=", cache.mesh.indices.size(),
                             " boundsMin=", cache.mesh.boundsMin.x, ",",
                             cache.mesh.boundsMin.y, ",", cache.mesh.boundsMin.z,
                             " boundsMax=", cache.mesh.boundsMax.x, ",",
                             cache.mesh.boundsMax.y, ",", cache.mesh.boundsMax.z,
                             " normalMin=", normalMin.x, ",", normalMin.y, ",", normalMin.z,
                             " normalMax=", normalMax.x, ",", normalMax.y, ",", normalMax.z,
                             " normalMean=", normalMean.x, ",", normalMean.y, ",", normalMean.z,
                             " materials=", cache.mesh.materialFiles.size());
                }
                cache.vertexBuffer = [m_device
                    newBufferWithBytes:cache.mesh.vertices.data()
                                 length:cache.mesh.vertices.size() * sizeof(SceneModelVertex)
                                options:MTLResourceStorageModeShared];
                cache.indexBuffer = [m_device
                    newBufferWithBytes:cache.mesh.indices.data()
                                 length:cache.mesh.indices.size() * sizeof(uint32_t)
                                options:MTLResourceStorageModeShared];
                cache.valid = cache.vertexBuffer && cache.indexBuffer && cache.indexCount > 0;
                cache.failed = !cache.valid;
                // Metal owns independent copies after newBufferWithBytes returns.
                // Steady rendering and directional-shadow culling need only the
                // buffers, index count, and mesh bounds; retaining expanded CPU
                // vertices/indices duplicates hundreds of MiB on model-heavy
                // scenes such as Saturn. Preserve them only for the explicit
                // per-vertex SCENE_MODEL_TRACE diagnostic.
                if (releaseCpuGeometry && !modelTrace) {
                    std::vector<SceneModelVertex>().swap(cache.mesh.vertices);
                    std::vector<uint32_t>().swap(cache.mesh.indices);
                }
            }
        } catch (const std::exception& e) {
            sLog.error("SceneRendererModels: cannot load model ", model.modelFile, " - ", e.what());
            cache.failed = true;
            return nullptr;
        }
    }
    return cache.valid ? &cache : nullptr;
}

void SceneRenderer::renderModelObject(RenderFrameContext& ctx,
                                      const SceneModelObject& model) {
    if (!ctx.scene || !ctx.assets || !ctx.cmd || !ctx.full || !m_we) return;
    if (model.modelFile.empty()) return;
    if (ctx.transformResolver && !ctx.transformResolver->resolveModelVisible(model)) return;

    SceneModelMeshCacheState* cachePtr = ensureModelMeshCache(*ctx.assets, model);
    if (!cachePtr) return;
    SceneModelMeshCacheState& cache = *cachePtr;

    std::vector<ScenePass> fallbackPasses;
    const std::vector<ScenePass>* passes = &model.materialPasses;
    if (passes->empty()) {
        ScenePass fallback;
        fallback.type = PassType::Material;
        fallback.shaderName = "generic4";
        fallback.blending = WallpaperEngine::Data::Model::BlendingMode_Normal;
        fallback.depthtest = WallpaperEngine::Data::Model::DepthtestMode_Enabled;
        fallback.depthwrite = WallpaperEngine::Data::Model::DepthwriteMode_Enabled;
        fallbackPasses.push_back(std::move(fallback));
        passes = &fallbackPasses;
    }

    const ResolvedTransform transform = ctx.transformResolver
        ? ctx.transformResolver->resolveModelTransform(model)
        : ResolvedTransform{};
    glm::mat4 modelMatrix = modelMatrixFromResolved(transform);
    glm::mat4 viewProj = temporalJitteredViewProjection(
        modelPerspectiveViewProj(*ctx.scene, ctx.full),
        ctx.resolution);
    glm::mat4 mvp = viewProj * modelMatrix;
    if (envFlag("SCENE_MODEL_IDENTITY_MATRICES", false)) {
        modelMatrix = glm::mat4(1.0f);
        viewProj = glm::mat4(1.0f);
        mvp = glm::mat4(1.0f);
    }
    if (envFlag("SCENE_MODEL_TRACE", false)) {
        static std::unordered_set<int> s_logged;
        if (s_logged.insert(model.id).second) {
            const glm::vec4 clip = mvp * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
            glm::vec3 ndcMin(std::numeric_limits<float>::max());
            glm::vec3 ndcMax(std::numeric_limits<float>::lowest());
            glm::vec2 uvMin(std::numeric_limits<float>::max());
            glm::vec2 uvMax(std::numeric_limits<float>::lowest());
            size_t frontVertices = 0;
            size_t clipVertices = 0;
            for (const SceneModelVertex& vertex : cache.mesh.vertices) {
                const glm::vec4 vertexClip =
                    mvp * glm::vec4(vertex.px, vertex.py, vertex.pz, 1.0f);
                if (std::isfinite(vertexClip.w) && vertexClip.w > 0.000001f) {
                    ++frontVertices;
                    const glm::vec3 ndc = glm::vec3(vertexClip) / vertexClip.w;
                    ndcMin = glm::min(ndcMin, ndc);
                    ndcMax = glm::max(ndcMax, ndc);
                    if (std::abs(ndc.x) <= 1.0f && std::abs(ndc.y) <= 1.0f &&
                        ndc.z >= 0.0f && ndc.z <= 1.0f) {
                        ++clipVertices;
                    }
                }
                uvMin = glm::min(uvMin, glm::vec2(vertex.u, vertex.v));
                uvMax = glm::max(uvMax, glm::vec2(vertex.u, vertex.v));
            }
            sLog.out("[SceneModelTrace] id=", model.id,
                     " name=", model.name,
                     " origin=", transform.origin.x, ",", transform.origin.y, ",", transform.origin.z,
                     " scale=", transform.scale.x, ",", transform.scale.y, ",", transform.scale.z,
                     " angles=", transform.anglesDeg.x, ",", transform.anglesDeg.y, ",", transform.anglesDeg.z,
                     " clipCenter=", clip.x, ",", clip.y, ",", clip.z, ",", clip.w,
                     " frontVertices=", frontVertices,
                     " inClipVertices=", clipVertices,
                     " ndcMin=", ndcMin.x, ",", ndcMin.y, ",", ndcMin.z,
                     " ndcMax=", ndcMax.x, ",", ndcMax.y, ",", ndcMax.z,
                     " uvMin=", uvMin.x, ",", uvMin.y,
                     " uvMax=", uvMax.x, ",", uvMax.y);
        }
    }
    const float objectAlpha = floatFromSetting(model.alpha).value_or(1.0f);
    glm::vec4 objectColor = vec4FromSetting(model.color).value_or(glm::vec4(1.0f));
    if (objectColor.r > 1.0f || objectColor.g > 1.0f || objectColor.b > 1.0f || objectColor.a > 1.0f) {
        objectColor /= 255.0f;
    }

    SceneModelDrawData drawData;
    drawData.vertexBuffer = cache.vertexBuffer;
    drawData.indexBuffer = cache.indexBuffer;
    drawData.indexCount = cache.indexCount;
    m_activeModelDraw = &drawData;
    const bool needsDepth = std::any_of(passes->begin(), passes->end(), [](const ScenePass& pass) {
        return pass.depthtest == WallpaperEngine::Data::Model::DepthtestMode_Enabled ||
               pass.depthwrite == WallpaperEngine::Data::Model::DepthwriteMode_Enabled;
    });
    id<MTLTexture> depthTexture = needsDepth ? modelDepthTextureForColorTarget(ctx.full) : nil;
    const MTLPixelFormat depthPixelFormat = depthTexture ? MTLPixelFormatDepth32Float : MTLPixelFormatInvalid;

    for (const ScenePass& pass : *passes) {
        if (pass.shaderName.empty()) continue;
        drawData.depthTest = pass.depthtest == WallpaperEngine::Data::Model::DepthtestMode_Enabled;
        drawData.depthWrite = pass.depthwrite == WallpaperEngine::Data::Model::DepthwriteMode_Enabled;

        std::array<id<MTLTexture>, 16> texSlots = {};
        std::array<std::string, 16> texNames = {};
        for (const auto& tb : pass.textures) {
            const std::string tbName = effectiveTextureBindingName(tb, &ctx.scene->properties);
            if (tb.index < 0 || tb.index >= 16 || tbName.empty()) continue;
            id<MTLTexture> tex = resolveTextureBinding(m_rts, m_textures, *ctx.assets,
                                                       tb, &ctx.scene->properties,
                                                       ctx.timeSeconds, "model");
            if (tex) {
                texSlots[tb.index] = tex;
                texNames[tb.index] = tbName;
            }
        }
        if (!texSlots[0]) texSlots[0] = m_textures.whiteTexture();
        if (envFlag("SCENE_MODEL_FORCE_WHITE", false)) {
            texSlots[0] = m_textures.whiteTexture();
            texNames[0].clear();
        }
        std::array<id<MTLSamplerState>, 16> samplers = buildSamplerSlotsCtx(texNames);
        for (int slot = 0; slot < 16; ++slot) {
            if (!texSlots[slot] || texNames[slot].empty() ||
                texSlots[slot].mipmapLevelCount <= 1) continue;
            const bool clamp = m_textures.clampUVs(texNames[slot]).value_or(true);
            id<MTLSamplerState> modelSampler = clamp
                ? m_samplerModelClamp
                : m_samplerModelRepeat;
            if (modelSampler) samplers[slot] = modelSampler;
        }
        if (!samplers[0]) {
            samplers[0] = m_samplerModelRepeat
                ? m_samplerModelRepeat
                : (m_samplerRepeat ? m_samplerRepeat : m_samplerClamp);
        }

        const bool slot2IsFormatCombo = [&]() {
            if (texNames[2].empty()) return false;
            const auto flags = m_textures.texFlags(texNames[2]);
            return flags.has_value() &&
                   ((*flags & WallpaperEngine::Data::Assets::TextureFlags_FormatCombo) != 0u);
        }();
        std::map<std::string, int> combos;
        combos = modelMaterialCombosForPass(pass, slot2IsFormatCombo);
        combos[Metal::kWEDirectModelVertexLayoutCombo] = 1;
        if (!m_activeSceneLights.pointColor.empty()) {
            combos["LIGHTS_POINT"] = (int)m_activeSceneLights.pointColor.size();
        }
        if (!m_activeSceneLights.spotColor.empty()) {
            combos["LIGHTS_SPOT"] = (int)m_activeSceneLights.spotColor.size();
        }
        if (!m_activeSceneLights.tubeColor.empty()) {
            combos["LIGHTS_TUBE"] = (int)m_activeSceneLights.tubeColor.size();
        }
        if (!m_activeSceneLights.directionalColor.empty()) {
            combos["LIGHTS_DIRECTIONAL"] = (int)m_activeSceneLights.directionalColor.size();
        }
        const bool useDirectionalShadow =
            pass.shaderName == "generic4" &&
            m_activeSceneLights.directionalShadowAtlas != nil &&
            m_activeSceneLights.directionalShadowSampler != nil &&
            !m_activeSceneLights.shadowProjection.empty();
        if (useDirectionalShadow) {
            combos["LIGHTS_SHADOW_MAPPING"] = 1;
            combos["LIGHTS_SHADOW_MAPPING_QUALITY"] = 2;
            // The recovered WE cascade matrices use reverse depth.  This
            // combo only selects the common_pbr_2 cascade bounds test for
            // generic4; the color pass still uses its ordinary model depth.
            combos["REVERSEDEPTH"] = 1;
            texSlots[6] = m_activeSceneLights.directionalShadowAtlas;
            texNames[6] = "_rt_shadowAtlas";
            samplers[6] = m_activeSceneLights.directionalShadowSampler;
        }

        const uint8_t blendMode = static_cast<uint8_t>(pass.blending);
        const bool reflectionPass =
            comboEnabled(combos, "REFLECTION") &&
            shaderUsesMipMappedReflection(pass.shaderName);
        id<MTLTexture> sceneSampleable =
            sampleableSceneTextureCtx(ctx, ctx.full, ctx.fullRtName);
        const bool samplesActiveScene = std::any_of(
            texSlots.begin(), texSlots.end(), [&](id<MTLTexture> texture) {
                return texture &&
                       (texture == ctx.full || texture == sceneSampleable);
            });
        const bool baseReuseCandidate =
            modelEncoderReuseEnabled() &&
            passes->size() == 1 &&
            pass.type == PassType::Material &&
            !pass.source.has_value() &&
            !pass.target.has_value() &&
            pass.binds.empty() &&
            ctx.full.sampleCount == 1 &&
            !reflectionPass &&
            !samplesActiveScene;
        bool hasImplicitRenderTargetDefault = false;
        const Metal::WEPipeline* reuseGuardPreflight = nullptr;
        if (baseReuseCandidate) {
            // drawWEFullscreenIntoEncoder() fills missing slots from shader
            // metadata after this point.  Any implicit RT dependency is hard
            // to prove independent of the active scene attachment, so keep
            // that shader on the standalone path.  This closes the feedback
            // loop that an otherwise empty texSlots scan would miss.
            reuseGuardPreflight = m_we->get(
                pass.shaderName, combos, *ctx.assets,
                ctx.full.pixelFormat, blendMode,
                ctx.finalSceneWriteMask, -1,
                (uint8_t)std::max<NSUInteger>(1u, ctx.full.sampleCount),
                false, false, nullptr, depthPixelFormat);
            if (!reuseGuardPreflight || !reuseGuardPreflight->ok ||
                !reuseGuardPreflight->pso) {
                hasImplicitRenderTargetDefault = true;
            } else {
                using SamplerDefaultKind = Metal::WESamplerDefault::Kind;
                hasImplicitRenderTargetDefault = std::any_of(
                    reuseGuardPreflight->parsedSamplerDefaults.begin(),
                    reuseGuardPreflight->parsedSamplerDefaults.end(),
                    [&](const Metal::WESamplerDefault& def) {
                        return def.kind == SamplerDefaultKind::RenderTarget &&
                               def.slot < texSlots.size() &&
                               texSlots[def.slot] == nil;
                    });
            }
        }
        // First conservative slice: one-sample, non-reflective model passes
        // that do not sample the active scene target may share the ordinary
        // scene encoder. Pipeline, mesh, textures, samplers, blend/depth state
        // and uniforms remain freely mutable inside one Metal render encoder.
        const bool reuseSceneEncoder =
            baseReuseCandidate && !hasImplicitRenderTargetDefault;

        const Metal::WEPipeline* preflight = nullptr;
        id<MTLRenderCommandEncoder> enc = nil;
        EncoderBindings localBindings;
        EncoderBindings* bindings = nullptr;
        bool standaloneEncoder = false;

        if (reuseSceneEncoder) {
            const bool continuingModelBatch =
                ctx.sceneEnc && ctx.modelSceneEncoder == ctx.sceneEnc;
            if (!continuingModelBatch) {
                ctx.modelSceneEncoder = nil;
                ctx.modelSceneEncoderDraws = 0;
            }
            const uint32_t maxDraws = modelEncoderReuseMaxDraws();
            if (continuingModelBatch && maxDraws > 0 &&
                ctx.modelSceneEncoderDraws >= maxDraws) {
                endSceneEncoderCtx(ctx, EncoderBreakReason::SubsystemBoundary);
            }
            id<MTLRenderCommandEncoder> previousEncoder = ctx.sceneEnc;
            enc = ensureSceneEncoderCtx(
                ctx, pass, ctx.full, combos,
                std::optional<uint8_t>(blendMode),
                !ctx.fullKnownEmpty,
                ctx.fullKnownEmpty,
                ctx.finalSceneClear,
                ctx.finalSceneWriteMask,
                &preflight,
                reuseGuardPreflight);
            if (!enc || !preflight || !preflight->ok || !preflight->pso) continue;
            if (enc != previousEncoder) {
                ctx.frameStats.materialEncoders++;
            }
            if (ctx.modelSceneEncoder != enc) {
                ctx.modelSceneEncoderDraws = 0;
            }
            ctx.modelSceneEncoder = enc;
            enc.label = @"modelSceneEnc";
            bindings = &ctx.sceneBindings;
        } else {
            preflight = m_we->get(
                pass.shaderName, combos, *ctx.assets,
                ctx.full.pixelFormat, blendMode,
                std::nullopt, -1,
                (uint8_t)std::max<NSUInteger>(1u, ctx.full.sampleCount),
                false, false, nullptr, depthPixelFormat);
            if (!preflight || !preflight->ok || !preflight->pso) continue;
            // Reflection snapshots and any scene-read dependency require the
            // previous shared render pass to be fully stored/resolved first.
            endSceneEncoderCtx(ctx, reflectionPass
                ? EncoderBreakReason::ReflectionSnapshot
                : EncoderBreakReason::ReadAfterWrite);
            ctx.modelSceneEncoder = nil;
            ctx.modelSceneEncoderDraws = 0;
        }

        if (!reuseSceneEncoder && reflectionPass && !texSlots[3]) {
            bool capturedReflection = false;
            if (!ctx.fullKnownEmpty) {
                id<MTLTexture> source = sampleableSceneTextureCtx(ctx, ctx.full, ctx.fullRtName);
                capturedReflection = updateMipMappedFrameBuffer(ctx.cmd, m_rts, source);
                if (capturedReflection) {
                    ctx.frameStats.blitEncoders++;
                }
            }
            if (capturedReflection) {
                texSlots[3] = m_rts.getTexture("_rt_MipMappedFrameBuffer");
                texNames[3] = "_rt_MipMappedFrameBuffer";
            } else {
                texSlots[3] = m_textures.blackTexture();
                texNames[3].clear();
            }
        }

        if (!reuseSceneEncoder) {
            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = ctx.full;
            rp.colorAttachments[0].loadAction =
                ctx.fullKnownEmpty ? MTLLoadActionClear : MTLLoadActionLoad;
            rp.colorAttachments[0].clearColor = ctx.finalSceneClear.value_or(
                MTLClearColorMake(0.0, 0.0, 0.0, 0.0));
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
                rp.depthAttachment.loadAction =
                    clearDepth ? MTLLoadActionClear : MTLLoadActionLoad;
                rp.depthAttachment.clearDepth = 1.0;
                rp.depthAttachment.storeAction = MTLStoreActionStore;
            }
            enc = [ctx.cmd renderCommandEncoderWithDescriptor:rp];
            if (!enc) continue;
            ctx.encoderBoundaryStats.noteStandaloneOpen(
                StandaloneEncoderSource::Model);
            if (clearDepth) {
                m_modelDepthClearedFrame = ctx.frameIndex;
            }
            enc.label = @"renderModelObject";
            localBindings.reset();
            bindings = &localBindings;
            standaloneEncoder = true;
            ctx.frameStats.renderEncoders++;
            ctx.frameStats.materialEncoders++;
            ctx.encoderBoundaryStats.noteLegacyStandalone(
                StandaloneEncoderSource::Model);
        }

        const bool drew = drawWEFullscreenIntoEncoder(enc, *ctx.assets, *ctx.scene, pass, ctx.full,
                                                      texSlots, &texNames, samplers, combos,
                                                      std::nullopt, objectAlpha, objectColor,
                                                      modelMatrix, viewProj, mvp,
                                                      std::nullopt, std::nullopt, std::nullopt,
                                                      WEQuadSpace::Scene, std::nullopt,
                                                      ctx.timeSeconds, bindings,
                                                      ctx.finalSceneWriteMask,
                                                      -1, 1.0f, std::nullopt, std::nullopt, 1.0f,
                                                      preflight, false, 0.0f, nil,
                                                      std::nullopt);
        if (!standaloneEncoder) {
            ctx.modelSceneEncoderDraws++;
        }
        if (standaloneEncoder) {
            [enc endEncoding];
            ctx.encoderBoundaryStats.noteStandaloneClose(
                StandaloneEncoderSource::Model);
        }
        if (drew) {
            ctx.fullKnownEmpty = false;
            ctx.writtenRTs.insert((__bridge const void*)ctx.full);
            if (envFlag("SCENE_DUMP_MODEL_RT", false)) {
                if (!standaloneEncoder) {
                    endSceneEncoderCtx(ctx, EncoderBreakReason::Debug);
                    ctx.modelSceneEncoder = nil;
                    ctx.modelSceneEncoderDraws = 0;
                }
                std::ostringstream label;
                label << "model_" << model.sceneIndex << "_" << model.id << "_" << model.name;
                scheduleObjectRtDump(ctx.cmd, ctx.full, label.str());
            }
        }
    }

    m_activeModelDraw = nullptr;
}

} // namespace SceneRuntime
