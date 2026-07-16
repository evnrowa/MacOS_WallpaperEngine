#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include <glm/geometric.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "RuntimeEnvOptions.h"
#include "SceneAngleUnits.h"
#include "TransformResolver.h"
#include "UserSettingAccessors.h"
#include "WallpaperEngine/Assets/AssetLocator.h"
#include "WallpaperEngine/Logging/Log.h"

namespace SceneRuntime {
namespace {

struct ShadowModelDraw {
    id<MTLBuffer> vertexBuffer = nil;
    id<MTLBuffer> indexBuffer = nil;
    NSUInteger indexCount = 0;
    glm::mat4 model = glm::mat4(1.0f);
    std::array<glm::vec3, 8> worldBounds = {};
    bool opaqueCaster = false;
    int objectId = -1;
};

glm::mat4 modelMatrixFromResolvedShadow(const ResolvedTransform& transform) {
    return resolvedModelWorldMatrix(transform);
}

std::array<glm::vec3, 8> transformedBounds(const SceneModelMesh& mesh,
                                            const glm::mat4& model) {
    std::array<glm::vec3, 8> corners = {};
    size_t i = 0;
    for (int z = 0; z < 2; ++z) {
        for (int y = 0; y < 2; ++y) {
            for (int x = 0; x < 2; ++x) {
                const glm::vec3 local(x ? mesh.boundsMax.x : mesh.boundsMin.x,
                                      y ? mesh.boundsMax.y : mesh.boundsMin.y,
                                      z ? mesh.boundsMax.z : mesh.boundsMin.z);
                corners[i++] = glm::vec3(model * glm::vec4(local, 1.0f));
            }
        }
    }
    return corners;
}

bool hasOpaqueCasterPass(const SceneModelObject& model) {
    if (model.materialPasses.empty()) return true;
    return std::any_of(model.materialPasses.begin(), model.materialPasses.end(),
                       [](const ScenePass& pass) {
        return pass.blending == WallpaperEngine::Data::Model::BlendingMode_Normal;
    });
}

glm::mat4 disabledProjection() {
    // A zero xyz projection has reverse-depth z <= .01, so the original
    // cascade outside test resolves it as fully lit without touching the RT.
    glm::mat4 matrix(0.0f);
    matrix[3][3] = 1.0f;
    return matrix;
}

void setMatrixRow(glm::mat4& matrix, int row, const glm::vec4& value) {
    matrix[0][row] = value.x;
    matrix[1][row] = value.y;
    matrix[2][row] = value.z;
    matrix[3][row] = value.w;
}

bool initializeShadowResources(id<MTLDevice> device,
                               SceneDirectionalShadowState& state) {
    if (state.depthPipeline && state.depthState && state.comparisonSampler &&
        state.atlas && state.tiles[0] && state.tiles[1] && state.tiles[2]) {
        return true;
    }
    if (state.initializationFailed || !device) return false;

    static constexpr const char kShadowMSLSource[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct ShadowVertexIn {
    float3 position [[attribute(0)]];
};

struct ShadowUniforms {
    float4x4 modelViewProjection;
};

vertex float4 we_directional_shadow_vertex(
    ShadowVertexIn in [[stage_in]],
    constant ShadowUniforms& uniforms [[buffer(1)]]) {
    return uniforms.modelViewProjection * float4(in.position, 1.0);
}
)MSL";
    NSString* const shadowMSL = [NSString stringWithUTF8String:kShadowMSLSource];

    NSError* error = nil;
    MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
    options.fastMathEnabled = YES;
    id<MTLLibrary> library = [device newLibraryWithSource:shadowMSL
                                                   options:options
                                                     error:&error];
    if (!library) {
        sLog.error("SceneDirectionalShadow: Metal library compile failed: ",
                   error ? error.localizedDescription.UTF8String : "unknown error");
        state.initializationFailed = true;
        return false;
    }

    MTLVertexDescriptor* vertexDescriptor = [[MTLVertexDescriptor alloc] init];
    vertexDescriptor.attributes[0].format = MTLVertexFormatFloat3;
    vertexDescriptor.attributes[0].offset = 0;
    vertexDescriptor.attributes[0].bufferIndex = 0;
    vertexDescriptor.layouts[0].stride = sizeof(SceneModelVertex);
    vertexDescriptor.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;

    MTLRenderPipelineDescriptor* pipelineDescriptor =
        [[MTLRenderPipelineDescriptor alloc] init];
    pipelineDescriptor.label = @"SceneDirectionalShadowDepth";
    pipelineDescriptor.vertexFunction =
        [library newFunctionWithName:@"we_directional_shadow_vertex"];
    pipelineDescriptor.vertexDescriptor = vertexDescriptor;
    pipelineDescriptor.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    pipelineDescriptor.rasterSampleCount = 1;
    state.depthPipeline =
        [device newRenderPipelineStateWithDescriptor:pipelineDescriptor error:&error];
    if (!state.depthPipeline) {
        sLog.error("SceneDirectionalShadow: depth pipeline creation failed: ",
                   error ? error.localizedDescription.UTF8String : "unknown error");
        state.initializationFailed = true;
        return false;
    }

    MTLDepthStencilDescriptor* depthDescriptor =
        [[MTLDepthStencilDescriptor alloc] init];
    depthDescriptor.depthWriteEnabled = YES;
    depthDescriptor.depthCompareFunction = MTLCompareFunctionGreaterEqual;
    state.depthState = [device newDepthStencilStateWithDescriptor:depthDescriptor];

    MTLSamplerDescriptor* samplerDescriptor = [[MTLSamplerDescriptor alloc] init];
    samplerDescriptor.minFilter = MTLSamplerMinMagFilterLinear;
    samplerDescriptor.magFilter = MTLSamplerMinMagFilterLinear;
    samplerDescriptor.sAddressMode = MTLSamplerAddressModeClampToEdge;
    samplerDescriptor.tAddressMode = MTLSamplerAddressModeClampToEdge;
    samplerDescriptor.compareFunction = MTLCompareFunctionGreaterEqual;
    state.comparisonSampler = [device newSamplerStateWithDescriptor:samplerDescriptor];

    MTLTextureDescriptor* tileDescriptor = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                    width:SceneDirectionalShadowState::kTileSize
                                   height:SceneDirectionalShadowState::kTileSize
                                mipmapped:NO];
    tileDescriptor.storageMode = MTLStorageModePrivate;
    tileDescriptor.usage = MTLTextureUsageRenderTarget;
    for (uint32_t i = 0; i < SceneDirectionalShadowState::kCascadeCount; ++i) {
        state.tiles[i] = [device newTextureWithDescriptor:tileDescriptor];
        state.tiles[i].label = [NSString stringWithFormat:@"DirectionalShadowTile%u", i];
    }

    MTLTextureDescriptor* atlasDescriptor = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                    width:SceneDirectionalShadowState::kTileSize *
                                          SceneDirectionalShadowState::kCascadeCount
                                   height:SceneDirectionalShadowState::kTileSize
                                mipmapped:NO];
    atlasDescriptor.storageMode = MTLStorageModePrivate;
    atlasDescriptor.usage = MTLTextureUsageShaderRead;
    state.atlas = [device newTextureWithDescriptor:atlasDescriptor];
    state.atlas.label = @"DirectionalShadowAtlas3x1";

    for (uint32_t i = 0; i < SceneDirectionalShadowState::kCascadeCount; ++i) {
        state.atlasTransform[i] = glm::vec4(
            static_cast<float>(i) / SceneDirectionalShadowState::kCascadeCount,
            0.0f,
            1.0f / SceneDirectionalShadowState::kCascadeCount,
            1.0f);
    }

    const bool ok = state.depthState && state.comparisonSampler && state.atlas &&
                    state.tiles[0] && state.tiles[1] && state.tiles[2];
    state.initializationFailed = !ok;
    return ok;
}

} // namespace

void SceneRenderer::renderDirectionalShadowPhase(RenderFrameContext& ctx) {
    m_activeSceneLights.shadowProjection.clear();
    m_activeSceneLights.shadowProjectionTransform.clear();
    m_activeSceneLights.directionalShadowAtlas = nil;
    m_activeSceneLights.directionalShadowSampler = nil;

    if (!envFlag("SCENE_DIRECTIONAL_SHADOWS", true) ||
        !ctx.scene || !ctx.assets || !ctx.cmd || !ctx.transformResolver ||
        m_activeSceneLights.directionalColor.empty()) {
        return;
    }

    if (m_directionalShadow.sceneIdentity != ctx.scene) {
        m_directionalShadow.invalidateCascades();
        m_directionalShadow.sceneIdentity = ctx.scene;
    }

    const SceneLight* shadowLight = nullptr;
    int activeDirectionalIndex = 0;
    for (const SceneLight& light : ctx.scene->lights) {
        if (light.type != SceneLight::Type::Directional ||
            !ctx.transformResolver->resolveLightVisible(light)) {
            continue;
        }
        const float intensity =
            std::max(0.0f, floatFromSetting(light.intensity).value_or(1.0f));
        if (intensity <= 0.0f) continue;
        if (activeDirectionalIndex >=
            static_cast<int>(m_activeSceneLights.directionalColor.size())) {
            break;
        }
        if (!shadowLight && light.castShadow) {
            shadowLight = &light;
            m_directionalShadow.directionalLightIndex = activeDirectionalIndex;
        }
        ++activeDirectionalIndex;
    }
    if (!shadowLight || m_directionalShadow.directionalLightIndex < 0) return;

    std::array<float, SceneDirectionalShadowState::kCascadeCount> distances = {
        floatFromSetting(shadowLight->cascadeDistance0).value_or(0.0f),
        floatFromSetting(shadowLight->cascadeDistance1).value_or(0.0f),
        floatFromSetting(shadowLight->cascadeDistance2).value_or(0.0f)};
    if (!(distances[0] > 0.0f && distances[1] > distances[0] &&
          distances[2] > distances[1])) {
        return;
    }
    if (envFlag("SCENE_DIRECTIONAL_SHADOW_TRACE", false) && ctx.frameIndex == 0) {
        const ResolvedTransform lightTransform =
            ctx.transformResolver->resolveLightTransform(*shadowLight);
        sLog.out("[DirectionalShadowLight] id=", shadowLight->id,
                 " controlPoint=", shadowLight->controlPoint,
                 " origin=", lightTransform.origin.x, ",",
                 lightTransform.origin.y, ",", lightTransform.origin.z,
                 " cascadeDistances=", distances[0], ",", distances[1], ",",
                 distances[2]);
    }

    if (!initializeShadowResources(m_device, m_directionalShadow)) return;

    std::vector<ShadowModelDraw> models;
    models.reserve(ctx.scene->models.size());
    for (const SceneModelObject& model : ctx.scene->models) {
        if (!model.castShadow || model.modelFile.empty() ||
            !ctx.transformResolver->resolveModelVisible(model)) {
            continue;
        }
        SceneModelMeshCacheState* cache = ensureModelMeshCache(*ctx.assets, model);
        if (!cache || !cache->vertexBuffer || !cache->indexBuffer ||
            cache->indexCount == 0) {
            continue;
        }
        ShadowModelDraw draw;
        draw.vertexBuffer = cache->vertexBuffer;
        draw.indexBuffer = cache->indexBuffer;
        draw.indexCount = cache->indexCount;
        draw.model = modelMatrixFromResolvedShadow(
            ctx.transformResolver->resolveModelTransform(model));
        draw.worldBounds = transformedBounds(cache->mesh, draw.model);
        draw.opaqueCaster = hasOpaqueCasterPass(model);
        draw.objectId = model.id;
        models.push_back(std::move(draw));
    }
    if (models.empty()) return;

    // Saturn's captured shadow pass submits one instance and its first active
    // matrix is the 8-unit (far) tile. The two tiny matrices in the lighting
    // buffer are persistent views for small bodies, not a round-robin update
    // of the moving planet. Keep the dominant-model path on the far tile each
    // frame so animated model transforms and the receiver never diverge.
    const uint32_t cascade = SceneDirectionalShadowState::kCascadeCount - 1u;
    m_directionalShadow.validMask &= static_cast<uint8_t>(1u << cascade);

    glm::vec3 lightDirection = glm::vec3(
        m_activeSceneLights.directionalDirection[
            static_cast<size_t>(m_directionalShadow.directionalLightIndex)]);
    if (glm::dot(lightDirection, lightDirection) <= 1e-10f) return;
    lightDirection = glm::normalize(lightDirection);

    glm::vec3 shadowRight = glm::cross(glm::vec3(0.0f, 1.0f, 0.0f),
                                      lightDirection);
    if (glm::dot(shadowRight, shadowRight) <= 1e-8f) {
        shadowRight = glm::cross(glm::vec3(0.0f, 0.0f, 1.0f),
                                 lightDirection);
    }
    shadowRight = glm::normalize(shadowRight);
    const glm::vec3 shadowUp = glm::normalize(
        glm::cross(lightDirection, shadowRight));

    const float farDistance = distances[cascade];
    // Anchor the cascade set to the dominant opaque caster.  WE's captured
    // Saturn matrices are object-focused (the far tile follows the planet),
    // while the two small persistent tiles can retain older satellite views.
    // A pure camera-slice center misses the planet in scenes whose script
    // keeps the camera at the origin and moves the entire model system.
    glm::vec3 sliceCenter = ctx.scene->cameraCenter;
    float largestCasterExtent2 = -1.0f;
    for (const ShadowModelDraw& draw : models) {
        if (!draw.opaqueCaster) continue;
        glm::vec3 boundsMin(std::numeric_limits<float>::max());
        glm::vec3 boundsMax(std::numeric_limits<float>::lowest());
        for (const glm::vec3& corner : draw.worldBounds) {
            boundsMin = glm::min(boundsMin, corner);
            boundsMax = glm::max(boundsMax, corner);
        }
        const glm::vec3 extent = boundsMax - boundsMin;
        const float extent2 = glm::dot(extent, extent);
        if (extent2 > largestCasterExtent2) {
            largestCasterExtent2 = extent2;
            sliceCenter = 0.5f * (boundsMin + boundsMax);
        }
    }

    const float extent = std::max(farDistance, 0.001f);
    const float texelWorld = extent /
        static_cast<float>(SceneDirectionalShadowState::kTileSize);
    const float centerRight = std::round(glm::dot(shadowRight, sliceCenter) /
                                         texelWorld) * texelWorld;
    const float centerUp = std::round(glm::dot(shadowUp, sliceCenter) /
                                      texelWorld) * texelWorld;
    const float halfExtent = extent * 0.5f;

    float minLight = std::numeric_limits<float>::max();
    float maxLight = std::numeric_limits<float>::lowest();
    bool foundReceiver = false;
    for (const ShadowModelDraw& draw : models) {
        float minRight = std::numeric_limits<float>::max();
        float maxRight = std::numeric_limits<float>::lowest();
        float minUp = std::numeric_limits<float>::max();
        float maxUp = std::numeric_limits<float>::lowest();
        float boundsMinLight = std::numeric_limits<float>::max();
        float boundsMaxLight = std::numeric_limits<float>::lowest();
        for (const glm::vec3& corner : draw.worldBounds) {
            const float r = glm::dot(shadowRight, corner);
            const float u = glm::dot(shadowUp, corner);
            const float l = glm::dot(lightDirection, corner);
            minRight = std::min(minRight, r);
            maxRight = std::max(maxRight, r);
            minUp = std::min(minUp, u);
            maxUp = std::max(maxUp, u);
            boundsMinLight = std::min(boundsMinLight, l);
            boundsMaxLight = std::max(boundsMaxLight, l);
        }
        const bool intersects =
            maxRight >= centerRight - halfExtent &&
            minRight <= centerRight + halfExtent &&
            maxUp >= centerUp - halfExtent &&
            minUp <= centerUp + halfExtent;
        if (!intersects) continue;
        if (envFlag("SCENE_DIRECTIONAL_SHADOW_TRACE", false) &&
            ctx.frameIndex < SceneDirectionalShadowState::kCascadeCount) {
            sLog.out("[DirectionalShadowBounds] frame=", ctx.frameIndex,
                     " cascade=", cascade,
                     " object=", draw.objectId,
                     " r=", minRight, "..", maxRight,
                     " u=", minUp, "..", maxUp,
                     " l=", boundsMinLight, "..", boundsMaxLight,
                     " caster=", draw.opaqueCaster ? 1 : 0);
        }
        minLight = std::min(minLight, boundsMinLight);
        maxLight = std::max(maxLight, boundsMaxLight);
        foundReceiver = true;
    }
    if (!foundReceiver) {
        m_directionalShadow.projection[cascade] = disabledProjection();
        m_directionalShadow.validMask &= static_cast<uint8_t>(~(1u << cascade));
        return;
    }

    const float depthSpan = std::max(maxLight - minLight, 0.001f);
    const float depthPadding = std::max(0.01f, depthSpan * 0.05f);
    minLight -= depthPadding;
    maxLight += depthPadding;
    const float inverseDepthSpan = 1.0f / (maxLight - minLight);

    glm::mat4 casterProjection(1.0f);
    setMatrixRow(casterProjection, 0,
                 glm::vec4(shadowRight * (2.0f / extent),
                           -2.0f * centerRight / extent));
    setMatrixRow(casterProjection, 1,
                 glm::vec4(shadowUp * (2.0f / extent),
                           -2.0f * centerUp / extent));
    setMatrixRow(casterProjection, 2,
                 glm::vec4(lightDirection * inverseDepthSpan,
                           -minLight * inverseDepthSpan));
    setMatrixRow(casterProjection, 3, glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));

    glm::mat4 samplingProjection = casterProjection;
    // The original RDC has a +0.0005 receiver-reference offset. Metal's
    // imported direct-model winding retains the visible-facing triangles in
    // this pass, and the 256px far tile otherwise produces quantized bands on
    // large curved meshes; the conservative bias below is the smallest clean
    // value in the Saturn A/B while preserving its projected ring shadow.
    samplingProjection[3][2] += 0.01f;

    MTLRenderPassDescriptor* renderPass = [MTLRenderPassDescriptor renderPassDescriptor];
    renderPass.depthAttachment.texture = m_directionalShadow.tiles[cascade];
    renderPass.depthAttachment.loadAction = MTLLoadActionClear;
    renderPass.depthAttachment.storeAction = MTLStoreActionStore;
    renderPass.depthAttachment.clearDepth = 0.0;

    id<MTLRenderCommandEncoder> encoder =
        [ctx.cmd renderCommandEncoderWithDescriptor:renderPass];
    if (!encoder) return;
    ctx.encoderBoundaryStats.noteStandaloneOpen(
        StandaloneEncoderSource::Shadow);
    encoder.label = [NSString stringWithFormat:@"DirectionalShadowCascade%u", cascade];
    [encoder setRenderPipelineState:m_directionalShadow.depthPipeline];
    [encoder setDepthStencilState:m_directionalShadow.depthState];
    [encoder setCullMode:MTLCullModeFront];

    NSUInteger casterCount = 0;
    for (const ShadowModelDraw& draw : models) {
        if (!draw.opaqueCaster) continue;
        const glm::mat4 mvp = casterProjection * draw.model;
        [encoder setVertexBuffer:draw.vertexBuffer offset:0 atIndex:0];
        [encoder setVertexBytes:&mvp length:sizeof(mvp) atIndex:1];
        [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexCount:draw.indexCount
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:draw.indexBuffer
                     indexBufferOffset:0];
        ++casterCount;
    }
    [encoder endEncoding];
    ctx.encoderBoundaryStats.noteStandaloneClose(
        StandaloneEncoderSource::Shadow);
    ctx.frameStats.renderEncoders++;
    ctx.frameStats.otherEncoders++;
    ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Shadow);

    id<MTLBlitCommandEncoder> blit = [ctx.cmd blitCommandEncoder];
    if (!blit) return;
    blit.label = @"DirectionalShadowAtlasUpdate";
    [blit copyFromTexture:m_directionalShadow.tiles[cascade]
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(SceneDirectionalShadowState::kTileSize,
                                      SceneDirectionalShadowState::kTileSize, 1)
                toTexture:m_directionalShadow.atlas
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(
            cascade * SceneDirectionalShadowState::kTileSize, 0, 0)];
    if (envFlag("SCENE_DIRECTIONAL_SHADOW_TRACE", false)) {
        static int s_depthReadbacks = 0;
        if (s_depthReadbacks++ < 3) {
            const NSUInteger rowBytes =
                SceneDirectionalShadowState::kTileSize * sizeof(float);
            id<MTLBuffer> depthReadback = [m_device
                newBufferWithLength:rowBytes * SceneDirectionalShadowState::kTileSize
                            options:MTLResourceStorageModeShared];
            if (depthReadback) {
                [blit copyFromTexture:m_directionalShadow.tiles[cascade]
                          sourceSlice:0
                          sourceLevel:0
                         sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(
                               SceneDirectionalShadowState::kTileSize,
                               SceneDirectionalShadowState::kTileSize, 1)
                             toBuffer:depthReadback
                    destinationOffset:0
               destinationBytesPerRow:rowBytes
             destinationBytesPerImage:rowBytes *
                                      SceneDirectionalShadowState::kTileSize];
                [ctx.cmd addCompletedHandler:^(__unused id<MTLCommandBuffer> completed) {
                    const float* depth = static_cast<const float*>(depthReadback.contents);
                    const size_t count =
                        SceneDirectionalShadowState::kTileSize *
                        SceneDirectionalShadowState::kTileSize;
                    float minimum = 1.0f;
                    float maximum = 0.0f;
                    size_t written = 0;
                    for (size_t i = 0; i < count; ++i) {
                        minimum = std::min(minimum, depth[i]);
                        maximum = std::max(maximum, depth[i]);
                        if (depth[i] > 0.0f) ++written;
                    }
                    sLog.out("[DirectionalShadowDepth] cascade=", cascade,
                             " min=", minimum,
                             " max=", maximum,
                             " written=", written, "/", count);
                }];
            }
        }
    }
    [blit endEncoding];
    ctx.frameStats.blitEncoders++;

    m_directionalShadow.projection[cascade] = samplingProjection;
    m_directionalShadow.validMask |= static_cast<uint8_t>(1u << cascade);

    const size_t projectionCount =
        m_activeSceneLights.directionalColor.size() *
        SceneDirectionalShadowState::kCascadeCount;
    m_activeSceneLights.shadowProjection.assign(projectionCount,
                                                 disabledProjection());
    m_activeSceneLights.shadowProjectionTransform.assign(projectionCount,
                                                          glm::vec4(0.0f));
    const size_t base =
        static_cast<size_t>(m_directionalShadow.directionalLightIndex) *
        SceneDirectionalShadowState::kCascadeCount;
    for (uint32_t i = 0; i < SceneDirectionalShadowState::kCascadeCount; ++i) {
        if ((m_directionalShadow.validMask & (1u << i)) != 0) {
            m_activeSceneLights.shadowProjection[base + i] =
                m_directionalShadow.projection[i];
            m_activeSceneLights.shadowProjectionTransform[base + i] =
                m_directionalShadow.atlasTransform[i];
        }
    }
    m_activeSceneLights.directionalShadowAtlas = m_directionalShadow.atlas;
    m_activeSceneLights.directionalShadowSampler =
        m_directionalShadow.comparisonSampler;

    if (envFlag("SCENE_DIRECTIONAL_SHADOW_TRACE", false)) {
        sLog.out("[DirectionalShadow] frame=", ctx.frameIndex,
                 " lightIndex=", m_directionalShadow.directionalLightIndex,
                 " cascade=", cascade,
                 " validMask=", static_cast<int>(m_directionalShadow.validMask),
                 " extent=", extent,
                 " center=", centerRight, ",", centerUp,
                 " depth=", minLight, "..", maxLight,
                 " models=", models.size(),
                 " casters=", casterCount);
    }
}

} // namespace SceneRuntime
