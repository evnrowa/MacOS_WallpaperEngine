// SceneRendererWEVertexGeometry.mm — WE vertex and final geometry dispatch extracted from SceneRendererDraw.mm.
#import "SceneRenderer.h"

#import <Foundation/Foundation.h>

#include "Assets/TextureLoader.h"
#include "Metal/UniformRing.h"
#include "Metal/WEEffectPipelineCache.h"
#include "RuntimeEnvOptions.h"
#include "WEQuadGeometry.h"

#include "WallpaperEngine/Logging/Log.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace SceneRuntime {

std::optional<glm::vec4> SceneRenderer::bindWEVertexGeometryCtx(
    id<MTLRenderCommandEncoder> enc,
    const Metal::WEPipeline& pipeline,
    const std::string& shaderBase,
    const std::array<std::string, 16>* textureNames,
    float timeSeconds,
    std::optional<vector_float2> uvScale,
    std::optional<vector_float2> uvOffset,
    WEQuadSpace quadSpace,
    const std::optional<std::array<WEQuadVertex, 6>>& customVertices,
    bool pipelineHasSkinning,
    EncoderBindings* bindings) {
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
                pipeline.vsUniforms.find("g_Texture0Translation") ||
                pipeline.fsUniforms.find("g_Texture0Translation") ||
                pipeline.vsUniforms.find("g_Texture0Rotation") ||
                pipeline.fsUniforms.find("g_Texture0Rotation") ||
                hasPlainTextureTransform(pipeline.vsPlainUniforms) ||
                hasPlainTextureTransform(pipeline.fsPlainUniforms);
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
    if (m_activeEffectDomainBatchVertices &&
        !m_activeEffectDomainBatchVertices->empty()) {
        const auto& vertices = *m_activeEffectDomainBatchVertices;
        const size_t vertexBytesLen = sizeof(WEQuadVertex) * vertices.size();
        if (vertexBytesLen <= 4096) {
            [enc setVertexBytes:vertices.data()
                         length:vertexBytesLen
                        atIndex:pipeline.vertexBufferIndex];
        } else {
            auto alloc = m_uniformRing
                ? m_uniformRing->allocate(vertexBytesLen)
                : Metal::UniformRing::Allocation{};
            if (alloc.valid()) {
                ::memcpy(alloc.ptr, vertices.data(), vertexBytesLen);
                [enc setVertexBuffer:alloc.buffer
                              offset:alloc.offset
                             atIndex:pipeline.vertexBufferIndex];
            } else {
                id<MTLBuffer> vb = [m_device
                    newBufferWithBytes:vertices.data()
                                  length:vertexBytesLen
                                 options:MTLResourceStorageModeShared];
                [enc setVertexBuffer:vb
                              offset:0
                             atIndex:pipeline.vertexBufferIndex];
            }
        }
    } else if (m_activeModelDraw && m_activeModelDraw->vertexBuffer && m_activeModelDraw->indexBuffer) {
        if (!bindings || shouldBindVertexBuffer(*bindings, pipeline.vertexBufferIndex,
                                                 m_activeModelDraw->vertexBuffer, 0)) {
            [enc setVertexBuffer:m_activeModelDraw->vertexBuffer
                           offset:0
                          atIndex:pipeline.vertexBufferIndex];
        }
    } else if (pipelineHasSkinning && m_activePuppetSkinning && m_activePuppetSkinning->hasVertices()) {
        const WESkinVertex* skinVerts = m_activePuppetSkinning->selectedData();
        const size_t skinVertexCount = m_activePuppetSkinning->selectedCount();
        const size_t vertexBytesLen = sizeof(WESkinVertex) * skinVertexCount;
        if (vertexBytesLen <= 4096) {
            [enc setVertexBytes:skinVerts
                         length:vertexBytesLen
                        atIndex:pipeline.vertexBufferIndex];
        } else {
            auto alloc = m_uniformRing ? m_uniformRing->allocate(vertexBytesLen) : Metal::UniformRing::Allocation{};
            if (alloc.valid()) {
                ::memcpy(alloc.ptr, skinVerts, vertexBytesLen);
                if (!bindings || shouldBindVertexBuffer(*bindings, pipeline.vertexBufferIndex, alloc.buffer, alloc.offset)) {
                    [enc setVertexBuffer:alloc.buffer offset:alloc.offset atIndex:pipeline.vertexBufferIndex];
                }
            } else {
                id<MTLBuffer> vb = [m_device newBufferWithBytes:skinVerts
                                                         length:vertexBytesLen
                                                        options:MTLResourceStorageModeShared];
                [enc setVertexBuffer:vb offset:0 atIndex:pipeline.vertexBufferIndex];
            }
        }
    } else if (customVertices.has_value()) {
        std::array<WEQuadVertex, 6> vertices = *customVertices;
        applyVertexSpritesheetUv(vertices);
        const size_t vertexBytesLen = sizeof(WEQuadVertex) * vertices.size();
        if (!bindings || shouldBindBytes(*bindings, true, pipeline.vertexBufferIndex, vertices.data(), vertexBytesLen)) {
            [enc setVertexBytes:vertices.data()
                         length:vertexBytesLen
                        atIndex:pipeline.vertexBufferIndex];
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
            if (!bindings || shouldBindBytes(*bindings, true, pipeline.vertexBufferIndex, verts.data(), sizeof(verts))) {
                [enc setVertexBytes:verts.data() length:sizeof(verts) atIndex:pipeline.vertexBufferIndex];
            }
        } else if (vertexSpritesheetUv.has_value()) {
            auto verts = makeWEFullscreenVertices(
                WEQuadSpace::Scene,
                vector_float2{1.0f, 1.0f},
                vector_float2{0.0f, 0.0f});
            applyVertexSpritesheetUv(verts);
            if (!bindings || shouldBindBytes(*bindings, true, pipeline.vertexBufferIndex,
                                              verts.data(), sizeof(verts))) {
                [enc setVertexBytes:verts.data()
                             length:sizeof(verts)
                            atIndex:pipeline.vertexBufferIndex];
            }
        } else {
            if (!bindings || shouldBindVertexBuffer(*bindings, pipeline.vertexBufferIndex, m_fullscreenVB, 0)) {
                [enc setVertexBuffer:m_fullscreenVB offset:0 atIndex:pipeline.vertexBufferIndex];
            }
        }
    }
    if (!activeSpritesheetUv) return std::nullopt;
    return glm::vec4(activeSpritesheetUv->u0,
                     activeSpritesheetUv->v0,
                     activeSpritesheetUv->du,
                     activeSpritesheetUv->dv);
}

bool SceneRenderer::drawWEBoundGeometryCtx(
    id<MTLRenderCommandEncoder> enc,
    const Metal::WEPipeline& pipeline,
    bool pipelineHasSkinning,
    EncoderBindings* bindings) {
    static constexpr size_t kMetalInlineBytesLimit = 4096;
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
                                 pipeline.bonesBufferIndex,
                                 pipeline.bonesBufferSize);
        const std::vector<float>& previousDefault =
            m_activePuppetSkinning->previousBoneMatrices.empty()
                ? m_activePuppetSkinning->boneMatrices
                : m_activePuppetSkinning->previousBoneMatrices;
        bindSkinningMatrixBuffer(previousDefault,
                                 pipeline.previousBonesBufferIndex,
                                 pipeline.previousBonesBufferSize);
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
    const NSUInteger vertexCount =
        (m_activeEffectDomainBatchVertices &&
         !m_activeEffectDomainBatchVertices->empty())
            ? (NSUInteger)m_activeEffectDomainBatchVertices->size()
            : ((pipelineHasSkinning && m_activePuppetSkinning &&
                m_activePuppetSkinning->hasVertices())
                   ? (NSUInteger)m_activePuppetSkinning->selectedCount()
                   : 6);
    const MTLPrimitiveType primitiveType =
        (pipelineHasSkinning && m_activePuppetSkinning &&
         m_activePuppetSkinning->triangleStrip)
            ? MTLPrimitiveTypeTriangleStrip
            : MTLPrimitiveTypeTriangle;
    [enc drawPrimitives:primitiveType vertexStart:0 vertexCount:vertexCount];
    return true;
}

} // namespace SceneRuntime
