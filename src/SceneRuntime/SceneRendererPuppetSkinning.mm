// SceneRendererPuppetSkinning.mm - puppet skinning construction extracted from SceneRendererImageObject.mm.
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

namespace {

void tracePuppetCenterProbe(
    const SceneObject& obj, const PuppetSkinningData& skin,
    const glm::mat4& puppetMvp) {
    // SCENE_PUPPET_CENTER_PROBE=<id[,id...]> logs the same CPU
    // skinning transform used by the Metal shader, then compares a
    // source-space vertex cluster around an attachment with that
    // attachment's rigid bone transform.  This is intentionally
    // env-gated because it is only useful while diagnosing parent
    // puppet / child attachment drift.
    static const std::vector<int> kCenterProbeIds = []() {
        std::vector<int> ids;
        const char* s = ::getenv("SCENE_PUPPET_CENTER_PROBE");
        if (!s || !*s) return ids;
        const char* p = s;
        while (*p) {
            while (*p == ' ' || *p == ',' || *p == '\t') ++p;
            if (!*p) break;
            char* end = nullptr;
            const long value = std::strtol(p, &end, 10);
            if (end == p) break;
            ids.push_back(static_cast<int>(value));
            p = end;
        }
        return ids;
    }();
    if (!kCenterProbeIds.empty() &&
        std::find(kCenterProbeIds.begin(), kCenterProbeIds.end(), obj.id) != kCenterProbeIds.end()) {
        static const std::string kCenterProbeAttachment = []() {
            const char* s = ::getenv("SCENE_PUPPET_CENTER_ATTACH");
            return std::string((s && *s) ? s : "头发");
        }();
        static const float kCenterProbeRadius = []() {
            const char* s = ::getenv("SCENE_PUPPET_CENTER_RADIUS");
            if (!s || !*s) return 180.0f;
            char* end = nullptr;
            const float value = std::strtof(s, &end);
            return (end != s && value > 0.0f) ? value : 180.0f;
        }();

        const auto skinPoint = [&](const WESkinVertex& v) {
            const glm::vec3 p(v.px, v.py, v.pz);
            glm::vec3 out(0.0f);
            float weightSum = 0.0f;
            for (int j = 0; j < 4; ++j) {
                const float w = v.blendWeights[j];
                if (w <= 0.0f) continue;
                const int b = static_cast<int>(v.blendIndices[j]);
                if (b < 0 || b >= skin.boneCount) continue;
                const float* m = &skin.boneMatrices[static_cast<size_t>(b) * 16u];
                const glm::vec3 q(
                    m[0] * p.x + m[4] * p.y + m[8]  * p.z + m[12],
                    m[1] * p.x + m[5] * p.y + m[9]  * p.z + m[13],
                    m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]);
                out += q * w;
                weightSum += w;
            }
            if (weightSum <= 0.0f) return p;
            return out / weightSum;
        };

        auto extendBounds = [](const glm::vec3& p, glm::vec2& mn, glm::vec2& mx,
                               float& minZ, float& maxZ) {
            mn.x = std::min(mn.x, p.x);
            mn.y = std::min(mn.y, p.y);
            mx.x = std::max(mx.x, p.x);
            mx.y = std::max(mx.y, p.y);
            minZ = std::min(minZ, p.z);
            maxZ = std::max(maxZ, p.z);
        };

        glm::vec2 allMin(std::numeric_limits<float>::max());
        glm::vec2 allMax(-std::numeric_limits<float>::max());
        glm::vec2 ndcMin(std::numeric_limits<float>::max());
        glm::vec2 ndcMax(-std::numeric_limits<float>::max());
        glm::vec2 clusterMin(std::numeric_limits<float>::max());
        glm::vec2 clusterMax(-std::numeric_limits<float>::max());
        float allMinZ = std::numeric_limits<float>::max();
        float allMaxZ = -std::numeric_limits<float>::max();
        float clusterMinZ = std::numeric_limits<float>::max();
        float clusterMaxZ = -std::numeric_limits<float>::max();
        size_t clusterCount = 0;

        const auto restAttachment = obj.puppetController->getRestAttachmentTransform3D(kCenterProbeAttachment);
        const auto animatedAttachment = obj.puppetController->getAttachmentTransform3D(kCenterProbeAttachment);
        const glm::vec2 restAttachmentPoint = restAttachment.has_value()
            ? glm::vec2((*restAttachment)[3][0], (*restAttachment)[3][1])
            : glm::vec2(0.0f);
        const float radius2 = kCenterProbeRadius * kCenterProbeRadius;

        const auto& skinVertices = skin.vertexData();
        for (const auto& v : skinVertices) {
            const glm::vec3 skinned = skinPoint(v);
            extendBounds(skinned, allMin, allMax, allMinZ, allMaxZ);
            const glm::vec4 clip = puppetMvp * glm::vec4(skinned, 1.0f);
            const float invW = std::fabs(clip.w) > 1.0e-6f ? (1.0f / clip.w) : 1.0f;
            const glm::vec2 ndc(clip.x * invW, clip.y * invW);
            ndcMin = glm::min(ndcMin, ndc);
            ndcMax = glm::max(ndcMax, ndc);
            if (restAttachment.has_value()) {
                const float dx = v.px - restAttachmentPoint.x;
                const float dy = v.py - restAttachmentPoint.y;
                if ((dx * dx + dy * dy) <= radius2) {
                    extendBounds(skinned, clusterMin, clusterMax, clusterMinZ, clusterMaxZ);
                    ++clusterCount;
                }
            }
        }

        if (!skinVertices.empty()) {
            const glm::vec2 allCenter = (allMin + allMax) * 0.5f;
            const glm::vec2 clusterCenter = clusterCount > 0
                ? (clusterMin + clusterMax) * 0.5f
                : glm::vec2(std::numeric_limits<float>::quiet_NaN());
            const glm::vec2 animatedAttachmentPoint = animatedAttachment.has_value()
                ? glm::vec2((*animatedAttachment)[3][0], (*animatedAttachment)[3][1])
                : glm::vec2(std::numeric_limits<float>::quiet_NaN());

            struct CenterProbeBaseline {
                bool hasAll = false;
                bool hasCluster = false;
                bool hasAttachment = false;
                glm::vec2 all = glm::vec2(0.0f);
                glm::vec2 cluster = glm::vec2(0.0f);
                glm::vec2 attachment = glm::vec2(0.0f);
            };
            static std::unordered_map<int, CenterProbeBaseline> s_centerProbeBaseline;
            CenterProbeBaseline& base = s_centerProbeBaseline[obj.id];
            if (!base.hasAll) {
                base.hasAll = true;
                base.all = allCenter;
            }
            if (clusterCount > 0 && !base.hasCluster) {
                base.hasCluster = true;
                base.cluster = clusterCenter;
            }
            if (animatedAttachment.has_value() && !base.hasAttachment) {
                base.hasAttachment = true;
                base.attachment = animatedAttachmentPoint;
            }

            const glm::vec2 allDelta = allCenter - base.all;
            const glm::vec2 clusterDelta = base.hasCluster ? (clusterCenter - base.cluster) : glm::vec2(0.0f);
            const glm::vec2 attachmentDelta = base.hasAttachment ? (animatedAttachmentPoint - base.attachment) : glm::vec2(0.0f);
            std::fprintf(stderr,
                "[PuppetCenterProbe] id=%d name=%s attach=%s allCenter=%g,%g allDelta=%g,%g "
                "allBounds=(%g,%g)-(%g,%g) allZ=%g,%g "
                "ndcBounds=(%g,%g)-(%g,%g) "
                "clusterCount=%zu clusterCenter=%g,%g clusterDelta=%g,%g "
                "clusterBounds=(%g,%g)-(%g,%g) clusterZ=%g,%g "
                "restAttach=%g,%g animAttach=%g,%g attachDelta=%g,%g radius=%g\n",
                obj.id, obj.name.c_str(), kCenterProbeAttachment.c_str(),
                allCenter.x, allCenter.y, allDelta.x, allDelta.y,
                allMin.x, allMin.y, allMax.x, allMax.y,
                allMinZ, allMaxZ,
                ndcMin.x, ndcMin.y, ndcMax.x, ndcMax.y,
                clusterCount, clusterCenter.x, clusterCenter.y, clusterDelta.x, clusterDelta.y,
                clusterCount > 0 ? clusterMin.x : std::numeric_limits<float>::quiet_NaN(),
                clusterCount > 0 ? clusterMin.y : std::numeric_limits<float>::quiet_NaN(),
                clusterCount > 0 ? clusterMax.x : std::numeric_limits<float>::quiet_NaN(),
                clusterCount > 0 ? clusterMax.y : std::numeric_limits<float>::quiet_NaN(),
                clusterCount > 0 ? clusterMinZ : std::numeric_limits<float>::quiet_NaN(),
                clusterCount > 0 ? clusterMaxZ : std::numeric_limits<float>::quiet_NaN(),
                restAttachmentPoint.x, restAttachmentPoint.y,
                animatedAttachmentPoint.x, animatedAttachmentPoint.y,
                attachmentDelta.x, attachmentDelta.y,
                kCenterProbeRadius);
            static const int kPuppetProbeLevelForCenter = []() {
                const char* s = ::getenv("SCENE_PUPPET_PROBE");
                if (!s || !*s) return 0;
                return (int)(s[0] - '0');
            }();
            if (kPuppetProbeLevelForCenter >= 3) {
                const size_t n = std::min<size_t>(12, skinVertices.size());
                for (size_t i = 0; i < n; ++i) {
                    const WESkinVertex& v = skinVertices[i];
                    const glm::vec3 skinned = skinPoint(v);
                    const glm::vec4 clip = puppetMvp * glm::vec4(skinned, 1.0f);
                    const float invW = std::fabs(clip.w) > 1.0e-6f ? (1.0f / clip.w) : 1.0f;
                    std::fprintf(stderr,
                        "[PuppetCenterProbeVertex] id=%d v=%zu src=(%g,%g,%g) skin=(%g,%g,%g) "
                        "ndc=(%g,%g,%g,%g) uv=(%g,%g) idx=(%u,%u,%u,%u) w=(%g,%g,%g,%g)\n",
                        obj.id, i,
                        v.px, v.py, v.pz,
                        skinned.x, skinned.y, skinned.z,
                        clip.x * invW, clip.y * invW, clip.z * invW, clip.w,
                        v.u, v.v,
                        v.blendIndices[0], v.blendIndices[1], v.blendIndices[2], v.blendIndices[3],
                        v.blendWeights[0], v.blendWeights[1], v.blendWeights[2], v.blendWeights[3]);
                }
            }
        }
    }
}

void tracePuppetMeshProbe(
    const SceneObject& obj, const PuppetSkinningData& skin,
    const glm::vec2& authoredOriginScreen, const glm::vec2& objSize,
    id<MTLTexture> baseTexture) {
    const auto& puppetMesh = obj.puppetController->getPuppetMesh();
    // --- SCENE_PUPPET_PROBE diagnostic ---
    // Logs key puppet render inputs so you can correlate
    // authored origin, mesh bounds, and any recenter offset
    // applied.  Env-gated, zero cost when disabled.
    static const bool kPuppetProbe = []() {
        const char* s = ::getenv("SCENE_PUPPET_PROBE");
        return (s && s[0] >= '1' && s[0] <= '9' && s[1] == '\0');
    }();
    if (kPuppetProbe) {
        const float texEps = 1.0f;
        const bool hasCropOffsetPuppet =
            std::abs(obj.cropOffset.x) > texEps ||
            std::abs(obj.cropOffset.y) > texEps;
        const glm::vec2 meshCenter = puppetMesh.boundsCenter();
        const glm::vec2 meshSize = puppetMesh.boundsSize();
        glm::vec2 gpuBoundsMin(std::numeric_limits<float>::max());
        glm::vec2 gpuBoundsMax(-std::numeric_limits<float>::max());
        for (const WESkinVertex& vertex : skin.vertexData()) {
            gpuBoundsMin = glm::min(
                gpuBoundsMin, glm::vec2(vertex.px, vertex.py));
            gpuBoundsMax = glm::max(
                gpuBoundsMax, glm::vec2(vertex.px, vertex.py));
        }
        sLog.out("[PuppetProbe] id=", obj.id, " name=", obj.name,
                 " objSize=", objSize.x, "x", objSize.y,
                 " cropOffset=", obj.cropOffset.x, ",", obj.cropOffset.y,
                 " hasCrop=", hasCropOffsetPuppet ? 1 : 0,
                 " authoredOrigin=", authoredOriginScreen.x, ",", authoredOriginScreen.y,
                 " meshBounds=(", puppetMesh.boundsMin.x, ",", puppetMesh.boundsMin.y,
                 ")-(", puppetMesh.boundsMax.x, ",", puppetMesh.boundsMax.y, ")",
                 " meshCenter=", meshCenter.x, ",", meshCenter.y,
                 " meshSize=", meshSize.x, "x", meshSize.y,
                 " gpuBounds=(", gpuBoundsMin.x, ",", gpuBoundsMin.y,
                 ")-(", gpuBoundsMax.x, ",", gpuBoundsMax.y, ")",
                 " vertexPolicy=authored",
                 " texSize=", baseTexture ? (int)baseTexture.width : 0, "x",
                 baseTexture ? (int)baseTexture.height : 0);
        // SCENE_PUPPET_PROBE=2 → also dump a handful of source mesh
        // vertices (pos/UV) to pin down the coord convention.  Look
        // for a vertex at or near mesh bounds min-Y and max-Y and
        // cross-reference its UV.v — tells us if mesh Y is
        // texture-Y-down (same sign) or GL-Y-up (flipped).
        static const int kPuppetProbeLevel = []() {
            const char* s = ::getenv("SCENE_PUPPET_PROBE");
            if (!s) return 0;
            return (int)(s[0] - '0');
        }();
        if (kPuppetProbeLevel >= 2) {
            auto logVert = [&](size_t i) {
                if (i >= puppetMesh.vertices.size()) return;
                const auto& v = puppetMesh.vertices[i];
                sLog.out("  v[", (int)i, "] pos=(", v.position.x, ",", v.position.y, ",", v.position.z,
                         ") uv=(", v.texCoord.x, ",", v.texCoord.y, ")");
            };
            // First / last triangle indices; and a "top-most" and
            // "bottom-most" mesh vertex by Y-value.
            size_t minYi = 0, maxYi = 0;
            float minY = 1e9f, maxY = -1e9f;
            for (size_t i = 0; i < puppetMesh.vertices.size(); ++i) {
                const float y = puppetMesh.vertices[i].position.y;
                if (y < minY) { minY = y; minYi = i; }
                if (y > maxY) { maxY = y; maxYi = i; }
            }
            sLog.out("[PuppetProbe] id=", obj.id, " minY-vertex:");
            logVert(minYi);
            sLog.out("[PuppetProbe] id=", obj.id, " maxY-vertex:");
            logVert(maxYi);
            // UV v histogram — bucket vertex count by UV v bucket
            // to see how UVs are distributed across the texture.
            // If most vertices cluster in v=0..0.25, UVs sample
            // only the content region while mesh positions span
            // the full mesh-Y range (i.e. content gets "stretched"
            // across the mesh).
            int bucket[10] = {0};
            for (const auto& v : puppetMesh.vertices) {
                int b = (int)(std::max(0.0f, std::min(0.999f, v.texCoord.y)) * 10.0f);
                if (b < 0) b = 0;
                if (b >= 10) b = 9;
                bucket[b]++;
            }
            sLog.out("[PuppetProbe] id=", obj.id, " UV v histogram (10 buckets over [0,1]):");
            sLog.out("  [0.0-0.1]=", bucket[0], " [0.1-0.2]=", bucket[1],
                     " [0.2-0.3]=", bucket[2], " [0.3-0.4]=", bucket[3],
                     " [0.4-0.5]=", bucket[4], " [0.5-0.6]=", bucket[5],
                     " [0.6-0.7]=", bucket[6], " [0.7-0.8]=", bucket[7],
                     " [0.8-0.9]=", bucket[8], " [0.9-1.0]=", bucket[9]);
            // Same for UV u to see horizontal distribution.
            int buU[10] = {0};
            for (const auto& v : puppetMesh.vertices) {
                int b = (int)(std::max(0.0f, std::min(0.999f, v.texCoord.x)) * 10.0f);
                if (b < 0) b = 0;
                if (b >= 10) b = 9;
                buU[b]++;
            }
            sLog.out("[PuppetProbe] id=", obj.id, " UV u histogram:");
            sLog.out("  [0.0-0.1]=", buU[0], " [0.1-0.2]=", buU[1],
                     " [0.2-0.3]=", buU[2], " [0.3-0.4]=", buU[3],
                     " [0.4-0.5]=", buU[4], " [0.5-0.6]=", buU[5],
                     " [0.6-0.7]=", buU[6], " [0.7-0.8]=", buU[7],
                     " [0.8-0.9]=", buU[8], " [0.9-1.0]=", buU[9]);
        }
    }
}

void tracePuppetSkinBuild(
    const RenderFrameContext& ctx, const SceneObject& obj,
    const PuppetSkinningData& skin, const glm::mat4& puppetMvp) {
    if (puppetSkinTraceObjectId() >= 0 && obj.id == puppetSkinTraceObjectId()) {
        const auto st = puppetSkinDeltaStats(skin.boneMatrices,
                                             skin.boneCount);
        sLog.out("[PuppetSkinTrace] frame=", ctx.frameIndex,
                 " obj=", obj.id,
                 " build bones=", skin.boneCount,
                 " dev=", st.identityDeviation,
                 " maxTy=", st.maxAbsTy,
                 " maxTyBone=", st.maxAbsTyBone);
        if (envFlag("SCENE_PUPPET_SKIN_MATRIX_TRACE", false) &&
            ctx.frameIndex == static_cast<uint64_t>(
                envInt("SCENE_PUPPET_SKIN_MATRIX_TRACE_FRAME").value_or(0))) {
            for (int b = 0; b < skin.boneCount; ++b) {
                const float* m = &skin.boneMatrices[
                    static_cast<size_t>(b) * 16u];
                sLog.out("[PuppetSkinMatrix] obj=", obj.id,
                         " bone=", b,
                         " rows=(", m[0], ",", m[4], ",", m[8], ",", m[12], ")",
                         " (", m[1], ",", m[5], ",", m[9], ",", m[13], ")",
                         " (", m[2], ",", m[6], ",", m[10], ",", m[14], ")");
            }
            const auto& traceVertices = skin.vertexData();
            constexpr size_t kTraceVertexIndices[] = {
                0, 1791, 3612, 4911, 6426, 8037,
                9924, 13167, 14745, 16053, 17076,
            };
            for (const size_t vertexIndex : kTraceVertexIndices) {
                if (vertexIndex >= traceVertices.size()) continue;
                const WESkinVertex& vertex = traceVertices[vertexIndex];
                glm::vec3 skinned(0.0f);
                for (int influence = 0; influence < 4; ++influence) {
                    const uint32_t bone = std::min<uint32_t>(
                        vertex.blendIndices[influence],
                        static_cast<uint32_t>(skin.boneCount - 1));
                    const float* m = &skin.boneMatrices[
                        static_cast<size_t>(bone) * 16u];
                    const glm::vec3 transformed(
                        m[0] * vertex.px + m[4] * vertex.py +
                            m[8] * vertex.pz + m[12],
                        m[1] * vertex.px + m[5] * vertex.py +
                            m[9] * vertex.pz + m[13],
                        m[2] * vertex.px + m[6] * vertex.py +
                            m[10] * vertex.pz + m[14]);
                    skinned += transformed * vertex.blendWeights[influence];
                }
                const glm::vec4 clip = puppetMvp * glm::vec4(skinned, 1.0f);
                sLog.out("[PuppetSkinVertex] obj=", obj.id,
                         " vertex=", vertexIndex,
                         " clip=", clip.x, ",", clip.y, ",", clip.z, ",", clip.w,
                         " uv=", vertex.u, ",", vertex.v);
            }
        }
    }
}

} // namespace

void SceneRenderer::populatePuppetSkinGeometryCtx(
    const SceneObject& obj, int boneCount, const glm::vec2& objSize,
    PuppetSkinningData& skin) {
    const auto& puppetMesh = obj.puppetController->getPuppetMesh();
    auto sanitizeSkinVertex = [&](WESkinVertex& sv) {
        float weightSum = 0.0f;
        for (int j = 0; j < 4; ++j) {
            const bool validIndex = sv.blendIndices[j] < static_cast<uint32_t>(boneCount);
            const bool validWeight = std::isfinite(sv.blendWeights[j]) && sv.blendWeights[j] > 0.0f;
            if (!validIndex || !validWeight) {
                sv.blendIndices[j] = 0;
                sv.blendWeights[j] = 0.0f;
                continue;
            }
            weightSum += sv.blendWeights[j];
        }

        if (weightSum <= 1e-6f) {
            sv.blendIndices[0] = 0;
            sv.blendWeights[0] = 1.0f;
            for (int j = 1; j < 4; ++j) {
                sv.blendIndices[j] = 0;
                sv.blendWeights[j] = 0.0f;
            }
            return;
        }

        const float invWeightSum = 1.0f / weightSum;
        for (int j = 0; j < 4; ++j) {
            sv.blendWeights[j] *= invWeightSum;
        }
    };

    if (puppetMesh.valid && !puppetMesh.indices.empty()) {
        // MDLV POSITION is already authored in object-local space and
        // must reach the skinning shader unchanged. RenderDoc confirms
        // this for both former recenter classes: m3 EID1157 uploads
        // m眼睛's raw Y range [-49, 26.9196] (center -11.0402), and
        // long_island EID1222 uploads 0-植物-右下's raw range
        // [-150, 119] (center -15.5). Their vertex shaders perform
        // only bone skinning followed by the authored MVP; there is no
        // mesh-bounds correction. Bounds remain diagnostics, never a
        // placement input.

        // Use the subdivided puppet mesh from the .mdl file.
        const size_t triCount = puppetMesh.indices.size();
        auto& vertexCache = m_puppetSkinVertexCache[obj.id];
        const bool cacheHit =
            vertexCache.valid &&
            vertexCache.meshVerticesPtr == puppetMesh.vertices.data() &&
            vertexCache.meshIndicesPtr == puppetMesh.indices.data() &&
            vertexCache.meshVertexCount == puppetMesh.vertices.size() &&
            vertexCache.meshIndexCount == triCount &&
            vertexCache.boneCount == boneCount;
        if (!cacheHit) {
            vertexCache.vertices.clear();
            vertexCache.vertices.reserve(triCount);
            const auto appendVertex = [&](uint32_t vi) {
                const auto& mv = puppetMesh.vertices[std::min(vi, (uint32_t)puppetMesh.vertices.size() - 1)];
                vertexCache.vertices.emplace_back();
                auto& sv = vertexCache.vertices.back();
                sv.px = mv.position.x;
                sv.py = mv.position.y;
                sv.pz = mv.position.z;
                sv.u = mv.texCoord.x;
                sv.v = mv.texCoord.y;
                for (int j = 0; j < 4; ++j) {
                    sv.blendIndices[j] = mv.blendIndices[j];
                    sv.blendWeights[j] = mv.blendWeights[j];
                }
                sanitizeSkinVertex(sv);
            };
            for (const uint32_t vi : puppetMesh.indices) {
                appendVertex(vi);
            }
            vertexCache.meshVerticesPtr = puppetMesh.vertices.data();
            vertexCache.meshIndicesPtr = puppetMesh.indices.data();
            vertexCache.meshVertexCount = puppetMesh.vertices.size();
            vertexCache.meshIndexCount = triCount;
            vertexCache.boneCount = boneCount;
            vertexCache.valid = true;
        }
        skin.cachedVertices = &vertexCache.vertices;
        skin.triangleStrip =
            puppetMesh.topology == decltype(puppetMesh.topology)::TriangleStrip;

    } else {
        // Fallback: 4-corner quad with per-corner nearest-bone weights.
        //
        // Corners are CENTERED at mesh origin to match the puppet
        // albedo RT's centered ortho(-W/2..W/2, -H/2..H/2).  Using
        // top-left-anchored corners (0,0)..(W,H) would map to clip
        // (0,0)..(2,2) — only the upper-right RT quadrant filled.
        //
        // Without a parsed mesh we don't know real per-vertex bone
        // weights.  PuppetParser fills in 4 default VertexWeight
        // entries all bound to bone[0] (the rig root), which means
        // animations that drive child bones (legs, arms, wings) have
        // ZERO visible effect — the corners stay rigid.  Instead
        // bind each corner to the rest-pose bone whose translation
        // is closest to that corner in mesh space.  This is a
        // heuristic — it can't beat the real subdivided mesh — but
        // it makes one-bone-per-quadrant rigs (typical for fantasy's
        // small puppets) come alive: top-half bones drive the top
        // edge, leg bones the bottom edge, etc.
        //
        // SCENE_PUPPET_FALLBACK_BIND=root forces the legacy single-
        // bone-0 binding for regression comparison.
        static const bool kBindNearest = []() {
            const char* s = ::getenv("SCENE_PUPPET_FALLBACK_BIND");
            return !(s && std::string(s) == "root");
        }();

        const auto& vertexWeights = obj.puppetController->getVertexWeights();
        const float texW = objSize.x > 0.0f ? objSize.x : 1.0f;
        const float texH = objSize.y > 0.0f ? objSize.y : 1.0f;
        const float halfW = texW * 0.5f;
        const float halfH = texH * 0.5f;
        struct CornerDef { float px, py, u, v; };
        // Puppet mesh space is Y-UP (positive Y = top of mesh).
        // Texture V is Y-down (V=0 top, V=1 bottom), so map +halfH→V=0.
        const CornerDef corners[4] = {
            {-halfW,  halfH, 0.0f, 0.0f}, {-halfW, -halfH, 0.0f, 1.0f},
            { halfW,  halfH, 1.0f, 0.0f}, { halfW, -halfH, 1.0f, 1.0f},
        };
        // Compute per-corner inverse-distance weights across the
        // top 4 nearest rest-pose bones.  This is the standard
        // "linear blend skinning by distance" used to spread motion
        // across nearby bones — far better than nearest=1.0 which
        // delegates each corner fully to one bone and inflates the
        // animation amplitude into rubber-band territory.
        struct CornerWeights { uint32_t idx[4] = {0,0,0,0}; float w[4] = {0,0,0,0}; };
        CornerWeights cornerWeights[4];
        if (kBindNearest) {
            const auto restWorld = obj.puppetController->getRestBoneWorldTransforms();
            if (!restWorld.empty()) {
                for (int c = 0; c < 4; ++c) {
                    const float cx = corners[c].px;
                    const float cy = corners[c].py;
                    // Score every bone by inverse distance (with eps).
                    std::vector<std::pair<float, int>> scored;
                    scored.reserve(restWorld.size());
                    for (int b = 0; b < (int)restWorld.size(); ++b) {
                        const float bx = restWorld[b][2][0];
                        const float by = restWorld[b][2][1];
                        const float d2 = (bx - cx) * (bx - cx) + (by - cy) * (by - cy);
                        const float w = 1.0f / std::sqrt(d2 + 1.0f);
                        scored.emplace_back(w, b);
                    }
                    // Keep top 4 by weight (partial sort).
                    const int kKeep = std::min<int>(4, (int)scored.size());
                    std::partial_sort(scored.begin(), scored.begin() + kKeep, scored.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    float sum = 0.0f;
                    for (int i = 0; i < kKeep; ++i) sum += scored[i].first;
                    const float invSum = sum > 1e-9f ? 1.0f / sum : 1.0f;
                    for (int i = 0; i < kKeep; ++i) {
                        cornerWeights[c].idx[i] = (uint32_t)scored[i].second;
                        cornerWeights[c].w[i] = scored[i].first * invSum;
                    }
                }
            }
        }
        const int triIndices[6] = {0, 1, 2, 2, 1, 3};
        skin.vertices.resize(6);
        for (int i = 0; i < 6; ++i) {
            const int ci = triIndices[i];
            auto& sv = skin.vertices[i];
            sv.px = corners[ci].px; sv.py = corners[ci].py; sv.pz = 0.0f;
            sv.u = corners[ci].u; sv.v = corners[ci].v;
            if (kBindNearest) {
                for (int j = 0; j < 4; ++j) {
                    sv.blendIndices[j] = cornerWeights[ci].idx[j];
                    sv.blendWeights[j] = cornerWeights[ci].w[j];
                }
            } else {
                const auto& vw = vertexWeights[std::min(ci, (int)vertexWeights.size() - 1)];
                for (int j = 0; j < 4; ++j) {
                    sv.blendIndices[j] = (vw.boneIndices[j] >= 0) ? (uint32_t)vw.boneIndices[j] : 0u;
                    sv.blendWeights[j] = vw.weights[j];
                }
            }
            sanitizeSkinVertex(sv);
        }
    }
}

void SceneRenderer::buildPuppetSkinningCtx(
    RenderFrameContext& ctx,
    const SceneObject& obj,
    const glm::vec2& authoredOriginScreen, const glm::vec2& objSize,
    const glm::mat4& puppetMvp, id<MTLTexture> baseTexture,
    std::optional<PuppetSkinningData>& puppetSkinning) {
    auto& scene = *ctx.scene;
    auto& full = ctx.full;
    (void)scene;
    (void)full;
    if (obj.puppetController != nullptr && obj.puppetController->isValid()) {
        static const bool kForce3DBones = []() {
            const char* s = ::getenv("SCENE_PUPPET_ENABLE_3D_BONES");
            return s && s[0] == '1' && s[1] == '\0';
        }();
        const bool use3DBones = kForce3DBones ||
            obj.puppetController->uses3DBoneTransforms();
        const std::vector<glm::mat4>* boneTransformsPtr = nullptr;
        const std::vector<glm::mat4>* previousBoneTransformsPtr = nullptr;
        if (use3DBones) {
            boneTransformsPtr = &obj.puppetController->getBoneTransforms3DRef();
            previousBoneTransformsPtr =
                &obj.puppetController->getPreviousBoneTransforms3DRef();
        } else {
            boneTransformsPtr = &obj.puppetController->getBoneTransformsAsMat4Ref();
            previousBoneTransformsPtr = &obj.puppetController->getPreviousBoneTransformsAsMat4Ref();
        }
        // Use the initial (captured at t=0) animated bone world as the
        // inverse-bind matrix.  The MDLS bind pose may not match the
        // starting pose of the animation layers, so using MDLS would cause
        // a permanent static offset.  Capturing the initial blended pose
        // gives the pose the mesh was authored to match.
        // Skinning's inverse-bind matrix.
        //
        // Default: use the .mdl MDLS bone matrices (rest pose decoded from
        // the file).  This is the mathematically correct inverse-bind and
        // preserves any non-identity offset the "absolute" animation layer
        // applies at t=0 — required for multi-layer composite puppets like
        // the Long Island tree (1 absolute + 4 additive layers), whose
        // "组合" layer's t=0 keyframe folds the mesh into its on-screen
        // canopy shape.  Without MDLS, the initial-captured animated pose
        // is used as inverse-bind; at rest `m = invRest * boneWorld =
        // inverse(initialAnimated) * initialAnimated = I`, which cancels
        // the absolute layer's fold and leaves the mesh in its "unfolded"
        // authoring pose.
        //
        // SCENE_PUPPET_USE_INITIAL_BIND=1 reverts to the prior behaviour
        // of using the t=0 animated pose as inverse-bind.  This was the
        // default for a while and still matches single-layer animations whose
        // t=0 keyframes are identity-equivalent. Escape hatch in case any
        // scene regresses.
        static const bool kUseInitialBind = []() {
            const char* s = ::getenv("SCENE_PUPPET_USE_INITIAL_BIND");
            return s && s[0] == '1' && s[1] == '\0';
        }();
        const std::vector<glm::mat4>* inverseRestTransformsPtr = nullptr;
        if (use3DBones) {
            const std::vector<glm::mat4>& initialInv =
                obj.puppetController->getInitialBoneWorldInverse3D();
            const std::vector<glm::mat4>& mdlsInv =
                obj.puppetController->getRestBoneWorldInverse3D();
            inverseRestTransformsPtr =
                (kUseInitialBind && !initialInv.empty()) ? &initialInv : &mdlsInv;
        } else {
            const std::vector<glm::mat4>& initialInv =
                obj.puppetController->getInitialBoneWorldInverseAsMat4();
            const std::vector<glm::mat4>& mdlsInv =
                obj.puppetController->getRestBoneWorldInverseAsMat4();
            inverseRestTransformsPtr =
                (kUseInitialBind && !initialInv.empty()) ? &initialInv : &mdlsInv;
        }
        const std::vector<glm::mat4>& boneTransforms = *boneTransformsPtr;
        const bool hasInverseRestTransforms =
            inverseRestTransformsPtr && !inverseRestTransformsPtr->empty();
        const int boneCount = static_cast<int>(boneTransforms.size());
        // Access the parsed mesh from the puppet data (via getVertexWeights' parent).
        const auto& puppetMesh = obj.puppetController->getPuppetMesh();
        if (boneCount > 0 && hasInverseRestTransforms &&
            (puppetMesh.valid || obj.puppetController->getVertexWeights().size() >= 4)) {
            PuppetSkinningData skin;
            skin.boneCount = boneCount;
            // Pack bone transforms as mat4x3 in std140 layout (16 floats/bone).
            // The shader path is column-vector after our mul(x, y) rewrite
            // (`mat * vec`), so the bind-to-animated delta is
            // animated_world * inverse(rest_world).  Mesh vertices are stored
            // in the authored bind-pose space, and the inverse rest transform
            // removes the absolute bind pose before applying animation.
            skin.boneMatrices.resize(boneCount * 16, 0.0f);
            skin.previousBoneMatrices.resize(boneCount * 16, 0.0f);
            auto packBoneMatrix = [](std::vector<float>& out, int boneIndex, const glm::mat4& m) {
                float* dst = &out[static_cast<size_t>(boneIndex) * 16u];
                dst[0] = m[0][0];  dst[1] = m[0][1];  dst[2] = m[0][2];  dst[3] = 0.0f;
                dst[4] = m[1][0];  dst[5] = m[1][1];  dst[6] = m[1][2];  dst[7] = 0.0f;
                dst[8] = m[2][0];  dst[9] = m[2][1];  dst[10] = m[2][2]; dst[11] = 0.0f;
                dst[12] = m[3][0]; dst[13] = m[3][1]; dst[14] = m[3][2]; dst[15] = 0.0f;
            };
            for (int b = 0; b < boneCount; ++b) {
                const glm::mat4 invRest =
                    (*inverseRestTransformsPtr)[std::min(
                        b, (int)inverseRestTransformsPtr->size() - 1)];
                const glm::mat4 m = boneTransforms[b] * invRest;
                packBoneMatrix(skin.boneMatrices, b, m);

                const std::vector<glm::mat4>* prevTransforms =
                    (previousBoneTransformsPtr && !previousBoneTransformsPtr->empty())
                        ? previousBoneTransformsPtr
                        : &boneTransforms;
                const glm::mat4 prevBone =
                    (*prevTransforms)[std::min(b, (int)prevTransforms->size() - 1)];
                const glm::mat4 prevM = prevBone * invRest;
                packBoneMatrix(skin.previousBoneMatrices, b, prevM);
            }
            if (obj.puppetController->usesBoneAlpha()) {
                skin.boneAlphas = obj.puppetController->getBoneAlphas();
                skin.boneAlphas.resize((size_t)boneCount, 1.0f);
            }
            populatePuppetSkinGeometryCtx(
                obj, boneCount, objSize, skin);
            if (puppetMesh.valid && !puppetMesh.indices.empty()) {
                tracePuppetCenterProbe(
                    obj, skin, puppetMvp);
                tracePuppetMeshProbe(
                    obj, skin, authoredOriginScreen, objSize, baseTexture);
            }
            puppetSkinning = std::move(skin);
            tracePuppetSkinBuild(
                ctx, obj, *puppetSkinning, puppetMvp);
        }
    }
}

} // namespace SceneRuntime
