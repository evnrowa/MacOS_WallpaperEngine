#include "SceneModelGeometry.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>

#include <glm/geometric.hpp>

#include "WallpaperEngine/Logging/Log.h"

namespace SceneRuntime {
namespace {

constexpr size_t kBinarySectionHeaderSize = 9; // "MDLx000n" + '\0'

struct MeshAttrib {
    uint32_t mask;
    uint32_t size;
};

constexpr MeshAttrib kMeshAttribs[] = {
    {0x00000001, 12}, // POSITION float3
    {0x00010000, 16}, // POSITION float4
    {0x02000000, 12}, // POSITION1 float3
    {0x00000002, 12}, // NORMAL float3
    {0x00000004, 16}, // TANGENT float4
    {0x00800000, 16}, // BLENDINDICES uint4
    {0x01000000, 16}, // BLENDWEIGHT float4
    {0x00000008,  8}, // TEXCOORD0 float2
    {0x00000010, 12}, // TEXCOORD0 float3
    {0x00000020, 16}, // TEXCOORD0 float4
    {0x00000040,  8}, // TEXCOORD1 float2
    {0x00000080, 12}, // TEXCOORD1 float3
    {0x00000100, 16}, // TEXCOORD1 float4
    {0x00000200,  8}, // TEXCOORD2 float2
    {0x00000400, 12}, // TEXCOORD2 float3
    {0x00000800, 16}, // TEXCOORD2 float4
    {0x00001000,  8}, // TEXCOORD3 float2
    {0x00002000, 12}, // TEXCOORD3 float3
    {0x00004000, 16}, // TEXCOORD3 float4
    {0x04000000,  8}, // TEXCOORD4 float2
    {0x08000000, 12}, // TEXCOORD4 float3
    {0x10000000, 16}, // TEXCOORD4 float4
    {0x20000000,  8}, // TEXCOORD5 float2
    {0x40000000, 12}, // TEXCOORD5 float3
    {0x80000000, 16}, // TEXCOORD5 float4
    {0x00008000, 16}, // COLOR float4
};

bool readU32At(std::string_view data, size_t offset, uint32_t& out) {
    if (offset + sizeof(uint32_t) > data.size()) return false;
    std::memcpy(&out, data.data() + offset, sizeof(uint32_t));
    return true;
}

bool hasRange(size_t offset, size_t size, size_t limit) {
    return offset <= limit && size <= limit - offset;
}

bool readFloat2At(const char* ptr, glm::vec2& out) {
    std::memcpy(&out, ptr, sizeof(float) * 2);
    return true;
}

bool readFloat3At(const char* ptr, glm::vec3& out) {
    std::memcpy(&out, ptr, sizeof(float) * 3);
    return true;
}

bool readFloat4At(const char* ptr, glm::vec4& out) {
    std::memcpy(&out, ptr, sizeof(float) * 4);
    return true;
}

struct BinarySectionOffsets {
    size_t mdlv = std::string_view::npos;
    size_t mdls = std::string_view::npos;
    size_t mdat = std::string_view::npos;
    size_t mdla = std::string_view::npos;
};

BinarySectionOffsets findBinarySections(std::string_view content) {
    BinarySectionOffsets offsets;
    size_t cursor = 0;
    while ((cursor = content.find('M', cursor)) != std::string_view::npos) {
        if (cursor + kBinarySectionHeaderSize <= content.size() &&
            content[cursor + 1] == 'D' &&
            content[cursor + 8] == '\0') {
            bool versionDigits = true;
            for (size_t i = 4; i < 8; ++i) {
                const unsigned char c = static_cast<unsigned char>(content[cursor + i]);
                if (!std::isdigit(c)) {
                    versionDigits = false;
                    break;
                }
            }
            if (versionDigits) {
                const std::string_view tag = content.substr(cursor, 4);
                if (tag == "MDLV" && offsets.mdlv == std::string_view::npos) {
                    offsets.mdlv = cursor;
                } else if (tag == "MDLS" && offsets.mdls == std::string_view::npos) {
                    offsets.mdls = cursor;
                } else if (tag == "MDAT" && offsets.mdat == std::string_view::npos) {
                    offsets.mdat = cursor;
                } else if (tag == "MDLA" && offsets.mdla == std::string_view::npos) {
                    offsets.mdla = cursor;
                }
                if (offsets.mdlv != std::string_view::npos &&
                    offsets.mdls != std::string_view::npos &&
                    offsets.mdat != std::string_view::npos &&
                    offsets.mdla != std::string_view::npos) {
                    break;
                }
            }
        }
        ++cursor;
    }
    return offsets;
}

int binarySectionVersion(std::string_view content, size_t sectionOffset) {
    if (sectionOffset + kBinarySectionHeaderSize > content.size()) return 0;
    int version = 0;
    for (size_t i = 4; i < 8; ++i) {
        const unsigned char c = static_cast<unsigned char>(content[sectionOffset + i]);
        if (!std::isdigit(c)) return 0;
        version = version * 10 + int(c - '0');
    }
    return version;
}

std::string readCString(std::string_view content, size_t& cursor, size_t limit) {
    const size_t start = cursor;
    while (cursor < limit && content[cursor] != '\0') ++cursor;
    std::string value(content.substr(start, cursor - start));
    if (cursor < limit && content[cursor] == '\0') ++cursor;
    return value;
}

bool looksLikeMaterialPath(const std::string& value) {
    if (value.empty()) return false;
    return value.find(".json") != std::string::npos &&
           (value.rfind("materials/", 0) == 0 ||
            value.find("/materials/") != std::string::npos);
}

bool parseMDLVMaterialHeader(std::string_view content,
                             size_t mdlvOffset,
                             size_t meshDataEnd,
                             std::vector<std::string>& materialFiles,
                             size_t& cursor,
                             uint32_t& unknownCount) {
    cursor = mdlvOffset;
    while (cursor < meshDataEnd && content[cursor] != '\0') ++cursor;
    if (cursor >= meshDataEnd) return false;
    ++cursor;

    uint32_t stringCount = 0;
    uint32_t meshCount = 0;
    if (!hasRange(cursor, sizeof(uint32_t) * 3, meshDataEnd)) return false;
    if (!readU32At(content, cursor, unknownCount)) return false; cursor += 4;
    if (!readU32At(content, cursor, stringCount)) return false; cursor += 4;
    if (!readU32At(content, cursor, meshCount)) return false; cursor += 4;
    if (meshCount == 0 || meshCount > 100 || stringCount > 1000) return false;

    materialFiles.clear();
    for (uint32_t i = 0; i < stringCount; ++i) {
        const std::string value = readCString(content, cursor, meshDataEnd);
        if (cursor > meshDataEnd) return false;
        if (looksLikeMaterialPath(value)) materialFiles.push_back(value);
    }
    return true;
}

struct WritableMeshView {
    SceneModelVertex* vertices = nullptr;
    size_t vertexCount = 0;
    uint32_t* indices = nullptr;
    size_t indexCount = 0;
};

enum class MeshIndexEncoding {
    None,
    UInt16,
    UInt32,
    SubmeshUInt32,
};

struct MeshIndexSpan {
    size_t offset = 0;
    uint32_t count = 0;
};

struct SceneModelMeshLayout {
    std::vector<std::string> materialFiles;
    size_t vertexStart = 0;
    uint32_t vertexCount = 0;
    uint32_t stride = 0;
    int posOffset = -1;
    int normalOffset = -1;
    int tangentOffset = -1;
    int texCoordOffset = -1;
    size_t indexDataStart = 0;
    uint32_t indexDataSize = 0;
    MeshIndexEncoding indexEncoding = MeshIndexEncoding::None;
    uint32_t indexCount = 0;
    std::vector<MeshIndexSpan> submeshIndexSpans;
};

struct SceneModelMeshSection {
    size_t mdlvOffset = std::string::npos;
    size_t meshDataEnd = 0;
};

std::optional<SceneModelMeshSection> findSceneModelMeshSection(
    std::string_view content) {
    const BinarySectionOffsets offsets = findBinarySections(content);
    const size_t mdlvOffset = offsets.mdlv;
    if (mdlvOffset == std::string::npos) return std::nullopt;

    size_t meshDataEnd = content.size();
    for (size_t candidate : {offsets.mdls, offsets.mdat, offsets.mdla}) {
        if (candidate != std::string::npos && candidate > mdlvOffset) {
            meshDataEnd = std::min(meshDataEnd, candidate);
        }
    }
    return SceneModelMeshSection{mdlvOffset, meshDataEnd};
}

void computeBounds(const WritableMeshView& mesh,
                   glm::vec3& boundsMin,
                   glm::vec3& boundsMax) {
    if (!mesh.vertices || mesh.vertexCount == 0) return;
    glm::vec3 mn(std::numeric_limits<float>::max());
    glm::vec3 mx(std::numeric_limits<float>::lowest());
    for (size_t i = 0; i < mesh.vertexCount; ++i) {
        const SceneModelVertex& v = mesh.vertices[i];
        const glm::vec3 p(v.px, v.py, v.pz);
        mn = glm::min(mn, p);
        mx = glm::max(mx, p);
    }
    boundsMin = mn;
    boundsMax = mx;
}

void computeNormals(const WritableMeshView& mesh) {
    std::vector<glm::vec3> accum(mesh.vertexCount, glm::vec3(0.0f));
    for (size_t i = 0; i + 2 < mesh.indexCount; i += 3) {
        const uint32_t ia = mesh.indices[i + 0];
        const uint32_t ib = mesh.indices[i + 1];
        const uint32_t ic = mesh.indices[i + 2];
        if (ia >= mesh.vertexCount || ib >= mesh.vertexCount || ic >= mesh.vertexCount) {
            continue;
        }
        const SceneModelVertex& a = mesh.vertices[ia];
        const SceneModelVertex& b = mesh.vertices[ib];
        const SceneModelVertex& c = mesh.vertices[ic];
        const glm::vec3 pa(a.px, a.py, a.pz);
        const glm::vec3 pb(b.px, b.py, b.pz);
        const glm::vec3 pc(c.px, c.py, c.pz);
        const glm::vec3 n = glm::cross(pb - pa, pc - pa);
        if (glm::dot(n, n) <= 1e-12f) continue;
        accum[ia] += n;
        accum[ib] += n;
        accum[ic] += n;
    }
    for (size_t i = 0; i < mesh.vertexCount; ++i) {
        glm::vec3 n = accum[i];
        if (glm::dot(n, n) <= 1e-12f) n = glm::vec3(0.0f, 0.0f, 1.0f);
        else n = glm::normalize(n);
        mesh.vertices[i].nx = n.x;
        mesh.vertices[i].ny = n.y;
        mesh.vertices[i].nz = n.z;
    }
}

glm::vec3 fallbackTangentForNormal(const glm::vec3& normal) {
    const glm::vec3 axis = (std::abs(normal.z) < 0.999f)
        ? glm::vec3(0.0f, 0.0f, 1.0f)
        : glm::vec3(0.0f, 1.0f, 0.0f);
    glm::vec3 tangent = glm::cross(axis, normal);
    if (glm::dot(tangent, tangent) <= 1e-12f) tangent = glm::vec3(1.0f, 0.0f, 0.0f);
    return glm::normalize(tangent);
}

glm::vec4 orthonormalizeTangent(const glm::vec3& normal, const glm::vec4& tangent) {
    glm::vec3 n = normal;
    if (glm::dot(n, n) <= 1e-12f) n = glm::vec3(0.0f, 0.0f, 1.0f);
    else n = glm::normalize(n);

    glm::vec3 t(tangent.x, tangent.y, tangent.z);
    t = t - n * glm::dot(n, t);
    if (glm::dot(t, t) <= 1e-12f) t = fallbackTangentForNormal(n);
    else t = glm::normalize(t);

    const float sign = tangent.w < 0.0f ? -1.0f : 1.0f;
    return glm::vec4(t, sign);
}

void computeTangents(const WritableMeshView& mesh) {
    std::vector<glm::vec3> tangentAccum(mesh.vertexCount, glm::vec3(0.0f));
    std::vector<glm::vec3> bitangentAccum(mesh.vertexCount, glm::vec3(0.0f));

    for (size_t i = 0; i + 2 < mesh.indexCount; i += 3) {
        const uint32_t ia = mesh.indices[i + 0];
        const uint32_t ib = mesh.indices[i + 1];
        const uint32_t ic = mesh.indices[i + 2];
        if (ia >= mesh.vertexCount || ib >= mesh.vertexCount || ic >= mesh.vertexCount) {
            continue;
        }

        const auto& a = mesh.vertices[ia];
        const auto& b = mesh.vertices[ib];
        const auto& c = mesh.vertices[ic];
        const glm::vec3 p0(a.px, a.py, a.pz);
        const glm::vec3 p1(b.px, b.py, b.pz);
        const glm::vec3 p2(c.px, c.py, c.pz);
        const glm::vec2 uv0(a.u, a.v);
        const glm::vec2 uv1(b.u, b.v);
        const glm::vec2 uv2(c.u, c.v);

        const glm::vec3 e1 = p1 - p0;
        const glm::vec3 e2 = p2 - p0;
        const glm::vec2 d1 = uv1 - uv0;
        const glm::vec2 d2 = uv2 - uv0;
        const float det = d1.x * d2.y - d2.x * d1.y;
        if (std::abs(det) <= 1e-12f) continue;

        const float r = 1.0f / det;
        const glm::vec3 tangent = (e1 * d2.y - e2 * d1.y) * r;
        const glm::vec3 bitangent = (e2 * d1.x - e1 * d2.x) * r;
        if (glm::dot(tangent, tangent) <= 1e-12f) continue;

        tangentAccum[ia] += tangent;
        tangentAccum[ib] += tangent;
        tangentAccum[ic] += tangent;
        bitangentAccum[ia] += bitangent;
        bitangentAccum[ib] += bitangent;
        bitangentAccum[ic] += bitangent;
    }

    for (size_t i = 0; i < mesh.vertexCount; ++i) {
        SceneModelVertex& v = mesh.vertices[i];
        glm::vec3 n(v.nx, v.ny, v.nz);
        if (glm::dot(n, n) <= 1e-12f) n = glm::vec3(0.0f, 0.0f, 1.0f);
        else n = glm::normalize(n);

        glm::vec3 t = tangentAccum[i] - n * glm::dot(n, tangentAccum[i]);
        if (glm::dot(t, t) <= 1e-12f) t = fallbackTangentForNormal(n);
        else t = glm::normalize(t);

        float handedness = 1.0f;
        if (glm::dot(bitangentAccum[i], bitangentAccum[i]) > 1e-12f &&
            glm::dot(glm::cross(n, t), bitangentAccum[i]) < 0.0f) {
            handedness = -1.0f;
        }

        v.tx = t.x;
        v.ty = t.y;
        v.tz = t.z;
        v.tw = handedness;
    }
}

bool validateRawU16Indices(std::string_view content,
                           size_t indexDataStart,
                           uint32_t indexDataSize,
                           uint32_t vertexCount,
                           uint32_t& indexCount) {
    const uint32_t candidateCount = indexDataSize / sizeof(uint16_t);
    if (candidateCount == 0 || candidateCount % 3 != 0) return false;
    for (uint32_t i = 0; i < candidateCount; ++i) {
        uint16_t index = 0;
        std::memcpy(&index,
                    content.data() + indexDataStart + static_cast<size_t>(i) * sizeof(uint16_t),
                    sizeof(index));
        if (index >= vertexCount) return false;
    }
    indexCount = candidateCount;
    return true;
}

bool validateRawU32Indices(std::string_view content,
                           size_t indexDataStart,
                           uint32_t indexDataSize,
                           uint32_t vertexCount,
                           uint32_t& indexCount) {
    const uint32_t candidateCount = indexDataSize / sizeof(uint32_t);
    if (candidateCount == 0 || candidateCount % 3 != 0) return false;
    for (uint32_t i = 0; i < candidateCount; ++i) {
        uint32_t index = 0;
        if (!readU32At(content,
                       indexDataStart + static_cast<size_t>(i) * sizeof(uint32_t),
                       index)) return false;
        if (index >= vertexCount) return false;
    }
    indexCount = candidateCount;
    return true;
}

bool inspectFirstMDLVMesh(std::string_view content,
                          size_t mdlvOffset,
                          size_t meshDataEnd,
                          SceneModelMeshLayout& layout) {
    size_t cursor = 0;
    uint32_t unknownCount = 0;
    if (!parseMDLVMaterialHeader(content,
                                 mdlvOffset,
                                 meshDataEnd,
                                 layout.materialFiles,
                                 cursor,
                                 unknownCount)) return false;

    uint32_t flags = 0;
    if (!hasRange(cursor, sizeof(uint32_t), meshDataEnd)) return false;
    if (!readU32At(content, cursor, flags)) return false; cursor += 4;
    if (flags & 2u) {
        if (!hasRange(cursor, sizeof(uint32_t), meshDataEnd)) return false;
        cursor += 4;
    }
    const int mdlvVersion = binarySectionVersion(content, mdlvOffset);
    if (mdlvVersion >= 23) {
        if (cursor + 24 > meshDataEnd) return false;
        cursor += 24;
    }

    uint32_t formatBitmask = 0;
    if (!hasRange(cursor, sizeof(uint32_t), meshDataEnd)) return false;
    if (!readU32At(content, cursor, formatBitmask)) return false; cursor += 4;

    for (size_t i = 0; i < std::size(kMeshAttribs); ++i) {
        if (!(formatBitmask & kMeshAttribs[i].mask)) continue;
        if (i == 0 || i == 1) layout.posOffset = static_cast<int>(layout.stride);
        if (i == 3) layout.normalOffset = static_cast<int>(layout.stride);
        if (i == 4) layout.tangentOffset = static_cast<int>(layout.stride);
        if (i == 7 || i == 8 || i == 9) {
            layout.texCoordOffset = static_cast<int>(layout.stride);
        }
        if (layout.stride > std::numeric_limits<uint32_t>::max() - kMeshAttribs[i].size) {
            return false;
        }
        layout.stride += kMeshAttribs[i].size;
    }
    if (layout.stride == 0 || layout.posOffset < 0) return false;

    uint32_t vertexDataSize = 0;
    if (!hasRange(cursor, sizeof(uint32_t), meshDataEnd)) return false;
    if (!readU32At(content, cursor, vertexDataSize)) return false; cursor += 4;
    if (!hasRange(cursor, vertexDataSize, meshDataEnd) ||
        (vertexDataSize % layout.stride) != 0) return false;
    layout.vertexCount = vertexDataSize / layout.stride;
    layout.vertexStart = cursor;
    cursor += vertexDataSize;

    if (!hasRange(cursor, sizeof(uint32_t), meshDataEnd)) return false;
    if (!readU32At(content, cursor, layout.indexDataSize)) return false; cursor += 4;
    if (!hasRange(cursor, layout.indexDataSize, meshDataEnd)) return false;
    layout.indexDataStart = cursor;
    cursor += layout.indexDataSize;

    if (cursor < meshDataEnd) {
        uint8_t hasSecondBuffer = 0;
        hasSecondBuffer = static_cast<uint8_t>(content[cursor]);
        ++cursor;
        if (hasSecondBuffer) {
            if (!hasRange(cursor, 8, meshDataEnd)) return false;
            cursor += 4;
            uint32_t secondBufferSize = 0;
            if (!readU32At(content, cursor, secondBufferSize)) return false; cursor += 4;
            if (!hasRange(cursor, secondBufferSize, meshDataEnd)) return false;
            cursor += secondBufferSize;
        }
        if (cursor < meshDataEnd) {
            uint8_t hasPalette = static_cast<uint8_t>(content[cursor]);
            ++cursor;
            if (hasPalette) {
                if (!hasRange(cursor, sizeof(uint32_t), meshDataEnd)) return false;
                uint32_t paletteSize = 0;
                if (!readU32At(content, cursor, paletteSize)) return false; cursor += 4;
                if (!hasRange(cursor, paletteSize, meshDataEnd)) return false;
                cursor += paletteSize;
            }
        }
    }

    uint32_t submeshCount = 0;
    if (hasRange(cursor, sizeof(uint32_t), meshDataEnd)) {
        if (!readU32At(content, cursor, submeshCount)) return false;
        cursor += 4;
    }

    if (submeshCount > 0 && submeshCount <= 100) {
        uint64_t totalIndexCount = 0;
        layout.submeshIndexSpans.reserve(submeshCount);
        for (uint32_t submesh = 0; submesh < submeshCount; ++submesh) {
            if (!hasRange(cursor, 8, meshDataEnd)) return false;
            cursor += 8;
            (void)readCString(content, cursor, meshDataEnd);
            if (!hasRange(cursor, 8, meshDataEnd)) return false;
            cursor += 4;
            uint32_t triIndexCount = 0;
            if (!readU32At(content, cursor, triIndexCount)) return false;
            cursor += 4;
            const size_t indexBytes = static_cast<size_t>(triIndexCount) * sizeof(uint32_t);
            if (!hasRange(cursor, indexBytes, meshDataEnd)) return false;
            totalIndexCount += triIndexCount;
            if (totalIndexCount > std::numeric_limits<uint32_t>::max()) return false;
            layout.submeshIndexSpans.push_back({cursor, triIndexCount});
            cursor += indexBytes;
        }
        layout.indexEncoding = MeshIndexEncoding::SubmeshUInt32;
        layout.indexCount = static_cast<uint32_t>(totalIndexCount);
    } else if (layout.indexDataSize > 0) {
        const bool preferU32 = layout.vertexCount > std::numeric_limits<uint16_t>::max();
        uint32_t indexCount = 0;
        if (preferU32) {
            if (validateRawU32Indices(content,
                                      layout.indexDataStart,
                                      layout.indexDataSize,
                                      layout.vertexCount,
                                      indexCount)) {
                layout.indexEncoding = MeshIndexEncoding::UInt32;
            } else if (validateRawU16Indices(content,
                                             layout.indexDataStart,
                                             layout.indexDataSize,
                                             layout.vertexCount,
                                             indexCount)) {
                layout.indexEncoding = MeshIndexEncoding::UInt16;
            } else {
                return false;
            }
        } else {
            if (validateRawU16Indices(content,
                                      layout.indexDataStart,
                                      layout.indexDataSize,
                                      layout.vertexCount,
                                      indexCount)) {
                layout.indexEncoding = MeshIndexEncoding::UInt16;
            } else if (validateRawU32Indices(content,
                                             layout.indexDataStart,
                                             layout.indexDataSize,
                                             layout.vertexCount,
                                             indexCount)) {
                layout.indexEncoding = MeshIndexEncoding::UInt32;
            } else {
                return false;
            }
        }
        layout.indexCount = indexCount;
    }
    (void)unknownCount;
    return layout.vertexCount > 0 && layout.indexCount > 0;
}

bool decodeIndices(std::string_view content,
                   const SceneModelMeshLayout& layout,
                   const WritableMeshView& mesh) {
    if (!mesh.indices || mesh.indexCount != layout.indexCount) return false;
    switch (layout.indexEncoding) {
        case MeshIndexEncoding::UInt16:
            for (uint32_t i = 0; i < layout.indexCount; ++i) {
                uint16_t index = 0;
                std::memcpy(&index,
                            content.data() + layout.indexDataStart +
                                static_cast<size_t>(i) * sizeof(uint16_t),
                            sizeof(index));
                mesh.indices[i] = index;
            }
            return true;
        case MeshIndexEncoding::UInt32:
            std::memcpy(mesh.indices,
                        content.data() + layout.indexDataStart,
                        static_cast<size_t>(layout.indexCount) * sizeof(uint32_t));
            return true;
        case MeshIndexEncoding::SubmeshUInt32: {
            size_t outputOffset = 0;
            for (const MeshIndexSpan& span : layout.submeshIndexSpans) {
                const size_t spanBytes = static_cast<size_t>(span.count) * sizeof(uint32_t);
                std::memcpy(mesh.indices + outputOffset, content.data() + span.offset, spanBytes);
                outputOffset += span.count;
            }
            return outputOffset == layout.indexCount;
        }
        case MeshIndexEncoding::None:
            return false;
    }
    return false;
}

bool decodeFirstMDLVMesh(std::string_view content,
                         SceneModelMeshLayout& layout,
                         const SceneModelMeshStorage& storage,
                         SceneModelMeshMetadata& metadata) {
    if (!storage.vertices || storage.vertexCapacity < layout.vertexCount ||
        !storage.indices || storage.indexCapacity < layout.indexCount) return false;

    std::fill_n(storage.vertices, layout.vertexCount, SceneModelVertex{});
    const WritableMeshView mesh{
        storage.vertices,
        layout.vertexCount,
        storage.indices,
        layout.indexCount,
    };
    if (!decodeIndices(content, layout, mesh)) return false;

    bool allNormalsZero = layout.normalOffset < 0;
    bool needsComputedTangents = layout.tangentOffset < 0;
    const char* vertexBytes = content.data() + layout.vertexStart;
    for (uint32_t v = 0; v < layout.vertexCount; ++v) {
        const char* src = vertexBytes + static_cast<size_t>(v) * layout.stride;
        SceneModelVertex& dst = storage.vertices[v];
        glm::vec3 pos(0.0f);
        readFloat3At(src + layout.posOffset, pos);
        dst.px = pos.x;
        dst.py = pos.y;
        dst.pz = pos.z;
        if (layout.normalOffset >= 0) {
            glm::vec3 n(0.0f, 0.0f, 1.0f);
            readFloat3At(src + layout.normalOffset, n);
            if (glm::dot(n, n) > 1e-12f) {
                n = glm::normalize(n);
                allNormalsZero = false;
            }
            dst.nx = n.x;
            dst.ny = n.y;
            dst.nz = n.z;
        }
        if (layout.tangentOffset >= 0) {
            glm::vec4 t(1.0f, 0.0f, 0.0f, 1.0f);
            readFloat4At(src + layout.tangentOffset, t);
            const glm::vec3 tangentXYZ(t.x, t.y, t.z);
            if (glm::dot(tangentXYZ, tangentXYZ) > 1e-12f) {
                const glm::vec3 n(dst.nx, dst.ny, dst.nz);
                t = orthonormalizeTangent(n, t);
            } else {
                needsComputedTangents = true;
            }
            dst.tx = t.x;
            dst.ty = t.y;
            dst.tz = t.z;
            dst.tw = t.w;
        }
        if (layout.texCoordOffset >= 0) {
            glm::vec2 uv(0.0f);
            readFloat2At(src + layout.texCoordOffset, uv);
            dst.u = uv.x;
            dst.v = uv.y;
        }
    }

    if (allNormalsZero) {
        computeNormals(mesh);
        needsComputedTangents = true;
    }
    if (needsComputedTangents) computeTangents(mesh);
    metadata.materialFiles = std::move(layout.materialFiles);
    metadata.vertexCount = layout.vertexCount;
    metadata.indexCount = layout.indexCount;
    computeBounds(mesh, metadata.boundsMin, metadata.boundsMax);
    return true;
}

} // namespace

std::optional<SceneModelMesh> parseSceneModelMeshFromMdl(std::string_view content,
                                                         const std::string& filename) {
    SceneModelMesh mesh;
    auto metadata = parseSceneModelMeshIntoStorage(
        content,
        filename,
        [&](uint32_t vertexCount,
            uint32_t indexCount) -> std::optional<SceneModelMeshStorage> {
            mesh.vertices.resize(vertexCount);
            mesh.indices.resize(indexCount);
            return SceneModelMeshStorage{
                mesh.vertices.data(),
                mesh.vertices.size(),
                mesh.indices.data(),
                mesh.indices.size(),
            };
        });
    if (!metadata) {
        return std::nullopt;
    }
    mesh.materialFiles = std::move(metadata->materialFiles);
    mesh.boundsMin = metadata->boundsMin;
    mesh.boundsMax = metadata->boundsMax;
    mesh.valid = true;
    return mesh;
}

std::optional<SceneModelMeshMetadata> parseSceneModelMeshIntoStorage(
    std::string_view content,
    const std::string& filename,
    const SceneModelMeshStorageFactory& makeStorage) {
    const auto section = findSceneModelMeshSection(content);
    if (!section) {
        sLog.error("SceneModelGeometry: missing MDLV section in ", filename);
        return std::nullopt;
    }

    SceneModelMeshLayout layout;
    if (!inspectFirstMDLVMesh(content,
                              section->mdlvOffset,
                              section->meshDataEnd,
                              layout)) {
        sLog.error("SceneModelGeometry: failed to inspect MDLV mesh in ", filename);
        return std::nullopt;
    }
    if (!makeStorage) {
        sLog.error("SceneModelGeometry: missing mesh storage factory for ", filename);
        return std::nullopt;
    }
    auto storage = makeStorage(layout.vertexCount, layout.indexCount);
    if (!storage) {
        sLog.error("SceneModelGeometry: failed to allocate mesh storage for ", filename);
        return std::nullopt;
    }

    SceneModelMeshMetadata metadata;
    if (!decodeFirstMDLVMesh(content, layout, *storage, metadata)) {
        sLog.error("SceneModelGeometry: failed to decode MDLV mesh in ", filename);
        return std::nullopt;
    }
    return metadata;
}

std::optional<std::vector<std::string>> parseSceneModelMaterialFilesFromMdl(
    std::string_view content,
    const std::string& filename) {
    const auto section = findSceneModelMeshSection(content);
    if (!section) {
        sLog.error("SceneModelGeometry: missing MDLV section in ", filename);
        return std::nullopt;
    }

    std::vector<std::string> materialFiles;
    size_t cursor = 0;
    uint32_t unknownCount = 0;
    if (!parseMDLVMaterialHeader(content,
                                 section->mdlvOffset,
                                 section->meshDataEnd,
                                 materialFiles,
                                 cursor,
                                 unknownCount)) {
        sLog.error("SceneModelGeometry: failed to parse MDLV material metadata in ", filename);
        return std::nullopt;
    }
    (void)cursor;
    (void)unknownCount;
    return materialFiles;
}

} // namespace SceneRuntime
