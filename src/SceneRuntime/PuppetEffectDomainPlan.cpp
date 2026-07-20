#include "PuppetEffectDomainPlan.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace SceneRuntime {
namespace {

using PuppetMesh = WallpaperEngine::Data::Model::PuppetMesh;

class DisjointSet {
  public:
    explicit DisjointSet(size_t count) : parent_(count), rank_(count, 0) {
        std::iota(parent_.begin(), parent_.end(), size_t{0});
    }

    size_t find(size_t value) {
        size_t root = value;
        while (parent_[root] != root) root = parent_[root];
        while (parent_[value] != value) {
            const size_t next = parent_[value];
            parent_[value] = root;
            value = next;
        }
        return root;
    }

    void unite(size_t left, size_t right) {
        left = find(left);
        right = find(right);
        if (left == right) return;
        if (rank_[left] < rank_[right]) std::swap(left, right);
        parent_[right] = left;
        if (rank_[left] == rank_[right]) ++rank_[left];
    }

  private:
    std::vector<size_t> parent_;
    std::vector<uint8_t> rank_;
};

bool finite(const glm::vec2& value) {
    return std::isfinite(value.x) && std::isfinite(value.y);
}

bool finite(const glm::vec3& value) {
    return std::isfinite(value.x) && std::isfinite(value.y) &&
           std::isfinite(value.z);
}

PuppetEffectPixelRect rectUnion(
    const PuppetEffectPixelRect& left,
    const PuppetEffectPixelRect& right) {
    if (left.empty()) return right;
    if (right.empty()) return left;
    return {
        .minX = std::min(left.minX, right.minX),
        .minY = std::min(left.minY, right.minY),
        .maxX = std::max(left.maxX, right.maxX),
        .maxY = std::max(left.maxY, right.maxY),
    };
}

PuppetEffectPixelRect expandedRect(
    const PuppetEffectPixelRect& rect,
    uint32_t guardX,
    uint32_t guardY,
    uint32_t logicalWidth,
    uint32_t logicalHeight) {
    const int64_t gx = guardX;
    const int64_t gy = guardY;
    const int64_t width = logicalWidth;
    const int64_t height = logicalHeight;
    return {
        .minX = static_cast<int32_t>(
            std::clamp<int64_t>(static_cast<int64_t>(rect.minX) - gx, 0, width)),
        .minY = static_cast<int32_t>(
            std::clamp<int64_t>(static_cast<int64_t>(rect.minY) - gy, 0, height)),
        .maxX = static_cast<int32_t>(
            std::clamp<int64_t>(static_cast<int64_t>(rect.maxX) + gx, 0, width)),
        .maxY = static_cast<int32_t>(
            std::clamp<int64_t>(static_cast<int64_t>(rect.maxY) + gy, 0, height)),
    };
}

uint32_t submeshForTriangle(
    uint32_t indexOffset,
    const std::vector<uint32_t>& indexToSubmesh) {
    if (indexOffset >= indexToSubmesh.size()) return kNoPuppetSubmesh;
    const uint32_t a = indexToSubmesh[indexOffset];
    if (indexOffset + 2 >= indexToSubmesh.size()) return kNoPuppetSubmesh;
    return a == indexToSubmesh[indexOffset + 1] &&
                   a == indexToSubmesh[indexOffset + 2]
               ? a
               : kNoPuppetSubmesh;
}

struct PackInput {
    uint32_t groupIndex = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct SkylineNode {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t width = 0;
};

struct PackAttempt {
    bool valid = false;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<PuppetEffectPixelRect> rects;
};

std::optional<uint32_t> skylineFit(
    const std::vector<SkylineNode>& skyline,
    size_t index,
    uint32_t rectWidth,
    uint32_t binWidth) {
    if (index >= skyline.size()) return std::nullopt;
    const uint64_t right = static_cast<uint64_t>(skyline[index].x) + rectWidth;
    if (right > binWidth) return std::nullopt;

    uint32_t widthLeft = rectWidth;
    uint32_t y = skyline[index].y;
    for (size_t cursor = index; widthLeft > 0; ++cursor) {
        if (cursor >= skyline.size()) return std::nullopt;
        y = std::max(y, skyline[cursor].y);
        if (skyline[cursor].width >= widthLeft) break;
        widthLeft -= skyline[cursor].width;
    }
    return y;
}

void skylineInsert(
    std::vector<SkylineNode>& skyline,
    size_t index,
    uint32_t x,
    uint32_t y,
    uint32_t width,
    uint32_t height) {
    skyline.insert(
        skyline.begin() + static_cast<std::ptrdiff_t>(index),
        SkylineNode{.x = x, .y = y + height, .width = width});

    for (size_t cursor = index + 1; cursor < skyline.size();) {
        SkylineNode& previous = skyline[cursor - 1];
        SkylineNode& current = skyline[cursor];
        const uint64_t previousRight =
            static_cast<uint64_t>(previous.x) + previous.width;
        if (current.x >= previousRight) break;
        const uint32_t shrink = static_cast<uint32_t>(previousRight - current.x);
        if (current.width <= shrink) {
            skyline.erase(skyline.begin() + static_cast<std::ptrdiff_t>(cursor));
            continue;
        }
        current.x += shrink;
        current.width -= shrink;
        break;
    }

    for (size_t cursor = 1; cursor < skyline.size();) {
        if (skyline[cursor - 1].y == skyline[cursor].y) {
            skyline[cursor - 1].width += skyline[cursor].width;
            skyline.erase(skyline.begin() + static_cast<std::ptrdiff_t>(cursor));
        } else {
            ++cursor;
        }
    }
}

PackAttempt tryPack(const std::vector<PackInput>& inputs, uint32_t binWidth) {
    PackAttempt attempt;
    if (inputs.empty() || binWidth == 0) return attempt;

    std::vector<SkylineNode> skyline = {{.x = 0, .y = 0, .width = binWidth}};
    attempt.rects.resize(inputs.size());
    uint32_t usedHeight = 0;

    for (const auto& input : inputs) {
        if (input.width == 0 || input.height == 0 || input.width > binWidth) {
            return {};
        }

        bool found = false;
        size_t bestIndex = 0;
        uint32_t bestX = 0;
        uint32_t bestY = 0;
        uint64_t bestBottom = std::numeric_limits<uint64_t>::max();
        for (size_t index = 0; index < skyline.size(); ++index) {
            const auto y = skylineFit(skyline, index, input.width, binWidth);
            if (!y) continue;
            const uint64_t bottom = static_cast<uint64_t>(*y) + input.height;
            const auto key = std::tuple(bottom, *y, skyline[index].x);
            const auto bestKey = std::tuple(bestBottom, bestY, bestX);
            if (!found || key < bestKey) {
                found = true;
                bestIndex = index;
                bestX = skyline[index].x;
                bestY = *y;
                bestBottom = bottom;
            }
        }
        if (!found || bestBottom > std::numeric_limits<uint32_t>::max()) {
            return {};
        }

        skylineInsert(
            skyline, bestIndex, bestX, bestY, input.width, input.height);
        attempt.rects[input.groupIndex] = {
            .minX = static_cast<int32_t>(bestX),
            .minY = static_cast<int32_t>(bestY),
            .maxX = static_cast<int32_t>(bestX + input.width),
            .maxY = static_cast<int32_t>(bestY + input.height),
        };
        usedHeight = std::max(usedHeight, static_cast<uint32_t>(bestBottom));
    }

    attempt.valid = true;
    attempt.width = binWidth;
    attempt.height = usedHeight;
    return attempt;
}

std::vector<uint32_t> candidatePackWidths(
    uint32_t minimumWidth,
    uint32_t logicalWidth,
    uint64_t totalArea) {
    std::set<uint32_t> widths;
    const uint32_t maximumWidth = std::max(minimumWidth, logicalWidth);
    widths.insert(minimumWidth);
    widths.insert(maximumWidth);
    const double root = std::sqrt(static_cast<double>(totalArea));
    for (double factor : {0.75, 1.0, 1.25, 1.5, 2.0}) {
        const uint64_t raw = static_cast<uint64_t>(std::ceil(root * factor));
        widths.insert(static_cast<uint32_t>(
            std::clamp<uint64_t>(raw, minimumWidth, maximumWidth)));
    }
    uint32_t powerOfTwo = 1;
    while (powerOfTwo < minimumWidth && powerOfTwo <= (1u << 30)) {
        powerOfTwo <<= 1u;
    }
    while (powerOfTwo <= maximumWidth && powerOfTwo != 0) {
        widths.insert(powerOfTwo);
        if (powerOfTwo > (std::numeric_limits<uint32_t>::max() >> 1u)) break;
        powerOfTwo <<= 1u;
    }
    return {widths.begin(), widths.end()};
}

bool packGroups(PuppetEffectDomainPlan& plan) {
    std::vector<PackInput> inputs;
    inputs.reserve(plan.groups.size());
    uint32_t minimumWidth = 0;
    uint64_t totalArea = 0;
    for (const auto& group : plan.groups) {
        const uint32_t width = group.sourceFootprint.width();
        const uint32_t height = group.sourceFootprint.height();
        if (width == 0 || height == 0) return false;
        inputs.push_back({
            .groupIndex = group.groupIndex,
            .width = width,
            .height = height,
        });
        minimumWidth = std::max(minimumWidth, width);
        totalArea += static_cast<uint64_t>(width) * height;
    }
    std::stable_sort(inputs.begin(), inputs.end(), [](const auto& left, const auto& right) {
        return std::tuple(
                   std::max(left.width, left.height),
                   static_cast<uint64_t>(left.width) * left.height,
                   left.height,
                   left.width,
                   std::numeric_limits<uint32_t>::max() - left.groupIndex) >
               std::tuple(
                   std::max(right.width, right.height),
                   static_cast<uint64_t>(right.width) * right.height,
                   right.height,
                   right.width,
                   std::numeric_limits<uint32_t>::max() - right.groupIndex);
    });

    PackAttempt best;
    uint64_t bestArea = std::numeric_limits<uint64_t>::max();
    for (const uint32_t width : candidatePackWidths(
             minimumWidth, plan.logicalWidth, totalArea)) {
        PackAttempt attempt = tryPack(inputs, width);
        if (!attempt.valid) continue;
        const uint64_t area = static_cast<uint64_t>(attempt.width) * attempt.height;
        const auto key = std::tuple(area, attempt.height, attempt.width);
        const auto bestKey = std::tuple(bestArea, best.height, best.width);
        if (!best.valid || key < bestKey) {
            bestArea = area;
            best = std::move(attempt);
        }
    }
    if (!best.valid || best.rects.size() != plan.groups.size()) return false;

    plan.packedWidth = best.width;
    plan.packedHeight = best.height;
    plan.packedArea = bestArea;
    for (auto& group : plan.groups) {
        group.storageRect = best.rects[group.groupIndex];
    }
    return true;
}

}  // namespace

const char* puppetEffectDomainPlanReasonName(
    PuppetEffectDomainPlanReason reason) noexcept {
    switch (reason) {
        case PuppetEffectDomainPlanReason::None:
            return "none";
        case PuppetEffectDomainPlanReason::InvalidMesh:
            return "invalid_mesh";
        case PuppetEffectDomainPlanReason::UnsupportedTopology:
            return "unsupported_topology";
        case PuppetEffectDomainPlanReason::InvalidIndexCount:
            return "invalid_index_count";
        case PuppetEffectDomainPlanReason::IndexOutOfRange:
            return "index_out_of_range";
        case PuppetEffectDomainPlanReason::InvalidSubmeshRange:
            return "invalid_submesh_range";
        case PuppetEffectDomainPlanReason::NonFiniteVertex:
            return "non_finite_vertex";
        case PuppetEffectDomainPlanReason::EmptyDomain:
            return "empty_domain";
        case PuppetEffectDomainPlanReason::InvalidSourceFootprint:
            return "invalid_source_footprint";
        case PuppetEffectDomainPlanReason::PackingFailed:
            return "packing_failed";
    }
    return "unknown";
}

PuppetEffectDomainPlan buildPuppetEffectDomainPlan(
    const PuppetMesh& mesh,
    uint32_t logicalWidth,
    uint32_t logicalHeight,
    uint32_t guardX,
    uint32_t guardY) {
    PuppetEffectDomainPlan plan;
    plan.logicalWidth = logicalWidth;
    plan.logicalHeight = logicalHeight;
    plan.guardX = guardX;
    plan.guardY = guardY;
    plan.fullArea = static_cast<uint64_t>(logicalWidth) * logicalHeight;

    const auto fail = [&](PuppetEffectDomainPlanReason reason, std::string detail) {
        plan.valid = false;
        plan.reason = reason;
        plan.detail = std::move(detail);
        return plan;
    };

    if (!mesh.valid || mesh.vertices.empty() || mesh.indices.empty() ||
        logicalWidth == 0 || logicalHeight == 0) {
        return fail(PuppetEffectDomainPlanReason::InvalidMesh,
                    "mesh, indices, and logical extent must be non-empty");
    }
    if (mesh.topology != PuppetMesh::PrimitiveTopology::TriangleList) {
        return fail(PuppetEffectDomainPlanReason::UnsupportedTopology,
                    "only canonical triangle-list meshes are supported");
    }
    if (mesh.indices.size() % 3 != 0) {
        return fail(PuppetEffectDomainPlanReason::InvalidIndexCount,
                    "triangle-list index count is not divisible by three");
    }
    for (const auto index : mesh.indices) {
        if (index >= mesh.vertices.size()) {
            return fail(PuppetEffectDomainPlanReason::IndexOutOfRange,
                        "canonical index exceeds vertex count");
        }
    }
    for (const auto& vertex : mesh.vertices) {
        if (!finite(vertex.texCoord) || !finite(vertex.position)) {
            return fail(PuppetEffectDomainPlanReason::NonFiniteVertex,
                        "vertex contains non-finite position or UV");
        }
    }

    std::vector<uint32_t> indexToSubmesh(mesh.indices.size(), kNoPuppetSubmesh);
    for (uint32_t submeshIndex = 0; submeshIndex < mesh.submeshes.size();
         ++submeshIndex) {
        const auto& submesh = mesh.submeshes[submeshIndex];
        const uint64_t end =
            static_cast<uint64_t>(submesh.indexOffset) + submesh.indexCount;
        if (end > mesh.indices.size() || submesh.indexOffset % 3 != 0 ||
            submesh.indexCount % 3 != 0) {
            return fail(PuppetEffectDomainPlanReason::InvalidSubmeshRange,
                        "submesh range is outside or misaligned to triangle list");
        }
        for (uint32_t offset = submesh.indexOffset;
             offset < static_cast<uint32_t>(end); ++offset) {
            if (indexToSubmesh[offset] != kNoPuppetSubmesh &&
                indexToSubmesh[offset] != submeshIndex) {
                return fail(PuppetEffectDomainPlanReason::InvalidSubmeshRange,
                            "submesh ranges overlap");
            }
            indexToSubmesh[offset] = submeshIndex;
        }
    }

    DisjointSet vertices(mesh.vertices.size());
    const uint32_t triangleCount =
        static_cast<uint32_t>(mesh.indices.size() / 3);
    for (uint32_t triangle = 0; triangle < triangleCount; ++triangle) {
        const uint32_t a = mesh.indices[triangle * 3];
        const uint32_t b = mesh.indices[triangle * 3 + 1];
        const uint32_t c = mesh.indices[triangle * 3 + 2];
        vertices.unite(a, b);
        vertices.unite(a, c);
        if (a == b || b == c || a == c) ++plan.degenerateTriangleCount;
    }

    std::unordered_map<size_t, uint32_t> rootToIsland;
    std::vector<uint32_t> triangleIslands(triangleCount, 0);
    for (uint32_t triangle = 0; triangle < triangleCount; ++triangle) {
        const size_t root = vertices.find(mesh.indices[triangle * 3]);
        auto [it, inserted] = rootToIsland.emplace(
            root, static_cast<uint32_t>(rootToIsland.size()));
        const uint32_t islandIndex = it->second;
        triangleIslands[triangle] = islandIndex;
        if (inserted) {
            PuppetEffectIsland island;
            island.islandIndex = islandIndex;
            island.firstTriangle = triangle;
            island.uvMin = glm::vec2(std::numeric_limits<float>::infinity());
            island.uvMax = glm::vec2(-std::numeric_limits<float>::infinity());
            island.objectMin = glm::vec3(std::numeric_limits<float>::infinity());
            island.objectMax = glm::vec3(-std::numeric_limits<float>::infinity());
            plan.islands.push_back(std::move(island));
        }
        plan.islands[islandIndex].triangleIndices.push_back(triangle);
    }

    std::vector<std::set<uint32_t>> islandVertices(plan.islands.size());
    std::vector<std::set<uint32_t>> islandBones(plan.islands.size());
    std::vector<std::set<uint32_t>> islandSubmeshes(plan.islands.size());
    std::vector<std::set<uint32_t>> islandClipGroups(plan.islands.size());

    for (uint32_t triangle = 0; triangle < triangleCount; ++triangle) {
        const uint32_t islandIndex = triangleIslands[triangle];
        auto& island = plan.islands[islandIndex];
        const uint32_t submesh = submeshForTriangle(
            triangle * 3, indexToSubmesh);
        if (submesh != kNoPuppetSubmesh) {
            islandSubmeshes[islandIndex].insert(submesh);
        }
        for (uint32_t corner = 0; corner < 3; ++corner) {
            const uint32_t vertexIndex = mesh.indices[triangle * 3 + corner];
            const auto& vertex = mesh.vertices[vertexIndex];
            islandVertices[islandIndex].insert(vertexIndex);
            island.uvMin = glm::min(island.uvMin, vertex.texCoord);
            island.uvMax = glm::max(island.uvMax, vertex.texCoord);
            island.objectMin = glm::min(island.objectMin, vertex.position);
            island.objectMax = glm::max(island.objectMax, vertex.position);
            for (uint32_t influence = 0; influence < 4; ++influence) {
                if (std::isfinite(vertex.blendWeights[influence]) &&
                    std::abs(vertex.blendWeights[influence]) > 1.0e-7f) {
                    islandBones[islandIndex].insert(
                        vertex.blendIndices[influence]);
                }
            }
        }
    }

    for (uint32_t clipIndex = 0; clipIndex < mesh.clipGroups.size(); ++clipIndex) {
        const auto& clip = mesh.clipGroups[clipIndex];
        std::set<uint32_t> clipSubmeshes(clip.maskSubmeshIndices.begin(),
                                        clip.maskSubmeshIndices.end());
        clipSubmeshes.insert(clip.targetSubmeshIndex);
        for (uint32_t islandIndex = 0; islandIndex < plan.islands.size();
             ++islandIndex) {
            for (const uint32_t submesh : islandSubmeshes[islandIndex]) {
                if (clipSubmeshes.contains(submesh)) {
                    islandClipGroups[islandIndex].insert(clipIndex);
                    break;
                }
            }
        }
    }

    for (uint32_t islandIndex = 0; islandIndex < plan.islands.size();
         ++islandIndex) {
        auto& island = plan.islands[islandIndex];
        island.vertexIndices.assign(islandVertices[islandIndex].begin(),
                                    islandVertices[islandIndex].end());
        island.boneIndices.assign(islandBones[islandIndex].begin(),
                                  islandBones[islandIndex].end());
        island.submeshIndices.assign(islandSubmeshes[islandIndex].begin(),
                                     islandSubmeshes[islandIndex].end());
        island.clipGroupIndices.assign(islandClipGroups[islandIndex].begin(),
                                       islandClipGroups[islandIndex].end());
        plan.uvOutsideUnit = plan.uvOutsideUnit || island.uvMin.x < 0.0f ||
                             island.uvMin.y < 0.0f || island.uvMax.x > 1.0f ||
                             island.uvMax.y > 1.0f;
        island.logicalCore = {
            .minX = static_cast<int32_t>(std::clamp(
                std::floor(static_cast<double>(island.uvMin.x) * logicalWidth),
                0.0, static_cast<double>(logicalWidth))),
            .minY = static_cast<int32_t>(std::clamp(
                std::floor(static_cast<double>(island.uvMin.y) * logicalHeight),
                0.0, static_cast<double>(logicalHeight))),
            .maxX = static_cast<int32_t>(std::clamp(
                std::ceil(static_cast<double>(island.uvMax.x) * logicalWidth),
                0.0, static_cast<double>(logicalWidth))),
            .maxY = static_cast<int32_t>(std::clamp(
                std::ceil(static_cast<double>(island.uvMax.y) * logicalHeight),
                0.0, static_cast<double>(logicalHeight))),
        };
        if (island.logicalCore.empty()) {
            return fail(PuppetEffectDomainPlanReason::EmptyDomain,
                        "an island maps to an empty clamped logical rectangle");
        }
        island.sourceFootprint = expandedRect(
            island.logicalCore, guardX, guardY, logicalWidth, logicalHeight);
        plan.summedCoreArea += island.logicalCore.area();
        plan.summedFootprintArea += island.sourceFootprint.area();
    }

    for (uint32_t triangle = 0; triangle < triangleCount; ++triangle) {
        const uint32_t islandIndex = triangleIslands[triangle];
        const uint32_t submesh = submeshForTriangle(
            triangle * 3, indexToSubmesh);
        if (!plan.orderedRuns.empty()) {
            auto& previous = plan.orderedRuns.back();
            if (previous.islandIndex == islandIndex &&
                previous.submeshIndex == submesh &&
                previous.indexOffset + previous.indexCount == triangle * 3) {
                previous.indexCount += 3;
                continue;
            }
        }
        plan.orderedRuns.push_back({
            .islandIndex = islandIndex,
            .submeshIndex = submesh,
            .indexOffset = triangle * 3,
            .indexCount = 3,
        });
    }
    for (uint32_t runIndex = 0; runIndex < plan.orderedRuns.size(); ++runIndex) {
        plan.islands[plan.orderedRuns[runIndex].islandIndex]
            .orderedRunIndices.push_back(runIndex);
    }

    // Overlapping logical footprints do not by themselves require a merge.
    // Each island owns a complete dependency footprint and may duplicate the
    // overlap in compact storage. That preserves the original intermediate
    // values without turning a chain of pairwise bbox overlaps into one giant
    // rectangle. Clip target/source atoms remain the conservative forced-merge
    // boundary; later cost modelling may merge other groups only when doing so
    // reduces physical area.
    DisjointSet groups(plan.islands.size());
    for (const auto& clip : mesh.clipGroups) {
        std::set<uint32_t> clipSubmeshes(clip.maskSubmeshIndices.begin(),
                                        clip.maskSubmeshIndices.end());
        clipSubmeshes.insert(clip.targetSubmeshIndex);
        std::optional<uint32_t> firstIsland;
        for (uint32_t islandIndex = 0; islandIndex < plan.islands.size();
             ++islandIndex) {
            bool member = false;
            for (const uint32_t submesh : plan.islands[islandIndex].submeshIndices) {
                if (clipSubmeshes.contains(submesh)) {
                    member = true;
                    break;
                }
            }
            if (!member) continue;
            if (!firstIsland) {
                firstIsland = islandIndex;
            } else {
                groups.unite(*firstIsland, islandIndex);
            }
        }
    }

    std::map<size_t, uint32_t> rootToGroup;
    for (uint32_t islandIndex = 0; islandIndex < plan.islands.size();
         ++islandIndex) {
        const size_t root = groups.find(islandIndex);
        auto [it, inserted] = rootToGroup.emplace(
            root, static_cast<uint32_t>(rootToGroup.size()));
        if (inserted) {
            PuppetEffectGroup group;
            group.groupIndex = it->second;
            plan.groups.push_back(std::move(group));
        }
        auto& group = plan.groups[it->second];
        group.islandIndices.push_back(islandIndex);
        group.logicalCore = rectUnion(
            group.logicalCore, plan.islands[islandIndex].logicalCore);
        group.sourceFootprint = rectUnion(
            group.sourceFootprint, plan.islands[islandIndex].sourceFootprint);
    }
    for (uint32_t runIndex = 0; runIndex < plan.orderedRuns.size(); ++runIndex) {
        const uint32_t islandIndex = plan.orderedRuns[runIndex].islandIndex;
        const size_t root = groups.find(islandIndex);
        plan.groups[rootToGroup.at(root)].orderedRunIndices.push_back(runIndex);
    }
    for (const auto& group : plan.groups) {
        plan.groupedFootprintArea += group.sourceFootprint.area();
    }

    if (!packGroups(plan)) {
        return fail(PuppetEffectDomainPlanReason::PackingFailed,
                    "deterministic skyline packing found no valid layout");
    }

    plan.valid = true;
    plan.reason = PuppetEffectDomainPlanReason::None;
    plan.detail.clear();
    return plan;
}


PuppetEffectDomainPlan repackPuppetEffectDomainPlan(
    const PuppetEffectDomainPlan& topologyPlan,
    const std::vector<PuppetEffectPixelRect>& sourceFootprints) {
    PuppetEffectDomainPlan plan = topologyPlan;
    const auto fail = [&](PuppetEffectDomainPlanReason reason, std::string detail) {
        plan.valid = false;
        plan.reason = reason;
        plan.detail = std::move(detail);
        plan.packedWidth = 0;
        plan.packedHeight = 0;
        plan.packedArea = 0;
        return plan;
    };
    if (!topologyPlan.valid || topologyPlan.islands.empty()) {
        return fail(PuppetEffectDomainPlanReason::InvalidMesh,
                    "a valid topology plan is required");
    }
    if (sourceFootprints.size() != topologyPlan.islands.size()) {
        return fail(PuppetEffectDomainPlanReason::InvalidSourceFootprint,
                    "source footprint count does not match island count");
    }

    plan.guardX = 0;
    plan.guardY = 0;
    plan.summedFootprintArea = 0;
    plan.groupedFootprintArea = 0;
    plan.packedWidth = 0;
    plan.packedHeight = 0;
    plan.packedArea = 0;
    for (size_t index = 0; index < plan.islands.size(); ++index) {
        const auto& core = plan.islands[index].logicalCore;
        const auto& footprint = sourceFootprints[index];
        const bool inBounds = footprint.minX >= 0 && footprint.minY >= 0 &&
                              footprint.maxX <= static_cast<int32_t>(plan.logicalWidth) &&
                              footprint.maxY <= static_cast<int32_t>(plan.logicalHeight);
        const bool containsCore = footprint.minX <= core.minX &&
                                  footprint.minY <= core.minY &&
                                  footprint.maxX >= core.maxX &&
                                  footprint.maxY >= core.maxY;
        if (footprint.empty() || !inBounds || !containsCore) {
            return fail(PuppetEffectDomainPlanReason::InvalidSourceFootprint,
                        "footprint is empty, out of bounds, or does not contain core");
        }
        plan.islands[index].sourceFootprint = footprint;
        plan.summedFootprintArea += footprint.area();
        plan.guardX = std::max<uint32_t>(
            plan.guardX,
            static_cast<uint32_t>(std::max(core.minX - footprint.minX,
                                           footprint.maxX - core.maxX)));
        plan.guardY = std::max<uint32_t>(
            plan.guardY,
            static_cast<uint32_t>(std::max(core.minY - footprint.minY,
                                           footprint.maxY - core.maxY)));
    }

    for (auto& group : plan.groups) {
        group.sourceFootprint = {};
        group.storageRect = {};
        for (const uint32_t islandIndex : group.islandIndices) {
            if (islandIndex >= plan.islands.size()) {
                return fail(PuppetEffectDomainPlanReason::InvalidSourceFootprint,
                            "group references an invalid island");
            }
            group.sourceFootprint = rectUnion(
                group.sourceFootprint,
                plan.islands[islandIndex].sourceFootprint);
        }
        if (group.sourceFootprint.empty()) {
            return fail(PuppetEffectDomainPlanReason::InvalidSourceFootprint,
                        "group dependency footprint is empty");
        }
        plan.groupedFootprintArea += group.sourceFootprint.area();
    }

    if (!packGroups(plan)) {
        return fail(PuppetEffectDomainPlanReason::PackingFailed,
                    "deterministic skyline packing found no valid layout");
    }
    plan.valid = true;
    plan.reason = PuppetEffectDomainPlanReason::None;
    plan.detail.clear();
    return plan;
}

}  // namespace SceneRuntime
