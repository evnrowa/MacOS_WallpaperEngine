#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "WallpaperEngine/Data/Model/PuppetData.h"

namespace SceneRuntime {

inline constexpr uint32_t kNoPuppetSubmesh =
    std::numeric_limits<uint32_t>::max();

enum class PuppetEffectDomainPlanReason : uint8_t {
    None = 0,
    InvalidMesh,
    UnsupportedTopology,
    InvalidIndexCount,
    IndexOutOfRange,
    InvalidSubmeshRange,
    NonFiniteVertex,
    EmptyDomain,
    InvalidSourceFootprint,
    PackingFailed,
};

[[nodiscard]] const char* puppetEffectDomainPlanReasonName(
    PuppetEffectDomainPlanReason reason) noexcept;

struct PuppetEffectPixelRect {
    int32_t minX = 0;
    int32_t minY = 0;
    int32_t maxX = 0;
    int32_t maxY = 0;

    [[nodiscard]] bool empty() const noexcept {
        return maxX <= minX || maxY <= minY;
    }
    [[nodiscard]] uint32_t width() const noexcept {
        return empty() ? 0u : static_cast<uint32_t>(maxX - minX);
    }
    [[nodiscard]] uint32_t height() const noexcept {
        return empty() ? 0u : static_cast<uint32_t>(maxY - minY);
    }
    [[nodiscard]] uint64_t area() const noexcept {
        return static_cast<uint64_t>(width()) * height();
    }
};

struct PuppetEffectDrawRun {
    uint32_t islandIndex = 0;
    uint32_t submeshIndex = kNoPuppetSubmesh;
    uint32_t indexOffset = 0;
    uint32_t indexCount = 0;
};

struct PuppetEffectIsland {
    uint32_t islandIndex = 0;
    uint32_t firstTriangle = 0;
    glm::vec2 uvMin = glm::vec2(0.0f);
    glm::vec2 uvMax = glm::vec2(0.0f);
    glm::vec3 objectMin = glm::vec3(0.0f);
    glm::vec3 objectMax = glm::vec3(0.0f);
    PuppetEffectPixelRect logicalCore;
    PuppetEffectPixelRect sourceFootprint;
    std::vector<uint32_t> triangleIndices;
    std::vector<uint32_t> vertexIndices;
    std::vector<uint32_t> boneIndices;
    std::vector<uint32_t> submeshIndices;
    std::vector<uint32_t> clipGroupIndices;
    std::vector<uint32_t> orderedRunIndices;
};

struct PuppetEffectGroup {
    uint32_t groupIndex = 0;
    PuppetEffectPixelRect logicalCore;
    PuppetEffectPixelRect sourceFootprint;
    PuppetEffectPixelRect storageRect;
    std::vector<uint32_t> islandIndices;
    std::vector<uint32_t> orderedRunIndices;
};

struct PuppetEffectDomainPlan {
    bool valid = false;
    PuppetEffectDomainPlanReason reason =
        PuppetEffectDomainPlanReason::InvalidMesh;
    std::string detail;
    uint32_t logicalWidth = 0;
    uint32_t logicalHeight = 0;
    uint32_t guardX = 0;
    uint32_t guardY = 0;
    bool uvOutsideUnit = false;
    uint32_t degenerateTriangleCount = 0;
    uint32_t packedWidth = 0;
    uint32_t packedHeight = 0;
    uint64_t fullArea = 0;
    uint64_t summedCoreArea = 0;
    uint64_t summedFootprintArea = 0;
    uint64_t groupedFootprintArea = 0;
    uint64_t packedArea = 0;
    std::vector<PuppetEffectIsland> islands;
    std::vector<PuppetEffectDrawRun> orderedRuns;
    std::vector<PuppetEffectGroup> groups;
};

[[nodiscard]] PuppetEffectDomainPlan buildPuppetEffectDomainPlan(
    const WallpaperEngine::Data::Model::PuppetMesh& mesh,
    uint32_t logicalWidth,
    uint32_t logicalHeight,
    uint32_t guardX = 0,
    uint32_t guardY = 0);

// Rebuild group footprints and deterministic storage packing from per-island
// dependency rectangles. The topology, ordered runs, clip atoms and island ids
// are inherited from a previously valid topology plan. Every supplied rectangle
// must be in logical bounds and contain its island core.
[[nodiscard]] PuppetEffectDomainPlan repackPuppetEffectDomainPlan(
    const PuppetEffectDomainPlan& topologyPlan,
    const std::vector<PuppetEffectPixelRect>& sourceFootprints);

}  // namespace SceneRuntime
