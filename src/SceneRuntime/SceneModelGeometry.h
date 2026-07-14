#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "SceneModelObject.h"

namespace SceneRuntime {

std::optional<SceneModelMesh> parseSceneModelMeshFromMdl(std::string_view content,
                                                         const std::string& filename);

struct SceneModelMeshStorage {
    SceneModelVertex* vertices = nullptr;
    size_t vertexCapacity = 0;
    uint32_t* indices = nullptr;
    size_t indexCapacity = 0;
};

struct SceneModelMeshMetadata {
    std::vector<std::string> materialFiles;
    glm::vec3 boundsMin = glm::vec3(0.0f);
    glm::vec3 boundsMax = glm::vec3(0.0f);
    uint32_t vertexCount = 0;
    uint32_t indexCount = 0;
};

using SceneModelMeshStorageFactory =
    std::function<std::optional<SceneModelMeshStorage>(uint32_t vertexCount,
                                                       uint32_t indexCount)>;

// Decode directly into caller-owned storage. The Metal renderer uses this to
// fill shared MTLBuffers without first building duplicate CPU vectors; tools
// and diagnostic paths can keep using parseSceneModelMeshFromMdl.
std::optional<SceneModelMeshMetadata> parseSceneModelMeshIntoStorage(
    std::string_view content,
    const std::string& filename,
    const SceneModelMeshStorageFactory& makeStorage);

// Scene loading needs only the authored material declarations. Keep that
// metadata path separate from full geometry expansion so loading a model does
// not allocate vertices/indices that the renderer would immediately parse
// again when it creates Metal buffers.
std::optional<std::vector<std::string>> parseSceneModelMaterialFilesFromMdl(
    std::string_view content,
    const std::string& filename);

} // namespace SceneRuntime
