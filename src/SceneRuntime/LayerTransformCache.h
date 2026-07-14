#pragma once

#include <cstdint>

#include <glm/glm.hpp>

namespace SceneRuntime {

struct LayerBaseTransformCacheEntry {
    bool valid = false;
    int kind = -1;
    int parentId = -1;
    const void* sourcePtr = nullptr;
    bool usesNodeRootedYBasis = false;
    bool parentUsesAttachmentSpace = false;
    bool rootYFlip = false;
    bool canvasScriptNodeRoot = false;
    glm::vec2 orthoSafe = glm::vec2(0.0f);
    glm::vec3 localOrigin = glm::vec3(0.0f);
    glm::vec3 localScale = glm::vec3(1.0f);
    glm::vec3 localAnglesDeg = glm::vec3(0.0f);
    glm::vec3 parentOrigin = glm::vec3(0.0f);
    glm::vec3 parentScale = glm::vec3(1.0f);
    glm::vec3 parentAnglesDeg = glm::vec3(0.0f);
    glm::vec3 worldOrigin = glm::vec3(0.0f);
    glm::vec3 worldScale = glm::vec3(1.0f);
    glm::vec3 worldAnglesDeg = glm::vec3(0.0f);
};

} // namespace SceneRuntime
