#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "SceneLight.h"
#include "SceneObject.h"
#include "SceneParticleObject.h"
#include "SceneRuntime.h"

namespace SceneRuntime {

enum class LayerKind {
    Node,
    Image,
    Model,
    Light,
    Particle,
};

struct SceneGraphNode {
    int id = -1;
    int sceneIndex = -1;
    int parentId = -1;
    LayerKind kind = LayerKind::Node;
    std::string name;
    std::vector<int> dependencies;
    std::string attachment;

    const ::SceneRuntime::SceneRuntime::NodeTransform* nodeTransform = nullptr;
    const SceneObject* object = nullptr;
    const SceneModelObject* model = nullptr;
    const SceneLight* light = nullptr;
    const SceneParticleObject* particle = nullptr;

    std::vector<int> children;
};

struct SceneGraph {
    std::vector<SceneGraphNode> nodes;
    std::unordered_map<int, size_t> indexById;

    [[nodiscard]] const SceneGraphNode* findNode(int id) const;
    [[nodiscard]] SceneGraphNode* findNode(int id);
};

[[nodiscard]] SceneGraph buildSceneGraph(const ::SceneRuntime::SceneRuntime& runtime);
[[nodiscard]] const char* toString(LayerKind kind);

} // namespace SceneRuntime
