#include "SceneGraph.h"

#include <algorithm>

namespace SceneRuntime {
namespace {

SceneGraphNode& ensureNode(SceneGraph& graph, int id) {
    const auto [it, inserted] = graph.indexById.emplace(id, graph.nodes.size());
    if (inserted) {
        graph.nodes.push_back(SceneGraphNode{});
        graph.nodes.back().id = id;
        return graph.nodes.back();
    }

    return graph.nodes[it->second];
}

void rebuildIndex(SceneGraph& graph) {
    graph.indexById.clear();
    graph.indexById.reserve(graph.nodes.size());
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        graph.indexById.emplace(graph.nodes[i].id, i);
    }
}

void sortChildren(SceneGraph& graph) {
    for (auto& node : graph.nodes) {
        std::sort(node.children.begin(), node.children.end(), [&](int lhsId, int rhsId) {
            const SceneGraphNode* lhs = graph.findNode(lhsId);
            const SceneGraphNode* rhs = graph.findNode(rhsId);
            if (!lhs || !rhs) return lhsId < rhsId;

            const bool lhsHasSceneIndex = lhs->sceneIndex >= 0;
            const bool rhsHasSceneIndex = rhs->sceneIndex >= 0;
            if (lhsHasSceneIndex != rhsHasSceneIndex) return lhsHasSceneIndex > rhsHasSceneIndex;
            if (lhs->sceneIndex != rhs->sceneIndex) return lhs->sceneIndex < rhs->sceneIndex;
            return lhs->id < rhs->id;
        });
    }
}

} // namespace

const SceneGraphNode* SceneGraph::findNode(int id) const {
    const auto it = indexById.find(id);
    if (it == indexById.end()) return nullptr;
    return &nodes[it->second];
}

SceneGraphNode* SceneGraph::findNode(int id) {
    const auto it = indexById.find(id);
    if (it == indexById.end()) return nullptr;
    return &nodes[it->second];
}

SceneGraph buildSceneGraph(const ::SceneRuntime::SceneRuntime& runtime) {
    SceneGraph graph;
    graph.nodes.reserve(runtime.nodeTransforms.size() + runtime.objects.size() +
                        runtime.models.size() + runtime.lights.size() +
                        runtime.particles.size());
    graph.indexById.reserve(graph.nodes.capacity());

    for (const auto& [id, nodeTransform] : runtime.nodeTransforms) {
        SceneGraphNode& node = ensureNode(graph, id);
        node.parentId = nodeTransform.parentId;
        node.attachment = nodeTransform.attachment;
        node.nodeTransform = &nodeTransform;
    }

    for (const auto& object : runtime.objects) {
        SceneGraphNode& node = ensureNode(graph, object.id);
        node.sceneIndex = object.sceneIndex;
        node.parentId = object.parentId;
        node.kind = LayerKind::Image;
        node.name = object.name;
        node.dependencies = object.dependencies;
        node.attachment = object.attachment;
        node.object = &object;
    }

    for (const auto& model : runtime.models) {
        SceneGraphNode& node = ensureNode(graph, model.id);
        node.sceneIndex = model.sceneIndex;
        node.parentId = model.parentId;
        node.kind = LayerKind::Model;
        node.name = model.name;
        node.dependencies = model.dependencies;
        node.attachment = model.attachment;
        node.model = &model;
    }

    for (const auto& light : runtime.lights) {
        SceneGraphNode& node = ensureNode(graph, light.id);
        node.sceneIndex = light.sceneIndex;
        node.parentId = light.parentId;
        node.kind = LayerKind::Light;
        node.name = light.name;
        node.dependencies = light.dependencies;
        node.light = &light;
    }

    for (const auto& particle : runtime.particles) {
        SceneGraphNode& node = ensureNode(graph, particle.id);
        node.sceneIndex = particle.sceneIndex;
        node.parentId = particle.parentId;
        node.kind = LayerKind::Particle;
        node.name = particle.name;
        node.dependencies = particle.dependencies;
        node.particle = &particle;
    }

    std::sort(graph.nodes.begin(), graph.nodes.end(), [](const SceneGraphNode& lhs, const SceneGraphNode& rhs) {
        const bool lhsHasSceneIndex = lhs.sceneIndex >= 0;
        const bool rhsHasSceneIndex = rhs.sceneIndex >= 0;
        if (lhsHasSceneIndex != rhsHasSceneIndex) return lhsHasSceneIndex > rhsHasSceneIndex;
        if (lhs.sceneIndex != rhs.sceneIndex) return lhs.sceneIndex < rhs.sceneIndex;
        return lhs.id < rhs.id;
    });

    rebuildIndex(graph);

    for (auto& node : graph.nodes) {
        node.children.clear();
    }

    for (const auto& node : graph.nodes) {
        if (node.parentId < 0) continue;
        if (SceneGraphNode* parent = graph.findNode(node.parentId)) {
            parent->children.push_back(node.id);
        }
    }

    sortChildren(graph);

    return graph;
}

const char* toString(LayerKind kind) {
    switch (kind) {
        case LayerKind::Node:
            return "node";
        case LayerKind::Image:
            return "image";
        case LayerKind::Model:
            return "model";
        case LayerKind::Light:
            return "light";
        case LayerKind::Particle:
            return "particle";
    }

    return "unknown";
}

} // namespace SceneRuntime
