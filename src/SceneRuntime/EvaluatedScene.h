#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <glm/glm.hpp>

#include "SceneGraph.h"

namespace SceneRuntime {

struct EvaluatedLocalValues {
    glm::vec3 origin = glm::vec3(0.0f);
    glm::vec3 scale = glm::vec3(1.0f);
    glm::vec3 anglesDeg = glm::vec3(0.0f);
    bool visible = true;
    float alpha = 1.0f;
    glm::vec4 color = glm::vec4(1.0f);
};

struct EvaluatedLayerFlags {
    bool visible = true;
    bool usesAttachmentSpace = false;
    bool usesNodeRootedYBasis = false;
};

struct EvaluatedInheritedState {
    glm::vec2 parallaxDepth = glm::vec2(0.0f);
};

struct EvaluatedTransformState {
    bool authoritative = false;
    bool attachmentResolved = false;
    bool hasWorldMatrixYUp = false;
    glm::vec3 worldOrigin = glm::vec3(0.0f);
    glm::vec3 worldScale = glm::vec3(1.0f);
    glm::vec3 worldAnglesDeg = glm::vec3(0.0f);
    glm::mat3 worldMatrixYUp = glm::mat3(1.0f);
    glm::vec2 propagatedRootShiftScreen = glm::vec2(0.0f);
};

/// Pre-computed autosize / crop geometry for image layers.
/// Only meaningful when `kind == LayerKind::Image`.
struct EvaluatedImageGeometry {
    /// Effective pixel size of the object after fullscreen / solidLayer / texture fallback.
    glm::vec2 objSize = glm::vec2(0.0f);
    /// Cropped content size (== objSize before autosize padding).
    glm::vec2 croppedSize = glm::vec2(0.0f);
    /// Padded logical size (== croppedSize + 2*|cropOffset| when autosize).
    glm::vec2 logicalSize = glm::vec2(0.0f);
    /// Offset of the visible content inside the padded RT.
    glm::vec2 visibleOffsetInLogical = glm::vec2(0.0f);
    /// Screen-space origin used for quad computation (may be logical or plain).
    glm::vec2 authoredOriginScreen = glm::vec2(0.0f);
    /// True when the object's autosize canvas needs padding restoration.
    bool restoreAutosizeCanvas = false;
    /// True when the autosize padding collapses to a single axis.
    bool restoreAutosizeFinalQuad = false;
    /// True when fullscreen/solidLayer → aspect-fit is active.
    bool useAspectFit = false;
    /// Aspect-fit scale (only meaningful when useAspectFit).
    glm::vec2 aspectFitScale = glm::vec2(1.0f);
    /// Aspect-fit offset (only meaningful when useAspectFit).
    glm::vec2 aspectFitOffset = glm::vec2(0.0f);
};

/// Rendering strategy flags determined by the evaluator so the renderer
/// doesn't need to re-derive them.
struct EvaluatedRenderStrategy {
    /// Index of the deferred final scene effect pass, if eligible.
    int deferredFinalSceneEffectIndex = -1;
    /// Number of non-swap effect draw passes.
    int effectDrawPassCount = 0;
    /// True when the object can be rendered directly into the scene FB.
    bool directToSceneEligible = false;
    /// True when materialEnc + effect passes can be skipped entirely
    /// (deferred effect reads baseTexture directly in scene composite).
    bool skipMaterialAndEffects = false;
    /// True when an opt-in, load-time-certified neutral opacity pass was
    /// removed from this object's effect schedule.
    bool neutralOpacityBypassed = false;
};

struct EvaluatedLayerNode {
    int id = -1;
    int parentId = -1;
    int sceneIndex = -1;
    LayerKind kind = LayerKind::Node;
    std::string name;
    std::vector<int> children;

    EvaluatedLocalValues local;
    EvaluatedTransformState transform;
    EvaluatedLayerFlags flags;
    EvaluatedInheritedState inherited;

    /// Image-specific geometry (only populated for Image nodes).
    EvaluatedImageGeometry geometry;
    /// Rendering strategy (only populated for Image nodes).
    EvaluatedRenderStrategy strategy;
};

struct EvaluatedScene {
    std::vector<EvaluatedLayerNode> nodes;
    std::unordered_map<int, size_t> indexById;

    [[nodiscard]] const EvaluatedLayerNode* findNode(int id) const {
        const auto it = indexById.find(id);
        if (it == indexById.end()) return nullptr;
        return &nodes[it->second];
    }

    [[nodiscard]] EvaluatedLayerNode* findNode(int id) {
        const auto it = indexById.find(id);
        if (it == indexById.end()) return nullptr;
        return &nodes[it->second];
    }
};

} // namespace SceneRuntime
