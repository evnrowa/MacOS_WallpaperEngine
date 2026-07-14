#pragma once

#include <optional>
#include <string>
#include <unordered_map>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "EvaluatedScene.h"
#include "SceneAngleUnits.h"
#include "SceneLight.h"
#include "SceneObject.h"
#include "SceneRuntime.h"

namespace SceneRuntime {

struct ResolvedTransform {
    glm::vec3 origin = glm::vec3(0.0f);
    glm::vec3 scale = glm::vec3(1.0f);
    glm::vec3 anglesDeg = glm::vec3(0.0f);
    // Phase 1 of option-c refactor: a propagation channel for root-level
    // shifts (static parallax today; mouse parallax + puppet drift in
    // future phases).  Stored in screen-Y-down coords so consumer sites
    // can add directly to authoredOriginScreen without convention juggling.
    // applyParentTransform copies parent's value to child unchanged — the
    // shift is computed once at root and inherited by all descendants,
    // mirroring WE's matrix-stack push-translate semantics without
    // depending on origin's heterogeneous Y conventions.
    glm::vec2 propagatedRootShiftScreen = glm::vec2(0.0f);

    // Direct 3-D model layers need the complete parent-to-child matrix chain.
    // Adding Euler angles component-wise is not equivalent to multiplying
    // rotations around different axes (and also loses shear from non-uniform
    // parent scales). Keep the decomposed fields for the established 2-D
    // consumers, while model-space resolution carries the lossless matrix.
    glm::mat4 modelWorldMatrix = glm::mat4(1.0f);
    bool modelWorldMatrixAuthoritative = false;
};

inline glm::mat4 resolvedModelWorldMatrix(const ResolvedTransform& transform) {
    if (transform.modelWorldMatrixAuthoritative) return transform.modelWorldMatrix;

    glm::mat4 model(1.0f);
    model = glm::translate(model, transform.origin);
    model = model * sceneRotationMatrixXYZ(transform.anglesDeg);
    return glm::scale(model, transform.scale);
}

struct ResolvedParticleTransform {
    glm::vec3 origin = glm::vec3(0.0f);
    glm::vec3 scale = glm::vec3(1.0f);
    glm::vec3 anglesRad = glm::vec3(0.0f);
    glm::vec2 propagatedRootShiftScreen = glm::vec2(0.0f);
};

inline void applyParentTransform(ResolvedTransform& child, const ResolvedTransform& parent, bool useNodeRootedYBasis) {
    glm::vec3 origin = child.origin;
    origin.x *= parent.scale.x;
    origin.y *= parent.scale.y;
    origin.z *= parent.scale.z;

    origin.y = -origin.y;
    glm::mat4 rot(1.0f);
    // A node-rooted child offset has just been converted from WE's authored
    // Y-up basis to the renderer's Y-down screen basis. Reflection conjugates
    // planar rotation, so the parent Z angle changes sign for the translated
    // offset. The child's accumulated angle remains authored Y-up and is
    // converted by the projection path later. Keeping those two domains
    // separate reproduces WE's T(parent) * R(parent) * T(child) stack.
    const float parentOffsetZ = sceneAngleRadians(parent.anglesDeg.z) *
        (useNodeRootedYBasis ? -1.0f : 1.0f);
    rot = glm::rotate(rot, parentOffsetZ, glm::vec3(0, 0, 1));
    rot = glm::rotate(rot, sceneAngleRadians(parent.anglesDeg.y), glm::vec3(0, 1, 0));
    rot = glm::rotate(rot, sceneAngleRadians(parent.anglesDeg.x), glm::vec3(1, 0, 0));
    origin = glm::vec3(rot * glm::vec4(origin, 1.0f));
    if (!useNodeRootedYBasis) {
        origin.y = -origin.y;
    }

    child.origin = origin + parent.origin;
    child.scale = parent.scale * child.scale;
    child.anglesDeg = parent.anglesDeg + child.anglesDeg;
    // Inherit the root shift unchanged.  (If the child is itself a root
    // in some sub-graph that's relevant later, its own root shift is
    // computed separately and OVERWRITES this — see resolveWorldTransform.)
    child.propagatedRootShiftScreen = parent.propagatedRootShiftScreen;
}

class TransformResolver {
    public:
        TransformResolver(const SceneRuntime& scene,
                          const EvaluatedScene& evaluatedScene);

        [[nodiscard]] ResolvedTransform resolveObjectTransform(const SceneObject& obj);
        [[nodiscard]] ResolvedTransform resolveObjectModelTransform(const SceneObject& obj);
        [[nodiscard]] ResolvedTransform resolveModelTransform(const SceneModelObject& model);
        [[nodiscard]] ResolvedTransform resolveLightTransform(const SceneLight& light);
        [[nodiscard]] ResolvedParticleTransform resolveParticleTransform(const SceneParticleObject& particle);
        [[nodiscard]] bool resolveObjectVisible(const SceneObject& obj) const;
        [[nodiscard]] bool resolveModelVisible(const SceneModelObject& model) const;
        [[nodiscard]] bool resolveLightVisible(const SceneLight& light) const;
        [[nodiscard]] bool resolveParticleVisible(const SceneParticleObject& particle) const;
        [[nodiscard]] bool resolveParticleUsesNodeRootedYBasis(const SceneParticleObject& particle) const;
        [[nodiscard]] glm::vec2 resolveObjectParallaxDepth(const SceneObject& obj) const;
        [[nodiscard]] glm::vec2 resolveParticleParallaxDepth(const SceneParticleObject& particle) const;
        [[nodiscard]] std::optional<ResolvedTransform> resolveModelSpaceNodeTransform(int nodeId);

    private:
    [[nodiscard]] const EvaluatedLayerNode* findEvaluatedNode(int id) const;
    [[nodiscard]] std::optional<ResolvedTransform> evaluatedResolvedTransform(int id) const;
    [[nodiscard]] bool resolveNodeUsesNodeRootedYBasis(int nodeId) const;
    [[nodiscard]] bool resolveParentUsesNodeRootedYBasisFromId(int parentId) const;
    [[nodiscard]] bool resolveObjectUsesNodeRootedYBasis(const SceneObject& obj) const;
    [[nodiscard]] bool resolveModelUsesNodeRootedYBasis(const SceneModelObject& model) const;
    [[nodiscard]] std::optional<ResolvedTransform> resolveNodeTransform(int nodeId);
    [[nodiscard]] std::optional<ResolvedTransform> resolveModelNodeTransform(int nodeId);

    const SceneRuntime& m_scene;
    const EvaluatedScene& m_evaluatedScene;

    std::unordered_map<int, size_t> m_objIndexById;
    std::unordered_map<int, size_t> m_modelIndexById;
    std::unordered_map<int, size_t> m_lightIndexById;
    std::unordered_map<int, size_t> m_particleIndexById;
    std::unordered_map<int, ResolvedTransform> m_resolvedTransforms;
    std::unordered_map<int, ResolvedTransform> m_resolvedModelTransforms;
    std::unordered_map<int, ResolvedTransform> m_resolvedNodes;
    std::unordered_map<int, ResolvedTransform> m_resolvedModelNodes;
    std::unordered_map<int, ResolvedTransform> m_resolvedLightTransforms;
    std::unordered_map<int, ResolvedParticleTransform> m_resolvedParticleTransforms;
};

} // namespace SceneRuntime
