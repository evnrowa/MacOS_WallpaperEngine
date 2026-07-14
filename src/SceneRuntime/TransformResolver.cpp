#include "TransformResolver.h"
#include "UserSettingAccessors.h"

namespace SceneRuntime {
namespace {

using WallpaperEngine::Data::Model::UserSettingUniquePtr;

// vec3FromSetting / boolFromSetting now come from UserSettingAccessors.h (deduped); the free
// SceneRuntime:: versions resolve from the enclosing namespace.

void applySceneParentTransformToParticle(ResolvedParticleTransform& child,
                                         const ResolvedTransform& parent,
                                         bool useNodeRootedYBasis) {
    glm::vec3 origin = child.origin;
    origin.x *= parent.scale.x;
    origin.y *= parent.scale.y;
    origin.z *= parent.scale.z;

    origin.y = -origin.y;
    glm::mat4 rot(1.0f);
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
    child.anglesRad = sceneAnglesRadians(parent.anglesDeg) + child.anglesRad;
    child.propagatedRootShiftScreen = parent.propagatedRootShiftScreen;
}

void applyParticleParentTransformToParticle(ResolvedParticleTransform& child,
                                            const ResolvedParticleTransform& parent) {
    glm::vec3 origin = child.origin * parent.scale;

    origin.y = -origin.y;
    glm::mat4 rot(1.0f);
    rot = glm::rotate(rot, parent.anglesRad.z, glm::vec3(0, 0, 1));
    rot = glm::rotate(rot, parent.anglesRad.y, glm::vec3(0, 1, 0));
    rot = glm::rotate(rot, parent.anglesRad.x, glm::vec3(1, 0, 0));
    origin = glm::vec3(rot * glm::vec4(origin, 1.0f));
    origin.y = -origin.y;

    child.origin = origin + parent.origin;
    child.scale = parent.scale * child.scale;
    child.anglesRad = parent.anglesRad + child.anglesRad;
    child.propagatedRootShiftScreen = parent.propagatedRootShiftScreen;
}

void applyModelParentTransform(ResolvedTransform& child,
                               const ResolvedTransform& parent) {
    const glm::mat4 world =
        resolvedModelWorldMatrix(parent) * resolvedModelWorldMatrix(child);

    child.origin = glm::vec3(world[3]);
    child.scale = parent.scale * child.scale;
    child.anglesDeg = parent.anglesDeg + child.anglesDeg;
    child.propagatedRootShiftScreen = parent.propagatedRootShiftScreen;
    child.modelWorldMatrix = world;
    child.modelWorldMatrixAuthoritative = true;
}

} // namespace

TransformResolver::TransformResolver(const SceneRuntime& scene,
                                     const EvaluatedScene& evaluatedScene)
    : m_scene(scene)
    , m_evaluatedScene(evaluatedScene) {
    m_objIndexById.reserve(scene.objects.size());
    for (size_t i = 0; i < scene.objects.size(); ++i) {
        m_objIndexById.emplace(scene.objects[i].id, i);
    }

    m_modelIndexById.reserve(scene.models.size());
    for (size_t i = 0; i < scene.models.size(); ++i) {
        m_modelIndexById.emplace(scene.models[i].id, i);
    }

    m_lightIndexById.reserve(scene.lights.size());
    for (size_t i = 0; i < scene.lights.size(); ++i) {
        m_lightIndexById.emplace(scene.lights[i].id, i);
    }

    m_particleIndexById.reserve(scene.particles.size());
    for (size_t i = 0; i < scene.particles.size(); ++i) {
        m_particleIndexById.emplace(scene.particles[i].id, i);
    }

    m_resolvedTransforms.reserve(scene.objects.size());
    m_resolvedModelTransforms.reserve(scene.models.size());
    m_resolvedNodes.reserve(scene.nodeTransforms.size());
    m_resolvedModelNodes.reserve(scene.nodeTransforms.size());
    m_resolvedLightTransforms.reserve(scene.lights.size());
    m_resolvedParticleTransforms.reserve(scene.particles.size());
}

ResolvedTransform TransformResolver::resolveObjectTransform(const SceneObject& obj) {
    if (auto it = m_resolvedTransforms.find(obj.id); it != m_resolvedTransforms.end()) {
        return it->second;
    }

    if (auto evaluated = evaluatedResolvedTransform(obj.id)) {
        m_resolvedTransforms.emplace(obj.id, *evaluated);
        return *evaluated;
    }

    const glm::vec3 localOrigin = vec3FromSetting(obj.origin).value_or(glm::vec3(0.0f));
    const glm::vec3 localScale = vec3FromSetting(obj.scale).value_or(glm::vec3(1.0f));
    const glm::vec3 localAngles = vec3FromSetting(obj.angles).value_or(glm::vec3(0.0f));
    ResolvedTransform out{localOrigin, localScale, localAngles};

    if (obj.parentId >= 0) {
        if (auto it = m_objIndexById.find(obj.parentId); it != m_objIndexById.end()) {
            applyParentTransform(out, resolveObjectTransform(m_scene.objects[it->second]), resolveObjectUsesNodeRootedYBasis(obj));
        } else if (auto itModel = m_modelIndexById.find(obj.parentId); itModel != m_modelIndexById.end()) {
            applyParentTransform(out, resolveModelTransform(m_scene.models[itModel->second]), resolveObjectUsesNodeRootedYBasis(obj));
        } else if (auto itLight = m_lightIndexById.find(obj.parentId); itLight != m_lightIndexById.end()) {
            applyParentTransform(out, resolveLightTransform(m_scene.lights[itLight->second]), resolveObjectUsesNodeRootedYBasis(obj));
        } else if (auto parentNode = resolveNodeTransform(obj.parentId)) {
            applyParentTransform(out, *parentNode, resolveObjectUsesNodeRootedYBasis(obj));
        }
    }

    m_resolvedTransforms.emplace(obj.id, out);
    return out;
}

ResolvedTransform TransformResolver::resolveModelTransform(const SceneModelObject& model) {
    if (auto it = m_resolvedModelTransforms.find(model.id); it != m_resolvedModelTransforms.end()) {
        return it->second;
    }

    const glm::vec3 localOrigin = vec3FromSetting(model.origin).value_or(glm::vec3(0.0f));
    const glm::vec3 localScale = vec3FromSetting(model.scale).value_or(glm::vec3(1.0f));
    const glm::vec3 localAngles = vec3FromSetting(model.angles).value_or(glm::vec3(0.0f));
    ResolvedTransform out{localOrigin, localScale, localAngles};

    if (model.parentId >= 0) {
        if (auto itObj = m_objIndexById.find(model.parentId); itObj != m_objIndexById.end()) {
            applyModelParentTransform(out, resolveObjectModelTransform(m_scene.objects[itObj->second]));
        } else if (auto itModel = m_modelIndexById.find(model.parentId); itModel != m_modelIndexById.end()) {
            applyModelParentTransform(out, resolveModelTransform(m_scene.models[itModel->second]));
        } else if (auto itLight = m_lightIndexById.find(model.parentId); itLight != m_lightIndexById.end()) {
            applyModelParentTransform(out, resolveLightTransform(m_scene.lights[itLight->second]));
        } else if (auto parentNode = resolveModelNodeTransform(model.parentId)) {
            applyModelParentTransform(out, *parentNode);
        }
    }
    if (const EvaluatedLayerNode* node = findEvaluatedNode(model.id)) {
        out.propagatedRootShiftScreen = node->transform.propagatedRootShiftScreen;
    }

    m_resolvedModelTransforms.emplace(model.id, out);
    return out;
}

ResolvedTransform TransformResolver::resolveObjectModelTransform(const SceneObject& obj) {
    const glm::vec3 localOrigin = vec3FromSetting(obj.origin).value_or(glm::vec3(0.0f));
    const glm::vec3 localScale = vec3FromSetting(obj.scale).value_or(glm::vec3(1.0f));
    const glm::vec3 localAngles = vec3FromSetting(obj.angles).value_or(glm::vec3(0.0f));
    ResolvedTransform out{localOrigin, localScale, localAngles};

    if (obj.parentId >= 0) {
        if (auto itObj = m_objIndexById.find(obj.parentId); itObj != m_objIndexById.end()) {
            applyModelParentTransform(out, resolveObjectModelTransform(m_scene.objects[itObj->second]));
        } else if (auto itModel = m_modelIndexById.find(obj.parentId); itModel != m_modelIndexById.end()) {
            applyModelParentTransform(out, resolveModelTransform(m_scene.models[itModel->second]));
        } else if (auto itLight = m_lightIndexById.find(obj.parentId); itLight != m_lightIndexById.end()) {
            applyModelParentTransform(out, resolveLightTransform(m_scene.lights[itLight->second]));
        } else if (auto parentNode = resolveModelNodeTransform(obj.parentId)) {
            applyModelParentTransform(out, *parentNode);
        }
    }

    return out;
}

ResolvedTransform TransformResolver::resolveLightTransform(const SceneLight& light) {
    if (auto it = m_resolvedLightTransforms.find(light.id); it != m_resolvedLightTransforms.end()) {
        return it->second;
    }

    if (auto evaluated = evaluatedResolvedTransform(light.id)) {
        m_resolvedLightTransforms.emplace(light.id, *evaluated);
        return *evaluated;
    }

    const glm::vec3 localOrigin = vec3FromSetting(light.origin).value_or(glm::vec3(0.0f));
    const glm::vec3 localScale = vec3FromSetting(light.scale).value_or(glm::vec3(1.0f));
    const glm::vec3 localAngles = vec3FromSetting(light.angles).value_or(glm::vec3(0.0f));
    ResolvedTransform out{localOrigin, localScale, localAngles};

    if (light.parentId >= 0) {
        const bool useNodeRootedYBasis = resolveParentUsesNodeRootedYBasisFromId(light.parentId);
        if (auto itObj = m_objIndexById.find(light.parentId); itObj != m_objIndexById.end()) {
            applyParentTransform(out, resolveObjectTransform(m_scene.objects[itObj->second]), useNodeRootedYBasis);
        } else if (auto itModel = m_modelIndexById.find(light.parentId); itModel != m_modelIndexById.end()) {
            applyParentTransform(out, resolveModelTransform(m_scene.models[itModel->second]), useNodeRootedYBasis);
        } else if (auto itLight = m_lightIndexById.find(light.parentId); itLight != m_lightIndexById.end()) {
            applyParentTransform(out, resolveLightTransform(m_scene.lights[itLight->second]), useNodeRootedYBasis);
        } else if (auto parentNode = resolveNodeTransform(light.parentId)) {
            applyParentTransform(out, *parentNode, useNodeRootedYBasis);
        }
    }

    m_resolvedLightTransforms.emplace(light.id, out);
    return out;
}

ResolvedParticleTransform TransformResolver::resolveParticleTransform(const SceneParticleObject& particle) {
    if (auto it = m_resolvedParticleTransforms.find(particle.id); it != m_resolvedParticleTransforms.end()) {
        return it->second;
    }

    const glm::vec3 localOrigin = vec3FromSetting(particle.origin).value_or(glm::vec3(0.0f));
    const glm::vec3 localScale = vec3FromSetting(particle.scale).value_or(glm::vec3(1.0f));
    const glm::vec3 localAnglesRad = vec3FromSetting(particle.angles).value_or(glm::vec3(0.0f));
    ResolvedParticleTransform out{localOrigin, localScale, localAnglesRad};

    if (particle.parentId >= 0) {
        const bool useNodeRootedYBasis = resolveParticleUsesNodeRootedYBasis(particle);
        if (auto itObj = m_objIndexById.find(particle.parentId); itObj != m_objIndexById.end()) {
            applySceneParentTransformToParticle(out, resolveObjectTransform(m_scene.objects[itObj->second]), useNodeRootedYBasis);
        } else if (auto itModel = m_modelIndexById.find(particle.parentId); itModel != m_modelIndexById.end()) {
            applySceneParentTransformToParticle(out, resolveModelTransform(m_scene.models[itModel->second]), useNodeRootedYBasis);
        } else if (auto itLight = m_lightIndexById.find(particle.parentId); itLight != m_lightIndexById.end()) {
            applySceneParentTransformToParticle(out, resolveLightTransform(m_scene.lights[itLight->second]), useNodeRootedYBasis);
        } else if (auto itParticle = m_particleIndexById.find(particle.parentId); itParticle != m_particleIndexById.end()) {
            applyParticleParentTransformToParticle(out, resolveParticleTransform(m_scene.particles[itParticle->second]));
        } else if (auto parentNode = resolveNodeTransform(particle.parentId)) {
            applySceneParentTransformToParticle(out, *parentNode, useNodeRootedYBasis);
        }
    }
    if (const EvaluatedLayerNode* node = findEvaluatedNode(particle.id)) {
        out.propagatedRootShiftScreen =
            node->transform.propagatedRootShiftScreen;
    }

    m_resolvedParticleTransforms.emplace(particle.id, out);
    return out;
}

bool TransformResolver::resolveObjectVisible(const SceneObject& obj) const {
    if (const EvaluatedLayerNode* node = findEvaluatedNode(obj.id)) {
        return node->flags.visible;
    }
    return boolFromSetting(obj.visible).value_or(true);
}

bool TransformResolver::resolveModelVisible(const SceneModelObject& model) const {
    if (auto nodeIt = m_scene.nodeTransforms.find(model.id); nodeIt != m_scene.nodeTransforms.end()) {
        return boolFromSetting(nodeIt->second.visible).value_or(true);
    }
    if (const EvaluatedLayerNode* node = findEvaluatedNode(model.id)) {
        return node->flags.visible;
    }
    return boolFromSetting(model.visible).value_or(true);
}

bool TransformResolver::resolveLightVisible(const SceneLight& light) const {
    if (const EvaluatedLayerNode* node = findEvaluatedNode(light.id)) {
        return node->flags.visible;
    }
    return boolFromSetting(light.visible).value_or(true);
}

bool TransformResolver::resolveParticleVisible(const SceneParticleObject& particle) const {
    if (particle.visibilitySourceParticleId >= 0 &&
        particle.visibilitySourceParticleId != particle.id) {
        if (auto it = m_particleIndexById.find(particle.visibilitySourceParticleId);
            it != m_particleIndexById.end() &&
            !resolveParticleVisible(m_scene.particles[it->second])) {
            return false;
        }
    }
    if (const EvaluatedLayerNode* node = findEvaluatedNode(particle.id)) {
        return node->flags.visible;
    }
    return boolFromSetting(particle.visible).value_or(true);
}

glm::vec2 TransformResolver::resolveObjectParallaxDepth(const SceneObject& obj) const {
    if (const EvaluatedLayerNode* node = findEvaluatedNode(obj.id)) {
        return node->inherited.parallaxDepth;
    }
    return obj.parallaxDepth;
}

glm::vec2 TransformResolver::resolveParticleParallaxDepth(const SceneParticleObject& particle) const {
    if (const EvaluatedLayerNode* node = findEvaluatedNode(particle.id)) {
        return node->inherited.parallaxDepth;
    }
    return particle.parallaxDepth;
}

std::optional<ResolvedTransform> TransformResolver::resolveModelSpaceNodeTransform(int nodeId) {
    return resolveModelNodeTransform(nodeId);
}

const EvaluatedLayerNode* TransformResolver::findEvaluatedNode(int id) const {
    return m_evaluatedScene.findNode(id);
}

std::optional<ResolvedTransform> TransformResolver::evaluatedResolvedTransform(int id) const {
    const EvaluatedLayerNode* node = findEvaluatedNode(id);
    if (!node || !node->transform.authoritative) {
        return std::nullopt;
    }
    return ResolvedTransform{
        node->transform.worldOrigin,
        node->transform.worldScale,
        node->transform.worldAnglesDeg,
        node->transform.propagatedRootShiftScreen,
    };
}

bool TransformResolver::resolveNodeUsesNodeRootedYBasis(int nodeId) const {
    if (const EvaluatedLayerNode* node = findEvaluatedNode(nodeId)) {
        return node->flags.usesNodeRootedYBasis;
    }
    return false;
}

bool TransformResolver::resolveParentUsesNodeRootedYBasisFromId(int parentId) const {
    if (parentId < 0) return false;
    if (const EvaluatedLayerNode* node = findEvaluatedNode(parentId)) {
        return node->flags.usesNodeRootedYBasis;
    }
    return false;
}

bool TransformResolver::resolveObjectUsesNodeRootedYBasis(const SceneObject& obj) const {
    if (const EvaluatedLayerNode* node = findEvaluatedNode(obj.id)) {
        return node->flags.usesNodeRootedYBasis;
    }
    return resolveParentUsesNodeRootedYBasisFromId(obj.parentId);
}

bool TransformResolver::resolveModelUsesNodeRootedYBasis(const SceneModelObject& model) const {
    if (const EvaluatedLayerNode* node = findEvaluatedNode(model.id)) {
        return node->flags.usesNodeRootedYBasis;
    }
    return resolveParentUsesNodeRootedYBasisFromId(model.parentId);
}

bool TransformResolver::resolveParticleUsesNodeRootedYBasis(const SceneParticleObject& particle) const {
    if (const EvaluatedLayerNode* node = findEvaluatedNode(particle.id)) {
        return node->flags.usesNodeRootedYBasis;
    }
    return resolveParentUsesNodeRootedYBasisFromId(particle.parentId);
}

std::optional<ResolvedTransform> TransformResolver::resolveNodeTransform(int nodeId) {
    if (auto it = m_resolvedNodes.find(nodeId); it != m_resolvedNodes.end()) {
        return it->second;
    }
    auto itNode = m_scene.nodeTransforms.find(nodeId);
    if (itNode == m_scene.nodeTransforms.end()) {
        return std::nullopt;
    }

    if (auto evaluated = evaluatedResolvedTransform(nodeId)) {
        m_resolvedNodes.emplace(nodeId, *evaluated);
        return evaluated;
    }

    ResolvedTransform out{itNode->second.origin, itNode->second.scale, itNode->second.anglesDeg};
    const int parentId = itNode->second.parentId;
    if (parentId >= 0) {
        if (auto itObj = m_objIndexById.find(parentId); itObj != m_objIndexById.end()) {
            applyParentTransform(out, resolveObjectTransform(m_scene.objects[itObj->second]), resolveNodeUsesNodeRootedYBasis(nodeId));
        } else if (auto itModel = m_modelIndexById.find(parentId); itModel != m_modelIndexById.end()) {
            applyParentTransform(out, resolveModelTransform(m_scene.models[itModel->second]), resolveNodeUsesNodeRootedYBasis(nodeId));
        } else if (auto itLight = m_lightIndexById.find(parentId); itLight != m_lightIndexById.end()) {
            applyParentTransform(out, resolveLightTransform(m_scene.lights[itLight->second]), resolveNodeUsesNodeRootedYBasis(nodeId));
        } else if (auto parentNode = resolveNodeTransform(parentId)) {
            applyParentTransform(out, *parentNode, resolveNodeUsesNodeRootedYBasis(nodeId));
        }
    }

    m_resolvedNodes.emplace(nodeId, out);
    return out;
}

std::optional<ResolvedTransform> TransformResolver::resolveModelNodeTransform(int nodeId) {
    if (auto it = m_resolvedModelNodes.find(nodeId); it != m_resolvedModelNodes.end()) {
        return it->second;
    }
    auto itNode = m_scene.nodeTransforms.find(nodeId);
    if (itNode == m_scene.nodeTransforms.end()) {
        return std::nullopt;
    }

    ResolvedTransform out{itNode->second.origin, itNode->second.scale, itNode->second.anglesDeg};
    const int parentId = itNode->second.parentId;
    if (parentId >= 0) {
        if (auto itObj = m_objIndexById.find(parentId); itObj != m_objIndexById.end()) {
            applyModelParentTransform(out, resolveObjectModelTransform(m_scene.objects[itObj->second]));
        } else if (auto itModel = m_modelIndexById.find(parentId); itModel != m_modelIndexById.end()) {
            applyModelParentTransform(out, resolveModelTransform(m_scene.models[itModel->second]));
        } else if (auto itLight = m_lightIndexById.find(parentId); itLight != m_lightIndexById.end()) {
            applyModelParentTransform(out, resolveLightTransform(m_scene.lights[itLight->second]));
        } else if (auto parentNode = resolveModelNodeTransform(parentId)) {
            applyModelParentTransform(out, *parentNode);
        }
    }

    m_resolvedModelNodes.emplace(nodeId, out);
    return out;
}

} // namespace SceneRuntime
