#include "LayerEvaluator.h"
#include "SceneParallaxPolicy.h"
#include "LayerEvaluatorProfile.h"
#include "LayerRenderStrategy.h"
#include "LayerTransformCache.h"
#include "TransformResolver.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include <glm/glm.hpp>

#include <unordered_map>

#include "SceneAngleUnits.h"
#include "ColorTransformUtils.h"
#include "SceneSpaceUtils.h"
#include "UserSettingAccessors.h"
#include "PuppetPipeline.h"
#include "SceneEnv.h"
#include "WallpaperEngine/Data/Model/DynamicValue.h"
#include "WallpaperEngine/Logging/Log.h"

namespace SceneRuntime {
namespace {

using WallpaperEngine::Data::Model::DynamicValue;
using WallpaperEngine::Data::Model::UserSettingUniquePtr;
using json = nlohmann::json;
namespace LEP = ::SceneRuntime::LayerEvaluatorProfile;

struct PropagationState {
    glm::vec2 parallaxDepth = glm::vec2(0.0f);
    bool hasParallaxDepth = false;
    bool disablePropagation = false;
};

struct ProjectedQuad {
    glm::vec2 textureSize = glm::vec2(0.0f);
    glm::vec3 p0 = glm::vec3(0.0f);
    glm::vec3 p1 = glm::vec3(0.0f);
    glm::vec3 p2 = glm::vec3(0.0f);
    glm::vec3 p3 = glm::vec3(0.0f);

    [[nodiscard]] bool valid() const {
        return textureSize.x > 0.0f && textureSize.y > 0.0f;
    }

    [[nodiscard]] glm::vec2 mapTexturePoint(const glm::vec2& point) const {
        if (!valid()) return glm::vec2(0.0f);
        const float u = point.x / textureSize.x;
        const float v = point.y / textureSize.y;
        const glm::vec3 mapped = p0 + ((p2 - p0) * u) + ((p1 - p0) * v);
        return glm::vec2(mapped.x, mapped.y);
    }
};

json toJson(const glm::vec2& value) {
    return json::array({value.x, value.y});
}

json toJson(const glm::vec3& value) {
    return json::array({value.x, value.y, value.z});
}

json toJson(const glm::vec4& value) {
    return json::array({value.x, value.y, value.z, value.w});
}

float missingParallaxDepthDefault() {
    static const float value = []() {
        const char* s = ::getenv("SCENE_MISSING_PARALLAX_DEPTH");
        if (s && *s) return std::strtof(s, nullptr);
        return 1.0f;
    }();
    return value;
}

// screenToCentered / centeredToScreen now come from SceneSpaceUtils.h (deduped;
// centeredToScreen was unused here). The free SceneRuntime:: versions resolve from the
// enclosing namespace.

struct RestoredAutosizePlacement {
    glm::vec2 logicalSize = glm::vec2(0.0f);
    glm::vec3 logicalOrigin = glm::vec3(0.0f);
    glm::vec2 visibleOffsetInLogical = glm::vec2(0.0f);
    bool yCropInParentScaledBasis = false;
};

RestoredAutosizePlacement computeRestoredAutosizePlacement(
    const glm::vec2& croppedSize,
    const glm::vec2& cropOffset,
    const glm::vec3& scale,
    const glm::vec3& resolvedOrigin,
    float frameHeight,
    bool originNeedsYFlip,
    bool childLayer)
{
    RestoredAutosizePlacement out;
    out.logicalSize = croppedSize + (2.0f * glm::abs(cropOffset));
    out.logicalOrigin = resolvedOrigin;
    out.logicalOrigin.x -= cropOffset.x * scale.x;

    // `cropoffset` is not read by the Windows image-object loader we checked
    // in IDA; it comes from the unpacked asset metadata and reconstructs the
    // artist's logical autosize canvas around the cropped texture.  Most child
    // layers convert the resolved Y-up origin into screen space before adding
    // the crop.  Some unpacked child layers with inherited non-unit Y scale
    // encode that Y crop in the parent's scaled local basis, so the crop must
    // be applied before the screen-space Y conversion.  This is a structural
    // condition only: no scene name, resource name, or object id participates.
    out.yCropInParentScaledBasis =
        originNeedsYFlip && childLayer && std::abs(scale.y - 1.0f) > 0.001f;
    if (out.yCropInParentScaledBasis) {
        out.logicalOrigin.y -= cropOffset.y * scale.y;
    } else {
        if (originNeedsYFlip) {
            out.logicalOrigin.y = frameHeight - out.logicalOrigin.y;
        }
        out.logicalOrigin.y += cropOffset.y * scale.y;
    }

    out.visibleOffsetInLogical.x = 0.5f * (out.logicalSize.x - croppedSize.x) + cropOffset.x;
    out.visibleOffsetInLogical.y = 0.5f * (out.logicalSize.y - croppedSize.y) - cropOffset.y;
    return out;
}

ResolvedTransform decompose2DTransform(const glm::mat3& transform) {
    ResolvedTransform out{};
    out.origin = glm::vec3(transform[2][0], transform[2][1], 0.0f);
    float scaleX = std::hypot(transform[0][0], transform[0][1]);
    float angleZ = std::atan2(transform[0][1], transform[0][0]);
    // Default-on, SCENE_DECOMPOSE_NEG_DET=0 opts out: preserve a negative
    // determinant as a negative X scale instead of folding the mirror into the angle.
    // R(θ)·S(+sx,+sy) always has det>0, so for mirrored transforms the
    // positive-scale output is off by a Y-flip from the true matrix
    // (486 eyelid 243: authored scale=(−1,1) under a rotated parent comes
    // out as angle≈π, which is a BOTH-axes mirror, and the mesh composite
    // lands on the wrong side of the face).  X-negation is faithful for
    // every det<0 matrix: R(θ)·S(sx,−sy) ≡ R(θ+π)·S(−sx,+sy).
    static const bool kPreserveNegDet = uncachedEnvFlag("SCENE_DECOMPOSE_NEG_DET", true);
    if (kPreserveNegDet) {
        const float det = transform[0][0] * transform[1][1] -
                          transform[0][1] * transform[1][0];
        if (det < 0.0f) {
            scaleX = -scaleX;
            angleZ = std::atan2(-transform[0][1], -transform[0][0]);
        }
    }
    out.scale = glm::vec3(scaleX,
                          std::hypot(transform[1][0], transform[1][1]),
                          1.0f);
    out.anglesDeg = glm::vec3(0.0f, 0.0f, angleZ);
    return out;
}

glm::mat3 compose2DTransform(const glm::vec3& origin, const glm::vec3& scale, const glm::vec3& anglesDeg) {
    const float rotation = sceneAngleRadians(anglesDeg.z);
    const float c = std::cos(rotation);
    const float s = std::sin(rotation);
    glm::mat3 mat(1.0f);
    mat[0][0] = scale.x * c;
    mat[0][1] = scale.x * s;
    mat[1][0] = -scale.y * s;
    mat[1][1] = scale.y * c;
    mat[2][0] = origin.x;
    mat[2][1] = origin.y;
    return mat;
}

glm::mat3 composeResolved(const ResolvedTransform& transform) {
    return compose2DTransform(transform.origin, transform.scale, transform.anglesDeg);
}

bool sameVec2(const glm::vec2& a, const glm::vec2& b) {
    return a.x == b.x && a.y == b.y;
}

bool sameVec3(const glm::vec3& a, const glm::vec3& b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

const void* nodeSourcePtr(const SceneGraphNode& node) {
    if (node.object) return node.object;
    if (node.nodeTransform) return node.nodeTransform;
    if (node.model) return node.model;
    if (node.light) return node.light;
    if (node.particle) return node.particle;
    return nullptr;
}

int layerKindCode(LayerKind kind) {
    return static_cast<int>(kind);
}

void applyMatrixParentTransform(ResolvedTransform& child, const ResolvedTransform& parent) {
    const float localZ = child.origin.z;
    const float localScaleZ = child.scale.z;
    const float localAngleX = child.anglesDeg.x;
    const float localAngleY = child.anglesDeg.y;
    const glm::mat3 resolved = composeResolved(parent) * composeResolved(child);
    child = decompose2DTransform(resolved);
    child.origin.z = parent.origin.z + (localZ * parent.scale.z);
    child.scale.z = parent.scale.z * localScaleZ;
    child.anglesDeg.x = parent.anglesDeg.x + localAngleX;
    child.anglesDeg.y = parent.anglesDeg.y + localAngleY;
    child.propagatedRootShiftScreen = parent.propagatedRootShiftScreen;
}

// rotationMatrixXYZDegrees now comes from ColorTransformUtils.h (deduped).

glm::vec3 readVec3(const UserSettingUniquePtr& setting, const glm::vec3& fallback) {
    if (!setting || !setting->value) return fallback;

    switch (setting->value->getType()) {
        case DynamicValue::Vec3:
            return setting->value->getVec3();
        case DynamicValue::Vec4:
            return glm::vec3(setting->value->getVec4());
        case DynamicValue::IVec3:
            return glm::vec3(setting->value->getIVec3());
        case DynamicValue::IVec4:
            return glm::vec3(setting->value->getIVec4());
        case DynamicValue::Float: {
            const float value = setting->value->getFloat();
            return glm::vec3(value, value, value);
        }
        case DynamicValue::Int: {
            const float value = static_cast<float>(setting->value->getInt());
            return glm::vec3(value, value, value);
        }
        default:
            return fallback;
    }
}

glm::vec4 readVec4(const UserSettingUniquePtr& setting, const glm::vec4& fallback) {
    if (!setting || !setting->value) return fallback;

    switch (setting->value->getType()) {
        case DynamicValue::Vec4:
            return setting->value->getVec4();
        case DynamicValue::Vec3:
            return glm::vec4(setting->value->getVec3(), fallback.w);
        case DynamicValue::IVec4:
            return glm::vec4(setting->value->getIVec4());
        case DynamicValue::IVec3:
            return glm::vec4(setting->value->getIVec3(), fallback.w);
        default:
            return fallback;
    }
}

// readFloat deduped → floatOrDefault in UserSettingAccessors.h (included above).

bool readBool(const UserSettingUniquePtr& setting, bool fallback) {
    if (!setting || !setting->value) return fallback;
    return setting->value->getBool();
}

glm::vec3 readLocalOrigin(const SceneGraphNode& node) {
    if (node.object) return readVec3(node.object->origin, glm::vec3(0.0f));
    if (node.light) return readVec3(node.light->origin, glm::vec3(0.0f));
    if (node.particle) return readVec3(node.particle->origin, glm::vec3(0.0f));
    if (node.nodeTransform) return node.nodeTransform->origin;
    if (node.model) return readVec3(node.model->origin, glm::vec3(0.0f));
    return glm::vec3(0.0f);
}

glm::vec3 readLocalScale(const SceneGraphNode& node) {
    if (node.object) return readVec3(node.object->scale, glm::vec3(1.0f));
    if (node.light) return readVec3(node.light->scale, glm::vec3(1.0f));
    if (node.particle) return readVec3(node.particle->scale, glm::vec3(1.0f));
    if (node.nodeTransform) return node.nodeTransform->scale;
    if (node.model) return readVec3(node.model->scale, glm::vec3(1.0f));
    return glm::vec3(1.0f);
}

glm::vec3 readLocalAngles(const SceneGraphNode& node) {
    if (node.object) return readVec3(node.object->angles, glm::vec3(0.0f));
    if (node.light) return readVec3(node.light->angles, glm::vec3(0.0f));
    if (node.particle) return readVec3(node.particle->angles, glm::vec3(0.0f));
    if (node.nodeTransform) return node.nodeTransform->anglesDeg;
    if (node.model) return readVec3(node.model->angles, glm::vec3(0.0f));
    return glm::vec3(0.0f);
}

bool readLocalVisible(const SceneGraphNode& node) {
    if (node.object) return readBool(node.object->visible, true);
    if (node.light) return readBool(node.light->visible, true);
    if (node.particle) return readBool(node.particle->visible, true);
    if (node.nodeTransform) return readBool(node.nodeTransform->visible, true);
    if (node.model) return readBool(node.model->visible, true);
    return true;
}

float readLocalAlpha(const SceneGraphNode& node) {
    if (node.object) return floatOrDefault(node.object->alpha, 1.0f);
    if (node.model) return floatOrDefault(node.model->alpha, 1.0f);
    if (node.particle) return node.particle->instanceAlpha;
    return 1.0f;
}

glm::vec4 readLocalColor(const SceneGraphNode& node) {
    if (node.object) return readVec4(node.object->color, glm::vec4(1.0f));
    if (node.model) return readVec4(node.model->color, glm::vec4(1.0f));
    if (node.light) return glm::vec4(readVec3(node.light->color, glm::vec3(1.0f)), 1.0f);
    if (node.particle) return glm::vec4(node.particle->instanceColorN, 1.0f);
    return glm::vec4(1.0f);
}

PropagationState readPropagationState(const SceneGraphNode& node) {
    if (node.object) {
        return PropagationState{
            .parallaxDepth = node.object->parallaxDepth,
            .hasParallaxDepth = node.object->hasParallaxDepth,
            .disablePropagation = node.object->disablePropagation,
        };
    }

    if (node.nodeTransform) {
        return PropagationState{
            .parallaxDepth = node.nodeTransform->parallaxDepth,
            .hasParallaxDepth = node.nodeTransform->hasParallaxDepth,
            .disablePropagation = node.nodeTransform->disablePropagation,
        };
    }

    if (node.particle) {
        return PropagationState{
            .parallaxDepth = node.particle->parallaxDepth,
            .hasParallaxDepth = node.particle->hasParallaxDepth,
            .disablePropagation = node.particle->disablePropagation,
        };
    }

    return {};
}

EvaluatedLocalValues buildLocalValues(const SceneGraphNode& node) {
    return EvaluatedLocalValues{
        .origin = readLocalOrigin(node),
        .scale = readLocalScale(node),
        .anglesDeg = readLocalAngles(node),
        .visible = readLocalVisible(node),
        .alpha = readLocalAlpha(node),
        .color = readLocalColor(node),
    };
}

ResolvedTransform buildLocalTransform(const SceneGraphNode& node) {
    return ResolvedTransform{
        .origin = readLocalOrigin(node),
        .scale = readLocalScale(node),
        .anglesDeg = readLocalAngles(node),
    };
}

json nodeSourceJson(const SceneGraphNode& node) {
    json source;
    source["hasNodeTransform"] = node.nodeTransform != nullptr;
    source["hasObjectPayload"] = node.object != nullptr;
    source["hasModelPayload"] = node.model != nullptr;
    source["hasLightPayload"] = node.light != nullptr;
    source["hasParticlePayload"] = node.particle != nullptr;
    return source;
}

class EvaluationState {
  public:
        explicit EvaluationState(const SceneGraph& graph, const ::SceneRuntime::SceneRuntime* runtime = nullptr)
                : m_graph(graph)
                , m_runtime(runtime)
                , m_orthoSize(runtime ? runtime->orthoSize : glm::vec2(1.0f))
                , m_orthoSafe(std::max(m_orthoSize.x, 1.0f), std::max(m_orthoSize.y, 1.0f)) {
        m_visibility.reserve(graph.nodes.size());
        m_attachmentSpace.reserve(graph.nodes.size());
        m_puppetComposeScheduling.reserve(graph.nodes.size());
        m_nodeRootedBasis.reserve(graph.nodes.size());
        m_inheritedParallax.reserve(graph.nodes.size());
        m_effectiveParallax.reserve(graph.nodes.size());
        m_worldTransforms.reserve(graph.nodes.size());
        m_propagatedRootShifts.reserve(graph.nodes.size());
    }

    EvaluatedScene evaluate() {
        LEP::Scope sp(LEP::Phase::Evaluation);
        LEP::recordEvaluation(m_graph.nodes.size());

        EvaluatedScene evaluated;
        evaluated.nodes.reserve(m_graph.nodes.size());
        evaluated.indexById.reserve(m_graph.nodes.size());

        for (const auto& node : m_graph.nodes) {
            LEP::recordNodeKind(node.kind);
            EvaluatedLayerNode evaluatedNode;
            evaluatedNode.id = node.id;
            evaluatedNode.parentId = node.parentId;
            evaluatedNode.sceneIndex = node.sceneIndex;
            evaluatedNode.kind = node.kind;
            evaluatedNode.name = node.name;
            evaluatedNode.children = node.children;

            {
                LEP::Scope localSp(LEP::Phase::NodeLocal);
                evaluatedNode.local = buildLocalValues(node);
            }
            {
                LEP::Scope flagsSp(LEP::Phase::NodeFlags);
                evaluatedNode.flags.visible = resolveVisible(node.id);
                evaluatedNode.flags.usesAttachmentSpace = resolveUsesAttachmentSpace(node.id);
                evaluatedNode.flags.usesNodeRootedYBasis = resolveUsesNodeRootedYBasis(node.id);
                evaluatedNode.inherited.parallaxDepth = resolveEffectiveParallaxDepth(node.id);
            }
            if (!evaluatedNode.flags.usesAttachmentSpace || m_runtime != nullptr) {
                LEP::Scope transformSp(LEP::Phase::NodeTransform);
                if (node.kind == LayerKind::Model) {
                    // Direct 3D models use TransformResolver's model-space path.
                    // The layer evaluator's 2D screen transform would Y-flip them
                    // like image layers and produce misleading diagnostics.
                } else if (m_runtime != nullptr && node.kind == LayerKind::Particle) {
                    evaluatedNode.transform.propagatedRootShiftScreen =
                        resolvePropagatedRootShiftScreen(node.id);
                } else {
                    const ResolvedTransform worldTransform = resolveWorldTransform(node.id);
                    evaluatedNode.transform.authoritative = true;
                    evaluatedNode.transform.attachmentResolved = evaluatedNode.flags.usesAttachmentSpace;
                    evaluatedNode.transform.worldOrigin = worldTransform.origin;
                    evaluatedNode.transform.worldScale = worldTransform.scale;
                    evaluatedNode.transform.worldAnglesDeg = worldTransform.anglesDeg;
                    const bool needsStoredWorldMatrixYUp =
                        node.kind == LayerKind::Image &&
                        node.object != nullptr &&
                        evaluatedNode.flags.usesAttachmentSpace;
                    if (m_runtime != nullptr && needsStoredWorldMatrixYUp) {
                        evaluatedNode.transform.hasWorldMatrixYUp = true;
                        evaluatedNode.transform.worldMatrixYUp = resolveWorldMatrixYUp(node.id);
                    }
                    evaluatedNode.transform.propagatedRootShiftScreen =
                        worldTransform.propagatedRootShiftScreen;
                }
            }

            if (node.kind == LayerKind::Image && node.object) {
                {
                    LEP::Scope geometrySp(LEP::Phase::ImageGeometry);
                    evaluatedNode.geometry = evaluateImageGeometry(node, evaluatedNode);
                    LEP::recordImageGeometry(*node.object, evaluatedNode.geometry);
                }
                {
                    LEP::Scope strategySp(LEP::Phase::RenderStrategy);
                    evaluatedNode.strategy = evaluateRenderStrategy(*node.object, evaluatedNode.geometry);
                }
            }

            if (LEP::enabled()) {
                LEP::recordStaticCandidate(
                    LEP::analyzeStaticCandidate(node, evaluatedNode, m_runtime));
            }

            evaluated.indexById.emplace(evaluatedNode.id, evaluated.nodes.size());
            evaluated.nodes.push_back(std::move(evaluatedNode));
        }

        return evaluated;
    }

  private:
    [[nodiscard]] const SceneGraphNode* findNode(int id) const {
        return m_graph.findNode(id);
    }

    [[nodiscard]] const SceneGraphNode* findRootNode(int id) const {
        const SceneGraphNode* node = findNode(id);
        while (node && node->parentId >= 0) {
            const SceneGraphNode* parent = findNode(node->parentId);
            if (!parent) break;
            node = parent;
        }
        return node;
    }

    [[nodiscard]] bool rootOriginNeedsYFlip(const SceneObject* object) const {
        if (!m_runtime) return false;

        bool needsYFlip = (m_runtime->sceneVersion >= 4) || m_runtime->sceneAuthoredYUp;
        const bool legacyRoot = object && object->parentId < 0 && m_runtime->sceneVersion < 4;
        const bool hasCropOffset = object &&
            (std::abs(object->cropOffset.x) > 1.0f || std::abs(object->cropOffset.y) > 1.0f);
        // Legacy text layers still use the shared layer transform path in the
        // Windows renderer, but v1/v3 root text coordinates are authored in
        // the same Y-up scene basis as newer roots.  The legacy scene-wide
        // heuristic only detects off-canvas roots, so in-canvas text such as
        // girl_with_headphone's clock needs this narrow conversion.
        if (!needsYFlip &&
            legacyRoot &&
            object->textLayer) {
            needsYFlip = true;
        }
        // Root autosize layers with cropOffset already go through
        // restoreAutosizeCanvas, which converts the legacy Y-up authoring basis
        // into screen space.  Matching root autosize overlays without
        // cropOffset (for example bluesky's blade layers) must use the same
        // root conversion, otherwise they mirror away from their cropped base
        // layers and waterline.
        if (!needsYFlip &&
            legacyRoot &&
            m_runtime->sceneVersion == 1 &&
            object->autosize &&
            !object->fullscreen &&
            !hasCropOffset) {
            needsYFlip = true;
        }

        if (const char* env = ::getenv("SCENE_FORCE_YUP_ROOTS")) {
            if (env[0] == '1' && env[1] == '\0') needsYFlip = true;
            else if (env[0] == '0' && env[1] == '\0') needsYFlip = false;
        }
        return needsYFlip;
    }

    [[nodiscard]] bool childTextOriginNeedsInheritedRootYFlip(const SceneObject& object) const {
        if (!object.textLayer || object.parentId < 0) return false;

        // Only inherit a root-object legacy conversion.  Pure node-rooted
        // component trees already convert the root transform once in
        // resolveWorldTransform; applying an extra text-only mirror splits text
        // from sibling masks/backgrounds in the same component.
        const SceneGraphNode* rootNode = findRootNode(object.id);
        return rootNode && rootNode->object && rootOriginNeedsYFlip(rootNode->object);
    }

    bool resolveVisible(int id) {
        if (const auto it = m_visibility.find(id); it != m_visibility.end()) {
            LEP::recordCache(LEP::Cache::Visibility, true);
            return it->second;
        }
        LEP::recordCache(LEP::Cache::Visibility, false);
        LEP::Scope sp(LEP::Phase::ResolveVisible);

        const SceneGraphNode* node = findNode(id);
        if (!node) return true;

        bool visible = readLocalVisible(*node);
        if (visible && node->parentId >= 0) {
            visible = resolveVisible(node->parentId);
        }

        m_visibility.emplace(id, visible);
        return visible;
    }

    bool resolveUsesAttachmentSpace(int id) {
        if (const auto it = m_attachmentSpace.find(id); it != m_attachmentSpace.end()) {
            LEP::recordCache(LEP::Cache::AttachmentSpace, true);
            return it->second;
        }
        LEP::recordCache(LEP::Cache::AttachmentSpace, false);
        LEP::Scope sp(LEP::Phase::ResolveAttachmentSpace);

        const SceneGraphNode* node = findNode(id);
        if (!node) return false;

        bool usesAttachmentSpace = !node->attachment.empty();
        if (!usesAttachmentSpace && node->parentId >= 0) {
            usesAttachmentSpace = resolveUsesAttachmentSpace(node->parentId);
        }

        m_attachmentSpace.emplace(id, usesAttachmentSpace);
        return usesAttachmentSpace;
    }

    PuppetComposeSchedulingDecision resolvePuppetComposeScheduling(int ownerIndex) {
        if (const auto it = m_puppetComposeScheduling.find(ownerIndex);
            it != m_puppetComposeScheduling.end()) {
            return it->second;
        }

        PuppetComposeSchedulingDecision decision;
        if (m_runtime != nullptr &&
            ownerIndex >= 0 &&
            ownerIndex < static_cast<int>(m_runtime->objects.size())) {
            const SceneObject& owner = m_runtime->objects[ownerIndex];
            if (const SceneRuntime::ComposeGroup* group =
                    composeGroupForOwner(*m_runtime, owner.id)) {
                const bool hasAttachmentEffectPuppetChild =
                    composeGroupHasAttachmentEffectPuppetChild(
                        *m_runtime,
                        *group,
                        nullptr,
                        [&](int childId) { return resolveUsesAttachmentSpace(childId); });
                decision = buildPuppetComposeSchedulingDecision({
                    .ownerIsPassthrough = owner.passthrough,
                    .ownerHasPasses =
                        !owner.materialPasses.empty() || !owner.effectPasses.empty(),
                    .ownerUsesAttachmentSpace = resolveUsesAttachmentSpace(owner.id),
                    .hasAttachmentEffectPuppetChild = hasAttachmentEffectPuppetChild,
                });
            }
        }
        m_puppetComposeScheduling.emplace(ownerIndex, decision);
        return decision;
    }

    bool resolveParentUsesAttachmentSpace(int parentId) {
        if (parentId < 0) return false;
        return resolveUsesAttachmentSpace(parentId);
    }

    bool resolveNodeUsesNodeRootedYBasis(int id) {
        if (const auto it = m_nodeRootedBasis.find(id); it != m_nodeRootedBasis.end()) {
            LEP::recordCache(LEP::Cache::NodeRootedBasis, true);
            return it->second;
        }
        LEP::recordCache(LEP::Cache::NodeRootedBasis, false);
        LEP::Scope sp(LEP::Phase::ResolveNodeRootedBasis);

        const SceneGraphNode* node = findNode(id);
        if (!node || node->kind != LayerKind::Node) {
            m_nodeRootedBasis.emplace(id, false);
            return false;
        }

        // Only pure node-rooted subtrees keep the authored Y-up local basis.
        // If a node's parent is a render object (image) rather than another
        // node, the accumulated world origin stays in the parent's Y-up
        // convention, and the renderer's cropOffset path handles the Y-flip.
        bool usesNodeRootedBasis = false;
        if (node->parentId < 0) {
            usesNodeRootedBasis = true;
        } else if (const SceneGraphNode* parent = findNode(node->parentId); parent && parent->kind == LayerKind::Node) {
            usesNodeRootedBasis = resolveNodeUsesNodeRootedYBasis(parent->id);
        }

        m_nodeRootedBasis.emplace(id, usesNodeRootedBasis);
        return usesNodeRootedBasis;
    }

    bool resolveUsesNodeRootedYBasis(int id) {
        if (const auto it = m_nodeRootedBasis.find(id); it != m_nodeRootedBasis.end()) {
            LEP::recordCache(LEP::Cache::NodeRootedBasis, true);
            return it->second;
        }
        LEP::recordCache(LEP::Cache::NodeRootedBasis, false);
        LEP::Scope sp(LEP::Phase::ResolveNodeRootedBasis);

        const SceneGraphNode* node = findNode(id);
        if (!node) {
            m_nodeRootedBasis.emplace(id, false);
            return false;
        }
        bool usesNodeRootedBasis = false;
        if (node->kind == LayerKind::Node) {
            usesNodeRootedBasis = resolveNodeUsesNodeRootedYBasis(id);
        } else if (node->parentId >= 0) {
            usesNodeRootedBasis = resolveUsesNodeRootedYBasis(node->parentId);
        }
        m_nodeRootedBasis.emplace(id, usesNodeRootedBasis);
        return usesNodeRootedBasis;
    }

    glm::vec2 resolveInheritedParallaxDepth(int parentId) {
        if (parentId < 0) return glm::vec2(0.0f);
        if (const auto it = m_inheritedParallax.find(parentId); it != m_inheritedParallax.end()) {
            LEP::recordCache(LEP::Cache::InheritedParallax, true);
            return it->second;
        }
        LEP::recordCache(LEP::Cache::InheritedParallax, false);
        LEP::Scope sp(LEP::Phase::ResolveParallax);

        glm::vec2 inherited(0.0f);
        if (const SceneGraphNode* parent = findNode(parentId)) {
            const PropagationState state = readPropagationState(*parent);
            if (!state.disablePropagation) {
                if (state.hasParallaxDepth) {
                    inherited = state.parallaxDepth;
                } else if (parent->parentId >= 0) {
                    inherited = resolveInheritedParallaxDepth(parent->parentId);
                } else {
                    inherited = resolveMissingRootParallaxDepth(*parent);
                }
            }
        }

        m_inheritedParallax.emplace(parentId, inherited);
        return inherited;
    }

    glm::vec2 resolveEffectiveParallaxDepth(int id) {
        if (const auto it = m_effectiveParallax.find(id); it != m_effectiveParallax.end()) {
            LEP::recordCache(LEP::Cache::EffectiveParallax, true);
            return it->second;
        }
        LEP::recordCache(LEP::Cache::EffectiveParallax, false);
        LEP::Scope sp(LEP::Phase::ResolveParallax);

        const SceneGraphNode* node = findNode(id);
        if (!node) return glm::vec2(0.0f);

        const PropagationState state = readPropagationState(*node);
        glm::vec2 effective = state.hasParallaxDepth ? state.parallaxDepth : resolveInheritedParallaxDepth(node->parentId);
        if (!state.hasParallaxDepth && node->parentId < 0) {
            effective = resolveMissingRootParallaxDepth(*node);
        }
        m_effectiveParallax.emplace(id, effective);
        return effective;
    }

    glm::vec2 resolveMissingRootParallaxDepth(const SceneGraphNode& node) const {
        if (node.parentId >= 0 || !m_runtime || !m_runtime->parallax.enabled ||
            !m_runtime->parallax.staticAutoEligible) {
            return glm::vec2(0.0f);
        }
        const PropagationState state = readPropagationState(node);
        if (state.hasParallaxDepth || state.disablePropagation) return glm::vec2(0.0f);

        // Windows' render object stores a concrete parallax-depth field.
        // Layers without an authored parallaxDepth still participate in
        // camera-parallax scenes with the editor default depth; treating
        // "missing" as literal zero makes mixed explicit/default-depth
        // layer groups split apart.
        const float fallbackDepth = missingParallaxDepthDefault();
        return glm::vec2(fallbackDepth, fallbackDepth);
    }

    glm::vec2 resolvePropagatedRootShiftScreen(int id) {
        if (const auto it = m_propagatedRootShifts.find(id); it != m_propagatedRootShifts.end()) {
            return it->second;
        }

        const SceneGraphNode* node = findNode(id);
        if (!node) return glm::vec2(0.0f);

        glm::vec2 shift(0.0f);
        if (node->parentId >= 0) {
            shift = resolvePropagatedRootShiftScreen(node->parentId);
        } else {
            shift = computeRootParallaxShiftScreen(*node);
        }

        m_propagatedRootShifts.emplace(id, shift);
        return shift;
    }

    [[nodiscard]] bool baseTransformCacheMatches(
        const LayerBaseTransformCacheEntry& entry,
        const SceneGraphNode& node,
        const ResolvedTransform& local,
        const ResolvedTransform* parentTransform,
        bool usesNodeRootedYBasis,
        bool parentUsesAttachmentSpace,
        bool rootYFlip,
        bool canvasScriptNodeRoot) const {
        if (!entry.valid) return false;
        if (entry.kind != layerKindCode(node.kind) ||
            entry.parentId != node.parentId ||
            entry.sourcePtr != nodeSourcePtr(node) ||
            entry.usesNodeRootedYBasis != usesNodeRootedYBasis ||
            entry.parentUsesAttachmentSpace != parentUsesAttachmentSpace ||
            entry.rootYFlip != rootYFlip ||
            entry.canvasScriptNodeRoot != canvasScriptNodeRoot ||
            !sameVec2(entry.orthoSafe, m_orthoSafe) ||
            !sameVec3(entry.localOrigin, local.origin) ||
            !sameVec3(entry.localScale, local.scale) ||
            !sameVec3(entry.localAnglesDeg, local.anglesDeg)) {
            return false;
        }
        if (parentTransform == nullptr) return true;
        return sameVec3(entry.parentOrigin, parentTransform->origin) &&
               sameVec3(entry.parentScale, parentTransform->scale) &&
               sameVec3(entry.parentAnglesDeg, parentTransform->anglesDeg);
    }

    void storeBaseTransformCacheEntry(
        LayerBaseTransformCacheEntry& entry,
        const SceneGraphNode& node,
        const ResolvedTransform& local,
        const ResolvedTransform* parentTransform,
        const ResolvedTransform& world,
        bool usesNodeRootedYBasis,
        bool parentUsesAttachmentSpace,
        bool rootYFlip,
        bool canvasScriptNodeRoot) const {
        entry.valid = true;
        entry.kind = layerKindCode(node.kind);
        entry.parentId = node.parentId;
        entry.sourcePtr = nodeSourcePtr(node);
        entry.usesNodeRootedYBasis = usesNodeRootedYBasis;
        entry.parentUsesAttachmentSpace = parentUsesAttachmentSpace;
        entry.rootYFlip = rootYFlip;
        entry.canvasScriptNodeRoot = canvasScriptNodeRoot;
        entry.orthoSafe = m_orthoSafe;
        entry.localOrigin = local.origin;
        entry.localScale = local.scale;
        entry.localAnglesDeg = local.anglesDeg;
        entry.parentOrigin = parentTransform ? parentTransform->origin : glm::vec3(0.0f);
        entry.parentScale = parentTransform ? parentTransform->scale : glm::vec3(1.0f);
        entry.parentAnglesDeg = parentTransform ? parentTransform->anglesDeg : glm::vec3(0.0f);
        entry.worldOrigin = world.origin;
        entry.worldScale = world.scale;
        entry.worldAnglesDeg = world.anglesDeg;
    }

    [[nodiscard]] ResolvedTransform cachedBaseTransformWithShift(
        const LayerBaseTransformCacheEntry& entry,
        const glm::vec2& propagatedShift) const {
        return ResolvedTransform{
            .origin = entry.worldOrigin,
            .scale = entry.worldScale,
            .anglesDeg = entry.worldAnglesDeg,
            .propagatedRootShiftScreen = propagatedShift,
        };
    }

    ResolvedTransform resolveWorldTransform(int id) {
        if (const auto it = m_worldTransforms.find(id); it != m_worldTransforms.end()) {
            LEP::recordCache(LEP::Cache::WorldTransform, true);
            return it->second;
        }
        LEP::recordCache(LEP::Cache::WorldTransform, false);
        LEP::Scope sp(LEP::Phase::ResolveWorldTransform);

        const SceneGraphNode* node = findNode(id);
        if (!node) return {};

        const ResolvedTransform local = buildLocalTransform(*node);
        ResolvedTransform world = local;
        if (node->parentId >= 0) {
            if (auto attachmentTransform = tryResolveAttachmentWorldTransform(node->parentId, node->attachment)) {
                LEP::recordCache(LEP::Cache::BaseWorldTransform, false);
                // tryResolveAttachmentWorldTransform builds a mat3 with
                // sceneOrigin in CENTERED Y-up scene coords (origin at
                // scene center, +Y = above center).  After compose+decompose,
                // world.origin is in centered Y-up.
                //
                // Keep world.origin in scene-bottom-left Y-up, matching root
                // JSON authoring, by adding orthoCenter. Consumers then apply
                // the same screen-space conversion for attachment-resolved
                // and ordinary child origins.
                const glm::mat3 resolved = (*attachmentTransform) * composeResolved(world);
                world = decompose2DTransform(resolved);
                world.origin.x += m_orthoSize.x * 0.5f;
                world.origin.y += m_orthoSize.y * 0.5f;
                world.propagatedRootShiftScreen = resolvePropagatedRootShift(*node);
            } else if (const SceneGraphNode* parent = findNode(node->parentId)) {
                const ResolvedTransform parentTransform = resolveWorldTransform(parent->id);
                const bool parentUsesAttachmentSpace = resolveUsesAttachmentSpace(parent->id);
                const bool usesNodeRootedYBasis = resolveUsesNodeRootedYBasis(id);
                if (m_runtime != nullptr) {
                    auto& entry = m_runtime->layerBaseTransformCache[node->id];
                    if (baseTransformCacheMatches(entry, *node, local, &parentTransform,
                                                  usesNodeRootedYBasis, parentUsesAttachmentSpace,
                                                  false, false)) {
                        LEP::recordCache(LEP::Cache::BaseWorldTransform, true);
                        world = cachedBaseTransformWithShift(entry,
                                                             parentTransform.propagatedRootShiftScreen);
                        m_worldTransforms.emplace(id, world);
                        return world;
                    }
                    LEP::recordCache(LEP::Cache::BaseWorldTransform, false);
                }
                if (parentUsesAttachmentSpace) {
                    // Attachment descendants are already in one affine matrix
                    // stack.  Keep composing matrices so a direct attachment
                    // child and an equivalent child under an attachment node
                    // produce the same center path when the attachment rotates.
                    applyMatrixParentTransform(world, parentTransform);
                } else {
                    applyParentTransform(world, parentTransform, usesNodeRootedYBasis);
                }
                if (m_runtime != nullptr) {
                    storeBaseTransformCacheEntry(m_runtime->layerBaseTransformCache[node->id],
                                                 *node, local, &parentTransform, world,
                                                 usesNodeRootedYBasis, parentUsesAttachmentSpace,
                                                 false, false);
                }
                // Parent application already inherits propagatedRootShiftScreen.
            }
        } else {
            // v4+ root layer origins are authored in WE's Y-up scene basis.
            // Root image objects are converted later in evaluateImageGeometry,
            // but pure transform nodes have no image geometry of their own;
            // their children inherit the root transform directly.  Convert the
            // pure node root here so child image/particle layers receive the
            // same screen-space root basis as a root image layer.
            // Canvas-position layout scripts (slider * engine.canvasSize) emit
            // Y-up scene coordinates in every WE version, so a node root driven
            // by one must flip even when the legacy off-canvas heuristic did not
            // mark the scene Y-up (486's 闹钟 clock anchor, scene v3).
            const bool canvasScriptNodeRoot =
                node->nodeTransform && node->nodeTransform->canvasPositionScriptOrigin;
            const bool rootYFlip =
                node->kind == LayerKind::Node &&
                (rootOriginNeedsYFlip(node->object) || canvasScriptNodeRoot);
            const glm::vec2 propagatedShift = computeRootParallaxShiftScreen(*node);
            if (m_runtime != nullptr) {
                auto& entry = m_runtime->layerBaseTransformCache[node->id];
                if (baseTransformCacheMatches(entry, *node, local, nullptr,
                                              false, false,
                                              rootYFlip, canvasScriptNodeRoot)) {
                    LEP::recordCache(LEP::Cache::BaseWorldTransform, true);
                    world = cachedBaseTransformWithShift(entry, propagatedShift);
                    m_worldTransforms.emplace(id, world);
                    return world;
                }
                LEP::recordCache(LEP::Cache::BaseWorldTransform, false);
            }
            if (rootYFlip) {
                world.origin.y = m_orthoSafe.y - world.origin.y;
            }
            // Root: compute the per-root parallax shift (static + mouse) once
            // and store on the ResolvedTransform.  applyParentTransform
            // propagates this down the chain so consumer sites read it directly
            // without per-object walk-to-root.  See option_c_refactor_plan.md
            // Phases 1 & 2.
            world.propagatedRootShiftScreen = propagatedShift;
            if (m_runtime != nullptr) {
                storeBaseTransformCacheEntry(m_runtime->layerBaseTransformCache[node->id],
                                             *node, local, nullptr, world,
                                             false, false,
                                             rootYFlip, canvasScriptNodeRoot);
            }
        }

        m_worldTransforms.emplace(id, world);
        return world;
    }

    // Lossless Y-up world matrix — a faithful mirror of WE's transform getter
    // sub_14015F440 (decoded from the official binary, 2026-06-11):
    //   M_local = T(origin)·R(angles)·S(scale)   (a single TRS, no shear)
    //   M_world = M_parent · M_local             (full 3x3 matmul, recursive)
    // No decompose anywhere — shear from a non-uniform-scale parent times a
    // rotated child (486's Eyes node 0.977/1.02 under live head rotation) is
    // preserved exactly, unlike resolveWorldTransform which decomposes at every
    // step (LayerEvaluator:655 / applyMatrixParentTransform / applyParentTransform
    // accumulate scale/angle component-wise and drop the shear).  No root Y-flip
    // either: WE keeps the world Y-up and flips once at projection, so the
    // caller flips the final translation once (orthoY − y).  Attachment (puppet
    // bone) children are unified to the same bottom-left Y-up basis by adding
    // orthoCenter, matching resolveWorldTransform's attachment branch.  Used by
    // the compose-child placement so the historical screen/Y-up convention
    // mismatch (attachment centered+orthoCenter vs ordinary child root-flip)
    // can't corrupt the owner-relative geometry or invert the animated origin.
    glm::mat3 resolveWorldMatrixYUp(int id) {
        if (const auto it = m_worldMatricesYUp.find(id); it != m_worldMatricesYUp.end()) {
            LEP::recordCache(LEP::Cache::WorldMatrixYUp, true);
            return it->second;
        }
        LEP::recordCache(LEP::Cache::WorldMatrixYUp, false);
        LEP::Scope sp(LEP::Phase::ResolveWorldMatrixYUp);
        const SceneGraphNode* node = findNode(id);
        if (!node) return glm::mat3(1.0f);
        glm::mat3 world = composeResolved(buildLocalTransform(*node));
        if (node->parentId >= 0) {
            if (auto attachmentTransform =
                    tryResolveAttachmentWorldTransform(node->parentId, node->attachment)) {
                world = (*attachmentTransform) * world;
                world[2][0] += m_orthoSize.x * 0.5f;
                world[2][1] += m_orthoSize.y * 0.5f;
            } else if (const SceneGraphNode* parent = findNode(node->parentId)) {
                world = resolveWorldMatrixYUp(parent->id) * world;
            }
        }
        m_worldMatricesYUp.emplace(id, world);
        return world;
    }

    // For the attachment branch above: walk parentId chain to find the actual
    // root and return its shift.  Used because the attachment path
    // reconstructs a fresh ResolvedTransform from a mat3, losing the field.
    glm::vec2 resolvePropagatedRootShift(const SceneGraphNode& node) {
        const SceneGraphNode* root = &node;
        while (root && root->parentId >= 0) {
            const SceneGraphNode* parent = findNode(root->parentId);
            if (!parent) break;
            root = parent;
        }
        if (!root) return glm::vec2(0.0f);
        // Recurse via resolveWorldTransform to reuse caching.
        const ResolvedTransform rootTransform = resolveWorldTransform(root->id);
        return rootTransform.propagatedRootShiftScreen;
    }

    // Compute the per-root parallax shift in screen-Y-down coords, combining
    // both static (per-root distance from scene-center, IDA-confirmed in
    // sub_140163260) and mouse (per-frame disp scaled by depth).  Returns
    // (0,0) when scene parallax disabled, root has zero depth, or root is
    // fullscreen. autosize is a geometry-fit flag and deliberately does not
    // gate parallax. Mouse component fires whenever scene parallax is enabled;
    // static component auto-engages for scenes that carry parallaxDepth, with
    // SCENE_PARALLAX_STATIC_ORIGIN / SCENE_AUTO_PARALLAX_STATIC as overrides.
    //
    // Mouse signs: original SceneRendererImageObject formula is in CENTERED
    // (Y-up) coords:  Δ_centered = -disp · ortho · amount · depth.  Converting
    // to screen-Y-down (where this channel lives) flips Y sign:
    //   shift_screen.x = -disp.x · ortho.x · amount · depth.x      (X same)
    //   shift_screen.y = +disp.y · ortho.y · amount · depth.y      (Y flipped)
    //
    // See option_c_refactor_plan.md Phases 1 & 2.
    glm::vec2 computeRootParallaxShiftScreen(const SceneGraphNode& node) {
        if (!m_runtime || !m_runtime->parallax.enabled) return glm::vec2(0.0f);
        if (node.object &&
            !imageRootAcceptsCameraParallax(node.object->fullscreen,
                                            node.object->autosize)) {
            return glm::vec2(0.0f);
        }

        const glm::vec2 effDepth = resolveEffectiveParallaxDepth(node.id);
        if (effDepth.x == 0.0f && effDepth.y == 0.0f) return glm::vec2(0.0f);

        const glm::vec2 frameOrthoSafe = m_orthoSafe;
        if (frameOrthoSafe.x <= 0.0f || frameOrthoSafe.y <= 0.0f) return glm::vec2(0.0f);

        const float amount = m_runtime->parallax.amount;
        glm::vec2 shift(0.0f);

        // Mouse parallax (always on when scene.parallax.enabled).  Replaces
        // the per-object block previously in SceneRendererImageObject.mm.
        const glm::vec2 disp = m_runtime->parallaxDisplacement;
        shift.x += -disp.x * frameOrthoSafe.x * amount * effDepth.x;
        shift.y += +disp.y * frameOrthoSafe.y * amount * effDepth.y;

        // Static parallax.  WE applies a top-ancestor offset based on how far
        // that root layer's origin sits from the scene center (IDA
        // sub_140163260), then scales it by camera parallax amount and the
        // root layer's parallaxDepth. The top ancestor may be a pure node,
        // not only an image object.
        // Keep an env kill-switch for regressions, but enable the auto path
        // by default whenever the loaded scene actually uses camera parallax.
        static const int sParallaxStaticEnv = []() {
            const char* v = ::getenv("SCENE_PARALLAX_STATIC_ORIGIN");
            if (!v || !v[0]) return -1;
            return (v[0] != '0') ? 1 : 0;
        }();
        static const int sParallaxAutoEnv = []() {
            const char* v = ::getenv("SCENE_AUTO_PARALLAX_STATIC");
            if (!v || !v[0]) return 1;
            return (v[0] != '0') ? 1 : 0;
        }();
        const bool autoEngage = (sParallaxAutoEnv == 1) && m_runtime->parallax.staticAutoEligible;
        const bool staticEnabled = (sParallaxStaticEnv == 1) ||
                                   (sParallaxStaticEnv == -1 && autoEngage);
        if (staticEnabled) {
            const bool needRootYFlip = rootOriginNeedsYFlip(node.object);

            const glm::vec3 origin3raw = readLocalOrigin(node);
            const float screenX = origin3raw.x;
            const float screenY = needRootYFlip ? (frameOrthoSafe.y - origin3raw.y) : origin3raw.y;
            const float centeredX = screenX - frameOrthoSafe.x * 0.5f;
            const float centeredY = screenY - frameOrthoSafe.y * 0.5f;
            // IDA sub_140163260 applies static parallax as:
            //   (rootOrigin - orthoCenter) * cameraparallaxamount * parallaxDepth
            // on both X and Y. There is no additional X aspect multiplier;
            // applying one over-spreads depth-authored foreground/background
            // layers relative to non-depth siblings.
            //
            // shift.y formula: derived from the same IDA path.  centeredY here
            // is already in screen-Y-DOWN (= origin.y_down - orthoCenter),
            // which equals -(centered_yup.y), so this produces the matching
            // screen-space delta without another sign flip.
            shift.x += effDepth.x * centeredX * amount;
            shift.y += effDepth.y * centeredY * amount;
        }

        return shift;
    }

    // ---- image geometry / strategy evaluation (consumed by renderer) ----

  public:
    // Exposed for the compose-frame bridge below. (Still called from the
    // main evaluate() loop via evaluateImageGeometry.)
    EvaluatedImageGeometry evaluateImageGeometry(const SceneGraphNode& node,
                                                 const EvaluatedLayerNode& evalNode) {
        // Default path: use scene-level ortho and the evaluator-computed
        // worldOrigin, with perspective-child handling enabled.
        return evaluateImageGeometryCore(node, evalNode,
                                         m_orthoSafe,
                                         evalNode.transform.worldOrigin,
                                         /*skipPerspectiveChild=*/false);
    }

    // Compose-frame variant: computes geometry as if the scene ortho were
    // composeFrameOrthoSafe (the compose layer's authored size) and the
    // child's worldOrigin were composeLocalWorldOriginYUp (already expressed
    // in compose-local Y-up space, centered at composeFrameOrthoSafe/2).
    // Skips the perspective-child branch — the strict v0.1 guards reject
    // compose groups containing perspective children, so it would be unused.
    EvaluatedImageGeometry evaluateImageGeometryInFrame(
        const SceneGraphNode& node,
        const EvaluatedLayerNode& evalNode,
        const glm::vec2& composeFrameOrthoSafe,
        const glm::vec3& composeLocalWorldOriginYUp)
    {
        return evaluateImageGeometryCore(node, evalNode,
                                         composeFrameOrthoSafe,
                                         composeLocalWorldOriginYUp,
                                         /*skipPerspectiveChild=*/true);
    }

  private:

    EvaluatedImageGeometry evaluateImageGeometryCore(
        const SceneGraphNode& node,
        const EvaluatedLayerNode& evalNode,
        const glm::vec2& frameOrthoSafe,
        const glm::vec3& worldOriginOverride,
        bool skipPerspectiveChild)
    {
        EvaluatedImageGeometry geo;
        if (!node.object) return geo;
        const SceneObject& obj = *node.object;

        // --- Phase 0 diagnostic probe: SCENE_COMPOSE_EVAL_PROBE ---
        // Traces which evaluator branches each image node takes, so we can
        // pinpoint why sibling compose-layer children drift relative to each
        // other.  The probe logs every image node whose composeLayerOwner is
        // set (i.e. lives under a passthrough compose layer).
        const bool probeEnabled = []() {
            static const int v = []() {
                const char* s = ::getenv("SCENE_COMPOSE_EVAL_PROBE");
                return (s && s[0] == '1' && s[1] == '\0') ? 1 : 0;
            }();
            return v != 0;
        }();
        const bool probeThisObject = probeEnabled && obj.composeLayerOwner >= 0;
        const glm::vec3 probeWorldOriginPreClamp = worldOriginOverride;

        glm::vec3 objOrigin3 = worldOriginOverride;
        const glm::vec3 objScale3 = evalNode.transform.worldScale;

        glm::vec2 objSize = obj.size;
        if (obj.fullscreen) {
            objSize = frameOrthoSafe;
            objOrigin3 = glm::vec3(frameOrthoSafe.x * 0.5f, frameOrthoSafe.y * 0.5f, objOrigin3.z);
        } else if ((objSize.x <= 0.0f || objSize.y <= 0.0f) && obj.solidLayer) {
            objSize = frameOrthoSafe;
        }
        // Note: if objSize is still (0,0), the renderer will use texture dimensions.
        // We leave geometry at defaults; the renderer detects objSize == (0,0) and
        // handles the fallback.
        if (objSize.x <= 0.0f || objSize.y <= 0.0f) {
            if (probeThisObject) {
                sLog.out("[ComposeEvalProbe] id=", obj.id, " name=", obj.name,
                         " owner=", obj.composeLayerOwner,
                         " EARLY_RETURN objSize=", obj.size.x, "x", obj.size.y,
                         " fullscreen=", obj.fullscreen ? 1 : 0,
                         " solidLayer=", obj.solidLayer ? 1 : 0);
            }
            return geo;
        }

        geo.objSize = objSize;
        geo.croppedSize = objSize;

        const float texEps = 1.0f;
        const bool hasCropOffset = std::abs(obj.cropOffset.x) > texEps ||
                                   std::abs(obj.cropOffset.y) > texEps;
        geo.restoreAutosizeCanvas = obj.autosize &&
                                    !obj.fullscreen &&
                                    hasCropOffset &&
                                    objSize.x > 0.0f &&
                                    objSize.y > 0.0f;

        glm::vec2 logicalSize = objSize;
        glm::vec3 logicalOrigin3 = objOrigin3;
        glm::vec2 visibleOffsetInLogical(0.0f);
        bool autosizeOriginRemainsYUp = false;

        // Probe branch tracking: which coordinate-basis path fired?
        // 0 = none, 1 = autosize child without cropOffset, 2 = parent-scaled
        // crop basis, 3 = screen-space crop basis.
        int probeBranch = 0;
        bool probeNeedsYFlipRAC = false;
        bool probeParentScaledYCrop = false;

        // Autosize child objects without cropOffset still need the Y-flip
        // that the restoreAutosizeCanvas path applies, because their
        // worldOrigin comes from applyParentTransform in Y-up convention.
        // Without this, they end up misaligned with their autosize siblings
        // who all get Y-flipped through the cropOffset path.
        if (!geo.restoreAutosizeCanvas &&
            obj.autosize && !obj.fullscreen && obj.parentId >= 0 &&
            !evalNode.flags.usesNodeRootedYBasis &&
            objSize.x > 0.0f && objSize.y > 0.0f) {
            logicalOrigin3.y = frameOrthoSafe.y - logicalOrigin3.y;
            probeBranch = 1;
        }

        if (geo.restoreAutosizeCanvas) {
            const bool needsYFlip = !evalNode.flags.usesNodeRootedYBasis;
            probeNeedsYFlipRAC = needsYFlip;
            const RestoredAutosizePlacement placement = computeRestoredAutosizePlacement(
                objSize,
                obj.cropOffset,
                objScale3,
                objOrigin3,
                frameOrthoSafe.y,
                needsYFlip,
                obj.parentId >= 0);
            logicalSize = placement.logicalSize;
            logicalOrigin3 = placement.logicalOrigin;
            visibleOffsetInLogical = placement.visibleOffsetInLogical;
            autosizeOriginRemainsYUp = placement.yCropInParentScaledBasis;
            probeParentScaledYCrop = placement.yCropInParentScaledBasis;
            probeBranch = placement.yCropInParentScaledBasis ? 2 : 3;
        }

        geo.logicalSize = logicalSize;
        geo.visibleOffsetInLogical = visibleOffsetInLogical;
        geo.restoreAutosizeFinalQuad = geo.restoreAutosizeCanvas &&
            (std::abs(logicalSize.x - objSize.x) <= texEps ||
             std::abs(logicalSize.y - objSize.y) <= texEps);

        const bool useFlippedOrigin = geo.restoreAutosizeCanvas ||
            (obj.autosize && !obj.fullscreen && obj.parentId >= 0 &&
             !evalNode.flags.usesNodeRootedYBasis &&
             objSize.x > 0.0f && objSize.y > 0.0f);
        geo.authoredOriginScreen = glm::vec2(
            useFlippedOrigin ? logicalOrigin3.x : objOrigin3.x,
            useFlippedOrigin ? logicalOrigin3.y : objOrigin3.y);
        // v4+ scenes author object origins in Y-up (0 at scene bottom), while
        // downstream code expects screen Y-down.  Only flip root/non-autosize
        // objects — the useFlippedOrigin paths above already produce Y-down.
        //
        // Some older v1 scenes (e.g. workshop/fantasy) were also authored with
        // y-up origins by editor versions that universally used y-up.  The
        // helper folds in both the scene-wide heuristic and narrower legacy
        // root text / root autosize-overlay cases.  SCENE_FORCE_YUP_ROOTS=1/0
        // forces override for diagnostics.
        const bool needRootYFlip = rootOriginNeedsYFlip(&obj);
        if (!useFlippedOrigin && needRootYFlip && obj.parentId < 0) {
            geo.authoredOriginScreen.y = frameOrthoSafe.y - geo.authoredOriginScreen.y;
        }
        const bool childTextNeedsRootYFlip = childTextOriginNeedsInheritedRootYFlip(obj);
        if (!useFlippedOrigin &&
            childTextNeedsRootYFlip &&
            !evalNode.flags.usesNodeRootedYBasis) {
            geo.authoredOriginScreen.y = frameOrthoSafe.y - geo.authoredOriginScreen.y;
        }
        // Text objects under pure node transform trees keep child offsets in
        // the component root's local Y basis.  Mirroring each child around the
        // resolved root Y preserves authored vertical order after converting
        // the root from WE's Y-up scene space into the renderer's Y-down
        // screen space.
        if (childTextNeedsRootYFlip && evalNode.flags.usesNodeRootedYBasis) {
            const float textScreenY = frameOrthoSafe.y - geo.authoredOriginScreen.y;
            if (const SceneGraphNode* rootNode = findRootNode(obj.id)) {
                const ResolvedTransform root = resolveWorldTransform(rootNode->id);
                const float rootScreenY = frameOrthoSafe.y - root.origin.y;
                geo.authoredOriginScreen.y = (2.0f * rootScreenY) - textScreenY;
            } else {
                geo.authoredOriginScreen.y = textScreenY;
            }
        }

        // 486.rdc EID41/EID60: scene-level autosize puppet attachments draw as
        // final skinned meshes directly to the scene.  The attachment resolver
        // returns the authored anchor in WE's Y-up scene basis; flip that anchor
        // once here so both the skinned MVP and the scissor/clip quad land in the
        // same lower-screen band as the source/controller layer.  Do not flip in
        // resolveWorldTransform itself: that happens before cropped-visible
        // content is added and over-shoots by the crop offset (377 landed below
        // the face).  Compose-owner children are handled by the owner-local
        // flip-anchor path below.
        static const bool kSceneAttachmentPuppetFlipAnchor = []() {
            const char* s = ::getenv("SCENE_ATTACHMENT_PUPPET_FLIP_ANCHOR");
            return !(s && s[0] == '0' && s[1] == '\0');
        }();
        if (kSceneAttachmentPuppetFlipAnchor &&
            geo.restoreAutosizeCanvas &&
            sceneAttachmentPuppetNeedsFinalYFlip(
                obj,
                evalNode.transform.attachmentResolved,
                evalNode.flags.usesNodeRootedYBasis,
                autosizeOriginRemainsYUp,
                objScale3.y)) {
            geo.authoredOriginScreen.y = frameOrthoSafe.y - geo.authoredOriginScreen.y;
        }

        // WE ground truth (486.rdc, 2026-06-10): inside a compose owner, the
        // cropped content of an autosize quad sits exactly at the Y-flip of
        // its resolved world origin — WE has no logical-canvas convergence;
        // the cropoffset metadata never displaces content at render time.
        // Our restoreAutosizeCanvas reconstruction approximates that flip and
        // drifts per part (3-15px for plain children of the owner, 78-99px
        // for the 486 eyeballs whose parent node carries angles+scale).
        // Re-anchor the canvas so the visible content center lands on the
        // flipped world origin.  Scoped to the verified class: attachment-
        // space compose children, positive scale (mirrored parts are owned by
        // the autosize-mirror fix), non-puppet (mesh parts place via the
        // skinned composite, verified separately).
        static const bool kComposeChildFlipAnchor =
            uncachedEnvFlag("SCENE_COMPOSE_CHILD_FLIP_ANCHOR", true);
        // Consume the same structural compose policy as SceneRenderer. The
        // attachment-space fact distinguishes 486's attached face group from
        // m3's scene-level compose group without recognizing owner dimensions,
        // pass counts, wallpaper names, or object ids.
        const PuppetComposeSchedulingDecision puppetComposeScheduling =
            resolvePuppetComposeScheduling(obj.composeLayerOwner);
        if (kComposeChildFlipAnchor &&
            obj.composeLayerOwner >= 0 &&
            geo.restoreAutosizeCanvas &&
            evalNode.transform.attachmentResolved &&
            !evalNode.flags.usesNodeRootedYBasis &&
            objScale3.y > 0.0f &&
            puppetComposeScheduling.reanchorAttachmentChildren) {
            const glm::mat3 partWorldYUp = resolveWorldMatrixYUp(obj.id);
            // IDA-aligned matrix path: keep authored/object transforms in WE's
            // Y-up world basis, then flip the final translation once into the
            // renderer's screen-Y-down space.  The mixed resolved-transform path
            // above decomposed parent/child state into screen-ish origins and
            // inverted 486's yidong entry (top-down instead of bottom-up).
            const glm::vec2 contentCenterScreen(
                partWorldYUp[2][0],
                m_orthoSafe.y - partWorldYUp[2][1]);

            // Re-anchor so the rendered content center lands there.  The
            // renderer derives the content center from authoredOriginScreen
            // plus the visible-content offset v = drawScale·off — rotated
            // with the quad for plain parts (quads rotate about the anchor),
            // unrotated for puppet mesh parts (puppetOriginScreen adds it
            // directly).  Mirrored puppet parts additionally get the
            // AutosizeMirrorFix +2·off shift in the renderer — pre-subtract.
            const glm::vec2 off(
                geo.visibleOffsetInLogical.x +
                    0.5f * geo.croppedSize.x - 0.5f * geo.logicalSize.x,
                geo.visibleOffsetInLogical.y +
                    0.5f * geo.croppedSize.y - 0.5f * geo.logicalSize.y);
            const glm::vec2 v(objScale3.x * off.x, objScale3.y * off.y);
            const bool isPuppetMeshPart =
                obj.puppetController != nullptr && obj.puppetController->isValid();
            glm::vec2 anchor = contentCenterScreen;
            if (isPuppetMeshPart) {
                anchor -= v;
                if (objScale3.x < 0.0f) anchor.x -= 2.0f * off.x;
                if (objScale3.y < 0.0f) anchor.y -= 2.0f * off.y;
            } else {
                const float phi = sceneAngleRadians(evalNode.transform.worldAnglesDeg.z);
                const float c = std::cos(phi);
                const float s = std::sin(phi);
                // Screen-space (Y-down) equivalent of the renderer's CCW
                // rotation about the anchor in the centered Y-up basis.
                anchor -= glm::vec2(c * v.x + s * v.y, -s * v.x + c * v.y);
            }
            geo.authoredOriginScreen = anchor;
        }

        // Perspective-child adjustment (match renderer's logic).
        // Skipped in compose-frame mode — the strict v0.1 FBO guards reject
        // compose groups with perspective children, so this path is
        // unreachable from the compose-frame call site.
        if (!skipPerspectiveChild && obj.perspective && obj.parentId >= 0) {
            if (const SceneGraphNode* parentNode = findNode(obj.parentId);
                parentNode && parentNode->object) {
                const SceneObject& parent = *parentNode->object;
                if (parent.autosize && parent.size.x > 0.0f && parent.size.y > 0.0f) {
                    const ResolvedTransform parentResolved = resolveWorldTransform(parent.id);
                    glm::vec2 parentLogicalSize = parent.size;
                    glm::vec3 parentLogicalOrigin3 = parentResolved.origin;
                    if (std::abs(parent.cropOffset.x) > texEps ||
                        std::abs(parent.cropOffset.y) > texEps) {
                        const bool parentNodeRootedY = resolveUsesNodeRootedYBasis(parent.id);
                        const RestoredAutosizePlacement parentPlacement = computeRestoredAutosizePlacement(
                            parent.size,
                            parent.cropOffset,
                            parentResolved.scale,
                            parentResolved.origin,
                            frameOrthoSafe.y,
                            !parentNodeRootedY,
                            parent.parentId >= 0);
                        parentLogicalSize = parentPlacement.logicalSize;
                        parentLogicalOrigin3 = parentPlacement.logicalOrigin;
                    }
                    const glm::vec2 parentScaledLogicalSize(
                        parentLogicalSize.x * parentResolved.scale.x,
                        parentLogicalSize.y * parentResolved.scale.y);
                    float parentLogicalTop = parentLogicalOrigin3.y -
                                             (parentScaledLogicalSize.y * 0.5f);
                    switch (parent.alignmentMode) {
                        case SceneObject::Alignment::Top:
                        case SceneObject::Alignment::TopRight:
                        case SceneObject::Alignment::TopLeft:
                            parentLogicalTop -= parentScaledLogicalSize.y * 0.5f;
                            break;
                        case SceneObject::Alignment::Bottom:
                        case SceneObject::Alignment::BottomRight:
                        case SceneObject::Alignment::BottomLeft:
                            parentLogicalTop += parentScaledLogicalSize.y * 0.5f;
                            break;
                        default:
                            break;
                    }
                    const float childHalfHeight = objSize.y * objScale3.y * 0.5f;
                    const glm::vec3 localOriginRaw = readVec3(obj.origin, glm::vec3(0.0f));
                    geo.authoredOriginScreen.y = parentLogicalTop -
                        (localOriginRaw.y * parentResolved.scale.y) + childHalfHeight;
                }
            }
        }

        // Apply propagated root parallax shift (static + mouse).  Computed
        // once per root in resolveWorldTransform's computeRootParallaxShiftScreen
        // and inherited by all children via applyParentTransform.  Apply after
        // perspective-child adjustment so that branch cannot overwrite the
        // inherited shift.
        if (m_runtime && m_runtime->parallax.enabled &&
            imageRootAcceptsCameraParallax(obj.fullscreen, obj.autosize) &&
            frameOrthoSafe.x > 0.0f && frameOrthoSafe.y > 0.0f) {
            const glm::vec2 shift = evalNode.transform.propagatedRootShiftScreen;
            if (shift.x != 0.0f || shift.y != 0.0f) {
                static const int sDbgEnv = []() {
                    const char* v = ::getenv("SCENE_PARALLAX_STATIC_DEBUG");
                    return (v && v[0] && v[0] != '0') ? 1 : 0;
                }();
                static int sDbgFired = 0;
                if (sDbgEnv == 1 && sDbgFired < 16) {
                    const glm::vec2 effDepth = resolveEffectiveParallaxDepth(obj.id);
                    std::fprintf(stderr,
                        "[EvalParallaxShift] id=%d name='%s' depth=(%.3f,%.3f) "
                        "shift_propagated=(%.2f,%.2f)\n",
                        obj.id, obj.name.c_str(), effDepth.x, effDepth.y,
                        shift.x, shift.y);
                    ++sDbgFired;
                }
                geo.authoredOriginScreen.x += shift.x;
                geo.authoredOriginScreen.y += shift.y;
            }
        }

        // SCENE_TREE_PROBE=1 — dump geometry for the Long Island tree (id=209)
        // and trunk (id=357) including scale, so we can check whether scale<1
        // is authored by the scene but not applied to the puppet albedo RT.
        //
        // SCENE_TREE_PROBE_IDS=<n,n,n>  — replace the hard-coded id list with
        //                                 a comma-separated allowlist (any non-empty
        //                                 setting overrides the 209/357 default).
        // SCENE_TREE_PROBE_NAME=<sub>   — substring match against obj.name (UTF-8).
        // Either filter activates the probe even if SCENE_TREE_PROBE is not set;
        // setting both treats the union as the match set.
        static const bool kTreeProbe = []() {
            const char* s = ::getenv("SCENE_TREE_PROBE");
            return s && s[0] == '1' && s[1] == '\0';
        }();
        static const std::vector<int> kTreeProbeIds = []() {
            std::vector<int> ids;
            const char* s = ::getenv("SCENE_TREE_PROBE_IDS");
            if (!s || !*s) return ids;
            const char* p = s;
            while (*p) {
                while (*p == ' ' || *p == ',' || *p == '\t') ++p;
                if (!*p) break;
                char* end = nullptr;
                long v = std::strtol(p, &end, 10);
                if (end == p) break;
                ids.push_back(static_cast<int>(v));
                p = end;
            }
            return ids;
        }();
        static const std::string kTreeProbeName = []() {
            const char* s = ::getenv("SCENE_TREE_PROBE_NAME");
            return std::string(s ? s : "");
        }();
        const bool idMatch = (kTreeProbe && (obj.id == 209 || obj.id == 357)) ||
            (!kTreeProbeIds.empty() && std::find(kTreeProbeIds.begin(), kTreeProbeIds.end(), obj.id) != kTreeProbeIds.end());
        const bool nameMatch = !kTreeProbeName.empty() && obj.name.find(kTreeProbeName) != std::string::npos;
        if (idMatch || nameMatch) {
            const glm::vec3 authoredOrigin = readVec3(obj.origin, glm::vec3(0.0f));
            const glm::vec2 visibleCenter(
                geo.authoredOriginScreen.x - (0.5f * geo.logicalSize.x) +
                    geo.visibleOffsetInLogical.x + (0.5f * geo.croppedSize.x),
                geo.authoredOriginScreen.y - (0.5f * geo.logicalSize.y) +
                    geo.visibleOffsetInLogical.y + (0.5f * geo.croppedSize.y));
            // std::cerr — bypass sLog so this fires even when no Log output stream is registered
            // (e.g. in scene_runtime_dump main, which doesn't attach stdout/stderr to sLog).
            std::fprintf(stderr,
                "[TreeProbe] id=%d name=%s origin=%g,%g,%g worldScale=%g,%g,%g"
                " worldAngles=%g,%g,%g attachSpace=%d nodeRootedY=%d"
                " size=%gx%g cropOffset=%g,%g parent=%d autosize=%d"
                " RAC=%d logicalSize=%gx%g visibleOffsetInLogical=%g,%g"
                " croppedSize=%gx%g authoredOriginScreen=%g,%g visibleCenter=%g,%g\n",
                obj.id, obj.name.c_str(),
                authoredOrigin.x, authoredOrigin.y, authoredOrigin.z,
                objScale3.x, objScale3.y, objScale3.z,
                evalNode.transform.worldAnglesDeg.x,
                evalNode.transform.worldAnglesDeg.y,
                evalNode.transform.worldAnglesDeg.z,
                evalNode.flags.usesAttachmentSpace ? 1 : 0,
                evalNode.flags.usesNodeRootedYBasis ? 1 : 0,
                objSize.x, objSize.y,
                obj.cropOffset.x, obj.cropOffset.y,
                obj.parentId, obj.autosize ? 1 : 0,
                geo.restoreAutosizeCanvas ? 1 : 0,
                geo.logicalSize.x, geo.logicalSize.y,
                geo.visibleOffsetInLogical.x, geo.visibleOffsetInLogical.y,
                geo.croppedSize.x, geo.croppedSize.y,
                geo.authoredOriginScreen.x, geo.authoredOriginScreen.y,
                visibleCenter.x, visibleCenter.y);
        }

        if (probeThisObject) {
            const char* branchName = "NONE";
            switch (probeBranch) {
                case 1: branchName = "AUTOSIZE_NOCROP_FLIP"; break;
                case 2: branchName = "RAC_PARENT_SCALED_Y_CROP"; break;
                case 3: branchName = "RAC_SCREEN_FLIP_ADD"; break;
                default: branchName = "NONE"; break;
            }
            sLog.out("[ComposeEvalProbe] id=", obj.id, " name=", obj.name,
                     " parent=", obj.parentId, " owner=", obj.composeLayerOwner,
                     " autosize=", obj.autosize ? 1 : 0,
                     " crop=", obj.cropOffset.x, ",", obj.cropOffset.y,
                     " scale=", objScale3.x, ",", objScale3.y,
                     " worldOriginPre=", probeWorldOriginPreClamp.x, ",", probeWorldOriginPreClamp.y,
                     " frameOrthoSafe=", frameOrthoSafe.x, "x", frameOrthoSafe.y,
                     " skipPersp=", skipPerspectiveChild ? 1 : 0,
                     " branch=", branchName,
                     " RAC=", geo.restoreAutosizeCanvas ? 1 : 0,
                     " RAC_needFlip=", probeNeedsYFlipRAC ? 1 : 0,
                     " RAC_parentScaledYCrop=", probeParentScaledYCrop ? 1 : 0,
                     " attachResolved=", evalNode.transform.attachmentResolved ? 1 : 0,
                     " nodeRootedY=", evalNode.flags.usesNodeRootedYBasis ? 1 : 0,
                     " objSize=", objSize.x, "x", objSize.y,
                     " logicalOrigin=", logicalOrigin3.x, ",", logicalOrigin3.y,
                     " authoredOrigin=", geo.authoredOriginScreen.x, ",", geo.authoredOriginScreen.y);
        }

        return geo;
    }

    EvaluatedRenderStrategy evaluateRenderStrategy(const SceneObject& obj,
                                                   const EvaluatedImageGeometry& geo) {
        LayerRenderStrategyResult result;
        bool cacheHit = false;
        if (m_runtime != nullptr) {
            auto& cache = m_runtime->layerRenderStrategyCache[obj.id];
            if (layerRenderStrategyCacheEntryMatches(cache, obj)) {
                result = cache.result;
                cacheHit = true;
            } else {
                result = evaluateLayerRenderStrategy(obj);
                storeLayerRenderStrategyCacheEntry(cache, obj, result);
            }
        } else {
            result = evaluateLayerRenderStrategy(obj);
        }
        LEP::recordCache(LEP::Cache::RenderStrategy, cacheHit);

        const LayerRenderStrategyData& data = result.strategy;
        const LayerRenderStrategyObservation& observation = result.observation;
        LEP::recordStrategy(LEP::StrategyObservation{
            .deferredFinal = observation.deferredFinal,
            .directToSceneEligible = observation.directToSceneEligible,
            .skipMaterialAndEffects = observation.skipMaterialAndEffects,
            .basicSkipShape = observation.basicSkipShape,
            .singleDeferredGenericCandidate = observation.singleDeferredGenericCandidate,
            .restoresCroppedAutosizeCanvas = geo.restoreAutosizeCanvas,
            .materialCountOne = observation.materialCountOne,
            .materialUntargeted = observation.materialUntargeted,
            .materialGeneric = observation.materialGeneric,
            .colorBlendZero = observation.colorBlendZero,
            .effectDrawPassCount = observation.effectDrawPassCount,
            .nonDeferredDrawPasses = observation.nonDeferredDrawPasses,
        });

        EvaluatedRenderStrategy strat;
        strat.deferredFinalSceneEffectIndex = data.deferredFinalSceneEffectIndex;
        strat.effectDrawPassCount = data.effectDrawPassCount;
        strat.directToSceneEligible = data.directToSceneEligible;
        strat.skipMaterialAndEffects = data.skipMaterialAndEffects;
        strat.neutralOpacityBypassed = data.neutralOpacityBypassed;
        return strat;
    }

    std::optional<ProjectedQuad> buildProjectedQuad(const SceneObject& object, int objectId, const ResolvedTransform& objectResolved) {
        LEP::Scope sp(LEP::Phase::AttachmentProjection);
        if (m_runtime == nullptr) return std::nullopt;

        glm::vec3 objectOrigin3 = objectResolved.origin;
        const glm::vec3 objectScale3 = objectResolved.scale;
        const glm::vec3 objectAnglesDeg3 =
            (object.shape == "quad") ? glm::vec3(0.0f) : objectResolved.anglesDeg;

        glm::vec2 objectSize = object.size;
        if (object.fullscreen) {
            objectSize = m_orthoSafe;
            objectOrigin3 = glm::vec3(m_orthoSafe.x * 0.5f, m_orthoSafe.y * 0.5f, objectOrigin3.z);
        } else if ((objectSize.x <= 0.0f || objectSize.y <= 0.0f) && object.solidLayer) {
            objectSize = m_orthoSafe;
        }
        if (objectSize.x <= 0.0f || objectSize.y <= 0.0f) {
            return std::nullopt;
        }

        const glm::vec2 croppedSize = objectSize;
        glm::vec2 logicalSize = objectSize;
        glm::vec3 logicalOrigin3 = objectOrigin3;
        glm::vec2 visibleOffsetInLogical(0.0f, 0.0f);
        const float textureEpsilon = 1.0f;
        const bool hasCropOffset = std::abs(object.cropOffset.x) > textureEpsilon || std::abs(object.cropOffset.y) > textureEpsilon;
        const bool restoreAutosizeCanvas = object.autosize &&
                                           !object.fullscreen &&
                                           hasCropOffset &&
                                           croppedSize.x > 0.0f &&
                                           croppedSize.y > 0.0f;
        if (restoreAutosizeCanvas) {
            const bool nodeRootedY = resolveUsesNodeRootedYBasis(objectId);
            const RestoredAutosizePlacement placement = computeRestoredAutosizePlacement(
                croppedSize,
                object.cropOffset,
                objectScale3,
                objectOrigin3,
                m_orthoSize.y,
                !nodeRootedY,
                object.parentId >= 0);
            logicalSize = placement.logicalSize;
            logicalOrigin3 = placement.logicalOrigin;
            visibleOffsetInLogical = placement.visibleOffsetInLogical;
        }

        const bool restoreAutosizeFinalQuad = restoreAutosizeCanvas &&
                                              (std::abs(logicalSize.x - croppedSize.x) <= textureEpsilon ||
                                               std::abs(logicalSize.y - croppedSize.y) <= textureEpsilon);

        bool useLogicalAutosizeOrigin = restoreAutosizeCanvas;
        if (!useLogicalAutosizeOrigin && restoreAutosizeCanvas) {
            const bool attachmentSpaceOrigin = !object.attachment.empty() || resolveParentUsesAttachmentSpace(object.parentId);
            if (attachmentSpaceOrigin) {
                useLogicalAutosizeOrigin = true;
            }
        }

        const glm::vec3 localOriginRaw = readVec3(object.origin, glm::vec3(0.0f));
        glm::vec2 authoredOriginScreen(useLogicalAutosizeOrigin ? logicalOrigin3.x : objectOrigin3.x,
                                       useLogicalAutosizeOrigin ? logicalOrigin3.y : objectOrigin3.y);
        const bool needRootYFlip = rootOriginNeedsYFlip(&object);
        if (!useLogicalAutosizeOrigin && needRootYFlip && object.parentId < 0) {
            authoredOriginScreen.y = m_orthoSafe.y - authoredOriginScreen.y;
        }
        const bool childTextNeedsRootYFlip = childTextOriginNeedsInheritedRootYFlip(object);
        if (!useLogicalAutosizeOrigin &&
            childTextNeedsRootYFlip &&
            !resolveUsesNodeRootedYBasis(objectId)) {
            authoredOriginScreen.y = m_orthoSafe.y - authoredOriginScreen.y;
        }
        if (childTextNeedsRootYFlip && resolveUsesNodeRootedYBasis(objectId)) {
            const float textScreenY = m_orthoSafe.y - authoredOriginScreen.y;
            if (const SceneGraphNode* rootNode = findRootNode(object.id)) {
                const ResolvedTransform root = resolveWorldTransform(rootNode->id);
                const float rootScreenY = m_orthoSafe.y - root.origin.y;
                authoredOriginScreen.y = (2.0f * rootScreenY) - textScreenY;
            } else {
                authoredOriginScreen.y = textScreenY;
            }
        }
        if (object.perspective && object.parentId >= 0) {
            if (const SceneGraphNode* parentNode = findNode(object.parentId); parentNode && parentNode->object) {
                const SceneObject& parent = *parentNode->object;
                if (parent.autosize && parent.size.x > 0.0f && parent.size.y > 0.0f) {
                    const ResolvedTransform parentResolved = resolveWorldTransform(parent.id);
                    glm::vec2 parentLogicalSize = parent.size;
                    glm::vec3 parentLogicalOrigin3 = parentResolved.origin;
                    if (std::abs(parent.cropOffset.x) > textureEpsilon || std::abs(parent.cropOffset.y) > textureEpsilon) {
                        const bool parentNodeRootedY = resolveUsesNodeRootedYBasis(parent.id);
                        const RestoredAutosizePlacement parentPlacement = computeRestoredAutosizePlacement(
                            parent.size,
                            parent.cropOffset,
                            parentResolved.scale,
                            parentResolved.origin,
                            m_orthoSafe.y,
                            !parentNodeRootedY,
                            parent.parentId >= 0);
                        parentLogicalSize = parentPlacement.logicalSize;
                        parentLogicalOrigin3 = parentPlacement.logicalOrigin;
                    }
                    const glm::vec2 parentScaledLogicalSize(parentLogicalSize.x * parentResolved.scale.x,
                                                            parentLogicalSize.y * parentResolved.scale.y);
                    float parentLogicalTop = parentLogicalOrigin3.y - (parentScaledLogicalSize.y * 0.5f);
                    switch (parent.alignmentMode) {
                        case SceneObject::Alignment::Top:
                        case SceneObject::Alignment::TopRight:
                        case SceneObject::Alignment::TopLeft:
                            parentLogicalTop -= parentScaledLogicalSize.y * 0.5f;
                            break;
                        case SceneObject::Alignment::Bottom:
                        case SceneObject::Alignment::BottomRight:
                        case SceneObject::Alignment::BottomLeft:
                            parentLogicalTop += parentScaledLogicalSize.y * 0.5f;
                            break;
                        default:
                            break;
                    }
                    const float childHalfHeight = objectSize.y * objectScale3.y * 0.5f;
                    authoredOriginScreen.y = parentLogicalTop - (localOriginRaw.y * parentResolved.scale.y) + childHalfHeight;
                }
            }
        }
        // Keep root parallax out of the projected parent quad.  Attachment
        // resolution builds an unshifted parent-space transform; the attached
        // node's evaluateImageGeometry path applies propagatedRootShiftScreen
        // exactly once at the end.  Baking it here would double-count the same
        // root translation for attachment children.

        const glm::vec2 authoredSceneSize = restoreAutosizeCanvas ? logicalSize : objectSize;
        const glm::vec2 scaledSceneSize(authoredSceneSize.x * objectScale3.x, authoredSceneSize.y * objectScale3.y);
        float left = authoredOriginScreen.x - (scaledSceneSize.x * 0.5f);
        float top = authoredOriginScreen.y - (scaledSceneSize.y * 0.5f);
        float right = authoredOriginScreen.x + (scaledSceneSize.x * 0.5f);
        float bottom = authoredOriginScreen.y + (scaledSceneSize.y * 0.5f);

        switch (object.alignmentMode) {
            case SceneObject::Alignment::Top:
            case SceneObject::Alignment::TopRight:
            case SceneObject::Alignment::TopLeft:
                top -= scaledSceneSize.y * 0.5f;
                bottom -= scaledSceneSize.y * 0.5f;
                break;
            case SceneObject::Alignment::Bottom:
            case SceneObject::Alignment::BottomRight:
            case SceneObject::Alignment::BottomLeft:
                top += scaledSceneSize.y * 0.5f;
                bottom += scaledSceneSize.y * 0.5f;
                break;
            default:
                break;
        }
        switch (object.alignmentMode) {
            case SceneObject::Alignment::Left:
            case SceneObject::Alignment::TopLeft:
            case SceneObject::Alignment::BottomLeft:
                left += scaledSceneSize.x * 0.5f;
                right += scaledSceneSize.x * 0.5f;
                break;
            case SceneObject::Alignment::Right:
            case SceneObject::Alignment::TopRight:
            case SceneObject::Alignment::BottomRight:
                left -= scaledSceneSize.x * 0.5f;
                right -= scaledSceneSize.x * 0.5f;
                break;
            default:
                break;
        }

        if (restoreAutosizeFinalQuad) {
            left += visibleOffsetInLogical.x * objectScale3.x;
            top += visibleOffsetInLogical.y * objectScale3.y;
            right = left + (croppedSize.x * objectScale3.x);
            bottom = top + (croppedSize.y * objectScale3.y);
        }

        // For attachment mapping (ProjectedQuad), the quad must cover where the
        // actual texture content appears on screen.  When autosize expands the
        // logical canvas, the texture content is offset by visibleOffsetInLogical
        // within the canvas.  Adjust the quad to the visible portion so that
        // texture-space coordinates (0..croppedSize) map to the correct screen area.
        float attachLeft = left, attachTop = top, attachRight = right, attachBottom = bottom;
        if (restoreAutosizeCanvas && !restoreAutosizeFinalQuad) {
            attachLeft  = left + visibleOffsetInLogical.x * objectScale3.x;
            attachTop   = top  + visibleOffsetInLogical.y * objectScale3.y;
            attachRight = attachLeft + (croppedSize.x * objectScale3.x);
            attachBottom = attachTop + (croppedSize.y * objectScale3.y);
        }

        const glm::vec2 objectOriginCentered =
            screenToCentered(glm::vec2(authoredOriginScreen.x, authoredOriginScreen.y), m_orthoSize);
        const glm::mat4 finalRotation = rotationMatrixXYZDegrees(objectAnglesDeg3);
        const glm::vec3 pivotScene(objectOriginCentered.x, objectOriginCentered.y, objectOrigin3.z);
        const auto rotateSceneCorner = [&](const glm::vec3& point) {
            const glm::vec4 rotated = finalRotation * glm::vec4(point - pivotScene, 1.0f);
            return glm::vec3(rotated) + pivotScene;
        };

        ProjectedQuad quad;
        quad.textureSize = croppedSize;
        quad.p0 = rotateSceneCorner(glm::vec3(screenToCentered(glm::vec2(attachLeft, attachTop), m_orthoSize), 0.0f));
        quad.p1 = rotateSceneCorner(glm::vec3(screenToCentered(glm::vec2(attachLeft, attachBottom), m_orthoSize), 0.0f));
        quad.p2 = rotateSceneCorner(glm::vec3(screenToCentered(glm::vec2(attachRight, attachTop), m_orthoSize), 0.0f));
        quad.p3 = rotateSceneCorner(glm::vec3(screenToCentered(glm::vec2(attachRight, attachBottom), m_orthoSize), 0.0f));
        if (!quad.valid()) return std::nullopt;
        return quad;
    }

    std::optional<glm::mat3> tryResolveAttachmentWorldTransform(int parentId, const std::string& attachmentName) {
        LEP::Scope sp(LEP::Phase::AttachmentTransform);
        if (m_runtime == nullptr || attachmentName.empty()) return std::nullopt;

        const SceneGraphNode* parentNode = findNode(parentId);
        if (!parentNode || parentNode->object == nullptr) return std::nullopt;

        const SceneObject& parent = *parentNode->object;
        if (parent.puppetController == nullptr || !parent.puppetController->isValid()) return std::nullopt;

        // Attachment resolution = puppet's bone-rigid transform, matching
        // WE original (verified by IDA: getAttachmentMatrix at sub_1401A1FC0
        // returns puppet_worldXform × attachment_local_animated_matrix —
        // pure bone-rigid, no mesh-skin tracking).  Keep the 3D path opt-in
        // until its Z/rotationXY projection semantics are matched exactly; the
        // default 2D path avoids flattening a partly verified 4x4 transform into
        // a different child-space center than the skinned parent uses.
        static const bool kUse3DAttachments = []() {
            const char* s = ::getenv("SCENE_PUPPET_ENABLE_3D_ATTACHMENTS");
            return s && s[0] == '1' && s[1] == '\0';
        }();
        const auto attachmentTransform3D = kUse3DAttachments
            ? parent.puppetController->getAttachmentTransform3D(attachmentName)
            : std::optional<glm::mat4>{};
        const auto attachmentTransform2D = attachmentTransform3D.has_value()
            ? std::optional<glm::mat3>{}
            : parent.puppetController->getAttachmentTransform(attachmentName);
        if (!attachmentTransform3D.has_value() && !attachmentTransform2D.has_value()) return std::nullopt;

        const ResolvedTransform parentResolved = resolveWorldTransform(parent.id);
        const auto projectedQuad = buildProjectedQuad(parent, parent.id, parentResolved);
        if (!projectedQuad.has_value()) return std::nullopt;

        // The attachment transform from the puppet controller is in centered pixel
        // coordinates (origin at texture center, Y-up).  mapTexturePoint expects
        // texture-space coordinates (origin at top-left, Y-down: 0..textureWidth,
        // 0..textureHeight).  Convert before mapping.
        const glm::vec2 halfTex = projectedQuad->textureSize * 0.5f;
        auto centeredToTexture = [&](const glm::vec2& centered) -> glm::vec2 {
            return glm::vec2(centered.x + halfTex.x,
                             halfTex.y - centered.y);
        };

        glm::vec2 localOriginCentered(0.0f);
        glm::vec2 localAxisXCentered(1.0f, 0.0f);
        glm::vec2 localAxisYCentered(0.0f, 1.0f);
        if (attachmentTransform3D.has_value()) {
            localOriginCentered = glm::vec2((*attachmentTransform3D)[3][0], (*attachmentTransform3D)[3][1]);
            localAxisXCentered = localOriginCentered + glm::vec2((*attachmentTransform3D)[0][0], (*attachmentTransform3D)[0][1]);
            localAxisYCentered = localOriginCentered + glm::vec2((*attachmentTransform3D)[1][0], (*attachmentTransform3D)[1][1]);
        } else {
            localOriginCentered = glm::vec2((*attachmentTransform2D)[2][0], (*attachmentTransform2D)[2][1]);
            localAxisXCentered = localOriginCentered + glm::vec2((*attachmentTransform2D)[0][0], (*attachmentTransform2D)[0][1]);
            localAxisYCentered = localOriginCentered + glm::vec2((*attachmentTransform2D)[1][0], (*attachmentTransform2D)[1][1]);
        }

        const glm::vec2 localOrigin = centeredToTexture(localOriginCentered);
        const glm::vec2 localAxisX = centeredToTexture(localAxisXCentered);
        const glm::vec2 localAxisY = centeredToTexture(localAxisYCentered);

        const glm::vec2 sceneOrigin = projectedQuad->mapTexturePoint(localOrigin);
        const glm::vec2 sceneAxisX = projectedQuad->mapTexturePoint(localAxisX);
        const glm::vec2 sceneAxisY = projectedQuad->mapTexturePoint(localAxisY);

        if (const char* trace = std::getenv("SCENE_ATTACHMENT_TRACE");
            trace && *trace &&
            (std::string_view(trace) == "1" ||
             std::string_view(trace) == attachmentName ||
             std::string_view(trace) == std::to_string(parentId))) {
            sLog.out("[AttachmentTrace] parent=", parentId,
                     " name=", attachmentName,
                     " localCentered=", localOriginCentered.x, ",", localOriginCentered.y,
                     " localTex=", localOrigin.x, ",", localOrigin.y,
                     " texSize=", projectedQuad->textureSize.x, "x", projectedQuad->textureSize.y,
                     " sceneOriginCentered=", sceneOrigin.x, ",", sceneOrigin.y,
                     " axisX=", sceneAxisX.x, ",", sceneAxisX.y,
                     " axisY=", sceneAxisY.x, ",", sceneAxisY.y);
        }

        glm::mat3 worldTransform(1.0f);
        worldTransform[0][0] = sceneAxisX.x - sceneOrigin.x;
        worldTransform[0][1] = sceneAxisX.y - sceneOrigin.y;
        worldTransform[1][0] = sceneAxisY.x - sceneOrigin.x;
        worldTransform[1][1] = sceneAxisY.y - sceneOrigin.y;
        worldTransform[2][0] = sceneOrigin.x;
        worldTransform[2][1] = sceneOrigin.y;
        return worldTransform;
    }

    const SceneGraph& m_graph;
    const ::SceneRuntime::SceneRuntime* m_runtime = nullptr;
    glm::vec2 m_orthoSize = glm::vec2(1.0f);
    glm::vec2 m_orthoSafe = glm::vec2(1.0f);
    std::unordered_map<int, bool> m_visibility;
    std::unordered_map<int, bool> m_attachmentSpace;
    std::unordered_map<int, PuppetComposeSchedulingDecision> m_puppetComposeScheduling;
    std::unordered_map<int, bool> m_nodeRootedBasis;
    std::unordered_map<int, glm::vec2> m_inheritedParallax;
    std::unordered_map<int, glm::vec2> m_effectiveParallax;
    std::unordered_map<int, ResolvedTransform> m_worldTransforms;
    std::unordered_map<int, glm::mat3> m_worldMatricesYUp;
    std::unordered_map<int, glm::vec2> m_propagatedRootShifts;
};

json graphNodeJson(const SceneGraphNode& node) {
    const PropagationState propagation = readPropagationState(node);
    json authored = {
        {"origin", toJson(readLocalOrigin(node))},
        {"scale", toJson(readLocalScale(node))},
        {"anglesDeg", toJson(readLocalAngles(node))},
        {"visible", readLocalVisible(node)},
        {"alpha", readLocalAlpha(node)},
        {"color", toJson(readLocalColor(node))},
        {"parallaxDepth", toJson(propagation.parallaxDepth)},
        {"hasParallaxDepth", propagation.hasParallaxDepth},
        {"disablePropagation", propagation.disablePropagation},
    };

    return json{
        {"id", node.id},
        {"sceneIndex", node.sceneIndex},
        {"kind", toString(node.kind)},
        {"name", node.name},
        {"parentId", node.parentId},
        {"attachment", node.attachment},
        {"dependencies", node.dependencies},
        {"children", node.children},
        {"authored", authored},
        {"source", nodeSourceJson(node)},
    };
}

json evaluatedNodeJson(const EvaluatedLayerNode& node) {
    json j = {
        {"id", node.id},
        {"sceneIndex", node.sceneIndex},
        {"kind", toString(node.kind)},
        {"name", node.name},
        {"parentId", node.parentId},
        {"children", node.children},
        {"local", {
            {"origin", toJson(node.local.origin)},
            {"scale", toJson(node.local.scale)},
            {"anglesDeg", toJson(node.local.anglesDeg)},
            {"visible", node.local.visible},
            {"alpha", node.local.alpha},
            {"color", toJson(node.local.color)},
        }},
        {"transform", {
            {"authoritative", node.transform.authoritative},
            {"attachmentResolved", node.transform.attachmentResolved},
            {"worldOrigin", toJson(node.transform.worldOrigin)},
            {"worldScale", toJson(node.transform.worldScale)},
            {"worldAnglesDeg", toJson(node.transform.worldAnglesDeg)},
            {"propagatedRootShiftScreen", toJson(node.transform.propagatedRootShiftScreen)},
        }},
        {"flags", {
            {"visible", node.flags.visible},
            {"usesAttachmentSpace", node.flags.usesAttachmentSpace},
            {"usesNodeRootedYBasis", node.flags.usesNodeRootedYBasis},
        }},
        {"inherited", {
            {"parallaxDepth", toJson(node.inherited.parallaxDepth)},
        }},
    };

    if (node.kind == LayerKind::Image) {
        j["geometry"] = {
            {"objSize", toJson(node.geometry.objSize)},
            {"croppedSize", toJson(node.geometry.croppedSize)},
            {"logicalSize", toJson(node.geometry.logicalSize)},
            {"visibleOffsetInLogical", toJson(node.geometry.visibleOffsetInLogical)},
            {"authoredOriginScreen", toJson(node.geometry.authoredOriginScreen)},
            {"restoreAutosizeCanvas", node.geometry.restoreAutosizeCanvas},
            {"restoreAutosizeFinalQuad", node.geometry.restoreAutosizeFinalQuad},
            {"useAspectFit", node.geometry.useAspectFit},
            {"aspectFitScale", toJson(node.geometry.aspectFitScale)},
            {"aspectFitOffset", toJson(node.geometry.aspectFitOffset)},
        };
        j["strategy"] = {
            {"deferredFinalSceneEffectIndex", node.strategy.deferredFinalSceneEffectIndex},
            {"effectDrawPassCount", node.strategy.effectDrawPassCount},
            {"directToSceneEligible", node.strategy.directToSceneEligible},
            {"skipMaterialAndEffects", node.strategy.skipMaterialAndEffects},
            {"neutralOpacityBypassed", node.strategy.neutralOpacityBypassed},
        };
    }

    return j;
}

} // namespace

LayerEvaluator::LayerEvaluator(const SceneGraph& graph)
    : m_graph(graph) {
}

EvaluatedScene LayerEvaluator::evaluate() const {
    return EvaluationState(m_graph).evaluate();
}

EvaluatedScene evaluateScene(const SceneRuntime& runtime, const SceneGraph& graph) {
    return EvaluationState(graph, &runtime).evaluate();
}

EvaluatedScene evaluateScene(const SceneRuntime& runtime) {
    const SceneGraph graph = buildSceneGraph(runtime);
    return evaluateScene(runtime, graph);
}

std::string LayerEvaluator::dumpJson() const {
    return dumpEvaluatedSceneJson(evaluate());
}

std::string dumpSceneGraphJson(const SceneGraph& graph) {
    json root;
    root["nodeCount"] = graph.nodes.size();
    root["nodes"] = json::array();
    for (const auto& node : graph.nodes) {
        root["nodes"].push_back(graphNodeJson(node));
    }
    return root.dump(2);
}

std::string dumpEvaluatedSceneJson(const EvaluatedScene& scene) {
    json root;
    root["nodeCount"] = scene.nodes.size();
    root["nodes"] = json::array();
    for (const auto& node : scene.nodes) {
        root["nodes"].push_back(evaluatedNodeJson(node));
    }
    return root.dump(2);
}

} // namespace SceneRuntime
