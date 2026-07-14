#include "SceneBillboardProjection.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

#include "SceneCameraMatrices.h"

namespace SceneRuntime {
namespace {

const SceneModelObject* findModel(const SceneRuntime& scene, int id) {
    const auto it = std::find_if(scene.models.begin(), scene.models.end(),
                                 [&](const SceneModelObject& model) {
                                     return model.id == id;
                                 });
    return (it == scene.models.end()) ? nullptr : &*it;
}

const SceneObject* findObject(const SceneRuntime& scene, int id) {
    const auto it = std::find_if(scene.objects.begin(), scene.objects.end(),
                                 [&](const SceneObject& candidate) {
                                     return candidate.id == id;
                                 });
    return (it == scene.objects.end()) ? nullptr : &*it;
}

int sceneTreeParentId(const SceneRuntime& scene, int id) {
    if (const auto nodeIt = scene.nodeTransforms.find(id);
        nodeIt != scene.nodeTransforms.end()) {
        return nodeIt->second.parentId;
    }
    if (const SceneModelObject* model = findModel(scene, id)) {
        return model->parentId;
    }
    if (const SceneObject* object = findObject(scene, id)) {
        return object->parentId;
    }
    return -1;
}

bool isCanvasToModelAdapter(const SceneRuntime& scene,
                            const SceneRuntime::NodeTransform& node) {
    // Some 3D wallpapers author their UI in canvas pixels below a root node
    // that converts the whole subtree to model units.  Saturn's 3840x2160 UI,
    // for example, uses origin (-1.92, -1.08) and scale (0.001, 0.001):
    //     -0.5 * canvasSize * scale
    // This is a coordinate-domain marker, unlike the much broader `solid`
    // composition flag used by ordinary 2D groups and puppet attachments.
    if (!node.solid || node.parentId >= 0) return false;

    constexpr float kMinAdapterScale = 0.000001f;
    constexpr float kMaxAdapterScale = 0.01f;
    const float scaleX = std::abs(node.scale.x);
    const float scaleY = std::abs(node.scale.y);
    if (scaleX < kMinAdapterScale || scaleY < kMinAdapterScale ||
        scaleX > kMaxAdapterScale || scaleY > kMaxAdapterScale) {
        return false;
    }

    const glm::vec2 expectedOrigin(
        -0.5f * scene.orthoSize.x * node.scale.x,
        -0.5f * scene.orthoSize.y * node.scale.y);
    const glm::vec2 error = glm::abs(glm::vec2(node.origin) - expectedOrigin);
    const glm::vec2 tolerance = glm::max(
        glm::vec2(0.02f), glm::abs(expectedOrigin) * 0.02f);
    return error.x <= tolerance.x && error.y <= tolerance.y;
}

bool hasModelSpaceAncestor(const SceneRuntime& scene, int parentId) {
    int id = parentId;
    std::unordered_set<int> seen;
    while (id >= 0 && seen.insert(id).second) {
        if (const auto nodeIt = scene.nodeTransforms.find(id);
            nodeIt != scene.nodeTransforms.end()) {
            // A scene-tree node is only a transform/grouping record. `solid`
            // controls layer composition, not the coordinate domain: many
            // ordinary 2D component groups (clock, birds, puppet attachments)
            // author it as true. Model space begins at an actual model object,
            // which the next branch detects while walking the same ancestor
            // chain. Conflating these concepts projected whole 2D subtrees
            // through the perspective camera and moved them out of clip space.
            // A root canvas-to-model adapter is the one structural exception:
            // its tiny scale and centered half-canvas origin explicitly bridge
            // pixel-authored children into the perspective scene.
            if (isCanvasToModelAdapter(scene, nodeIt->second)) {
                return true;
            }
            id = nodeIt->second.parentId;
            continue;
        }

        if (findModel(scene, id) != nullptr) {
            return true;
        }

        if (const SceneObject* parentObject = findObject(scene, id)) {
            id = parentObject->parentId;
            continue;
        }

        id = sceneTreeParentId(scene, id);
    }
    return false;
}

bool hasDepthBillboardMaterial(const SceneObject& object) {
    return std::any_of(object.materialPasses.begin(), object.materialPasses.end(),
                       [](const ScenePass& pass) {
                           return pass.depthtest ==
                                      WallpaperEngine::Data::Model::DepthtestMode_Enabled &&
                                  pass.depthwrite ==
                                      WallpaperEngine::Data::Model::DepthwriteMode_Enabled;
                       });
}

} // namespace

bool objectHasOutlineBillboardMaterial(const SceneObject& object) {
    for (const ScenePass& pass : object.materialPasses) {
        const bool depthAuthored =
            pass.depthtest == WallpaperEngine::Data::Model::DepthtestMode_Enabled ||
            pass.depthwrite == WallpaperEngine::Data::Model::DepthwriteMode_Enabled;
        if (!depthAuthored) {
            continue;
        }
        for (const TextureBinding& texture : pass.textures) {
            if (texture.name == "OL" || texture.fallbackName == "OL") {
                return true;
            }
        }
    }
    return false;
}

bool objectUsesModelSpaceBillboard(const SceneRuntime& scene,
                                   const SceneObject& object) {
    if (object.fullscreen || object.solidLayer || !object.shape.empty()) {
        return false;
    }
    if (hasDepthBillboardMaterial(object)) {
        return true;
    }
    return object.parentId >= 0 &&
           hasModelSpaceAncestor(scene, object.parentId);
}

bool objectHasModelSpaceAncestor(const SceneRuntime& scene,
                                 const SceneObject& object) {
    if (object.parentId < 0 || object.fullscreen || !object.shape.empty()) {
        return false;
    }
    return hasModelSpaceAncestor(scene, object.parentId);
}

SceneBillboardProjection projectBillboardToClip(const SceneRuntime& scene,
                                                const glm::vec3& origin,
                                                const glm::vec3& scale,
                                                const glm::vec2& size,
                                                float targetWidth,
                                                float targetHeight,
                                                const glm::vec2& centerOffsetScreen,
                                                float rollRadians) {
    const glm::vec3 forward = safeCameraForward(scene);

    glm::vec3 right = glm::cross(forward, scene.cameraUp);
    if (glm::length(right) <= 0.00001f) {
        right = glm::vec3(1.0f, 0.0f, 0.0f);
    }
    right = glm::normalize(right);

    glm::vec3 up = glm::cross(right, forward);
    if (glm::length(up) <= 0.00001f) {
        up = glm::vec3(0.0f, 1.0f, 0.0f);
    }
    up = glm::normalize(up);

    constexpr float kTwoPi = 6.28318530717958647692f;
    const float wrappedRoll = std::isfinite(rollRadians)
        ? std::remainder(rollRadians, kTwoPi)
        : 0.0f;
    const float rollCos = std::cos(wrappedRoll);
    const float rollSin = std::sin(wrappedRoll);
    const glm::vec3 rolledRight = right * rollCos + up * rollSin;
    const glm::vec3 rolledUp = up * rollCos - right * rollSin;

    // Layout offsets use the renderer's screen convention (X right, Y down),
    // while the billboard basis uses camera-space up. Keeping that conversion
    // here lets callers share the same text/image alignment math as the 2D path.
    const glm::vec3 center =
        origin + rolledRight * centerOffsetScreen.x - rolledUp * centerOffsetScreen.y;
    const float halfW = scale.x * std::max(size.x, 1.0f) * 0.5f;
    const float halfH = scale.y * std::max(size.y, 1.0f) * 0.5f;

    const glm::vec3 topLeft = center - rolledRight * halfW + rolledUp * halfH;
    const glm::vec3 bottomLeft = center - rolledRight * halfW - rolledUp * halfH;
    const glm::vec3 topRight = center + rolledRight * halfW + rolledUp * halfH;
    const glm::vec3 bottomRight = center + rolledRight * halfW - rolledUp * halfH;

    const glm::mat4 viewProj = perspectiveViewProjection(scene, targetWidth, targetHeight);
    auto project = [&](const glm::vec3& p) {
        const glm::vec4 clip = viewProj * glm::vec4(p, 1.0f);
        const float invW = (std::abs(clip.w) > 0.000001f) ? (1.0f / clip.w) : 1.0f;
        return glm::vec3(clip.x * invW, clip.y * invW, clip.z * invW);
    };

    SceneBillboardProjection out;
    out.clipQuad = {
        makeWEQuadVertex(project(topLeft), 0.0f, 0.0f),
        makeWEQuadVertex(project(bottomLeft), 0.0f, 1.0f),
        makeWEQuadVertex(project(topRight), 1.0f, 0.0f),
        makeWEQuadVertex(project(topRight), 1.0f, 0.0f),
        makeWEQuadVertex(project(bottomLeft), 0.0f, 1.0f),
        makeWEQuadVertex(project(bottomRight), 1.0f, 1.0f),
    };
    return out;
}

} // namespace SceneRuntime
