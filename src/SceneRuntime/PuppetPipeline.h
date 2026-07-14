#pragma once

#include <cmath>
#include <cstddef>
#include <unordered_map>

#include "SceneRuntime.h"

namespace SceneRuntime {

inline bool isAttachmentEffectPuppetComposeCandidate(const SceneObject& child) {
    return child.puppetController != nullptr &&
           child.puppetController->isValid() &&
           child.puppetController->getPuppetMesh().valid &&
           child.colorBlendMode == 0 &&
           !child.effectPasses.empty() &&
           child.materialPasses.size() == 1 &&
           !child.materialPasses.front().target.has_value();
}

// Autosize placement normally converts a child origin from WE's Y-up scene
// space to the renderer's Y-down screen space. A legacy parent-scaled crop
// branch intentionally keeps that origin in Y-up until the final attachment
// step. Only that branch needs the extra final flip; applying it after the
// normal conversion mirrors the attachment a second time (Amiya's head and
// facial rig were pushed to the bottom of the screen this way).
inline bool sceneAttachmentPuppetNeedsFinalYFlip(
    const SceneObject& object,
    bool attachmentResolved,
    bool usesNodeRootedYBasis,
    bool autosizeOriginRemainsYUp,
    float worldScaleY) {
    return autosizeOriginRemainsYUp &&
           object.composeLayerOwner < 0 &&
           object.parentId >= 0 &&
           attachmentResolved &&
           !usesNodeRootedYBasis &&
           worldScaleY > 0.0f &&
           object.puppetController != nullptr &&
           object.puppetController->isValid() &&
           object.autosize &&
           object.effectPasses.empty() &&
           object.colorBlendMode == 0 &&
           object.materialPasses.size() == 1 &&
           !object.materialPasses.front().target.has_value();
}

inline const SceneRuntime::ComposeGroup* composeGroupForOwner(const SceneRuntime& scene,
                                                              int ownerId) {
    auto it = scene.composeGroupByOwnerId.find(ownerId);
    if (it == scene.composeGroupByOwnerId.end()) return nullptr;
    if (it->second >= scene.composeGroups.size()) return nullptr;
    return &scene.composeGroups[it->second];
}

inline const SceneObject* findComposeChildById(
    const SceneRuntime& scene,
    int childId,
    const std::unordered_map<int, size_t>* objectIndexById = nullptr) {
    if (objectIndexById) {
        auto it = objectIndexById->find(childId);
        if (it == objectIndexById->end() || it->second >= scene.objects.size()) return nullptr;
        return &scene.objects[it->second];
    }

    for (const auto& object : scene.objects) {
        if (object.id == childId) return &object;
    }
    return nullptr;
}

template <typename UsesAttachmentSpace>
inline bool composeGroupHasAttachmentEffectPuppetChild(
    const SceneRuntime& scene,
    const SceneRuntime::ComposeGroup& group,
    const std::unordered_map<int, size_t>* objectIndexById,
    UsesAttachmentSpace usesAttachmentSpace) {
    for (int childId : group.childIds) {
        const SceneObject* child = findComposeChildById(scene, childId, objectIndexById);
        if (child &&
            isAttachmentEffectPuppetComposeCandidate(*child) &&
            usesAttachmentSpace(childId)) {
            return true;
        }
    }
    return false;
}

struct PuppetComposeSchedulingFacts {
    bool ownerIsPassthrough = false;
    bool ownerHasPasses = false;
    bool ownerUsesAttachmentSpace = false;
    bool hasAttachmentEffectPuppetChild = false;
};

struct PuppetComposeSchedulingDecision {
    bool allowOwnerPasses = false;
    bool reanchorAttachmentChildren = false;
};

inline PuppetComposeSchedulingDecision buildPuppetComposeSchedulingDecision(
    const PuppetComposeSchedulingFacts& facts) {
    const bool needsAttachmentPuppetComposition =
        facts.ownerIsPassthrough &&
        facts.ownerHasPasses &&
        facts.ownerUsesAttachmentSpace &&
        facts.hasAttachmentEffectPuppetChild;
    return {
        .allowOwnerPasses = needsAttachmentPuppetComposition,
        .reanchorAttachmentChildren = needsAttachmentPuppetComposition,
    };
}

} // namespace SceneRuntime
