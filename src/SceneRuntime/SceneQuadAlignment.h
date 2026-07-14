#pragma once

#include <glm/glm.hpp>

#include "SceneObject.h"

namespace SceneRuntime {

inline glm::vec2 imageLayerQuadCenterOffset(const SceneObject& object,
                                            const glm::vec2& scaledSize) {
    glm::vec2 offset(0.0f);
    switch (object.alignmentMode) {
        case SceneObject::Alignment::Top:
        case SceneObject::Alignment::TopRight:
        case SceneObject::Alignment::TopLeft:
            offset.y -= scaledSize.y * 0.5f;
            break;
        case SceneObject::Alignment::Bottom:
        case SceneObject::Alignment::BottomRight:
        case SceneObject::Alignment::BottomLeft:
            offset.y += scaledSize.y * 0.5f;
            break;
        default:
            break;
    }

    switch (object.alignmentMode) {
        case SceneObject::Alignment::Left:
        case SceneObject::Alignment::TopLeft:
        case SceneObject::Alignment::BottomLeft:
            offset.x += scaledSize.x * 0.5f;
            break;
        case SceneObject::Alignment::Right:
        case SceneObject::Alignment::TopRight:
        case SceneObject::Alignment::BottomRight:
            offset.x -= scaledSize.x * 0.5f;
            break;
        default:
            break;
    }
    return offset;
}

} // namespace SceneRuntime
