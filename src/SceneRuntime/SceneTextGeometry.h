#pragma once

#include <algorithm>
#include <cctype>
#include <string>

#include <glm/glm.hpp>

#include "SceneObject.h"

namespace SceneRuntime {

inline std::string lowerAsciiCopy(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

inline glm::vec2 textLayerQuadCenterOffset(const SceneObject& obj,
                                           const glm::vec2& scaledSceneSize) {
    if (!obj.textLayer) return glm::vec2(0.0f);

    const std::string horizontal = lowerAsciiCopy(obj.textHorizontalAlign);
    const std::string vertical = lowerAsciiCopy(obj.textVerticalAlign);

    glm::vec2 offset(0.0f);
    if (horizontal == "left") {
        offset.x += scaledSceneSize.x * 0.5f;
    } else if (horizontal == "right") {
        offset.x -= scaledSceneSize.x * 0.5f;
    }

    if (vertical == "top") {
        offset.y += scaledSceneSize.y * 0.5f;
    } else if (vertical == "bottom") {
        offset.y -= scaledSceneSize.y * 0.5f;
    }

    return offset;
}

inline glm::vec2 textLayerExtraPaddingAnchorOffset(const SceneObject& obj,
                                                   float paddingXScene) {
    if (!obj.textLayer || !(paddingXScene > 0.0f)) return glm::vec2(0.0f);

    const std::string horizontal = lowerAsciiCopy(obj.textHorizontalAlign);
    if (horizontal == "left") {
        return glm::vec2(-paddingXScene, 0.0f);
    }
    if (horizontal == "right") {
        return glm::vec2(paddingXScene, 0.0f);
    }
    return glm::vec2(0.0f);
}

} // namespace SceneRuntime
