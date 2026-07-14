#pragma once

#include <algorithm>
#include <cmath>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "SceneSpaceUtils.h"

namespace SceneRuntime {

// Wallpaper Engine has two distinct particle camera paths. Ordinary particle
// systems are rendered in the scene's centered orthographic space, while the
// rainperspective/snowperspective presets use a fixed reversed-Z perspective
// camera. Keeping this construction in one place is important: the particle
// vertex diagnostic, the fallback renderer and the WE shader path must all see
// exactly the same model/MVP/eye tuple.
struct ParticleProjectionParams {
    bool perspective = false;
    bool useCenteredTrailEye = false;
    // Particle roots consume the raw WE scene origin in both perspective and
    // orthographic camera paths. Node-rooted children arrive through the
    // renderer's aspect-fitted centered/Y-up working space. Keep the selected
    // domain explicit instead of guessing from the numeric origin.
    bool authoredOriginIsWorldSceneSpace = true;

    glm::vec2 renderResolution{1.0f};
    glm::vec2 particleViewportOrtho{1.0f};
    glm::vec2 sceneOrthoSize{1.0f};

    // WE root-particle captures use the raw authored scene origin (for a
    // 3840x2160 scene, the center is 1920,1080). Node-rooted paths use the
    // already centered origin instead.
    glm::vec3 authoredOrigin{0.0f};
    glm::vec2 centeredOrigin{0.0f};
    // Root parallax is propagated by LayerEvaluator in screen-Y-down space.
    // buildParticleProjectionFrame owns the one conversion into the particle
    // model's scene/world Y-up space.
    glm::vec2 screenParallaxShift{0.0f};
    glm::vec3 anglesRad{0.0f};
    glm::vec3 scale{1.0f};

    float perspectiveFovDegrees = 95.0f;
    float orthographicFar = 10000.0f;
    glm::vec3 sceneEye{0.0f};
};

struct ParticleProjectionFrame {
    glm::mat4 model{1.0f};
    glm::mat4 modelNoParallax{1.0f};
    glm::mat4 mvp{1.0f};
    glm::mat4 modelInv{1.0f};
    glm::vec3 eye{0.0f};
    float perspectiveEyeDistance = 0.0f;
};

inline glm::mat4 particleObjectModel(const glm::vec3& origin,
                                     const glm::vec3& anglesRad,
                                     const glm::vec3& scale) {
    glm::mat4 model(1.0f);
    model = glm::translate(model, origin);
    model = glm::rotate(model, anglesRad.z, glm::vec3(0.0f, 0.0f, 1.0f));
    model = glm::rotate(model, anglesRad.y, glm::vec3(0.0f, 1.0f, 0.0f));
    model = glm::rotate(model, anglesRad.x, glm::vec3(1.0f, 0.0f, 0.0f));
    return glm::scale(model, scale);
}

inline ParticleProjectionFrame buildParticleProjectionFrame(
    const ParticleProjectionParams& params) {
    ParticleProjectionFrame frame;
    const glm::vec2 sceneCenter = params.sceneOrthoSize * 0.5f;
    // WE's particle shaders receive a raw scene-space model. Particle roots
    // already arrive in that domain (Amiya EID2102 and Miku fog). Node-rooted
    // children use the renderer's centered/Y-up space (Amiya EID2181), so only
    // that path is reconstructed here. Converting once keeps MVP,
    // inverse-model and billboard eye aligned.
    const glm::vec3 worldOriginNoParallax = params.authoredOriginIsWorldSceneSpace
        ? params.authoredOrigin
        : glm::vec3(
              sceneCenter.x + params.centeredOrigin.x,
              sceneCenter.y - params.centeredOrigin.y,
              params.authoredOrigin.z);
    const glm::vec2 centeredParallaxShift =
        screenDeltaToCentered(params.screenParallaxShift);
    const glm::vec3 worldOriginWithParallax =
        worldOriginNoParallax + glm::vec3(centeredParallaxShift, 0.0f);

    if (params.perspective) {
        frame.model = particleObjectModel(
            worldOriginWithParallax, params.anglesRad, params.scale);
        frame.modelNoParallax =
            particleObjectModel(worldOriginNoParallax, params.anglesRad, params.scale);

        const float fovRadians = glm::radians(
            std::clamp(params.perspectiveFovDegrees, 1.0f, 179.0f));
        const float cotHalfFov = 1.0f / std::tan(0.5f * fovRadians);
        frame.perspectiveEyeDistance =
            std::max(1.0f, sceneCenter.y * cotHalfFov);
        const float aspect =
            std::max(params.renderResolution.x, 1.0f) /
            std::max(params.renderResolution.y, 1.0f);

        // Recovered from Amiya EID2161. The Windows renderer uses an RH,
        // zero-to-one, reversed-Z projection with fixed particle clip planes
        // near=5 and far=15000. For 3840x2160, FOV=95 and a 3024x1898 target,
        // this reproduces the captured projection-view rows exactly:
        //   [0.575131, 0, 0, -1104.252]
        //   [0, 0.916332, 0, -989.638]
        //   [0, 0, 0.000333444, 4.671678]
        //   [0, 0, -1, 989.638]
        constexpr float kParticleNear = 5.0f;
        constexpr float kParticleFar = 15000.0f;
        const float depthDenom = kParticleFar - kParticleNear;
        glm::mat4 projection(0.0f);
        projection[0][0] = cotHalfFov / aspect;
        projection[1][1] = cotHalfFov;
        projection[2][2] = kParticleNear / depthDenom;
        projection[3][2] = (kParticleNear * kParticleFar) / depthDenom;
        projection[2][3] = -1.0f;

        const glm::mat4 view = glm::translate(
            glm::mat4(1.0f),
            glm::vec3(-sceneCenter.x, -sceneCenter.y, -frame.perspectiveEyeDistance));
        frame.mvp = projection * view * frame.model;

        // g_EyePosition is a billboard/trail construction input and is not the
        // perspective projection's eye distance. EID2161 records the canonical
        // scene-centred (1920,1080,2000) value.
        frame.eye = glm::vec3(sceneCenter.x, sceneCenter.y, 2000.0f);
    } else {
        frame.model = particleObjectModel(
            worldOriginWithParallax, params.anglesRad, params.scale);
        frame.modelNoParallax =
            particleObjectModel(worldOriginNoParallax, params.anglesRad, params.scale);

        // Recovered from Amiya EID2181. Ordinary particles use a raw scene-space
        // model, a center-translating view, and a left-handed zero-to-one ortho
        // depth range [-1500,2500]. Keeping the old centered model happened to
        // preserve much of clip XY, but made modelInv/g_EyePosition inconsistent
        // and caused SpriteTrail geometry to pop and stretch incorrectly.
        constexpr float kParticleOrthoNear = -1500.0f;
        constexpr float kParticleOrthoFar = 2500.0f;
        glm::mat4 projection(1.0f);
        projection[0][0] = 2.0f / std::max(params.particleViewportOrtho.x, 1.0f);
        projection[1][1] = 2.0f / std::max(params.particleViewportOrtho.y, 1.0f);
        projection[2][2] = 1.0f / (kParticleOrthoFar - kParticleOrthoNear);
        projection[3][2] = -kParticleOrthoNear /
            (kParticleOrthoFar - kParticleOrthoNear);
        const glm::mat4 view = glm::translate(
            glm::mat4(1.0f), glm::vec3(-sceneCenter.x, -sceneCenter.y, 0.0f));
        frame.mvp = projection * view * frame.model;
        frame.eye = glm::vec3(sceneCenter.x, sceneCenter.y, 2000.0f);
    }

    frame.modelInv = glm::inverse(
        params.useCenteredTrailEye && !params.perspective
            ? frame.modelNoParallax
            : frame.model);
    return frame;
}

} // namespace SceneRuntime
