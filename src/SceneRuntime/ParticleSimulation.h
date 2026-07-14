#pragma once

#include <algorithm>
#include <cmath>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace SceneRuntime {

// Result of Wallpaper Engine's movement operator for one simulation step.
// Position and velocity deliberately use two different velocities: the
// original runtime integrates position with the gravity-accelerated velocity,
// then applies drag to produce the velocity stored for the next step.
struct ParticleMovementStep {
    glm::vec3 positionDelta{0.0f};
    glm::vec3 velocity{0.0f};
};

// Particle-definition flag bit 0 selects WE's world-space simulation family.
// Its movement operator runs after object transform has already been baked into
// particle state, so our object-local state must receive the inverse R*S value.
// Ordinary flag-0 systems keep movement in the particle-local authored frame;
// their draw transform is intentionally allowed to rotate, scale, and reflect
// the acceleration with the rest of the system.
inline glm::vec3 particleAuthoredAccelerationToLocal(
    const glm::vec3& authoredAcceleration,
    const glm::vec3& objectAnglesRad,
    const glm::vec3& objectScale,
    bool worldSpaceSimulation) {
    if (!worldSpaceSimulation) {
        return authoredAcceleration;
    }

    glm::mat4 rotation(1.0f);
    rotation = glm::rotate(rotation, objectAnglesRad.z, glm::vec3(0.0f, 0.0f, 1.0f));
    rotation = glm::rotate(rotation, objectAnglesRad.y, glm::vec3(0.0f, 1.0f, 0.0f));
    rotation = glm::rotate(rotation, objectAnglesRad.x, glm::vec3(1.0f, 0.0f, 0.0f));

    const glm::vec3 unrotated =
        glm::transpose(glm::mat3(rotation)) * authoredAcceleration;
    constexpr float kMinimumScale = 1.0e-6f;
    return glm::vec3(
        std::abs(objectScale.x) > kMinimumScale
            ? unrotated.x / objectScale.x : 0.0f,
        std::abs(objectScale.y) > kMinimumScale
            ? unrotated.y / objectScale.y : 0.0f,
        std::abs(objectScale.z) > kMinimumScale
            ? unrotated.z / objectScale.z : 0.0f);
}

inline ParticleMovementStep advanceParticleMovementWE(
    const glm::vec3& velocity,
    const glm::vec3& gravity,
    float drag,
    float speedMultiplier,
    float simulationDt,
    float dragDt) {
    const float speed = std::max(0.0f, speedMultiplier);
    const glm::vec3 acceleratedVelocity =
        velocity + gravity * speed * simulationDt;
    const float dragStep = std::clamp(
        drag * speed * dragDt, 0.0f, 0.99999988f);

    ParticleMovementStep step;
    step.positionDelta = acceleratedVelocity * simulationDt;
    step.velocity = acceleratedVelocity * (1.0f - dragStep);
    return step;
}

// Age-addressable form of the zero-force/zero-drag movement family. Once the
// spawn-time random initializers have selected an initial velocity, the path is
// immutable and does not need temporal integration.
inline glm::vec3 particleLinearPositionAtAge(
    const glm::vec3& spawnPosition,
    const glm::vec3& initialVelocity,
    float age) {
    return spawnPosition + initialVelocity * std::max(0.0f, age);
}

inline float wrapParticleAngle(float angle) {
    constexpr float kPi = 3.14159265359f;
    constexpr float kTwoPi = 6.28318530718f;
    while (angle > kPi) angle -= kTwoPi;
    while (angle < -kPi) angle += kTwoPi;
    return angle;
}

inline glm::vec3 particleConstantAngularRotationAtAge(
    const glm::vec3& initialRotation,
    const glm::vec3& angularVelocity,
    float age,
    bool wrapAngles) {
    glm::vec3 rotation =
        initialRotation + angularVelocity * std::max(0.0f, age);
    if (wrapAngles) {
        rotation.x = wrapParticleAngle(rotation.x);
        rotation.y = wrapParticleAngle(rotation.y);
        rotation.z = wrapParticleAngle(rotation.z);
    }
    return rotation;
}

} // namespace SceneRuntime
