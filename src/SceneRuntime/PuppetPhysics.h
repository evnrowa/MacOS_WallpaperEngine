#pragma once

#include "WallpaperEngine/Data/Model/PuppetData.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include <glm/glm.hpp>

namespace WallpaperEngine::SceneRuntime {

/**
 * Stateful 2D bone-constraint solver for Wallpaper Engine puppet metadata.
 *
 * The serialized constraint acts on a virtual tip attached to each simulated
 * bone.  The tip is integrated in scene/world space, which is important: an
 * otherwise static puppet bone must still lag and spring when the containing
 * image layer or one of its scene parents moves.  The solver returns local Z
 * rotation offsets; the animation controller remains the sole owner of final
 * bone pose composition and GPU skin matrices.
 */
class PuppetPhysicsSolver {
public:
    void reset(const Data::Model::PuppetData* puppet,
               const std::vector<glm::mat3>& restBoneWorld) {
        m_puppet = puppet;
        m_states.clear();
        m_tipLocal.clear();
        m_rotationOffsets.clear();
        m_active = false;

        if (!m_puppet) return;
        const size_t count = m_puppet->bones.size();
        m_states.resize(count);
        m_tipLocal.resize(count, glm::vec2(1.0f, 0.0f));
        m_rotationOffsets.resize(count, 0.0f);

        for (size_t i = 0; i < count; ++i) {
            const auto& bone = m_puppet->bones[i];
            if (!bone.physics.enabled()) continue;
            m_active = true;

            glm::vec2 tipWorld(bone.physics.tipPosition.x,
                               bone.physics.tipPosition.y);
            bool hasSerializedTip = std::isfinite(tipWorld.x) &&
                                    std::isfinite(tipWorld.y) &&
                                    glm::dot(tipWorld, tipWorld) > 1.0e-6f;
            if (!hasSerializedTip) {
                // The editor normally serializes `tp`.  Retain a structural
                // fallback for older puppets: use the first direct child as
                // the virtual tip, or a short +X segment for a leaf.
                for (size_t child = 0; child < count; ++child) {
                    if (m_puppet->bones[child].parent != static_cast<int>(i) ||
                        child >= restBoneWorld.size()) {
                        continue;
                    }
                    tipWorld = glm::vec2(restBoneWorld[child][2]);
                    hasSerializedTip = true;
                    break;
                }
            }

            if (i < restBoneWorld.size()) {
                const glm::mat3 inv = glm::inverse(restBoneWorld[i]);
                const glm::vec3 local = inv * glm::vec3(tipWorld, 1.0f);
                if (std::isfinite(local.x) && std::isfinite(local.y) &&
                    glm::dot(glm::vec2(local), glm::vec2(local)) > 1.0e-6f) {
                    m_tipLocal[i] = glm::vec2(local);
                    continue;
                }
            }
            m_tipLocal[i] = glm::vec2(
                bone.physics.tipSize > 0.0f ? bone.physics.tipSize : 64.0f,
                0.0f);
        }
    }

    [[nodiscard]] bool active() const { return m_active; }
    [[nodiscard]] const std::vector<float>& rotationOffsets() const {
        return m_rotationOffsets;
    }

    void advance(double deltaTime,
                 const glm::mat3& objectWorld,
                 const std::vector<glm::mat3>& targetLocalTransforms) {
        if (!m_active || !m_puppet || targetLocalTransforms.empty()) return;
        if (!(deltaTime > 0.0) || !std::isfinite(deltaTime)) return;

        const float dt = std::clamp(static_cast<float>(deltaTime),
                                    1.0f / 240.0f, 1.0f / 15.0f);
        const size_t count = std::min(m_puppet->bones.size(),
                                      targetLocalTransforms.size());
        std::vector<glm::mat3> simulatedWorld(count, glm::mat3(1.0f));

        for (size_t i = 0; i < count; ++i) {
            const auto& bone = m_puppet->bones[i];
            const int parent = bone.parent;
            const glm::mat3 parentWorld =
                parent >= 0 && parent < static_cast<int>(i)
                    ? simulatedWorld[static_cast<size_t>(parent)]
                    : objectWorld;
            const glm::mat3 targetWorld = parentWorld * targetLocalTransforms[i];

            float rotationOffset = 0.0f;
            if (bone.physics.enabled() && bone.physics.rotationEnabled &&
                bone.physics.rotationAxes.z) {
                const glm::vec2 pivot(targetWorld[2]);
                const glm::vec3 desiredTip3 =
                    targetWorld * glm::vec3(m_tipLocal[i], 1.0f);
                const glm::vec2 desiredTip(desiredTip3);
                const glm::vec2 desiredVector = desiredTip - pivot;
                const float segmentLength = glm::length(desiredVector);

                if (segmentLength > 1.0e-4f && std::isfinite(segmentLength)) {
                    State& state = m_states[i];
                    if (!state.initialized ||
                        !std::isfinite(state.tip.x) || !std::isfinite(state.tip.y)) {
                        state.tip = desiredTip;
                        state.previousTip = desiredTip;
                        state.initialized = true;
                    }

                    // Verlet integration preserves world-space inertia when
                    // the parent/image anchor moves.  Serialized editor values
                    // are percentages rather than SI coefficients; the scales
                    // below map their common 0..100/0..300 range to stable
                    // per-second damping and spring response.
                    const float friction = std::max(0.0f,
                        bone.physics.rotationalFriction);
                    const float damping = std::exp(-friction * dt * 0.10f);
                    const float inertia = std::max(0.0f,
                        bone.physics.rotationalInertia);
                    const float inertialCarry = 1.0f / (1.0f + inertia * 0.01f);
                    glm::vec2 velocity = (state.tip - state.previousTip) *
                                         damping * inertialCarry;
                    glm::vec2 predicted = state.tip + velocity;

                    if (bone.physics.springEnabled) {
                        const float stiffness = std::max(0.0f,
                            bone.physics.rotationalStiffness);
                        const float response = 1.0f -
                            std::exp(-stiffness * dt * 0.02f);
                        predicted += (desiredTip - predicted) *
                                     std::clamp(response, 0.0f, 1.0f);
                    }

                    if (bone.physics.gravityEnabled) {
                        glm::vec2 gravity(bone.physics.gravityDirection.x,
                                          bone.physics.gravityDirection.y);
                        const float gravityLength = glm::length(gravity);
                        if (gravityLength > 1.0e-5f) {
                            gravity /= gravityLength;
                            const float mass = std::max(1.0f,
                                bone.physics.tipMass);
                            predicted += gravity * (mass * 0.02f) * dt * dt;
                        }
                    }

                    glm::vec2 physicalVector = predicted - pivot;
                    const float physicalLength = glm::length(physicalVector);
                    if (physicalLength <= 1.0e-5f || !std::isfinite(physicalLength)) {
                        physicalVector = desiredVector;
                    } else {
                        physicalVector *= segmentLength / physicalLength;
                    }

                    state.previousTip = state.tip;
                    state.tip = pivot + physicalVector;

                    const float desiredAngle = std::atan2(desiredVector.y,
                                                          desiredVector.x);
                    const float physicalAngle = std::atan2(physicalVector.y,
                                                           physicalVector.x);
                    rotationOffset = wrapAngle(physicalAngle - desiredAngle);
                    if (bone.physics.limitRotation) {
                        rotationOffset = std::clamp(
                            rotationOffset,
                            bone.physics.minRotation.z,
                            bone.physics.maxRotation.z);
                    }
                }
            }

            m_rotationOffsets[i] = rotationOffset;
            simulatedWorld[i] = parentWorld *
                withAdditionalRotation(targetLocalTransforms[i], rotationOffset);
        }
    }

private:
    struct State {
        bool initialized = false;
        glm::vec2 tip = glm::vec2(0.0f);
        glm::vec2 previousTip = glm::vec2(0.0f);
    };

    static float wrapAngle(float angle) {
        constexpr float twoPi = 6.28318530717958647692f;
        return std::remainder(angle, twoPi);
    }

    static glm::mat3 withAdditionalRotation(const glm::mat3& local,
                                            float offset) {
        if (std::abs(offset) <= 1.0e-7f) return local;
        const glm::vec2 position(local[2]);
        float sx = glm::length(glm::vec2(local[0]));
        float sy = glm::length(glm::vec2(local[1]));
        if (sx <= 1.0e-7f) sx = 1.0f;
        if (sy <= 1.0e-7f) sy = 1.0f;
        const float determinant = local[0][0] * local[1][1] -
                                  local[1][0] * local[0][1];
        if (determinant < 0.0f) sx = -sx;
        const float rotation = std::atan2(local[0][1], local[0][0]) + offset;
        const float c = std::cos(rotation);
        const float s = std::sin(rotation);
        glm::mat3 result(1.0f);
        result[0][0] = sx * c;
        result[0][1] = sx * s;
        result[1][0] = -sy * s;
        result[1][1] = sy * c;
        result[2][0] = position.x;
        result[2][1] = position.y;
        return result;
    }

    const Data::Model::PuppetData* m_puppet = nullptr;
    bool m_active = false;
    std::vector<State> m_states;
    std::vector<glm::vec2> m_tipLocal;
    std::vector<float> m_rotationOffsets;
};

} // namespace WallpaperEngine::SceneRuntime
