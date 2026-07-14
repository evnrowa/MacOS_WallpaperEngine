#pragma once

#include <vector>
#include <string>
#include <memory>
#include <cmath>
#include <cstdint>
#include <limits>
#include <glm/glm.hpp>

namespace WallpaperEngine::Data::Model {

/**
 * Bone-constraint data embedded in the MDLS metadata JSON.
 *
 * Wallpaper Engine stores these constraints on the skeleton rather than in
 * an MDLA animation clip.  A puppet can therefore be physically animated
 * even when its scene object has no `animationlayers` entry (486's ahoge is
 * one such asset).  Keep the serialized controls here so the animation
 * controller can run a generic constraint solver without wallpaper-specific
 * object names or ids.
 */
struct PuppetBonePhysics {
    bool springEnabled = false;          // `se`
    bool rigidEnabled = false;           // `re`
    bool rotationEnabled = false;        // `r`
    bool translationEnabled = false;     // `t`
    bool gravityEnabled = false;         // `ge`
    bool limitRotation = false;          // `la`
    bool limitTorque = false;            // `lt`

    glm::bvec3 rotationAxes = glm::bvec3(true);     // `rax/ray/raz`
    glm::bvec3 translationAxes = glm::bvec3(true);  // `tax/tay/taz`
    glm::vec3 gravityDirection = glm::vec3(0.0f, -1.0f, 0.0f); // `gd`
    glm::vec3 minRotation = glm::vec3(-3.14159265f); // `lamin`, radians
    glm::vec3 maxRotation = glm::vec3(3.14159265f);  // `lamax`, radians
    glm::vec3 tipPosition = glm::vec3(0.0f);         // `tp`

    float rotationalStiffness = 0.0f;    // `rs`
    float rotationalFriction = 0.0f;     // `rf`
    float rotationalInertia = 0.0f;      // `ri`
    float translationalStiffness = 0.0f; // `ts`
    float translationalFriction = 0.0f;  // `tf`
    float translationalInertia = 0.0f;   // `ti`
    float maxTranslation = 0.0f;         // `tm`
    float maxTorque = 0.0f;              // `ltmax`
    float tipMass = 0.0f;                // `m`
    float tipSize = 0.0f;                // `s`

    [[nodiscard]] bool enabled() const {
        return (springEnabled || rigidEnabled) &&
               (rotationEnabled || translationEnabled);
    }
};

/**
 * Puppet 骨骼定义
 */
struct PuppetBone {
    int id;
    std::string name;
    int parent;              // -1 表示根骨骼
    // Binary MDLS stores the bind/rest transform as a full matrix. Keep that
    // matrix losslessly: rebuilding it from decomposed TRS drops signed scale,
    // XY rotation and any other non-planar basis terms needed by 3D puppets.
    glm::mat4 localTransform3D = glm::mat4(1.0f);
    bool hasLocalTransform3D = false;
    glm::vec2 position;      // 局部坐标
    float positionZ = 0.0f;
    glm::vec2 rotationXY = glm::vec2(0.0f);
    float rotation;          // 局部旋转（弧度）
    glm::vec2 scale;         // 局部缩放
    float scaleZ = 1.0f;
    float alpha = 1.0f;      // per-bone alpha multiplier for SKINNING_ALPHA
    PuppetBonePhysics physics;
};

/**
 * 顶点骨骼权重
 * 每个顶点可以被最多 4 根骨骼影响
 */
struct VertexWeight {
    int boneIndices[4];      // 骨骼索引，-1 表示无效
    float weights[4];        // 对应权重，总和应为 1.0
    
    VertexWeight() {
        for (int i = 0; i < 4; i++) {
            boneIndices[i] = -1;
            weights[i] = 0.0f;
        }
    }
};

/**
 * 骨骼动画关键帧
 */
struct BoneKeyframe {
    double time;             // 关键帧时间（秒）
    glm::vec2 position;      // 位置
    float positionZ = 0.0f;
    glm::vec2 rotationXY = glm::vec2(0.0f);
    float rotation;          // 旋转
    glm::vec2 scale;         // 缩放
    float scaleZ = 1.0f;
    float alpha = 1.0f;
};

/**
 * 单个骨骼的动画轨道
 */
struct BoneAnimation {
    int id = -1;             // 动画片段 ID
    std::string name;        // 动画片段名称
    int boneId;              // 骨骼 ID
    std::vector<BoneKeyframe> keyframes;
    
    // 获取动画总时长
    double getDuration() const {
        if (keyframes.empty()) return 0.0;
        return keyframes.back().time;
    }
};

/**
 * Puppet 挂点定义
 * 二进制 .mdl 的 MDAT 段会把 attachment 名称映射到某根骨骼上的局部变换。
 */
struct PuppetAttachment {
    int boneId = -1;
    std::string name;
    glm::mat3 localTransform = glm::mat3(1.0f);
    glm::mat4 localTransform3D = glm::mat4(1.0f);
};

/**
 * Puppet mesh vertex (interleaved: position + normal + tangent + texcoord +
 * blend + color).  TANGENT and COLOR are populated when the source format
 * bitmask declares them; otherwise stay at the listed defaults.
 */
struct PuppetMeshVertex {
    glm::vec3 position = glm::vec3(0.0f);
    glm::vec3 normal = glm::vec3(0.0f, 0.0f, 1.0f);
    glm::vec4 tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
    glm::vec2 texCoord = glm::vec2(0.0f);
    uint32_t blendIndices[4] = {0, 0, 0, 0};
    float blendWeights[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec4 color = glm::vec4(1.0f);
};

// One MDLV draw partition. `indexOffset/indexCount` address the canonical
// PuppetMesh::indices array; `sourceId` is the authored palette id retained
// for diagnostics and future material routing. The second source word is
// currently observed as zero and deliberately kept opaque.
struct PuppetMeshSubmesh {
    uint32_t sourceId = 0;
    uint32_t sourceFlags = 0;
    uint32_t indexOffset = 0;
    uint32_t indexCount = 0;
};

// MDLV clipping metadata references submeshes by palette-entry index. A clip
// group first renders `maskSubmeshIndices` through clippingmaskimage4 into a
// screen-space mask, then draws `targetSubmeshIndex` with CLIPPINGTARGET.
struct PuppetMeshClipGroup {
    uint64_t sourceId = 0;
    std::string maskTexture;
    uint32_t flags = 0;
    uint32_t targetSubmeshIndex = 0;
    std::vector<uint32_t> maskSubmeshIndices;
};

/**
 * Puppet mesh data extracted from the MDLV binary.
 */
struct PuppetMesh {
    enum class PrimitiveTopology {
        TriangleList,
        TriangleStrip,
    };

    std::vector<PuppetMeshVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<PuppetMeshSubmesh> submeshes;
    std::vector<PuppetMeshClipGroup> clipGroups;
    PrimitiveTopology topology = PrimitiveTopology::TriangleList;
    bool valid = false;
    // Axis-aligned bounding box of the parsed vertex positions, in
    // mesh-local coordinates (Y-up). Populated at parse time for diagnostics
    // and validation only. An asymmetric center is authored placement data;
    // the renderer must not subtract it from MDLV POSITION.
    glm::vec2 boundsMin = glm::vec2(0.0f);
    glm::vec2 boundsMax = glm::vec2(0.0f);
    [[nodiscard]] glm::vec2 boundsCenter() const {
        return (boundsMin + boundsMax) * 0.5f;
    }
    [[nodiscard]] glm::vec2 boundsSize() const {
        return boundsMax - boundsMin;
    }
};

/**
 * Per-animation playback metadata (mode string parsed from MDLA header).
 *
 * Observed values in WE .mdl files:
 *   "loop"      — fmod time (sawtooth); restart at 0 each cycle
 *   "pingpong"  — bounce: forward then reverse, then forward …
 *   "once"      — clamp at end (no restart)
 *
 * Without this, an animation that ramps from rest→extended (e.g. fantasy
 * FLYING THING wing flap) hard-snaps back to rest at duration boundary
 * because the controller wraps with fmod regardless of authored intent.
 */
enum class PuppetPlaybackMode {
    Loop = 0,      // default: fmod wrap
    PingPong = 1,  // bounce: triangle wave time
    Once = 2,      // clamp: stay at last keyframe
};

struct PuppetAnimationMeta {
    int animationId = -1;
    std::string modeString;
    PuppetPlaybackMode mode = PuppetPlaybackMode::Loop;
    float fps = 0.0f;
    uint32_t frameCount = 0;

    [[nodiscard]] double frameDuration() const {
        return std::isfinite(fps) && fps > 0.0f
            ? static_cast<double>(1.0f / fps)
            : 0.0;
    }

    [[nodiscard]] double duration() const {
        return frameCount > 0 && std::isfinite(fps) && fps > 0.0f
            ? static_cast<double>(static_cast<float>(frameCount) / fps)
            : 0.0;
    }
};

/**
 * Puppet 完整数据
 * 包含骨骼结构、权重和动画数据
 */
struct PuppetData {
    std::string sourceFilename;               // populated by loader (e.g., "models/身体_puppet.mdl") — used by SCENE_PUPPET_FREEZE_NAME diagnostic env
    std::vector<PuppetBone> bones;
    std::vector<VertexWeight> vertexWeights;  // legacy 4-corner fallback
    std::vector<BoneAnimation> animations;    // 动画轨道列表
    std::vector<PuppetAnimationMeta> animationMetadata;
    std::vector<PuppetAttachment> attachments;
    PuppetMesh mesh;                          // subdivided puppet mesh

    [[nodiscard]] bool uses3DBoneTransforms() const {
        constexpr float kEpsilon = 0.0001f;
        const auto nonDefaultPose = [](float z, const glm::vec2& rotationXY,
                                       float scaleZ) {
            constexpr float kTwoPi = 6.28318530717958647692f;
            return std::abs(z) > kEpsilon ||
                   std::abs(std::remainder(rotationXY.x, kTwoPi)) > kEpsilon ||
                   std::abs(std::remainder(rotationXY.y, kTwoPi)) > kEpsilon ||
                   std::abs(scaleZ - 1.0f) > kEpsilon;
        };
        const auto nonPlanarMatrix = [](const glm::mat4& matrix) {
            return std::abs(matrix[0][2]) > kEpsilon ||
                   std::abs(matrix[1][2]) > kEpsilon ||
                   std::abs(matrix[2][0]) > kEpsilon ||
                   std::abs(matrix[2][1]) > kEpsilon ||
                   std::abs(matrix[3][2]) > kEpsilon ||
                   std::abs(matrix[2][2] - 1.0f) > kEpsilon;
        };
        for (const auto& bone : bones) {
            if (nonDefaultPose(bone.positionZ, bone.rotationXY, bone.scaleZ) ||
                (bone.hasLocalTransform3D && nonPlanarMatrix(bone.localTransform3D))) {
                return true;
            }
        }
        for (const auto& animation : animations) {
            for (const auto& keyframe : animation.keyframes) {
                if (nonDefaultPose(keyframe.positionZ, keyframe.rotationXY,
                                   keyframe.scaleZ)) {
                    return true;
                }
            }
        }
        return false;
    }

    [[nodiscard]] bool usesBoneAlpha() const {
        constexpr float kEpsilon = 0.0001f;
        for (const auto& bone : bones) {
            if (std::abs(bone.alpha - 1.0f) > kEpsilon) return true;
        }
        for (const auto& anim : animations) {
            for (const auto& kf : anim.keyframes) {
                if (std::abs(kf.alpha - 1.0f) > kEpsilon) return true;
            }
        }
        return false;
    }

    [[nodiscard]] bool usesBonePhysics() const {
        for (const auto& bone : bones) {
            if (bone.physics.enabled()) return true;
        }
        return false;
    }
    
    // 获取最长动画时长
    double getMaxDuration() const {
        double maxDuration = 0.0;
        for (const auto& anim : animations) {
            maxDuration = std::max(maxDuration, anim.getDuration());
        }
        return maxDuration;
    }
    
    // 根据 ID 查找骨骼
    const PuppetBone* findBone(int id) const {
        for (const auto& bone : bones) {
            if (bone.id == id) return &bone;
        }
        return nullptr;
    }

    const BoneAnimation* findAnimationTrack(int animationId, int boneId) const {
        for (const auto& anim : animations) {
            if (anim.id == animationId && anim.boneId == boneId) return &anim;
        }
        return nullptr;
    }

    const PuppetAnimationMeta* findAnimationMetadata(int animationId) const {
        for (const auto& meta : animationMetadata) {
            if (meta.animationId == animationId) return &meta;
        }
        return nullptr;
    }

    double getAnimationDuration(int animationId) const {
        if (const PuppetAnimationMeta* meta = findAnimationMetadata(animationId)) {
            const double metadataDuration = meta->duration();
            if (metadataDuration > 0.0) return metadataDuration;
        }
        double maxDuration = 0.0;
        for (const auto& anim : animations) {
            if (anim.id != animationId) continue;
            maxDuration = std::max(maxDuration, anim.getDuration());
        }
        return maxDuration;
    }

    double getAnimationFPS(int animationId) const {
        if (const PuppetAnimationMeta* meta = findAnimationMetadata(animationId)) {
            if (std::isfinite(meta->fps) && meta->fps > 0.0f) {
                return static_cast<double>(meta->fps);
            }
        }
        for (const auto& anim : animations) {
            if (anim.id != animationId || anim.keyframes.size() < 2) continue;
            const double step = anim.keyframes[1].time - anim.keyframes[0].time;
            if (std::isfinite(step) && step > 0.0) return 1.0 / step;
        }
        return 0.0;
    }

    uint32_t getAnimationFrameCount(int animationId) const {
        if (const PuppetAnimationMeta* meta = findAnimationMetadata(animationId)) {
            if (meta->frameCount > 0) return meta->frameCount;
        }
        size_t maxFrameCount = 0;
        for (const auto& anim : animations) {
            if (anim.id != animationId) continue;
            maxFrameCount = std::max(maxFrameCount, anim.keyframes.size());
        }
        return static_cast<uint32_t>(std::min<size_t>(
            maxFrameCount,
            std::numeric_limits<uint32_t>::max()));
    }

    PuppetPlaybackMode getAnimationPlaybackMode(int animationId) const {
        if (const PuppetAnimationMeta* meta = findAnimationMetadata(animationId)) return meta->mode;
        return PuppetPlaybackMode::Loop;
    }

    const PuppetAttachment* findAttachment(const std::string& name) const {
        for (const auto& attachment : attachments) {
            if (attachment.name == name) return &attachment;
        }
        return nullptr;
    }
};

using PuppetDataUniquePtr = std::unique_ptr<PuppetData>;

} // namespace WallpaperEngine::Data::Model
