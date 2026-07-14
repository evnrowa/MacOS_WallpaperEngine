#pragma once

#include "WallpaperEngine/Data/Model/PuppetData.h"
#include "SceneRuntime/PuppetPhysics.h"
#include "SceneRuntime/PuppetAnimationClockPolicy.h"
#include "SceneRuntime/PuppetLayerBlendPolicy.h"
#include "SceneRuntime/SceneObject.h"
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace WallpaperEngine::SceneRuntime {

/**
 * Puppet 动画控制器
 * 负责管理骨骼动画的播放、混合和变换计算
 */
class PuppetAnimationController {
public:
    PuppetAnimationController();
    ~PuppetAnimationController();
    
    /**
     * 加载 puppet 数据
     */
    void loadPuppet(std::shared_ptr<Data::Model::PuppetData> data);
    
    /**
     * 设置动画层
     * @param layers ImageAnimationLayer 列表
     */
    void setAnimationLayers(const std::vector<::SceneRuntime::SceneObject::PuppetAnimationLayer>& layers);
    
    /**
     * 更新动画
     * @param deltaTime 帧时间增量（秒）
     */
    void update(double deltaTime);

    /**
     * Apply serialized MDLS bone constraints after scene transforms have been
     * evaluated for the frame. `objectWorld` is the puppet image layer's 2D
     * world matrix, allowing static bone chains to react to parent motion.
     */
    void updatePhysics(double deltaTime, const glm::mat3& objectWorld);
    
    /**
     * 获取骨骼变换矩阵
     * @return 骨骼变换矩阵数组（3x3，用于 2D 变换）
     */
    std::vector<glm::mat3> getBoneTransforms() const;
    std::vector<glm::mat4> getBoneTransformsAsMat4() const;
    const std::vector<glm::mat4>& getBoneTransformsAsMat4Ref() const;
    const std::vector<glm::mat4>& getPreviousBoneTransformsAsMat4Ref() const;
    std::vector<glm::mat4> getBoneTransforms3D() const;
    const std::vector<glm::mat4>& getBoneTransforms3DRef() const;
    const std::vector<glm::mat4>& getPreviousBoneTransforms3DRef() const;
    std::vector<float> getBoneAlphas() const;
    std::vector<glm::mat3> getRestBoneWorldTransforms() const;
    std::vector<glm::mat4> getRestBoneWorldTransforms3D() const;
    // Bone world transforms captured at the first update (or loadPuppet),
    // representing the pose the mesh was authored in.  Used as the inverse
    // bind matrices for skinning so skinned vertices at rest equal the mesh
    // vertices (identity skinning), and motion grows naturally from there.
    const std::vector<glm::mat3>& getInitialBoneWorldTransforms() const { return m_initialBoneWorld; }
    const std::vector<glm::mat4>& getInitialBoneWorldTransforms3D() const { return m_initialBoneWorld3D; }
    const std::vector<glm::mat4>& getInitialBoneWorldInverse3D() const { return m_initialBoneWorldInverse3D; }
    const std::vector<glm::mat4>& getInitialBoneWorldTransformsAsMat4() const { return m_initialBoneWorldAsMat4; }
    const std::vector<glm::mat4>& getInitialBoneWorldInverseAsMat4() const { return m_initialBoneWorldInverseAsMat4; }
    const std::vector<glm::mat4>& getRestBoneWorldTransforms3DRef() const { return m_restBoneWorld3D; }
    const std::vector<glm::mat4>& getRestBoneWorldInverse3D() const { return m_restBoneWorldInverse3D; }
    const std::vector<glm::mat4>& getRestBoneWorldTransformsAsMat4() const { return m_restBoneWorldAsMat4; }
    const std::vector<glm::mat4>& getRestBoneWorldInverseAsMat4() const { return m_restBoneWorldInverseAsMat4; }
    std::optional<glm::mat3> getAttachmentTransform(const std::string& name) const;
    std::optional<glm::mat4> getAttachmentTransform3D(const std::string& name) const;
    std::optional<glm::mat4> getPreviousAttachmentTransform3D(const std::string& name) const;
    std::optional<glm::mat4> getRestAttachmentTransform3D(const std::string& name) const;
    bool uses3DBoneTransforms() const;
    
    /**
     * 获取顶点权重数据
     */
    const std::vector<Data::Model::VertexWeight>& getVertexWeights() const;

    /**
     * 获取 puppet mesh（细分网格数据）
     */
    const Data::Model::PuppetMesh& getPuppetMesh() const;
    bool usesBoneAlpha() const;
    bool usesBonePhysics() const;
    size_t physicsBoneCount() const;

    /**
     * Maximum |translation| component across all keyframes of all bones,
     * relative to each bone's rest position.  Used by the renderer to pad
     * the puppet albedo RT so animations that translate bones beyond the
     * texture bounds (e.g. fantasy SHIP swaying past its 87×78 envelope)
     * don't clip against the RT edges.  Returns (0,0) before the puppet is
     * loaded.
     */
    glm::vec2 getAnimationExtent() const { return m_animationExtent; }
    
    /**
     * 是否有效（已加载 puppet）
     */
    bool isValid() const { return m_puppet != nullptr; }
    double animationDuration(int animationId) const;
    double animationFPS(int animationId) const;
    uint32_t animationFrameCount(int animationId) const;
    Data::Model::PuppetPlaybackMode animationPlaybackMode(int animationId) const;
    
private:
    std::shared_ptr<Data::Model::PuppetData> m_puppet;

    struct BonePose {
        glm::vec2 position = glm::vec2(0.0f);
        float positionZ = 0.0f;
        glm::vec2 rotationXY = glm::vec2(0.0f);
        float rotation = 0.0f;
        glm::vec2 scale = glm::vec2(1.0f);
        float scaleZ = 1.0f;
        float alpha = 1.0f;
    };
    
    struct AnimationLayer {
        int id = -1;
        std::string name;
        int animationId;        // 动画 ID
        float rate;             // 播放速率
        float blend;            // 混合权重
        bool visible;           // 是否可见
        bool additive = false;
        bool blendIn = false;
        bool blendOut = false;
        float blendTime = 0.0f;
        mutable PuppetLayerBlendRuntimeState blendRuntime;
        float initialProgress = 0.0f;
        double time = 0.0;      // wallpaper64 +252：当前采样时间（秒）
        double sampleTime = 0.0;
        double duration = 0.0;
        double fps = 0.0;
        uint32_t frameCount = 0;
        bool reversed = false;
        bool ended = false;
        uint64_t seekRevision = 0;
        bool externallyDrivenClock = false;
        std::optional<double> pendingTime;
        bool pendingTimeDiscontinuous = false;
        Data::Model::PuppetPlaybackMode playbackMode = Data::Model::PuppetPlaybackMode::Loop;
        std::vector<const Data::Model::BoneAnimation*> tracksByBone;
        std::vector<BonePose> baselinePoses;
    };
    
    std::vector<AnimationLayer> m_layers;
    std::vector<glm::mat3> m_initialBoneWorld;
    std::vector<glm::mat4> m_initialBoneWorld3D;
    std::vector<glm::mat4> m_initialBoneWorldInverse3D;
    std::vector<glm::mat4> m_initialBoneWorldAsMat4;
    std::vector<glm::mat4> m_initialBoneWorldInverseAsMat4;
    std::vector<BonePose> m_restPoses;
    std::vector<glm::mat3> m_restBoneWorld;
    std::vector<glm::mat4> m_restBoneWorld3D;
    std::vector<glm::mat4> m_restBoneWorldInverse3D;
    std::vector<glm::mat4> m_restBoneWorldAsMat4;
    std::vector<glm::mat4> m_restBoneWorldInverseAsMat4;
    mutable std::vector<glm::mat3> m_currentBoneWorld;
    mutable std::vector<glm::mat4> m_currentBoneWorldAsMat4;
    mutable std::vector<glm::mat4> m_currentBoneWorld3D;
    mutable bool m_currentBoneWorldValid = false;
    std::vector<glm::mat4> m_previousBoneWorldAsMat4;
    std::vector<glm::mat4> m_previousBoneWorld3D;
    bool m_previousBoneWorldValid = false;
    bool m_initialCaptured = false;
    bool m_usesBoneAlpha = false;
    bool m_uses3DBoneTransforms = false;
    glm::vec2 m_animationExtent = glm::vec2(0.0f);
    PuppetPhysicsSolver m_physics;
    uint64_t m_physicsFrame = 0;

    // 计算单个骨骼在指定时间的变换
    BonePose interpolateBone(int boneId, int animationId, double time) const;
    BonePose interpolateTrackPose(int boneId, const Data::Model::BoneAnimation* track, double time) const;
    
    // 从关键帧插值
    Data::Model::BoneKeyframe interpolateKeyframes(
        const std::vector<Data::Model::BoneKeyframe>& keyframes,
        double time) const;
    
    // 混合多层动画
    BonePose blendBonePose(int boneId) const;
    glm::mat3 blendBoneTransforms(int boneId) const;
    glm::mat4 blendBoneTransforms3D(int boneId) const;
    
    // 批量计算骨骼的世界变换（考虑父骨骼）。这两个 helper 对父链
    // 做 memoization 和 cycle guard；不要再对每根骨骼单独无保护地递归。
    std::vector<glm::mat3> calculateWorldTransforms(const std::vector<glm::mat3>& localTransforms) const;
    std::vector<glm::mat4> calculateWorldTransforms3D(const std::vector<glm::mat4>& localTransforms) const;
    
    // 从 TRS 创建 mat3
    glm::mat3 createTransform(const glm::vec2& translation, float rotation, const glm::vec2& scale) const;
    glm::mat4 createTransform3D(const BonePose& pose) const;
    BonePose restPose(int boneId) const;
    const Data::Model::BoneAnimation* trackForLayerBone(const AnimationLayer& layer, int boneId) const;
    void rebuildStaticPoseCaches();
    void rebuildLayerCaches(AnimationLayer& layer) const;
    void invalidateCurrentPoseCache();
    void rebuildCurrentPoseCache() const;
    static glm::mat4 mat3ToMat4(const glm::mat3& m);
    static float wrapAngle(float angle);
    static float shortestAngleDelta(float from, float to);
    static float blendAngleSums(float rest, float sinSum, float cosSum, float totalWeight);
    static float effectiveLayerBlend(const AnimationLayer& layer);
};

} // namespace WallpaperEngine::SceneRuntime
