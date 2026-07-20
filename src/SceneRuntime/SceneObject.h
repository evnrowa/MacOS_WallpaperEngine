#pragma once

#include <array>
#include <map>
#include <optional>
#include <string>
#include <vector>
#include <memory>
#include <cstdint>

#include <glm/glm.hpp>

#include "SceneAnimation.h"
#include "ScenePass.h"
#include "SceneTimeStage.h"
#include "WallpaperEngine/Data/Model/UserSetting.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

// Forward declaration for Puppet support
namespace WallpaperEngine::SceneRuntime {
class PuppetAnimationController;
}

namespace SceneRuntime {

struct PuppetEffectRuntimePlan;
struct PuppetSparseEffectPlan;

struct AudioReactiveScaleConfig {
    int frequency = 0;
    float smoothing = 15.0f;
    float minValue = 0.8f;
    float maxValue = 1.2f;
    glm::vec3 baseScale = glm::vec3(1.0f);
    float smoothValue = 0.0f;
};

// Audio-reactive Z-rotation: matches the wallpaper-engine "rotate by frequency"
// preset, e.g. mumu's eight `Frequency N` bars where each `angles` field is a
// script:
//   smoothValue += (audioBuffer.average[sourceFrequency] - smoothValue)
//                  * engine.frametime * smoothingRate;
//   smoothValue  = clamp(smoothValue, smoothMin, smoothMax);
//   value.z      = baseAngleZ + multiplier * smoothValue;
struct AudioReactiveAnglesZ {
    int frequency = 0;
    int frequencyResolution = 16;   // 16 / 32 / 64 — chooses which spectrum mip
    float smoothing = 1.0f;          // = smoothingRate in the script
    float smoothMin = 0.0f;          // = Math.max() clamp
    float smoothMax = 1.0f;          // = Math.min() clamp
    float multiplier = 0.0f;         // signed K such that value.z = base + K * smoothValue
    float baseAngleZ = 0.0f;         // angleInitial.z captured from the static `value:` (radians)
    float smoothValue = 0.0f;        // runtime state, persists across frames
};

// Audio-reactive scalar binding for an effect-pass shader constant, e.g. the
// `audioamount` script in mumu's shake effect:
//   smoothValue += (audioBuffer.average[sourceFrequency] - smoothValue)
//                  * engine.frametime * smoothingRate;
//   smoothValue  = clamp(smoothValue, smoothMin, smoothMax);
//   value        = multiplier * smoothValue;
struct AudioReactiveScalar {
    int frequency = 0;
    int frequencyResolution = 16;
    float smoothing = 1.0f;
    float smoothMin = -1e30f;        // no lower clamp by default
    float smoothMax = 1e30f;         // no upper clamp by default
    float multiplier = 1.0f;
    float smoothValue = 0.0f;        // runtime state; init carries script `var smoothValue = INIT`
};

// Bind an AudioReactiveScalar to a specific shader constant on a specific
// effect pass.  At render time the per-frame audio updater overwrites
// `obj.effectPasses[passIndex].constants[constantName]->value->update(...)`
// with the smoothed value.
struct AudioReactiveConstantBinding {
    int passIndex = -1;             // index into SceneObject.effectPasses
    std::string constantName;       // key in pass.constants (e.g. "audioamount")
    AudioReactiveScalar cfg;
};

// 只实现 image 对象。
// 字段来源对齐：src/WallpaperEngine/Data/Parsers/ObjectParser.cpp::parseImage
struct SceneObject {
    struct PuppetAnimationLayer {
        int id = -1;
        std::string name;
        float rate = 1.0f;
        bool visible = true;
        float blend = 1.0f;
        int animation = -1;
        bool additive = false;
        bool blendIn = true;
        bool blendOut = true;
        float blendTime = 0.5f;
        float initialProgress = 0.0f;
        // Live AnimationLayer.setFrame() is a frame-domain seek, not a
        // normalized progress write. A revision lets the controller consume
        // repeated seeks without rebuilding the authored layer structure.
        double requestedFrame = 0.0;
        uint64_t seekRevision = 0;
        bool seekDiscontinuous = false;
        bool externallyDrivenClock = false;
    };

    enum class Alignment : uint8_t {
        Center = 0,
        Top,
        TopRight,
        Right,
        BottomRight,
        Bottom,
        BottomLeft,
        Left,
        TopLeft,
    };

    // 来源：ObjectParser::parse() 基础对象字段 it.require<int>("id")
    int id = -1;
    int sceneIndex = -1;

    // 来源：ObjectParser::parse() 基础对象字段 it.require<std::string>("name")（并兼容数字 name 的兜底）
    std::string name;

    // 来源：ObjectParser::parse() 基础对象字段 dependencies
    std::vector<int> dependencies;

    // 来源：scene.json 可选 parent 字段（子对象相对父对象变换）
    int parentId = -1;
    std::string attachment;

    // ---- transform & appearance（UserSetting 语义）----

    // 来源：ObjectParser::parseImage: it.user("origin", properties, vec3(0))
    WallpaperEngine::Data::Model::UserSettingUniquePtr origin;

    // 来源：ObjectParser::parseImage: it.user("scale", properties, vec3(1))
    WallpaperEngine::Data::Model::UserSettingUniquePtr scale;
    std::optional<AudioReactiveScaleConfig> audioScale;

    // 来源：ObjectParser::parseImage: it.user("angles", properties, vec3(0))
    WallpaperEngine::Data::Model::UserSettingUniquePtr angles;
    std::optional<AudioReactiveAnglesZ> audioAnglesZ;

    // 来源：ObjectParser::parseImage: it.user("visible", properties, true)
    WallpaperEngine::Data::Model::UserSettingUniquePtr visible;
    TimeStageVisibilityBinding timeStageVisibility = TimeStageVisibilityBinding::None;

    // 来源：ObjectParser::parseImage: it.user("alpha", properties, 1.0f)
    WallpaperEngine::Data::Model::UserSettingUniquePtr alpha;
    TimeStageAlphaBinding timeStageAlpha = TimeStageAlphaBinding::None;

    // 来源：ObjectParser::parseImage: it.user("brightness", properties, 1.0f)
    WallpaperEngine::Data::Model::UserSettingUniquePtr brightness;

    // 来源：ObjectParser::parseImage: it.user("color", properties, vec4(1))
    // 以及 parseImage 末尾对 vec3/ivec3 的修正（保持 alpha 语义一致）
    WallpaperEngine::Data::Model::UserSettingUniquePtr color;
    bool scriptSharedBackgroundColorController = false;

    // 来源：ObjectParser::parseImage: it.optional("size", vec2)
    // 注意：有些对象没有 size，需在运行时回退到纹理尺寸。
    glm::vec2 size = glm::vec2(0.0f);

    // 来源：ObjectParser::parseImage: it.optional("parallaxDepth", vec2)
    glm::vec2 parallaxDepth = glm::vec2(0.0f);
    bool hasParallaxDepth = false;
    bool disablePropagation = false;

    // 来源：ObjectParser::parseImage: it.optional("alignment", "")
    std::string alignment;
    Alignment alignmentMode = Alignment::Center;

    // 来源：ModelParser::parse（模型 json 的 fullscreen/solidlayer/passthrough）
    bool fullscreen = false;
    bool solidLayer = false;
    bool autosize = false;
    bool nopadding = false;
    bool perspective = false;
    bool passthrough = false;        // composelayer: model json "passthrough" flag
    bool projectLayer = false;       // projectlayer: wraps an authored scene subgraph
    bool copybackground = false;     // composelayer: scene json "copybackground" flag
    bool copybackgroundSpecified = false;
    int composeLayerOwner = -1;      // index into scene.objects of the owning compose layer (-1 = none)
    glm::vec2 cropOffset = glm::vec2(0.0f);
    std::string puppetFile;
    std::vector<PuppetAnimationLayer> puppetAnimationLayers;

    // 非空时对象没有 image/particle/light，而是 scene.json 的 shape 字段
    // （如 "quad"）— 一个裸 quad，渲染靠 effects 里的 shader 自行生成。
    std::string shape;

    // Authored image model JSON path (scene.json "image").  The normal image
    // renderer does not need it after load, but runtime-created layers can
    // reuse an authored layer with the same image model as their material
    // template without reparsing the whole scene.
    std::string imageModelFile;

    // scene.json text layer.  Text layers are rendered as image-like quads:
    // the renderer rasterizes the text to an object-local Metal texture, then
    // sends it through the same transform/effect/composite path as images.
    bool textLayer = false;
    std::string text;
    std::string textScript;
    std::map<std::string, std::string> textScriptProperties;
    std::string textFont;
    float textPointSize = 24.0f;
    float textPadding = 0.0f;
    bool textLimitWidth = false;
    bool textLimitUseEllipsis = false;
    bool textBlockAlign = false;
    float textMaxWidth = 0.0f;
    int textMaxRows = 0;
    std::string textAnchor = "none";
    std::string textHorizontalAlign = "left";
    std::string textVerticalAlign = "top";
    std::string textDepthTest = "disabled";
    bool textOpaqueBackground = false;
    glm::vec3 textBackgroundColor = glm::vec3(0.0f);

    // 当 shape:quad 使用带 EffectPerspectiveUV 透视 gizmo 的 effect（如
    // lightshafts，其 shader 从 point0..point3 构造一个 squareToQuad 变换并
    // 从 v_TexCoordFx=(0.5,0.5) 处发射内容，即 4 个 UV 点的几何中心）时，
    // 作者通常把 obj.origin 放在"视觉效果中心"（如太阳射线的会聚点），而
    // 不是 quad 的几何中心。polygon-UV-center 在 quad 内部不一定在 (0.5,0.5)，
    // 所以需要把 quad 的几何中心从 obj.origin 反向平移，使得 polygon-center
    // 在最终渲染时落在 obj.origin 上。
    //
    // hasEffectAnchorUV=true 时 effectAnchorUV 存的是这 4 点在 UV 空间的
    // 平均值；渲染端据此补偿。只有与默认 (0.5,0.5) 偏差明显时才启用（避免
    // 对称 gizmo 影响正常渲染）。
    bool hasEffectAnchorUV = false;
    glm::vec2 effectAnchorUV = glm::vec2(0.5f, 0.5f);
    bool hasEffectQuadPoints = false;
    std::array<glm::vec2, 4> effectQuadPoints = {
        glm::vec2(0.0f, 0.0f),
        glm::vec2(1.0f, 0.0f),
        glm::vec2(1.0f, 1.0f),
        glm::vec2(0.0f, 1.0f),
    };

    // shape:quad EffectPerspectiveUV "snap to sibling particle" — see
    // SceneLoader.cpp.  Loader scans for a particle within a small author
    // distance whose origin is likely the visual sun/source the shape:quad
    // effect is meant to radiate from (e.g. lightshafts paired with a
    // Lens_Flare particle).  When found, this stores the particle's origin
    // (Y-UP scene-canvas, as authored) and the renderer uses it instead
    // of obj.origin as the target for the polygon-UV anchor shift.
    std::optional<glm::vec2> effectAnchorOriginOverride;
    std::optional<glm::vec2> effectAnchorParallaxDepthOverride;

    // 时间线关键帧动画（一维标量通道，如 alpha.animation.c0）。来源：
    // WE 在 alpha/color/origin/scale/constantshadervalues 等字段里可能附带
    // animation{c0/c1/c2/c3, options}，每个 c 通道是一个 {frame,value} 数组。
    using Keyframe1D = ::SceneRuntime::Keyframe1D;
    using KeyframeTrack1D = ::SceneRuntime::KeyframeTrack1D;
    std::optional<KeyframeTrack1D> alphaAnimation;
    std::optional<float> alphaAnimationFrameOverride;

    // 位置（origin）关键帧动画：origin.animation.{c0,c1,c2} 三轴 + options + relative。
    // over_seas 的 4 列火车（Train D/G 1/2，base origin 在屏外 x=7298/-4473）靠此在屏幕上
    // 滚动经过——必须把动画偏移叠加到 base 才能进入可见区。alpha 只有 c0；origin 是 vec3，
    // 故有三轴。relative=true 时轨道值是相对 base 的偏移；false 时是绝对位置。
    struct OriginKeyframeAnimation {
        KeyframeTrack1D x;                  // c0
        KeyframeTrack1D y;                  // c1
        KeyframeTrack1D z;                  // c2
        glm::vec3 base = glm::vec3(0.0f);   // origin.value（基准，加载时捕获）
        bool relative = true;              // animation.relative
    };
    std::optional<OriginKeyframeAnimation> originAnimation;

    // 缩放（scale）关键帧动画：scale.animation.{c0,c1,c2} 三轴 + options + relative。
    // WE 的交互组件常把 scale 动画挂在 origin 动画下作为 child；当父动画 startpaused 时，
    // scale 也应停在首帧（例如 collapsed media panel 初始 scale=0）。
    struct ScaleKeyframeAnimation {
        KeyframeTrack1D x;                  // c0
        KeyframeTrack1D y;                  // c1
        KeyframeTrack1D z;                  // c2
        glm::vec3 base = glm::vec3(1.0f);   // scale.value（基准，加载时捕获）
        bool relative = true;               // animation.relative
    };
    std::optional<ScaleKeyframeAnimation> scaleAnimation;

    // ---- passes ----

    // Material pass 链：来源于 ModelParser::parse("material") + MaterialParser::parsePasses
    // 对齐渲染侧：CImage.cpp::setup() 首先 push model material passes
    std::vector<ScenePass> materialPasses;

    // Effect pass 链：来源于 ObjectParser::parseEffects + EffectParser::parseEffectPasses
    // 对齐渲染侧：CImage.cpp::setup() 接着追加 effect passes（含 command pass）
    std::vector<ScenePass> effectPasses;

    // Audio-reactive overrides for effect-pass shader constants.  Per-frame the
    // audio updater walks this list and writes
    //   effectPasses[binding.passIndex].constants[binding.constantName]->value
    // with `binding.cfg.multiplier * smoothValue`.  Mumu uses this to drive
    // `audioamount` on its 8 shake passes from `audioBuffer.average[2N]`.
    std::vector<AudioReactiveConstantBinding> audioConstantBindings;

    // ---- 用于 RT 命名注册的最低信息（不包含 model 本体）----

    // 来源：ObjectParser::parseImage: it.optional("colorBlendMode", 0)
    int colorBlendMode = 0;
    // ---- Puppet Warp 支持 ----
    
    // Puppet 动画控制器（裸指针，避免需要完整类型定义）
    // 仅在 Objective-C++ 编译单元中使用，SceneRenderer 负责管理生命周期
    WallpaperEngine::SceneRuntime::PuppetAnimationController* puppetController = nullptr;

    // Immutable, load-boundary PUEC analysis. Rejected plans remain published
    // with a stable reason so runtime never re-learns or allocates on a miss.
    std::shared_ptr<const PuppetEffectRuntimePlan> puppetEffectRuntimePlan;

    // Immutable overlap-safe local-program projection. Rejected plans are
    // retained so runtime activation is a lookup, never per-frame analysis.
    std::shared_ptr<const PuppetSparseEffectPlan> puppetSparseEffectPlan;
    
    // 注意：Puppet 的 Metal buffers (puppetBoneBuffer, puppetVertexWeightBuffer)
    // 存储在 SceneRenderer 的内部数据结构中，而不是这里，以避免在头文件中暴露 Metal 类型
};

} // namespace SceneRuntime
