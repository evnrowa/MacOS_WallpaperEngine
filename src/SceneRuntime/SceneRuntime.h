#pragma once

#include <glm/glm.hpp>

#include <array>
#include <optional>
#include <vector>
#include <map>
#include <string>
#include <memory>
#include <unordered_map>
#include <unordered_set>

#include "WallpaperEngine/Data/Model/Types.h"
#include "RenderTargetRegistry.h"
#include "SceneLight.h"
#include "SceneModelObject.h"
#include "SceneParticleObject.h"
#include "SceneObject.h"
#include "LayerRenderStrategy.h"
#include "LayerTransformCache.h"
#include "SceneAnimation.h"
#include "SceneScriptPreparedBindings.h"
#include "SceneTimeStage.h"
#include "PuppetAnimationController.h"

namespace SceneRuntime {

namespace EffectOptimization {
struct EffectOptimizationPlan;
}

// JS scripting runtime (SCENE_JS_RUNTIME=1). Forward-declared; the full type lives in
// Script/WEScriptRuntime.h and is only built by the renderer (the .mm that links JSC).
class WEScriptRuntime;

// One raw WE object `script` captured at load (only when SCENE_JS_RUNTIME=1), to be
// replayed by WEScriptRuntime. objId == SceneObject.id it is bound to.
struct CapturedScript {
    int objId = 0;
    std::string objectName;
    std::string propertyPath;   // full path, e.g. "object/effects[1]/.../Inner Color"
    std::string boundProperty;  // immediate key the script transforms ("visible", "Lower/Upper Bar Bounds")
    std::string source;         // raw JS source
    std::string scriptPropertiesJson = "{}"; // sibling `scriptproperties` for this script instance
    // Effect instance id (effects[N].id) when this script lives under an effect pass, else -1
    // (object-level origin/scale/etc.). Two same-named constants on different effects (e.g. the
    // cover's two visible_area `Area` passes) get distinct ids so the JS runtime can key each
    // getAnimation() timeline per pass instead of conflating them on one per-object frame.
    int effectInstanceId = -1;
    // Animation-layer index when propertyPath is under animationlayers[N].
    // Separate from effectInstanceId because both are authored domains.
    int animationLayerIndex = -1;
    // WEScriptRuntime bound-value namespace. -1 is the ordinary object domain;
    // effect scripts use their positive effect id, while animation-layer
    // property scripts use a stable negative encoding (-2-index).
    int bindingInstanceId = -1;
};

// SceneRuntime：一个 scene 的“可运行数据”（仅数据，不含任何渲染 API）。
// 事实来源：本结构对应 parseScene -> parseObjects -> parseImage 的输出形态，
// 并把渲染侧用到的 RT 命名体系（FBOProvider/CImage pingpong）提前登记。
struct SceneRuntime {
    // Narrow immutable import decision. The renderer never scans registries,
    // lowers shaders or manages the derived cache; it only consumes the
    // already-finalized pass vectors in this SceneRuntime.
    std::shared_ptr<const EffectOptimization::EffectOptimizationPlan>
        effectOptimizationPlan;
    // Scene-space coordinate system (Wallpaper Engine orthogonal projection size).
    // Many particle presets and object origins are authored in this unit (pixels in ortho space).
    // Defaults match a common 16:9 authoring size when not specified by the scene.
    glm::vec2 orthoSize = glm::vec2(3840.0f, 2160.0f);
    // Scene format version from scene.json top-level "version" field.
    // Observed: v1/v3 scenes use screen Y-down; v4+ scenes use Y-up for object origins.
    int sceneVersion = 0;
    // Detected at load time: some older v1 scenes (e.g. fantasy) were authored
    // by editor versions that use Y-up origins universally.  Heuristic: any
    // root object origin with y > orthoSize.y, which would be off-canvas if
    // the scene were truly Y-down.
    bool sceneAuthoredYUp = false;
    // True if any visible object uses an effect that produces
    // SHADER-DOMAIN pixel motion (texture sample shifts) which the FI
    // motion-vector pass cannot describe — currently shake / waterwaves /
    // foliagesway / depthparallax / scroll.  When set, the runtime
    // suppresses MetalFX frame-interpolation streaming to avoid double-image
    // ghosting on the moving content (FI with MV=0 lerps prev+cur shake
    // states into a smear).  See SceneRenderer / MetalRenderer.
    bool sceneHasShaderDomainMotion = false;
    glm::vec3 cameraEye = glm::vec3(0.0f, 0.0f, 0.0f);
    glm::vec3 cameraCenter = glm::vec3(0.0f, 0.0f, -1.0f);
    glm::vec3 cameraUp = glm::vec3(0.0f, 1.0f, 0.0f);
    float cameraFov = 50.0f;
    float cameraPerspectiveOverrideFov = 0.0f;
    float cameraNear = 0.01f;
    float cameraFar = 1000.0f;
    float cameraZoom = 1.0f;
    bool cameraMatricesOverridden = false;
    glm::mat4 cameraViewOverride = glm::mat4(1.0f);
    glm::mat4 cameraProjectionOverride = glm::mat4(1.0f);
    glm::mat4 cameraViewProjectionOverride = glm::mat4(1.0f);
    struct CameraLayer {
        int id = -1;
        std::string name;
        std::string cameraName;
        WallpaperEngine::Data::Model::UserSettingUniquePtr fov;
        WallpaperEngine::Data::Model::UserSettingUniquePtr zoom;
    };
    std::optional<CameraLayer> cameraLayer;

    struct ParallaxConfig {
        bool enabled = false;
        float amount = 0.0f;
        float delay = 0.0f;
        float mouseInfluence = 1.0f;
        // Set by SceneLoader at scene-load: true if scene-level parallax is
        // enabled AND any non-fullscreen image or transform node has a nonzero
        // parallaxDepth.
        // Used by LayerEvaluator to decide whether SCENE_AUTO_PARALLAX_STATIC
        // should engage the static per-object shift for this scene.  Scenes
        // without depth-tagged content (chill_ocean, fantasy) stay false →
        // byte-identical regardless of env.
        bool staticAutoEligible = false;
    } parallax;

    struct BloomConfig {
        bool enabled = false;
        float strength = 0.0f;
        float threshold = 0.0f;
        glm::vec3 tint = glm::vec3(1.0f);
    } bloom;

    // 对齐 Linux：上一帧的平滑位移
    glm::vec2 parallaxDisplacement = glm::vec2(0.0f);

    // Scene lighting + clear color (from general.*)
    glm::vec3 lightAmbient = glm::vec3(0.3f, 0.3f, 0.3f);
    glm::vec3 lightSkylight = glm::vec3(0.3f, 0.3f, 0.3f);
    glm::vec3 clearColor = glm::vec3(0.0f, 0.0f, 0.0f);
    bool clearEnabled = true;

    // Optional normalized mouse position in Wallpaper Engine screen convention:
    // (0,0)=top-left, (1,1)=bottom-right.
    // When set, particle control points with linkMouse/lockToPointer can follow the cursor.
    std::optional<glm::vec2> mousePos01;
    std::optional<glm::vec2> mousePos01Last;
    // True after the app or headless force-input path has provided a real pointer
    // coordinate. The renderer may still default g_PointerPosition to center, but
    // cursorEnter/Leave should not fire from that synthetic default alone.
    bool mouseInputActive = false;

    // Pending left-click in the same normalized convention, consumed once per frame by
    // the renderer: hit-test against object bounds and dispatch cursorClick to the
    // topmost clickable object's script (requires the JS runtime). Set by the app on
    // mouse-down (or SCENE_FORCE_CLICK for headless testing).
    std::optional<glm::vec2> pendingClick01;
    // Pending button edges consumed once per frame by the renderer and delivered as
    // cursorDown/cursorUp. A press captures the topmost cursor object so dragging can
    // keep receiving cursorMove even after the pointer leaves the original bounds.
    std::optional<glm::vec2> pendingCursorDown01;
    std::optional<glm::vec2> pendingCursorUp01;
    int cursorActiveObjectId = -1;
    // True while a mouse button is held down. Exposed to effect shaders through
    // g_PointerState.z together with the one-frame click impulse below.
    bool pointerButtonDown = false;
    // One-frame click impulse exposed to effect shaders through g_PointerState.z.
    float pointerClickPulse = 0.0f;
    // The object id (SceneObject.id) currently under the cursor, for cursorEnter/Leave.
    int cursorHoverObjectId = -1;

    struct AudioState {
        bool enabled = false;
        std::array<float, 16> spectrum16{};
        std::array<float, 32> spectrum32{};
        std::array<float, 64> spectrum64{};
        float level = 0.0f;
        std::vector<std::string> soundFiles;
    } audio;

    struct VideoPlaybackControl {
        bool play = true;
        bool loop = true;
        double rate = 1.0;
        double start = 0.0; // normalized 0..1
        double end = 1.0;   // normalized 0..1
        bool hideWhenPaused = false;
        bool hideWhenStopped = false;
    };

    std::map<std::string, VideoPlaybackControl> videoControls;
    bool paused = false;

    // Project-level properties (general.properties) used for user settings.
    WallpaperEngine::Data::Model::Properties properties;

    // 来源：WallpaperParser::parseScene("objects") -> ObjectParser::parseImage
    std::vector<SceneObject> objects;
    // Immutable image-pass strategy cache used by LayerEvaluator. Dynamic
    // effect-visibility objects are deliberately excluded by the cache entry.
    mutable std::unordered_map<int, LayerRenderStrategyCacheEntry> layerRenderStrategyCache;
    // Cross-frame base transform cache. Entries store world origin/scale/angles
    // without per-frame propagated parallax shift.
    mutable std::unordered_map<int, LayerBaseTransformCacheEntry> layerBaseTransformCache;

    // --- JS scripting runtime (SCENE_JS_RUNTIME=1). Empty/null unless the flag is on. ---
    // capturedScripts + userPropertiesJson are filled by loadScene (pure data, no JSC);
    // scriptRuntime is built lazily on the first rendered frame (the renderer links JSC).
    std::vector<CapturedScript> capturedScripts;
    std::string userPropertiesJson;                 // {"name":value,...}
    std::shared_ptr<WEScriptRuntime> scriptRuntime; // shared_ptr => fine with fwd-decl
    std::unordered_map<int, int> jsRuntimeObjId;    // SceneObject.id -> runtime objId (read-back)
    PreparedScriptBindingPlan preparedScriptBindings;
    // Authored object/model/particle ids registered into the JS runtime. Built once
    // with jsRuntimeObjId and reused by live seed/readback to avoid rebuilding the
    // same hash set every frame merely to exclude duplicate transform nodes.
    std::unordered_set<int> jsConcreteObjectIds;
    // Previous frame's active script-animation event names, so the renderer can dispatch
    // animationEvent to the JS runtime only on activation edges.
    std::unordered_set<std::string> prevScriptAnimEvents;
    // Signature of the last now-playing media state dispatched to the JS runtime. The aggregate
    // signature answers "is any media source alive?" while the split signatures keep playback,
    // metadata, and thumbnail/color callbacks from masquerading as each other.
    std::string lastMediaSignature;
    std::string lastMediaPlaybackSignature;
    std::string lastMediaPropertiesSignature;
    std::string lastMediaThumbnailSignature;
    std::string lastMediaTimelineSignature;
    std::string lastMediaStatusSignature;
    // Scene time of the last mediaThumbnailChanged dispatch. Constant animations flagged
    // restartOnMediaThumbnail (the WE media-cover crossfade template: a `multiply` keyframe
    // track whose bound script calls getAnimation().play() on mediaThumbnailChanged) replay
    // from this epoch instead of free-running from scene t=0, so the previous→current cover
    // crossfade is visible on every track change. -1 = no thumbnail event yet.
    float lastMediaThumbnailEventTime = -1.0f;
    // Runtime state for script-animation media roots. The authored media panel uses
    // mStart/mStartB task-list triggers; those roots must start at the playback state
    // edge, not at scene time 0, or a late playback start jumps straight to the endpoint.
    bool mediaScriptAnimationPlaying = false;
    bool mediaScriptAnimationHadPlayback = false;
    float mediaScriptAnimationStartTime = 0.0f;
    float mediaScriptAnimationStopTime = 0.0f;

    // 来源：WallpaperParser::parseScene("objects") -> ObjectParser::parseParticle
    std::vector<SceneParticleObject> particles;

    // 来源：WallpaperParser::parseScene("objects") -> ObjectParser::parseLight
    std::vector<SceneLight> lights;

    // Direct 3D model layers (`model` in scene.json). These are not image-backed
    // quads, so they stay out of SceneObject's 2D material/effect path.
    std::vector<SceneModelObject> models;

    struct NodeTransform {
        std::string name;
        int parentId = -1;
        std::string attachment;
        glm::vec3 origin = glm::vec3(0.0f);
        glm::vec3 scale = glm::vec3(1.0f);
        glm::vec3 anglesDeg = glm::vec3(0.0f);
        WallpaperEngine::Data::Model::UserSettingUniquePtr visible;
        glm::vec2 parallaxDepth = glm::vec2(0.0f);
        bool hasParallaxDepth = false;
        bool disablePropagation = false;
        std::optional<AudioReactiveScaleConfig> audioScale;
        TimeStageVisibilityBinding timeStageVisibility = TimeStageVisibilityBinding::None;
        std::optional<SceneObject::OriginKeyframeAnimation> originAnimation;
        std::optional<SceneObject::ScaleKeyframeAnimation> scaleAnimation;
        bool solid = false;
        // Origin comes from the WE canvas-position layout script
        // (slider * engine.canvasSize). That script's output is Y-up scene
        // coordinates in EVERY WE version, so a pure node root carrying it
        // must Y-flip even when the legacy (v<4) off-canvas heuristic did
        // not detect a Y-up scene (e.g. 486's 闹钟 clock anchor).
        bool canvasPositionScriptOrigin = false;
    };
    // 用于 parent 链的非渲染节点（文本/空节点等）
    std::unordered_map<int, NodeTransform> nodeTransforms;

    // 运行时 puppet controller 所有权，SceneObject 仅持有裸指针。
    std::vector<std::unique_ptr<WallpaperEngine::SceneRuntime::PuppetAnimationController>> puppetControllers;

    TimeStageRuntime timeStage;

    std::vector<ScriptTaskListEndEvent> scriptTaskListEndEvents;
    std::vector<ScriptEventForward> scriptEventForwards;

    // Compose-layer grouping for the experimental FBO render path
    // (SCENE_COMPOSELAYER_FBO=1).  Populated at load time in SceneLoader
    // alongside the composeLayerOwner field on each SceneObject.  When the
    // FBO path is disabled (default), this vector is built but never read.
    struct ComposeGroup {
        int composeOwnerId = -1;          // SceneObject.id of the passthrough owner
        int composeOwnerIndex = -1;       // index into scene.objects
        std::vector<int> childIds;        // child SceneObject.id values in scene.objects order
        bool contiguousInSceneObjects = true; // diagnostic
    };
    std::vector<ComposeGroup> composeGroups;
    // Lookup: composeOwnerId -> index into composeGroups. Built at load time.
    std::unordered_map<int, size_t> composeGroupByOwnerId;

    // 来源：CWallpaper::setupFramebuffers 创建 full-frame / mipmapped scene RT
    //       + effect 自定义 fbos（EffectParser::parseFBOs）
    //       + per-image pingpong RT（CImage.cpp 构造 _rt_imageLayerComposite_<id>_a/_b）
    RenderTargetRegistry rts;
};

} // namespace SceneRuntime
