// WEScriptRuntime — embeds system JavaScriptCore to run Wallpaper Engine object
// scripts (the per-object `script` blocks: init / update / applyUserProperties /
// animationEvent). Host-agnostic, PIMPL: the header is pure C++ so SceneLoader.cpp
// (.cpp) can own one; the implementation (.mm) is the only TU that touches JSC.
//
// Design (Phase 1): the runtime owns the live state that scripts read/write through
// the `thisObject` / `thisLayer` host objects (origin, scale, angles, stage, visible, …).
// The renderer side reads that state back via objectState(). WE's own JS (the
// author's event dispatcher / animation scheduler) runs on top — we only expose a
// small set of host objects, we do NOT reimplement those behaviors.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace SceneRuntime {

struct ScriptVec3 {
    double x = 0.0, y = 0.0, z = 0.0;
    ScriptVec3() = default;
    ScriptVec3(double a, double b, double c) : x(a), y(b), z(c) {}
};

using ScriptMat4 = std::array<double, 16>;

struct ScriptCameraTransforms {
    ScriptMat4 view{1, 0, 0, 0,
                    0, 1, 0, 0,
                    0, 0, 1, 0,
                    0, 0, 0, 1};
    ScriptMat4 projection{1, 0, 0, 0,
                          0, 1, 0, 0,
                          0, 0, 1, 0,
                          0, 0, 0, 1};
    ScriptMat4 viewProjection{1, 0, 0, 0,
                              0, 1, 0, 0,
                              0, 0, 1, 0,
                              0, 0, 0, 1};
};

// A scalar a script may write to an arbitrary-named property (e.g. effect constant
// "Tex Number", "Lower/Upper Bar Bounds"). Kept loose on purpose.
struct ScriptValue {
    enum class Kind { Number, Bool, String, Vec3 } kind = Kind::Number;
    double number = 0.0;
    bool boolean = false;
    std::string str;
    ScriptVec3 vec;
};

struct ScriptPuppetAnimationLayerState {
    enum class PlaybackMode : uint8_t { Loop = 0, Mirror = 1, Single = 2 };
    enum WriteField : uint32_t {
        kWriteRate = 1u << 0,
        kWriteBlend = 1u << 1,
        kWriteVisible = 1u << 2,
        kWritePlayback = 1u << 3,
        kWriteFrame = 1u << 4,
    };

    int id = -1;
    std::string name;
    double frame = 0.0;
    double frameCount = 0.0;
    double fps = 0.0;
    double duration = 0.0;
    double rate = 1.0;
    double blend = 1.0;
    bool visible = true;
    bool playing = true;
    bool ended = false;
    bool reversed = false;
    PlaybackMode playbackMode = PlaybackMode::Loop;
    bool touched = false;
    bool frameDirty = false;
    uint32_t writeMask = 0;
};

// Live per-object state backing `thisObject` (and the layer fields of `thisLayer`).
// Typed fields cover the common WE binding surface enumerated by the Phase 0 spike;
// `extra` catches everything else by name.
struct ScriptObjectState {
    std::string name;
    int parentObjId = -1;
    ScriptVec3 origin{0, 0, 0};
    ScriptVec3 scale{1, 1, 1};
    ScriptVec3 angles{0, 0, 0};
    ScriptVec3 size{0, 0, 0};
    ScriptVec3 color{1, 1, 1};
    ScriptVec3 parallaxDepth{0, 0, 0};
    double stage = 1.0;          // time-switching stage
    double alpha = 1.0;
    double brightness = 1.0;
    double animationspeed = 1.0;
    double ripplestrength = 0.0;
    bool visible = true;
    bool playing = true;
    std::string text;
    std::map<std::string, ScriptValue> extra;

    // getAnimation() timeline state — LAST-PUSHED across the object's animations, debug/dump only.
    // The authoritative per-animation timelines live in ScriptAnimSlot (keyed by animation, see
    // below); an object can host several independent timelines, so a single per-object frame is
    // ambiguous and must NOT be used to sample keyframe tracks. animTouched here is sticky-OR
    // (true if ANY of the object's animations was ever played) — fine for the dump gate only.
    double animFrame = 0.0;
    double animFrameCount = 0.0;
    bool animPlaying = false;
    bool animTouched = false;
    std::vector<ScriptPuppetAnimationLayerState> puppetLayers;

    // writeMask is sticky ownership: once JS writes a typed field, live renderer
    // seeding must not overwrite that JS-owned value. frameWriteMask is the
    // consumable dirty generation used by R4 typed readback to avoid re-applying
    // unchanged host writes every frame.
    enum Field : uint32_t {
        kOrigin = 1u << 0, kScale = 1u << 1, kSize = 1u << 2, kColor = 1u << 3,
        kParallax = 1u << 4, kStage = 1u << 5, kAlpha = 1u << 6, kAnimSpeed = 1u << 7,
        kRipple = 1u << 8, kVisible = 1u << 9, kText = 1u << 10, kExtra = 1u << 11,
        kAngles = 1u << 12, kBrightness = 1u << 13, kPlaying = 1u << 14,
    };
    uint32_t writeMask = 0;
    uint32_t frameWriteMask = 0;
};

// Layers created at runtime through thisScene.createLayer().  They are kept
// separate from authored SceneObject/SceneModelObject data so renderer support
// can grow one layer kind at a time.
struct ScriptDynamicLayerState {
    int objId = -1;
    std::string image;
    std::string name;
    ScriptVec3 origin{0, 0, 0};
    ScriptVec3 scale{1, 1, 1};
    ScriptVec3 size{0, 0, 0};
    ScriptVec3 color{1, 1, 1};
    double alpha = 1.0;
    bool visible = true;
    bool hasSortOrder = false;
    double sortOrder = 0.0;
};

// Per-(object, animation) getAnimation() timeline state. An object can host several independent
// animations — e.g. the media cover's two visible_area `Area` passes: a 60-frame reveal and a
// 120-frame STARTPAUSED title-wipe — each driven by its own CAniClass. Keying the timeline by
// animation (effect instance + bound property) rather than per-object keeps a paused wipe from
// being dragged to a culling frame by the reveal. `touched` = ever played/seeked.
struct ScriptAnimSlot {
    double frame = 0.0;
    double frameCount = 0.0;
    bool playing = false;
    bool touched = false;
    bool ended = true;
};

// Stable key for an animation timeline: effect instance id (-1 = object-level origin/scale/...)
// plus the bound property/constant name. Computed identically on the JS side (curEff:curProp)
// and the renderer side (pass.effectInstanceId:constantName) so both agree.
inline std::string scriptAnimKey(int effectInstanceId, const std::string& boundProp) {
    return std::to_string(effectInstanceId) + ":" + boundProp;
}

inline std::string namedScriptAnimKey(const std::string& animationName) {
    return std::string("named:") + animationName;
}

// Now-playing media state delivered to scripts as MediaPlaybackEvent / MediaThumbnailEvent /
// MediaPropertiesEvent (the fields the WE author scripts read: state, hasThumbnail, title/
// artist/album, and a thumbnail-derived color palette for auto-theming).
struct MediaEventData {
    int playbackState = -1;          // MediaPlaybackEvent.PLAYBACK_* (STOPPED 0 / PLAYING 1 / PAUSED 2 / UNKNOWN -1)
    bool hasThumbnail = false;
    std::string title, artist, album;
    ScriptVec3 primaryColor{1, 1, 1};
    ScriptVec3 secondaryColor{0, 0, 0};
    ScriptVec3 tertiaryColor{1, 1, 1};
    ScriptVec3 textColor{1, 1, 1};
    std::string highContrastColor = "white";
    bool hasColors = false;
    double timelinePosition = 0.0;
    double timelineDuration = 0.0;
    bool timelineEnabled = false;
};

class WEScriptRuntime {
public:
    explicit WEScriptRuntime(bool coverReveal = false, bool fireAnimationEvents = false);
    ~WEScriptRuntime();
    WEScriptRuntime(const WEScriptRuntime&) = delete;
    WEScriptRuntime& operator=(const WEScriptRuntime&) = delete;

    // Inject the resolved user properties as a JSON object string: {"name": value,...}.
    void setUserProperties(const std::string& jsonObject);

    // Register a scene object; returns an opaque objId used by loadObjectScript and
    // objectState. `name` is exposed to JS as thisLayer.name / thisObject.name.
    int registerObject(const std::string& name);
    void setObjectParent(int objId, int parentObjId);

    // Load one property-bound script for an object. `propertyPath` is the full JSON path;
    // `boundProperty` is the property/constant the script transforms (its init/update
    // receive that property's current value, and the renderer applies the return).
    // Returns false and fills `err` on a parse/top-level error.
    bool loadObjectScript(int objId, const std::string& propertyPath,
                          const std::string& boundProperty, int effectInstanceId,
                          const std::string& source, const std::string& scriptPropertiesJson,
                          std::string* err);

    // Seed an object's initial typed state (origin/scale/angles/alpha/visible) from the authored
    // scene values WITHOUT marking writeMask — so a property script's init(value) /
    // applyUserProperties sees the real authored value, not the ScriptObjectState defaults
    // (origin 0, scale 1). Call once, before callInit. Without it e.g. xy's clock origin
    // script does `origPos = value` with value=0 then `origin = origPos + offset` = 0,
    // collapsing the clock to the scene origin.
    void seedObjectState(int objId, const ScriptVec3& origin, const ScriptVec3& scale,
                         const ScriptVec3& angles, const ScriptVec3& size, double alpha, bool visible,
                         const ScriptVec3& parallaxDepth, double brightness);

    // Tell the runtime how many frames a property-bound script's getAnimation() keyframe
    // animation spans (= the keyframe track's `length`). Keyed by (objId, animKey) — animKey =
    // scriptAnimKey(effectInstanceId, boundProp) — so two same-named constants on different
    // effects get distinct lengths (the cover's reveal=60 vs title-wipe=120). The author's
    // CAniClass validates that an event is bound to frame==frameCount, so a wrong frameCount
    // throws. Without this the JS getAnimation stub reports 0 and the animation never plays.
    void setScriptAnimationFrameCount(int objId, const std::string& animKey, double frameCount);
    // Register the native spritesheet timeline exposed by
    // thisLayer.getTextureAnimation(). Metadata is learned when TextureLoader
    // resolves the asset; the JS controller refreshes it live, so lazy texture
    // loading does not leave an already-created controller at frameCount=0.
    void setTextureAnimationInfo(int objId, double frameCount, double durationSeconds);
    void seedPuppetAnimationLayers(int objId, const std::vector<ScriptPuppetAnimationLayerState>& layers);
    void synchronizePuppetAnimationLayerRate(
        int objId,
        size_t layerIndex,
        double rate,
        double elapsedSeconds);
    void clearPuppetAnimationLayerFrameDirty(int objId);
    void clearFrameWriteMasks();

    // Read back one animation's current getAnimation() timeline slot (frame/playing/touched),
    // keyed by scriptAnimKey(effectInstanceId, boundProp). Returns a default (untouched) slot if
    // the object has no such animation. The renderer samples the keyframe/constant track at
    // slot.frame to drive the bound property/constant.
    ScriptAnimSlot animSlot(int objId, const std::string& animKey) const;

    // Debug only: evaluate an arbitrary script in the runtime's JS context (used to instrument
    // the author's classes between body-load and callInit). Returns the result coerced to string.
    std::string evalScript(const std::string& src);

    // Effect-pass-constant flow: a script bound to a constantshadervalues entry transforms
    // the constant via update(value)->value. Before ticking, the renderer pushes the
    // current constant value; after, it reads the returned value back into the pass.
    void setBoundValue(int objId, const std::string& propName, const ScriptValue& v,
                       int effectInstanceId = -1);
    bool getReturnValue(int objId, const std::string& propName, ScriptValue* out,
                        int effectInstanceId = -1) const;
    // Bitmask of object-level builtin properties that currently have a captured
    // init/update/animationEvent return. With SCENE_JS_PREPARED_READBACK=0 this
    // returns all bits so renderer callers retain the legacy lookup behavior.
    uint32_t objectReturnMask(int objId) const;

    // Lifecycle. callInit runs every loaded script's exported init() once.
    void callInit();
    void callUpdate(double dtSeconds, double frameTimeSeconds);
    void applyUserProperties(const std::string& changedJsonObject);

    // Feed this frame's FFT spectrum (WE-level per band) into the JS audio buffers created by
    // engine.registerAudioBuffers — drives the audio-viz waveform + the cover's reactive border.
    // Call once per frame before callUpdate. n16/n32 are element counts (16 / 32).
    void setAudioSpectrum(const float* spectrum16, int n16, const float* spectrum32, int n32);

    // Feed Wallpaper Engine's `input.cursorWorldPosition` / `input.cursorPosition`
    // before callUpdate. `cursorPosition` keeps SceneRuntime::mousePos01's
    // top-left normalized convention; `cursorWorldPosition` uses WE authored
    // canvas coordinates (X right, Y up) after mapping through the visible
    // Cover viewport.
    void setInputCursor(const ScriptVec3& worldPosition, double normalizedX, double normalizedY,
                        bool pointerButtonDown = false);

    // Current scene camera matrices exposed through thisScene.getCameraTransforms().
    // The renderer refreshes them once per frame after camera-layer resolution.
    void setCameraTransforms(const ScriptCameraTransforms& transforms);
    std::optional<ScriptCameraTransforms> cameraTransformOverride() const;

    // Push the album-derived target palette into the JS color globals the wallpaper reads during
    // media event dispatch. Do not touch shared.*ColorAni here: xy's background color script owns
    // those animated values, and forcing them makes clock/text colors jump.
    void setSharedColors(const ScriptVec3& bg, const ScriptVec3& border,
                         const ScriptVec3& text, const ScriptVec3& mixed);

    // Deliver a named animation event to ALL scripts' animationEvent(event) export
    // (the author's scheduler routes them, e.g. shared.aniScheduler.reportAniEvent).
    // Bridges the engine's keyframe named-events (options.events) into the JS scheduler.
    void dispatchAnimationEvent(const std::string& name);

    // Deliver a now-playing media event to ALL scripts' matching export. `type` is one of
    // "mediaPlaybackChanged" / "mediaThumbnailChanged" / "mediaPropertiesChanged"; the event
    // object is populated from `data` with the fields that type's handlers read. The author's
    // scripts react (e.g. the cover panel's show()/hide() scheduler tasks). Returns the number
    // of handlers invoked.
    int dispatchMediaEvent(const std::string& type, const MediaEventData& data);

    // Deliver a cursor event to the scripts of one object. `type` is one of
    // "cursorClick" / "cursorEnter" / "cursorLeave" / "cursorDown" /
    // "cursorUp" / "cursorMove"; the handler receives normalized x/y plus
    // screenPosition/worldPosition/localPosition vectors. No-op if the object
    // has no such handler. Returns true if at least one handler ran.
    bool dispatchCursorEvent(int objId, const std::string& type, double x, double y,
                             const ScriptVec3& worldPosition);

    // True if any loaded script for this object exports the given cursor handler — used
    // by the renderer to limit hit-testing to clickable objects.
    bool objectHandlesCursor(int objId, const std::string& type) const;

    const ScriptObjectState& objectState(int objId) const;
    int objectCount() const;
    std::vector<ScriptDynamicLayerState> dynamicLayerStates() const;

    // Diagnostics (Phase 0/1 reporting).
    int loadedScriptCount() const;
    int parseErrorCount() const;
    int runErrorCount() const;
    const std::vector<std::string>& errors() const;
    std::string apiHitReport(int topN = 60) const;

    // Defined in the .mm; public only so the JSC host-bridge free functions can name it.
    struct Impl;

private:
    std::unique_ptr<Impl> m_;
};

} // namespace SceneRuntime
