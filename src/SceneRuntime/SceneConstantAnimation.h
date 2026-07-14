#pragma once

#include <array>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "SceneAnimation.h"
#include "WallpaperEngine/Data/Model/DynamicValue.h"
#include "WallpaperEngine/Data/Model/Types.h"

namespace SceneRuntime {

struct SceneRuntime;
struct ScriptAnimationEventState;

struct ScriptTimelineSlot {
    float frame = 0.0f;
    float frameCount = 0.0f;
    bool playing = false;
    bool touched = false;
    bool ended = true;
};

struct ShaderConstantAnimation {
    std::string constantName;
    bool overrideConstants = false;
    std::array<KeyframeTrack1D, 4> channels;
    glm::vec4 base = glm::vec4(0.0f);
    bool relative = false;
    int componentCount = 1;
    WallpaperEngine::Data::Model::DynamicValue::UnderlyingType valueType =
        WallpaperEngine::Data::Model::DynamicValue::UnderlyingType::Float;
    std::string parentKey;
    // WE media-cover crossfade template: the constant's bound script restarts this keyframe
    // track via getAnimation().play() on each mediaThumbnailChanged. Marked when the JS
    // runtime is built; evaluation then replays the track from the scene's
    // lastMediaThumbnailEventTime epoch instead of free-running from scene t=0.
    bool restartOnMediaThumbnail = false;
};

std::vector<ShaderConstantAnimation> parseShaderConstantAnimations(
    const WallpaperEngine::Data::JSON::JSON& constantsJson,
    const WallpaperEngine::Data::Model::ShaderConstantMap& parsedConstants,
    bool overrideConstants);

void updateShaderConstantAnimations(SceneRuntime& scene,
                                    float timeSeconds,
                                    const ScriptAnimationEventState* scriptAnimationEvents = nullptr);

// Drive startpaused (event-scheduler) shader-constant animations from the JS getAnimation
// timeline instead of codex's event state. For each script-driven constant animation,
// `frameForAnimation(objId, effectInstanceId, constantName)` returns that animation's OWN JS
// timeline frame (or nullopt when its CAniClass hasn't been played) — resolved PER pass, so two
// same-named constants on different effects don't share a frame. The constant's keyframe
// channels are sampled at that frame and written back. A startpaused animation that never
// played rests at frame 0 (its authored start), NOT codex's free-running time sample — e.g.
// xy's cover has a 60f visible_area reveal (plays on mStart -> 0.21..0.79) AND a 120f startpaused
// title-wipe whose mid-frames collapse the Area to zero width; the wipe must stay at frame 0
// (full band) until its own event fires, else it culls the whole cover. Call after
// updateShaderConstantAnimations so it wins for the script-driven constants.
void applyScriptTimelineConstantAnimations(
    SceneRuntime& scene,
    const std::function<std::optional<ScriptTimelineSlot>(int objId, int effectInstanceId,
                                                          const std::string& constantName)>& slotForAnimation,
    const ScriptAnimationEventState* scriptAnimationEvents = nullptr);

// Legacy (5cc0ade) per-object variant, used when SCENE_JS_COVER_REVEAL is off so the default
// path is byte-identical to before the per-pass cover-reveal work.
void applyScriptTimelineConstantAnimationsLegacy(
    SceneRuntime& scene,
    const std::function<std::optional<float>(int objId)>& frameForObject);

} // namespace SceneRuntime
