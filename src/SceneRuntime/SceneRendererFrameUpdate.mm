#import "SceneRenderer.h"

#include "Assets/TextureLoader.h"
#include "Metal/WEEffectPipelineCache.h"
#include "PuppetAnimationController.h"
#include "SceneRendererHelpers.h"
#include "SceneSimulationDeltaPolicy.h"
#include "TransformResolver.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <optional>
#include <sstream>

namespace SceneRuntime {

void SceneRenderer::prepareFrameResources(
    SceneRuntime& scene,
    WallpaperEngine::Assets::AssetLocator& assets,
    float playbackTimeScale) {
    // Apply external video playback controls (if provided by windowserver or host).
    if (!scene.videoControls.empty()) {
        for (const auto& [name, ctrl] : scene.videoControls) {
            Assets::TextureLoader::VideoControl vc;
            vc.play = ctrl.play;
            vc.loop = ctrl.loop;
            vc.rate = ctrl.rate;
            vc.start = ctrl.start;
            vc.end = ctrl.end;
            vc.hideWhenPaused = ctrl.hideWhenPaused;
            vc.hideWhenStopped = ctrl.hideWhenStopped;
            m_textures.setVideoControl(name, vc);
        }
    }
    m_textures.setGlobalPlaybackState(
        m_videoPlaybackPausedOverride.value_or(scene.paused),
        playbackTimeScale);

    // Declare source-alpha requirements before any object resolves a file
    // texture. Wallpaper Engine preserves packaged source texels, including
    // RGB under zero alpha. FreeImage payloads use a straight-RGBA decoder;
    // block-compressed payloads remain in their authored domain. A puppet
    // effect chain can sample that hidden RGB, so premultiplying at load time
    // would destroy authored data. Keep this selection structural and
    // independent of wallpaper names/object ids.
    for (const auto& obj : scene.objects) {
        const bool textureSpaceEffectPuppetSource =
            obj.puppetController != nullptr &&
            obj.puppetController->isValid() &&
            obj.colorBlendMode == 0 &&
            !obj.effectPasses.empty() &&
            obj.materialPasses.size() == 1 &&
            !obj.materialPasses.front().target.has_value();
        if (!textureSpaceEffectPuppetSource) continue;
        const ScenePass& sourcePass = obj.materialPasses.front();
        for (const auto& binding : sourcePass.textures) {
            if (binding.index != 0) continue;
            const std::string name = effectiveTextureBindingName(binding, &scene.properties);
            if (!name.empty() && !isRtName(name)) {
                m_textures.requestAuthoredStraightAlpha(name);
            }
            break;
        }
    }

    // Optional: batch prewarm all WE shaders referenced by the scene.
    if (m_we && !m_wePrewarmed && prewarmWEEnabled()) {
        m_wePrewarmed = true;
        const bool prewarmMotionVariants = envFlag("SCENE_SHADER_MOTION_PREWARM", false);
        size_t requested = 0;
        size_t motionRequested = 0;
        for (const auto& obj : scene.objects) {
            auto prewarmPass = [&](const ScenePass& pass) {
                if (pass.shaderName.empty()) return;
                if (pass.type == PassType::Copy) return;

                std::map<std::string, int> combos = pass.combos;
                for (const auto& [k, v] : pass.overrideCombos) combos[k] = v;
                auto passHasBoundTextureSlot = [&](int slot) {
                    for (const auto& tb : pass.textures) {
                        if (tb.index == slot && !tb.name.empty()) return true;
                    }
                    for (const auto& [boundSlot, name] : pass.binds) {
                        if (boundSlot == slot && !name.empty()) return true;
                    }
                    return false;
                };
                if (!combos.contains("MASK")) combos["MASK"] = passHasBoundTextureSlot(1) ? 1 : 0;
                if (pass.shaderName == "effects/foliagesway" && !combos.contains("MODE")) combos["MODE"] = 0;
                if (pass.shaderName == "effects/waterwaves" && !combos.contains("TIMEOFFSET")) combos["TIMEOFFSET"] = passHasBoundTextureSlot(2) ? 1 : 0;
                if (pass.shaderName == "effects/waterwaves" && !combos.contains("PERSPECTIVE")) combos["PERSPECTIVE"] = obj.perspective ? 1 : 0;

                (void)m_we->get(pass.shaderName, combos, assets, MTLPixelFormatBGRA8Unorm, /*blendMode*/ 1);
                if (prewarmMotionVariants) {
                    (void)m_we->get(pass.shaderName, combos, assets,
                                    MTLPixelFormatBGRA8Unorm, /*blendMode*/ 1,
                                    std::nullopt, -1, 1, true);
                    motionRequested++;
                }
                requested++;
            };

            for (const auto& p : obj.materialPasses) prewarmPass(p);
            for (const auto& p : obj.effectPasses) prewarmPass(p);
        }
        sLog.out("[WE] prewarm done passes=", requested,
                 " motionVariants=", motionRequested);
    }
}

float SceneRenderer::advanceFrameInputAndClock(
    SceneRuntime& scene,
    float timeSeconds,
    float playbackTimeScale,
    bool preserveSimulationElapsedTime) {
    if (!scene.mousePos01.has_value()) {
        scene.mousePos01 = glm::vec2(0.5f, 0.5f);
    }
    // Debug: force mouse position for headless parallax testing
    static const char* kForceMouseX = cachedGetenv("SCENE_FORCE_MOUSE_X");
    static const char* kForceMouseY = cachedGetenv("SCENE_FORCE_MOUSE_Y");
    static const char* kForceMouseXEnd = cachedGetenv("SCENE_FORCE_MOUSE_X_END");
    static const char* kForceMouseYEnd = cachedGetenv("SCENE_FORCE_MOUSE_Y_END");
    static const int kForceMouseSweepFrames = []() {
        const char* s = ::getenv("SCENE_FORCE_MOUSE_SWEEP_FRAMES");
        return std::max(1, s && *s ? std::atoi(s) : 60);
    }();
    static const float kForceMouseSweepSeconds = []() {
        const char* s = ::getenv("SCENE_FORCE_MOUSE_SWEEP_SECONDS");
        if (!s || !*s) return -1.0f;
        const float value = std::strtof(s, nullptr);
        return std::isfinite(value) && value > 0.0f ? value : -1.0f;
    }();
    if (const char* mx = kForceMouseX; mx && *mx) {
        glm::vec2 pos = *scene.mousePos01;
        pos.x = std::strtof(mx, nullptr);
        if (const char* my = kForceMouseY; my && *my) {
            pos.y = std::strtof(my, nullptr);
        }
        // Optional deterministic A->B sweep for cursor-follow/trail regression
        // captures. Ordinary SCENE_FORCE_MOUSE_X/Y remains a fixed coordinate.
        // Frame-count sweeps remain the compatibility default. A time-based
        // sweep is required for native/FI reference captures: FI deliberately
        // skips retained-current display ticks, so renderer frame counts do
        // not describe the same input trajectory even when scene time does.
        const float sweepT = kForceMouseSweepSeconds > 0.0f
            ? std::clamp(timeSeconds / kForceMouseSweepSeconds, 0.0f, 1.0f)
            : std::clamp(
                  static_cast<float>(m_frameCounter) /
                      static_cast<float>(kForceMouseSweepFrames),
                  0.0f,
                  1.0f);
        if (const char* ex = kForceMouseXEnd; ex && *ex) {
            pos.x = lerp1(pos.x, std::strtof(ex, nullptr), sweepT);
        }
        if (const char* ey = kForceMouseYEnd; ey && *ey) {
            pos.y = lerp1(pos.y, std::strtof(ey, nullptr), sweepT);
        }
        scene.mousePos01 = pos;
        scene.mouseInputActive = true;
    }
    if (envFlag("SCENE_FORCE_POINTER_DOWN", false)) {
        scene.pointerButtonDown = true;
        scene.mouseInputActive = true;
    }
    if (!scene.mousePos01Last.has_value()) {
        scene.mousePos01Last = scene.mousePos01;
    }
    scene.pointerClickPulse = 0.0f;

    float rawDtSeconds = (m_lastTimeSeconds >= 0.0f) ? std::max(0.0f, timeSeconds - m_lastTimeSeconds) : m_smoothedDeltaTime;
    // Upper bound guards against bursts after stalls.  The lower bound is
    // normally 1/240s so a duplicate/stalled timestamp can't freeze motion —
    // but when the host is ramping playback (pause/resume, scale < 1) we let
    // the simulation dt fall all the way to 0 so a paused wallpaper truly
    // stops (puppets + particles included) instead of crawling at the floor.
    // Normal play and the headless md5 path pass scale 1.0 → unchanged.
    const float dtFloor = (playbackTimeScale < 0.999f) ? 0.0f : (1.0f / 240.0f);
    rawDtSeconds = std::clamp(rawDtSeconds, dtFloor, 1.0f / 15.0f);
    // A smoothed dt retains momentum after pause and loses elapsed time when
    // FI changes the Scene-render cadence. Both cases require the exact
    // scene-clock interval; ordinary full-rate rendering retains its legacy
    // low-pass behavior.
    m_smoothedDeltaTime = resolveSceneSimulationDelta(
        rawDtSeconds,
        m_smoothedDeltaTime,
        playbackTimeScale,
        preserveSimulationElapsedTime,
        m_preservedSimulationElapsedTimeLastFrame);
    m_preservedSimulationElapsedTimeLastFrame =
        preserveSimulationElapsedTime;
    const float dtSeconds = m_smoothedDeltaTime;
    m_lastTimeSeconds = timeSeconds;
    return dtSeconds;
}

void SceneRenderer::noteRetainedOutputPresentation(float timeSeconds) {
    if (!std::isfinite(timeSeconds)) return;
    m_lastTimeSeconds = timeSeconds;
    // The retained path is admitted only for structurally non-autonomous
    // scenes. Do not carry its residency into the next simulation interval;
    // an external interaction will invalidate Temporal history separately.
    m_preservedSimulationElapsedTimeLastFrame = false;
}

void SceneRenderer::updateFrameParallax(SceneRuntime& scene, float dtSeconds) {
    if (scene.parallax.enabled) {
        // Match real-WE's camera-parallax solver (IDA sub_140161910) with
        // our port's y-down-centered world convention (which is what
        // screenToCentered produces for authored object origins):
        //   u = clamp(mouse01.x, 0, 1)        // top-left normalized
        //   v = clamp(mouse01.y, 0, 1)        // stay in y-down
        //   targetShift = ((u,v) - 0.5) * m   // y-down-centered, +/-0.5*m
        //   alpha = clamp((1 - delay/3) * 10 * dt, 0, 1)
        //   displacement += (target - displacement) * alpha
        //
        // IDA semantically does `v = 1 - y_in` to flip to y-up.  Our port
        // keeps y-down throughout so we skip the flip; consumers handle
        // the cameraEye Y sign separately (see SceneRendererImageObject.mm).
        const glm::vec2 mousePos = scene.mousePos01.value_or(glm::vec2(0.5f));
        const float u = std::clamp(mousePos.x, 0.0f, 1.0f);
        const float v = std::clamp(mousePos.y, 0.0f, 1.0f);
        const float m = scene.parallax.mouseInfluence;
        const glm::vec2 targetShift((u - 0.5f) * m, (v - 0.5f) * m);
        const float delayCfg = scene.parallax.delay;
        if (delayCfg <= 0.0f) {
            scene.parallaxDisplacement = targetShift;
        } else {
            const float alpha = std::clamp((1.0f - delayCfg / 3.0f) * 10.0f * dtSeconds, 0.0f, 1.0f);
            scene.parallaxDisplacement += (targetShift - scene.parallaxDisplacement) * alpha;
        }
        // Debug: force parallaxDisplacement directly (bypasses smoothing)
        static const char* kForceDispX = cachedGetenv("SCENE_FORCE_DISP_X");
        static const char* kForceDispY = cachedGetenv("SCENE_FORCE_DISP_Y");
        if (const char* dx = kForceDispX; dx && *dx) {
            float fx = std::strtof(dx, nullptr);
            float fy = scene.parallaxDisplacement.y;
            if (const char* dy = kForceDispY; dy && *dy) {
                fy = std::strtof(dy, nullptr);
            }
            scene.parallaxDisplacement = glm::vec2(fx, fy);
        }
    }
}

void SceneRenderer::updateActiveSceneLights(
    const SceneRuntime& scene,
    TransformResolver& transformResolver) {
    auto resolveLightTransform = [&](const SceneLight& light) -> ResolvedTransform {
        return transformResolver.resolveLightTransform(light);
    };
    auto resolveLightVisible = [&](const SceneLight& light) -> bool {
        return transformResolver.resolveLightVisible(light);
    };

    m_activeSceneLights.clear();
    constexpr size_t kMaxSceneLightsPerType = 16;
    for (const auto& light : scene.lights) {
        if (!resolveLightVisible(light)) continue;

        const ResolvedTransform resolvedLight = resolveLightTransform(light);
        const glm::vec3 lightOrigin = resolvedLight.origin;
        const glm::vec3 lightScale = resolvedLight.scale;
        const glm::vec3 lightAngles = resolvedLight.anglesDeg;
        const glm::vec3 lightColor = normalizeAuthoredColor(vec3FromSetting(light.color).value_or(glm::vec3(1.0f)));
        const float lightIntensity = std::max(0.0f, floatFromSetting(light.intensity).value_or(1.0f));
        const float lightRadius = std::max(0.0f, floatFromSetting(light.radius).value_or(1000.0f)) *
                                  std::max(std::max(std::abs(lightScale.x), std::abs(lightScale.y)), std::abs(lightScale.z));
        if (lightIntensity <= 0.0f) continue;

        const glm::vec4 packedColor(lightColor, lightIntensity);
        const glm::vec3 emitDir = rotatedUnitVector(glm::vec3(0.0f, 0.0f, -1.0f), lightAngles);

        bool addedLegacyLight = false;
        auto tryAddLegacyLight = [&](const glm::vec3& legacyPos) {
            if (m_activeSceneLights.legacyCount >= 4) return;
            const size_t idx = m_activeSceneLights.legacyCount++;
            m_activeSceneLights.legacyPositions[idx] = legacyPos;
            m_activeSceneLights.legacyColorRadius[idx] = glm::vec4(lightColor * lightIntensity * lightIntensity, lightRadius);
            if (idx < 3) {
                m_activeSceneLights.legacyColorPremultiplied[idx] = glm::vec4(lightColor * lightIntensity * lightIntensity, 0.0f);
            } else {
                m_activeSceneLights.legacyColorPremultiplied[0].w = lightColor.r * lightIntensity * lightIntensity;
                m_activeSceneLights.legacyColorPremultiplied[1].w = lightColor.g * lightIntensity * lightIntensity;
                m_activeSceneLights.legacyColorPremultiplied[2].w = lightColor.b * lightIntensity * lightIntensity;
            }
            addedLegacyLight = true;
        };

        switch (light.type) {
            case SceneLight::Type::Point: {
                if (m_activeSceneLights.pointColor.size() >= kMaxSceneLightsPerType) break;
                m_activeSceneLights.pointColor.push_back(packedColor);
                m_activeSceneLights.pointOrigin.push_back(glm::vec4(lightOrigin, lightRadius));
                tryAddLegacyLight(lightOrigin);
            } break;
            case SceneLight::Type::Spot: {
                if (m_activeSceneLights.spotColor.size() >= kMaxSceneLightsPerType) break;
                const float outerCone = floatFromSetting(light.outerCone).value_or(45.0f);
                m_activeSceneLights.spotColor.push_back(packedColor);
                m_activeSceneLights.spotOrigin.push_back(glm::vec4(lightOrigin, lightRadius));
                m_activeSceneLights.spotDirection.push_back(glm::vec4(emitDir, coneCosineFromDegrees(outerCone)));
                tryAddLegacyLight(lightOrigin);
            } break;
            case SceneLight::Type::Tube: {
                if (m_activeSceneLights.tubeColor.size() >= kMaxSceneLightsPerType) break;
                const float sourceSize = std::max(0.0f, floatFromSetting(light.lightSourceSize).value_or(lightRadius));
                const glm::vec3 axis = rotatedUnitVector(glm::vec3(1.0f, 0.0f, 0.0f), lightAngles);
                const glm::vec3 halfSpan = axis * (sourceSize * 0.5f);
                const glm::vec3 originA = lightOrigin - halfSpan;
                const glm::vec3 originB = lightOrigin + halfSpan;
                m_activeSceneLights.tubeColor.push_back(packedColor);
                m_activeSceneLights.tubeOriginA.push_back(glm::vec4(originA, lightRadius));
                m_activeSceneLights.tubeOriginB.push_back(glm::vec4(originB, lightRadius));
                tryAddLegacyLight(0.5f * (originA + originB));
            } break;
            case SceneLight::Type::Directional: {
                if (m_activeSceneLights.directionalColor.size() >= kMaxSceneLightsPerType) break;
                // WE directional lights use local -X as the direction from a
                // shaded surface toward the light.  Spot lights use the -Z
                // emitter axis, so sharing `emitDir` here rotates the sun by
                // 90 degrees (Saturn RDC EID428: -0.996719,0,0.080936).
                const glm::vec3 worldToLight =
                    rotatedUnitVector(glm::vec3(-1.0f, 0.0f, 0.0f), lightAngles);
                const glm::vec4 directionalColor(lightColor * lightIntensity, 1.0f);
                m_activeSceneLights.directionalColor.push_back(directionalColor);
                m_activeSceneLights.directionalDirection.push_back(glm::vec4(worldToLight, 0.0f));
                if (envFlag("SCENE_LIGHT_TRACE", false)) {
                    sLog.out("[SceneLightTrace] id=", light.id,
                             " type=directional angles=", lightAngles.x, ",",
                             lightAngles.y, ",", lightAngles.z,
                             " color=", directionalColor.x, ",", directionalColor.y, ",",
                             directionalColor.z, ",", directionalColor.w,
                             " direction=", worldToLight.x, ",",
                             worldToLight.y, ",", worldToLight.z);
                }
            } break;
        }

        (void)addedLegacyLight;
    }
}

void SceneRenderer::refreshLayerCompositeSourceIds(
    const SceneRuntime& scene,
    TransformResolver& transformResolver,
    const PreparedRenderPlanCache& preparedPlan) {
    // Collect object ids that other passes sample as `_rt_imageLayerComposite_<id>_*`
    // texture sources (e.g. lost_cat's Clouds LAYER2 g_Texture3 reads the invisible
    // 4x4 "(necessary for layered clouds)" object's composite RT).  Such objects must
    // run their local material/effect chain to populate that RT even when invisible,
    // so they are exempt from the blanket invisible-object early-out in
    // renderImageObjectImpl.  Narrow allow-list (NOT all invisible objects) so the
    // m3 invisible-object perf guard is preserved.
    m_layerCompositeSourceIds = preparedPlan.imageLayerCompositeSourceIds;
    {
        for (size_t i = 0; i < scene.models.size(); ++i) {
            if (transformResolver.resolveModelVisible(scene.models[i])) {
                for (int objectId : preparedPlan.modelLayerCompositeSourceIds[i]) {
                    m_layerCompositeSourceIds.insert(objectId);
                }
            }
        }
        if (envFlag("SCENE_LAYER_COMPOSITE_SOURCE_TRACE", false)) {
            std::vector<int> ids(m_layerCompositeSourceIds.begin(), m_layerCompositeSourceIds.end());
            std::sort(ids.begin(), ids.end());
            std::ostringstream oss;
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i) oss << ',';
                oss << ids[i];
            }
            sLog.out("[LayerCompositeSource] scanned ids=", oss.str());
        }
    }
}

} // namespace SceneRuntime
