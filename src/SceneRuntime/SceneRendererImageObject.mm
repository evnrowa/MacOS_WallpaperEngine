// SceneRendererImageObject.mm - renderImageObject extracted from SceneRenderer::render().
#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#import <Foundation/Foundation.h>
#import <CoreText/CoreText.h>

#include "Metal/RenderTargetPool.h"
#include "Metal/MetalPipelineCache.h"
#include "Metal/MetalRenderer.h"
#include "Metal/SignpostScope.h"
#include "Metal/WEEffectPipelineCache.h"
#include "Assets/TextureLoader.h"
#include "EvaluatedScene.h"
#include "TransformResolver.h"
#include "PuppetAnimationController.h"
#include "ViewportPlacement.h"
#include "PuppetPipeline.h"
#include "PuppetRenderPlan.h"
#include "PuppetEffectRuntimePlan.h"
#include "PuppetSparseEffectPlan.h"
#include "PuppetEffectCandidateRegistry.h"
#include "PuppetEffectDirectSource.h"
#include "SceneRendererPuppetEffectCompact.h"
#include "SceneRendererPuppetSparseEffect.h"
#include "Metal/EffectDomainTransform.h"

#include "WallpaperEngine/Logging/Log.h"
#include "WallpaperEngine/Data/Assets/Texture.h"

#include <unordered_set>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <functional>
#include <limits>
#include <optional>
#include <sstream>
#include <vector>
#include <unordered_map>
#include <nlohmann/json.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "SceneFakeClock.h"
#include "HashCombine.h"
#include "TextPropAccessors.h"
#include "TextLayerRasterScale.h"
#include "TextLayerRasterUtils.h"
#include "TextLayerRenderer.h"
#include "ImageObjectPassReaders.h"
#include "ImageObjectEffectPredicates.h"
#include "EffectIdentityBypass.h"
#include "ImageObjectDeferredFinalGeom.h"
#include "SceneRendererImageDirectScene.h"
#include "SceneRendererDeferredFinalROI.h"
#include "SceneRendererMaterialPrepassCache.h"
#include "ShaderMotionTextures.h"
#include "PuppetSkinDeltaStats.h"
#include "SceneBillboardProjection.h"
#include "SceneQuadAlignment.h"
#include "SceneRendererHelpers.h"
#include "SceneTextGeometry.h"
#include "SceneCompositeColorPolicy.h"
#include "SceneShaderPassPredicates.h"
#include "SceneShaderMetadata.h"
#include "SceneRendererEffectProfile.h"
#include "EffectInputJndProbe.h"
#include "TemporalJitterProjection.h"
#include "Script/WEScriptRuntime.h"

namespace SceneRuntime {

// File-scope static caches for shader combo slot lookups.
static std::unordered_map<std::string, std::map<std::string, int>> s_imageObjComboSlots1;
static std::unordered_map<std::string, std::map<std::string, int>> s_imageObjComboSlots2;
static std::unordered_map<std::string, std::map<int, std::string>> s_imageObjSamplerModes;
static std::unordered_map<std::string, bool> s_imageObjDeferredFinalLocalRtSafe;


static vector_float2 vectorFloat2(glm::vec2 v) {
    return vector_float2{v.x, v.y};
}

// puppetSkinTraceObjectId / PuppetSkinDeltaStats / puppetSkinDeltaStats (SCENE_PUPPET_SKIN_TRACE
// debug helpers) now live in PuppetSkinDeltaStats.h (included above).

// struct TextLayerTextureSize now lives in TextLayerRenderer.h (included above).

// hashCombineValue now lives in HashCombine.h (included above).

// s_textCgFontCache / s_textFontCache / s_textMeasureCache + the cache key types now live in
// TextLayerRenderer.mm (private to that TU).

void clearImageObjectStaticCaches() {
    s_imageObjComboSlots1.clear();
    s_imageObjComboSlots2.clear();
    s_imageObjDeferredFinalLocalRtSafe.clear();
    clearDeferredFinalRoiState();
    clearTextLayerCaches();
}

const SceneRenderer::ImageLayerRtNames& SceneRenderer::getImageLayerRtNames(int objId) {
    auto it = m_imageLayerRtNames.find(objId);
    if (it != m_imageLayerRtNames.end()) return it->second;
    const std::string idStr = std::to_string(objId);
    ImageLayerRtNames names;
    names.pingA = "_rt_imageLayerComposite_" + idStr + "_a";
    names.pingB = "_rt_imageLayerComposite_" + idStr + "_b";
    names.distortPingA = "_rt_imageLayerComposite_" + idStr + "_distort_a";
    names.distortPingB = "_rt_imageLayerComposite_" + idStr + "_distort_b";
    auto [insIt, _] = m_imageLayerRtNames.emplace(objId, std::move(names));
    return insIt->second;
}

// ensureShaderMotionLocalTexture / ensureShaderMotionZeroTexture / snapshotShaderMotionTexture /
// ensureShaderMotionCoverageTexture (shader-motion RG16F/R8 texture management over a caller-owned
// cache) now live in ShaderMotionTextures.h (included above). NOTE: SceneRenderer.mm still has its
// own static ensureShaderMotionCoverageTexture / ensureShaderMotionTexture copies — a future
// cross-file de-dup could route both through this header.

// textPropString / textPropBool / textPropInt now live in TextPropAccessors.h (included above).

static std::tm currentLocalTime() {
    // Honor the injectable fake clock (SCENE_FAKE_CLOCK[_EPOCH]) so the rendered clock TEXT is
    // deterministic in headless (otherwise std::time makes two captures minutes apart differ in the
    // clock region — the confound that made the media/clock UI un-A/B-able). Real clock when unset.
    const auto fakeMs = ::SceneRuntime::sceneFakeClockBaseMs();
    const std::time_t now = fakeMs ? (std::time_t)(*fakeMs / 1000) : std::time(nullptr);
    std::tm out{};
#if defined(_WIN32)
    localtime_s(&out, &now);
#else
    localtime_r(&now, &out);
#endif
    return out;
}

static std::string twoDigits(int value) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "%02d", value);
    return std::string(buf);
}

static void replaceAllAscii(std::string& value, const std::string& needle, const std::string& replacement) {
    if (needle.empty()) return;
    size_t pos = 0;
    while ((pos = value.find(needle, pos)) != std::string::npos) {
        value.replace(pos, needle.size(), replacement);
        pos += replacement.size();
    }
}

static std::string formatYearToken(const std::tm& tm, size_t digits) {
    std::string year = std::to_string(tm.tm_year + 1900);
    if (digits == 0) return year;
    if (digits < year.size()) return year.substr(year.size() - digits);
    if (digits > year.size()) year.insert(year.begin(), digits - year.size(), '0');
    return year;
}

static std::string formatWEClockText(const std::tm& tm, const std::string& format) {
    std::tm jtm = tm;
    std::time_t local = std::mktime(&jtm);
    if (local != (std::time_t)-1) {
        local -= 6 * 60 * 60;
#if defined(_WIN32)
        localtime_s(&jtm, &local);
#else
        localtime_r(&local, &jtm);
#endif
    }

    const int hour24 = std::clamp(tm.tm_hour, 0, 23);
    const int hour12 = (hour24 % 12) == 0 ? 12 : (hour24 % 12);
    const int jHour = hour24 > 5 ? hour24 : hour24 + 24;

    static const char* kDaysEn[] = {
        "Sun.", "Mon.", "Tues.", "Wed.", "Thur.", "Fri.", "Sat."
    };
    static const char* kPeriodsEn[] = {"am", "am", "pm", "pm"};

    std::string out = format;
    for (size_t pos = 0; pos < out.size();) {
        if (out[pos] != 'y') {
            ++pos;
            continue;
        }
        size_t end = pos + 1;
        while (end < out.size() && out[end] == 'y') ++end;
        const std::string replacement = formatYearToken(tm, end - pos);
        out.replace(pos, end - pos, replacement);
        pos += replacement.size();
    }

    replaceAllAscii(out, "MM", twoDigits(tm.tm_mon + 1));
    replaceAllAscii(out, "dd", twoDigits(tm.tm_mday));
    replaceAllAscii(out, "hh", twoDigits(hour12));
    replaceAllAscii(out, "HH", twoDigits(hour24));
    replaceAllAscii(out, "JM", twoDigits(jtm.tm_mon + 1));
    replaceAllAscii(out, "Jd", twoDigits(jtm.tm_mday));
    replaceAllAscii(out, "JH", twoDigits(jHour));
    replaceAllAscii(out, "mm", twoDigits(tm.tm_min));
    replaceAllAscii(out, "ss", twoDigits(tm.tm_sec));

    const int wday = std::clamp(tm.tm_wday, 0, 6);
    const int jwday = std::clamp(jtm.tm_wday, 0, 6);
    replaceAllAscii(out, "[JW]", kDaysEn[jwday]);
    replaceAllAscii(out, "[W]", kDaysEn[wday]);
    replaceAllAscii(out, "[P]", kPeriodsEn[std::clamp(hour24 / 6, 0, 3)]);
    replaceAllAscii(out, "\\n", "\n");
    return out;
}

// LIVE-VALIDATION PENDING (HARD STOP): the media-residue / thumbnail helper group below
// (mediaEnvString, renderMediaIntegrationActive, stoppedMediaResidueCullGrace*,
// passUsesMediaThumbnail, objectUsesMediaThumbnail, shouldCullStoppedMediaResidue) implements
// the media component's stopped-residue culling + thumbnail detection — LIVE-media-UI behavior the
// headless gate CANNOT validate (no real NowPlaying; the core regression never renders the media
// component). Extracting/refactoring these requires live A/B per docs/rendering/HEADLESS_REFACTOR_PLAN.md;
// verbatim-only otherwise. Do NOT refactor their semantics autonomously.
static std::string mediaEnvString(const char* name) {
    const char* raw = ::getenv(name);
    return raw ? std::string(raw) : std::string();
}

static bool renderMediaIntegrationActive() {
    const NowPlayingSnapshot np = nowPlaying().get();
    return mediaUiActiveFromNowPlayingOrEnv(np);
}

static float stoppedMediaResidueCullGraceSeconds() {
    static const float kGraceSeconds = []() -> float {
        float ms = 2000.0f;
        if (const char* s = std::getenv("SCENE_MEDIA_COLLAPSE_MS"); s && s[0]) {
            char* end = nullptr;
            const float parsed = std::strtof(s, &end);
            if (end && *end == '\0' && std::isfinite(parsed)) ms = parsed;
        }
        return std::max(0.0f, ms * 0.001f);
    }();
    return kGraceSeconds;
}

static bool stoppedMediaResidueCullGraceActive(const SceneRuntime& scene, float timeSeconds) {
    const float graceSeconds = stoppedMediaResidueCullGraceSeconds();
    if (graceSeconds <= 0.0f) return false;
    if (!scene.mediaScriptAnimationHadPlayback || scene.mediaScriptAnimationPlaying) return false;
    const float elapsed = timeSeconds - scene.mediaScriptAnimationStopTime;
    return elapsed >= 0.0f && elapsed < graceSeconds;
}

static bool passUsesMediaThumbnail(const ScenePass& p) {
    auto mediaName = [](const std::string& name) {
        return name == "$mediaPreviousThumbnail" || name == "$mediaThumbnail";
    };
    for (const auto& tb : p.textures)
        if (mediaName(tb.name)) return true;
    for (const auto& [slot, name] : p.binds) {
        (void)slot;
        if (mediaName(name)) return true;
    }
    return false;
}

static bool objectHasAuthoredMaterialTexture(const SceneObject& obj) {
    auto authoredTexture = [](const std::string& name) {
        if (name.empty() || name == "previous") return false;
        if (name == "$mediaPreviousThumbnail" || name == "$mediaThumbnail") return false;
        return !isRtName(name);
    };
    for (const auto& p : obj.materialPasses) {
        for (const auto& tb : p.textures) {
            if (authoredTexture(tb.name)) return true;
            if (authoredTexture(tb.fallbackName)) return true;
        }
        for (const auto& [slot, name] : p.binds) {
            (void)slot;
            if (authoredTexture(name)) return true;
        }
    }
    return false;
}

static bool objectUsesMediaThumbnail(const SceneObject& obj) {
    for (const auto& p : obj.materialPasses)
        if (passUsesMediaThumbnail(p)) return true;
    for (const auto& p : obj.effectPasses)
        if (passUsesMediaThumbnail(p)) return true;
    return false;
}

static bool shouldCullStoppedMediaResidue(const SceneObject& obj) {
    if (renderMediaIntegrationActive()) return false;
    // Paused keeps current media (WE semantics): capability-matched artwork consumers must stay
    // visible while paused-with-artwork; only a true no-media state culls them. The name-based
    // xy residue guards below intentionally keep the UI predicate (paused folds the panel).
    const NowPlayingSnapshot npCull = nowPlaying().get();
    const bool pausedDataPresent = npCull.active && nowPlayingHasThumbnail(npCull) &&
                                   playbackStateHasCurrentMedia(npCull.playback);
    if (!pausedDataPresent &&
        objectUsesMediaThumbnail(obj) && !objectHasAuthoredMaterialTexture(obj)) return true;
    // Legacy residue guard for xy's expanded audio visualizer pieces. These are not
    // $mediaThumbnail users, so the media-texture capability predicate above cannot classify them.
    if (obj.name.find("音频可视化(封面)") != std::string::npos) return true;
    if (obj.name.find("音频可视化 (展开后)") != std::string::npos) return true;
    return false;
}

static std::optional<std::string> resolveMediaTextLayerContent(const SceneObject& obj) {
    if (obj.textScript.find("mediaPropertiesChanged") == std::string::npos) {
        return std::nullopt;
    }

    // Prefer the LIVE now-playing state (the AppleScript poll writes this shared snapshot); the
    // SCENE_MEDIA_* env vars are only the headless/test surface. Without this bridge the live app's
    // media text layers (xy's 标题 / 艺术家与专辑) stayed empty — the poll never setenv's, it feeds
    // nowPlaying(), mirroring dispatchMediaEventsFromEnv's np.active ? np : env preference.
    const NowPlayingSnapshot np = nowPlaying().get();
    const bool liveMediaActive = nowPlayingMediaUiActive(np);
    const std::string envPlayback = mediaEnvString("SCENE_MEDIA_PLAYBACK");
    const bool envMediaActive = !np.active && playbackStateExpandsMediaUi(envPlayback) &&
        (mediaEnvString("SCENE_MEDIA_HAS_THUMBNAIL") == "1" ||
         mediaEnvString("SCENE_MEDIA_HAS_THUMBNAIL") == "true" ||
         !mediaEnvString("SCENE_MEDIA_THUMBNAIL").empty() ||
         !mediaEnvString("SCENE_MEDIA_THUMBNAIL_TEXTURE").empty());
    if (!liveMediaActive && !envMediaActive) {
        return std::nullopt;
    }
    auto field = [&](const char* envName, const std::string& live) {
        return (liveMediaActive && !live.empty()) ? live : mediaEnvString(envName);
    };

    if (obj.textScript.find("event.title") != std::string::npos) {
        const std::string title = field("SCENE_MEDIA_TITLE", np.title);
        if (!title.empty()) return title;
    }

    if (obj.textScript.find("event.artist") != std::string::npos ||
        obj.textScript.find("event.albumTitle") != std::string::npos) {
        const std::string artist = field("SCENE_MEDIA_ARTIST", np.artist);
        const std::string album = field("SCENE_MEDIA_ALBUM", np.album);
        if (!artist.empty() && !album.empty()) return artist + " - " + album;
        if (!artist.empty()) return artist;
        if (!album.empty()) return album;
    }

    return std::nullopt;
}

static std::string resolveTextLayerContent(const SceneObject& obj) {
    if (auto mediaText = resolveMediaTextLayerContent(obj)) {
        return *mediaText;
    }
    if (obj.textScript.find("shared.currentTODState") != std::string::npos &&
        obj.textScript.find("scriptProperties.dayText") != std::string::npos &&
        obj.textScript.find("scriptProperties.nightText") != std::string::npos) {
        const std::tm tm = currentLocalTime();
        const bool isNight = tm.tm_hour >= 12;
        return textPropString(obj, isNight ? "nightText" : "dayText", obj.text);
    }

    if (obj.textScript.find("getHours") != std::string::npos ||
        obj.textScript.find("getMinutes") != std::string::npos) {
        const std::tm tm = currentLocalTime();
        const bool use24 = textPropBool(obj, "use24hFormat", true);
        const bool showSeconds = textPropBool(obj, "showSeconds", false);
        const bool displayDate = textPropBool(obj, "displayDate", false);
        const std::string delimiter = textPropString(obj, "delimiter", ":");
        const bool lowerMeridiem =
            obj.textScript.find("' pm'") != std::string::npos ||
            obj.textScript.find("\" pm\"") != std::string::npos;
        int hour = tm.tm_hour;
        const bool isPm = hour >= 12;
        if (!use24) {
            hour %= 12;
            if (hour == 0) hour = 12;
        }
        std::string result = twoDigits(hour) + delimiter + twoDigits(tm.tm_min);
        if (showSeconds) result += delimiter + twoDigits(tm.tm_sec);
        if (!use24) {
            result += lowerMeridiem
                ? (isPm ? " pm" : " am")
                : (isPm ? " PM" : " AM");
        }
        if (displayDate) {
            const std::string day = twoDigits(tm.tm_mday);
            const std::string month = twoDigits(tm.tm_mon + 1);
            const std::string year = std::to_string(tm.tm_year + 1900);
            const bool useMMDDYYYY = textPropBool(obj, "useMMDDYYYY", false);
            const bool useYYYYMMDD = textPropBool(obj, "useYYYYMMDD", false);
            if (useMMDDYYYY) {
                result += "\n" + month + "/" + day + "/" + year;
            } else if (useYYYYMMDD) {
                result += "\n" + year + "/" + month + "/" + day;
            } else {
                result += "\n" + day + "/" + month + "/" + year;
            }
        }
        return result;
    }

    if (obj.textScript.find("shared.getTimeText") != std::string::npos ||
        obj.textScript.find("Date.prototype.format") != std::string::npos ||
        obj.textScript.find("clockUpdate") != std::string::npos) {
        const std::tm tm = currentLocalTime();
        const std::string format = textPropString(obj, "format", obj.text);
        if (!format.empty()) {
            return formatWEClockText(tm, format);
        }
    }

    if (obj.textScript.find("getDay") != std::string::npos ||
        obj.textScript.find("getMonth") != std::string::npos ||
        obj.text.find("<Date>") != std::string::npos ||
        obj.text == "DAY") {
        const std::tm tm = currentLocalTime();
        const int monthFormat = textPropInt(obj, "monthFormat", 2);
        const int dayFormat = textPropInt(obj, "dayFormat", 2);
        const bool showDay = textPropBool(obj, "showDay", obj.text == "DAY");
        const bool alignVertical = textPropBool(obj, "alignVertical", false);
        const bool useDelimiter = textPropBool(obj, "useDelimiter", false);
        std::string delimiter = useDelimiter ? textPropString(obj, "addDelimiter", "/") : " ";
        const std::string newLine = alignVertical ? "\n" : "";

        static const char* kMonthsNumeric[] = {
            "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"
        };
        static const char* kMonthsAbbr[] = {
            "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
            "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"
        };
        static const char* kMonthsFull[] = {
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December"
        };
        static const char* kDaysAbbr[] = {
            "Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"
        };
        static const char* kDaysFull[] = {
            "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"
        };
        static const char* kDaysSpacedAbbr[] = {
            "S U N", "M O N", "T U E", "W E D", "T H U", "F R I", "S A T"
        };
        static const char* kDaysSpacedFull[] = {
            "S U N D A Y", "M O N D A Y", "T U E S D A Y", "W E D N E S D A Y",
            "T H U R S D A Y", "F R I D A Y", "S A T U R D A Y"
        };

        const bool spacedDays = obj.textScript.find("S U N") != std::string::npos;
        const bool spacedMonths = obj.textScript.find("' JAN '") != std::string::npos;
        const int monthIndex = std::clamp(tm.tm_mon, 0, 11);
        const int dayIndex = std::clamp(tm.tm_wday, 0, 6);

        const char* month = kMonthsAbbr[monthIndex];
        if (monthFormat == 1) month = kMonthsNumeric[monthIndex];
        else if (monthFormat == 3) month = kMonthsFull[monthIndex];

        std::string monthStr = month;
        if (monthFormat == 2 && spacedMonths) {
            monthStr = " " + monthStr + " ";
        }

        const char* day = dayFormat == 1
            ? (spacedDays ? kDaysSpacedAbbr[dayIndex] : kDaysAbbr[dayIndex])
            : (spacedDays ? kDaysSpacedFull[dayIndex] : kDaysFull[dayIndex]);

        if (showDay && (obj.text == "DAY" ||
                        obj.textScript.find("return day[date.getDay()]      }") != std::string::npos ||
                        (obj.textScript.find("return day[date.getDay()]") != std::string::npos &&
                         obj.textScript.find("return day[date.getDay()] +") == std::string::npos))) {
            return std::string(day);
        }

        if (showDay && obj.textScript.find("date.getDate()") != std::string::npos) {
            return std::string(day) + newLine + " " +
                   std::to_string(tm.tm_mday) + delimiter + monthStr + delimiter +
                   std::to_string(tm.tm_year + 1900);
        }

        return std::to_string(tm.tm_mday) + delimiter + monthStr + delimiter +
               std::to_string(tm.tm_year + 1900);
    }

    // Known clock/date scripts have deterministic native resolvers above. Their init()
    // commonly returns a temporary "Loading..." until a shared interval event fires, so
    // resolve those first. For other scripts obj.text already contains any JS return/readback
    // value (including stateful typewriter text), and authored static text remains the fallback.
    return obj.text;
}

// cfStringFromStd now lives in TextLayerRasterUtils.h (included above).

// cachedTextLayerCgFont / createTextLayerFont / measureTextLayerTextureSize /
// measureTextLayerTextureSizeCached / createTextLayerTexture now live in
// TextLayerRenderer.{h,mm} (included above).


void SceneRenderer::applySamplerComboDefaultsCtx(
    RenderFrameContext& ctx,
    const std::string& shaderName,
    const std::array<std::string, 16>& names,
    std::map<std::string, int>& combos) {
    auto& assets = *ctx.assets;
    if (shaderName.empty()) return;
    auto it = s_imageObjComboSlots1.find(shaderName);
    if (it == s_imageObjComboSlots1.end()) {
        try {
            const std::string fsSrc = assets.fragmentShader(shaderName);
            it = s_imageObjComboSlots1.emplace(shaderName, parseSamplerComboSlots(fsSrc)).first;
        } catch (...) {
            it = s_imageObjComboSlots1.emplace(shaderName, std::map<std::string, int>{}).first;
        }
    }
    for (const auto& [combo, slot] : it->second) {
        if (combos.contains(combo)) continue;
        if (slot < 0 || slot >= 16) continue;
        combos[combo] = names[slot].empty() ? 0 : 1;
    }
}

int SceneRenderer::samplerComboSlotCtx(
    RenderFrameContext& ctx,
    const std::string& shaderName,
    const std::string& combo,
    int fallbackSlot) {
    auto& assets = *ctx.assets;
    if (shaderName.empty()) return fallbackSlot;
    auto it = s_imageObjComboSlots2.find(shaderName);
    if (it == s_imageObjComboSlots2.end()) {
        try {
            const std::string fsSrc = assets.fragmentShader(shaderName);
            it = s_imageObjComboSlots2.emplace(shaderName, parseSamplerComboSlots(fsSrc)).first;
        } catch (...) {
            it = s_imageObjComboSlots2.emplace(shaderName, std::map<std::string, int>{}).first;
        }
    }
    if (const auto found = it->second.find(combo); found != it->second.end()) {
        return found->second;
    }
    return fallbackSlot;
}

const std::map<int, std::string>& SceneRenderer::samplerModesForShaderCtx(
    RenderFrameContext& ctx, const std::string& shaderName) {
    auto& assets = *ctx.assets;
    auto it = s_imageObjSamplerModes.find(shaderName);
    if (it != s_imageObjSamplerModes.end()) return it->second;
    std::map<int, std::string> modes;
    try {
        modes = parseSamplerModes(assets.fragmentShader(shaderName));
    } catch (...) {}
    try {
        const auto vertexModes = parseSamplerModes(assets.vertexShader(shaderName));
        modes.insert(vertexModes.begin(), vertexModes.end());
    } catch (...) {}
    return s_imageObjSamplerModes.emplace(shaderName, std::move(modes)).first->second;
}

void SceneRenderer::applyLegacyMaskRemapCtx(
    RenderFrameContext& ctx,
    const std::string& shaderName,
    std::array<id<MTLTexture>, 16>& texSlots,
    std::array<std::string, 16>& texNames) {
    auto& assets = *ctx.assets;
    constexpr int legacyExportSlot = 1;
    const bool looksLikeLegacyMask =
        texNames[legacyExportSlot].rfind("masks/", 0) == 0 ||
        texNames[legacyExportSlot].rfind("_rt_alignedMask_", 0) == 0;
    if (!looksLikeLegacyMask || texSlots[legacyExportSlot] == nil) {
        return;
    }

    // CRITICAL: skip remap when slot1 is the shader's flow-direction map
    // (RG-encoded direction texture, declared as `mode:"flowmask"`).
    // shake.frag and waterflow.frag both put flowmask at g_Texture1; the
    // file is conventionally named "masks/<effect>_mask_<hash>" but
    // semantically it carries the per-pixel X/Y direction in R/G channels,
    // not just opacity.  Without this guard, the remap moves the texture
    // to slot 3 (MASK), leaves slot 1 empty → flowMask = (0.498-0.498)*2
    // = 0 → no animation visible.  This was the user-reported "no wave
    // motion on long_island" bug.
    static std::map<std::string, std::set<int>> s_flowmaskSlotCache;
    auto fmIt = s_flowmaskSlotCache.find(shaderName);
    if (fmIt == s_flowmaskSlotCache.end()) {
        std::set<int> flowmaskSlots;
        try {
            const std::string fsSrc = assets.fragmentShader(shaderName);
            flowmaskSlots = parseFlowmaskSlots(fsSrc);
        } catch (...) {}
        try {
            const std::string vsSrc = assets.vertexShader(shaderName);
            auto vsFlow = parseFlowmaskSlots(vsSrc);
            for (int s : vsFlow) flowmaskSlots.insert(s);
        } catch (...) {}
        fmIt = s_flowmaskSlotCache.emplace(shaderName, std::move(flowmaskSlots)).first;
    }
    const int maskSlot = samplerComboSlotCtx(ctx, shaderName, "MASK", 3);
    if (maskSlot < 0 || maskSlot >= 16 || maskSlot == legacyExportSlot) return;
    if (!texNames[maskSlot].empty() || texSlots[maskSlot] != nil) return;

    if (fmIt->second.count(legacyExportSlot)) {
        // slot1 IS a flow direction map (RG-encoded).  An earlier fix
        // here also COPIED slot 1 into slot 3 to act as the shake/
        // waterflow opacity MASK, on the theory the file doubled as
        // both flow direction and opacity.  That theory is wrong for
        // most artist-supplied flowmaps:
        //   * R channel of a flowmap encodes flow.x in [0,1] with
        //     0.498 ≈ "no flow direction"
        //   * R == 0.498 mid-grey IS NOT "50% opacity" — but the
        //     shader's MASK branch reads it as such, producing
        //     `mix(unshifted, shifted, 0.5)` = a visible double-image
        //     ghost over flat-direction regions.
        //
        // Correct WE behaviour: leave slot 3 unbound when the artist
        // didn't supply a separate opacity mask.  The shader's
        // applySamplerComboDefaults will then set MASK=0, taking the
        // `#else` branch which is just `sample(slot0, shifted_uv)` —
        // no mix, no ghost.  Wave/foliage edges still composite
        // correctly because they sample alpha=0 outside the shape;
        // there's no "black coast seam" because Normal blending of
        // alpha=0 = no contribution.
        //
        // SCENE_LEGACY_FLOWMASK_AS_OPACITY=1 restores the old copy
        // behaviour for diagnostics.
        static const bool kRestoreCopyMask = []() {
            const char* s = ::getenv("SCENE_LEGACY_FLOWMASK_AS_OPACITY");
            return s && s[0] == '1' && s[1] == '\0';
        }();
        if (kRestoreCopyMask) {
            texSlots[maskSlot] = texSlots[legacyExportSlot];
            texNames[maskSlot] = texNames[legacyExportSlot];
        }
        return;  // keep slot1 in place either way
    }

    // A path under masks/ describes where an asset was exported, not what the
    // shader consumes it as. depthparallax is the important counterexample:
    // its depth map is exported as masks/depthparallax_mask_*, but slot 1 is
    // declared mode:"depth". Moving it to the MASK slot leaves g_Texture1
    // black and turns a depth effect into a flat/opposing translation.
    const auto& samplerModes = samplerModesForShaderCtx(ctx, shaderName);
    if (const auto modeIt = samplerModes.find(legacyExportSlot);
        modeIt != samplerModes.end() &&
        !samplerModeAllowsLegacyOpacityMaskRemap(modeIt->second)) {
        return;
    }

    texSlots[maskSlot] = texSlots[legacyExportSlot];
    texNames[maskSlot] = texNames[legacyExportSlot];
    texSlots[legacyExportSlot] = nil;
    texNames[legacyExportSlot].clear();
}

bool SceneRenderer::shaderAllowsDeferredFinalLocalRTCtx(
    RenderFrameContext& ctx, const std::string& shaderName) {
    auto& assets = *ctx.assets;
    if (shaderName.empty()) return false;
    if (auto it = s_imageObjDeferredFinalLocalRtSafe.find(shaderName);
        it != s_imageObjDeferredFinalLocalRtSafe.end()) {
        return it->second;
    }

    bool safe = true;
    try {
        const std::string fsSrc = assets.fragmentShader(shaderName);
        const std::string vsSrc = assets.vertexShader(shaderName);
        // Local RT changes the physical render target size for the first
        // stage. Keep shaders that explicitly key off framebuffer size or
        // fragment coordinates on the direct path until we can pass an
        // authored destination size into those builtins.
        safe = fsSrc.find("g_Screen") == std::string::npos &&
               fsSrc.find("gl_FragCoord") == std::string::npos &&
               vsSrc.find("g_Screen") == std::string::npos &&
               vsSrc.find("gl_FragCoord") == std::string::npos;
    } catch (...) {
        safe = false;
    }
    s_imageObjDeferredFinalLocalRtSafe.emplace(shaderName, safe);
    return safe;
}

void SceneRenderer::dumpObjectRtTextureCtx(
    RenderFrameContext& ctx, const SceneObject& obj, bool dumpObjectRt,
    int& dumpObjectRtIndex, id<MTLTexture> tex, const std::string& stage) {
    if (!dumpObjectRt || !tex) return;
    endSceneEncoderCtx(ctx, EncoderBreakReason::Debug);
    std::ostringstream label;
    label << "obj" << obj.id << "_" << dumpObjectRtIndex++ << "_" << stage;
    scheduleObjectRtDump(ctx.cmd, tex, label.str());
}


// Resolve a localized effect-target name through the per-object alias map.
// Hoisted verbatim from the renderImageObjectImpl [&] lambda (captured the map).
std::string SceneRenderer::resolveLocalizedEffectTargetCtx(
    const ScenePass& pass, const std::string& targetName,
    const std::unordered_map<std::string, std::string>& localizedEffectTargetAliases) {
    if (auto it = localizedEffectTargetAliases.find(localEffectAliasKey(pass, targetName));
        it != localizedEffectTargetAliases.end()) {
        return it->second;
    }
    if (auto it = localizedEffectTargetAliases.find(localEffectAliasFallbackKey(targetName));
        it != localizedEffectTargetAliases.end()) {
        return it->second;
    }
    return targetName;
}

// Effect-pass debug trace (env-gated; behavior-neutral). Hoisted verbatim from the
// renderImageObjectImpl [&] lambda.
void SceneRenderer::traceEffectPassCtx(const SceneObject& obj, bool effectPassTraceObject,
                                       size_t effectPassIndex, const ScenePass& pass,
                                       const char* stage, const std::string& extra) {
    if (!effectPassTraceObject) return;
    sLog.out("[EffectPassTrace] obj=", obj.id,
             " name=", obj.name,
             " idx=", (int)effectPassIndex,
             " effect=", pass.effectInstanceId.value_or(-1),
             " shader=", pass.shaderName.empty() ? std::string("<empty>") : pass.shaderName,
             " target=", pass.target.has_value() ? *pass.target : std::string("-"),
             " source=", pass.source.has_value() ? *pass.source : std::string("-"),
             " visible=", scenePassEffectVisible(pass) ? 1 : 0,
             " stage=", stage,
             extra.empty() ? std::string() : (" " + extra));
}





void SceneRenderer::renderImageObjectImpl(RenderFrameContext& ctx,
                                          const SceneObject& obj,
                                          bool compositeToScene) {
    // Draw helpers are shared by image/model/dynamic-layer paths. Clear the
    // transient image-owned spritesheet controller before any early return so
    // one object's frame can never leak into the next object.
    m_activeTextureAnimationDraw.reset();
    // -- Alias context members --
    auto& scene = *ctx.scene;
    auto& assets = *ctx.assets;
    auto& cmd = ctx.cmd;
    const float timeSeconds = ctx.timeSeconds;
    auto& frameStats = ctx.frameStats;
    auto& full = ctx.full;
    auto& fullKnownEmpty = ctx.fullKnownEmpty;
    auto& writtenRTs = ctx.writtenRTs;
    auto& fullRtName = ctx.fullRtName;
    auto& fullPrimary = ctx.fullPrimary;
    auto& fullSecondary = ctx.fullSecondary;
    auto& fullPingPongDirtyValid = ctx.fullPingPongDirtyValid;
    auto& fullPingPongDirtyRect = ctx.fullPingPongDirtyRect;
    auto& sceneEnc = ctx.sceneEnc;
    auto& sceneEncDst = ctx.sceneEncDst;
    auto& sceneBindings = ctx.sceneBindings;
    auto& pendingColorBlendBatch = ctx.pendingColorBlendBatch;
    auto& pendingColorBlendBatchUnionScissor = ctx.pendingColorBlendBatchUnionScissor;
    const auto& orthoSafe = ctx.orthoSafe;
    const auto& orthoSize = ctx.orthoSize;
    const auto& compSize = ctx.compSize;
    const auto& outputSize = ctx.outputSize;
    const auto& nearZ = ctx.nearZ;
    const auto& farZ = ctx.farZ;
    const auto& finalSceneClear = ctx.finalSceneClear;
    const auto& finalSceneWriteMask = ctx.finalSceneWriteMask;
    const std::optional<MTLColorWriteMask> composeLocalSceneWriteMask =
        (ctx.activeComposeLayer.has_value() && ctx.activeComposeLayer->ownerLocalRt)
            ? std::optional<MTLColorWriteMask>((MTLColorWriteMask)(
                  MTLColorWriteMaskRed |
                  MTLColorWriteMaskGreen |
                  MTLColorWriteMaskBlue |
                  MTLColorWriteMaskAlpha))
            : finalSceneWriteMask;
    const auto& finalQuadDebug = ctx.finalQuadDebug;
    const auto& finalQuadDebugObject = ctx.finalQuadDebugObject;
    const float dtSeconds = ctx.dtSeconds;
    const auto& renderObjectIndexById = *ctx.renderObjectIndexById;
    const auto& evaluatedScene = *ctx.evaluatedScene;
    const auto dynamicDistortionQuality = ctx.dynamicDistortionQuality;
    // -- Per-object render-state structs (field-groups aliased at their natural
    //    decl sites below; declared up-front so every alias resolves) --
    ImageObjectRenderCursor cur;             // working cursor (texture/RT/pass-index/…)
    PuppetRenderState pstate;                // puppet albedo-route field-group
    (void)timeSeconds; (void)dtSeconds;
    const bool signpostProfile = Metal::signpostProfileEnabled();
    // SCENE_MEDIA_DEBUG: one-shot LIVE localizer for the media-component expand. Off by default
    // (zero cost). The media UI's expanded content does not render headlessly (no real artwork /
    // real-clock scheduler), so a single live run with a real track + SCENE_JS_COVER_REVEAL=1 is
    // the only way to see why the cover doesn't fill the expanded panel. Logs each media-panel
    // object's render-side state: DRAWN (with resolved transform/size) vs CULLED.
    static const bool kMediaDebug = envFlag("SCENE_MEDIA_DEBUG", false);
    bool mediaDbg = false;
    if (kMediaDebug) {
        const std::string& nm = obj.name;
        auto has = [&](const char* k) { return nm.find(k) != std::string::npos; };
        mediaDbg = objectUsesMediaThumbnail(obj) || has("封面") || has("标题") || has("艺术家") || has("音频可视化") ||
                   has("可调整组合层") || has("颜色预设") || has("时钟") || nm == "背景";
    }
    auto mediaTextureContext = [&](const char* stage, const ScenePass& pass, int slot) -> std::string {
        if (!kMediaDebug) return std::string();
        std::ostringstream os;
        os << "obj=" << obj.id << " name=" << obj.name
           << " stage=" << stage
           << " shader=" << pass.shaderName
           << " slot=" << slot;
        if (pass.effectInstanceId) os << " eff=" << *pass.effectInstanceId;
        if (pass.effectName) os << " effectName=" << *pass.effectName;
        return os.str();
    };
    // When music stops, the author plays a reverse/collapse animation (反向媒体组件动画列表, triggered by
    // mStartB: each media object's reveal task is also added to the backward task list). Instantly
    // culling stopped-media residue preempts that animation, so hold culling off briefly after stop.
    // SCENE_MEDIA_COLLAPSE_MS is kept as the existing tuning knob; 0 restores the old instant cull.
    {
        const bool inStoppedCullGrace = stoppedMediaResidueCullGraceActive(scene, timeSeconds);
        if (!inStoppedCullGrace && shouldCullStoppedMediaResidue(obj)) {
            if (mediaDbg)
                sLog.out("[MediaDbg] CULLED id=", obj.id, " name=", obj.name, " (stopped media residue)");
            return;
        }
    }

    struct ObjectEncoderTrace {
        bool enabled = false;
        RenderFrameContext& ctx;
        const SceneObject& obj;
        FrameEncoderStats start;
        bool composeActive = false;

        ~ObjectEncoderTrace() {
            if (!enabled) return;
            const auto& now = ctx.frameStats;
            const int renderDelta = now.renderEncoders - start.renderEncoders;
            const int sceneDelta = now.sceneEncoders - start.sceneEncoders;
            const int materialDelta = now.materialEncoders - start.materialEncoders;
            const int materialCacheHitDelta = now.materialCacheHits - start.materialCacheHits;
            const int materialCacheMissDelta = now.materialCacheMisses - start.materialCacheMisses;
            const int effectDelta = now.effectEncoders - start.effectEncoders;
            const int maskDelta = now.maskEncoders - start.maskEncoders;
            const int deferredDelta = now.composeDeferredComposites - start.composeDeferredComposites;
            if (renderDelta == 0 && sceneDelta == 0 && materialDelta == 0 &&
                materialCacheHitDelta == 0 && materialCacheMissDelta == 0 &&
                effectDelta == 0 && maskDelta == 0 && deferredDelta == 0) {
                return;
            }
            sLog.out("[ObjectEncoderTrace] obj=", obj.id,
                     " name=", obj.name,
                     " compose=", composeActive ? 1 : 0,
                     " render+=", renderDelta,
	                     " scene+=", sceneDelta,
	                     " material+=", materialDelta,
	                     " materialCacheHit+=", materialCacheHitDelta,
	                     " materialCacheMiss+=", materialCacheMissDelta,
	                     " effect+=", effectDelta,
                     " mask+=", maskDelta,
                     " composeDeferred+=", deferredDelta);
        }
    };
    static const bool kObjectEncoderTrace = []() {
        return envFlag("SCENE_OBJECT_ENCODER_TRACE", false);
    }();
    ObjectEncoderTrace objectEncoderTrace{
        kObjectEncoderTrace, ctx, obj, ctx.frameStats, ctx.activeComposeLayer.has_value()
    };

    // -- Wrap utility methods as lambdas for code compatibility --
    auto endSceneEncoder = [&](EncoderBreakReason reason) {
        endSceneEncoderCtx(ctx, reason);
    };
    auto invalidateFullPingPongSync = [&]() { invalidateFullPingPongSyncCtx(ctx); };
    auto ensureSceneEncoder = [&](const ScenePass& pass,
                                  id<MTLTexture> dst,
                                  const std::map<std::string, int>& combos,
                                  std::optional<uint8_t> blendModeOverride,
                                  bool preserveDestination,
                                  bool destinationKnownEmpty,
                                  std::optional<MTLClearColor> clearColor,
                                  std::optional<MTLColorWriteMask> writeMaskOverride,
                                  const Metal::WEPipeline** outPreflightPipeline = nullptr) -> id<MTLRenderCommandEncoder> {
        return ensureSceneEncoderCtx(ctx, pass, dst, combos, blendModeOverride,
                                     preserveDestination, destinationKnownEmpty,
                                     clearColor, writeMaskOverride, outPreflightPipeline);
    };
    auto flushPendingColorBlendBatch = [&]() { flushPendingColorBlendBatchCtx(ctx); };
    auto buildSamplerSlots = [&](const std::array<std::string, 16>& names) {
        return buildSamplerSlotsCtx(names);
    };
    auto resolveTransform = [&](const SceneObject& o) -> ResolvedTransform {
        return ctx.transformResolver->resolveObjectTransform(o);
    };
    auto resolveModelSpaceTransform = [&](const SceneObject& o) -> ResolvedTransform {
        return ctx.transformResolver->resolveObjectModelTransform(o);
    };
    auto resolveObjectVisible = [&](const SceneObject& o) -> bool {
        return ctx.transformResolver->resolveObjectVisible(o);
    };
    auto resolveObjectParallaxDepth = [&](const SceneObject& o) -> glm::vec2 {
        return ctx.transformResolver->resolveObjectParallaxDepth(o);
    };
    const bool deferComposeSceneComposites =
        ctx.activeComposeLayer.has_value() &&
        envFlag("SCENE_COMPOSELAYER_FBO_DEFER_FINAL_COMPOSITES", true);
    // passReferencesSceneTarget now lives in ImageObjectPassReaders.h (included above).
    if (deferComposeSceneComposites && ctx.activeComposeLayer.has_value()) {
        bool needsCurrentScene = false;
        for (const auto& pass : obj.materialPasses) {
            if (passReferencesSceneTarget(pass)) {
                needsCurrentScene = true;
                break;
            }
        }
        if (!needsCurrentScene) {
            for (const auto& pass : obj.effectPasses) {
                if (!scenePassEffectVisible(pass)) continue;
                if (passReferencesSceneTarget(pass)) {
                    needsCurrentScene = true;
                    break;
                }
            }
        }
        if (needsCurrentScene) {
            flushComposeDeferredSceneCompositesCtx(ctx);
        }
    }
    auto queueComposeSceneComposite = [&](PendingComposeSceneComposite&& pending) -> bool {
        return queueComposeSceneCompositeCtx(
            ctx, deferComposeSceneComposites, std::move(pending));
    };

    // -- Utility lambdas (originally in render() scope) --
    auto applySamplerComboDefaults = [&](const std::string& shaderName,
                                         const std::array<std::string, 16>& names,
                                         std::map<std::string, int>& combos) {
        applySamplerComboDefaultsCtx(ctx, shaderName, names, combos);
    };
    auto samplerComboSlot = [&](const std::string& shaderName, const std::string& combo, int fallbackSlot) {
        return samplerComboSlotCtx(ctx, shaderName, combo, fallbackSlot);
    };
    auto applyLegacyMaskRemap = [&](const std::string& shaderName,
                                    std::array<id<MTLTexture>, 16>& texSlots,
                                    std::array<std::string, 16>& texNames) {
        applyLegacyMaskRemapCtx(ctx, shaderName, texSlots, texNames);
    };

    auto applyForceOpaqueAlphaCombo = [&](const ScenePass& pass,
                                          const std::array<std::string, 16>& names,
                                          std::map<std::string, int>& combos,
                                          float alphaForOpaque = 1.0f) {
        applyForceOpaqueAlphaComboCtx(pass, names, combos, alphaForOpaque);
    };

    auto effectiveWriteMask = [&](const ScenePass& pass, bool /*isLastPass*/) -> std::optional<MTLColorWriteMask> {
        return effectiveWriteMaskCtx(ctx, pass);
    };

    // If this object belongs to a compose layer that is invisible, skip it.
    if (obj.composeLayerOwner >= 0 && obj.composeLayerOwner < (int)scene.objects.size()) {
        const auto& owner = scene.objects[obj.composeLayerOwner];
        if (!resolveObjectVisible(owner)) return;
    }

    // DEBUG: SCENE_ONLY_OBJECT_NAME=<substr> — render only objects whose name
    // contains substr.  SCENE_SKIP_OBJECT_NAME=<substr> — skip objects whose
    // name contains substr.  Use for isolating a single image layer visually.
    static const std::string kOnlyObjectName = []() {
        const char* s = ::getenv("SCENE_ONLY_OBJECT_NAME");
        return std::string(s ? s : "");
    }();
    static const std::string kSkipObjectName = []() {
        const char* s = ::getenv("SCENE_SKIP_OBJECT_NAME");
        return std::string(s ? s : "");
    }();
    // DEBUG: SCENE_SKIP_TEXT_LAYERS=1 — skip all text-layer objects (their
    // material + effect passes).  Used to isolate text-effect GPU cost via
    // an A/B (render with/without).  Default off → byte-identical when unset.
    static const bool kSkipTextLayers = []() {
        const char* s = ::getenv("SCENE_SKIP_TEXT_LAYERS");
        return s && s[0] == '1';
    }();
    if (!kOnlyObjectName.empty() && obj.name.find(kOnlyObjectName) == std::string::npos) return;
    if (!kSkipObjectName.empty() && obj.name.find(kSkipObjectName) != std::string::npos) return;
    if (kSkipTextLayers && obj.textLayer) return;

    static const std::string kDumpObjectRtFilter = []() {
        const char* s = ::getenv("SCENE_DUMP_OBJECT_RT");
        return std::string(s ? s : "");
    }();
    const bool dumpObjectRt = [&]() {
        if (const auto frame = envInt("SCENE_DUMP_OBJECT_RT_FRAME")) {
            if (*frame < 0 || ctx.frameIndex != (uint64_t)*frame) return false;
        }
        if (kDumpObjectRtFilter.empty()) return false;
        if (kDumpObjectRtFilter == "1" || kDumpObjectRtFilter == "all" ||
            kDumpObjectRtFilter == "*") {
            return true;
        }
        if (kDumpObjectRtFilter == std::to_string(obj.id)) return true;
        return obj.name.find(kDumpObjectRtFilter) != std::string::npos;
    }();
    int dumpObjectRtIndex = 0;
    auto dumpObjectRtTexture = [&](id<MTLTexture> tex, const std::string& stage) {
        dumpObjectRtTextureCtx(ctx, obj, dumpObjectRt, dumpObjectRtIndex, tex, stage);
    };
    if (envFlag("SCENE_DUMP_OBJECT_RT_BEFORE", false)) {
        dumpObjectRtTexture(full, "scene_before");
    }

    auto renderPassthroughSceneEffects = [&]() {
        renderPassthroughSceneEffectsCtx(ctx, obj);
    };


    // Skip compose layer (passthrough) objects themselves — they are containers,
    // not visible images. If an owner carries effect passes, run those as
    // full-scene post effects over the current framebuffer before returning.
    if (obj.passthrough) {
        renderPassthroughObjectSpaceEffectsCtx(ctx, obj, dumpObjectRt, dumpObjectRtIndex);
        return;
    }

    // Look up the pre-evaluated strategy/geometry/transform for this image layer.
    const EvaluatedLayerNode* evalNode = evaluatedScene.findNode(obj.id);
    if (evalNode && evalNode->strategy.neutralOpacityBypassed) {
        frameStats.effectIdentityBypassObjects++;
    }
    const bool isVisible = evalNode ? evalNode->flags.visible : resolveObjectVisible(obj);
    // Invisible objects contribute nothing to the final image, so skip the
    // entire (potentially slow per-object-RT) render path for them.  This
    // blanket early-out is the historical behavior; a recent change had
    // removed it and instead added `isVisible &&` guards to the
    // directToSceneEligible / skipMaterialAndEffects gates — but those gates
    // only steer fast-vs-slow path, they don't prevent rendering, so every
    // runtime-invisible object was being fully rendered.  On m3 that meant a
    // ~2x GPU-time regression (8.3ms -> 3.9ms once restored), byte-identical
    // output on deterministic scenes.  If a specific invisible object ever
    // needs to render (e.g. as an RT/texture source for a visible consumer),
    // that should be an explicit allow-list, not a blanket removal.
    //
    // Allow-list: objects whose `_rt_imageLayerComposite_<id>_*` RT is sampled by
    // another pass (m_layerCompositeSourceIds) ARE rendered even when invisible —
    // their local material/effect chain populates that composite RT, while the
    // final scene composite stays suppressed (see the !isVisible guard at the
    // "final_composite" stage below).  lost_cat's invisible 4x4 LAYER2 source for
    // the Clouds g_Texture3 relies on this.
    const bool imageLayerCompositeSource = m_layerCompositeSourceIds.count(obj.id) != 0;
    const bool layerCompositeSourceTrace =
        imageLayerCompositeSource && envFlag("SCENE_LAYER_COMPOSITE_SOURCE_TRACE", false);
    if (layerCompositeSourceTrace) {
        sLog.out("[LayerCompositeSource] enter obj=", obj.id,
                 " name=", obj.name,
                 " visible=", isVisible ? 1 : 0,
                 " materialPasses=", (int)obj.materialPasses.size(),
                 " effectPasses=", (int)obj.effectPasses.size(),
                 " passthrough=", obj.passthrough ? 1 : 0);
    }
    if (compositeToScene && !isVisible && ctx.preparedImageSourceIds.contains(obj.id)) {
        return;
    }
    if (!isVisible && !imageLayerCompositeSource) {
        if (mediaDbg)
            sLog.out("[MediaDbg] CULLED id=", obj.id, " name=", obj.name, " (isVisible=0)");
        return;
    }

    Metal::OptionalSignpostScope spImageObject(signpostProfile, "image.object");
    std::optional<Metal::OptionalSignpostScope> spImageStage;
    spImageStage.emplace(signpostProfile, "image.prep");
    std::optional<Metal::OptionalSignpostScope> spImagePrepDetail;
    spImagePrepDetail.emplace(signpostProfile, "image.state_init");

    const float objectAlpha = evalObjectAlpha(obj, timeSeconds, ctx.scriptAnimationEvents);
    const glm::vec4 objectColor4 = evalObjectColor4(obj);

    if (!pendingColorBlendBatch.empty() && objectTouchesRuntimeRTs(obj)) {
        flushPendingColorBlendBatch();
    }

    const int evalEffectDrawPassCount = evalNode ? evalNode->strategy.effectDrawPassCount : 0;
    const int materialDrawPassCount = (int)obj.materialPasses.size();

    // Linux CImage: if there's more than one pass, move the blend mode
    // from the first pass to the last. We approximate that by forcing
    // the first draw pass to overwrite (Normal) so it doesn't blend with
    // an empty/cleared pingpong target.
    const int drawPassCount = materialDrawPassCount + evalEffectDrawPassCount;
    const bool moveFirstBlendToEnd = (drawPassCount > 1);
    const auto firstPassBlend =
        !obj.materialPasses.empty() ? obj.materialPasses.front().blending
                                    : WallpaperEngine::Data::Model::BlendingMode_Normal;
    auto& drawPassIndex = cur.drawPassIndex;  // cursor field-group (counter, default 0)
    std::optional<size_t> deferredFinalSceneEffectIndex;
    if (evalNode && evalNode->strategy.deferredFinalSceneEffectIndex >= 0) {
        deferredFinalSceneEffectIndex = static_cast<size_t>(evalNode->strategy.deferredFinalSceneEffectIndex);
    }
    if (deferredFinalSceneEffectIndex.has_value() &&
        *deferredFinalSceneEffectIndex < obj.effectPasses.size()) {
        const ScenePass& deferredPass = obj.effectPasses[*deferredFinalSceneEffectIndex];
        auto bindingRequiresLocalPingState = [](const std::string& name) {
            return name != "previous" && isRtName(name);
        };
        bool deferredFinalNeedsLocalPingState =
            deferredPass.source.has_value() &&
            bindingRequiresLocalPingState(*deferredPass.source);
        for (const auto& tb : deferredPass.textures) {
            if (bindingRequiresLocalPingState(tb.name)) {
                deferredFinalNeedsLocalPingState = true;
                break;
            }
        }
        if (!deferredFinalNeedsLocalPingState) {
            for (const auto& [slot, name] : deferredPass.binds) {
                (void)slot;
                if (bindingRequiresLocalPingState(name)) {
                    deferredFinalNeedsLocalPingState = true;
                    break;
                }
            }
        }
        if (deferredFinalNeedsLocalPingState) {
            deferredFinalSceneEffectIndex.reset();
        }
    }
    if (!isVisible && imageLayerCompositeSource) {
        deferredFinalSceneEffectIndex.reset();
    }

    const auto& rtNames = getImageLayerRtNames(obj.id);
    const std::string& pingA = rtNames.pingA;
    const std::string& pingB = rtNames.pingB;
    const std::string& distortPingA = rtNames.distortPingA;
    const std::string& distortPingB = rtNames.distortPingB;

    auto& current = cur.current;             // working texture handle (cursor field-group)
    auto& currentRtName = cur.currentRtName; // name of the RT `current` lives in
    std::string baseTextureName;
    int textTextureW = 0;
    int textTextureH = 0;
    float textEffectPaddingX = 0.0f;
    static const bool kTextEffectLocalRT =
        envFlag("SCENE_TEXT_EFFECT_LOCAL_RT", true);
    static const bool kTextEffectLocalRTTrace =
        envFlag("SCENE_TEXT_EFFECT_LOCAL_RT_TRACE", false);
    static const bool kTextEffectPrimeFuse =
        envFlag("SCENE_TEXT_EFFECT_PRIME_FUSE", true);
    auto& textEffectLocalRTActive = cur.textEffectLocalRTActive;  // ping-pong cursor field-group
    auto& pingTexA = cur.pingTexA;
    auto& pingTexB = cur.pingTexB;
    auto& nextTextEffectPing = cur.nextTextEffectPing;
    auto& textEffectPingTexA = cur.textEffectPingTexA;
    auto& textEffectPingTexB = cur.textEffectPingTexB;
    auto& nextDistortPing = cur.nextDistortPing;
    auto& distortTexA = cur.distortTexA;
    auto& distortTexB = cur.distortTexB;
    std::array<bool, 2> mainPingSidesRequested{false, false};

    auto commitMainPingWrite = [&](const MainPingWritePlan& plan, const ScenePass& pass) {
        if (!cur.mainPing.commitImplicitWrite(plan)) {
            sLog.error("[MainPingCursor] invalid commit obj=", obj.id,
                       " shader=", pass.shaderName);
        }
    };
    auto toggleNextTextEffectPing = [&]() {
        nextTextEffectPing = (nextTextEffectPing == textEffectPingTexA) ? textEffectPingTexB : textEffectPingTexA;
    };
    auto toggleNextDistortPing = [&]() {
        nextDistortPing = (nextDistortPing == distortTexA) ? distortTexB : distortTexA;
    };

    spImagePrepDetail.reset();
    spImagePrepDetail.emplace(signpostProfile, "image.base_texture");

    // 初始化 current：尽量从第一个 material pass 的 textures[0] 拿到主贴图。
    if (!obj.materialPasses.empty()) {
        const auto& p0 = obj.materialPasses[0];
        for (const auto& tb : p0.textures) {
            if (tb.index != 0) continue;
            const std::string tbName = effectiveTextureBindingName(tb, &scene.properties);
            baseTextureName = tbName;
            current = resolveTextureBinding(m_rts, m_textures, assets, tb, &scene.properties,
                                            timeSeconds, mediaTextureContext("base-init", p0, tb.index));
            if (current) {
                currentRtName = isRtName(tbName) ? tbName : "";
                break;
            }
        }
        if (!current) {
            for (const auto& [slot, name] : p0.binds) {
                if (slot != 0) continue;
                if (name == "previous") break;
                baseTextureName = name;
                current = resolveTextureBinding(m_rts, m_textures, assets, name, timeSeconds, std::string(),
                                                mediaTextureContext("base-bind-init", p0, slot));
                if (current) {
                    currentRtName = isRtName(name) ? name : "";
                    break;
                }
            }
        }
    }
    if (layerCompositeSourceTrace) {
        sLog.out("[LayerCompositeSource] base obj=", obj.id,
                 " current=", current ? 1 : 0,
                 " size=", current ? (int)current.width : 0, "x", current ? (int)current.height : 0,
                 " base=", baseTextureName,
                 " currentRt=", currentRtName);
    }
    if (!baseTextureName.empty()) {
        if (const auto info = m_textures.spritesheetInfo(baseTextureName)) {
            if (scene.scriptRuntime) {
                const auto runtimeIt = scene.jsRuntimeObjId.find(obj.id);
                if (runtimeIt != scene.jsRuntimeObjId.end()) {
                    scene.scriptRuntime->setTextureAnimationInfo(
                        runtimeIt->second,
                        (double)std::max(0, info->frames),
                        (double)std::max(0.0f, info->duration));
                    const ScriptAnimSlot slot = scene.scriptRuntime->animSlot(
                        runtimeIt->second, "__texture");
                    if (slot.touched && slot.frameCount > 0.0) {
                        m_activeTextureAnimationDraw = ActiveTextureAnimationDraw{
                            baseTextureName,
                            (float)std::clamp(slot.frame, 0.0,
                                              std::max(0.0, slot.frameCount - 1.0)),
                        };
                    }
                    if (envFlag("SCENE_TEXTURE_ANIMATION_TRACE", false)) {
                        const auto traceFrame = envInt("SCENE_TEXTURE_ANIMATION_TRACE_FRAME");
                        if (!traceFrame.has_value() ||
                            *traceFrame < 0 ||
                            ctx.frameIndex == (uint64_t)*traceFrame) {
                            sLog.out("[TextureAnimation] obj=", obj.id,
                                     " name=", obj.name,
                                     " texture=", baseTextureName,
                                     " frame=", slot.frame,
                                     " frameCount=", slot.frameCount,
                                     " duration=", info->duration,
                                     " playing=", slot.playing ? 1 : 0,
                                     " ended=", slot.ended ? 1 : 0,
                                     " touched=", slot.touched ? 1 : 0,
                                     " cell=", [&]() {
                                         const int timelineFrame = std::clamp(
                                             (int)std::floor(slot.frame), 0,
                                             std::max(0, info->frames - 1));
                                         return info->sequenceCells.size() ==
                                                    (size_t)std::max(0, info->frames)
                                             ? info->sequenceCells[(size_t)timelineFrame]
                                             : timelineFrame;
                                     }());
                        }
                    }
                }
            }
        }
    }
    if (obj.textLayer) {
        const std::string resolvedText = resolveTextLayerContent(obj);
        if (resolvedText.empty()) {
            return;
        }

        SceneObject textRasterObject;
        textRasterObject.id = obj.id;
        textRasterObject.textLayer = obj.textLayer;
        textRasterObject.text = obj.text;
        textRasterObject.textScript = obj.textScript;
        textRasterObject.textScriptProperties = obj.textScriptProperties;
        textRasterObject.textFont = obj.textFont;
        textRasterObject.textLimitWidth = obj.textLimitWidth;
        textRasterObject.textLimitUseEllipsis = obj.textLimitUseEllipsis;
        textRasterObject.textBlockAlign = obj.textBlockAlign;
        textRasterObject.textMaxRows = obj.textMaxRows;
        textRasterObject.textAnchor = obj.textAnchor;
        textRasterObject.textHorizontalAlign = obj.textHorizontalAlign;
        textRasterObject.textVerticalAlign = obj.textVerticalAlign;
        textRasterObject.textDepthTest = obj.textDepthTest;
        textRasterObject.textOpaqueBackground = obj.textOpaqueBackground;
        textRasterObject.textBackgroundColor = obj.textBackgroundColor;
        const float textSupersampleScale = std::max(ctx.textSupersampleScale, 1.0f);
        const float textRasterScale = textLayerRasterScale(evalNode) * textSupersampleScale;
        textEffectPaddingX = (float)textLayerEffectPaddingX(obj, textSupersampleScale);
        textRasterObject.textPointSize = std::clamp(obj.textPointSize * textRasterScale, 1.0f, 4096.0f);
        textRasterObject.textPadding = std::clamp(obj.textPadding * textSupersampleScale, 0.0f, 4096.0f);
        textRasterObject.textMaxWidth = std::clamp(obj.textMaxWidth * textRasterScale, 0.0f, 16384.0f);

        const TextLayerTextureSize measuredText =
            measureTextLayerTextureSizeCached(assets, textRasterObject, resolvedText, (CGFloat)textEffectPaddingX);
        int textW = measuredText.width;
        int textH = measuredText.height;
        if (kTextEffectLocalRTTrace) {
            sLog.out("[TextEffectLocalRT] raster obj=", obj.id,
                     " name=", obj.name,
                     " pointSize=", obj.textPointSize,
                     " padding=", obj.textPadding,
                     " maxWidth=", obj.textMaxWidth,
                     " rasterScale=", textRasterScale,
                     " supersample=", textSupersampleScale,
                     " rasterPointSize=", textRasterObject.textPointSize,
                     " rasterPadding=", textRasterObject.textPadding,
                     " effectPadX=", textEffectPaddingX,
                     " measured=", textW, "x", textH);
        }

        TextCacheKey textKey;
        textKey.resolvedText = resolvedText;
        textKey.font = obj.textFont;
        textKey.anchor = obj.textAnchor;
        textKey.horizontalAlign = obj.textHorizontalAlign;
        textKey.verticalAlign = obj.textVerticalAlign;
        textKey.depthTest = obj.textDepthTest;
        textKey.rasterScale = textRasterScale;
        textKey.pointSize = textRasterObject.textPointSize;
        textKey.padding = textRasterObject.textPadding;
        textKey.effectPaddingX = textEffectPaddingX;
        textKey.limitWidth = obj.textLimitWidth;
        textKey.maxWidth = textRasterObject.textMaxWidth;
        textKey.limitUseEllipsis = obj.textLimitUseEllipsis ? 1 : 0;
        textKey.blockAlign = obj.textBlockAlign;
        textKey.maxRows = obj.textMaxRows;
        textKey.width = textW;
        textKey.height = textH;
        textKey.opaqueBackground = obj.textOpaqueBackground;
        textKey.bgR = obj.textBackgroundColor.r;
        textKey.bgG = obj.textBackgroundColor.g;
        textKey.bgB = obj.textBackgroundColor.b;

        auto& entry = m_textTextureCache[obj.id];
        if (!(entry.key == textKey) || entry.texture == nil) {
            entry.texture = createTextLayerTexture(m_device, assets, textRasterObject,
                                                   resolvedText, textW, textH,
                                                   (CGFloat)textEffectPaddingX);
            entry.key = std::move(textKey);
            entry.width = textW;
            entry.height = textH;
        }
        current = entry.texture;
        textTextureW = entry.width;
        textTextureH = entry.height;
        baseTextureName = "_text_" + std::to_string(obj.id);
        currentRtName.clear();
        if (!current) {
            return;
        }
        dumpObjectRtTexture(current, "text_source");
    }
    auto& baseTexture = pstate.baseTexture;  // puppet albedo-route field-group
    baseTexture = current;

    spImagePrepDetail.reset();
    spImagePrepDetail.emplace(signpostProfile, "image.geometry_prep");

    ResolvedTransform resolved =
        (evalNode && evalNode->transform.authoritative)
            ? ResolvedTransform{
                  evalNode->transform.worldOrigin,
                  evalNode->transform.worldScale,
                  evalNode->transform.worldAnglesDeg,
            }
            : resolveTransform(obj);
    const ResolvedTransform sceneResolved = resolved;
    std::optional<glm::mat3> composeRelativeMatrixYUp;
    if (ctx.activeComposeLayer.has_value() &&
        ctx.activeComposeLayer->ownerLocalRt) {
        const auto& compose = *ctx.activeComposeLayer;
        if (compose.ownerWorldMatrixAuthoritative &&
            evalNode && evalNode->transform.hasWorldMatrixYUp) {
            composeRelativeMatrixYUp = compose.childWorldToOwnerLocal(
                evalNode->transform.worldMatrixYUp);
            const glm::mat3& relative = *composeRelativeMatrixYUp;
            float scaleX = std::hypot(relative[0][0], relative[0][1]);
            float angleZ = std::atan2(relative[0][1], relative[0][0]);
            const float determinant =
                relative[0][0] * relative[1][1] -
                relative[0][1] * relative[1][0];
            if (determinant < 0.0f) {
                scaleX = -scaleX;
                angleZ = std::atan2(-relative[0][1], -relative[0][0]);
            }
            resolved.scale.x = scaleX;
            resolved.scale.y = std::hypot(relative[1][0], relative[1][1]);
            resolved.anglesDeg.z = angleZ;
        }
    }
    const auto transformScreenVectorByYUpMatrix = [](
        const glm::mat3& matrix,
        const glm::vec2& screenVector) {
        const glm::vec3 transformed =
            matrix * glm::vec3(screenVector.x, -screenVector.y, 0.0f);
        return glm::vec2(transformed.x, -transformed.y);
    };
    glm::vec3 objOrigin3 = resolved.origin;
    const glm::vec3 objScale3 = resolved.scale;
    glm::vec3 drawScale3 = objScale3;
    if (mediaDbg) {
        const float al = floatFromSetting(obj.alpha).value_or(1.0f);
        // For the cover: also read the effect constants that can hide it WITHOUT touching the object
        // transform — multiply (0 => cover multiplied to nothing during a 'mCoverUpdate' switch) and
        // the visible_area Area (the reveal clip). These explain an "appears then vanishes" where
        // origin/alpha/vis all stay nominal.
        float mult = -1.0f; float areaX = -9, areaY = -9;
        if (obj.name.find("封面") != std::string::npos) {
            auto rd = [&](const WallpaperEngine::Data::Model::ShaderConstantMap& m) {
                if (auto it = m.find("multiply"); it != m.end() && it->second && it->second->value)
                    mult = it->second->value->getFloat();
                if (auto it = m.find("Area"); it != m.end() && it->second && it->second->value &&
                    it->second->value->getType() == WallpaperEngine::Data::Model::DynamicValue::UnderlyingType::Vec2) {
                    const glm::vec2 a = it->second->value->getVec2(); areaX = a.x; areaY = a.y;
                }
            };
            auto scan = [&](const std::vector<ScenePass>& passes) {
                for (const auto& p : passes) { rd(p.constants); rd(p.overrideConstants); }
            };
            scan(obj.materialPasses); scan(obj.effectPasses);
        }
        sLog.out("[MediaDbg] draw id=", obj.id, " name=", obj.name,
                 " origin=(", resolved.origin.x, ",", resolved.origin.y, ",", resolved.origin.z, ")",
                 " scale=(", resolved.scale.x, ",", resolved.scale.y, ",", resolved.scale.z, ")",
                 " ang=(", resolved.anglesDeg.x, ",", resolved.anglesDeg.y, ",", resolved.anglesDeg.z, ")",
                 " alpha=", al, " vis=", (int)isVisible,
                 " multiply=", mult, " Area=(", areaX, ",", areaY, ")");
    }
    const bool isShapeObject = !obj.shape.empty();
    const bool shapeQuadPointGeometry =
        obj.shape == "quad" && obj.hasEffectQuadPoints;
    const bool shapeQuadLinearDirectLightshafts =
        shapeQuadPointGeometry &&
        [&]() {
            for (const auto& pass : obj.effectPasses) {
                if (!scenePassEffectVisible(pass)) continue;
                if (!isMotionEffectShaderName(pass.shaderName, "effects/lightshafts")) continue;
                if (!passComboEnabled(pass, "DIRECTDRAW")) continue;
                if (!passComboEnabled(pass, "RENDERING")) continue;
                if (passComboEnabled(pass, "RAYCORNER")) continue;
                return true;
            }
            return false;
        }();
    if (obj.shape == "quad" && envFlag("SCENE_SHAPE_DIRECTDRAW_DEBUG", false)) {
        sLog.out("[ShapePointGeometry] obj=", obj.id,
                 " name=", obj.name,
                 " hasPoints=", obj.hasEffectQuadPoints ? 1 : 0,
                 " pointGeometry=", shapeQuadPointGeometry ? 1 : 0,
                 " linearLightshafts=", shapeQuadLinearDirectLightshafts ? 1 : 0,
                 " p0=(", obj.effectQuadPoints[0].x, ",", obj.effectQuadPoints[0].y, ")");
    }
    // WE scene angles are authored in radians despite the historic field name.
    // shape:quad EffectPerspectiveUV vertices are authored as a rotated gizmo
    // quad: the vertex UVs are point0..3, and the object's rotation orients
    // that gizmo in scene space. Other shape objects keep the legacy opt-in
    // rotation path until a matching original capture proves otherwise.
    static const bool kShapeQuadGeometryRotation =
        envFlag("SCENE_SHAPE_QUAD_GEOMETRY_ROTATION", false);
    static const bool kShapeQuadLegacyRotation =
        envFlag("SCENE_SHAPE_QUAD_LEGACY_ROTATION", false);
    const glm::vec3 objAnglesScene3 =
        (isShapeObject && !shapeQuadPointGeometry && !kShapeQuadGeometryRotation)
            ? glm::vec3(0.0f)
            : resolved.anglesDeg;
    glm::vec3 objAnglesRad3 =
        (isShapeObject && kShapeQuadLegacyRotation)
            ? glm::radians(resolved.anglesDeg)
            : sceneAnglesRadians(objAnglesScene3);

    // ── S2a: read geometry from evaluator ──
    // The evaluator pre-computes objSize/croppedSize/logicalSize/authoredOriginScreen
    // for most objects.  When objSize is authored as (0,0) and the evaluator
    // doesn't have GPU texture dimensions, it returns objSize==(0,0); in that
    // case we fall back to the texture-dimension path here.
    const bool evalGeoValid = evalNode && evalNode->geometry.objSize.x > 0.0f;
    glm::vec2 objSize(0.0f);
    glm::vec2 croppedSize(0.0f);
    glm::vec2 logicalSize(0.0f);
    glm::vec2 visibleOffsetInLogical(0.0f, 0.0f);
    bool restoreAutosizeCanvas = false;
    bool restoreAutosizeFinalQuad = false;
    glm::vec2 authoredOriginScreen(0.0f);
    float textRasterDisplayScale = 1.0f;

    if (evalGeoValid) {
        const auto& eg = evalNode->geometry;
        objSize = eg.objSize;
        croppedSize = eg.croppedSize;
        logicalSize = eg.logicalSize;
        visibleOffsetInLogical = eg.visibleOffsetInLogical;
        restoreAutosizeCanvas = eg.restoreAutosizeCanvas;
        restoreAutosizeFinalQuad = eg.restoreAutosizeFinalQuad;
        authoredOriginScreen = eg.authoredOriginScreen;
        // Compose-layer FBO override (SCENE_COMPOSELAYER_FBO=1): keep the
        // evaluator's scene-space geometry and translate only the origin into
        // compose-local space.  The compose pass also substitutes ctx.orthoSize
        // / ctx.orthoSafe, so downstream quad / MVP calculation operates in
        // compose-local coordinates without building a per-frame geometry map.
        if (ctx.activeComposeLayer.has_value()) {
            const auto& compose = *ctx.activeComposeLayer;
            const bool autosizePuppet =
                compose.ownerLocalRt &&
                restoreAutosizeCanvas &&
                obj.puppetController != nullptr &&
                obj.puppetController->isValid();
            if (autosizePuppet) {
                // The evaluator's attachment re-anchor expresses the visible
                // puppet-content center as anchor + worldScale*cropOffset.
                // Convert that center through the inverse owner transform as
                // one point, then reconstruct the owner-local anchor. Mapping
                // the anchor alone lets owner rotation/non-uniform scale leak
                // into the crop vector (486's face shifted right/up).
                const glm::vec2 contentOffsetFromCanvasCenter(
                    visibleOffsetInLogical.x +
                        0.5f * croppedSize.x - 0.5f * logicalSize.x,
                    visibleOffsetInLogical.y +
                        0.5f * croppedSize.y - 0.5f * logicalSize.y);
                const glm::vec2 worldContentOffset =
                    composeRelativeMatrixYUp.has_value() && evalNode &&
                        evalNode->transform.hasWorldMatrixYUp
                    ? transformScreenVectorByYUpMatrix(
                          evalNode->transform.worldMatrixYUp,
                          contentOffsetFromCanvasCenter)
                    : glm::vec2(sceneResolved.scale.x,
                                sceneResolved.scale.y) *
                          contentOffsetFromCanvasCenter;
                const glm::vec2 worldContentCenter =
                    authoredOriginScreen + worldContentOffset;
                const glm::vec2 localContentCenter =
                    compose.scenePointToComposeLocal(worldContentCenter);
                const glm::vec2 localContentOffset =
                    composeRelativeMatrixYUp.has_value()
                    ? transformScreenVectorByYUpMatrix(
                          *composeRelativeMatrixYUp,
                          contentOffsetFromCanvasCenter)
                    : glm::vec2(resolved.scale.x, resolved.scale.y) *
                          contentOffsetFromCanvasCenter;
                authoredOriginScreen =
                    localContentCenter - localContentOffset;
            } else {
                authoredOriginScreen = compose.scenePointToComposeLocal(
                    authoredOriginScreen);
            }
        }
        // Fullscreen objects override origin to screen center.
        if (obj.fullscreen) {
            objOrigin3 = glm::vec3(orthoSafe.x * 0.5f, orthoSafe.y * 0.5f, objOrigin3.z);
        }
    } else {
        // Fallback: evaluator couldn't determine size (texture-dimension path).
        objSize = obj.size;
        if (obj.fullscreen) {
            objSize = orthoSafe;
            objOrigin3 = glm::vec3(orthoSafe.x * 0.5f, orthoSafe.y * 0.5f, objOrigin3.z);
        } else if ((objSize.x <= 0.0f || objSize.y <= 0.0f) && obj.solidLayer) {
            objSize = orthoSafe;
        } else if ((objSize.x <= 0.0f || objSize.y <= 0.0f) && current) {
            objSize = glm::vec2((float)current.width, (float)current.height);
        }
        if (objSize.x <= 0.0f || objSize.y <= 0.0f) {
            objSize = orthoSafe;
        }
        croppedSize = objSize;
        logicalSize = objSize;
        authoredOriginScreen = glm::vec2(objOrigin3.x, objOrigin3.y);
    }

    if (obj.textLayer && textTextureW > 0 && textTextureH > 0) {
        const float textSupersampleScale = std::max(ctx.textSupersampleScale, 1.0f);
        const glm::vec2 authoredTextBoxSize = objSize;
        const bool useTextEffectCanvas =
            kTextEffectLocalRT && m_we != nullptr && !obj.effectPasses.empty();
        float textCanvasH = (float)textTextureH;
        if (useTextEffectCanvas && authoredTextBoxSize.y > 0.0f) {
            textCanvasH = std::max(textCanvasH, authoredTextBoxSize.y * textSupersampleScale);
        }
        objSize = glm::vec2((float)textTextureW, textCanvasH);
        croppedSize = objSize;
        logicalSize = objSize;
        visibleOffsetInLogical = glm::vec2(0.0f, 0.0f);
        restoreAutosizeCanvas = false;
        restoreAutosizeFinalQuad = false;
        if (textSupersampleScale > 1.0001f) {
            const float invTextSupersample = 1.0f / textSupersampleScale;
            textRasterDisplayScale = invTextSupersample;
            drawScale3.x *= invTextSupersample;
            drawScale3.y *= invTextSupersample;
        }
    }

    // shape:"quad" + EffectPerspectiveUV — see SceneObject.h comment.  Apply
    // a geometric shift so the polygon's UV centroid (where the shader's
    // radial/linear content converges) lands on authoredOrigin, making
    // obj.origin behave as the "visual effect center" rather than the
    // quad's geometric center.  Without this, scenes like long_island place
    // the light-shaft convergence point ~50-150 scene-px away from where
    // the author intended it.
    //
    // Math — UV.y vs authoredOriginScreen.y conventions:
    //   * clipQuadVertices below pairs (left,top)↔uv(0,0), (left,bottom)↔uv(0,1).
    //     In scene-canvas Y-DOWN (0 at top), `top` < `bottom` numerically, so
    //     UV.y grows WITH scene.y-down.
    //   * BUT: for v4 root objects the evaluator flips authoredOriginScreen.y
    //     (Y-UP author → Y-DOWN downstream) — see LayerEvaluator.cpp ~line 629.
    //     After that flip, authoredOriginScreen is in Y-DOWN, same convention
    //     as the clipQuad top/bottom math, so UV.y ↔ scene.y directly.
    //   * Shift direction: polygon centroid currently at
    //       origin + ((UV.x-0.5)*W, (UV.y-0.5)*H)
    //     in Y-DOWN scene-canvas.  To move centroid onto origin, we subtract
    //     that offset from the quad's geometric center (which is what
    //     authoredOriginScreen represents for rendering).
    //   * X: polygon right-of-center → move quad left (subtract dx).
    //   * Y: UV.y<0.5 means polygon ABOVE center in Y-DOWN (smaller scene.y).
    //     To move polygon DOWN toward center, we move quad DOWN (add +|dy|).
    //     With dy = (UV.y - 0.5) * H negative, `-dy` is positive; so
    //     `authoredOriginScreen.y -= dy` correctly adds positive shift.
    //
    // First attempt shifted Y the wrong way (rays flew off-screen UP).  The
    // sign below (subtract for X, ADD for Y) matches empirical observation:
    // Y-DOWN origin increases → quad moves down in display, polygon follows.
    // We ignore rotation (obj.angles.z) here — light-shaft quads typically
    // have <5° rotation and remaining error is sub-pixel.
    // SCENE_QUAD_ANCHOR_DEBUG=1 logs the applied shift.
    static const bool kShapeQuadAnchorGeometry =
        envFlag("SCENE_QUAD_ANCHOR_GEOMETRY", false);
    if (kShapeQuadAnchorGeometry &&
        obj.shape == "quad" && obj.hasEffectAnchorUV && objSize.x > 0.0f && objSize.y > 0.0f) {
        static const bool kShapeQuadAnchorSquare =
            envFlag("SCENE_QUAD_ANCHOR_SQUARE", true);
        static const bool kShapeQuadAnchorSnap =
            envFlag("SCENE_QUAD_ANCHOR_SNAP", true);
        static const bool kShapeQuadAnchorShift =
            envFlag("SCENE_QUAD_ANCHOR_SHIFT", true);
        // Step 0 — force shape:quad geometry to be SQUARE.
        //
        // IDA verification (sub_1402154F0, the shape-object JSON init):
        //   v2 = *(*(a1 + 200) + 136LL);   // single float from scene global
        //   *(a1 + 752) = v2;              // width  = v2
        //   *(a1 + 756) = v2;              // height = v2  (same value)
        //
        // i.e. WE initializes shape:quad with a single scalar dimension
        // applied to both axes — the quad is intrinsically square.  Our
        // port previously inherited the scene canvas size (3840x2160 for
        // long_island, 16:9 aspect), which stretched the lightshafts
        // polygon (~0.79 x 0.75 in quad-UV, almost square in author intent)
        // into a 1.87:1 wide rectangle in world space.  Result: the rays'
        // radial annulus became elliptical with X:Y ≈ 1.87:1 — the user
        // saw this as "光线被压扁" (rays squished vertically / stretched
        // horizontally).
        //
        // We don't yet know exactly what WE reads for the scalar dimension
        // (scene struct offset 136), but the most likely candidate is the
        // SHORTER scene axis (so the square quad fits within the canvas
        // without extending beyond it), which for long_island is
        // orthoSafe.y = 2160.  This produces a 2160x2160 square that
        // covers full vertical extent, with the polygon centered around
        // the sun via the anchor shift below.
        if (kShapeQuadAnchorSquare) {
            static const float kShapeQuadAnchorSquareScale = []() {
                const char* s = ::getenv("SCENE_QUAD_ANCHOR_SQUARE_SCALE");
                if (!s || !s[0]) return 1.0f;
                try {
                    return std::clamp(std::stof(std::string(s)), 0.1f, 4.0f);
                } catch (...) {
                    return 1.0f;
                }
            }();
            const float squareSide = std::min(orthoSafe.x, orthoSafe.y) * kShapeQuadAnchorSquareScale;
            objSize = glm::vec2(squareSide, squareSide);
            croppedSize = objSize;
            logicalSize = objSize;
        }

        // Step 1 — if SceneLoader's snap-to-particle pass found a sibling
        // particle (e.g. Lens Flare for the lightshafts quad), retarget the
        // quad to that particle's origin first.  Override is in Y-UP
        // scene-canvas (as authored); flip to Y-DOWN to match
        // authoredOriginScreen convention.  Without this, rays converge
        // at the shape:quad's authored origin which the author placed off
        // the actual sun by ~140 units.
        glm::vec2 anchorParallaxShiftScreen(0.0f);
        if (kShapeQuadAnchorSnap && obj.effectAnchorOriginOverride.has_value()) {
            const glm::vec2 ov = *obj.effectAnchorOriginOverride;
            static const bool kShapeQuadAnchorParallax =
                envFlag("SCENE_QUAD_ANCHOR_PARALLAX", true);
            const auto computeAnchorParallaxShiftScreen =
                [&](const glm::vec2& anchorOriginYUp,
                    const glm::vec2& anchorDepth) -> glm::vec2 {
                    if (!kShapeQuadAnchorParallax ||
                        !scene.parallax.enabled ||
                        obj.fullscreen ||
                        orthoSafe.x <= 0.0f ||
                        orthoSafe.y <= 0.0f) {
                        return glm::vec2(0.0f);
                    }

                    const float amount = scene.parallax.amount;
                    glm::vec2 shift(0.0f);
                    const glm::vec2 disp = scene.parallaxDisplacement;
                    shift.x += -disp.x * orthoSafe.x * amount * anchorDepth.x;
                    shift.y += +disp.y * orthoSafe.y * amount * anchorDepth.y;

                    static const int sParallaxStaticEnv = []() {
                        const char* v = ::getenv("SCENE_PARALLAX_STATIC_ORIGIN");
                        if (!v || !v[0]) return -1;
                        return (v[0] != '0') ? 1 : 0;
                    }();
                    static const int sParallaxAutoEnv = []() {
                        const char* v = ::getenv("SCENE_AUTO_PARALLAX_STATIC");
                        if (!v || !v[0]) return 1;
                        return (v[0] != '0') ? 1 : 0;
                    }();
                    const bool autoEngage =
                        (sParallaxAutoEnv == 1) && scene.parallax.staticAutoEligible;
                    const bool staticEnabled =
                        (sParallaxStaticEnv == 1) ||
                        (sParallaxStaticEnv == -1 && autoEngage);
                    if (staticEnabled) {
                        const float screenX = anchorOriginYUp.x;
                        const float screenY = orthoSafe.y - anchorOriginYUp.y;
                        const float centeredX = screenX - orthoSafe.x * 0.5f;
                        const float centeredY = screenY - orthoSafe.y * 0.5f;
                        shift.x += anchorDepth.x * centeredX * amount;
                        shift.y += anchorDepth.y * centeredY * amount;
                    }

                    return shift;
                };
            const glm::vec2 anchorDepth =
                obj.effectAnchorParallaxDepthOverride.value_or(resolveObjectParallaxDepth(obj));
            anchorParallaxShiftScreen = computeAnchorParallaxShiftScreen(ov, anchorDepth);
            authoredOriginScreen.x = ov.x + anchorParallaxShiftScreen.x;
            authoredOriginScreen.y = (orthoSafe.y - ov.y) + anchorParallaxShiftScreen.y;
            if (ctx.activeComposeLayer.has_value()) {
                authoredOriginScreen = ctx.activeComposeLayer->scenePointToComposeLocal(
                    authoredOriginScreen);
            }
        }
        const float dx = kShapeQuadAnchorShift ? (obj.effectAnchorUV.x - 0.5f) * objSize.x : 0.0f;
        const float dy = kShapeQuadAnchorShift ? (obj.effectAnchorUV.y - 0.5f) * objSize.y : 0.0f;
        const glm::vec2 before = authoredOriginScreen;
        // Math:
        //   polygon_screen = quad_center + (UV - 0.5) * objSize
        // To make polygon land ON the target origin, set:
        //   quad_center = target - (UV - 0.5) * objSize  =>  shift by -(UV-0.5)*size
        // i.e. authoredOriginScreen.x -= dx, authoredOriginScreen.y -= dy.
        //
        // The Y sign was tricky to nail down empirically — earlier tests
        // (before snap+2x landed) made `+= dy` look correct because the
        // visual difference between fixes was small.  After scaling 2x,
        // the dy shift doubles too and the wrong-sign error grew large
        // enough to put the convergence point clearly above the sun.
        // SCENE_QUAD_ANCHOR_YOFFSET sweeps confirmed `-= dy` (the
        // mathematically derived sign) puts the brightest convergence
        // pixel on the sun (display 70.0%, 46.2% — matches sun position
        // 69.5%, 46.9% within 5 pixels).
        authoredOriginScreen.x -= dx;
        authoredOriginScreen.y -= dy;
        objOrigin3.x = authoredOriginScreen.x;
        objOrigin3.y = authoredOriginScreen.y;
        static const bool kQuadAnchorDebug = []() {
            const char* s = ::getenv("SCENE_QUAD_ANCHOR_DEBUG");
            return s && s[0] == '1' && s[1] == '\0';
        }();
        if (kQuadAnchorDebug) {
            sLog.out("[QuadAnchorShift] obj=", obj.id, " name=", obj.name,
                     " anchorUV=(", obj.effectAnchorUV.x, ",", obj.effectAnchorUV.y, ")",
                     " objSize=(", objSize.x, ",", objSize.y, ")",
                     " shift=(", -dx, ",", -dy, ")",
                     " anchorParallax=(", anchorParallaxShiftScreen.x, ",", anchorParallaxShiftScreen.y, ")",
                     " origin: (", before.x, ",", before.y, ") -> (",
                     authoredOriginScreen.x, ",", authoredOriginScreen.y, ")");
        }
    }

    vector_float2 objPosScale = {1.0f, 1.0f};
    vector_float2 objPosOffset = {0.0f, 0.0f};
    bool useBaseTexturePlacement = false;
    bool useAspectFit = false;
    const float texEps = 1.0f;
    const bool wantsFullscreenComposition = obj.fullscreen || obj.solidLayer;
    if (!restoreAutosizeCanvas && wantsFullscreenComposition && baseTexture && baseTexture != m_textures.blackTexture()) {
        if (baseTexture.width > 0 && baseTexture.height > 0 && compSize.x > 0.0f && compSize.y > 0.0f) {
            // Aspect-fit (Contain) letterbox of the base texture into the
            // composite canvas.  This squeezes the sampled texture's NDC so a
            // texture whose aspect differs from the frame keeps its shape with
            // letterbox bars.  This is correct ONLY when the on-screen quad
            // (objSize) has the FRAME aspect — e.g. a `fullscreen:true`
            // background whose quad covers the whole frame: the squeeze then
            // draws the centered image + transparent bars inside a frame-shaped
            // quad.
            //
            // It is WRONG for objects whose on-screen quad already matches the
            // TEXTURE's aspect — most notably the xy media album-cover (id 135,
            // `solidlayer:true`, fullscreen=false): its quad is a 540x540
            // SQUARE, and the square 540^2 art should simply FILL that square.
            // Letterboxing a square texture into a non-square (frame-aspect)
            // ping-pong canvas, then sampling it back through the square quad,
            // compresses the art horizontally by the frame aspect (the measured
            // 0.627 == 1/1.593 portrait squeeze).  Real WE composites the raw
            // 540^2 art as a positioned square quad with no letterbox.
            //
            // Scope: only take the aspect-fit letterbox path when the quad
            // (objSize) aspect matches the frame (compSize) aspect.  When the
            // quad aspect instead matches the base-texture aspect (square quad
            // for square texture), skip the squeeze entirely — the effect
            // canvas is already sized to the content (effectCanvasSize ==
            // objSize) and the square quad samples it 1:1, yielding a square
            // on-screen cover.  Gate-off via SCENE_FULLSCREEN_CONTENT_FIT=0.
            static const bool kFullscreenContentFit =
                envFlag("SCENE_FULLSCREEN_CONTENT_FIT", true);
            const float frameAspect = compSize.x / compSize.y;
            const float texAspect = (float)baseTexture.width / (float)baseTexture.height;
            const float quadAspect =
                (objSize.y > 0.0f) ? (objSize.x / objSize.y) : frameAspect;
            // "Quad already matches the texture, not the frame" — i.e. the
            // on-screen footprint is content-shaped, so the texture must fill
            // the quad rather than be letterboxed into a frame-shaped canvas.
            const bool quadMatchesTexture =
                std::abs(quadAspect - texAspect) <= std::abs(quadAspect - frameAspect);
            const bool frameDiffersFromTexture =
                std::abs(frameAspect - texAspect) > 0.01f;
            const bool useContentFitInsteadOfLetterbox =
                kFullscreenContentFit && quadMatchesTexture && frameDiffersFromTexture;
            if (!useContentFitInsteadOfLetterbox) {
                const ViewportPlacement placement = computeViewportPlacement(
                    glm::vec2((float)baseTexture.width, (float)baseTexture.height),
                    compSize,
                    ViewportScaleMode::Contain);
                objPosScale = vectorFloat2(placement.posScale);
                objPosOffset = vectorFloat2(placement.posOffset);
                useBaseTexturePlacement = true;
                useAspectFit = true;
            }
            // else: leave placement identity + useAspectFit=false.  The effect
            // ping-pong then sizes to effectCanvasSize (== content/objSize) and
            // the final composite samples it through the content-aspect quad
            // with no squeeze.
        }
    }

    // WE keeps autosize/cropoffset image effects in the cropped object-local
    // texture space. The cropoffset reconstructs the logical scene placement
    // for the final composite, but it must not inflate the intermediate local
    // RT itself (xy halo EID2108/2149/etc. are source-sized, not
    // size+2*cropoffset).
    static const bool kAutosizeCroppedLocalRT =
        envFlag("SCENE_AUTOSIZE_CROPPED_LOCAL_RT", true);
    const bool useCroppedAutosizeLocalRT =
        kAutosizeCroppedLocalRT &&
        restoreAutosizeCanvas &&
        obj.autosize &&
        !obj.fullscreen &&
        croppedSize.x > 0.0f &&
        croppedSize.y > 0.0f;
    const glm::vec2 rtSize = useCroppedAutosizeLocalRT
        ? croppedSize
        : (restoreAutosizeCanvas ? logicalSize : objSize);
    // readPassFloatConstant / readPassVec2Constant now live in ImageObjectPassReaders.h (included above).
    const glm::vec2 effectGuardPadPx = [&]() -> glm::vec2 {
        const bool hasCropOffset =
            std::abs(obj.cropOffset.x) > 1.0f ||
            std::abs(obj.cropOffset.y) > 1.0f;
        if (!obj.autosize || !hasCropOffset || useAspectFit) return glm::vec2(0.0f);

        // WE keeps autosize/cropOffset effect passes at the cropped local RT
        // size.  The extra shake guard was an experimental anti-clipping path,
        // but m3's original #1706 pass is 1743x1702 (not +guard), and enabling
        // the guard shifts the later scene composite. Keep the experiment
        // opt-in for future shader probes instead of changing default geometry.
        const char* guardEnv = ::getenv("SCENE_EFFECT_GUARD_PAD");
        if (!guardEnv || (guardEnv[0] == '0' && guardEnv[1] == '\0')) {
            return glm::vec2(0.0f);
        }
        const bool useHeuristicPad =
            (guardEnv[0] == '1' && guardEnv[1] == '\0') ||
            std::strcmp(guardEnv, "auto") == 0;
        if (!useHeuristicPad) {
            char* end = nullptr;
            const float overridePad = std::strtof(guardEnv, &end);
            if (end != guardEnv && overridePad >= 0.0f) {
                return glm::vec2(std::clamp(overridePad, 0.0f, 256.0f));
            }
        }

        float pad = 0.0f;
        for (const auto& pass : obj.effectPasses) {
            if (!scenePassEffectVisible(pass)) continue;
            if (pass.shaderName != "effects/shake") continue;
            const float amp = std::clamp(readPassFloatConstant(pass, "strength", 0.1f), 0.0f, 0.75f);
            const float maxDimension = std::max(rtSize.x, rtSize.y);
            pad = std::max(pad, std::ceil(maxDimension * amp * amp) + 2.0f);
        }
        if (pad <= 0.0f) return glm::vec2(0.0f);

        return glm::vec2(std::clamp(pad, 0.0f, 256.0f));
    }();
    const glm::vec2 effectCanvasSize = rtSize + (2.0f * effectGuardPadPx);
    const bool usesSubrectCanvas =
        (!useCroppedAutosizeLocalRT && restoreAutosizeCanvas) ||
        effectGuardPadPx.x > 0.0f ||
        effectGuardPadPx.y > 0.0f;
    const glm::vec2 sceneSubrectCanvasSize =
        (restoreAutosizeCanvas ? logicalSize : objSize) + (2.0f * effectGuardPadPx);
    const bool usesSceneSubrectCanvas =
        restoreAutosizeCanvas ||
        effectGuardPadPx.x > 0.0f ||
        effectGuardPadPx.y > 0.0f;
    auto autoSwayPositionScaleForPass = [&](const ScenePass& pass) -> std::optional<vector_float2> {
        return autoSwayPositionScaleForPassCtx(pass, usesSubrectCanvas, croppedSize, effectCanvasSize);
    };
    auto autoSwayPositionOffsetForPass = [&](const ScenePass& pass) -> std::optional<vector_float2> {
        return autoSwayPositionOffsetForPassCtx(pass, usesSubrectCanvas, effectCanvasSize,
                                                visibleOffsetInLogical, effectGuardPadPx);
    };
    auto autoSwayScalarScaleForPass = [&](const ScenePass& pass) -> float {
        return autoSwayScalarScaleForPassCtx(pass, usesSubrectCanvas, croppedSize, effectCanvasSize);
    };
    auto logAutoSwayRemapForPass = [&](const ScenePass& pass) {
        logAutoSwayRemapForPassCtx(pass, obj, usesSubrectCanvas, croppedSize, effectCanvasSize,
                                   visibleOffsetInLogical, effectGuardPadPx);
    };
    auto textureSpaceStrengthScaleForPass = [&](const ScenePass& pass) -> float {
        return textureSpaceStrengthScaleForPassCtx(pass, obj, usesSubrectCanvas, croppedSize, effectCanvasSize);
    };
    const int targetW = useAspectFit ? (int)std::lround(compSize.x) : (int)std::lround(effectCanvasSize.x);
    const int targetH = useAspectFit ? (int)std::lround(compSize.y) : (int)std::lround(effectCanvasSize.y);
    const int objW = std::max(1, targetW);
    const int objH = std::max(1, targetH);

    spImagePrepDetail.reset();
    spImagePrepDetail.emplace(signpostProfile, "image.rt_setup");

    // Phase 3.6a — unified effect-quality scale for the main ping-pong
    // composite RTs.  Two layered sources, env var wins when set:
    //
    //   SCENE_EFFECT_RT_SCALE=<0.25..1.0>   — precise override (debug)
    //   UI "效果画质"                        — dynamicDistortionQuality enum
    //
    // Tier mapping (matches the distort ping-pong below for symmetry —
    // each UI tier now shrinks BOTH ping-pongs equally):
    //   Off        → 1.0  (no optimization)
    //   Balanced   → 0.75 (bandwidth ~-40%, quality near-imperceptible)
    //   Aggressive → 0.5  (bandwidth ~-75%, quality mild compromise)
    //
    // Profile rationale (Phase 3.3): the hottest effect encoders were
    // 96% Texture-Read-Limiter bound on long_island.  Shrinking their
    // sampled RTs trades a bilinear upsample at final composite for a
    // quadratic reduction in fetch bandwidth.  Historical "动态扭曲
    // 优化" already did this for the distort ping-pong (waterwaves /
    // foliagesway); extending the same scale to the main ping-pong
    // covers shake / pulse / bloom / all other effect chains.
    //
    // Correctness skip for file-mask objects: when an effect pass
    // binds a file mask (masks/*) to control WHERE the effect applies,
    // the mask boundary exists at ping-pong resolution.  If we scale
    // the ping-pong down, the final composite (ping-pong → scene
    // framebuffer) bilinear-upsamples the boundary, which BLEEDS
    // effect pixels into the masked-out region by ~1 full-res pixel
    // on each side.  Users see "effect in places it shouldn't be."
    // Detected via pre-scan of this object's effectPasses for any
    // binding name starting with "masks/".  Such objects stay at
    // full resolution; scale still applies to objects whose effects
    // are global (no mask) — long_island's biggest effect consumers
    // (shake/foliagesway on trees) typically fall in the latter group,
    // so power savings on masked-heavy scenes are reduced but non-zero.
    // isFlowMaskedRtScaleShader now lives in ImageObjectEffectPredicates.h (included above).
    static const bool kAllowAllMaskedEffectRTScale =
        envFlag("SCENE_EFFECT_RT_SCALE_MASKED", false);
    static const bool kAllowFlowMaskedEffectRTScale =
        envFlag("SCENE_EFFECT_RT_SCALE_MASKED_FLOW", false);
    static const bool kTraceMaskedEffectRTScale =
        envFlag("SCENE_EFFECT_RT_SCALE_MASKED_TRACE", false);
    const bool evaluateFlowMaskedRtScale =
        kAllowFlowMaskedEffectRTScale || kTraceMaskedEffectRTScale;
    const auto fileMaskIsFullCoverage = [&](const std::string& maskName) -> bool {
        if (maskName.rfind("masks/", 0) != 0) return false;
        id<MTLTexture> maskTex = m_textures.tryLoadTexture(maskName, assets);
        if (!maskTex) return false;
        const auto bb = m_textures.maskBounds(maskName);
        if (!bb || bb->texWidth == 0 || bb->texHeight == 0) return false;

        const int width = (int)bb->texWidth;
        const int height = (int)bb->texHeight;
        const int minX = (int)bb->minX;
        const int minY = (int)bb->minY;
        const int maxX = (int)bb->maxX;
        const int maxY = (int)bb->maxY;
        const int boundsW = std::max(0, maxX - minX + 1);
        const int boundsH = std::max(0, maxY - minY + 1);
        const double coverage = (double)boundsW * (double)boundsH /
                                std::max(1.0, (double)width * (double)height);
        const int edgeSlackX = std::max(2, (int)std::ceil((double)width * 0.005));
        const int edgeSlackY = std::max(2, (int)std::ceil((double)height * 0.005));
        return coverage >= 0.98 &&
               minX <= edgeSlackX &&
               minY <= edgeSlackY &&
               maxX + edgeSlackX + 1 >= width &&
               maxY + edgeSlackY + 1 >= height;
    };
    bool objUsesFileMask = false;
    bool allFileMasksSafeForFlowRtScale = true;
    bool anyFlowMaskedRtScalePass = false;
    for (const auto& pass : obj.effectPasses) {
        if (!scenePassEffectVisible(pass)) continue;
        bool passUsesFileMask = false;
        for (const auto& tb : pass.textures) {
            const std::string tbName = effectiveTextureBindingName(tb, &scene.properties);
            if (tbName.rfind("masks/", 0) != 0) continue;
            objUsesFileMask = true;
            passUsesFileMask = true;
            if (evaluateFlowMaskedRtScale) {
                allFileMasksSafeForFlowRtScale =
                    allFileMasksSafeForFlowRtScale && fileMaskIsFullCoverage(tbName);
            }
        }
        for (const auto& [slot, name] : pass.binds) {
            (void)slot;
            if (name.rfind("masks/", 0) != 0) continue;
            objUsesFileMask = true;
            passUsesFileMask = true;
            if (evaluateFlowMaskedRtScale) {
                allFileMasksSafeForFlowRtScale =
                    allFileMasksSafeForFlowRtScale && fileMaskIsFullCoverage(name);
            }
        }
        if (evaluateFlowMaskedRtScale && passUsesFileMask) {
            if (isFlowMaskedRtScaleShader(pass.shaderName)) {
                anyFlowMaskedRtScalePass = true;
            } else {
                allFileMasksSafeForFlowRtScale = false;
            }
        }
    }
    const bool pulseStraightEffectSource =
        !wantsFullscreenComposition &&
        !obj.materialPasses.empty() &&
        std::any_of(obj.effectPasses.begin(), obj.effectPasses.end(), [&](const ScenePass& pass) {
            return scenePassEffectVisible(pass) &&
                   pass.shaderName == "effects/pulse" &&
                   !pass.source.has_value();
        });
    bool currentIsStraightEffectSource = false;
    const bool flowMaskedRtScaleCandidate =
        evaluateFlowMaskedRtScale &&
        objUsesFileMask &&
        anyFlowMaskedRtScalePass &&
        allFileMasksSafeForFlowRtScale;
    static const float kEffectRTScaleEnv = []() {
        const char* s = ::getenv("SCENE_EFFECT_RT_SCALE");
        if (!s || !*s) return -1.0f;   // sentinel: env unset
        float v = (float)std::atof(s);
        if (!(v > 0.0f) || v > 1.0f) return -1.0f;
        return std::max(0.25f, v);
    }();
    const bool allowMaskedEffectRTScale =
        kAllowAllMaskedEffectRTScale ||
        (kAllowFlowMaskedEffectRTScale && flowMaskedRtScaleCandidate);
    const bool resolutionPolicyRequested =
        forceMetalFXEffectRtScale(ctx.resolution);
    float mainScale = 1.0f;
    if (resolutionPolicyRequested) {
        // One global scale owns the whole Spatial graph.  Do not multiply the
        // UI effect-quality tier into the manual MetalFX ratio.
        mainScale = 1.0f;
    } else if (objUsesFileMask && !allowMaskedEffectRTScale) {
        // Correctness > perf for this object.  See block comment above.
        mainScale = 1.0f;
    } else if (kEffectRTScaleEnv > 0.0f) {
        mainScale = kEffectRTScaleEnv;
    } else {
        switch (dynamicDistortionQuality) {
            case Metal::DynamicDistortionQuality::Balanced:   mainScale = 0.75f; break;
            case Metal::DynamicDistortionQuality::Aggressive: mainScale = 0.5f;  break;
            case Metal::DynamicDistortionQuality::Auto:
            case Metal::DynamicDistortionQuality::Off:
            default:                                          mainScale = 1.0f;  break;
        }
    }

    // Force every object-local effect RT into the exact same global resolution
    // domain as the MetalFX input.  This intentionally replaces the previous
    // projected-footprint eligibility heuristic: text, puppets, masks, shapes,
    // compose children, and explicit RT users all receive the manual Spatial
    // multiplier.  Physical storage changes; authored shader dimensions do not.
    static const bool kMetalFXObjectRtScaleTrace =
        envFlag("SCENE_METALFX_OBJECT_RT_SCALE_TRACE", false);
    const float resolutionScaleX = resolutionPolicyRequested
        ? ctx.resolution.internalScaleX()
        : 1.0f;
    const float resolutionScaleY = resolutionPolicyRequested
        ? ctx.resolution.internalScaleY()
        : 1.0f;
    const bool resolutionScaleApplied =
        resolutionScaleX < 0.999f || resolutionScaleY < 0.999f;
    const float mainPhysicalScaleX = mainScale * resolutionScaleX;
    const float mainPhysicalScaleY = mainScale * resolutionScaleY;
    const int scaledW = (mainPhysicalScaleX < 0.999f)
        ? std::max(1, (int)std::lround((float)objW * mainPhysicalScaleX))
        : objW;
    const int scaledH = (mainPhysicalScaleY < 0.999f)
        ? std::max(1, (int)std::lround((float)objH * mainPhysicalScaleY))
        : objH;
    if (kTraceMaskedEffectRTScale && objUsesFileMask) {
        static std::unordered_set<int> s_loggedMaskedRtScale;
        if (s_loggedMaskedRtScale.insert(obj.id).second) {
            sLog.out("[EffectRTScaleMasked] obj=", obj.id,
                     " name=", obj.name,
                     " candidate=", flowMaskedRtScaleCandidate ? 1 : 0,
                     " allow=", allowMaskedEffectRTScale ? 1 : 0,
                     " scale=", mainScale,
                     " fileMasksFull=", allFileMasksSafeForFlowRtScale ? 1 : 0,
                     " flowPass=", anyFlowMaskedRtScalePass ? 1 : 0);
        }
    }
    const RenderTargetExtent mainPingExtent{
        .physical = {scaledW, scaledH},
        .logical = {objW, objH},
        .domain = (scaledW < objW || scaledH < objH)
            ? RenderResolutionDomain::ObjectInternal
            : RenderResolutionDomain::AuthoredExact,
        .uniformSemantic = ResolutionUniformSemantic::AuthoredLogical,
        .resolutionEpoch = ctx.resolution.epoch,
    };
    auto mainPingName = [&](MainPingSide side) -> const std::string& {
        return side == MainPingSide::A ? pingA : pingB;
    };
    auto mainPingTexture = [&](MainPingSide side) -> id<MTLTexture> {
        return side == MainPingSide::A ? pingTexA : pingTexB;
    };
    auto configureMainPingExtents = [&]() {
        // Publish the authored/logical contract for both names together. This
        // preserves displacement-in-pixels shader semantics on scaled storage,
        // and lets another object resolve the sibling by name before this
        // cursor needs it. Only getTexture below is side-lazy.
        m_rts.configureExtent(pingA, mainPingExtent);
        m_rts.configureExtent(pingB, mainPingExtent);
    };
    auto recordMainPingSide = [&](MainPingSide side) {
        const std::size_t sideIndex = side == MainPingSide::A ? 0u : 1u;
        if (mainPingSidesRequested[sideIndex]) return;
        mainPingSidesRequested[sideIndex] = true;
        frameStats.mainPingSidesRequested++;
        frameStats.mainPingRequestedPixels +=
            (long long)scaledW * (long long)scaledH;
        if (side == MainPingSide::A) frameStats.mainPingSideARequests++;
        else frameStats.mainPingSideBRequests++;

        if (!resolutionPolicyRequested) return;
        frameStats.objectInternalRtSides++;
        frameStats.objectInternalLogicalPixels +=
            (long long)objW * (long long)objH;
        frameStats.objectInternalPhysicalPixels +=
            (long long)scaledW * (long long)scaledH;
        if (resolutionScaleApplied) {
            frameStats.objectInternalRtScaledSides++;
            if (objUsesFileMask) frameStats.objectInternalRtMaskedSides++;
        }
        if (mainPingSidesRequested[0] && mainPingSidesRequested[1]) {
            frameStats.objectInternalRtPairs++;
            if (resolutionScaleApplied) {
                frameStats.objectInternalRtScaledPairs++;
                if (objUsesFileMask) frameStats.objectInternalRtMaskedPairs++;
            }
        }
    };
    auto ensureMainPingSide = [&](MainPingSide side) -> id<MTLTexture> {
        if (id<MTLTexture> existing = mainPingTexture(side)) {
            recordMainPingSide(side);
            return existing;
        }
        configureMainPingExtents();
        if (side == MainPingSide::A) {
            pingTexA = m_rts.getTexture(pingA);
        } else {
            pingTexB = m_rts.getTexture(pingB);
        }
        id<MTLTexture> texture = mainPingTexture(side);
        if (texture) recordMainPingSide(side);
        return texture;
    };
    auto ensureMainPingPair = [&]() -> bool {
        id<MTLTexture> a = ensureMainPingSide(MainPingSide::A);
        id<MTLTexture> b = ensureMainPingSide(MainPingSide::B);
        return a && b;
    };
    auto ensureMainPingWritePlan = [&](const MainPingWritePlan& plan) -> id<MTLTexture> {
        switch (plan.ensure) {
            case MainPingEnsure::A:
                return ensureMainPingSide(MainPingSide::A);
            case MainPingEnsure::B:
                return ensureMainPingSide(MainPingSide::B);
            case MainPingEnsure::Both:
            default:
                return ensureMainPingPair()
                    ? mainPingTexture(plan.destination)
                    : nil;
        }
    };
    auto ensureTextEffectPingTargets = [&]() -> bool {
        return ensureTextEffectPingTargetsCtx(ctx, obj, cur);
    };
    auto textEffectPingNameFor = [&](id<MTLTexture> tex) -> std::string {
        return textEffectPingNameForCtx(obj, tex, cur);
    };

    // Keep the separate effect-quality scale disabled for file-mask objects:
    // a 0.5x boundary enlarged into a higher-resolution scene target bleeds.
    // The MetalFX multiplier is mandatory for this experiment and applies to
    // masked objects too; it is the same user-selected scale as m_mfxInput,
    // not a second independently chosen quality tier.
    float distortionScale = 1.0f;
    if (!resolutionPolicyRequested &&
        (!objUsesFileMask || allowMaskedEffectRTScale)) {
        switch (dynamicDistortionQuality) {
            case Metal::DynamicDistortionQuality::Balanced:
                distortionScale = 0.75f;
                break;
            case Metal::DynamicDistortionQuality::Aggressive:
                distortionScale = 0.5f;
                break;
            case Metal::DynamicDistortionQuality::Auto:
            case Metal::DynamicDistortionQuality::Off:
            default:
                distortionScale = 1.0f;
                break;
        }
    }
    auto ensureDistortPingTargets = [&]() -> bool {
        return ensureDistortPingTargetsCtx(
            ctx, cur,
            distortionScale * resolutionScaleX,
            distortionScale * resolutionScaleY,
            objW, objH, distortPingA, distortPingB,
            resolutionPolicyRequested,
            objUsesFileMask && resolutionScaleApplied);
    };

    if (kMetalFXObjectRtScaleTrace && resolutionPolicyRequested) {
        const uint64_t traceKey =
            (ctx.resolution.epoch * 0x9e3779b97f4a7c15ull) ^
            static_cast<uint32_t>(obj.id);
        static std::unordered_set<uint64_t> s_loggedResolutionPlans;
        if (s_loggedResolutionPlans.insert(traceKey).second) {
            sLog.out("[MetalFXObjectRT] obj=", obj.id,
                     " name=", obj.name,
                     " forced=", resolutionPolicyRequested ? 1 : 0,
                     " masked=", objUsesFileMask ? 1 : 0,
                     " authored=", objW, "x", objH,
                     " physical=", scaledW, "x", scaledH,
                     " resolutionScale=", resolutionScaleX, "x", resolutionScaleY,
                     " qualityScale=", mainScale,
                     " display=", ctx.resolution.displayExtent.width, "x",
                         ctx.resolution.displayExtent.height,
                     " internal=", ctx.resolution.internalExtent.width, "x",
                         ctx.resolution.internalExtent.height,
                     " epoch=", ctx.resolution.epoch);
        }
    }
    const bool lazyImagePingRts =
        ctx.lazyImagePingRtsEnabled && envFlag("SCENE_LAZY_IMAGE_PING_RTS", true);
    const bool lazyMainPingSides = lazyMainPingSideMaterializationEnabled(
        lazyImagePingRts, envFlag("SCENE_LAZY_IMAGE_PING_SIDES", true));
    if (!lazyImagePingRts) {
        ensureMainPingPair();
        ensureDistortPingTargets();
    }
    if (!current) {
        // 没有材质纹理时，给一张黑图。
        current = m_textures.loadTexture("", assets);
        currentRtName.clear();
    }

    auto textureRealUvMax = [&](const std::string& textureName) -> vector_float2 {
        vector_float2 uvMax{1.0f, 1.0f};
        if (textureName.empty()) return uvMax;
        if (auto tr = m_textures.texResolution(textureName)) {
            if (tr->texWidth > 0.0f) {
                uvMax.x = std::clamp(tr->realWidth / tr->texWidth, 0.0f, 1.0f);
            }
            if (tr->texHeight > 0.0f) {
                uvMax.y = std::clamp(tr->realHeight / tr->texHeight, 0.0f, 1.0f);
            }
        }
        return uvMax;
    };
    const vector_float2 baseTextureUvMax = textureRealUvMax(baseTextureName);

    const std::optional<std::array<WEQuadVertex, 6>> autosizePassPlacementVertices =
        usesSubrectCanvas
            ? [&]() -> std::optional<std::array<WEQuadVertex, 6>> {
                  auto verts = makeWEPassSubrectVertices(effectCanvasSize,
                                                         visibleOffsetInLogical + effectGuardPadPx,
                                                         croppedSize);
                  return verts;
              }()
            : std::nullopt;
    const bool baseTextureNeedsUvCrop =
        baseTextureUvMax.x < 0.9999f || baseTextureUvMax.y < 0.9999f;
    const std::optional<std::array<WEQuadVertex, 6>> baseTextureCopyVertices =
        baseTextureNeedsUvCrop
            ? std::optional<std::array<WEQuadVertex, 6>>(std::array<WEQuadVertex, 6>{
                  makeWEQuadVertex(glm::vec3(-1.0f, -1.0f, 0.0f), 0.0f, baseTextureUvMax.y),
                  makeWEQuadVertex(glm::vec3( 1.0f, -1.0f, 0.0f), baseTextureUvMax.x, baseTextureUvMax.y),
                  makeWEQuadVertex(glm::vec3(-1.0f,  1.0f, 0.0f), 0.0f, 0.0f),
                  makeWEQuadVertex(glm::vec3( 1.0f, -1.0f, 0.0f), baseTextureUvMax.x, baseTextureUvMax.y),
                  makeWEQuadVertex(glm::vec3( 1.0f,  1.0f, 0.0f), baseTextureUvMax.x, 0.0f),
                  makeWEQuadVertex(glm::vec3(-1.0f,  1.0f, 0.0f), 0.0f, 0.0f),
              })
            : std::nullopt;

    spImagePrepDetail.reset();
    spImagePrepDetail.emplace(signpostProfile, "image.puppet_prep");

    const auto computePuppetAlbedoPad = [&]() -> glm::vec2 {
        if (obj.puppetController == nullptr || !obj.puppetController->isValid()) {
            return glm::vec2(0.0f);
        }

        static const bool kForcePuppetPad = []() {
            const char* enable = ::getenv("SCENE_PUPPET_ALBEDO_PAD");
            return enable && enable[0] == '1' && enable[1] == '\0';
        }();
        static const bool kDisablePuppetPad = []() {
            const char* disable = ::getenv("SCENE_PUPPET_ALBEDO_PAD_DISABLE");
            return disable && disable[0] == '1' && disable[1] == '\0';
        }();
        if (kDisablePuppetPad) {
            return glm::vec2(0.0f);
        }

        bool hasAttachmentChild = false;
        for (const auto& child : scene.objects) {
            if (child.parentId == obj.id && !child.attachment.empty()) {
                hasAttachmentChild = true;
                break;
            }
        }
        if (hasAttachmentChild && !kForcePuppetPad) {
            return glm::vec2(0.0f);
        }

        glm::vec2 ext = obj.puppetController->getAnimationExtent();
        const bool finiteExtent = std::isfinite(ext.x) && std::isfinite(ext.y);
        const bool hasAnimatedTranslation = finiteExtent &&
            (std::fabs(ext.x) > 0.5f || std::fabs(ext.y) > 0.5f);
        if (!hasAnimatedTranslation && !kForcePuppetPad) {
            return glm::vec2(0.0f);
        }

        ext.x = finiteExtent ? std::fabs(ext.x) : 0.0f;
        ext.y = finiteExtent ? std::fabs(ext.y) : 0.0f;
        const float capX = std::max(0.0f, objSize.x * 0.5f);
        const float capY = std::max(0.0f, objSize.y * 0.5f);
        const float minX = std::min(2.0f, capX);
        const float minY = std::min(2.0f, capY);
        ext.x = std::clamp(ext.x, minX, capX);
        ext.y = std::clamp(ext.y, minY, capY);
        return ext;
    };
    const glm::vec2 puppetAlbedoPad = computePuppetAlbedoPad();

    // authoredOriginScreen already includes perspective-child adjustment
    // and autosize-logicalOrigin logic from the evaluator (or fallback).
    glm::vec2 authoredSceneSize = usesSceneSubrectCanvas ? sceneSubrectCanvasSize : objSize;
    // The puppet albedo RT below is allowed to grow when animation translates
    // the skinned mesh past the source texture envelope.  Grow the display
    // basis by the same amount so the deformed texture remains 1:1 on screen
    // instead of being squeezed into the original source rectangle.
    if (puppetAlbedoPad.x > 0.0f || puppetAlbedoPad.y > 0.0f) {
        authoredSceneSize += 2.0f * puppetAlbedoPad;
    }
    auto autosizeContentOffsetFromCanvasCenterForSize = [&](const glm::vec2& canvasSize) -> glm::vec2 {
        const glm::vec2 contentCenter =
            visibleOffsetInLogical + effectGuardPadPx + croppedSize * 0.5f;
        const glm::vec2 canvasC = canvasSize * 0.5f;
        return contentCenter - canvasC;
    };
    auto autosizeContentOffsetFromCanvasCenter = [&]() -> glm::vec2 {
        return autosizeContentOffsetFromCanvasCenterForSize(authoredSceneSize);
    };
    auto autosizeContentOffsetFromLogicalCanvasCenter = [&]() -> glm::vec2 {
        return autosizeContentOffsetFromCanvasCenterForSize(sceneSubrectCanvasSize);
    };
    auto readMirrorCompensationK = [](const char* envName) -> float {
        const char* s = ::getenv(envName);
        return s ? std::strtof(s, nullptr) : 2.0f;
    };
    // Keep this in sync with LayerEvaluator's flip-anchor compensation: the
    // effective mirror is the resolved world scale, including mirrored parents.
    const glm::vec3 mirrorScaleForAutosize = objScale3;

    // Reflection/flip fix (gated for verification). A flipped autosize object
    // mirrors its visible sub-rect ACROSS the canvas center: the flip pivots
    // about authoredOriginScreen (= canvas center) while the cropped content is
    // offset from it (visibleOffsetInLogical), so a 180-degree/negative-scale
    // flip throws the content to the opposite side of the big logical canvas
    // (the over_seas reflection train jumped to a stripe near the horizon). WE
    // keeps the content in place and only flips its orientation.
    //
    // The historical default path only fires for genuine ~180-degree Z
    // rotations on autosize objects. Authored negative-scale objects remain
    // excluded by default because mumu "Vinyl Cover" depends on that behavior.
    // Phase-1 puppet work enables the same shared offset math below by
    // default after the visual sweep; SCENE_AUTOSIZE_MIRROR_FIX=0 disables it.
    // That branch stays puppet-only until a later sweep proves generic
    // authored-scale compensation is safe. Authoritative compose passes use
    // their matrix translation directly for the final puppet mesh below, but
    // retain this logical-canvas correction for quad/scissor placement.
    if (envFlag("SCENE_REFL_FLIP_FIX", true) && restoreAutosizeCanvas && !isShapeObject &&
        std::abs(objAnglesRad3.x) < 0.01f && std::abs(objAnglesRad3.y) < 0.01f &&
        std::abs(std::abs(objAnglesRad3.z) - 3.14159265f) < 0.05f) {
        // (1) fold R(180°)·S(sx,sy) -> S(-sx,-sy): a clean negative-scale flip
        // with no rotation/pivot interaction.
        objAnglesRad3.z = 0.0f;
        drawScale3.x = -drawScale3.x;
        drawScale3.y = -drawScale3.y;
        // (2) undo the cross-canvas mirror of the visible sub-rect on each
        // now-negative axis, so the content flips in place at its authored side.
        const glm::vec2 off = autosizeContentOffsetFromCanvasCenter();
        const float k = readMirrorCompensationK("SCENE_REFL_FLIP_K");
        // The fold negates BOTH scale axes, so the autosize canvas places the
        // cropped content on the OPPOSITE side of the canvas on EACH axis.
        // Compensate per-axis so the visible content stays at its authored
        // screen position: a now-negative axis (content moved to the mirror
        // side) shifts by +k*off; a now-positive axis (the original negative
        // scale that the fold un-mirrored, e.g. the reflection's X) shifts by
        // -k*off.  (Previously only the negative axis was compensated, leaving
        // the reflection train +2*off.x = ~+1300px to the right of the main.)
        authoredOriginScreen.x += (drawScale3.x < 0.0f ? k : -k) * off.x;
        authoredOriginScreen.y += (drawScale3.y < 0.0f ? k : -k) * off.y;
    } else if (envFlag("SCENE_AUTOSIZE_MIRROR_FIX", true) &&
               restoreAutosizeCanvas &&
               !isShapeObject &&
               obj.puppetController != nullptr &&
               obj.puppetController->isValid()) {
        const bool mirrorX = mirrorScaleForAutosize.x < 0.0f;
        const bool mirrorY = mirrorScaleForAutosize.y < 0.0f;
        if (mirrorX || mirrorY) {
            const glm::vec2 before = authoredOriginScreen;
            // Authored-scale mirror placement is about the crop/autosize
            // logical canvas. Do not include puppetAlbedoPad here: that pad
            // expands the albedo envelope for animation, but should not move
            // the visible cropped sub-rect across the author's canvas.
            const glm::vec2 off = autosizeContentOffsetFromLogicalCanvasCenter();
            const float k = readMirrorCompensationK("SCENE_AUTOSIZE_MIRROR_K");
            if (mirrorX) {
                authoredOriginScreen.x += k * off.x;
            }
            if (mirrorY) {
                authoredOriginScreen.y += k * off.y;
            }
            if (envFlag("SCENE_AUTOSIZE_MIRROR_TRACE", false)) {
                sLog.out("[AutosizeMirrorFix] obj=", obj.id,
                         " name=", obj.name,
                         " mirrorScale=(", mirrorScaleForAutosize.x, ",", mirrorScaleForAutosize.y, ")",
                         " drawScale=(", drawScale3.x, ",", drawScale3.y, ")",
                         " off=(", off.x, ",", off.y, ")",
                         " k=", k,
                         " origin=(", before.x, ",", before.y, ")->(",
                         authoredOriginScreen.x, ",", authoredOriginScreen.y, ")");
            }
        }
    }
    const glm::vec2 scaledSceneSize(authoredSceneSize.x * drawScale3.x, authoredSceneSize.y * drawScale3.y);
    authoredOriginScreen += textLayerQuadCenterOffset(obj, scaledSceneSize);
    authoredOriginScreen += textLayerExtraPaddingAnchorOffset(
        obj, textEffectPaddingX * std::abs(drawScale3.x));
    float left = authoredOriginScreen.x - (scaledSceneSize.x * 0.5f);
    float top = authoredOriginScreen.y - (scaledSceneSize.y * 0.5f);
    float right = authoredOriginScreen.x + (scaledSceneSize.x * 0.5f);
    float bottom = authoredOriginScreen.y + (scaledSceneSize.y * 0.5f);

    // The evaluator owns cropoffset canvas reconstruction and passes logical
    // size plus visible offsets here. Keep the renderer's draw path in the
    // plain padded-quad basis so placement, UV reconstruction, and effect RT
    // sampling do not fight each other.
    // Debug: dump quad AABB + computed polygon centroid for shape:quad anchor objects
    if (obj.shape == "quad" && obj.hasEffectAnchorUV) {
        static const bool kAabbDbg = []() {
            const char* s = ::getenv("SCENE_QUAD_AABB_DEBUG");
            return s && s[0] == '1' && s[1] == '\0';
        }();
        if (kAabbDbg) {
            const float scenePx = authoredOriginScreen.x + (obj.effectAnchorUV.x - 0.5f) * scaledSceneSize.x;
            const float scenePy = authoredOriginScreen.y + (obj.effectAnchorUV.y - 0.5f) * scaledSceneSize.y;
            sLog.out("[QuadAABB] obj=", obj.id,
                     " authoredOrigin=(", authoredOriginScreen.x, ",", authoredOriginScreen.y, ")",
                     " scaledSize=(", scaledSceneSize.x, ",", scaledSceneSize.y, ")",
                     " AABB L=", left, " T=", top, " R=", right, " B=", bottom,
                     " expectedPolygonCenter=(", scenePx, ",", scenePy, ")");
        }
    }

    const glm::vec2 imageAlignmentOffset =
        imageLayerQuadCenterOffset(obj, scaledSceneSize);
    left += imageAlignmentOffset.x;
    right += imageAlignmentOffset.x;
    top += imageAlignmentOffset.y;
    bottom += imageAlignmentOffset.y;

    const glm::vec2 objOrigin = screenToCentered(authoredOriginScreen, orthoSize);
    // Parallax offset is now baked into authoredOriginScreen by
    // LayerEvaluator's propagatedRootShiftScreen channel (option-c phases 1 & 2):
    // both static and mouse parallax flow through the same root-injected
    // ResolvedTransform field, propagated to all descendants via
    // applyParentTransform.  Per-object recomputation here would double-apply.
    // Variable kept zero to preserve existing arithmetic structure of the
    // downstream model matrix / sceneP0..P3 corner expressions.
    const glm::vec2 parallaxOffset(0.0f, 0.0f);
    const glm::vec2 objOriginParallax = objOrigin + parallaxOffset;

    // Wallpaper Engine composes authored Euler angles as Rz * Ry * Rx. This
    // is the same convention used by TransformResolver for parent transforms;
    // the image path previously used Rx * Ry * Rz, so only genuinely tilted
    // layers were wrong (Amiya's media title was the visible example). Keep
    // the canonical composition in one helper instead of maintaining a second
    // renderer-local convention.
    const glm::mat4 objectRotation = sceneRotationMatrixXYZ(objAnglesRad3);

    // Model matrix for standard quad: maps [-1,1] → world pixel coords.
    glm::mat4 model(1.0f);
    model = glm::translate(model, glm::vec3(objOriginParallax.x, objOriginParallax.y, objOrigin3.z));
    model *= objectRotation;
    model = glm::scale(model, glm::vec3(drawScale3.x * objSize.x * 0.5f,
                                        drawScale3.y * objSize.y * 0.5f,
                                        drawScale3.z));
    const auto relativeBasisAxisScale = [](float drawScale, float decomposedScale) {
        return std::abs(decomposedScale) > 1.0e-6f
            ? drawScale / decomposedScale
            : 1.0f;
    };
    if (composeRelativeMatrixYUp.has_value()) {
        const glm::mat3& relative = *composeRelativeMatrixYUp;
        const float adjustX = relativeBasisAxisScale(drawScale3.x, resolved.scale.x);
        const float adjustY = relativeBasisAxisScale(drawScale3.y, resolved.scale.y);
        model = glm::mat4(1.0f);
        model[0][0] = relative[0][0] * adjustX * objSize.x * 0.5f;
        model[0][1] = relative[0][1] * adjustX * objSize.x * 0.5f;
        model[1][0] = relative[1][0] * adjustY * objSize.y * 0.5f;
        model[1][1] = relative[1][1] * adjustY * objSize.y * 0.5f;
        model[2][2] = drawScale3.z;
        model[3][0] = objOriginParallax.x;
        model[3][1] = objOriginParallax.y;
        model[3][2] = objOrigin3.z;
    }

    glm::vec2 puppetOriginScreen = authoredOriginScreen;
    if (composeRelativeMatrixYUp.has_value()) {
        // Puppet MDLV vertices are already expressed around the authored layer
        // origin. In an owner-local pass the affine relative matrix is the
        // authoritative mapping for both its signed basis and its translation.
        // Reconstructing this anchor through the evaluator's autosize canvas
        // and then adding cropoffset again is only an approximation; mirrored
        // crops expose the error because the logical-canvas compensation is
        // applied on the opposite side. Map the exact Y-up translation into
        // the padded owner RT's Y-down screen basis instead. This is the same
        // origin used by WE's final skinned composite (486.rdc EID195/256/318).
        const glm::mat3& relative = *composeRelativeMatrixYUp;
        puppetOriginScreen = glm::vec2(
            0.5f * orthoSize.x + relative[2][0],
            0.5f * orthoSize.y - relative[2][1]);
    } else if (usesSceneSubrectCanvas &&
               sceneSubrectCanvasSize.x > 0.0f && sceneSubrectCanvasSize.y > 0.0f) {
        const glm::vec2 visibleCenterInCanvas =
            visibleOffsetInLogical + effectGuardPadPx + (croppedSize * 0.5f);
        const glm::vec2 canvasCenter = sceneSubrectCanvasSize * 0.5f;
        const glm::vec2 untransformedContentOffset =
            visibleCenterInCanvas - canvasCenter;
        const glm::vec2 contentOffset = composeRelativeMatrixYUp.has_value()
            ? transformScreenVectorByYUpMatrix(
                  *composeRelativeMatrixYUp,
                  untransformedContentOffset)
            : untransformedContentOffset *
                  glm::vec2(drawScale3.x, drawScale3.y);
        puppetOriginScreen += contentOffset;
    }
    // Legacy/decomposed paths retain the evaluator's rest-pose correction.
    // Authoritative owner passes instead get the same resolved placement from
    // the relative matrix translation above (486.rdc EID195/256/318).
    const glm::vec2 puppetOriginCentered = screenToCentered(puppetOriginScreen, orthoSize) + parallaxOffset;

    // Puppet model matrix: maps pixel-space mesh coords → world coords.
    // Unlike the quad model, this only applies layer scale + rotation + translation,
    // NOT the size-to-unit scaling, because puppet vertices are already in pixel space.
    glm::mat4 puppetModel(1.0f);
    puppetModel = glm::translate(puppetModel, glm::vec3(puppetOriginCentered.x, puppetOriginCentered.y, objOrigin3.z));
    puppetModel *= objectRotation;
    puppetModel = glm::scale(puppetModel, glm::vec3(drawScale3.x, drawScale3.y, drawScale3.z));
    if (composeRelativeMatrixYUp.has_value()) {
        const glm::mat3& relative = *composeRelativeMatrixYUp;
        const float adjustX = relativeBasisAxisScale(drawScale3.x, resolved.scale.x);
        const float adjustY = relativeBasisAxisScale(drawScale3.y, resolved.scale.y);
        puppetModel = glm::mat4(1.0f);
        puppetModel[0][0] = relative[0][0] * adjustX;
        puppetModel[0][1] = relative[0][1] * adjustX;
        puppetModel[1][0] = relative[1][0] * adjustY;
        puppetModel[1][1] = relative[1][1] * adjustY;
        puppetModel[2][2] = drawScale3.z;
        puppetModel[3][0] = puppetOriginCentered.x;
        puppetModel[3][1] = puppetOriginCentered.y;
        puppetModel[3][2] = objOrigin3.z;
    }
    static const bool kPuppetWorldMatrixBasis =
        envFlag("SCENE_PUPPET_WORLD_MATRIX_BASIS", false);
    const bool usePuppetWorldMatrixBasis =
        kPuppetWorldMatrixBasis &&
        obj.puppetController != nullptr &&
        evalNode &&
        evalNode->flags.usesAttachmentSpace &&
        evalNode->transform.hasWorldMatrixYUp;
    if (usePuppetWorldMatrixBasis) {
        const glm::mat3& m = evalNode->transform.worldMatrixYUp;
        // Diagnostic only for now. WE composes layer transforms as a full matrix
        // stack (IDA sub_14015F440), but enabling this without deriving the
        // clip/scissor quad from the same basis mixes two transform semantics.
        puppetModel = glm::mat4(1.0f);
        puppetModel[0][0] = m[0][0];
        puppetModel[0][1] = m[0][1];
        puppetModel[1][0] = m[1][0];
        puppetModel[1][1] = m[1][1];
        puppetModel[2][2] = drawScale3.z;
        puppetModel[3][0] = puppetOriginCentered.x;
        puppetModel[3][1] = puppetOriginCentered.y;
        puppetModel[3][2] = objOrigin3.z;
    }

    const glm::mat4& viewProj = ctx.viewProj;
    const glm::mat4 mvp = viewProj * model;
    const glm::mat4 puppetMvp = viewProj * puppetModel;
    const glm::vec2 pivotCentered = screenToCentered(authoredOriginScreen, orthoSize) + parallaxOffset;
    const glm::vec3 pivotScene(pivotCentered.x, pivotCentered.y, objOrigin3.z);
    auto rotateSceneCorner = [&](const glm::vec3& point) -> glm::vec3 {
        const glm::vec4 rotated = objectRotation * glm::vec4(point - pivotScene, 1.0f);
        return glm::vec3(rotated) + pivotScene;
    };
    glm::vec3 sceneP0 = rotateSceneCorner(glm::vec3(screenToCentered(glm::vec2(left, top), orthoSize) + parallaxOffset, 0.0f));
    glm::vec3 sceneP1 = rotateSceneCorner(glm::vec3(screenToCentered(glm::vec2(left, bottom), orthoSize) + parallaxOffset, 0.0f));
    glm::vec3 sceneP2 = rotateSceneCorner(glm::vec3(screenToCentered(glm::vec2(right, top), orthoSize) + parallaxOffset, 0.0f));
    glm::vec3 sceneP3 = rotateSceneCorner(glm::vec3(screenToCentered(glm::vec2(right, bottom), orthoSize) + parallaxOffset, 0.0f));
    if (composeRelativeMatrixYUp.has_value()) {
        const glm::mat3& relative = *composeRelativeMatrixYUp;
        const float adjustX = relativeBasisAxisScale(drawScale3.x, resolved.scale.x);
        const float adjustY = relativeBasisAxisScale(drawScale3.y, resolved.scale.y);
        const glm::vec2 basisXScreen = transformScreenVectorByYUpMatrix(
            relative, glm::vec2(authoredSceneSize.x * 0.5f * adjustX, 0.0f));
        const glm::vec2 basisYScreen = transformScreenVectorByYUpMatrix(
            relative, glm::vec2(0.0f, authoredSceneSize.y * 0.5f * adjustY));
        const glm::vec2 exactCenterScreen =
            authoredOriginScreen + imageAlignmentOffset;
        const glm::vec2 exactCenter =
            screenToCentered(exactCenterScreen, orthoSize) + parallaxOffset;
        const auto centeredDelta = [](const glm::vec2& screenDelta) {
            return glm::vec2(screenDelta.x, -screenDelta.y);
        };
        sceneP0 = glm::vec3(exactCenter + centeredDelta(-basisXScreen - basisYScreen), 0.0f);
        sceneP1 = glm::vec3(exactCenter + centeredDelta(-basisXScreen + basisYScreen), 0.0f);
        sceneP2 = glm::vec3(exactCenter + centeredDelta( basisXScreen - basisYScreen), 0.0f);
        sceneP3 = glm::vec3(exactCenter + centeredDelta( basisXScreen + basisYScreen), 0.0f);
    }
    const std::array<WEQuadVertex, 6> sceneQuadVertices = {
        makeWEQuadVertex(sceneP0, 0.0f, 0.0f),
        makeWEQuadVertex(sceneP1, 0.0f, 1.0f),
        makeWEQuadVertex(sceneP2, 1.0f, 0.0f),
        makeWEQuadVertex(sceneP2, 1.0f, 0.0f),
        makeWEQuadVertex(sceneP1, 0.0f, 1.0f),
        makeWEQuadVertex(sceneP3, 1.0f, 1.0f),
    };
    auto scenePointToPreprojectedClip = [&](const glm::vec3& p) {
        glm::vec3 clip = centeredToClip(p, orthoSafe);
        // These vertices bypass the normal MVP path and are already in clip
        // XY. Keep clip Z at GL 0 (D3D/Metal post-transform depth 0.5);
        // carrying rotated scene Z here clips tilted parent/image quads.
        clip.z = 0.0f;
        return clip;
    };
    std::array<WEQuadVertex, 6> clipQuadVertices = {
        makeWEQuadVertex(scenePointToPreprojectedClip(sceneP0), 0.0f, 0.0f),
        makeWEQuadVertex(scenePointToPreprojectedClip(sceneP1), 0.0f, 1.0f),
        makeWEQuadVertex(scenePointToPreprojectedClip(sceneP2), 1.0f, 0.0f),
        makeWEQuadVertex(scenePointToPreprojectedClip(sceneP2), 1.0f, 0.0f),
        makeWEQuadVertex(scenePointToPreprojectedClip(sceneP1), 0.0f, 1.0f),
        makeWEQuadVertex(scenePointToPreprojectedClip(sceneP3), 1.0f, 1.0f),
    };
    if (objectUsesModelSpaceBillboard(scene, obj) &&
        envFlag("SCENE_SOLID_IMAGE_BILLBOARD", true)) {
        const ResolvedTransform modelSpaceResolved = resolveModelSpaceTransform(obj);
        const float targetW = full ? (float)full.width : std::max(orthoSafe.x, 1.0f);
        const float targetH = full ? (float)full.height : std::max(orthoSafe.y, 1.0f);
        glm::vec3 billboardScale = modelSpaceResolved.scale;
        billboardScale.x *= textRasterDisplayScale;
        billboardScale.y *= textRasterDisplayScale;

        const glm::vec2 scaledBillboardSize(objSize.x * billboardScale.x,
                                            objSize.y * billboardScale.y);
        glm::vec2 centerOffsetScreen =
            imageLayerQuadCenterOffset(obj, scaledBillboardSize);
        if (obj.textLayer) {
            centerOffsetScreen += textLayerQuadCenterOffset(obj, scaledBillboardSize);
            centerOffsetScreen += textLayerExtraPaddingAnchorOffset(
                obj, textEffectPaddingX * std::abs(billboardScale.x));
        }

        clipQuadVertices = projectBillboardToClip(scene, modelSpaceResolved.origin,
                                                  billboardScale, objSize,
                                                  targetW, targetH,
                                                  centerOffsetScreen,
                                                  modelSpaceResolved.anglesDeg.z).clipQuad;
    }
    std::optional<std::array<WEQuadVertex, 6>> shapeQuadPointClipVertices;
    if (shapeQuadPointGeometry) {
        const float shapeSide = std::min(std::abs(scaledSceneSize.x), std::abs(scaledSceneSize.y));
        auto pointToScene = [&](glm::vec2 uv) -> glm::vec3 {
            const glm::vec2 pointScreen =
                authoredOriginScreen +
                glm::vec2((uv.x - 0.5f) * shapeSide,
                          (uv.y - 0.5f) * shapeSide);
            return rotateSceneCorner(glm::vec3(
                screenToCentered(pointScreen, orthoSize) + parallaxOffset,
                0.0f));
        };
        const glm::vec2 p0 = obj.effectQuadPoints[0];
        const glm::vec2 p1 = obj.effectQuadPoints[1];
        const glm::vec2 p2 = obj.effectQuadPoints[2];
        const glm::vec2 p3 = obj.effectQuadPoints[3];
        const glm::vec3 q0 = scenePointToPreprojectedClip(pointToScene(p0));
        const glm::vec3 q1 = scenePointToPreprojectedClip(pointToScene(p1));
        const glm::vec3 q2 = scenePointToPreprojectedClip(pointToScene(p2));
        const glm::vec3 q3 = scenePointToPreprojectedClip(pointToScene(p3));
        // RenderDoc's D3D capture for these point quads uses indexed triangles
        // 0,2,1 and 0,3,2.  Keep the same diagonal so perspective-style
        // lightshaft coordinates interpolate like Windows.
        shapeQuadPointClipVertices = std::array<WEQuadVertex, 6>{
            makeWEQuadVertex(q0, p0.x, p0.y),
            makeWEQuadVertex(q2, p2.x, p2.y),
            makeWEQuadVertex(q1, p1.x, p1.y),
            makeWEQuadVertex(q0, p0.x, p0.y),
            makeWEQuadVertex(q3, p3.x, p3.y),
            makeWEQuadVertex(q2, p2.x, p2.y),
        };
        static const bool kShapeQuadLinearLightshaftRect =
            envFlag("SCENE_SHAPE_QUAD_LINEAR_LIGHTSHAFT_RECT", false);
        if (shapeQuadLinearDirectLightshafts && kShapeQuadLinearLightshaftRect) {
            shapeQuadPointClipVertices = std::array<WEQuadVertex, 6>{
                makeWEQuadVertex(scenePointToPreprojectedClip(sceneP0), p0.x, p0.y),
                makeWEQuadVertex(scenePointToPreprojectedClip(sceneP2), p1.x, p1.y),
                makeWEQuadVertex(scenePointToPreprojectedClip(sceneP3), p2.x, p2.y),
                makeWEQuadVertex(scenePointToPreprojectedClip(sceneP0), p0.x, p0.y),
                makeWEQuadVertex(scenePointToPreprojectedClip(sceneP3), p2.x, p2.y),
                makeWEQuadVertex(scenePointToPreprojectedClip(sceneP1), p3.x, p3.y),
            };
        }
        clipQuadVertices = *shapeQuadPointClipVertices;
        if (envFlag("SCENE_SHAPE_DIRECTDRAW_DEBUG", false)) {
            for (size_t vi = 0; vi < shapeQuadPointClipVertices->size(); ++vi) {
                const WEQuadVertex& vv = (*shapeQuadPointClipVertices)[vi];
                sLog.out("[ShapePointVertex] obj=", obj.id,
                         " i=", (int)vi,
                         " pos=(", vv.px, ",", vv.py, ",", vv.pz, ")",
                         " uv=(", vv.u, ",", vv.v, ")",
                         " linearRect=", (shapeQuadLinearDirectLightshafts && kShapeQuadLinearLightshaftRect) ? 1 : 0);
            }
        }
    }

    // Ordinary image quads are already expressed in clip space and use an
    // identity MVP in the WE draw path, so the jittered scene projection above
    // cannot move them. Apply the Temporal raster offset directly to their
    // preprojected vertices. The object-motion capture below subtracts this
    // exact offset again before retaining current/previous endpoints; its
    // guide rasterizer then reapplies only the current jitter for coverage.
    // Consequently a static layer produces zero motion while its color and
    // guide coverage still land on the same subpixel sample.
    const glm::vec2 temporalJitterClip =
        temporalJitterClipOffset(ctx.resolution);
    if (temporalJitterClip.x != 0.0f || temporalJitterClip.y != 0.0f) {
        for (WEQuadVertex& vertex : clipQuadVertices) {
            const glm::vec2 jittered = temporalJitteredClipPosition(
                {vertex.px, vertex.py}, ctx.resolution);
            vertex.px = jittered.x;
            vertex.py = jittered.y;
        }
        if (shapeQuadPointClipVertices.has_value()) {
            *shapeQuadPointClipVertices = clipQuadVertices;
        }
    }

    // P3 ordinary-object motion provider. Capture the renderer's actual final
    // clip quad after keyframes, script/audio mutations, parent transforms,
    // camera parallax, alignment, rotation, and billboard projection have all
    // been resolved. The host advances this sparse geometry exactly once per
    // real frame; FI-only display ticks retain it unchanged.
    //
    // Autosize can replace this quad later during the final composite, Puppet
    // needs per-vertex deformation, compose children live in an owner-local
    // target, and framebuffer-feedback content is not representable by a rigid
    // quad. Those routes deliberately remain untracked until their dedicated
    // providers exist rather than emitting plausible-but-wrong motion.
    std::optional<std::size_t> objectMotionGeometryIndex;
    id<MTLTexture> pendingObjectMotionCoverageTexture = nil;
    std::array<WEQuadVertex, 6> pendingObjectMotionCoverageQuad{};
    float pendingObjectMotionCoverageAlphaScale = 1.0f;
    bool pendingObjectMotionCoverageExact = false;
    const bool ordinaryMotionGeometryEligible =
        !obj.fullscreen && !obj.autosize &&
        obj.puppetController == nullptr && obj.puppetFile.empty() &&
        !shapeQuadPointGeometry;
    const bool currentDepthGeometryEligible =
        ctx.objectDepthGeometryOutputEnabled &&
        obj.puppetController == nullptr && obj.puppetFile.empty();
    if (ctx.objectMotionGeometryOutputEnabled &&
        ctx.objectMotionGeometries != nullptr &&
        compositeToScene && isVisible &&
        !ctx.activeComposeLayer.has_value() &&
        (ordinaryMotionGeometryEligible || currentDepthGeometryEligible)) {
        const auto passReadsSceneTarget = [](const ScenePass& pass) {
            return passReferencesSceneTarget(pass);
        };
        const bool readsSceneTarget =
            std::any_of(obj.materialPasses.begin(), obj.materialPasses.end(),
                        passReadsSceneTarget) ||
            std::any_of(obj.effectPasses.begin(), obj.effectPasses.end(),
                        [&](const ScenePass& pass) {
                            return scenePassEffectVisible(pass) &&
                                   passReadsSceneTarget(pass);
                        });
        if (!readsSceneTarget) {
            SceneObjectMotionGeometry geometry;
            geometry.objectId = obj.id;
            geometry.sceneIndex = obj.sceneIndex;
            geometry.topologyToken =
                kSceneObjectMotionStandardQuadTopology;
            geometry.contentWidth = objSize.x;
            geometry.contentHeight = objSize.y;
            constexpr std::array<std::size_t, 4> kMotionCorners = {0, 1, 2, 5};
            for (std::size_t corner = 0; corner < kMotionCorners.size(); ++corner) {
                const WEQuadVertex& vertex = clipQuadVertices[kMotionCorners[corner]];
                // Color coverage is raster-jittered, but motion history must
                // retain the reference-frame endpoints. The guide pass adds
                // the current jitter back only to its raster position while
                // computing previous-current vectors from these unjittered
                // corners.
                const glm::vec2 referenceClip =
                    temporalReferenceClipPosition(
                        {vertex.px, vertex.py}, ctx.resolution);
                geometry.clipCorners[corner] = {
                    referenceClip.x,
                    referenceClip.y,
                };
            }
            // Final alpha/UV ownership is resolved later by either the direct
            // scene path or the regular final-copy path. Start Unknown so any
            // early return or unsupported shader remains honest in the ledger.
            geometry.coverageTopologyToken = 0;
            geometry.coverageSourceIndex =
                kInvalidSceneObjectMotionCoverageSourceIndex;
            m_objectMotionCoverageCache.erase(obj.id);
            m_objectMotionGeometryCache.insert_or_assign(obj.id, geometry);
            objectMotionGeometryIndex =
                ctx.objectMotionGeometries->size();
            ctx.objectMotionGeometries->push_back(geometry);
        } else {
            m_objectMotionGeometryCache.erase(obj.id);
            m_objectMotionCoverageCache.erase(obj.id);
            if (ctx.objectDepthGeometryOutputEnabled) {
                // A framebuffer-feedback layer cannot expose independent
                // current alpha. Partial depth underneath it would describe
                // the wrong visible owner, so fail the whole depth frame.
                ctx.invalidateObjectMotionObservation(
                    "framebuffer-feedback-layer", obj.id);
            }
        }
    } else if (ctx.objectMotionGeometryOutputEnabled &&
               compositeToScene &&
               !ctx.activeComposeLayer.has_value()) {
        m_objectMotionGeometryCache.erase(obj.id);
        m_objectMotionCoverageCache.erase(obj.id);
    }
    id<MTLTexture> fullCompositeTarget = full ? full : fullPrimary;
    const auto intersectWithViewportScissor =
        [&](std::optional<MTLScissorRect> scissor,
            id<MTLTexture> target,
            bool enabled,
            float guardPx) -> std::optional<MTLScissorRect> {
            return intersectWithViewportScissorCtx(
                ctx, scissor, target, enabled, guardPx);
        };
    // The Windows OL billboard uses the full viewport scissor. Let triangle
    // coverage clip it so motion cannot strand an outdated object AABB here.
    const bool unclippedOutlineBillboard = objectHasOutlineBillboardMaterial(obj);
    std::optional<MTLScissorRect> fullCompositeScissor =
        (!unclippedOutlineBillboard && fullCompositeTarget)
            ? scissorFromClipQuad(clipQuadVertices, fullCompositeTarget)
            : std::nullopt;
    if (!unclippedOutlineBillboard) {
        fullCompositeScissor = intersectWithViewportScissor(fullCompositeScissor,
                                                            fullCompositeTarget,
                                                            ctx.viewportSceneScissorEnabled,
                                                            ctx.viewportSceneScissorGuardPx);
    }
    const bool logFinalQuad = finalQuadDebug &&
                              (!finalQuadDebugObject.has_value() || *finalQuadDebugObject == obj.id);
    if (logFinalQuad) {
        const glm::vec2 effectiveParallaxDepth = resolveObjectParallaxDepth(obj);
        auto logMatRow = [&](const char* label, const glm::mat4& m, int row) {
            sLog.out("[SceneFinalQuad] obj=", obj.id, " ", label, row,
                     "=", m[0][row], ",", m[1][row], ",", m[2][row], ",", m[3][row]);
        };
        sLog.out("[SceneFinalQuad] obj=", obj.id,
                 " shader=", obj.colorBlendMode > 0 ? "genericimage3" : "genericimage2",
                 " originScreen=", authoredOriginScreen.x, ",", authoredOriginScreen.y,
                 " scaledSize=", scaledSceneSize.x, "x", scaledSceneSize.y,
                 " leftTopRightBottom=", left, ",", top, ",", right, ",", bottom,
                 " parallax=", parallaxOffset.x, ",", parallaxOffset.y);
        sLog.out("[SceneFinalQuad] obj=", obj.id,
                 " parent=", obj.parentId,
                 " ownDepth=", obj.parallaxDepth.x, ",", obj.parallaxDepth.y,
                 " hasOwnDepth=", obj.hasParallaxDepth,
                 " effectiveDepth=", effectiveParallaxDepth.x, ",", effectiveParallaxDepth.y,
                 " disp=", scene.parallaxDisplacement.x, ",", scene.parallaxDisplacement.y,
                 " parallaxEnabled=", scene.parallax.enabled);
        for (size_t vi = 0; vi < sceneQuadVertices.size(); ++vi) {
            const auto& v = sceneQuadVertices[vi];
            sLog.out("[SceneFinalQuad] obj=", obj.id, " v", vi,
                     " pos=", v.px, ",", v.py, ",", v.pz,
                     " uv=", v.u, ",", v.v);
        }
        for (size_t vi = 0; vi < clipQuadVertices.size(); ++vi) {
            const auto& v = clipQuadVertices[vi];
            sLog.out("[SceneFinalQuad] obj=", obj.id, " clipV", vi,
                     " pos=", v.px, ",", v.py, ",", v.pz,
                     " uv=", v.u, ",", v.v);
        }
        logMatRow("viewProj.row", viewProj, 0);
        logMatRow("viewProj.row", viewProj, 1);
        logMatRow("viewProj.row", viewProj, 2);
        logMatRow("viewProj.row", viewProj, 3);
    }

    // ── Puppet skinning data preparation ──
    // For objects with a puppet controller, build per-vertex blend data and
    // bone transform arrays so the shader can perform GPU skinning.
    auto& puppetSkinning = pstate.puppetSkinning;  // puppet albedo-route field-group
    buildPuppetSkinningCtx(ctx, obj, authoredOriginScreen, objSize, puppetMvp,
                           baseTexture,
                           puppetSkinning);

    // Helper: inject puppet skinning combos into a combo map.
    auto applyPuppetCombos = [&](std::map<std::string, int>& combos) {
        applyPuppetCombosCtx(puppetSkinning, combos);
    };

    auto& puppetAlbedoRendered = pstate.puppetAlbedoRendered;  // puppet albedo-route field-group
    auto& puppetAlbedoMotionRT = pstate.puppetAlbedoMotionRT;
    spImagePrepDetail.reset();

    // ── Puppet route selection ──
    // Parsed MDLV data is the final display mesh. The route is selected from
    // mesh/pass facts in PuppetRenderPlan.h; attachment names and recognized
    // compose-owner shapes are deliberately not part of the decision.
    // SCENE_PUPPET_DISABLE_SKIN=1 remains a diagnostic kill-switch.
    static const bool kDisablePuppetSkin = []() {
        const char* disable = ::getenv("SCENE_PUPPET_DISABLE_SKIN");
        return disable && disable[0] == '1' && disable[1] == '\0';
    }();
    if (kDisablePuppetSkin) {
        puppetSkinning.reset();
    }

    const bool puppetMotionCandidateForFrame =
        ctx.puppetMotionProviderActive && isVisible &&
        (obj.puppetController != nullptr || !obj.puppetFile.empty());
    bool puppetMotionPoseReadyForFrame = false;
    if (puppetMotionCandidateForFrame) {
        ctx.puppetMotionCandidateObjectIds.insert(obj.id);
        if (puppetSkinning.has_value()) {
            const std::size_t requiredBoneFloats =
                static_cast<std::size_t>(std::max(puppetSkinning->boneCount, 0)) *
                16u;
            puppetMotionPoseReadyForFrame =
                puppetSkinning->boneCount > 0 &&
                puppetSkinning->hasVertices() &&
                puppetSkinning->boneMatrices.size() >= requiredBoneFloats &&
                puppetSkinning->previousBoneMatrices.size() >=
                    requiredBoneFloats;
        }
        if (puppetMotionPoseReadyForFrame) {
            ctx.puppetMotionPoseReadyObjectIds.insert(obj.id);
        } else {
            ctx.puppetMotionObservationComplete = false;
        }
    }

    static const bool kPuppetFinalSkinning = envFlag("SCENE_PUPPET_FINAL_SKINNING", true);
    const bool hasCachedPuppetMesh = puppetSkinning.has_value() &&
        puppetSkinning->cachedVertices != nullptr &&
        !puppetSkinning->cachedVertices->empty();
    // A parsed MDLV is already the final display mesh. Route selection follows
    // the authored pass graph, not attachment/compose-layer accidents:
    //
    //   no effects  -> source material, skinned directly into the scene
    //   effects     -> material/effects in texture space, one final skinned draw
    //
    // Arona and lost_in_view exercise the two halves of this same contract.
    // Keeping the decision structural prevents every new puppet wallpaper from
    // needing another object-id, attachment, or compose-owner exception.
    const bool ordinaryPuppetMaterial =
        obj.colorBlendMode == 0 &&
        obj.materialPasses.size() == 1 &&
        !obj.materialPasses.front().target.has_value();
    const bool directSceneFactsEligible =
        compositeToScene &&
        !ctx.activeComposeLayer.has_value() &&
        evalEffectDrawPassCount == 0 &&
        evalNode != nullptr &&
        evalNode->strategy.directToSceneEligible;
    const PuppetRouteDecision puppetRoute = buildPuppetRouteDecision(PuppetRouteFacts{
        .hasParsedMesh = hasCachedPuppetMesh,
        .hasOrdinaryMaterial = ordinaryPuppetMaterial,
        .hasEffects = evalEffectDrawPassCount > 0,
        .insideComposePass = ctx.activeComposeLayer.has_value(),
        .directSceneEligible = directSceneFactsEligible,
    });
    const bool directScenePuppetCandidate = puppetRoute.drawsDirectlyToScene();
    const bool textureSpaceEffectPuppetFinalCandidate =
        puppetRoute.runsTextureSpaceEffects();
    const bool puppetCompositeSkinCandidate =
        puppetRoute.route == PuppetRenderRoute::FinalCompositeSkin &&
        ctx.activeComposeLayer.has_value();
    const bool usePuppetFinalSkinning =
        kPuppetFinalSkinning &&
        puppetSkinning.has_value() &&
        m_we != nullptr &&
        puppetRoute.usesFinalSkinning();
    if (puppetSkinTraceObjectId() >= 0 && obj.id == puppetSkinTraceObjectId()) {
        sLog.out("[PuppetSkinTrace] frame=", ctx.frameIndex,
                 " obj=", obj.id,
                 " route=decision final=", usePuppetFinalSkinning ? 1 : 0,
                 " policy=", puppetRenderRouteName(puppetRoute.route),
                 " compositeCandidate=", puppetCompositeSkinCandidate ? 1 : 0,
                 " directSceneCandidate=", directScenePuppetCandidate ? 1 : 0,
                 " textureEffectCandidate=", textureSpaceEffectPuppetFinalCandidate ? 1 : 0,
                 " croppedAutosize=", useCroppedAutosizeLocalRT ? 1 : 0,
                 " effectDrawPasses=", evalEffectDrawPassCount,
                 " materialPasses=", (int)obj.materialPasses.size(),
                 " cachedMesh=", hasCachedPuppetMesh ? 1 : 0);
    }
    if (usePuppetFinalSkinning) {
        // Puppet effects in WE are authored in texture/local space before the
        // final skinned material draw (observed in m3: material -> effect ->
        // skinned owner composite).  Deferring the last effect to the scene
        // swaps that order and also prevents the final skinning pass.
        deferredFinalSceneEffectIndex.reset();
    }

    const auto* puppetMeshForRender =
        obj.puppetController != nullptr
            ? &obj.puppetController->getPuppetMesh()
            : nullptr;
    const PuppetRenderPlan puppetRenderPlan =
        puppetMeshForRender != nullptr
            ? buildPuppetRenderPlan(*puppetMeshForRender)
            : PuppetRenderPlan{};
    const bool puppetHasClipPasses =
        puppetSkinning.has_value() &&
        puppetRenderPlan.valid &&
        !puppetRenderPlan.clipPasses.empty();
    const PuppetEffectRuntimePlan* puppetEffectRuntimePlan =
        obj.puppetEffectRuntimePlan.get();
    const PuppetSparseEffectPlan* puppetSparseEffectPlan =
        obj.puppetSparseEffectPlan.get();
    bool partitionFinalPuppetDraw =
        envFlag("SCENE_PUPPET_UV_ISLAND_PARTITION_PROOF", false) &&
        puppetSkinning.has_value() &&
        puppetEffectRuntimePlan != nullptr &&
        puppetEffectRuntimePlan->topology.valid &&
        !puppetEffectRuntimePlan->topology.orderedRuns.empty() &&
        !puppetHasClipPasses;
    const bool puppetClipDirectSceneCandidate =
        puppetHasClipPasses &&
        compositeToScene &&
        isVisible &&
        !puppetCompositeSkinCandidate &&
        !ctx.activeComposeLayer.has_value() &&
        evalNode != nullptr &&
        evalNode->strategy.directToSceneEligible &&
        m_we != nullptr &&
        full != nil;

    // A clipped MDLV is already a scene draw graph. Flattening it into the
    // legacy skinned albedo RT destroys the source -> mask -> target split;
    // Amiya's cropped right eye then never emits the EID793-equivalent pass.
    // Keep it on the direct scene executor below, matching the capture.
    if (!puppetClipDirectSceneCandidate && !directScenePuppetCandidate) {
        renderPuppetAlbedoRouteCtx(ctx, obj, cur, pstate, usePuppetFinalSkinning,
                                   objSize, puppetAlbedoPad, baseTextureName);
    }

    spImageStage.reset();
    spImageStage.emplace(signpostProfile, "image.direct_scene");

    // === Direct-to-scene optimization ===
    // For simple objects (single material pass, no effect passes, no colorBlend),
    // render the material shader directly into the scene framebuffer.
    // This avoids creating per-object ping-pong RTs and the intermediate
    // materialEnc encoder, significantly reducing Metal API overhead.
    // Phase 3a: autosize objects with 0 effects are also eligible — the
    // visible content subrect is derived from the padded clipQuad.
    {
        // Puppet objects that rendered an albedo RT must not take the d2s
        // path: the d2s texture-setup loop resolves pass.textures, which
        // overwrites slot-0 with the original static texture, discarding
        // the albedo RT's deformed content.
        // Composite-skin candidates must not take it either: d2s draws with
        // the scene projection, which lands wrong inside an owner-pass RT
        // (486 eyelids painted ~owner-rect.topLeft.y too low), and it would
        // bypass the final skinned composite entirely.
        // The same scene-projection mismatch hits NON-puppet children of a
        // passthrough compose owner while its owner pass is active (486:
        // 右眼白 224 / 眼球 576/87 carry no puppet controller, took d2s, and
        // drifted ~20px against the skinned face/lids — white crescents at
        // the eye corners). Exclude every child while a compose execution is
        // active so it uses the evaluator's compose-local anchor basis. This
        // is an execution fact, not a Puppet feature flag.
        // The reusable scene encoder currently has only the color attachment.
        // Every Puppet therefore takes the final-skin path whenever shader
        // motion is requested, so color, motion and coverage are emitted from
        // the same geometry. Clipped MDLVs use the same clip-graph executor in
        // both this color-only route and the final color+motion route.
        const bool directPuppetNeedsGeometryMotion =
            puppetSkinning.has_value() &&
            ctx.shaderMotionOutputEnabled;
        const bool directToSceneEligible =
            compositeToScene &&
            isVisible &&
            !puppetAlbedoRendered &&
            !puppetCompositeSkinCandidate &&
            !ctx.activeComposeLayer.has_value() &&
            evalNode != nullptr &&
            evalNode->strategy.directToSceneEligible &&
            !directPuppetNeedsGeometryMotion &&
            m_we != nullptr &&
            full != nil;

        if (!directToSceneEligible && envFlag("SCENE_D2S_DIAG", false)) {
            static int s_d2sDiagTotalLogged = 0;
            if (s_d2sDiagTotalLogged < 50) {
                frameStats.diagLogged++;
                s_d2sDiagTotalLogged++;
                std::string effectNames;
                for (const auto& ep : obj.effectPasses) {
                    if (ep.type == PassType::Swap) continue;
                    if (!effectNames.empty()) effectNames += ",";
                    effectNames += ep.shaderName.empty() ? "(unnamed)" : ep.shaderName;
                }
                sLog.out("[D2S-DIAG] obj=", obj.id,
                         " matPasses=", (int)obj.materialPasses.size(),
                         " effectPasses=", evalEffectDrawPassCount,
                         " deferredEffect=", deferredFinalSceneEffectIndex.has_value() ? 1 : 0,
                         " colorBlend=", obj.colorBlendMode,
                         " autosize=", restoreAutosizeCanvas ? 1 : 0,
                         " fullscreen=", wantsFullscreenComposition ? 1 : 0,
                         " hasTarget=", obj.materialPasses.empty() ? -1 : (obj.materialPasses[0].target.has_value() ? 1 : 0),
                         " full=", full != nil ? 1 : 0,
                         " effects=[", effectNames, "]");
            }
        }

        if (directToSceneEligible) {
            const ImageDirectSceneInputs directSceneInputs{
                .clipQuadVertices = clipQuadVertices,
                .fullCompositeScissor = fullCompositeScissor,
                .restoreAutosizeCanvas = restoreAutosizeCanvas,
                .logicalSize = logicalSize,
                .visibleOffsetInLogical = visibleOffsetInLogical,
                .croppedSize = croppedSize,
                .baseTextureUvMax = baseTextureUvMax,
                .deferComposeSceneComposites = deferComposeSceneComposites,
                .objectAlpha = objectAlpha,
                .objectColor4 = objectColor4,
                .useBaseTexturePlacement = useBaseTexturePlacement,
                .puppetHasClipPasses = puppetHasClipPasses,
                .puppetMesh = puppetMeshForRender,
                .puppetRenderPlan = &puppetRenderPlan,
                .puppetModel = puppetModel,
                .puppetMvp = puppetMvp,
                .objectPositionScale = objPosScale,
                .objectPositionOffset = objPosOffset,
                .hasCachedPuppetMesh = hasCachedPuppetMesh,
                .dumpObjectRt = dumpObjectRt,
                .dumpObjectRtIndex = &dumpObjectRtIndex,
                .mediaDebugEnabled = kMediaDebug,
                .objectMotionGeometryIndex = objectMotionGeometryIndex,
                .baseTextureName = baseTextureName,
            };
            if (renderImageDirectToSceneCtx(
                    ctx, obj, cur, pstate, directSceneInputs)) {
                return;
            }
        }
    }

    spImageStage.reset();
    spImageStage.emplace(signpostProfile, "image.skip_gate");

    // Phase 3b: for non-autosize objects with an identity material pass
    // (genericimage2) and ONLY a single deferred effect, skip materialEnc
    // entirely.  The deferred effect in the scene composite will read
    // baseTexture directly (current remains unchanged).  We also avoid
    // ending the current sceneEnc so that consecutive such objects share
    // it via ensureSceneEncoder(full).
    // Phase 4: extended to simple autosize objects.  Keep restored
    // autosize/cropOffset images with a deferred final effect on the normal
    // ping-pong path: Windows allocates object-local effect targets for this
    // case (IDA sub_1401ABB20), and scene-deferring the effect changes the
    // copy-space basis for masked displacement.
    // Puppet objects that rendered an albedo RT must skip the material
    // pass: the material pass resolves slot-0 from pass.textures, which
    // would overwrite the albedo RT with the original static texture,
    // losing the puppet deformation.
    const bool hasDeferredAutosizeEffect =
        usesSubrectCanvas && deferredFinalSceneEffectIndex.has_value();
    static const bool kSceneAutosizeDeferredSkip =
        envFlag("SCENE_AUTOSIZE_DEFERRED_SKIP", false);
    static const bool kSceneAutosizeDeferredSkipAllowPadded =
        envFlag("SCENE_AUTOSIZE_DEFERRED_SKIP_PADDED", false);
    static const bool kSceneAutosizeDeferredSkipTrace =
        envFlag("SCENE_AUTOSIZE_DEFERRED_SKIP_TRACE", false);
    const bool sceneAllowsAutosizeDeferredSkip =
        !ctx.activeComposeLayer.has_value() &&
        kSceneAutosizeDeferredSkip;
    const bool composeAllowsAutosizeDeferredSkip =
        ctx.activeComposeLayer.has_value() &&
        envFlag("SCENE_COMPOSELAYER_FBO_SKIP_AUTOSIZE_DEFERRED", false);
    const bool composeAllowsAutosizeNonPotSkip =
        ctx.activeComposeLayer.has_value() &&
        envFlag("SCENE_COMPOSELAYER_FBO_SKIP_AUTOSIZE_NPOT", false);
    const bool allowAutosizeDeferredSkip =
        sceneAllowsAutosizeDeferredSkip ||
        composeAllowsAutosizeDeferredSkip;
    bool autosizeDeferredSkipShapeEligible = false;
    int autosizeDeferredNonDeferredDrawPasses = 0;
    if (allowAutosizeDeferredSkip &&
        restoreAutosizeCanvas &&
        !obj.textLayer &&
        deferredFinalSceneEffectIndex.has_value() &&
        obj.materialPasses.size() == 1 &&
        obj.colorBlendMode == 0 &&
        !obj.materialPasses[0].target.has_value() &&
        (obj.materialPasses[0].shaderName.empty() ||
         obj.materialPasses[0].shaderName.rfind("genericimage", 0) == 0)) {
        for (size_t i = 0; i < obj.effectPasses.size(); ++i) {
            if (!scenePassEffectVisible(obj.effectPasses[i])) continue;
            if (obj.effectPasses[i].type == PassType::Swap) continue;
            if (static_cast<int>(i) == *deferredFinalSceneEffectIndex) continue;
            autosizeDeferredNonDeferredDrawPasses++;
        }
        autosizeDeferredSkipShapeEligible =
            (autosizeDeferredNonDeferredDrawPasses == 0);
    }
    const bool baseTextureHasPaddedUv =
        m_textures.nonPowerOfTwo(baseTextureName).value_or(false);
    const bool autosizeDeferredSkipPaddedAllowed =
        (sceneAllowsAutosizeDeferredSkip && kSceneAutosizeDeferredSkipAllowPadded) ||
        (composeAllowsAutosizeDeferredSkip && composeAllowsAutosizeNonPotSkip);
    const bool autosizeDeferredSkipEligible =
        autosizeDeferredSkipShapeEligible &&
        (!baseTextureHasPaddedUv || autosizeDeferredSkipPaddedAllowed);
    if (kSceneAutosizeDeferredSkipTrace && autosizeDeferredSkipShapeEligible) {
        static std::unordered_set<int> s_loggedAutosizeDeferredSkip;
        if (s_loggedAutosizeDeferredSkip.insert(obj.id).second) {
            sLog.out("[AutosizeDeferredSkip] id=", obj.id,
                     " name=", obj.name,
                     " active=", autosizeDeferredSkipEligible ? 1 : 0,
                     " paddedUv=", baseTextureHasPaddedUv ? 1 : 0,
                     " allowPadded=", autosizeDeferredSkipPaddedAllowed ? 1 : 0,
                     " nonDeferred=", autosizeDeferredNonDeferredDrawPasses,
                     " base=", baseTextureName);
        }
    }
    static const bool kSimpleTextureSceneCompositeSkip =
        envFlag("SCENE_SIMPLE_TEXTURE_SKIP_MATERIAL_EFFECTS", true);
    const bool simpleTextureSceneComposite =
        kSimpleTextureSceneCompositeSkip &&
        isVisible &&
        obj.colorBlendMode == 0 &&
        obj.materialPasses.empty() &&
        evalEffectDrawPassCount == 0 &&
        current != nil &&
        m_we != nullptr &&
        full != nil;
    const bool evalSkipMaterialAndEffectsStillValid =
        evalNode != nullptr &&
        evalNode->strategy.skipMaterialAndEffects &&
        deferredFinalSceneEffectIndex.has_value();
    const bool skipMaterialAndEffects =
        simpleTextureSceneComposite ||
        puppetAlbedoRendered ||
        (isVisible &&
         evalNode != nullptr &&
         (evalSkipMaterialAndEffectsStillValid ||
          autosizeDeferredSkipEligible) &&
         m_we != nullptr &&
         full != nil &&
         (!hasDeferredAutosizeEffect || autosizeDeferredSkipEligible) &&
         !(restoreAutosizeCanvas &&
           !autosizeDeferredSkipPaddedAllowed &&
           baseTextureHasPaddedUv));
    if (layerCompositeSourceTrace) {
        sLog.out("[LayerCompositeSource] plan obj=", obj.id,
                 " skipMaterialAndEffects=", skipMaterialAndEffects ? 1 : 0,
                 " simpleTextureSceneComposite=", simpleTextureSceneComposite ? 1 : 0,
                 " puppetAlbedoRendered=", puppetAlbedoRendered ? 1 : 0,
                 " evalSkipStillValid=", evalSkipMaterialAndEffectsStillValid ? 1 : 0,
                 " autosizeDeferredSkip=", autosizeDeferredSkipEligible ? 1 : 0,
                 " current=", current ? 1 : 0);
    }

    // Keep the shared scene encoder open until this object actually creates a
    // local material/effect encoder.  Static material-cache hits with no local
    // effects can then composite directly through the existing scene encoder
    // instead of paying a close/reopen pair. Every local encoder creation below
    // retains an explicit on-demand boundary.
    static const bool kOnDemandObjectLocalEncoder =
        envFlag("SCENE_ON_DEMAND_OBJECT_LOCAL_ENCODER", true);
    if (!kOnDemandObjectLocalEncoder && !skipMaterialAndEffects) {
        endSceneEncoder(EncoderBreakReason::ObjectLocalPasses);
    }
    frameStats.totalObjects++;

    // Reclaim provably-unused main ping-pong RTs. Default ON after same-build
    // byte-identical A/B across core, media, and puppet-heavy scenes; set
    // SCENE_SKIP_UNUSED_PING=0 to retain the old eager-allocation path.
    // matPasses==0 object whose single visible effect IS the deferred-final scene
    // effect never writes its per-object ping pair: the material section is empty and
    // the effect loop skips the deferred pass. Excludes text layers (deferred index
    // can be reset later on the visible_area path, after this point) and puppets
    // (their reset already applied above). long_island id=330 light shafts is the
    // canonical case — a 4K (3840x2160) ping pair allocated and never touched.
    static const bool kSkipUnusedPing = envFlag("SCENE_SKIP_UNUSED_PING", true);
    const bool pingProvablyUnused =
        obj.materialPasses.empty() &&
        !obj.textLayer &&
        deferredFinalSceneEffectIndex.has_value() &&
        evalEffectDrawPassCount == 1;
    const bool skipUnusedPing = kSkipUnusedPing && pingProvablyUnused;

    // Ping-pong RT footprint probe (read-only; SCENE_PINGPONG_PROBE=1 to print).
    // directToScene objects already returned above, so anything reaching here is
    // fully optimized (skipMaterialAndEffects), provably-unused (skipUnusedPing), or
    // pays the per-object main ping-pong RT cost.
    if (skipMaterialAndEffects) {
        frameStats.pingSkipMatEffObjects++;
    } else if (skipUnusedPing) {
        frameStats.pingSkippedUnused++;
        frameStats.pingSkippedUnusedPixels += (long long)scaledW * (long long)scaledH * 2;
    } else {
        frameStats.pingPayObjects++;
        frameStats.pingPayPixels += (long long)scaledW * (long long)scaledH * 2;
        if (evalEffectDrawPassCount <= 0) frameStats.pingPayZeroEffect++;
        else if (evalEffectDrawPassCount == 1) frameStats.pingPaySingleEffect++;
        else frameStats.pingPayMultiEffect++;

        // SCENE_PINGPONG_DIAG=1: explain (once per object) WHY a single-effect ping-payer
        // wasn't caught by skipMaterialAndEffects — reveals if it is a safe reroute candidate.
        static const bool kPingDiag = envFlag("SCENE_PINGPONG_DIAG", false);
        if (kPingDiag && evalEffectDrawPassCount == 1) {
            static std::unordered_set<int> s_loggedPingDiag;
            if (s_loggedPingDiag.insert(obj.id).second) {
                const std::string matShader = obj.materialPasses.empty() ? "<none>" : obj.materialPasses[0].shaderName;
                const bool matTarget = !obj.materialPasses.empty() && obj.materialPasses[0].target.has_value();
                std::string effShader = "<?>";
                for (const auto& ep : obj.effectPasses) {
                    if (scenePassEffectVisible(ep) && ep.type != PassType::Swap) { effShader = ep.shaderName; break; }
                }
                const bool cropAutosize = obj.autosize &&
                    (std::abs(obj.cropOffset.x) > 0.001f || std::abs(obj.cropOffset.y) > 0.001f);
                sLog.out("[PINGPONG-DIAG] id=", obj.id, " name=", obj.name,
                         " RT=", scaledW, "x", scaledH,
                         " mat=", matShader.empty() ? "<empty>" : matShader,
                         " matPasses=", (int)obj.materialPasses.size(),
                         " matTarget=", matTarget ? 1 : 0,
                         " colorBlendMode=", obj.colorBlendMode,
                         " deferredFinal=", deferredFinalSceneEffectIndex.has_value() ? 1 : 0,
                         " evalSkipMatEff=", (evalNode ? (evalNode->strategy.skipMaterialAndEffects ? 1 : 0) : -1),
                         " cropAutosize=", cropAutosize ? 1 : 0,
                         " textLayer=", obj.textLayer ? 1 : 0,
                         " eff=", effShader);
            }
        }
    }

    if (!skipMaterialAndEffects && !skipUnusedPing) {
        if (lazyMainPingSides) {
            ensureMainPingSide(MainPingSide::A);
        } else {
            ensureMainPingPair();
        }
    }
    if (!skipMaterialAndEffects &&
        kTextEffectLocalRT &&
        obj.textLayer &&
        !obj.effectPasses.empty() &&
        current != nil &&
        textTextureW > 0 &&
        textTextureH > 0 &&
        objW > 0 &&
        objH > 0 &&
        m_we != nullptr &&
        (full != nil || fullPrimary != nil)) {
        if (!pendingColorBlendBatch.empty()) {
            flushPendingColorBlendBatch();
        }

        id<MTLTexture> textSceneAttachment = full ? full : fullPrimary;
        const std::string textSceneAttachmentName = full
            ? fullRtName
            : std::string("_rt_FullFrameBuffer");
        id<MTLTexture> textSceneSource = sampleableSceneTextureCtx(
            ctx, textSceneAttachment, textSceneAttachmentName);
        const std::string textBaseName = "_rt_textEffectBase_" + std::to_string(obj.id);
        scene.rts.create(textBaseName);
        m_rts.configureExtent(
            textBaseName,
            RenderTargetExtent{
                .physical = {scaledW, scaledH},
                .logical = {objW, objH},
                .domain = (scaledW < objW || scaledH < objH)
                    ? RenderResolutionDomain::ObjectInternal
                    : RenderResolutionDomain::AuthoredExact,
                .uniformSemantic = ResolutionUniformSemantic::AuthoredLogical,
                .resolutionEpoch = ctx.resolution.epoch,
            });
        id<MTLTexture> textBase = m_rts.getTexture(textBaseName);
        if (textBase != nil && textSceneSource != nil) {
            ScenePass textPass;
            textPass.shaderName = "genericimage2";
            textPass.type = PassType::Material;
            textPass.blending = WallpaperEngine::Data::Model::BlendingMode_Translucent;

            std::array<id<MTLTexture>, 16> textSlots = {
                current, nil, nil, nil, nil, nil, nil, nil,
                nil, nil, nil, nil, nil, nil, nil, nil
            };
            std::array<std::string, 16> textNames = {
                baseTextureName, "", "", "", "", "", "", "",
                "", "", "", "", "", "", "", ""
            };
            const auto textSamplers = buildSamplerSlots(textNames);
            std::map<std::string, int> textCombos;
            applyUnbakedObjectColorCombo(false, textPass, textCombos);
            const float dstW = std::max(1.0f, (float)objW);
            const float dstH = std::max(1.0f, (float)objH);
            const float srcW = std::max(1.0f, (float)textTextureW);
            const float srcH = std::max(1.0f, (float)textTextureH);
            const float insetX = std::max(0.0f, (dstW - srcW) * 0.5f);
            const float insetY = std::max(0.0f, (dstH - srcH) * 0.5f);
            const float x0 = -1.0f + (2.0f * insetX / dstW);
            const float x1 = -1.0f + (2.0f * (insetX + srcW) / dstW);
            const float y0 = 1.0f - (2.0f * insetY / dstH);
            const float y1 = 1.0f - (2.0f * (insetY + srcH) / dstH);
            const std::array<WEQuadVertex, 6> textVerts = {
                makeWEQuadVertex(glm::vec3(x0, y0, 0.0f), 0.0f, 0.0f),
                makeWEQuadVertex(glm::vec3(x0, y1, 0.0f), 0.0f, 1.0f),
                makeWEQuadVertex(glm::vec3(x1, y0, 0.0f), 1.0f, 0.0f),
                makeWEQuadVertex(glm::vec3(x1, y0, 0.0f), 1.0f, 0.0f),
                makeWEQuadVertex(glm::vec3(x0, y1, 0.0f), 0.0f, 1.0f),
                makeWEQuadVertex(glm::vec3(x1, y1, 0.0f), 1.0f, 1.0f),
            };

            endSceneEncoder(EncoderBreakReason::ObjectLocalPasses);
            // WE primes text effect RTs with the scene RGB under the text box,
            // but alpha is cleared to zero before glyphs/effects write into it.
            // The glyph pass targets the same attachment and never samples it,
            // so it can continue inside the prime render pass without a
            // store/load boundary.  The switch keeps a same-binary rollback.
            id<MTLRenderCommandEncoder> textPrimeEncoder =
                primeComposeLayerFromSceneCtx(
                    ctx,
                    textSceneSource,
                    textBase,
                    glm::vec2(left, top),
                    glm::vec2(std::abs(scaledSceneSize.x),
                              std::abs(scaledSceneSize.y)),
                    std::nullopt,
                    true,
                    kTextEffectPrimeFuse);
            bool drewTextBase = false;
            if (textPrimeEncoder) {
                textPrimeEncoder.label = @"composeLayerPrime+textGlyph";
                EncoderBindings textBindings;
                textBindings.reset();
                drewTextBase = drawWEFullscreenIntoEncoder(
                    textPrimeEncoder, assets, scene, textPass, textBase,
                    textSlots, &textNames, textSamplers, textCombos,
                    std::optional<uint8_t>((uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent),
                    objectAlpha, objectColor4,
                    std::nullopt, std::nullopt, std::nullopt,
                    std::nullopt, std::nullopt, std::nullopt,
                    WEQuadSpace::Copy, textVerts, timeSeconds, &textBindings);
                [textPrimeEncoder endEncoding];
                ctx.encoderBoundaryStats.noteStandaloneClose(
                    StandaloneEncoderSource::Compose);
            } else {
                drewTextBase = drawWEFullscreen(
                    cmd, assets, scene, textPass, textBase,
                    textSlots, &textNames, textSamplers, textCombos,
                    std::optional<uint8_t>((uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent),
                    objectAlpha, objectColor4,
                    std::nullopt, std::nullopt, std::nullopt,
                    std::nullopt, std::nullopt, std::nullopt,
                    WEQuadSpace::Copy, textVerts,
                    true, false, timeSeconds,
                    &ctx.encoderBoundaryStats, StandaloneEncoderSource::Text);
            }
            if (drewTextBase) {
                if (!textPrimeEncoder) {
                    frameStats.materialEncoders++;
                    frameStats.renderEncoders++;
                    ctx.encoderBoundaryStats.noteLegacyStandalone(
                        StandaloneEncoderSource::Text);
                }
                writtenRTs.insert((__bridge const void*)textBase);
                current = textBase;
                currentRtName = textBaseName;
                baseTexture = textBase;
                baseTextureName = textBaseName;
                textEffectLocalRTActive = true;
                dumpObjectRtTexture(textBase, "text_base");
                if (kTextEffectLocalRTTrace) {
                    sLog.out("[TextEffectLocalRT] base obj=", obj.id,
                             " name=", obj.name,
                             " size=", (int)textBase.width, "x", (int)textBase.height,
                             " glyph=", textTextureW, "x", textTextureH);
                }
            }
        }
    }
    if (textEffectLocalRTActive) {
        // Text effects are rendered into a local text-sized RT and then copied
        // back to the scene. Deferring blur/shine/test-style passes to the
        // scene target makes them sample a full-scene ping texture, but WE does
        // keep simple final clipping passes (observed: effects/visible_area)
        // as the scene composite.
        bool keepDeferredFinalForText = false;
        if (deferredFinalSceneEffectIndex.has_value() &&
            *deferredFinalSceneEffectIndex < obj.effectPasses.size()) {
            const ScenePass& deferredPass = obj.effectPasses[*deferredFinalSceneEffectIndex];
            keepDeferredFinalForText =
                deferredPass.type == PassType::Material &&
                deferredPass.shaderName == "effects/visible_area" &&
                !deferredPass.target.has_value() &&
                !deferredPass.source.has_value();
        }
        if (!keepDeferredFinalForText) {
            deferredFinalSceneEffectIndex.reset();
        }
    }

    spImageStage.reset();
    spImageStage.emplace(signpostProfile, "image.material_cache");

    // Shared state used by both material/effect and scene composite paths.
    id<MTLTexture> maskSource = current;
    std::unordered_set<std::string> generatedMasks;
    std::unordered_set<std::string> generatedAlignedMasks;
    auto& effectEnc = cur.effectEnc;  // effect-encoder cursor field-group
    auto& effectEncDst = cur.effectEncDst;
    auto& effectEncMotionDst = cur.effectEncMotionDst;
    auto& effectEncMotionCoverageDst = cur.effectEncMotionCoverageDst;
    auto& effectBindings = cur.effectBindings;
    auto endEffectEncoder = [&](EncoderBreakReason reason) {
        if (!effectEnc) return;
        [effectEnc endEncoding];
        ctx.encoderBoundaryStats.noteClose(TrackedEncoderKind::Effect, reason);
    };
    const bool localShaderMotionBaseEnabled =
        ctx.shaderMotionOutputEnabled &&
        ctx.temporalMotionTexture != nil &&
        envFlag("SCENE_SHADER_MOTION_LOCAL_RTS", true);
	    const bool localShaderMotionCopyEnabled =
	        envFlag("SCENE_SHADER_MOTION_COPY_LOCAL", true);
	    const bool temporalLocalMotionDisabled =
	        envFlag("SCENE_TEMPORAL_DISABLE_LOCAL_MOTION", false);
	    const bool temporalCoverageRtDisabled =
	        envFlag("SCENE_TEMPORAL_DISABLE_COVERAGE_RT", false);
	    const bool temporalReactiveDisabled =
	        envFlag("SCENE_TEMPORAL_DISABLE_REACTIVE", false);
	    const bool deferComposeMotionCopies =
	        envFlag("SCENE_SHADER_MOTION_DEFER_COMPOSE_COPIES", true);
	    const bool motionDumpActive = envFlag("SCENE_SHADER_MOTION_DUMP", false);
	    const bool motionCopyDebugActive =
	        (motionDumpActive &&
	         !envFlag("SCENE_SHADER_MOTION_DUMP_ALLOW_BATCH", false)) ||
	        envFlag("SCENE_SHADER_MOTION_COPY_FORCE", false) ||
	        envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_UV", false) ||
	        envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_SOURCE", false) ||
	        envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_SOURCE_READ", false) ||
	        envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_TEXSIZE", false) ||
	        envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_OCCUPANCY", false);
		    const bool deferComposeMotionClear =
		        envFlag("SCENE_SHADER_MOTION_DEFER_COMPOSE_CLEAR", true) &&
		        deferComposeMotionCopies &&
		        !motionCopyDebugActive;
            const bool deferTemporalMotionCopies =
                envFlag("SCENE_SHADER_MOTION_DEFER_TEMPORAL_COPIES", false);
	    // Compose color alpha is not reliable coverage for all WE blend paths:
	    // some compose RTs become fully opaque after child compositing. Keep this
	    // as an explicit experiment, while the default R8 compose coverage stays
	    // correctness-first.
	    const bool composeColorCoverageEnabled =
	        envFlag("SCENE_SHADER_MOTION_COMPOSE_COLOR_COVERAGE", false);
	    const bool composeCoverageRtForced =
	        envFlag("SCENE_SHADER_MOTION_COMPOSE_COVERAGE_RT", false);
	    const bool localShaderMotionEnabled =
	        localShaderMotionBaseEnabled &&
	        !temporalLocalMotionDisabled &&
	        !ctx.activeComposeLayer.has_value();
	    const bool composeLocalShaderMotionEnabled =
	        localShaderMotionBaseEnabled &&
	        !temporalLocalMotionDisabled &&
	        ctx.activeComposeLayer.has_value();
    const bool localShaderMotionRtEnabled =
        localShaderMotionEnabled || composeLocalShaderMotionEnabled;
    auto& currentMotion = cur.currentMotion;  // motion cursor field-group
    currentMotion = puppetAlbedoMotionRT;
    auto& currentMotionCoverage = cur.currentMotionCoverage;
    currentMotionCoverage = currentMotion ? current : nil;
    auto& currentMotionPrefersReactiveMask = cur.currentMotionPrefersReactiveMask;
    currentMotionPrefersReactiveMask = false;
    auto localMotionTextureForColorTarget =
        [&](const std::string& colorRtName, id<MTLTexture> colorTarget) -> id<MTLTexture> {
            return localMotionTextureForColorTargetCtx(ctx, obj, localShaderMotionRtEnabled,
                                                       composeLocalShaderMotionEnabled, colorRtName, colorTarget);
        };
    auto localMotionCoverageTextureForColorTarget =
        [&](const std::string& colorRtName, id<MTLTexture> colorTarget) -> id<MTLTexture> {
            return localMotionCoverageTextureForColorTargetCtx(ctx, obj, localShaderMotionRtEnabled,
                                                               composeLocalShaderMotionEnabled,
                                                               temporalCoverageRtDisabled, colorRtName, colorTarget);
        };
    auto preflightMotionPipeline =
        [&](const std::string& shaderName,
            const std::map<std::string, int>& preflightCombos,
            id<MTLTexture> colorTarget,
            uint8_t blendMode,
            std::optional<MTLColorWriteMask> writeMask,
            int8_t framebufferFetchTexSlot,
	            uint8_t sampleCount,
	            bool requestCoverage,
	            const char* stage,
	            bool requireCoverage = false) -> const Metal::WEPipeline* {
	            return preflightMotionPipelineCtx(ctx, localShaderMotionRtEnabled, temporalCoverageRtDisabled,
	                                              shaderName, preflightCombos, colorTarget, blendMode, writeMask,
	                                              framebufferFetchTexSlot, sampleCount, requestCoverage,
	                                              stage, requireCoverage);
        };
	    auto clearLocalMotionTexture = [&](id<MTLTexture> motionTexture) {
	        if (!motionTexture || motionTexture.pixelFormat != MTLPixelFormatRG16Float) return;
	        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = motionTexture;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
        endSceneEncoder(EncoderBreakReason::MotionBoundary);
        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
        if (!enc) return;
        enc.label = @"shaderMotionLocalClear";
        frameStats.renderEncoders++;
        frameStats.otherEncoders++;
        ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Motion);
        ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Motion);
        [enc endEncoding];
        ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Motion);
    };

    auto clearLocalMotionCoverageTexture = [&](id<MTLTexture> coverageTexture) {
        if (!coverageTexture || coverageTexture.pixelFormat != MTLPixelFormatR8Unorm) return;
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = coverageTexture;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
        endSceneEncoder(EncoderBreakReason::MotionBoundary);
        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
        if (!enc) return;
        enc.label = @"shaderMotionCoverageClear";
        frameStats.renderEncoders++;
	        frameStats.otherEncoders++;
	        ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Motion);
	        ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Motion);
	        [enc endEncoding];
	        ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Motion);
	    };
	    auto coverageModeForTexture = [](id<MTLTexture> coverageTexture) -> float {
	        if (!coverageTexture) return 0.0f;
	        return coverageTexture.pixelFormat == MTLPixelFormatR8Unorm ? 2.0f : 1.0f;
	    };
	    auto coverageSourceModeForTexture = [&](id<MTLTexture> coverageTexture) -> float {
	        if (!coverageTexture) return 0.0f;
	        if (coverageTexture.pixelFormat == MTLPixelFormatRG16Float) return 3.0f;
	        return coverageModeForTexture(coverageTexture);
	    };
	    auto sameTextureSubrectVertices =
	        [](MTLScissorRect rect, id<MTLTexture> target) -> std::array<WEQuadVertex, 6> {
	            const float safeW = std::max(1.0f, (float)(target ? target.width : 1));
	            const float safeH = std::max(1.0f, (float)(target ? target.height : 1));
	            const float x0 = (float)rect.x;
	            const float y0 = (float)rect.y;
	            const float x1 = (float)(rect.x + rect.width);
	            const float y1 = (float)(rect.y + rect.height);
	            const float left = -1.0f + (2.0f * x0 / safeW);
	            const float right = -1.0f + (2.0f * x1 / safeW);
	            const float top = 1.0f - (2.0f * y0 / safeH);
	            const float bottom = 1.0f - (2.0f * y1 / safeH);
	            const float u0 = x0 / safeW;
	            const float v0 = y0 / safeH;
	            const float u1 = x1 / safeW;
	            const float v1 = y1 / safeH;
	            return {
	                makeWEQuadVertex(glm::vec3(left, top, 0.0f), u0, v0),
	                makeWEQuadVertex(glm::vec3(left, bottom, 0.0f), u0, v1),
	                makeWEQuadVertex(glm::vec3(right, top, 0.0f), u1, v0),
	                makeWEQuadVertex(glm::vec3(right, top, 0.0f), u1, v0),
	                makeWEQuadVertex(glm::vec3(left, bottom, 0.0f), u0, v1),
	                makeWEQuadVertex(glm::vec3(right, bottom, 0.0f), u1, v1),
	            };
	        };
	    auto sourceToTargetSubrectVertices =
	        [](MTLScissorRect sourceRect,
	           id<MTLTexture> source,
	           MTLScissorRect targetRect,
	           id<MTLTexture> target) -> std::array<WEQuadVertex, 6> {
	            const float safeSourceW = std::max(1.0f, (float)(source ? source.width : 1));
	            const float safeSourceH = std::max(1.0f, (float)(source ? source.height : 1));
	            const float safeTargetW = std::max(1.0f, (float)(target ? target.width : 1));
	            const float safeTargetH = std::max(1.0f, (float)(target ? target.height : 1));
	            const float sx0 = (float)sourceRect.x;
	            const float sy0 = (float)sourceRect.y;
	            const float sx1 = (float)(sourceRect.x + sourceRect.width);
	            const float sy1 = (float)(sourceRect.y + sourceRect.height);
	            const float tx0 = (float)targetRect.x;
	            const float ty0 = (float)targetRect.y;
	            const float tx1 = (float)(targetRect.x + targetRect.width);
	            const float ty1 = (float)(targetRect.y + targetRect.height);
	            const float left = -1.0f + (2.0f * tx0 / safeTargetW);
	            const float right = -1.0f + (2.0f * tx1 / safeTargetW);
	            const float top = 1.0f - (2.0f * ty0 / safeTargetH);
	            const float bottom = 1.0f - (2.0f * ty1 / safeTargetH);
	            const float u0 = sx0 / safeSourceW;
	            const float v0 = sy0 / safeSourceH;
	            const float u1 = sx1 / safeSourceW;
	            const float v1 = sy1 / safeSourceH;
	            return {
	                makeWEQuadVertex(glm::vec3(left, top, 0.0f), u0, v0),
	                makeWEQuadVertex(glm::vec3(left, bottom, 0.0f), u0, v1),
	                makeWEQuadVertex(glm::vec3(right, top, 0.0f), u1, v0),
	                makeWEQuadVertex(glm::vec3(right, top, 0.0f), u1, v0),
	                makeWEQuadVertex(glm::vec3(left, bottom, 0.0f), u0, v1),
	                makeWEQuadVertex(glm::vec3(right, bottom, 0.0f), u1, v1),
	            };
	        };
		    auto encodeLocalMotionCoverageComposite =
		        [&](id<MTLTexture> coverageSource,
		            id<MTLTexture> coverageTarget,
	            std::optional<MTLScissorRect> coverageScissor,
	            const char* dumpName) -> bool {
		            if (!localShaderMotionRtEnabled || !coverageSource || !coverageTarget) return false;
		            if (coverageSource.sampleCount != 1 || coverageTarget.sampleCount != 1) return false;
		            if (coverageTarget.pixelFormat != MTLPixelFormatR8Unorm) return false;
	            if (coverageSource.width != coverageTarget.width ||
	                coverageSource.height != coverageTarget.height) {
	                return false;
	            }
	            id<MTLRenderPipelineState> coveragePso =
	                m_pso.pipeline(Metal::ShaderKind::MotionCoverage,
	                               0,
	                               Metal::BlendMode::Disabled,
	                               1);
	            if (!coveragePso) return false;

	            MTLRenderPassDescriptor* crp = [MTLRenderPassDescriptor renderPassDescriptor];
	            crp.colorAttachments[0].texture = coverageTarget;
	            crp.colorAttachments[0].loadAction = MTLLoadActionClear;
	            crp.colorAttachments[0].storeAction = MTLStoreActionStore;
	            crp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
	            endSceneEncoder(EncoderBreakReason::MotionBoundary);
		            id<MTLRenderCommandEncoder> cenc = [cmd renderCommandEncoderWithDescriptor:crp];
		            if (!cenc) return false;
		            cenc.label = @"shaderMotionCoverageComposite";
	            frameStats.shaderMotionCoverageComposites++;
	            frameStats.renderEncoders++;
	            frameStats.otherEncoders++;
	            ctx.encoderBoundaryStats.noteLegacyStandalone(
	                StandaloneEncoderSource::Motion);
	            ctx.encoderBoundaryStats.noteStandaloneOpen(
	                StandaloneEncoderSource::Motion);
	            const std::optional<MTLScissorRect> clampedCoverageScissor =
	                coverageScissor.has_value()
	                    ? clampScissorRect(*coverageScissor, coverageTarget.width, coverageTarget.height)
	                    : std::nullopt;
	            bindViewportAndScissor(cenc, coverageTarget, clampedCoverageScissor, nullptr);
	            [cenc setRenderPipelineState:coveragePso];
	            const auto coverageVertices = clampedCoverageScissor.has_value()
	                ? sameTextureSubrectVertices(*clampedCoverageScissor, coverageTarget)
	                : makeWEFullscreenVertices(WEQuadSpace::Copy,
	                                           vector_float2{1.0f, 1.0f},
	                                           vector_float2{0.0f, 0.0f});
	            const float coverageSourceMode =
	                coverageSourceModeForTexture(coverageSource);
	            const float motionCoverageThreshold =
	                (coverageSourceMode > 2.5f) ? 1.0e-5f : 1.0f;
	            [cenc setVertexBytes:coverageVertices.data()
	                          length:sizeof(WEQuadVertex) * coverageVertices.size()
	                         atIndex:0];
	            std::array<float, 4> coverageParams{{
	                motionCoverageThreshold,
	                1.0f,
	                coverageSourceMode,
	                0.0f,
	            }};
	            [cenc setFragmentBytes:coverageParams.data()
	                             length:sizeof(float) * coverageParams.size()
	                            atIndex:0];
	            [cenc setFragmentTexture:coverageSource atIndex:0];
	            [cenc setFragmentSamplerState:m_samplerClamp atIndex:0];
	            [cenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
	            [cenc endEncoding];
	            ctx.encoderBoundaryStats.noteStandaloneClose(
	                StandaloneEncoderSource::Motion);
	            if (envFlag("SCENE_SHADER_MOTION_TRACE", false) && dumpName) {
	                sLog.out("[WE-Motion] local_coverage_composite obj=", obj.id,
	                         " name=", obj.name,
	                         " stage=", dumpName,
	                         " size=", (int)coverageTarget.width, "x", (int)coverageTarget.height,
	                         " coverage_mode=", coverageParams[2],
	                         " scissor=",
	                         coverageScissor.has_value() ? (int)coverageScissor->x : 0, ",",
	                         coverageScissor.has_value() ? (int)coverageScissor->y : 0, " ",
	                         coverageScissor.has_value() ? (int)coverageScissor->width : (int)coverageTarget.width,
	                         "x",
	                         coverageScissor.has_value() ? (int)coverageScissor->height : (int)coverageTarget.height);
	            }
	            if (dumpName) {
	                scheduleCoverageDump(cmd, coverageTarget, std::string(dumpName) + "_coverage_target");
		            }
		            return true;
		        };
		    auto encodeLocalCoverageToTemporalReactive =
			        [&](id<MTLTexture> coverageSource,
			            const std::array<WEQuadVertex, 6>& reactiveVertices,
			            std::optional<MTLScissorRect> reactiveScissor,
			            const char* dumpName) -> bool {
			            id<MTLTexture> reactiveTarget = ctx.temporalReactiveMaskTexture;
			            if (temporalReactiveDisabled) return false;
			            if (!localShaderMotionRtEnabled || !coverageSource || !reactiveTarget) return false;
		            if (!envFlag("SCENE_METALFX_REACTIVE_MASK_FROM_EFFECT_COVERAGE", true)) return false;
		            if (coverageSource.sampleCount != 1 || reactiveTarget.sampleCount != 1) return false;
		            if (reactiveTarget.pixelFormat != MTLPixelFormatR8Unorm) return false;
		            id<MTLRenderPipelineState> coveragePso =
		                m_pso.pipeline(Metal::ShaderKind::MotionCoverage,
		                               0,
		                               Metal::BlendMode::Maximum,
		                               1);
		            if (!coveragePso) return false;

		            std::optional<MTLScissorRect> targetScissor =
		                scissorFromClipQuad(reactiveVertices, reactiveTarget);
		            if (!targetScissor.has_value()) {
		                targetScissor = reactiveScissor.has_value()
		                    ? clampScissorRect(*reactiveScissor, reactiveTarget.width, reactiveTarget.height)
		                    : std::nullopt;
		            }
		            if (!targetScissor.has_value() ||
		                targetScissor->width == 0 || targetScissor->height == 0) {
		                return false;
		            }

		            MTLRenderPassDescriptor* rrp = [MTLRenderPassDescriptor renderPassDescriptor];
		            rrp.colorAttachments[0].texture = reactiveTarget;
		            rrp.colorAttachments[0].loadAction = MTLLoadActionLoad;
		            rrp.colorAttachments[0].storeAction = MTLStoreActionStore;
		            endSceneEncoder(EncoderBreakReason::MotionBoundary);
			            id<MTLRenderCommandEncoder> renc = [cmd renderCommandEncoderWithDescriptor:rrp];
			            if (!renc) return false;
			            renc.label = @"shaderMotionReactiveComposite";
	            frameStats.shaderMotionReactiveComposites++;
	            frameStats.renderEncoders++;
	            frameStats.otherEncoders++;
	            ctx.encoderBoundaryStats.noteLegacyStandalone(
	                StandaloneEncoderSource::Motion);
	            ctx.encoderBoundaryStats.noteStandaloneOpen(
	                StandaloneEncoderSource::Motion);
		            bindViewportAndScissor(renc, reactiveTarget, targetScissor, nullptr);
		            [renc setRenderPipelineState:coveragePso];
		            [renc setVertexBytes:reactiveVertices.data()
		                          length:sizeof(WEQuadVertex) * reactiveVertices.size()
		                         atIndex:0];
		            const float coverageSourceMode =
		                coverageSourceModeForTexture(coverageSource);
		            const float motionCoverageThreshold =
		                (coverageSourceMode > 2.5f) ? 1.0e-5f : 1.0f;
		            std::array<float, 4> coverageParams{{
		                motionCoverageThreshold,
		                1.0f,
		                coverageSourceMode,
		                0.0f,
		            }};
		            [renc setFragmentBytes:coverageParams.data()
		                            length:sizeof(float) * coverageParams.size()
		                           atIndex:0];
		            [renc setFragmentTexture:coverageSource atIndex:0];
		            [renc setFragmentSamplerState:m_samplerClamp atIndex:0];
		            [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
	            [renc endEncoding];
	            ctx.encoderBoundaryStats.noteStandaloneClose(
	                StandaloneEncoderSource::Motion);
		            if (envFlag("SCENE_SHADER_MOTION_TRACE", false) && dumpName) {
		                sLog.out("[WE-Motion] local_reactive_composite obj=", obj.id,
		                         " name=", obj.name,
		                         " stage=", dumpName,
		                         " size=", (int)reactiveTarget.width, "x", (int)reactiveTarget.height,
		                         " coverage_mode=", coverageParams[2],
		                         " scissor=", targetScissor->x, ",", targetScissor->y,
		                         " ", targetScissor->width, "x", targetScissor->height);
		            }
		            if (dumpName) {
		                scheduleCoverageDump(cmd, reactiveTarget,
		                                     std::string(dumpName) + "_obj_" +
		                                         std::to_string(obj.id) + "_reactive_target");
		            }
		            return true;
		        };
		    auto composeMotionTextureForCurrentTarget = [&]() -> id<MTLTexture> {
	        if (!composeLocalShaderMotionEnabled || !ctx.activeComposeLayer.has_value()) return nil;
	        id<MTLTexture> targetBasis = full ? full : fullCompositeTarget;
        if (!targetBasis || targetBasis.sampleCount != 1) return nil;
        auto& composeLayer = *ctx.activeComposeLayer;
        const std::string motionName =
            "_rt_shaderMotion_compose_" +
            std::to_string(composeLayer.composeOwnerId);
        id<MTLTexture> motionTexture =
            ensureShaderMotionLocalTexture(m_device,
                                           m_shaderMotionLocalTextures,
                                           motionName,
                                           targetBasis.width,
                                           targetBasis.height);
        if (!motionTexture) return nil;
        if (composeLayer.motionTexture != motionTexture) {
            composeLayer.motionTexture = motionTexture;
            composeLayer.motionTextureCleared = false;
            composeLayer.hasMotionOutput = false;
        }
        if (!composeLayer.motionTextureCleared && !deferComposeMotionClear) {
            endSceneEncoder(EncoderBreakReason::MotionBoundary);
            clearLocalMotionTexture(motionTexture);
            composeLayer.motionTextureCleared = true;
        }
        return motionTexture;
    };

    auto composeMotionCoverageTextureForCurrentTarget = [&]() -> id<MTLTexture> {
        if (!composeLocalShaderMotionEnabled || !ctx.activeComposeLayer.has_value()) return nil;
        if (!ctx.full || ctx.full.width == 0 || ctx.full.height == 0) return nil;
        auto& composeLayer = *ctx.activeComposeLayer;
        const std::string coverageName =
            "_rt_shaderMotionCoverage_compose_" +
            std::to_string(composeLayer.composeOwnerId);
        id<MTLTexture> coverageTexture =
            ensureShaderMotionCoverageTexture(m_device,
                                              m_shaderMotionLocalTextures,
                                              coverageName,
                                              ctx.full.width,
                                              ctx.full.height);
        if (!coverageTexture) return nil;
        if (composeLayer.motionCoverageTexture != coverageTexture) {
            composeLayer.motionCoverageTexture = coverageTexture;
            composeLayer.motionCoverageTextureCleared = false;
            composeLayer.hasMotionCoverage = false;
        }
        if (!composeLayer.motionCoverageTextureCleared && !deferComposeMotionClear) {
            clearLocalMotionCoverageTexture(coverageTexture);
            composeLayer.motionCoverageTextureCleared = true;
        }
        return coverageTexture;
    };
	    auto notePuppetMotionEncoded = [&](bool reachedTemporalTarget) {
            if (puppetMotionCandidateForFrame &&
                puppetMotionPoseReadyForFrame &&
                reachedTemporalTarget) {
                ctx.puppetMotionEncodedObjectIds.insert(obj.id);
            }
        };
	    auto encodeLocalMotionToTemporal =
	        [&](id<MTLTexture> localMotion,
	            id<MTLTexture> localCoverage,
		            const std::array<WEQuadVertex, 6>& compositeVertices,
		            std::optional<MTLScissorRect> compositeScissor,
		            bool coveredZeroMotionIsValid = true,
		            bool emitReactiveMask = false,
		            bool sourceAlreadyInSceneTarget = false,
		            bool sourceIsConstantZero = false,
		            bool geometryOwnsExtent = false) -> bool {
            if (!localShaderMotionCopyEnabled) {
                if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
                    static bool s_loggedLocalMotionCopyDisabled = false;
                    if (!s_loggedLocalMotionCopyDisabled) {
                        s_loggedLocalMotionCopyDisabled = true;
                        sLog.out("[WE-Motion] local_motion_copy_disabled");
                    }
                }
                return false;
            }
            id<MTLTexture> motionTarget = localShaderMotionEnabled
                ? ctx.temporalMotionTexture
                : composeMotionTextureForCurrentTarget();
            const bool writingComposeMotion =
                ctx.activeComposeLayer.has_value() &&
                motionTarget != nil;
            if (!localShaderMotionBaseEnabled || !localMotion || !motionTarget) return false;
            if (localMotion.sampleCount != 1 || motionTarget.sampleCount != 1) return false;
            if (localMotion.pixelFormat != MTLPixelFormatRG16Float ||
                motionTarget.pixelFormat != MTLPixelFormatRG16Float) {
                return false;
            }
	            const bool useCoverageMask =
	                localCoverage != nil &&
	                localCoverage.sampleCount == 1 &&
	                (sourceIsConstantZero ||
	                 (localCoverage.width == localMotion.width &&
	                  localCoverage.height == localMotion.height));
	            const float coverageMode = useCoverageMask
	                ? coverageModeForTexture(localCoverage)
	                : 0.0f;
	            const bool useComposeCoverageTarget =
	                writingComposeMotion &&
	                useCoverageMask &&
	                (!composeColorCoverageEnabled || composeCoverageRtForced);
	            id<MTLTexture> composeCoverageTarget =
	                useComposeCoverageTarget
	                    ? composeMotionCoverageTextureForCurrentTarget()
	                    : nil;
	            const std::optional<MTLScissorRect> clampedCompositeScissor =
	                compositeScissor.has_value()
	                    ? clampScissorRect(*compositeScissor, motionTarget.width, motionTarget.height)
	                    : std::nullopt;
	            std::optional<MTLScissorRect> motionScissor;
	            if (geometryOwnsExtent) {
	                // Scene-sized skinned motion/coverage has already been
	                // rasterized from the real MDLV triangles.  The authored
	                // image quad is not a valid bound for that data.
	                motionScissor = clampedCompositeScissor.has_value()
	                    ? clampedCompositeScissor
	                    : clampScissorRect(
	                          MTLScissorRect{0, 0, motionTarget.width, motionTarget.height},
	                          motionTarget.width,
	                          motionTarget.height);
	            } else {
	                motionScissor = scissorFromClipQuad(compositeVertices, motionTarget);
	                if (motionScissor.has_value() && clampedCompositeScissor.has_value()) {
	                    motionScissor = intersectScissorRects(*motionScissor,
	                                                          *clampedCompositeScissor);
	                } else if (!motionScissor.has_value()) {
	                    motionScissor = clampedCompositeScissor;
	                }
	            }
		            if (!motionScissor.has_value() ||
		                motionScissor->width == 0 || motionScissor->height == 0) {
		                return false;
	            }
	            std::array<WEQuadVertex, 6> motionCopyVertices = compositeVertices;
	            std::optional<MTLScissorRect> sourceScissor;
	            if (sourceAlreadyInSceneTarget) {
	                if (geometryOwnsExtent) {
	                    // Map a viewport-only target scissor into the
	                    // scene-sized source.  Using the complete source for a
	                    // cropped target would squeeze the whole scene into the
	                    // crop instead of copying the corresponding subrect.
	                    const double sx =
	                        (double)localMotion.width /
	                        std::max(1.0, (double)motionTarget.width);
	                    const double sy =
	                        (double)localMotion.height /
	                        std::max(1.0, (double)motionTarget.height);
	                    const NSUInteger x0 = (NSUInteger)std::floor((double)motionScissor->x * sx);
	                    const NSUInteger y0 = (NSUInteger)std::floor((double)motionScissor->y * sy);
	                    const NSUInteger x1 = (NSUInteger)std::ceil(
	                        (double)(motionScissor->x + motionScissor->width) * sx);
	                    const NSUInteger y1 = (NSUInteger)std::ceil(
	                        (double)(motionScissor->y + motionScissor->height) * sy);
	                    sourceScissor = clampScissorRect(
	                        MTLScissorRect{x0, y0, x1 - x0, y1 - y0},
	                        localMotion.width,
	                        localMotion.height);
	                } else {
	                    sourceScissor = scissorFromClipQuad(compositeVertices, localMotion);
	                }
	                if (!sourceScissor.has_value() ||
	                    sourceScissor->width == 0 || sourceScissor->height == 0) {
	                    return false;
	                }
	                motionCopyVertices = sourceToTargetSubrectVertices(*sourceScissor,
	                                                                   localMotion,
	                                                                   *motionScissor,
	                                                                   motionTarget);
	            }
	            const bool noMotionCopyDiscard =
	                envFlag("SCENE_SHADER_MOTION_COPY_NO_DISCARD", false);
	            const bool forceCoveredZeroDiscard =
	                envFlag("SCENE_SHADER_MOTION_COPY_DISCARD_COVERED_ZERO", false);
	            const bool discardZeroMotion =
	                !noMotionCopyDiscard &&
	                (!useCoverageMask ||
	                 !coveredZeroMotionIsValid ||
	                 forceCoveredZeroDiscard);
	            if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
	                static std::unordered_set<std::string> s_loggedMotionComposite;
	                std::ostringstream key;
                key << obj.id << ":"
                    << (int)localMotion.width << "x" << (int)localMotion.height
                    << "->"
                    << (int)motionTarget.width << "x" << (int)motionTarget.height
                    << (writingComposeMotion ? ":compose" : ":temporal");
                if (s_loggedMotionComposite.insert(key.str()).second) {
                    sLog.out("[WE-Motion] local_composite obj=", obj.id,
                             " name=", obj.name,
                             " local=", (int)localMotion.width, "x", (int)localMotion.height,
	                             " target=", writingComposeMotion ? "compose" : "temporal",
	                             " size=", (int)motionTarget.width, "x", (int)motionTarget.height,
	                             " zero_source=", sourceIsConstantZero ? 1 : 0,
	                             " coverage=", useCoverageMask ? 1 : 0,
	                             " discard_zero=", discardZeroMotion ? 1 : 0,
	                             " scissor=", motionScissor->x, ",", motionScissor->y,
	                             " ", motionScissor->width, "x", motionScissor->height);
	                }
	            }

            const bool forceMotionCopy =
                envFlag("SCENE_SHADER_MOTION_COPY_FORCE", false);
            const bool debugMotionCopyUv =
                envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_UV", false);
            const bool debugMotionCopySource =
                envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_SOURCE", false);
            const bool debugMotionCopySourceRead =
                envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_SOURCE_READ", false);
            const bool debugMotionCopyTexSize =
                envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_TEXSIZE", false);
            const bool debugMotionCopyOccupancy =
                envFlag("SCENE_SHADER_MOTION_COPY_DEBUG_OCCUPANCY", false);
			            std::array<float, 4> motionParams{{
		                sourceAlreadyInSceneTarget
		                    ? ((float)motionTarget.width / std::max(1.0f, (float)localMotion.width))
		                    : ((float)motionScissor->width / std::max(1.0f, (float)localMotion.width)),
		                sourceAlreadyInSceneTarget
		                    ? ((float)motionTarget.height / std::max(1.0f, (float)localMotion.height))
		                    : ((float)motionScissor->height / std::max(1.0f, (float)localMotion.height)),
		                coverageMode,
		                discardZeroMotion ? 1.0f : 0.0f,
		            }};
            if (debugMotionCopySourceRead) {
                motionParams = {{256.0f, 256.0f, 0.0f, -6.0f}};
            } else if (debugMotionCopyOccupancy) {
                motionParams = {{1.0e-8f, 0.0f, 0.0f, -5.0f}};
            } else if (debugMotionCopyTexSize) {
                motionParams = {{2048.0f, 2048.0f, 0.0f, -4.0f}};
            } else if (debugMotionCopySource) {
                motionParams = {{256.0f, 256.0f, 0.0f, -3.0f}};
            } else if (debugMotionCopyUv) {
                motionParams = {{1.0f, 1.0f, 0.0f, -2.0f}};
            } else if (forceMotionCopy) {
                motionParams = {{32.0f, 16.0f, 0.0f, -1.0f}};
            } else if (sourceIsConstantZero) {
                motionParams = {{1.0f, 1.0f, coverageMode, -7.0f}};
            }
	            bool writeComposeCoverageWithMotion =
	                composeCoverageTarget &&
	                envFlag("SCENE_SHADER_MOTION_COMPOSE_COVERAGE_MRT", true);
	            id<MTLRenderPipelineState> pso =
	                m_pso.pipeline(writeComposeCoverageWithMotion
	                                   ? Metal::ShaderKind::MotionCopyCoverage
	                                   : Metal::ShaderKind::MotionCopy,
	                               0,
	                               Metal::BlendMode::Disabled,
	                               1);
	            if (!pso && writeComposeCoverageWithMotion) {
	                writeComposeCoverageWithMotion = false;
	                pso = m_pso.pipeline(Metal::ShaderKind::MotionCopy,
	                                     0,
	                                     Metal::BlendMode::Disabled,
	                                     1);
	            }
            if (!pso) return false;

            bool depthOwnershipRetained = false;
            if (ctx.objectDepthGeometryOutputEnabled &&
                !writingComposeMotion &&
                motionTarget == ctx.temporalMotionTexture &&
                objectMotionGeometryIndex.has_value() &&
                ctx.objectMotionGeometries &&
                *objectMotionGeometryIndex <
                    ctx.objectMotionGeometries->size()) {
                const auto& existingGeometry =
                    (*ctx.objectMotionGeometries)[
                        *objectMotionGeometryIndex];
                depthOwnershipRetained =
                    existingGeometry.coverageTopologyToken != 0 &&
                    existingGeometry.coverageSourceIndex !=
                        kInvalidSceneObjectMotionCoverageSourceIndex;
                if (useCoverageMask) {
                    const SceneObjectMotionCoverageMode depthCoverageMode =
                        coverageMode > 1.5f
                            ? SceneObjectMotionCoverageMode::Red
                            : SceneObjectMotionCoverageMode::Alpha;
                    depthOwnershipRetained =
                        registerObjectMotionCoverageCtx(
                            ctx,
                            obj.id,
                            *objectMotionGeometryIndex,
                            localCoverage,
                            motionCopyVertices,
                            1.0f,
                            depthCoverageMode);
                }
            }
            if (ctx.objectDepthGeometryOutputEnabled &&
                !writingComposeMotion &&
                motionTarget == ctx.temporalMotionTexture &&
                !depthOwnershipRetained &&
                sourceAlreadyInSceneTarget &&
                useCoverageMask &&
                !motionCopyDebugActive) {
                const SceneObjectMotionCoverageMode depthCoverageMode =
                    coverageMode > 1.5f
                        ? SceneObjectMotionCoverageMode::Red
                        : SceneObjectMotionCoverageMode::Alpha;
                depthOwnershipRetained =
                    registerStandaloneObjectDepthCoverageCtx(
                        ctx,
                        obj.id,
                        obj.sceneIndex,
                        localCoverage,
                        motionCopyVertices,
                        depthCoverageMode);
            }

            const bool queueComposeMotionCopy =
                deferComposeMotionCopies &&
                writingComposeMotion &&
                writeComposeCoverageWithMotion &&
                !sourceAlreadyInSceneTarget &&
                !emitReactiveMask &&
                !motionCopyDebugActive &&
                ctx.activeComposeLayer.has_value();
	            if (queueComposeMotionCopy) {
	                PendingShaderMotionComposite pending;
	                pending.localMotion = localMotion;
	                pending.localCoverage = useCoverageMask ? localCoverage : nil;
	                pending.vertices = motionCopyVertices;
	                pending.scissor = motionScissor;
	                pending.params = motionParams;
                ctx.activeComposeLayer->pendingMotionComposites.push_back(std::move(pending));
                ctx.activeComposeLayer->hasMotionOutput = true;
                ctx.activeComposeLayer->hasMotionCoverage = true;
                frameStats.shaderMotionQueuedComposites++;
                if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
                    static std::unordered_set<std::string> s_loggedQueuedMotionComposite;
                    std::ostringstream key;
                    key << obj.id << ":"
                        << (int)localMotion.width << "x" << (int)localMotion.height
                        << "->"
                        << (int)motionTarget.width << "x" << (int)motionTarget.height;
                    if (s_loggedQueuedMotionComposite.insert(key.str()).second) {
                        sLog.out("[WE-Motion] local_composite_queued obj=", obj.id,
                                 " name=", obj.name,
                                 " local=", (int)localMotion.width, "x", (int)localMotion.height,
                                 " target=compose",
                                 " size=", (int)motionTarget.width, "x", (int)motionTarget.height,
                                 " coverage=", useCoverageMask ? 1 : 0,
                                 " discard_zero=", discardZeroMotion ? 1 : 0,
                                 " scissor=", motionScissor->x, ",", motionScissor->y,
                                 " ", motionScissor->width, "x", motionScissor->height);
                    }
                }
	                return true;
	            }

            const bool queueTemporalMotionCopy =
                (deferTemporalMotionCopies ||
                 ctx.objectDepthGeometryOutputEnabled) &&
                !writingComposeMotion &&
                motionTarget == ctx.temporalMotionTexture &&
                !sourceAlreadyInSceneTarget &&
                !emitReactiveMask &&
                !motionCopyDebugActive;
            if (queueTemporalMotionCopy) {
                PendingShaderMotionComposite pending;
                pending.localMotion = localMotion;
                pending.localCoverage = useCoverageMask ? localCoverage : localMotion;
                pending.vertices = motionCopyVertices;
                pending.scissor = motionScissor;
                pending.params = motionParams;
                pending.depthOwnershipObjectId = obj.id;
                pending.depthOwnershipSceneIndex = obj.sceneIndex;
                if (puppetMotionCandidateForFrame &&
                    puppetMotionPoseReadyForFrame) {
                    pending.puppetObjectId = obj.id;
                }
                ctx.pendingTemporalMotionComposites.push_back(std::move(pending));
                frameStats.shaderMotionTemporalQueuedComposites++;
                if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
                    static std::unordered_set<std::string> s_loggedQueuedTemporalMotionComposite;
                    std::ostringstream key;
                    key << obj.id << ":"
                        << (int)localMotion.width << "x" << (int)localMotion.height
                        << "->"
                        << (int)motionTarget.width << "x" << (int)motionTarget.height;
                    if (s_loggedQueuedTemporalMotionComposite.insert(key.str()).second) {
                        sLog.out("[WE-Motion] local_temporal_composite_queued obj=", obj.id,
                                 " name=", obj.name,
                                 " local=", (int)localMotion.width, "x", (int)localMotion.height,
                                 " target=temporal",
                                 " size=", (int)motionTarget.width, "x", (int)motionTarget.height,
                                 " coverage=", useCoverageMask ? 1 : 0,
                                 " discard_zero=", discardZeroMotion ? 1 : 0,
                                 " scissor=", motionScissor->x, ",", motionScissor->y,
                                 " ", motionScissor->width, "x", motionScissor->height);
                    }
                }
                return true;
            }

            if (ctx.objectDepthGeometryOutputEnabled &&
                !writingComposeMotion &&
                motionTarget == ctx.temporalMotionTexture &&
                !depthOwnershipRetained) {
                // This direct/debug route does not retain the exact coverage
                // item needed by the post-scene current-depth pass.
                ctx.invalidateObjectMotionObservation(
                    "unretained-direct-motion", obj.id);
            }

	            endSceneEncoder(EncoderBreakReason::MotionBoundary);
	            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
	            rp.colorAttachments[0].texture = motionTarget;
	            const bool clearTemporalMotionOnThisPass =
	                (motionTarget == ctx.temporalMotionTexture) &&
	                ctx.temporalMotionTextureNeedsClear;
	            rp.colorAttachments[0].loadAction =
	                clearTemporalMotionOnThisPass ? MTLLoadActionClear : MTLLoadActionLoad;
	            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	            rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
	            if (writeComposeCoverageWithMotion) {
	                rp.colorAttachments[1].texture = composeCoverageTarget;
	                rp.colorAttachments[1].loadAction = MTLLoadActionLoad;
	                rp.colorAttachments[1].storeAction = MTLStoreActionStore;
	            }
	            id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
	            if (!enc) return false;
	            enc.label = writeComposeCoverageWithMotion
	                ? @"shaderMotionCompositeCoverageMRT"
	                : @"shaderMotionComposite";
	            frameStats.shaderMotionComposites++;
	            if (writeComposeCoverageWithMotion) {
	                frameStats.shaderMotionCoverageMrtComposites++;
	            }
	            frameStats.renderEncoders++;
	            frameStats.otherEncoders++;
	            ctx.encoderBoundaryStats.noteLegacyStandalone(
	                StandaloneEncoderSource::Motion);
	            ctx.encoderBoundaryStats.noteStandaloneOpen(
	                StandaloneEncoderSource::Motion);
            bindViewportAndScissor(enc, motionTarget, motionScissor, nullptr);
            [enc setRenderPipelineState:pso];
	            [enc setVertexBytes:motionCopyVertices.data()
	                         length:sizeof(WEQuadVertex) * motionCopyVertices.size()
	                        atIndex:0];
            [enc setFragmentBytes:motionParams.data()
                            length:sizeof(float) * motionParams.size()
                           atIndex:0];
            [enc setFragmentTexture:localMotion atIndex:0];
            [enc setFragmentTexture:(useCoverageMask ? localCoverage : localMotion) atIndex:1];
	            [enc setFragmentSamplerState:m_samplerClamp atIndex:0];
	            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
	            [enc endEncoding];
	            ctx.encoderBoundaryStats.noteStandaloneClose(
	                StandaloneEncoderSource::Motion);
		            if (clearTemporalMotionOnThisPass) {
		                ctx.temporalMotionTextureNeedsClear = false;
		            }
		            if (writeComposeCoverageWithMotion && ctx.activeComposeLayer.has_value()) {
	                ctx.activeComposeLayer->hasMotionCoverage = true;
	            }
		            if (emitReactiveMask && !writingComposeMotion && useCoverageMask) {
		                encodeLocalCoverageToTemporalReactive(localCoverage,
		                                                      motionCopyVertices,
		                                                      compositeScissor,
		                                                      "local_to_temporal");
	            }
	            if (composeCoverageTarget && !writeComposeCoverageWithMotion) {
                id<MTLRenderPipelineState> coveragePso =
                    m_pso.pipeline(Metal::ShaderKind::MotionCoverage,
                                   0,
                                   Metal::BlendMode::Disabled,
                                   1);
                if (coveragePso) {
                    MTLRenderPassDescriptor* crp = [MTLRenderPassDescriptor renderPassDescriptor];
                    crp.colorAttachments[0].texture = composeCoverageTarget;
                    crp.colorAttachments[0].loadAction = MTLLoadActionLoad;
                    crp.colorAttachments[0].storeAction = MTLStoreActionStore;
	                    id<MTLRenderCommandEncoder> cenc = [cmd renderCommandEncoderWithDescriptor:crp];
	                    if (cenc) {
	                        cenc.label = @"shaderMotionCoverageComposite";
	                        frameStats.shaderMotionCoverageComposites++;
	                        frameStats.renderEncoders++;
                        frameStats.otherEncoders++;
	                        ctx.encoderBoundaryStats.noteLegacyStandalone(
	                            StandaloneEncoderSource::Motion);
	                        ctx.encoderBoundaryStats.noteStandaloneOpen(
	                            StandaloneEncoderSource::Motion);
                        bindViewportAndScissor(cenc, composeCoverageTarget, motionScissor, nullptr);
                        [cenc setRenderPipelineState:coveragePso];
                        [cenc setVertexBytes:motionCopyVertices.data()
                                      length:sizeof(WEQuadVertex) * motionCopyVertices.size()
                                     atIndex:0];
	                        std::array<float, 4> coverageParams{{1.0f, 1.0f, coverageMode, 0.0f}};
                        [cenc setFragmentBytes:coverageParams.data()
                                         length:sizeof(float) * coverageParams.size()
                                        atIndex:0];
                        [cenc setFragmentTexture:localCoverage atIndex:0];
                        [cenc setFragmentSamplerState:m_samplerClamp atIndex:0];
                        [cenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
	                        [cenc endEncoding];
	                        ctx.encoderBoundaryStats.noteStandaloneClose(
	                            StandaloneEncoderSource::Motion);
                        if (ctx.activeComposeLayer.has_value()) {
                            ctx.activeComposeLayer->hasMotionCoverage = true;
                        }
                    }
                }
            }
            const std::string dumpBase =
                std::string(writingComposeMotion ? "local_to_compose" : "local_to_temporal") +
                "_obj_" + std::to_string(obj.id) +
                (geometryOwnsExtent ? "_geometry_extent" : "");
            scheduleMotionVectorDump(cmd, localMotion, dumpBase + "_source");
            if (useCoverageMask) {
                scheduleCoverageDump(cmd, localCoverage, dumpBase + "_coverage_source");
            }
            scheduleMotionVectorDump(cmd, motionTarget, dumpBase + "_target");
            if (composeCoverageTarget) {
                scheduleCoverageDump(cmd, composeCoverageTarget, dumpBase + "_coverage_target");
            }
            if (writingComposeMotion && ctx.activeComposeLayer.has_value()) {
                ctx.activeComposeLayer->hasMotionOutput = true;
            }
            notePuppetMotionEncoded(
                motionTarget == ctx.temporalMotionTexture &&
                !writingComposeMotion);
            return true;
        };

    // PUEC is a registered-candidate route. The GUI setting admits the
    // bounded candidate without an environment capability key; headless/env
    // activation retains the exact-plan-key gate in the executor.
    static const bool kDisablePuppetEffects = []() {
        const char* value = ::getenv("SCENE_PUPPET_DISABLE_EFFECTS");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    const bool skipPuppetEffects =
        kDisablePuppetEffects && puppetAlbedoRendered;
    const bool puecExperimentalSettingEnabled =
        ctx.puppetEffectCompactionEnabled;
    const bool puecRouteRequested =
        puecExperimentalSettingEnabled ||
        envFlag("SCENE_PUPPET_UV_ISLAND_COMPACTION", false);
    const bool psteRouteRequested =
        ctx.puppetSparseTemporalEffectsEnabled ||
        envFlag("SCENE_PUPPET_SPARSE_TEMPORAL_EFFECT", false);
    const bool psteRouteEnabled =
        psteRouteRequested && puppetSparseEffectPlan != nullptr &&
        puppetSparseEffectPlan->logicalSparseEligible;
    const bool puecCandidateRegistered =
        puppetEffectRuntimePlan != nullptr &&
        findPuppetEffectCandidate(
            puppetEffectRuntimePlan->planIdentitySha256).has_value();
    const bool puecRouteEnabled =
        puecRouteRequested && puecCandidateRegistered && !psteRouteEnabled;
    const bool puecDirectSourceEnabled =
        envFlag("SCENE_PUEC_DIRECT_SOURCE", true);

    PuppetEffectCompactExecutionResult puppetCompactResult;
    bool puppetCompactEffectsCommitted = false;
    bool puppetCompactFinalUvPrepacked = false;
    PuppetSparseEffectExecutionResult puppetSparseResult;
    bool puppetSparsePrefixCommitted = false;
    size_t puppetSparsePrefixEndPassIndex = 0;
    auto adoptPuppetCompactResult = [&]() -> bool {
        if (!puppetCompactResult.committed) return false;
        current = puppetCompactResult.current;
        currentRtName = puppetCompactResult.currentName;
        drawPassIndex += static_cast<int>(
            puppetCompactResult.drawCursorAdvance);
        currentMotion = nil;
        currentMotionCoverage = nil;
        currentMotionPrefersReactiveMask = false;
        currentIsStraightEffectSource = false;
        maskSource = current;
        puppetCompactEffectsCommitted = true;
        return true;
    };
    auto adoptPuppetSparseResult = [&]() -> bool {
        if (!puppetSparseResult.committed) return false;
        current = puppetSparseResult.current;
        currentRtName = puppetSparseResult.currentName;
        drawPassIndex += static_cast<int>(
            puppetSparseResult.drawCursorAdvance);
        currentMotion = nil;
        currentMotionCoverage = nil;
        currentMotionPrefersReactiveMask = false;
        currentIsStraightEffectSource = false;
        maskSource = current;
        puppetSparsePrefixCommitted = true;
        puppetSparsePrefixEndPassIndex =
            puppetSparseResult.prefixEndPassIndex;
        cur.mainPing.restoreCacheHit(MainPingCachePlacement::StableExternal);
        return true;
    };

    const ScenePass* puecDirectSourcePass =
        obj.materialPasses.size() == 1
            ? &obj.materialPasses.front()
            : nullptr;
    const bool puecDirectMaterialPrimaryOnly =
        puecDirectSourcePass != nullptr &&
        !puecDirectSourcePass->source.has_value() &&
        !puecDirectSourcePass->target.has_value() &&
        puecDirectSourcePass->binds.empty() &&
        std::all_of(
            puecDirectSourcePass->textures.begin(),
            puecDirectSourcePass->textures.end(),
            [](const auto& binding) { return binding.index == 0; });
    const bool puecHasMotionDependency =
        localShaderMotionRtEnabled || currentMotion != nil ||
        ctx.objectDepthGeometryOutputEnabled;
    const PuppetEffectDirectSourceDecision puecDirectDecision =
        decidePuppetEffectDirectSource(PuppetEffectDirectSourceFacts{
            .routeEnabled = puecRouteEnabled,
            .directEmissionEnabled = puecDirectSourceEnabled,
            .planAvailable = puppetEffectRuntimePlan != nullptr &&
                             puppetEffectRuntimePlan->admitted,
            .textureSpaceFinalRoute =
                textureSpaceEffectPuppetFinalCandidate,
            .finalSkinning = usePuppetFinalSkinning,
            .exactlyOneMaterialPass = puecDirectSourcePass != nullptr,
            .supportedMaterialShader =
                puecDirectSourcePass != nullptr &&
                puecDirectSourcePass->shaderName == "genericimage4",
            .materialDataflowPrimaryOnly =
                puecDirectMaterialPrimaryOnly,
            .identitySourcePlacement =
                !useBaseTexturePlacement && !baseTextureNeedsUvCrop,
            .sourceAvailable =
                current != nil && baseTexture != nil && current == baseTexture,
            .destinationAvailable = pingTexA != nil,
            .hasClipPasses = puppetHasClipPasses,
            .hasDeferredFinalPass =
                deferredFinalSceneEffectIndex.has_value(),
            .hasMotionOutput = puecHasMotionDependency,
            .usesSubrectCanvas = usesSubrectCanvas,
        });
    if (!skipMaterialAndEffects && !skipPuppetEffects &&
        puecDirectDecision.allowed) {
        PuppetEffectCompactExecutionRequest compactRequest;
        compactRequest.plan = puppetEffectRuntimePlan;
        compactRequest.source = current;
        compactRequest.destinationPixelFormat = pingTexA.pixelFormat;
        compactRequest.sourceName = baseTextureName;
        compactRequest.sourceMaterialPass = puecDirectSourcePass;
        compactRequest.objectAlpha = objectAlpha;
        compactRequest.objectColor = objectColor4;
        compactRequest.routeEnabled = puecRouteEnabled;
        compactRequest.allowExperimentalCandidate =
            puecExperimentalSettingEnabled;
        compactRequest.directSourceEmission = true;
        compactRequest.sourceTexturePreservesStraightAlpha =
            m_textures.preservesAuthoredStraightAlpha(baseTextureName);
        compactRequest.sourceIsStraightEffectSource =
            pulseStraightEffectSource;
        compactRequest.hasClipPasses = puppetHasClipPasses;
        compactRequest.hasDeferredFinalPass =
            deferredFinalSceneEffectIndex.has_value();
        compactRequest.hasMotionOutput = puecHasMotionDependency;
        compactRequest.usesSubrectCanvas = usesSubrectCanvas;
        puppetCompactResult = executePuppetEffectCompact(
            ctx, obj, cur, compactRequest);
        adoptPuppetCompactResult();
    }

    const MaterialPrepassCachePlan materialPrepassCache =
        puppetCompactEffectsCommitted
            ? MaterialPrepassCachePlan{}
            : prepareMaterialPrepassCacheCtx(
                ctx, obj, cur, pstate, skipMaterialAndEffects,
                usePuppetFinalSkinning, textureSpaceEffectPuppetFinalCandidate,
                imageLayerCompositeSource, deferredFinalSceneEffectIndex,
                pulseStraightEffectSource,
                EffectPassGeometry{
                    usesSubrectCanvas,
                    textureSpaceEffectPuppetFinalCandidate,
                    croppedSize,
                    effectCanvasSize,
                    visibleOffsetInLogical,
                    effectGuardPadPx,
                },
                baseTextureName, objectAlpha, objectColor4, baseTextureUvMax,
                useBaseTexturePlacement, objPosScale, objPosOffset,
                mainScale, scaledW, scaledH, objW, objH, pingA,
                maskSource, currentIsStraightEffectSource);

    spImageStage.reset();

    if (!skipMaterialAndEffects && !puppetCompactEffectsCommitted &&
        !materialPrepassCache.hit) {
        Metal::OptionalSignpostScope spMaterialPasses(signpostProfile, "image.material_passes");
        // 1) material passes（v0.1：只支持 slot0；shader 未识别则 fallback）
        id<MTLRenderCommandEncoder> materialEnc = nil;
        id<MTLTexture> materialEncDst = nil;
        id<MTLTexture> materialEncMotionDst = nil;
        id<MTLTexture> materialEncMotionCoverageDst = nil;
        EncoderBindings materialBindings;
        auto endMaterialEncoder = [&](EncoderBreakReason reason) {
            if (!materialEnc) return;
            [materialEnc endEncoding];
            ctx.encoderBoundaryStats.noteClose(TrackedEncoderKind::Material, reason);
        };
        for (const auto &pass : obj.materialPasses) {
            std::array<id<MTLTexture>, 16> texSlots = {nil, nil, nil, nil, nil, nil, nil, nil,
                                                       nil, nil, nil, nil, nil, nil, nil, nil};
            std::array<std::string, 16> texNames = {"", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""};

            // 默认：slot0 以 current 作为输入
            texSlots[0] = current;

            {
                Metal::OptionalSignpostScope spMaterialBinding(signpostProfile,
                                                               "image.material_binding");
                // textures[i]：按 index 填 slot
                for (const auto &tb : pass.textures) {
                    if (tb.index < 0 || tb.index >= 16)
                        continue;
                    const std::string tbName = effectiveTextureBindingName(tb, &scene.properties);
                    if (tbName == "previous") {
                        texSlots[tb.index] = current;
                        texNames[tb.index] = tbName;
                        continue;
                    }
                    const auto t = resolveTextureBinding(m_rts, m_textures, assets, tb, &scene.properties,
                                                         timeSeconds,
                                                         mediaTextureContext("material-texture", pass, tb.index));
                    if (t)
                        texSlots[tb.index] = t;
                    texNames[tb.index] = tbName;
                }

                // binds：覆盖 slot（有些 effect/material 用 bind 指定输入）
                for (const auto &[slot, name] : pass.binds) {
                    if (slot < 0 || slot >= 16)
                        continue;
                    if (name == "previous") {
                        texSlots[slot] = current;
                        texNames[slot] = name;
                        continue;
                    }
                    const auto bound = resolveTextureBinding(m_rts, m_textures, assets, name, timeSeconds, std::string(),
                                                             mediaTextureContext("material-bind", pass, slot));
                    if (bound)
                        texSlots[slot] = bound;
                    texNames[slot] = name;
                }
            }

            const bool useMaterialCacheDstForPass =
                materialPrepassCache.candidate && materialPrepassCache.useStableDst &&
                !pass.target.has_value();
            const bool useTextEffectLocalPingForPass =
                textEffectLocalRTActive &&
                !pass.target.has_value() &&
                !useMaterialCacheDstForPass &&
                ensureTextEffectPingTargets();
            const bool useMainPingForPass =
                !pass.target.has_value() &&
                !useMaterialCacheDstForPass &&
                !useTextEffectLocalPingForPass;
            const std::optional<MainPingWritePlan> mainPingWritePlan =
                useMainPingForPass
                    ? std::optional<MainPingWritePlan>(
                          cur.mainPing.prepareImplicitWrite(lazyMainPingSides))
                    : std::nullopt;
            id<MTLTexture> mainPingDst =
                mainPingWritePlan ? ensureMainPingWritePlan(*mainPingWritePlan) : nil;
            const std::string dstName = pass.target.has_value()
                                            ? *pass.target
                                            : (useMaterialCacheDstForPass ? materialPrepassCache.dstName
                                                                          : (useTextEffectLocalPingForPass
                                                                                 ? textEffectPingNameFor(nextTextEffectPing)
                                                                                 : mainPingName(mainPingWritePlan->destination)));
            id<MTLTexture> dst = pass.target.has_value()
                                     ? m_rts.getTexture(*pass.target)
                                     : (useMaterialCacheDstForPass
                                            ? materialPrepassCache.dst
                                            : (useTextEffectLocalPingForPass ? nextTextEffectPing : mainPingDst));

            const auto mask = comboMaskForPass(pass);
            const bool applyBaseTexturePlacement = useBaseTexturePlacement && (texSlots[0] == baseTexture);
            const vector_float2 passPosScale = applyBaseTexturePlacement ? objPosScale : vector_float2{1.0f, 1.0f};
            const vector_float2 passPosOffset = applyBaseTexturePlacement ? objPosOffset : vector_float2{0.0f, 0.0f};
            const std::optional<std::array<WEQuadVertex, 6>> passCustomVertices =
                (usesSubrectCanvas && drawPassIndex == 0)
                    ? autosizePassPlacementVertices
                    : ((drawPassIndex == 0 && texSlots[0] == baseTexture && baseTextureNeedsUvCrop)
                        ? baseTextureCopyVertices
                        : std::nullopt);
            const FragmentUniforms u{timeSeconds, vector_float2{(float)dst.width, (float)dst.height},
                                     sceneMaskFlipYDefaultOn(), vector_float2{1.0f, 1.0f}, vector_float2{0.0f, 0.0f}};

            const bool isFirstDrawPass = moveFirstBlendToEnd && (drawPassIndex == 0);
            const bool isLastDrawPass = (drawPassIndex == (drawPassCount - 1));
            // For effect passes, respect authored blend mode. Do not auto-switch to translucent based on alpha,
            // otherwise shaders that output alpha=0 (or inherited alpha) can disappear on cleared targets.
            auto effectiveBlend = pass.blending;

            // Prefer WE GLSL compilation for any material shader when enabled.
            const bool canUseWE = (m_we != nullptr) && !pass.shaderName.empty();
            bool didDraw = false;
            if (canUseWE) {
                std::optional<uint8_t> blendOverride;
                static const bool kForceFirstDrawPassNormalBlend =
                    envFlag("SCENE_FIRST_DRAW_PASS_NORMAL_BLEND", true);
                if (isFirstDrawPass &&
                    (kForceFirstDrawPassNormalBlend ||
                     effectiveBlend == WallpaperEngine::Data::Model::BlendingMode_Normal)) {
                    blendOverride = (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Normal;
                }
                std::map<std::string, int> combos;
                {
                    Metal::OptionalSignpostScope spMaterialCombo(signpostProfile,
                                                                 "image.material_combo");
                    combos = pass.combos;
                    for (const auto &[k, v] : pass.overrideCombos)
                        combos[k] = v;
                    applySamplerComboDefaults(pass.shaderName, texNames, combos);
                    if (!combos.contains("MASK")) {
                        const int maskSlot = samplerComboSlot(pass.shaderName, "MASK", 1);
                        combos["MASK"] = (maskSlot >= 0 && maskSlot < 16 && texSlots[maskSlot] != nil) ? 1 : 0;
                    }
                    applyForceOpaqueAlphaCombo(pass, texNames, combos, objectAlpha);
                    if (!usePuppetFinalSkinning) {
                        applyPuppetCombos(combos);
                    }
                    const bool passWritesStraightPulseSource =
                        pulseStraightEffectSource &&
                        !pass.target.has_value() &&
                        pass.shaderName.rfind("genericimage", 0) == 0;
                    if (passWritesStraightPulseSource) {
                        combos["WE_STRAIGHT_EFFECT_SOURCE"] = 1;
                    }
                    if (textureSpaceEffectPuppetFinalCandidate) {
                        // Wallpaper Engine keeps the complete puppet material
                        // and effect ping-pong in straight-alpha space, then
                        // applies scene blending once at the skinned boundary.
                        // Keep this local island independent of the renderer's
                        // premultiplied scene domain.
                        combos["WE_FORCE_STRAIGHT_ALPHA_DOMAIN"] = 1;
                        if (drawPassIndex == 0 && texSlots[0] == baseTexture) {
                            combos["WE_SOURCE_TEXTURE_PREMUL"] =
                                m_textures.preservesAuthoredStraightAlpha(baseTextureName) ? 0 : 1;
                        }
                    }
                }
                std::array<id<MTLSamplerState>, 16> samplers;
                {
                    Metal::OptionalSignpostScope spMaterialSampler(signpostProfile,
                                                                   "image.material_sampler");
                    samplers = buildSamplerSlots(texNames);
                }

                // Activate puppet skinning for draw calls in material passes.
                const bool skinLocalMaterialPass = puppetSkinning.has_value() && !usePuppetFinalSkinning;
                m_activePuppetSkinning = skinLocalMaterialPass ? &*puppetSkinning : nullptr;

                const auto writeMaskOverride = effectiveWriteMask(pass, isLastDrawPass);
                std::optional<uint8_t> effectiveOverride = blendOverride;
                if (!effectiveOverride.has_value()) {
                    effectiveOverride = (uint8_t)effectiveBlend;
                }
                const uint8_t materialBlendMode =
                    effectiveOverride.has_value() ? *effectiveOverride : (uint8_t)pass.blending;
                const uint8_t materialSampleCount = (uint8_t)std::max<NSUInteger>(1u, dst.sampleCount);
                const Metal::WEPipeline* materialPreflight = nullptr;
                id<MTLTexture> materialMotionDst = nil;
                id<MTLTexture> materialMotionCoverageDst = nil;
	                bool materialMotionOutputUsed = false;
	                bool materialMotionCoverageOutputUsed = false;
	                bool materialMotionReactiveOutputUsed = false;
		                {
                    Metal::OptionalSignpostScope spMaterialPreflight(signpostProfile,
                                                                     "image.material_preflight");
		                if (localShaderMotionRtEnabled &&
	                    !pass.target.has_value() &&
	                    dst != nil &&
	                    dst.sampleCount == 1 &&
	                    !dstName.empty()) {
	                    const Metal::WEPipeline* motionPreflight =
	                        preflightMotionPipeline(pass.shaderName, combos, dst,
	                                                materialBlendMode, writeMaskOverride,
	                                                -1, materialSampleCount, true, "material");
	                    materialMotionOutputUsed = motionPreflight != nullptr;
	                    if (materialMotionOutputUsed) {
	                        materialMotionDst = localMotionTextureForColorTarget(dstName, dst);
	                        if (!materialMotionDst) {
	                            materialMotionOutputUsed = false;
	                        } else {
	                            materialPreflight = motionPreflight;
	                            if (motionPreflight->writesMotionCoverageOutput) {
	                                materialMotionCoverageDst =
	                                    localMotionCoverageTextureForColorTarget(dstName, dst);
	                                materialMotionCoverageOutputUsed =
	                                    materialMotionCoverageDst != nil;
	                            }
	                            materialMotionReactiveOutputUsed =
	                                motionPreflight->motionOutputPrefersReactiveMask;
	                        }
	                    }
	                }
                if (!materialPreflight) {
                    materialPreflight =
                        m_we->get(pass.shaderName, combos, assets,
                                  dst.pixelFormat, materialBlendMode, writeMaskOverride,
                                  -1, materialSampleCount);
                }
                }
                const id<MTLTexture> wantedMaterialMotionDst =
                    materialMotionOutputUsed ? materialMotionDst : nil;
                const id<MTLTexture> wantedMaterialMotionCoverageDst =
                    materialMotionCoverageOutputUsed ? materialMotionCoverageDst : nil;
                if (!materialEnc ||
                    materialEncDst != dst ||
                    materialEncMotionDst != wantedMaterialMotionDst ||
                    materialEncMotionCoverageDst != wantedMaterialMotionCoverageDst) {
                    Metal::OptionalSignpostScope spMaterialEncoder(signpostProfile,
                                                                   "image.material_encoder");
                    if (materialEnc) {
                        const EncoderBreakReason reason = materialEncDst != dst
                            ? EncoderBreakReason::ColorAttachment
                            : EncoderBreakReason::MrtAttachments;
                        endMaterialEncoder(reason);
                    }
                    materialEncDst = dst;
                    materialEncMotionDst = wantedMaterialMotionDst;
                    materialEncMotionCoverageDst = wantedMaterialMotionCoverageDst;

                    const bool dstWritten = writtenRTs.contains((__bridge const void *)dst);

                    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = dst;
                    rp.colorAttachments[0].loadAction = dstWritten ? MTLLoadActionLoad : MTLLoadActionClear;
                    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    if (materialEncMotionDst) {
                        rp.colorAttachments[1].texture = materialEncMotionDst;
                        rp.colorAttachments[1].loadAction = MTLLoadActionClear;
                        rp.colorAttachments[1].storeAction = MTLStoreActionStore;
                        rp.colorAttachments[1].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                    }
                    if (materialEncMotionCoverageDst) {
                        rp.colorAttachments[2].texture = materialEncMotionCoverageDst;
                        rp.colorAttachments[2].loadAction = MTLLoadActionClear;
                        rp.colorAttachments[2].storeAction = MTLStoreActionStore;
                        rp.colorAttachments[2].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                    }
                    endSceneEncoder(EncoderBreakReason::ObjectLocalPasses);
                    materialEnc = [cmd renderCommandEncoderWithDescriptor:rp];
                    materialEnc.label = @"materialEnc";
                    materialBindings.reset();
                    frameStats.renderEncoders++;
                    frameStats.materialEncoders++;
                    if (materialEnc) {
                        ctx.encoderBoundaryStats.noteOpen(TrackedEncoderKind::Material);
                    }
                }

                const WEQuadSpace materialQuadSpace = (drawPassIndex == 0) ? WEQuadSpace::Copy : WEQuadSpace::Pass;
                // For puppet skinning: use the scene MVP (viewProj * model) — same as
                // the original WE.  Puppet mesh vertices are in local space and get
                // transformed through bones → model → viewProj into clip space.
                const std::optional<glm::mat4> matPassModel =
                    skinLocalMaterialPass ? std::optional<glm::mat4>(puppetModel) : std::nullopt;
                const std::optional<glm::mat4> matPassMVP =
                    skinLocalMaterialPass ? std::optional<glm::mat4>(puppetMvp) : std::nullopt;
                // ColorBlend objects first render their image/effect chain into a
                // local RT, then a genericimage3 passthrough blends that RT onto
                // the scene.  WE folds image alpha into the local RT itself
                // (mumu Vinyl Disc EID282/EID334 write alpha 138 for alpha 0.54);
                // the passthrough must then consume that RT alpha without adding
                // a second object-alpha multiplier.
                const float matPassAlpha = objectAlpha;
                {
                    Metal::OptionalSignpostScope spMaterialDraw(signpostProfile,
                                                                "image.material_draw");
                    didDraw = drawWEFullscreenIntoEncoder(
                        materialEnc, assets, scene, pass, dst, texSlots, &texNames, samplers, combos, effectiveOverride,
                        matPassAlpha, objectColor4, matPassModel, std::nullopt, matPassMVP, std::nullopt,
                        applyBaseTexturePlacement ? std::optional<vector_float2>(passPosScale) : std::nullopt,
                        applyBaseTexturePlacement ? std::optional<vector_float2>(passPosOffset) : std::nullopt,
                        materialQuadSpace, passCustomVertices, timeSeconds, &materialBindings, writeMaskOverride,
                        -1, 1.0f, std::nullopt, std::nullopt, 1.0f,
                        materialPreflight, materialMotionOutputUsed, ctx.dtSeconds);
                }
                if (didDraw && !pass.target.has_value()) {
	                    currentMotion = materialMotionOutputUsed ? materialMotionDst : nil;
	                    currentMotionCoverage = materialMotionOutputUsed
	                        ? (materialMotionCoverageOutputUsed ? materialMotionCoverageDst : dst)
	                        : nil;
	                    currentMotionPrefersReactiveMask =
	                        materialMotionOutputUsed && materialMotionReactiveOutputUsed;
	                }
            }

            if (!didDraw) {
                const auto kind = mapShaderName(pass.shaderName);
                if (kind == Metal::ShaderKind::ImageSample && !pass.shaderName.empty() &&
                    pass.shaderName != "genericimage2") {
                    sLog.out("[WARN] unknown shaderName fallback=image_sample obj=", obj.id,
                             " pass(material) shader=", pass.shaderName);
                }
                Metal::BlendMode blend = Metal::BlendMode::Disabled;
                static const bool kForceFirstDrawPassNormalBlend =
                    envFlag("SCENE_FIRST_DRAW_PASS_NORMAL_BLEND", true);
                const auto bm = (isFirstDrawPass &&
                                 (kForceFirstDrawPassNormalBlend ||
                                  effectiveBlend == WallpaperEngine::Data::Model::BlendingMode_Normal))
                                    ? WallpaperEngine::Data::Model::BlendingMode_Normal
                                    : effectiveBlend;
                if (bm == WallpaperEngine::Data::Model::BlendingMode_Translucent)
                    blend = Metal::BlendMode::Translucent;
                else if (bm == WallpaperEngine::Data::Model::BlendingMode_Additive)
                    blend = Metal::BlendMode::Additive;
                else if (bm == WallpaperEngine::Data::Model::BlendingMode_Normal)
                    blend = Metal::BlendMode::Normal;

                if (!materialEnc ||
                    materialEncDst != dst ||
                    materialEncMotionDst != nil ||
                    materialEncMotionCoverageDst != nil) {
                    if (materialEnc) {
                        const EncoderBreakReason reason = materialEncDst != dst
                            ? EncoderBreakReason::ColorAttachment
                            : EncoderBreakReason::MrtAttachments;
                        endMaterialEncoder(reason);
                    }
                    materialEncDst = dst;
                    materialEncMotionDst = nil;
                    materialEncMotionCoverageDst = nil;
                    const bool dstWritten = writtenRTs.contains((__bridge const void *)dst);
                    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = dst;
                    rp.colorAttachments[0].loadAction = dstWritten ? MTLLoadActionLoad : MTLLoadActionClear;
                    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    endSceneEncoder(EncoderBreakReason::ObjectLocalPasses);
                    materialEnc = [cmd renderCommandEncoderWithDescriptor:rp];
                    materialEnc.label = @"materialEnc";
                    materialBindings.reset();
                    frameStats.renderEncoders++;
                    frameStats.materialEncoders++;
                    if (materialEnc) {
                        ctx.encoderBoundaryStats.noteOpen(TrackedEncoderKind::Material);
                    }
                }

                drawFullscreenIntoEncoder(materialEnc, dst, texSlots, kind, mask, blend, u, std::nullopt,
                                          &materialBindings);
            }

            drawPassIndex++;

            current = dst;
            currentRtName = dstName;
            currentIsStraightEffectSource =
                !pass.target.has_value() &&
                pulseStraightEffectSource &&
                pass.shaderName.rfind("genericimage", 0) == 0;
            if (dumpObjectRt) {
                if (materialEnc) {
                    endMaterialEncoder(EncoderBreakReason::Debug);
                    materialEnc = nil;
                    materialEncDst = nil;
                    materialEncMotionDst = nil;
                    materialEncMotionCoverageDst = nil;
                    materialBindings.reset();
                }
                std::ostringstream stage;
                stage << "material" << (drawPassIndex - 1) << "_" << pass.shaderName;
                dumpObjectRtTexture(dst, stage.str());
            }
            writtenRTs.insert((__bridge const void *)dst);
            if (!pass.target.has_value() && !useMaterialCacheDstForPass) {
                if (useTextEffectLocalPingForPass) {
                    toggleNextTextEffectPing();
                } else if (mainPingWritePlan && mainPingDst && dst == mainPingDst) {
                    commitMainPingWrite(*mainPingWritePlan, pass);
                } else {
                    sLog.error("[MainPingCursor] invalid material write commit obj=", obj.id,
                               " shader=", pass.shaderName);
                }
            }
        }

        if (materialEnc) {
            endMaterialEncoder(EncoderBreakReason::ScopeComplete);
        }

        // Update shared state after material passes.
        maskSource = current;
        if (materialPrepassCache.candidate && current == materialPrepassCache.dst) {
            auto &cache = m_materialPrepassCache[obj.id];
            cache.hash = materialPrepassCache.hash;
            cache.width = (int)materialPrepassCache.dst.width;
            cache.height = (int)materialPrepassCache.dst.height;
            cache.valid = true;
        }

    } // end material section of if (!skipMaterialAndEffects)
    if (layerCompositeSourceTrace) {
        sLog.out("[LayerCompositeSource] post_material obj=", obj.id,
                 " current=", current ? 1 : 0,
                 " size=", current ? (int)current.width : 0, "x", current ? (int)current.height : 0,
                 " currentRt=", currentRtName,
                 " drawPassIndex=", drawPassIndex);
    }

    // 2) effect passes（支持 copy/swap/source/target + bind[0]）
    static const bool enableMaskScissor = []() {
        const char* s = ::getenv("SCENE_MASK_SCISSOR");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    static const bool kSubrectEffectScissor =
        envFlag("SCENE_EFFECT_SUBRECT_SCISSOR", true);
    static const bool kSubrectEffectScissorPreserve =
        envFlag("SCENE_EFFECT_SUBRECT_SCISSOR_PRESERVE", false);
    static const float kSubrectEffectScissorPadPx = []() {
        const char* s = ::getenv("SCENE_EFFECT_SUBRECT_SCISSOR_PAD");
        if (!s || !*s) return 32.0f;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v)) return 32.0f;
        return std::clamp(v, 0.0f, 256.0f);
    }();
    static const bool debugEffectMaskGreen = envFlag("SCENE_DEBUG_EFFECT_MASK_GREEN", false);
    const auto alignedMaskNameForObject = [&](const std::string& maskName,
                                              id<MTLTexture> dstRef) {
        return alignedMaskNameForObjectCtx(maskName, dstRef, usesSubrectCanvas, croppedSize,
                                           visibleOffsetInLogical, effectGuardPadPx);
    };
    const auto alignedMaskTextureForObject = [&](const std::string& maskName,
                                                 id<MTLTexture> fileMask,
                                                 id<MTLTexture> dstRef,
                                                 std::string* outAlignedName = nullptr) -> id<MTLTexture> {
        return alignedMaskTextureForObjectCtx(ctx, cur, generatedAlignedMasks, usesSubrectCanvas,
                                              croppedSize, effectCanvasSize, visibleOffsetInLogical,
                                              effectGuardPadPx, maskName, fileMask, dstRef, outAlignedName);
    };
    auto drawEffectMaskDebugOverlay = [&](id<MTLTexture> dstRef,
                                          const ScenePass& pass,
                                          const std::array<id<MTLTexture>, 16>& slots,
                                          const std::map<std::string, int>* combos,
                                          std::optional<MTLScissorRect> scissor) {
        drawEffectMaskDebugOverlayCtx(ctx, debugEffectMaskGreen, dstRef, pass, slots, combos, scissor);
    };
    const auto authoredTargetSizeForDst = [&](id<MTLTexture> dstRef) -> glm::vec2 {
        return authoredTargetSizeForDstCtx(dstRef);
    };
    const auto dstUsesSubrectMaskPlacement = [&](id<MTLTexture> dstRef) -> bool {
        return dstUsesSubrectMaskPlacementCtx(dstRef, usesSubrectCanvas, effectCanvasSize);
    };
    const auto subrectEffectScissorForDst = [&](id<MTLTexture> dstRef) -> std::optional<MTLScissorRect> {
        return subrectEffectScissorForDstCtx(dstRef, kSubrectEffectScissor, usesSubrectCanvas,
                                             croppedSize, effectCanvasSize, visibleOffsetInLogical,
                                             effectGuardPadPx, kSubrectEffectScissorPadPx);
    };
    const auto applyMaskScissorForBinding = [&](const std::string& maskName,
                                                id<MTLTexture> fileMask,
                                                id<MTLTexture> boundMask,
                                                id<MTLTexture> dstRef,
                                                std::optional<MTLScissorRect>& outScissor) {
        applyMaskScissorForBindingCtx(maskName, fileMask, boundMask, dstRef, outScissor,
                                      enableMaskScissor, usesSubrectCanvas, effectCanvasSize);
    };
    // isViewportScaledEffectTargetName / viewportScissorSafeForEffectShader /
    // isShineViewportScissorShader now live in ImageObjectEffectPredicates.h (included above).
    const auto viewportEffectGuardForDst = [&](id<MTLTexture> dstRef) {
        return viewportEffectGuardForDstCtx(ctx, dstRef);
    };
    const auto shineGaussianRadiusPx = [&](const ScenePass& pass) {
        return shineGaussianRadiusPxCtx(pass);
    };
    const auto shineRayLengthForPassChain = [&](const ScenePass& pass) {
        return shineRayLengthForPassChainCtx(obj, pass);
    };
    const auto shineRayRadiusPx = [&](const ScenePass& pass, id<MTLTexture> dstRef) {
        return shineRayRadiusPxCtx(obj, pass, dstRef);
    };
    const auto shineViewportEffectGuardForPass =
        [&](const ScenePass& pass, id<MTLTexture> dstRef) -> std::optional<float> {
            return shineViewportEffectGuardForPassCtx(obj, pass, dstRef);
        };

    static const float kShineRTScaleEnv = []() {
        const char* s = ::getenv("SCENE_SHINE_RT_SCALE");
        if (!s || !*s) return -1.0f;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v) || v <= 0.0f || v > 1.0f) return -1.0f;
        return std::clamp(v, 0.25f, 1.0f);
    }();
    const float shineRTScale = [&]() {
        if (forceMetalFXEffectRtScale(ctx.resolution)) return 1.0f;
        if (kShineRTScaleEnv > 0.0f) return kShineRTScaleEnv;
        switch (dynamicDistortionQuality) {
            case Metal::DynamicDistortionQuality::Balanced:   return 0.75f;
            case Metal::DynamicDistortionQuality::Aggressive: return 0.5f;
            case Metal::DynamicDistortionQuality::Auto:
            case Metal::DynamicDistortionQuality::Off:
            default:                                          return 1.0f;
        }
    }();
    static const bool kDeferredFinalLocalRT =
        envFlag("SCENE_DEFERRED_FINAL_LOCAL_RT", true);
    static const bool kDeferredFinalLocalRTTrace =
        envFlag("SCENE_DEFERRED_FINAL_LOCAL_RT_TRACE", false);
    const DeferredFinalRoiConfig deferredFinalRoi =
        deferredFinalRoiConfig(ctx.deferredFinalRoiEnabled);
    static const float kDeferredFinalRTScaleEnv = []() {
        const char* s = ::getenv("SCENE_DEFERRED_FINAL_RT_SCALE");
        if (!s || !*s) return -1.0f;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v) || v <= 0.0f || v > 1.0f) return -1.0f;
        return std::clamp(v, 0.25f, 1.0f);
    }();
    const float deferredFinalRTScale = [&]() {
        if (!kDeferredFinalLocalRT) return 1.0f;
        if (forceMetalFXEffectRtScale(ctx.resolution)) return 1.0f;
        if (kDeferredFinalRTScaleEnv > 0.0f) return kDeferredFinalRTScaleEnv;
        switch (dynamicDistortionQuality) {
            case Metal::DynamicDistortionQuality::Balanced:   return 0.75f;
            case Metal::DynamicDistortionQuality::Aggressive: return 0.5f;
            case Metal::DynamicDistortionQuality::Auto:
            case Metal::DynamicDistortionQuality::Off:
            default:                                          return 1.0f;
        }
    }();
    const auto shaderAllowsDeferredFinalLocalRT = [&](const std::string& shaderName) -> bool {
        return shaderAllowsDeferredFinalLocalRTCtx(ctx, shaderName);
    };
    // makeLocalDeferredFinalVertices / mapLocalRoiScissorToScene now live in
    // ImageObjectDeferredFinalGeom.h (included above) -- pure capture-free helpers.
    // isShineLocalRtTargetName now lives in ImageObjectEffectPredicates.h (included above).
    const auto effectTargetBaseScaleForName = [&](const std::string& name) {
        return effectTargetBaseScaleForNameCtx(ctx, name);
    };
    std::unordered_map<std::string, std::string> localizedEffectTargetAliases;
    auto resolveLocalizedEffectTarget = [&](const ScenePass& pass, const std::string& targetName) -> std::string {
        return resolveLocalizedEffectTargetCtx(pass, targetName, localizedEffectTargetAliases);
    };
    const bool skipZeroIntermediateMotion =
        envFlag("SCENE_SHADER_MOTION_SKIP_ZERO_INTERMEDIATE", true);
    auto nextMainEffectPassWritesNonReactiveMotion =
        [&](size_t effectPassIndex) -> bool {
            return nextMainEffectPassWritesNonReactiveMotionCtx(obj, deferredFinalSceneEffectIndex,
                                                                effectPassIndex);
        };
    const std::string effectPassTraceFilter = []() {
        const char* s = ::getenv("SCENE_EFFECT_PASS_TRACE_OBJECT");
        return std::string(s ? s : "");
    }();
    const bool effectPassTraceObject =
        !effectPassTraceFilter.empty() &&
        (effectPassTraceFilter == "1" ||
         effectPassTraceFilter == "*" ||
         effectPassTraceFilter == std::to_string(obj.id) ||
         obj.name.find(effectPassTraceFilter) != std::string::npos);
    auto traceEffectPass = [&](size_t effectPassIndex,
                               const ScenePass& pass,
                               const char* stage,
                               const std::string& extra = std::string()) {
        traceEffectPassCtx(obj, effectPassTraceObject, effectPassIndex, pass, stage, extra);
    };

    // Default-off experiment: keep the authored/full-resolution image ping-pong,
    // run a certified expensive opacity-gated effect group in a separate reduced
    // ping-pong with MASK disabled, then restore the mask once at full resolution.
    // This is intentionally much narrower than "any shader with a MASK combo":
    // the shader family must have a checked same-UV final coverage mix, every
    // visible effect pass must belong to one homogeneous group, and every pass
    // must bind the same opacity mask.  Feedback, targets, deferred-final,
    // subrect, puppet, text, motion-vector, and viewport-scissor paths stay on
    // their existing full-resolution route.
    struct MaskBoundaryReconstructPlan {
        bool active = false;
        size_t firstPass = 0;
        size_t lastPass = 0;
        int maskSlot = -1;
        std::string shaderName;
        std::string maskName;
        id<MTLTexture> fileMask = nil;
        float scale = 0.5f;
    } maskBoundaryPlan;
    const bool kMaskBoundaryReconstruct =
        !forceMetalFXEffectRtScale(ctx.resolution) &&
        (ctx.maskBoundaryReconstructionEnabled ||
         envFlag("SCENE_EFFECT_MASK_BOUNDARY_RECONSTRUCT", false));
    static const bool kMaskBoundaryReconstructTrace =
        envFlag("SCENE_EFFECT_MASK_BOUNDARY_TRACE", false);
    const float kMaskBoundaryReconstructScale = [&]() {
        const char* s = ::getenv("SCENE_EFFECT_MASK_BOUNDARY_SCALE");
        if (!s || !*s) return ctx.maskBoundaryReconstructionScale;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v)) {
            return ctx.maskBoundaryReconstructionScale;
        }
        return std::clamp(v, 0.25f, 0.75f);
    }();
    const auto effectivePassTextureAtSlot = [&](const ScenePass& pass, int slot) {
        std::string name;
        for (const auto& tb : pass.textures) {
            if (tb.index == slot) {
                name = effectiveTextureBindingName(tb, &scene.properties);
            }
        }
        if (const auto it = pass.binds.find(slot); it != pass.binds.end()) {
            name = it->second;
        }
        return name;
    };
    if (kMaskBoundaryReconstruct) {
        bool eligible = m_we != nullptr &&
                        mainScale >= 0.999f &&
                        !usesSubrectCanvas &&
                        !obj.textLayer &&
                        obj.puppetController == nullptr &&
                        !obj.passthrough &&
                        obj.colorBlendMode == 0 &&
                        !shapeQuadPointClipVertices.has_value() &&
                        !localShaderMotionRtEnabled &&
                        !enableMaskScissor;
        size_t eligibleCount = 0;
        for (size_t i = 0; eligible && i < obj.effectPasses.size(); ++i) {
            const ScenePass& candidate = obj.effectPasses[i];
            if (!scenePassEffectVisible(candidate)) continue;
            if (candidate.type != PassType::Material ||
                candidate.source.has_value() ||
                candidate.target.has_value() ||
                !supportsFullResolutionMaskBoundaryReconstruction(candidate.shaderName) ||
                m_we->isFramebufferFetchEligible(candidate.shaderName, assets)) {
                eligible = false;
                break;
            }
            const int maskSlot = samplerComboSlot(candidate.shaderName, "MASK", -1);
            const auto& samplerModes = samplerModesForShaderCtx(ctx, candidate.shaderName);
            const auto modeIt = samplerModes.find(maskSlot);
            const std::string maskName = effectivePassTextureAtSlot(candidate, maskSlot);
            const auto explicitMaskDisabled = [&](const auto& combos) {
                const auto it = combos.find("MASK");
                return it != combos.end() && it->second == 0;
            };
            if (maskSlot < 0 || maskSlot >= 16 ||
                modeIt == samplerModes.end() || modeIt->second != "opacitymask" ||
                maskName.empty() || maskName == "previous" || isRtName(maskName) ||
                explicitMaskDisabled(candidate.combos) ||
                explicitMaskDisabled(candidate.overrideCombos)) {
                eligible = false;
                break;
            }
            std::map<std::string, int> preflightCombos = candidate.combos;
            for (const auto& [key, value] : candidate.overrideCombos) {
                preflightCombos[key] = value;
            }
            preflightCombos["MASK"] = 0;
            const Metal::WEPipeline* preflight =
                m_we->get(candidate.shaderName, preflightCombos, assets,
                          MTLPixelFormatBGRA8Unorm,
                          (uint8_t)candidate.blending);
            if (!preflight || !preflight->ok || !preflight->pso) {
                eligible = false;
                break;
            }
            if (eligibleCount == 0) {
                maskBoundaryPlan.firstPass = i;
                maskBoundaryPlan.maskSlot = maskSlot;
                maskBoundaryPlan.shaderName = candidate.shaderName;
                maskBoundaryPlan.maskName = maskName;
            } else if (candidate.shaderName != maskBoundaryPlan.shaderName ||
                       maskSlot != maskBoundaryPlan.maskSlot ||
                       maskName != maskBoundaryPlan.maskName) {
                eligible = false;
                break;
            }
            maskBoundaryPlan.lastPass = i;
            ++eligibleCount;
        }
        // One reduced pass plus one full-resolution reconstruction is normally
        // a bandwidth regression. Require at least two expensive passes before
        // even exposing the experiment to the renderer.
        eligible = eligible && eligibleCount >= 2;
        if (eligible && deferredFinalSceneEffectIndex.has_value()) {
            eligible = *deferredFinalSceneEffectIndex == maskBoundaryPlan.lastPass;
        }
        if (eligible) {
            maskBoundaryPlan.fileMask =
                m_textures.tryLoadTexture(maskBoundaryPlan.maskName, assets);
            eligible = maskBoundaryPlan.fileMask != nil;
        }
        if (eligible) {
            // The final pass must participate in the reduced group; leaving it
            // deferred would apply the opacity mask in scene space a second time.
            deferredFinalSceneEffectIndex.reset();
        }
        maskBoundaryPlan.active = eligible;
        maskBoundaryPlan.scale = kMaskBoundaryReconstructScale;
        if (kMaskBoundaryReconstructTrace) {
            sLog.out("[MaskBoundaryReconstruct] obj=", obj.id,
                     " name=", obj.name,
                     " active=", maskBoundaryPlan.active ? 1 : 0,
                     " passes=", eligibleCount,
                     " first=", maskBoundaryPlan.firstPass,
                     " last=", maskBoundaryPlan.lastPass,
                     " shader=", maskBoundaryPlan.shaderName,
                     " maskSlot=", maskBoundaryPlan.maskSlot,
                     " mask=", maskBoundaryPlan.maskName,
                     " scale=", maskBoundaryPlan.scale,
                     " mainScale=", mainScale,
                     " subrect=", usesSubrectCanvas ? 1 : 0,
                     " motion=", localShaderMotionRtEnabled ? 1 : 0);
        }
    }

    id<MTLTexture> maskBoundaryPingA = nil;
    id<MTLTexture> maskBoundaryPingB = nil;
    id<MTLTexture> nextMaskBoundaryPing = nil;
    id<MTLTexture> maskBoundaryBase = nil;
    auto ensureMaskBoundaryPingTargets = [&]() -> bool {
        if (!maskBoundaryPlan.active) return false;
        if (maskBoundaryPingA && maskBoundaryPingB) return true;
        // The reconstruction's "full" target is the main object RT. Under
        // MetalFX that RT is already object-internal, so the reduced interior
        // must be relative to its PHYSICAL extent instead of independently
        // returning to authored/display density.
        const int lowW = std::max(
            1, (int)std::lround((float)scaledW * maskBoundaryPlan.scale));
        const int lowH = std::max(
            1, (int)std::lround((float)scaledH * maskBoundaryPlan.scale));
        const std::string prefix = "_rt_maskBoundary_" + std::to_string(obj.id) + "_" +
                                   std::to_string(maskBoundaryPlan.firstPass);
        const std::string nameA = prefix + "_a";
        const std::string nameB = prefix + "_b";
        scene.rts.create(nameA);
        scene.rts.create(nameB);
        const RenderTargetExtent extent{
            .physical = {lowW, lowH},
            .logical = {objW, objH},
            .domain = RenderResolutionDomain::MaskCoverage,
            .uniformSemantic = ResolutionUniformSemantic::AuthoredLogical,
            .resolutionEpoch = ctx.resolution.epoch,
        };
        m_rts.configureExtent(nameA, extent);
        m_rts.configureExtent(nameB, extent);
        maskBoundaryPingA = m_rts.getTexture(nameA);
        maskBoundaryPingB = m_rts.getTexture(nameB);
        nextMaskBoundaryPing = maskBoundaryPingA;
        return maskBoundaryPingA && maskBoundaryPingB;
    };
    const auto maskBoundaryPingName = [&](id<MTLTexture> tex) {
        const std::string prefix = "_rt_maskBoundary_" + std::to_string(obj.id) + "_" +
                                   std::to_string(maskBoundaryPlan.firstPass);
        return prefix + ((tex == maskBoundaryPingA) ? "_a" : "_b");
    };
    const auto toggleNextMaskBoundaryPing = [&]() {
        nextMaskBoundaryPing = (nextMaskBoundaryPing == maskBoundaryPingA)
            ? maskBoundaryPingB : maskBoundaryPingA;
    };

    const EffectPassGeometry effGeom{usesSubrectCanvas,
                                     textureSpaceEffectPuppetFinalCandidate,
                                     croppedSize, effectCanvasSize,
                                     visibleOffsetInLogical, effectGuardPadPx};

    // Observation-only precursor to a JND-gated effect-output cache. Probe the
    // fully evaluated material input and the real effect-chain output while the
    // normal chain still renders every frame. The output sample acts as an
    // oracle: it tells us when an input-only reuse decision would have served a
    // perceptually stale cached result. No draw is skipped in this phase.
    bool effectJndProbeInputEncoded = false;
    if (EffectInputJndProbe::requested()) {
        if (!m_effectInputJndProbe) {
            m_effectInputJndProbe = std::make_shared<EffectInputJndProbe>(m_device);
        }

        int probeEffectPasses = 0;
        for (size_t i = 0; i < obj.effectPasses.size(); ++i) {
            const ScenePass& candidate = obj.effectPasses[i];
            if (!scenePassEffectVisible(candidate) || candidate.type == PassType::Swap) continue;
            if (deferredFinalSceneEffectIndex.has_value() &&
                i == *deferredFinalSceneEffectIndex) {
                continue;
            }
            probeEffectPasses += 1;
        }

        if (probeEffectPasses > 0 && m_effectInputJndProbe->ready()) {
            bool probeEligible = true;
            std::string probeRejectReason = "eligible";
            bool probeInputDrivenSafe = true;
            std::string probeModeReason = "input_driven";
            const auto rejectProbe = [&](const char* reason) {
                if (!probeEligible) return;
                probeEligible = false;
                probeRejectReason = reason;
            };
            const auto requireOutputOracle = [&](const char* reason) {
                if (!probeInputDrivenSafe) return;
                probeInputDrivenSafe = false;
                probeModeReason = std::string("output_oracle_") + reason;
            };
            const auto settingMapUsesProperty = [](const auto& settings) {
                for (const auto& [_, setting] : settings) {
                    if (setting && setting->property) return true;
                }
                return false;
            };
            const auto dynamicTextureName = [&](const std::string& name) {
                return name == "previous" ||
                       name == "$mediaThumbnail" ||
                       name == "$mediaPreviousThumbnail" ||
                       isRtName(name) ||
                       scene.videoControls.find(name) != scene.videoControls.end();
            };
            const auto scriptTargetsPass = [&](const ScenePass& pass) {
                for (const auto& script : scene.capturedScripts) {
                    if (script.objId != obj.id) continue;
                    if (pass.effectInstanceId.has_value()) {
                        if (script.effectInstanceId == *pass.effectInstanceId) return true;
                    } else if (script.effectInstanceId < 0) {
                        return true;
                    }
                }
                return false;
            };
            const auto audioTargetsPass = [&](size_t passIndex) {
                return std::any_of(
                    obj.audioConstantBindings.begin(),
                    obj.audioConstantBindings.end(),
                    [&](const auto& binding) {
                        return binding.passIndex == (int)passIndex;
                    });
            };

            if (skipMaterialAndEffects || skipPuppetEffects) rejectProbe("render_skipped");
            if (!current) rejectProbe("missing_input");
            if (current && current.sampleCount != 1) rejectProbe("multisample_input");
            if (current && (current.usage & MTLTextureUsageShaderRead) == 0) {
                rejectProbe("input_not_shader_readable");
            }
            if (!m_we) rejectProbe("we_pipeline_unavailable");
            if (obj.passthrough) rejectProbe("passthrough");
            if (ctx.activeComposeLayer.has_value()) rejectProbe("compose_layer");
            if (usesSubrectCanvas) rejectProbe("subrect_canvas");
            if (obj.textLayer) rejectProbe("text");
            if (obj.puppetController) rejectProbe("puppet");
            if (shapeQuadPointClipVertices.has_value()) rejectProbe("shape_direct");
            if (localShaderMotionRtEnabled) rejectProbe("temporal_motion_output");
            if (maskBoundaryPlan.active) rejectProbe("mask_boundary_reconstruct");
            if (distortionScale < 0.999f) rejectProbe("distortion_scale");

            for (size_t i = 0; probeEligible && i < obj.effectPasses.size(); ++i) {
                const ScenePass& candidate = obj.effectPasses[i];
                if (!scenePassEffectVisible(candidate) || candidate.type == PassType::Swap) continue;
                // The deferred-final pass consumes `current` later during the
                // scene composite and still runs every frame. It is outside
                // the local subgraph whose input/output we are auditing.
                if (deferredFinalSceneEffectIndex.has_value() &&
                    i == *deferredFinalSceneEffectIndex) {
                    continue;
                }
                if (candidate.type != PassType::Material || candidate.shaderName.empty()) {
                    rejectProbe("unsupported_pass_type");
                    break;
                }
                if (candidate.source.has_value()) {
                    rejectProbe("explicit_source");
                    break;
                }
                if (candidate.target.has_value()) {
                    rejectProbe("external_target");
                    break;
                }
                if (m_we->isFramebufferFetchEligible(candidate.shaderName, assets)) {
                    rejectProbe("framebuffer_fetch");
                    break;
                }

                const uint32_t runtimeDependencies =
                    loadShaderRuntimeDependencyMask(candidate.shaderName, assets);
                const uint32_t untrackedRuntimeDependencies =
                    ShaderRuntimeDependencyTime |
                    ShaderRuntimeDependencyFrameTime |
                    ShaderRuntimeDependencyAudio |
                    ShaderRuntimeDependencyPointer;
                if ((runtimeDependencies & untrackedRuntimeDependencies) != 0) {
                    requireOutputOracle("runtime_uniform");
                }
                if (settingMapUsesProperty(candidate.constants) ||
                    settingMapUsesProperty(candidate.overrideConstants) ||
                    (candidate.effectVisible && candidate.effectVisible->property)) {
                    requireOutputOracle("user_property");
                }
                if (!candidate.constantAnimations.empty() ||
                    !candidate.timeStageConstantNames.empty()) {
                    requireOutputOracle("constant_animation");
                }
                if (!candidate.scriptSharedColorBindings.empty() ||
                    scriptTargetsPass(candidate)) {
                    requireOutputOracle("script");
                }
                if (audioTargetsPass(i)) {
                    requireOutputOracle("audio_binding");
                }

                for (const auto& texture : candidate.textures) {
                    const std::string name =
                        effectiveTextureBindingName(texture, &scene.properties);
                    if (!texture.userTexturePropertyName.empty()) {
                        requireOutputOracle("user_texture");
                    }
                    if (dynamicTextureName(name)) {
                        rejectProbe("dynamic_texture");
                        break;
                    }
                }
                for (const auto& [_, name] : candidate.binds) {
                    if (dynamicTextureName(name)) {
                        rejectProbe("dynamic_texture");
                        break;
                    }
                }
            }

            const uint64_t pixelPasses = current
                ? (uint64_t)current.width * (uint64_t)current.height *
                      (uint64_t)probeEffectPasses
                : 0;
            static const uint64_t kMinProbePixelPasses = []() {
                const char* raw = ::getenv("SCENE_EFFECT_JND_PROBE_MIN_MPIXELS");
                if (!raw || !raw[0]) return (uint64_t)1000000;
                char* end = nullptr;
                const double value = std::strtod(raw, &end);
                if (end == raw || !std::isfinite(value)) return (uint64_t)1000000;
                return (uint64_t)std::max(0.0, value * 1000000.0);
            }();
            if (pixelPasses < kMinProbePixelPasses) rejectProbe("below_work_floor");

            m_effectInputJndProbe->noteEligibility(
                obj.id, obj.name, probeEligible, probeInputDrivenSafe,
                probeEligible ? probeModeReason : probeRejectReason,
                probeEffectPasses, pixelPasses);
            if (probeEligible) {
                // The probe creates a compute encoder.  With on-demand
                // object-local boundaries the shared scene render encoder may
                // still be live here (notably on material-cache hits), so end
                // it only when the diagnostic probe will actually run.
                endSceneEncoder(EncoderBreakReason::Probe);
                effectJndProbeInputEncoded = m_effectInputJndProbe->encode(
                    cmd, current, obj.id, obj.name, ctx.frameIndex,
                    EffectInputJndProbe::Stage::Input);
            }
        }
    }

    if (!skipMaterialAndEffects && !skipPuppetEffects &&
        psteRouteEnabled && textureSpaceEffectPuppetFinalCandidate &&
        usePuppetFinalSkinning && !puppetCompactEffectsCommitted && current) {
        const bool staticMaterialSource = [&]() {
            if (pstate.puppetAlbedoRendered || obj.materialPasses.size() != 1 ||
                !baseTexture) {
                return false;
            }
            const ScenePass& material = obj.materialPasses.front();
            if (material.shaderName != "genericimage4" &&
                material.shaderName != "genericimage3" &&
                material.shaderName != "genericimage2" &&
                material.shaderName != "flat") {
                return false;
            }
            if (material.source || material.target || !material.binds.empty() ||
                !material.constantAnimations.empty() ||
                !material.timeStageConstantNames.empty() ||
                !material.scriptSharedColorBindings.empty()) {
                return false;
            }
            for (const auto& binding : material.textures) {
                const std::string name = effectiveTextureBindingName(
                    binding, &scene.properties);
                if (name == "previous" || name == "$mediaThumbnail" ||
                    name == "$mediaPreviousThumbnail" || isRtName(name) ||
                    scene.videoControls.contains(name) ||
                    m_textures.spritesheetInfo(name).has_value()) {
                    return false;
                }
            }
            return true;
        }();
        uint64_t sourceGeneration = 0;
        if (materialPrepassCache.candidate &&
            materialPrepassCache.hash != 0 &&
            current == materialPrepassCache.dst) {
            sourceGeneration = materialPrepassCache.hash;
        } else if (staticMaterialSource) {
            sourceGeneration = fnv1a64(
                baseTextureName.data(), baseTextureName.size());
            const uintptr_t identity =
                reinterpret_cast<uintptr_t>(
                    (__bridge const void*)baseTexture);
            sourceGeneration ^=
                fnv1a64(&identity, sizeof(identity)) +
                0x9e3779b97f4a7c15ull +
                (sourceGeneration << 6) + (sourceGeneration >> 2);
        } else {
            // Unknown content provenance is an exact miss, never a stale hit.
            sourceGeneration = ctx.frameIndex + 1;
        }
        if (sourceGeneration == 0) sourceGeneration = 1;

        PuppetSparseEffectExecutionRequest sparseRequest;
        sparseRequest.plan = puppetSparseEffectPlan;
        sparseRequest.source = current;
        sparseRequest.sourceName = baseTextureName;
        sparseRequest.sourceGeneration = sourceGeneration;
        sparseRequest.objectAlpha = objectAlpha;
        sparseRequest.objectColor = objectColor4;
        sparseRequest.routeEnabled = psteRouteEnabled;
        sparseRequest.hasClipPasses = puppetHasClipPasses;
        sparseRequest.hasDeferredFinalPass =
            deferredFinalSceneEffectIndex.has_value();
        sparseRequest.hasMotionOutput = puecHasMotionDependency;
        sparseRequest.usesSubrectCanvas = usesSubrectCanvas;
        if (puppetSkinning.has_value() && puppetSkinning->boneCount > 0) {
            const size_t boneCount = static_cast<size_t>(
                puppetSkinning->boneCount);
            const size_t requiredFloats = boneCount * 16u;
            if (puppetSkinning->boneMatrices.size() >= requiredFloats &&
                puppetSkinning->previousBoneMatrices.size() >=
                    requiredFloats) {
                sparseRequest.geometryBoneCount =
                    static_cast<uint32_t>(boneCount);
                for (size_t bone = 0; bone < boneCount; ++bone) {
                    const float* currentBone =
                        puppetSkinning->boneMatrices.data() + bone * 16u;
                    const float* previousBone =
                        puppetSkinning->previousBoneMatrices.data() +
                        bone * 16u;
                    if (std::memcmp(currentBone, previousBone,
                                    sizeof(float) * 16u) != 0) {
                        ++sparseRequest.changedBoneCount;
                    }
                }
            }
        }
        puppetSparseResult = executePuppetSparseEffect(
            ctx, obj, cur, sparseRequest);
        adoptPuppetSparseResult();
    }

    if (!skipMaterialAndEffects && !skipPuppetEffects &&
        textureSpaceEffectPuppetFinalCandidate && usePuppetFinalSkinning &&
        !puppetCompactEffectsCommitted && !puppetSparsePrefixCommitted &&
        puecRouteEnabled) {
        PuppetEffectCompactExecutionRequest compactRequest;
        compactRequest.plan = puppetEffectRuntimePlan;
        compactRequest.source = current;
        compactRequest.sourceName =
            currentRtName.empty() ? baseTextureName : currentRtName;
        compactRequest.objectAlpha = objectAlpha;
        compactRequest.objectColor = objectColor4;
        compactRequest.routeEnabled = puecRouteEnabled;
        compactRequest.allowExperimentalCandidate =
            puecExperimentalSettingEnabled;
        compactRequest.hasClipPasses = puppetHasClipPasses;
        compactRequest.hasDeferredFinalPass =
            deferredFinalSceneEffectIndex.has_value();
        compactRequest.hasMotionOutput = puecHasMotionDependency;
        compactRequest.usesSubrectCanvas = usesSubrectCanvas;
        puppetCompactResult = executePuppetEffectCompact(
            ctx, obj, cur, compactRequest);
        adoptPuppetCompactResult();
    }

    if (puppetCompactEffectsCommitted) {
        const bool finalMaterialUsesOnlyPrimaryTexture = [&]() {
            if (obj.materialPasses.size() != 1 ||
                obj.materialPasses.front().shaderName != "genericimage4" ||
                obj.materialPasses.front().source.has_value() ||
                !obj.materialPasses.front().binds.empty()) {
                return false;
            }
            return std::none_of(
                obj.materialPasses.front().textures.begin(),
                obj.materialPasses.front().textures.end(),
                [](const TextureBinding& binding) {
                    return binding.index != 0;
                });
        }();
        if (finalMaterialUsesOnlyPrimaryTexture &&
            envFlag("SCENE_PUEC_DIAGNOSTIC_OVERRIDES", false) &&
            envFlag("SCENE_PUEC_FINAL_UV_VERTEX", false) &&
            puppetSkinning.has_value() && puppetEffectRuntimePlan) {
            std::vector<WESkinVertex> packedVertices =
                puppetSkinning->vertexData();
            bool packedVerticesValid = true;
            const auto& runs =
                puppetEffectRuntimePlan->topology.orderedRuns;
            for (size_t runIndex = 0; runIndex < runs.size(); ++runIndex) {
                if (runIndex >=
                    puppetEffectRuntimePlan->orderedRunToGroup.size()) {
                    packedVerticesValid = false;
                    break;
                }
                const uint32_t groupIndex =
                    puppetEffectRuntimePlan->orderedRunToGroup[runIndex];
                const auto group = std::find_if(
                    puppetEffectRuntimePlan->compact.groups.begin(),
                    puppetEffectRuntimePlan->compact.groups.end(),
                    [&](const PuppetEffectGroup& value) {
                        return value.groupIndex == groupIndex;
                    });
                const auto& run = runs[runIndex];
                const size_t begin = run.indexOffset;
                const size_t end = begin + run.indexCount;
                if (group == puppetEffectRuntimePlan->compact.groups.end() ||
                    end > packedVertices.size()) {
                    packedVerticesValid = false;
                    break;
                }
                const float packedW = static_cast<float>(
                    puppetEffectRuntimePlan->compact.packedWidth);
                const float packedH = static_cast<float>(
                    puppetEffectRuntimePlan->compact.packedHeight);
                const float scaleX =
                    static_cast<float>(puppetEffectRuntimePlan->logicalWidth) /
                    packedW;
                const float scaleY =
                    static_cast<float>(puppetEffectRuntimePlan->logicalHeight) /
                    packedH;
                const float offsetX =
                    static_cast<float>(group->storageRect.minX -
                                       group->sourceFootprint.minX) /
                    packedW;
                const float offsetY =
                    static_cast<float>(group->storageRect.minY -
                                       group->sourceFootprint.minY) /
                    packedH;
                for (size_t vertexIndex = begin; vertexIndex < end;
                     ++vertexIndex) {
                    packedVertices[vertexIndex].u =
                        packedVertices[vertexIndex].u * scaleX + offsetX;
                    packedVertices[vertexIndex].v =
                        packedVertices[vertexIndex].v * scaleY + offsetY;
                }
            }
            if (packedVerticesValid) {
                puppetSkinning->vertices = std::move(packedVertices);
                puppetSkinning->cachedVertices = nullptr;
                puppetCompactFinalUvPrepacked = true;
            }
        }
        partitionFinalPuppetDraw =
            puppetSkinning.has_value() &&
            puppetEffectRuntimePlan != nullptr &&
            puppetEffectRuntimePlan->topology.valid &&
            !puppetEffectRuntimePlan->topology.orderedRuns.empty() &&
            !puppetHasClipPasses;
    }

    if (!skipMaterialAndEffects && !skipPuppetEffects &&
        !puppetCompactEffectsCommitted) {
        Metal::OptionalSignpostScope spEffectPasses(signpostProfile, "image.effect_passes");
    for (size_t effectPassIndex = 0; effectPassIndex < obj.effectPasses.size(); ++effectPassIndex) {
        const auto& pass = obj.effectPasses[effectPassIndex];
        if (puppetSparsePrefixCommitted &&
            effectPassIndex < puppetSparsePrefixEndPassIndex) {
            traceEffectPass(effectPassIndex, pass, "skip",
                            "reason=pste_prefix");
            continue;
        }
        if (!scenePassEffectVisible(pass)) {
            traceEffectPass(effectPassIndex, pass, "skip", "reason=hidden");
            continue;
        }
        if (canBypassNeutralOpacityEffect(obj, effectPassIndex)) {
            traceEffectPass(effectPassIndex, pass, "skip", "reason=certified_identity");
            frameStats.effectIdentitySkips++;
            continue;
        }
        if (deferredFinalSceneEffectIndex.has_value() && effectPassIndex == *deferredFinalSceneEffectIndex) {
            traceEffectPass(effectPassIndex, pass, "skip", "reason=deferred_final");
            continue;
        }
        if (pass.type == PassType::Swap) {
            traceEffectPass(effectPassIndex, pass, "swap");
            // swap：仅改变 pingpong 的下一输出槽位（不渲染）
            cur.mainPing.applySwap();
            continue;
        }
        std::array<id<MTLTexture>, 16> texSlots = {nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
        std::array<std::string, 16> texNames = {"", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""};

        std::optional<MTLScissorRect> passScissor;
        bool passUsesFileMask = false;
        bool passUsesSubrectScissor = false;
        bool passUsesViewportScissor = false;

        // 默认 slot0 = current
        texSlots[0] = current;
        if (!baseTextureName.empty()) {
            // Match the legacy image-effect path: slot0 samples the current RT,
            // but g_Texture0Resolution still tracks the image's authored main texture.
            texNames[0] = baseTextureName;
        }
        const bool distortionEligible =
            !pass.target.has_value() &&
            distortionScale < 0.999f &&
            (pass.shaderName == "effects/waterwaves" || pass.shaderName == "effects/foliagesway") &&
            ensureDistortPingTargets() &&
            nextDistortPing != nil;
        const bool useTextEffectLocalPingForPass =
            textEffectLocalRTActive &&
            !pass.target.has_value() &&
            !distortionEligible &&
            ensureTextEffectPingTargets();
        const bool shapeQuadDirectScenePass =
            shapeQuadPointClipVertices.has_value() &&
            obj.materialPasses.empty() &&
            !pass.target.has_value() &&
            !pass.source.has_value() &&
            passComboEnabled(pass, "DIRECTDRAW") &&
            full != nil;
        const bool useMainPingForPass =
            !pass.target.has_value() &&
            !distortionEligible &&
            !useTextEffectLocalPingForPass &&
            !shapeQuadDirectScenePass;
        std::optional<MainPingWritePlan> mainPingWritePlan =
            useMainPingForPass
                ? std::optional<MainPingWritePlan>(
                      cur.mainPing.prepareImplicitWrite(lazyMainPingSides))
                : std::nullopt;
        id<MTLTexture> mainPingDst =
            mainPingWritePlan ? ensureMainPingWritePlan(*mainPingWritePlan) : nil;
        std::string dstName = pass.target.has_value()
            ? *pass.target
            : (distortionEligible
                ? ((nextDistortPing == distortTexA) ? distortPingA : distortPingB)
                : (useTextEffectLocalPingForPass
                    ? textEffectPingNameFor(nextTextEffectPing)
                    : mainPingName(mainPingWritePlan
                        ? mainPingWritePlan->destination
                        : cur.mainPing.nextSide())));
        maybeApplyTextEffectLocalRTCtx(ctx, obj, cur, pass, effectPassIndex,
                                       localizedEffectTargetAliases, dstName);
        maybeApplyPreciseBlurLocalRTCtx(ctx, obj, cur, pass, effectPassIndex,
                                        localizedEffectTargetAliases, dstName);
        maybeApplyShineLocalRTCtx(ctx, obj, cur, pass, effectPassIndex, shineRTScale,
                                  localizedEffectTargetAliases, dstName);
        id<MTLTexture> dst = pass.target.has_value() ? m_rts.getTexture(dstName)
                                                     : (distortionEligible
                                                         ? nextDistortPing
                                                         : (useTextEffectLocalPingForPass ? nextTextEffectPing : mainPingDst));
        bool maskBoundaryPass =
            maskBoundaryPlan.active &&
            effectPassIndex >= maskBoundaryPlan.firstPass &&
            effectPassIndex <= maskBoundaryPlan.lastPass;
        id<MTLTexture> maskBoundaryFullDst = nil;
        std::string maskBoundaryFullDstName;
        if (maskBoundaryPass) {
            if (!mainPingWritePlan) {
                mainPingWritePlan =
                    cur.mainPing.prepareImplicitWrite(lazyMainPingSides);
            }
            maskBoundaryFullDst = ensureMainPingWritePlan(*mainPingWritePlan);
            if (!maskBoundaryFullDst || !ensureMaskBoundaryPingTargets()) {
                maskBoundaryPlan.active = false;
                maskBoundaryPass = false;
            } else {
                maskBoundaryFullDstName = mainPingName(mainPingWritePlan->destination);
                dst = nextMaskBoundaryPing;
                dstName = maskBoundaryPingName(nextMaskBoundaryPing);
                if (effectPassIndex == maskBoundaryPlan.firstPass) {
                    maskBoundaryBase = current;
                }
            }
        }
        if (shapeQuadDirectScenePass) {
            dst = full;
            dstName = "_rt_FullFrameBuffer";
            if (texSlots[0] == nil) {
                texSlots[0] = full;
                texNames[0] = dstName;
            }
            passScissor = scissorFromClipQuad(*shapeQuadPointClipVertices, dst);
            passUsesViewportScissor = passScissor.has_value();
            writtenRTs.insert((__bridge const void*)dst);
        }
        if (shapeQuadPointClipVertices.has_value() &&
            envFlag("SCENE_SHAPE_DIRECTDRAW_DEBUG", false)) {
            const auto comboValueForDebug = [](const auto& m, const char* key) -> int {
                auto it = m.find(key);
                return it == m.end() ? -1 : it->second;
            };
            sLog.out("[ShapeDirectDraw] obj=", obj.id,
                     " name=", obj.name,
                     " shader=", pass.shaderName,
                     " direct=", shapeQuadDirectScenePass ? 1 : 0,
                     " combo=", comboValueForDebug(pass.combos, "DIRECTDRAW"),
                     " overrideCombo=", comboValueForDebug(pass.overrideCombos, "DIRECTDRAW"),
                     " defaultCombo=", comboValueForDebug(pass.comboDefaults, "DIRECTDRAW"),
                     " full=", (__bridge const void*)full,
                     " dst=", (__bridge const void*)dst,
                     " materialPasses=", (int)obj.materialPasses.size(),
                     " hasTarget=", pass.target.has_value() ? 1 : 0,
                     " hasSource=", pass.source.has_value() ? 1 : 0,
                     " scissor=", passScissor.has_value() ? 1 : 0);
        }
        if (kTextEffectLocalRTTrace && obj.textLayer && textEffectLocalRTActive) {
            sLog.out("[TextEffectLocalRT] effect obj=", obj.id,
                     " pass=", (int)effectPassIndex,
                     " shader=", pass.shaderName,
                     " target=", pass.target.has_value() ? *pass.target : std::string("-"),
                     " useLocalPing=", useTextEffectLocalPingForPass ? 1 : 0,
                     " current=", current ? (int)current.width : 0, "x",
                     current ? (int)current.height : 0,
                     " dstName=", dstName,
                     " dst=", dst ? (int)dst.width : 0, "x", dst ? (int)dst.height : 0);
        }
        {
            Metal::OptionalSignpostScope spEffectBinding(signpostProfile,
                                                         "image.effect_binding");
            resolveEffectPassBindingsCtx(ctx, obj, cur, effGeom, pass, dst, maskSource, enableMaskScissor,
                                         localizedEffectTargetAliases, generatedMasks, generatedAlignedMasks,
                                         texSlots, texNames, passUsesFileMask, passScissor);
            applyLegacyMaskRemap(pass.shaderName, texSlots, texNames);
        }
        if (effectPassTraceObject) {
            std::string bound;
            for (int i = 0; i < 4; ++i) {
                if (!bound.empty()) bound += ",";
                bound += "t" + std::to_string(i) + "=" +
                         (texSlots[i] ? texNames[i] : std::string("<nil>"));
            }
            bound += " ptr0=" + std::to_string((uintptr_t)(__bridge const void*)texSlots[0]);
            bound += " currentPtr=" + std::to_string((uintptr_t)(__bridge const void*)current);
            if (!pass.textures.empty()) {
                bound += " textures=[";
                bool first = true;
                for (const auto& tb : pass.textures) {
                    if (!first) bound += ";";
                    first = false;
                    bound += std::to_string(tb.index) + ":" + tb.name;
                }
                bound += "]";
            }
            if (!pass.binds.empty()) {
                bound += " binds=[";
                bool first = true;
                for (const auto& [slot, name] : pass.binds) {
                    if (!first) bound += ";";
                    first = false;
                    bound += std::to_string(slot) + ":" + name;
                }
                bound += "]";
            }
            bound += " current=" + std::to_string(current ? (int)current.width : 0) + "x" +
                     std::to_string(current ? (int)current.height : 0);
            bound += " dst=" + std::to_string(dst ? (int)dst.width : 0) + "x" +
                     std::to_string(dst ? (int)dst.height : 0);
            traceEffectPass(effectPassIndex, pass, "bound", bound);
        }
        applyEffectPassScissorsCtx(ctx, obj, effGeom, pass, effectPassIndex, dst, dstName,
                                   useAspectFit, kSubrectEffectScissor, kSubrectEffectScissorPadPx,
                                   passScissor, passUsesSubrectScissor, passUsesViewportScissor);

        Metal::ShaderKind kind = Metal::ShaderKind::ImageSample;
        if (pass.type == PassType::Copy) kind = Metal::ShaderKind::Copy;
        else if (!pass.shaderName.empty()) kind = mapShaderName(pass.shaderName);

        // If WE compilation is enabled, most shaders will run through WE path; avoid noisy fallback warnings.

        const auto mask = comboMaskForPass(pass);
        const FragmentUniforms u{timeSeconds, vector_float2{(float)dst.width, (float)dst.height}, sceneMaskFlipYDefaultOn(),
                                 vector_float2{1.0f, 1.0f}, vector_float2{0.0f, 0.0f}};
        auto effectiveBlend = pass.blending;
        if (pass.shaderName == "effects/depthparallax") {
            const char* s = ::getenv("SCENE_WE_SLOT_DEBUG");
            if (s && s[0] == '1') {
                sLog.out("[WE] depthparallax slots prepass obj=", obj.id,
                         " t0=", (__bridge void*)texSlots[0], " name0=", texNames[0],
                         " t1=", (__bridge void*)texSlots[1], " name1=", texNames[1],
                         " t2=", (__bridge void*)texSlots[2], " name2=", texNames[2]);
            }
        }

        const bool isFirstDrawPass = moveFirstBlendToEnd && (drawPassIndex == 0);
        const bool isLastDrawPass = (drawPassIndex == (drawPassCount - 1));
        // Prefer compiling and running output WE GLSL shaders when available.
        const bool canUseWE = (m_we != nullptr) && !pass.shaderName.empty();
        int8_t fbFetchTexSlot = -1;
        id<MTLTexture> framebufferFetchFallbackDst = nil;
        std::string framebufferFetchFallbackDstName;
        const bool profileThisEffectPass = effectPassProfileEnabled();
        const uint32_t effectShaderDependencyMask = profileThisEffectPass
            ? loadShaderRuntimeDependencyMask(pass.shaderName, assets)
            : ShaderRuntimeDependencyNone;
        const bool gpuProfileThisEffectPass = effectPassGpuProfileMatches(obj, pass);
        const auto effectProfileStart = profileThisEffectPass
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};
        bool effectProfileRecorded = false;
        auto recordThisEffectPass = [&](bool fallbackPath) {
            if (!profileThisEffectPass || effectProfileRecorded || !dst) return;
            effectProfileRecorded = true;
            const auto now = std::chrono::steady_clock::now();
            const uint64_t cpuNs = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(now - effectProfileStart).count();
            const MTLScissorRect* scissorPtr = passScissor.has_value() ? &(*passScissor) : nullptr;
            recordEffectPassProfile(obj,
                                    pass,
                                    effectPassIndex,
                                    scene,
                                    dstName,
                                    (int)dst.width,
                                    (int)dst.height,
                                    texSlots,
                                    texNames,
                                    current,
                                    dst,
                                    scissorPtr,
                                    pass.target.has_value(),
                                    distortionEligible,
                                    passUsesFileMask,
                                    fbFetchTexSlot >= 0,
                                    fallbackPath,
                                    effectShaderDependencyMask,
                                    cpuNs);
        };
        bool didDrawWE = false;
        const bool useEffectPassScissor =
            passScissor.has_value() &&
            (enableMaskScissor || passUsesSubrectScissor || passUsesViewportScissor);
        const bool useCopyScissoredEffectPass =
            passScissor.has_value() &&
            (enableMaskScissor ||
             (passUsesSubrectScissor && kSubrectEffectScissorPreserve));
        const bool shapeQuadDirectDrawSceneEffect =
            shapeQuadDirectScenePass && passComboEnabled(pass, "DIRECTDRAW");
        const std::optional<MTLScissorRect> effectDrawScissor =
            useEffectPassScissor ? passScissor : std::nullopt;
        if (canUseWE && kind != Metal::ShaderKind::Copy) {
            std::optional<uint8_t> blendOverride;
            if (isFirstDrawPass && effectiveBlend == WallpaperEngine::Data::Model::BlendingMode_Normal) {
                blendOverride = (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Normal;
            }
            if (shapeQuadDirectDrawSceneEffect) {
                blendOverride = Metal::kWEBlendModeSrcAlphaAdditive;
            }
            if (textureSpaceEffectPuppetFinalCandidate &&
                effectiveBlend == WallpaperEngine::Data::Model::BlendingMode_Translucent) {
                blendOverride = Metal::kWEBlendModeStraightTranslucent;
            }
            std::map<std::string, int> combos;
            {
                Metal::OptionalSignpostScope spEffectCombo(signpostProfile, "image.effect_combo");
                combos = pass.combos;
                if (pass.shaderName == "effects/depthparallax") {
                    const bool slotDebug = []() {
                        const char* s = ::getenv("SCENE_WE_SLOT_DEBUG");
                        return s && s[0] == '1';
                    }();
                    if (slotDebug) {
                        sLog.out("[WE] depthparallax slots(pre) obj=", obj.id,
                                 " t0=", (__bridge void*)texSlots[0], " name0=", texNames[0],
                                 " t1=", (__bridge void*)texSlots[1], " name1=", texNames[1],
                                 " t2=", (__bridge void*)texSlots[2], " name2=", texNames[2],
                                 " combos.MASK=", combos.contains("MASK") ? combos["MASK"] : -1);
                    }
                }
                // Apply overrides
                for (const auto& [k, v] : pass.overrideCombos) combos[k] = v;
                applySamplerComboDefaults(pass.shaderName, texNames, combos);
                // Fallback: infer MASK from presence of slot1 if no sampler combo metadata.
                if (!combos.contains("MASK")) {
                    const int maskSlot = samplerComboSlot(pass.shaderName, "MASK", 1);
                    combos["MASK"] = (maskSlot >= 0 && maskSlot < 16 && texSlots[maskSlot] != nil) ? 1 : 0;
                }
                // Keep some known defaults to match exported scenes.
                if (pass.shaderName == "effects/foliagesway" && !combos.contains("MODE")) combos["MODE"] = 0;
                if (pass.shaderName == "effects/waterwaves" && !combos.contains("TIMEOFFSET")) combos["TIMEOFFSET"] = (texSlots[2] != nil) ? 1 : 0;
                if ((pass.shaderName == "effects/waterwaves") && !combos.contains("PERSPECTIVE")) combos["PERSPECTIVE"] = obj.perspective ? 1 : 0;
                applyForceOpaqueAlphaCombo(pass, texNames, combos, objectAlpha);
                if (currentIsStraightEffectSource &&
                    pass.shaderName == "effects/pulse" &&
                    texSlots[0] == current) {
                    combos["WE_PULSE_SOURCE_STRAIGHT"] = 1;
                }
                if (textureSpaceEffectPuppetFinalCandidate) {
                    combos["WE_FORCE_STRAIGHT_ALPHA_DOMAIN"] = 1;
                }
                if (maskBoundaryPass) {
                    // The certified group restores this same opacity gate once,
                    // at authored resolution, after its final reduced pass.
                    combos["MASK"] = 0;
                }
            }

            // Vertex-displacement effects (foliagesway MODE=1) add pixel-
            // space offsets to a_Position then multiply by the MVP.  To
            // replicate Linux-WE's CImage.cpp:264-style setup, we need:
            //   a_Position ∈ [0, objW] × [0, objH]   (authored pixel)
            //   g_ModelViewProjectionMatrix = ortho(0, objW, 0, objH)
            // Our default effect-pass draw uses a_Position in NDC [-1,+1]
            // with identity MVP, which makes the shader's `* 100.0`
            // pixel displacement add ~8 NDC units → quad flies off-screen
            // except at sines/csines zero-crossings.
            //
            // When triggered, we:
            //   - scale the baseline [-1,+1] fullscreen quad to [0, objW]
            //     via uvScale/uvOffset (misnamed — they scale POSITION)
            //   - pass ortho MVP sized to the AUTHORED object dims (not
            //     the ping-pong's actual pixel dims; the Phase 3.6a 效果
            //     画质 tier can shrink the ping-pong but the displacement
            //     math must stay anchored to authored size to produce
            //     consistent screen-space sway at any tier)
            const bool effectIsVertexDisplacement =
                pass.shaderName == "effects/foliagesway" &&
                combos.count("MODE") && combos.at("MODE") != 0;
            std::optional<vector_float2> vdxPosScale, vdxPosOffset;
            std::optional<glm::mat4> vdxMvp;
            if (effectIsVertexDisplacement) {
                const float authoredW = (float)std::max(1, objW);
                const float authoredH = (float)std::max(1, objH);
                vdxPosScale = vector_float2{authoredW * 0.5f, authoredH * 0.5f};
                vdxPosOffset = vector_float2{authoredW * 0.5f, authoredH * 0.5f};
                vdxMvp = glm::ortho<float>(0.0f, authoredW, 0.0f, authoredH);
	            }
			            id<MTLTexture> shaderMotionDst = nil;
			            id<MTLTexture> shaderMotionCoverageDst = nil;
			            bool shaderMotionOutputUsed = false;
			            bool shaderMotionCoverageOutputUsed = false;
			            bool shaderMotionReactiveOutputUsed = false;
			            bool shaderMotionSkippedZeroIntermediate = false;
			            const bool previousMotionPrefersReactiveMask =
			                currentMotionPrefersReactiveMask;

	            if (useCopyScissoredEffectPass) {
	                if (gpuProfileThisEffectPass) {
	                    recordEffectPassGpuProfileUnavailable(obj, pass, "scissored_multi_encoder_path");
	                }
	                if (effectEnc) {
	                    endEffectEncoder(EncoderBreakReason::ScissorPreserve);
		                    effectEnc = nil;
		                    effectEncDst = nil;
		                    effectEncMotionDst = nil;
		                    effectEncMotionCoverageDst = nil;
		                }
	                auto writeMaskOverride = effectiveWriteMask(pass, isLastDrawPass);
	                if (shapeQuadDirectDrawSceneEffect) {
	                    writeMaskOverride = (MTLColorWriteMask)(MTLColorWriteMaskRed |
	                                                           MTLColorWriteMaskGreen |
	                                                           MTLColorWriteMaskBlue);
	                }
	                std::optional<uint8_t> effectiveOverride = blendOverride;
	                if (!effectiveOverride.has_value()) {
	                    effectiveOverride = (uint8_t)effectiveBlend;
	                }
	                const uint8_t effectBlendMode =
	                    effectiveOverride.has_value() ? *effectiveOverride : (uint8_t)pass.blending;
	                const uint8_t effectSampleCount = (uint8_t)std::max<NSUInteger>(1u, dst.sampleCount);
	                const Metal::WEPipeline* effectPreflight = nullptr;
	                {
	                    std::map<std::string, int> preflightCombosWithLights;
	                    const std::map<std::string, int>* preflightCombosPtr = &combos;
	                    const bool hasSceneLightCombos =
	                        !m_activeSceneLights.pointColor.empty() ||
	                        !m_activeSceneLights.spotColor.empty() ||
	                        !m_activeSceneLights.tubeColor.empty() ||
	                        !m_activeSceneLights.directionalColor.empty();
	                    if (hasSceneLightCombos) {
	                        preflightCombosWithLights = combos;
	                        if (!m_activeSceneLights.pointColor.empty()) {
	                            preflightCombosWithLights["LIGHTS_POINT"] =
	                                (int)m_activeSceneLights.pointColor.size();
	                        }
	                        if (!m_activeSceneLights.spotColor.empty()) {
	                            preflightCombosWithLights["LIGHTS_SPOT"] =
	                                (int)m_activeSceneLights.spotColor.size();
	                        }
	                        if (!m_activeSceneLights.tubeColor.empty()) {
	                            preflightCombosWithLights["LIGHTS_TUBE"] =
	                                (int)m_activeSceneLights.tubeColor.size();
	                        }
	                        if (!m_activeSceneLights.directionalColor.empty()) {
	                            preflightCombosWithLights["LIGHTS_DIRECTIONAL"] =
	                                (int)m_activeSceneLights.directionalColor.size();
	                        }
	                        preflightCombosPtr = &preflightCombosWithLights;
	                    }
	                    if (localShaderMotionRtEnabled &&
	                        !pass.target.has_value() &&
		                        effectSampleCount == 1 &&
		                        !dstName.empty()) {
	                            const Metal::WEPipeline* motionPreflight =
	                                preflightMotionPipeline(pass.shaderName,
	                                                        *preflightCombosPtr,
	                                                        dst,
	                                                        effectBlendMode,
	                                                        writeMaskOverride,
	                                                        -1,
	                                                        effectSampleCount,
	                                                        true,
	                                                        "effect_scissor");
	                            if (motionPreflight &&
	                                skipZeroIntermediateMotion &&
	                                currentMotion == nil &&
	                                motionPreflight->motionOutputPrefersReactiveMask &&
	                                nextMainEffectPassWritesNonReactiveMotion(effectPassIndex)) {
	                                shaderMotionSkippedZeroIntermediate = true;
	                                frameStats.shaderMotionZeroIntermediateSkips++;
	                                if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
	                                    static std::unordered_set<std::string> s_loggedZeroIntermediateSkip;
	                                    const std::string key =
	                                        std::to_string(obj.id) + ":" +
	                                        std::to_string(pass.effectInstanceId.value_or((int)effectPassIndex)) +
	                                        ":" + pass.shaderName;
	                                    if (s_loggedZeroIntermediateSkip.insert(key).second) {
	                                        sLog.out("[WE-Motion] zero_intermediate_skip obj=", obj.id,
	                                                 " name=", obj.name,
	                                                 " shader=", pass.shaderName,
	                                                 " stage=effect_scissor");
	                                    }
	                                }
	                            }
	                            shaderMotionOutputUsed =
	                                motionPreflight != nullptr && !shaderMotionSkippedZeroIntermediate;
	                            if (shaderMotionOutputUsed) {
	                                shaderMotionDst = localMotionTextureForColorTarget(dstName, dst);
	                                if (!shaderMotionDst) {
	                                    shaderMotionOutputUsed = false;
	                                } else {
	                                    if (motionPreflight->writesMotionCoverageOutput) {
	                                        shaderMotionCoverageDst =
	                                            localMotionCoverageTextureForColorTarget(dstName, dst);
	                                        shaderMotionCoverageOutputUsed =
	                                            shaderMotionCoverageDst != nil;
	                                    }
	                                    shaderMotionReactiveOutputUsed =
	                                        motionPreflight->motionOutputPrefersReactiveMask;
	                                    effectPreflight = motionPreflight;
	                                }
	                            }
		                    }
	                    if (!effectPreflight) {
	                        effectPreflight =
	                            m_we->get(pass.shaderName, *preflightCombosPtr, assets,
	                                      dst.pixelFormat, effectBlendMode, writeMaskOverride,
	                                      -1, effectSampleCount);
	                    }
	                }
		                std::array<id<MTLTexture>, 16> copySlots = {texSlots[0], nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};

	                MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
	                rp.colorAttachments[0].texture = dst;
                rp.colorAttachments[0].loadAction = colorLoadActionForDraw(
                    false, false, true, true);
	                rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
	                rp.colorAttachments[0].storeAction = MTLStoreActionStore;

	                endSceneEncoder(EncoderBreakReason::ObjectLocalPasses);
	                id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
	                enc.label = shaderMotionOutputUsed ? @"effectScissorCopyEnc" : @"effectScissorEnc";
	                frameStats.renderEncoders++;
	                frameStats.effectEncoders++;
	                ctx.encoderBoundaryStats.noteLegacyStandalone(
	                    StandaloneEncoderSource::EffectScissor);
	                if (enc) {
	                    ctx.encoderBoundaryStats.noteStandaloneOpen(
	                        StandaloneEncoderSource::EffectScissor);
	                }
	                EncoderBindings scissorBindings;
	                scissorBindings.reset();
	                drawFullscreenIntoEncoder(enc, dst, copySlots, Metal::ShaderKind::Copy, 0, Metal::BlendMode::Disabled, u, std::nullopt, &scissorBindings);
	                if (shaderMotionOutputUsed) {
	                    [enc endEncoding];
	                    if (enc) {
	                        ctx.encoderBoundaryStats.noteStandaloneClose(
	                            StandaloneEncoderSource::EffectScissor);
	                    }

	                    MTLRenderPassDescriptor* motionRp = [MTLRenderPassDescriptor renderPassDescriptor];
	                    motionRp.colorAttachments[0].texture = dst;
	                    motionRp.colorAttachments[0].loadAction = MTLLoadActionLoad;
	                    motionRp.colorAttachments[0].storeAction = MTLStoreActionStore;
		                    motionRp.colorAttachments[1].texture = shaderMotionDst;
		                    motionRp.colorAttachments[1].loadAction = MTLLoadActionClear;
		                    motionRp.colorAttachments[1].storeAction = MTLStoreActionStore;
		                    motionRp.colorAttachments[1].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
		                    if (shaderMotionCoverageOutputUsed && shaderMotionCoverageDst) {
		                        motionRp.colorAttachments[2].texture = shaderMotionCoverageDst;
		                        motionRp.colorAttachments[2].loadAction = MTLLoadActionClear;
		                        motionRp.colorAttachments[2].storeAction = MTLStoreActionStore;
		                        motionRp.colorAttachments[2].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
		                    }
	                    enc = [cmd renderCommandEncoderWithDescriptor:motionRp];
	                    enc.label = @"effectScissorMotionEnc";
	                    frameStats.renderEncoders++;
	                    frameStats.effectEncoders++;
	                    ctx.encoderBoundaryStats.noteLegacyStandalone(
	                        StandaloneEncoderSource::EffectScissor);
	                    if (enc) {
	                        ctx.encoderBoundaryStats.noteStandaloneOpen(
	                            StandaloneEncoderSource::EffectScissor);
	                    }
	                    scissorBindings.reset();
	                }

	                std::array<id<MTLSamplerState>, 16> samplers;
	                {
	                    Metal::OptionalSignpostScope spEffectSampler(signpostProfile, "image.effect_sampler");
	                    samplers = buildSamplerSlots(texNames);
	                }
		                logAutoSwayRemapForPass(pass);
		                {
		                    id<MTLTexture> previousMotionForEffect =
		                        (shaderMotionOutputUsed && currentMotion) ? currentMotion : nil;
		                    Metal::OptionalSignpostScope spEffectDraw(signpostProfile, "image.effect_draw");
		                    didDrawWE = drawWEFullscreenIntoEncoder(enc, assets, scene, pass, dst, texSlots, &texNames, samplers, combos, effectiveOverride, objectAlpha, objectColor4, std::nullopt, std::nullopt, vdxMvp, passScissor, vdxPosScale, vdxPosOffset, WEQuadSpace::Pass, std::nullopt, timeSeconds, &scissorBindings, writeMaskOverride, -1, textureSpaceStrengthScaleForPass(pass), autoSwayPositionScaleForPass(pass), autoSwayPositionOffsetForPass(pass), autoSwayScalarScaleForPass(pass), effectPreflight, shaderMotionOutputUsed, ctx.dtSeconds, previousMotionForEffect, mvp);
		                }
	                [enc endEncoding];
	                if (enc) {
	                    ctx.encoderBoundaryStats.noteStandaloneClose(
	                        StandaloneEncoderSource::EffectScissor);
	                }
            } else {
                std::array<id<MTLSamplerState>, 16> samplers;
                {
                    Metal::OptionalSignpostScope spEffectSampler(signpostProfile, "image.effect_sampler");
                    samplers = buildSamplerSlots(texNames);
                }

                // Framebuffer fetch: if the shader only reads g_Texture0 at
                // the pass-through UV, we can read from [[color(0)]] instead
                // generating a new encoder for the ping-pong switch.
                // Count only an impending color-attachment switch as an
                // opportunity. Each opportunity records exactly one result:
                // applied, or the first existing contract that rejects an
                // in-place framebuffer-fetch draw. This is observation-only:
                // the rendering conjunction is unchanged, while path-specific
                // contracts take attribution priority over generic cursor
                // mismatches.
                auto applyFramebufferFetch = [&]() {
                    framebufferFetchFallbackDst = dst;
                    framebufferFetchFallbackDstName = dstName;
                    dst = effectEncDst;
                    dstName = currentRtName;
                    fbFetchTexSlot = 0;
                };

                if (!ctx.encoderBoundaryStats.enabled) {
                    // Preserve the original short-circuit hot path when
                    // diagnostics are disabled.  In particular, do not run
                    // the rejection-attribution chain or construct optional
                    // state in normal release rendering.
                    if (effectEnc && effectEncDst != nil &&
                        effectEncDst == current &&
                        effectEncDst != dst &&
                        texSlots[0] == current &&
                        !pass.target.has_value() &&
                        !distortionEligible &&
                        !maskBoundaryPass &&
                        !shapeQuadDirectScenePass &&
                        !localShaderMotionRtEnabled &&
                        pass.blending ==
                            WallpaperEngine::Data::Model::BlendingMode_Normal &&
                        m_we->isFramebufferFetchEligible(pass.shaderName, assets)) {
                        applyFramebufferFetch();
                    }
                } else if (effectEnc && effectEncDst != nil && effectEncDst != dst) {
                    ctx.encoderBoundaryStats.noteFramebufferFetchOpportunity();
                    std::optional<FramebufferFetchRejectReason> fetchReject;
                    if (pass.target.has_value()) {
                        fetchReject = FramebufferFetchRejectReason::ExplicitTarget;
                    } else if (distortionEligible) {
                        fetchReject = FramebufferFetchRejectReason::Distortion;
                    } else if (maskBoundaryPass) {
                        fetchReject = FramebufferFetchRejectReason::MaskBoundary;
                    } else if (shapeQuadDirectScenePass) {
                        fetchReject = FramebufferFetchRejectReason::ShapeDirect;
                    } else if (localShaderMotionRtEnabled) {
                        fetchReject = FramebufferFetchRejectReason::MotionOutput;
                    } else if (pass.blending !=
                               WallpaperEngine::Data::Model::BlendingMode_Normal) {
                        fetchReject = FramebufferFetchRejectReason::BlendMode;
                    } else if (effectEncDst != current) {
                        fetchReject = FramebufferFetchRejectReason::CurrentAttachment;
                    } else if (texSlots[0] != current) {
                        fetchReject = FramebufferFetchRejectReason::SourceBinding;
                    } else if (!m_we->isFramebufferFetchEligible(pass.shaderName, assets)) {
                        fetchReject = FramebufferFetchRejectReason::ShaderIneligible;
                    }

                    if (fetchReject.has_value()) {
                        ctx.encoderBoundaryStats.noteFramebufferFetchReject(*fetchReject);
                    } else {
                        ctx.encoderBoundaryStats.noteFramebufferFetchApplied();
                        applyFramebufferFetch();
                    }
                }

                auto writeMaskOverride = effectiveWriteMask(pass, isLastDrawPass);
                if (shapeQuadDirectDrawSceneEffect) {
                    writeMaskOverride = (MTLColorWriteMask)(MTLColorWriteMaskRed |
                                                           MTLColorWriteMaskGreen |
                                                           MTLColorWriteMaskBlue);
                }
                std::optional<uint8_t> effectiveOverride = blendOverride;
                if (!effectiveOverride.has_value()) {
                    effectiveOverride = (uint8_t)effectiveBlend;
                }
                const uint8_t effectBlendMode =
                    effectiveOverride.has_value() ? *effectiveOverride : (uint8_t)pass.blending;
	                const uint8_t effectSampleCount = (uint8_t)std::max<NSUInteger>(1u, dst.sampleCount);
	                const Metal::WEPipeline* effectPreflight = nullptr;
	                const Metal::WEPipeline* motionPreflight = nullptr;
	                {
	                    Metal::OptionalSignpostScope spEffectPreflight(signpostProfile, "image.effect_preflight");
	                    if (m_we) {
                        const bool hasSceneLightCombos =
                            !m_activeSceneLights.pointColor.empty() ||
                            !m_activeSceneLights.spotColor.empty() ||
                            !m_activeSceneLights.tubeColor.empty() ||
                            !m_activeSceneLights.directionalColor.empty();
                        std::map<std::string, int> preflightCombosWithLights;
                        const std::map<std::string, int>* preflightCombosPtr = &combos;
                        if (hasSceneLightCombos) {
                            preflightCombosWithLights = combos;
                            if (!m_activeSceneLights.pointColor.empty()) {
                                preflightCombosWithLights["LIGHTS_POINT"] = (int)m_activeSceneLights.pointColor.size();
                            }
                            if (!m_activeSceneLights.spotColor.empty()) {
                                preflightCombosWithLights["LIGHTS_SPOT"] = (int)m_activeSceneLights.spotColor.size();
                            }
                            if (!m_activeSceneLights.tubeColor.empty()) {
                                preflightCombosWithLights["LIGHTS_TUBE"] = (int)m_activeSceneLights.tubeColor.size();
                            }
		                            if (!m_activeSceneLights.directionalColor.empty()) {
		                                preflightCombosWithLights["LIGHTS_DIRECTIONAL"] = (int)m_activeSceneLights.directionalColor.size();
		                            }
		                            preflightCombosPtr = &preflightCombosWithLights;
		                        }
				                        if (localShaderMotionRtEnabled &&
				                            !pass.target.has_value() &&
			                            fbFetchTexSlot < 0 &&
			                            effectSampleCount == 1 &&
			                            dstName.size() > 0) {
			                            motionPreflight =
			                                preflightMotionPipeline(pass.shaderName,
			                                                        *preflightCombosPtr,
			                                                        dst,
			                                                        effectBlendMode,
			                                                        writeMaskOverride,
			                                                        fbFetchTexSlot,
			                                                        effectSampleCount,
			                                                        true,
			                                                        "effect");
			                            if (motionPreflight &&
			                                skipZeroIntermediateMotion &&
			                                currentMotion == nil &&
			                                motionPreflight->motionOutputPrefersReactiveMask &&
			                                nextMainEffectPassWritesNonReactiveMotion(effectPassIndex)) {
			                                shaderMotionSkippedZeroIntermediate = true;
			                                frameStats.shaderMotionZeroIntermediateSkips++;
			                                if (envFlag("SCENE_SHADER_MOTION_TRACE", false)) {
			                                    static std::unordered_set<std::string> s_loggedZeroIntermediateSkip;
			                                    const std::string key =
			                                        std::to_string(obj.id) + ":" +
			                                        std::to_string(pass.effectInstanceId.value_or((int)effectPassIndex)) +
			                                        ":" + pass.shaderName;
			                                    if (s_loggedZeroIntermediateSkip.insert(key).second) {
			                                        sLog.out("[WE-Motion] zero_intermediate_skip obj=", obj.id,
			                                                 " name=", obj.name,
			                                                 " shader=", pass.shaderName,
			                                                 " stage=effect");
			                                    }
			                                }
			                            }
			                            if (motionPreflight && !shaderMotionSkippedZeroIntermediate) {
			                                shaderMotionDst = localMotionTextureForColorTarget(dstName, dst);
			                                if (shaderMotionDst &&
			                                    motionPreflight->writesMotionCoverageOutput) {
			                                    shaderMotionCoverageDst =
			                                        localMotionCoverageTextureForColorTarget(dstName, dst);
			                                }
			                            }
			                        }
			                        if (motionPreflight && shaderMotionDst &&
			                            motionPreflight->ok && motionPreflight->pso &&
			                            motionPreflight->writesMotionOutput) {
				                            effectPreflight = motionPreflight;
				                            shaderMotionOutputUsed = true;
				                            shaderMotionCoverageOutputUsed =
				                                shaderMotionCoverageDst != nil &&
				                                motionPreflight->writesMotionCoverageOutput;
				                            shaderMotionReactiveOutputUsed =
				                                motionPreflight->motionOutputPrefersReactiveMask;
	                                        if (!shaderMotionCoverageOutputUsed) {
	                                            shaderMotionCoverageDst = nil;
	                                        }
				                        } else {
			                            shaderMotionDst = nil;
			                            shaderMotionCoverageDst = nil;
			                            effectPreflight = m_we->get(pass.shaderName, *preflightCombosPtr, assets,
		                                                        dst.pixelFormat, effectBlendMode, writeMaskOverride,
	                                                        fbFetchTexSlot, effectSampleCount);
	                        }
	                    }
	                }

	                id<MTLCounterSampleBuffer> effectGpuSampleBuffer = nil;
	                if (gpuProfileThisEffectPass) {
	                    // A targeted counter sample owns one encoder so its
	                    // stage-boundary timestamps do not include neighboring
	                    // effect draws. This topology change exists only under
	                    // SCENE_EFFECT_GPU_PROFILE and never affects production.
	                    if (effectEnc) {
	                        endEffectEncoder(EncoderBreakReason::Probe);
	                        effectEnc = nil;
	                        effectEncDst = nil;
	                        effectEncMotionDst = nil;
	                        effectEncMotionCoverageDst = nil;
	                        effectBindings.reset();
	                    }
	                    effectGpuSampleBuffer =
	                        makeEffectPassGpuSampleBuffer(m_device, obj, pass);
	                }

		                if (!effectEnc ||
		                    effectEncDst != dst ||
		                    effectEncMotionDst != shaderMotionDst ||
		                    effectEncMotionCoverageDst != shaderMotionCoverageDst) {
	                    Metal::OptionalSignpostScope spEffectEncoder(signpostProfile, "image.effect_encoder");
	                    if (effectEnc) {
                            const EncoderBreakReason reason = effectEncDst != dst
                                ? EncoderBreakReason::ColorAttachment
                                : EncoderBreakReason::MrtAttachments;
                            endEffectEncoder(reason);
                        }
		                    effectEncDst = dst;
		                    effectEncMotionDst = shaderMotionDst;
		                    effectEncMotionCoverageDst = shaderMotionCoverageDst;
	                    const bool dstWritten = writtenRTs.contains((__bridge const void*)dst);
	                    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = dst;
                    const auto vec2IsIdentity = [](std::optional<vector_float2> v, float x, float y) {
                        return !v.has_value() || (v->x == x && v->y == y);
                    };
                    const bool fullOverwriteNoDiscard =
                        scissorCoversTarget(effectDrawScissor, dst.width, dst.height) &&
                        vec2IsIdentity(vdxPosScale, 1.0f, 1.0f) &&
                        vec2IsIdentity(vdxPosOffset, 0.0f, 0.0f) &&
                        effectPreflight && !effectPreflight->fragmentMayDiscard;
                    const bool needsBlendLoad =
                        effectBlendMode == (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent ||
                        effectBlendMode == (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Additive ||
                        effectBlendMode == Metal::kWEBlendModeSrcAlphaAdditive;
                    rp.colorAttachments[0].loadAction = colorLoadActionForDraw(
                        dstWritten, needsBlendLoad, !dstWritten, fullOverwriteNoDiscard);
	                    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
	                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
		                    if (shaderMotionOutputUsed && shaderMotionDst) {
		                        rp.colorAttachments[1].texture = shaderMotionDst;
		                        rp.colorAttachments[1].loadAction = MTLLoadActionClear;
		                        rp.colorAttachments[1].storeAction = MTLStoreActionStore;
		                        rp.colorAttachments[1].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
		                    }
		                    if (shaderMotionCoverageOutputUsed && shaderMotionCoverageDst) {
		                        rp.colorAttachments[2].texture = shaderMotionCoverageDst;
		                        rp.colorAttachments[2].loadAction = MTLLoadActionClear;
		                        rp.colorAttachments[2].storeAction = MTLStoreActionStore;
		                        rp.colorAttachments[2].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
		                    }
	                    attachEffectPassGpuSamples(rp, effectGpuSampleBuffer);
	                    endSceneEncoder(EncoderBreakReason::ObjectLocalPasses);
	                    effectEnc = [cmd renderCommandEncoderWithDescriptor:rp];
                    effectEnc.label = @"effectEnc";
                    effectBindings.reset();
                    frameStats.renderEncoders++;
                    frameStats.effectEncoders++;
                    if (effectEnc) {
                        ctx.encoderBoundaryStats.noteOpen(TrackedEncoderKind::Effect);
                    }
                }

	                logAutoSwayRemapForPass(pass);
		                {
			                    id<MTLTexture> previousMotionForEffect =
			                        (shaderMotionOutputUsed && currentMotion) ? currentMotion : nil;
			                    Metal::OptionalSignpostScope spEffectDraw(signpostProfile, "image.effect_draw");
			                    didDrawWE = drawWEFullscreenIntoEncoder(effectEnc, assets, scene, pass, dst, texSlots, &texNames, samplers, combos, effectiveOverride, objectAlpha, objectColor4, std::nullopt, std::nullopt, vdxMvp, effectDrawScissor, vdxPosScale, vdxPosOffset, shapeQuadDirectScenePass ? WEQuadSpace::Scene : WEQuadSpace::Pass, shapeQuadDirectScenePass ? shapeQuadPointClipVertices : std::nullopt, timeSeconds, &effectBindings, writeMaskOverride, fbFetchTexSlot, textureSpaceStrengthScaleForPass(pass), autoSwayPositionScaleForPass(pass), autoSwayPositionOffsetForPass(pass), autoSwayScalarScaleForPass(pass), effectPreflight, shaderMotionOutputUsed, ctx.dtSeconds, previousMotionForEffect, mvp);
			                }
	                if (effectGpuSampleBuffer && effectEnc) {
	                    endEffectEncoder(EncoderBreakReason::Probe);
	                    effectEnc = nil;
	                    effectEncDst = nil;
	                    effectEncMotionDst = nil;
	                    effectEncMotionCoverageDst = nil;
	                    effectBindings.reset();
	                    scheduleEffectPassGpuProfile(cmd, effectGpuSampleBuffer,
	                                                 obj, pass, dstName);
	                }
	            }

		            if (didDrawWE && shaderMotionOutputUsed && shaderMotionDst && !pass.target.has_value()) {
		                if (effectEnc) {
		                    endEffectEncoder(EncoderBreakReason::ReadAfterWrite);
	                    effectEnc = nil;
	                    effectEncDst = nil;
	                    effectEncMotionDst = nil;
	                    effectEncMotionCoverageDst = nil;
	                    effectBindings.reset();
		                }
			                if (shaderMotionCoverageOutputUsed && shaderMotionCoverageDst) {
			                    scheduleCoverageDump(cmd, shaderMotionCoverageDst, "effect_coverage_target");
			                }
		            }

	            if (didDrawWE && pass.shaderName == "effects/depthparallax" && probeDepthParallaxEnabled()) {
	                if (effectEnc) {
                    endEffectEncoder(EncoderBreakReason::Probe);
	                    effectEnc = nil;
	                    effectEncDst = nil;
	                    effectEncMotionDst = nil;
	                    effectEncMotionCoverageDst = nil;
	                }
                writtenRTs.insert((__bridge const void*)dst);
                scheduleTextureProbe(cmd, m_device, texSlots[0], "depthparallax.in0",
                                     (int)(texSlots[0].width / 2), (int)(texSlots[0].height / 2));
                scheduleTextureProbe(cmd, m_device, texSlots[1], "depthparallax.depth",
                                     (int)(texSlots[1].width / 2), (int)(texSlots[1].height / 2));
                scheduleTextureProbe(cmd, m_device, dst, "depthparallax.out",
                                     (int)(dst.width / 2), (int)(dst.height / 2));
            }

            if (didDrawWE) {
                if (dumpObjectRt) {
                    if (effectEnc) {
                        endEffectEncoder(EncoderBreakReason::Debug);
                        effectEnc = nil;
                        effectEncDst = nil;
                        effectEncMotionDst = nil;
                        effectEncMotionCoverageDst = nil;
                        effectBindings.reset();
                    }
                    std::ostringstream stage;
                    stage << "effect" << effectPassIndex << "_" << pass.shaderName;
                    dumpObjectRtTexture(dst, stage.str());
                }
                recordThisEffectPass(false);
                if (debugEffectMaskGreen && effectEnc) {
                    endEffectEncoder(EncoderBreakReason::Debug);
		                    effectEnc = nil;
	                    effectEncDst = nil;
	                    effectEncMotionDst = nil;
	                    effectEncMotionCoverageDst = nil;
	                    effectBindings.reset();
                }
                drawEffectMaskDebugOverlay(dst, pass, texSlots, &combos, passScissor);
                if (shapeQuadDirectScenePass) {
                    if (effectEnc) {
                        endEffectEncoder(EncoderBreakReason::ScopeComplete);
                        effectEnc = nil;
                        effectEncDst = nil;
                        effectEncMotionDst = nil;
                        effectEncMotionCoverageDst = nil;
                        effectBindings.reset();
                    }
                    writtenRTs.insert((__bridge const void*)dst);
                    m_activePuppetSkinning = nullptr;
                    return;
                }
                // "previous" bind in later passes refers to the main image-layer
                // ping-pong state.  Explicit-target passes (e.g. godrays' writes to
                // _rt_HalfCompoBuffer{1,2}) are scratch work and must NOT shadow
                // the true previous state.  Only update `current` when this pass
                // writes back to the main ping-pong.
	                if (!pass.target.has_value()) {
                        if (maskBoundaryPass) {
                            currentIsStraightEffectSource = false;
                            currentMotion = nil;
                            currentMotionCoverage = nil;
                            currentMotionPrefersReactiveMask = false;
                            if (effectPassIndex == maskBoundaryPlan.lastPass) {
                                if (effectEnc) {
                                    endEffectEncoder(EncoderBreakReason::MaskBoundary);
                                    effectEnc = nil;
                                    effectEncDst = nil;
                                    effectEncMotionDst = nil;
                                    effectEncMotionCoverageDst = nil;
                                    effectBindings.reset();
                                }
                                endSceneEncoder(EncoderBreakReason::MaskBoundary);
                                std::string alignedMaskName;
                                id<MTLTexture> fullResolutionMask =
                                    alignedMaskTextureForObject(maskBoundaryPlan.maskName,
                                                                maskBoundaryPlan.fileMask,
                                                                maskBoundaryFullDst,
                                                                &alignedMaskName);
                                if (maskBoundaryBase && dst && fullResolutionMask && maskBoundaryFullDst) {
                                    std::array<id<MTLTexture>, 16> reconstructSlots = {
                                        maskBoundaryBase, dst, fullResolutionMask,
                                        nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil
                                    };
                                    const FragmentUniforms reconstructUniforms{
                                        timeSeconds,
                                        vector_float2{(float)maskBoundaryFullDst.width,
                                                      (float)maskBoundaryFullDst.height},
                                        0.0f,
                                        vector_float2{1.0f, 1.0f},
                                        vector_float2{0.0f, 0.0f}
                                    };
                                    const bool reconstructed = drawFullscreen(
                                        cmd, maskBoundaryFullDst, reconstructSlots,
                                        Metal::ShaderKind::MaskedEffectReconstruct, 0,
                                        Metal::BlendMode::Disabled, reconstructUniforms,
                                        std::nullopt, false, true,
                                        std::optional<MTLClearColor>(
                                            MTLClearColorMake(0.0, 0.0, 0.0, 0.0)),
                                        "maskedEffectBoundaryReconstruct",
                                        &ctx.encoderBoundaryStats,
                                        StandaloneEncoderSource::Mask);
                                    if (reconstructed) {
                                        frameStats.renderEncoders++;
                                        frameStats.effectEncoders++;
                                        ctx.encoderBoundaryStats.noteLegacyStandalone(
                                            StandaloneEncoderSource::Mask);
                                        writtenRTs.insert((__bridge const void*)maskBoundaryFullDst);
                                        current = maskBoundaryFullDst;
                                        currentRtName = maskBoundaryFullDstName;
                                        if (mainPingWritePlan &&
                                            maskBoundaryFullDst ==
                                                mainPingTexture(mainPingWritePlan->destination)) {
                                            commitMainPingWrite(*mainPingWritePlan, pass);
                                        } else {
                                            sLog.error("[MainPingCursor] invalid mask write commit obj=", obj.id,
                                                       " shader=", pass.shaderName);
                                        }
                                        if (kMaskBoundaryReconstructTrace) {
                                            sLog.out("[MaskBoundaryReconstruct] draw obj=", obj.id,
                                                     " pass=", effectPassIndex,
                                                     " low=", (int)dst.width, "x", (int)dst.height,
                                                     " full=", (int)maskBoundaryFullDst.width, "x",
                                                     (int)maskBoundaryFullDst.height,
                                                     " alignedMask=", alignedMaskName.empty()
                                                         ? maskBoundaryPlan.maskName : alignedMaskName);
                                        }
                                        if (dumpObjectRt) {
                                            dumpObjectRtTexture(current, "mask_boundary_reconstruct");
                                        }
                                    } else {
                                        current = dst;
                                        currentRtName = dstName;
                                        sLog.error("[MaskBoundaryReconstruct] draw failed obj=",
                                                   obj.id, " pass=", effectPassIndex);
                                    }
                                } else {
                                    // The plan preloads every resource, so this is a
                                    // defensive diagnostic rather than a supported
                                    // degraded path. Keep the low result visible for
                                    // debugging instead of silently sampling nil.
                                    current = dst;
                                    currentRtName = dstName;
                                    sLog.error("[MaskBoundaryReconstruct] missing reconstruction resource obj=",
                                               obj.id, " pass=", effectPassIndex);
                                }
                            } else {
                                current = dst;
                                currentRtName = dstName;
                                toggleNextMaskBoundaryPing();
                            }
                        } else {
	                        current = dst;
	                        currentRtName = dstName;
                            currentIsStraightEffectSource = false;
	                        if (shaderMotionSkippedZeroIntermediate) {
	                            currentMotion = nil;
	                            currentMotionCoverage = nil;
	                            currentMotionPrefersReactiveMask = true;
	                        } else {
	                            currentMotion = (shaderMotionOutputUsed && shaderMotionDst) ? shaderMotionDst : nil;
	                            currentMotionCoverage = (shaderMotionOutputUsed && shaderMotionDst)
	                                ? (shaderMotionCoverageDst ? shaderMotionCoverageDst : dst)
	                                : nil;
	                            currentMotionPrefersReactiveMask =
	                                (shaderMotionOutputUsed && shaderMotionDst) &&
	                                (shaderMotionReactiveOutputUsed ||
	                                 previousMotionPrefersReactiveMask);
	                        }
	                        if (fbFetchTexSlot < 0) {
	                            if (distortionEligible) toggleNextDistortPing();
	                            else if (useTextEffectLocalPingForPass) toggleNextTextEffectPing();
	                            else if (mainPingWritePlan && mainPingDst && dst == mainPingDst)
	                                commitMainPingWrite(*mainPingWritePlan, pass);
	                            else sLog.error("[MainPingCursor] invalid effect write commit obj=", obj.id,
	                                            " shader=", pass.shaderName);
	                        }
                        }
                }
                if (!pass.auxiliary) drawPassIndex++;
                continue;
            }
        }

        // A framebuffer-fetch pipeline is allowed to read and write the same
        // attachment, but the native fallback shader is not. If WE pipeline
        // creation or encoding fails, restore the original ping-pong target
        // before entering the fallback path. This also keeps cursor commits
        // tied to the texture that was actually written.
        if (!didDrawWE && fbFetchTexSlot >= 0) {
            if (framebufferFetchFallbackDst) {
                dst = framebufferFetchFallbackDst;
                dstName = framebufferFetchFallbackDstName;
            } else {
                sLog.error("[FramebufferFetch] missing fallback destination obj=", obj.id,
                           " shader=", pass.shaderName, "; preserving current output");
                traceEffectPass(effectPassIndex, pass, "skip",
                                "reason=framebuffer_fetch_fallback_unavailable");
                // The only remaining destination is also texSlots[0]. Native
                // fallback would therefore sample from and render into the
                // same texture, which Metal forbids. Preserve the last valid
                // output and leave the main cursor uncommitted.
                drawPassIndex++;
                continue;
            }
            fbFetchTexSlot = -1;
        }

        // Legacy mask scissor must preserve pixels outside the mask, so copy
        // slot0 first and overwrite only the scissored region. Subrect scissor
        // normally skips this full-RT copy because the outer logical canvas is
        // not composited; SCENE_EFFECT_SUBRECT_SCISSOR_PRESERVE can opt back in.
        if (gpuProfileThisEffectPass) {
            recordEffectPassGpuProfileUnavailable(obj, pass, "fallback_path");
        }
        drawEffectPassFallbackCtx(ctx, cur, useCopyScissoredEffectPass, kind, dst, texSlots,
                                  mask, u, isFirstDrawPass, effectiveBlend, passScissor,
                                  effectDrawScissor);
        recordThisEffectPass(true);

        const bool fallbackWritesPlannedMain =
            mainPingWritePlan.has_value() &&
            !maskBoundaryPass &&
            fbFetchTexSlot < 0 &&
            mainPingDst != nil &&
            dst == mainPingDst;
        finalizeEffectPassDrawCtx(ctx, obj, cur, pass, dst, dstName, texSlots, passScissor,
                                  distortionEligible && !maskBoundaryPass,
                                  useTextEffectLocalPingForPass && !maskBoundaryPass,
                                  fbFetchTexSlot >= 0,
                                  fallbackWritesPlannedMain ? &(*mainPingWritePlan) : nullptr,
                                  debugEffectMaskGreen);
        if (maskBoundaryPass &&
            effectPassIndex < maskBoundaryPlan.lastPass &&
            !pass.target.has_value()) {
            toggleNextMaskBoundaryPing();
        }
        if (!pass.target.has_value()) {
            currentIsStraightEffectSource = false;
        }
    }

    if (effectEnc) {
        endEffectEncoder(EncoderBreakReason::ScopeComplete);
	        effectEnc = nil;
	        effectEncDst = nil;
	        effectEncMotionDst = nil;
	        effectEncMotionCoverageDst = nil;
	        effectBindings.reset();
    }
    } // end if (!skipMaterialAndEffects)

    if (effectJndProbeInputEncoded && current && m_effectInputJndProbe) {
        m_effectInputJndProbe->encode(
            cmd, current, obj.id, obj.name, ctx.frameIndex,
            EffectInputJndProbe::Stage::Output);
    }

    spImageStage.emplace(signpostProfile, "image.final_composite");

    // 3) 最终：把 object 的 current 写回 scene 的 _rt_FullFrameBuffer
    // Match CImage::setupPasses/render: hidden image layers still execute
    // their local material/effect chain so other effects can sample their
    // _rt_imageLayerComposite_* dependency, but the final scene composite is
    // suppressed. lost_cat's layered Clouds pass depends on an invisible
    // 4x4 solidlayer for exactly this purpose.
    const bool layerCompositeSourceObject = imageLayerCompositeSource;
    auto stashLayerCompositeSource = [&]() {
        if (!layerCompositeSourceObject || !current || !m_we) return;
        if (currentRtName == pingA) {
            if (dumpObjectRt) {
                dumpObjectRtTexture(current, "layer_source");
            }
            return;
        }
        id<MTLTexture> layerSourceA = ensureMainPingSide(MainPingSide::A);
        if (!layerSourceA) return;

        ScenePass copyPass;
        copyPass.shaderName = "genericimage2";
        copyPass.type = PassType::Material;
        copyPass.blending = WallpaperEngine::Data::Model::BlendingMode_Normal;

        std::array<id<MTLTexture>, 16> sourceSlots = {
            current, nil, nil, nil, nil, nil, nil, nil,
            nil, nil, nil, nil, nil, nil, nil, nil
        };
        std::array<std::string, 16> sourceNames = {
            currentRtName.empty() ? baseTextureName : currentRtName,
            "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""
        };
        const auto sourceSamplers = buildSamplerSlots(sourceNames);
        std::map<std::string, int> sourceCombos;

        endSceneEncoder(EncoderBreakReason::ReadAfterWrite);
        const bool drewSource = drawWEFullscreen(
            cmd, assets, scene, copyPass, layerSourceA,
            sourceSlots, &sourceNames, sourceSamplers, sourceCombos,
            std::optional<uint8_t>((uint8_t)WallpaperEngine::Data::Model::BlendingMode_Normal),
            objectAlpha, objectColor4,
            std::nullopt, std::nullopt, std::nullopt,
            std::nullopt, std::nullopt, std::nullopt,
            WEQuadSpace::Copy, std::nullopt,
            false, true, timeSeconds,
            &ctx.encoderBoundaryStats, StandaloneEncoderSource::Compose,
            std::optional<MTLClearColor>(MTLClearColorMake(0.0, 0.0, 0.0, 0.0)));
        if (!drewSource) return;

        frameStats.renderEncoders++;
        frameStats.materialEncoders++;
        ctx.encoderBoundaryStats.noteLegacyStandalone(
            StandaloneEncoderSource::Compose);
        writtenRTs.insert((__bridge const void*)layerSourceA);
        current = layerSourceA;
        currentRtName = pingA;
        if (dumpObjectRt) {
            dumpObjectRtTexture(current, "layer_source");
        }
    };

    const bool fullyTransparentSceneComposite =
        std::isfinite(objectAlpha) && objectAlpha <= 0.000001f;
    if (!compositeToScene || !isVisible || !current || fullyTransparentSceneComposite) {
        if (layerCompositeSourceTrace) {
            sLog.out("[LayerCompositeSource] final_skip obj=", obj.id,
                     " visible=", isVisible ? 1 : 0,
                     " alpha=", objectAlpha,
                     " current=", current ? 1 : 0,
                     " currentRt=", currentRtName);
        }
        if (current && (!compositeToScene || !isVisible || fullyTransparentSceneComposite)) {
            stashLayerCompositeSource();
        }
        m_activePuppetSkinning = nullptr;
        return;
    }
    // Linux CImage: if colorBlendMode > 0, do a special passthrough pass with BLENDMODE using _rt_FullFrameBuffer.
    bool wroteFull = false;
    const auto currentTextureCanDeferColorBlend = [&]() {
        if (!current) return false;
        if (currentRtName.empty()) return true;
        return currentRtName == pingA || currentRtName == pingB ||
               currentRtName == distortPingA || currentRtName == distortPingB;
    };
    const bool canBatchColorBlendComposite =
        obj.colorBlendMode > 0 &&
        m_we &&
        current &&
        fullCompositeScissor.has_value() &&
        currentTextureCanDeferColorBlend();

    if (deferComposeSceneComposites && obj.colorBlendMode > 0) {
        flushComposeDeferredSceneCompositesCtx(ctx);
    }

    if (canBatchColorBlendComposite) {
        if (pendingColorBlendBatchUnionScissor.has_value() &&
            scissorRectsOverlap(*pendingColorBlendBatchUnionScissor, *fullCompositeScissor)) {
            flushPendingColorBlendBatch();
        }

        PendingColorBlendComposite pending;
        pending.current = current;
        pending.objectAlpha = objectAlpha;
        pending.objectColor4 = objectColor4;
        pending.clipQuadVertices = clipQuadVertices;
        pending.scissor = fullCompositeScissor;
        pending.colorBlendMode = obj.colorBlendMode;
        pendingColorBlendBatch.push_back(std::move(pending));
        pendingColorBlendBatchUnionScissor = pendingColorBlendBatchUnionScissor.has_value()
            ? std::optional<MTLScissorRect>(unionScissorRects(*pendingColorBlendBatchUnionScissor, *fullCompositeScissor))
            : fullCompositeScissor;
        if (objectMotionGeometryIndex.has_value()) {
            // The material/effect chain has already baked object alpha into
            // this object-local ping texture (the batch flush deliberately
            // passes objectAlpha=1). genericimage3 changes RGB blend semantics,
            // but its visible contribution is still gated by source alpha and
            // the remaining color-alpha factor.
            (void)registerObjectMotionCoverageCtx(
                ctx,
                obj.id,
                *objectMotionGeometryIndex,
                current,
                clipQuadVertices,
                objectColor4.a);
        }
        return;
    }

    flushPendingColorBlendBatch();

    if (obj.colorBlendMode > 0 && m_we) {
        if (objectMotionGeometryIndex.has_value() && current != nil) {
            pendingObjectMotionCoverageTexture = current;
            pendingObjectMotionCoverageQuad = clipQuadVertices;
            pendingObjectMotionCoverageAlphaScale = objectColor4.a;
            pendingObjectMotionCoverageExact = true;
        }
        ScenePass blendPass;
        blendPass.shaderName = "genericimage3";
        blendPass.type = PassType::Material;
        blendPass.blending = WallpaperEngine::Data::Model::BlendingMode_Normal; // shader does blending, pipeline overwrites
        glm::vec4 passthroughColor4 = objectColor4;
        // The colorBlend/effectpassthrough pass composites the already-rendered
        // image/effect RT back onto the scene. Its RGB must not tint that RT a
        // second time; audio oscilloscope effects often render bright lines
        // from otherwise dark solid layers into the local RT.
        passthroughColor4.r = 1.0f;
        passthroughColor4.g = 1.0f;
        passthroughColor4.b = 1.0f;

        const std::map<std::string, int>& combos = colorBlendCombosForMode(obj.colorBlendMode);

        // When the scene FB is MSAA, bind the single-sample resolve
        // sibling for shader sampling (BLENDMODE reads g_Texture4).  MSAA
        // textures cannot be sampled directly; the resolve is kept in
        // sync by StoreAndMultisampleResolve on each scene-encoder
        // endEncoding.
        id<MTLTexture> screen = nil;
        std::string screenName;
        if (fullKnownEmpty) {
            screen = m_textures.transparentTexture();
            screenName = "util/transparent";
        } else if (full && full.sampleCount > 1) {
            const char* resolveSrc = (full == fullPrimary)
                ? "_rt_FullFrameBuffer" : "_rt_FullFrameBuffer_Copy";
            screen = m_rts.getResolveTexture(resolveSrc);
            screenName = fullRtName;
        } else {
            screen = full;
            screenName = fullRtName;
        }
        id<MTLTexture> blendDst = nil;
        std::string blendDstName;
        if (full == fullPrimary) {
            blendDst = fullSecondary;
            blendDstName = "_rt_FullFrameBuffer_Copy";
        } else {
            blendDst = fullPrimary;
            blendDstName = "_rt_FullFrameBuffer";
        }
        if (!blendDst) {
            blendDst = m_rts.getTexture("_rt_FullFrameBuffer_Copy");
            blendDstName = "_rt_FullFrameBuffer_Copy";
        }

        std::array<id<MTLTexture>, 16> texSlots = {nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
        texSlots[0] = current;
        texSlots[4] = screen; // avoid sampling the same RT we're writing into

        std::array<std::string, 16> texNames = {"", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""};
        texNames[4] = screenName;

        const auto samplers = buildSamplerSlots(texNames);
        if (blendDst && current) {
            const bool screenDerivedFromFull = !fullKnownEmpty;

            // FB-fetch: when screen is derived from full, read the scene
            // background via [[color(0)]] instead of blitting to a ping-pong target.
            if (screenDerivedFromFull && full) {
                texSlots[4] = nil; // read via FB-fetch, not texture binding
                endSceneEncoder(EncoderBreakReason::ColorBlendFetch);
                const bool applyAspectFitFinal = false;
                id<MTLRenderCommandEncoder> enc = ensureSceneEncoder(blendPass, full, combos, std::nullopt,
                                                                     true /*written*/, false /*notEmpty*/,
                                                                     finalSceneClear, finalSceneWriteMask);
                const bool didDrawBlend = enc &&
                    drawWEFullscreenIntoEncoder(enc, assets, scene, blendPass, full, texSlots, &texNames, samplers,
                                                combos, std::nullopt, 1.0f, passthroughColor4, std::nullopt,
                                                std::nullopt, std::nullopt, fullCompositeScissor,
                                                applyAspectFitFinal ? std::optional<vector_float2>(objPosScale) : std::nullopt,
                                                applyAspectFitFinal ? std::optional<vector_float2>(objPosOffset) : std::nullopt,
                                                WEQuadSpace::Scene, clipQuadVertices, timeSeconds, &sceneBindings,
                                                finalSceneWriteMask, /*framebufferFetchTexSlot=*/(int8_t)4);

                if (didDrawBlend) {
                    // No ping-pong: we wrote back into full directly.
                    wroteFull = true;
                    fullPingPongDirtyValid = true;
                    fullPingPongDirtyRect = fullCompositeScissor;
                }
            } else {
                // Fallback: blit (if needed) + render to blendDst with texture-based screen read.
                endSceneEncoder(EncoderBreakReason::ColorBlendBatch);
                if (screenDerivedFromFull && screen && blendDst &&
                    screen.width == blendDst.width && screen.height == blendDst.height) {
                    const bool needFullPrefill = !fullPingPongDirtyValid;
                    const bool needRectPrefill = fullPingPongDirtyValid && fullPingPongDirtyRect.has_value();
                    if (needFullPrefill || needRectPrefill) {
                        id<MTLBlitCommandEncoder> prefill = [cmd blitCommandEncoder];
                        frameStats.blitEncoders++;
                        if (prefill) {
                            MTLOrigin sourceOrigin = MTLOriginMake(0, 0, 0);
                            MTLOrigin destinationOrigin = MTLOriginMake(0, 0, 0);
                            MTLSize size = MTLSizeMake(blendDst.width, blendDst.height, 1);
                            if (needRectPrefill) {
                                const MTLScissorRect& dirtyRect = *fullPingPongDirtyRect;
                                sourceOrigin = MTLOriginMake(dirtyRect.x, dirtyRect.y, 0);
                                destinationOrigin = MTLOriginMake(dirtyRect.x, dirtyRect.y, 0);
                                size = MTLSizeMake(dirtyRect.width, dirtyRect.height, 1);
                            }
                            [prefill copyFromTexture:screen
                                         sourceSlice:0
                                         sourceLevel:0
                                        sourceOrigin:sourceOrigin
                                          sourceSize:size
                                           toTexture:blendDst
                                    destinationSlice:0
                                    destinationLevel:0
                                   destinationOrigin:destinationOrigin];
                            [prefill endEncoding];
                        }
                    }
                }
                const bool applyAspectFitFinal = false;
                const Metal::WEPipeline* blendPreflight = nullptr;
                id<MTLRenderCommandEncoder> enc = ensureSceneEncoder(blendPass, blendDst, combos, std::nullopt,
                                                                     !fullKnownEmpty, fullKnownEmpty,
                                                                     finalSceneClear, finalSceneWriteMask,
                                                                     &blendPreflight);
                const bool didDrawBlend = enc &&
                    drawWEFullscreenIntoEncoder(enc, assets, scene, blendPass, blendDst, texSlots, &texNames, samplers,
                                                combos, std::nullopt, 1.0f, passthroughColor4, std::nullopt,
                                                std::nullopt, std::nullopt, fullCompositeScissor,
                                                applyAspectFitFinal ? std::optional<vector_float2>(objPosScale) : std::nullopt,
                                                applyAspectFitFinal ? std::optional<vector_float2>(objPosOffset) : std::nullopt,
                                                WEQuadSpace::Scene, clipQuadVertices, timeSeconds, &sceneBindings,
                                                finalSceneWriteMask, -1,
                                                1.0f, std::nullopt, std::nullopt, 1.0f,
                                                blendPreflight);

                if (didDrawBlend) {
                    full = blendDst;
                    fullRtName = blendDstName;
                    wroteFull = true;
                    if (screenDerivedFromFull) {
                        fullPingPongDirtyValid = true;
                        fullPingPongDirtyRect = fullCompositeScissor;
                    } else {
                        invalidateFullPingPongSync();
                    }
                }
            }
        }

        // Note: this blend pass does shader-internal blending (ApplyBlending), so we keep pipeline overwrite.
        // If needed later, we can thread object-level blending here too.
    } else {
        Metal::BlendMode blend = Metal::BlendMode::Translucent;
        if (!obj.materialPasses.empty()) {
            const auto bm = moveFirstBlendToEnd ? firstPassBlend : obj.materialPasses.front().blending;
            if (bm == WallpaperEngine::Data::Model::BlendingMode_Additive) blend = Metal::BlendMode::Additive;
            else if (bm == WallpaperEngine::Data::Model::BlendingMode_Normal) blend = Metal::BlendMode::Normal;
            else if (bm == WallpaperEngine::Data::Model::BlendingMode_Translucent) blend = Metal::BlendMode::Translucent;
            else blend = Metal::BlendMode::Disabled;
        }
        if (blend == Metal::BlendMode::Normal && (objectAlpha < 0.999f || textureHasAlpha(current))) {
            blend = Metal::BlendMode::Translucent;
        }
        // shape:quad objects with a DIRECTDRAW=1 effect pass (e.g. long_island's
        // 光束 lightshafts) are procedural overlays — their shader uses
        // internal ApplyBlending(BLENDMODE=31, ...) to compose the ray color
        // additively onto a zero-initialized albedo, then passes fx as alpha.
        // Composing this onto the scene FB with alpha-blend (our default)
        // gives src*α + dst*(1-α), which replaces the blue sky at bright ray
        // centers.  Real-WE composes such passes additively; keep the local
        // custom SrcAlphaAdditive pipeline so ray RGB is added without
        // darkening the destination.
        bool shapeQuadDirectDrawEffect = false;
        if (obj.shape == "quad") {
            for (const auto& ep : obj.effectPasses) {
                if (!scenePassEffectVisible(ep)) continue;
                auto it = ep.combos.find("DIRECTDRAW");
                if (it == ep.combos.end()) it = ep.overrideCombos.find("DIRECTDRAW");
                if (it != ep.combos.end() && it->second > 0) {
                    shapeQuadDirectDrawEffect = true;
                    break;
                }
                auto it2 = ep.overrideCombos.find("DIRECTDRAW");
                if (it2 != ep.overrideCombos.end() && it2->second > 0) {
                    shapeQuadDirectDrawEffect = true;
                    break;
                }
            }
        }
        static const bool kShapeDirectDrawSrcAlphaAdditive =
            envFlag("SCENE_SHAPE_DIRECTDRAW_SRCALPHA_ADDITIVE", true);
        if (kShapeDirectDrawSrcAlphaAdditive && shapeQuadDirectDrawEffect) {
            blend = Metal::BlendMode::Additive;
        }

        std::array<id<MTLTexture>, 16> texSlots = {current, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
        const bool preserve = !fullKnownEmpty;
        if (m_we) {
            static const ScenePass kFinalCopyPass = []() {
                ScenePass pass;
                pass.shaderName = "genericimage2";
                pass.type = PassType::Material;
                pass.blending = WallpaperEngine::Data::Model::BlendingMode_Normal;
                return pass;
            }();
            const ScenePass* puppetFinalSkinPass = nullptr;
            const ScenePass* finalScenePass = &kFinalCopyPass;
            std::map<std::string, int> combos;
            std::array<std::string, 16> texNames = {"", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""};
            const bool canUsePuppetFinalSkinPass =
                usePuppetFinalSkinning &&
                puppetSkinning.has_value() &&
                !obj.materialPasses.empty() &&
                !(deferredFinalSceneEffectIndex.has_value() && !skipPuppetEffects);
            if (puppetSkinTraceObjectId() >= 0 && obj.id == puppetSkinTraceObjectId()) {
                sLog.out("[PuppetSkinTrace] frame=", ctx.frameIndex,
                         " obj=", obj.id,
                         " route=final_select canUse=", canUsePuppetFinalSkinPass ? 1 : 0,
                         " final=", usePuppetFinalSkinning ? 1 : 0,
                         " deferredEffect=", deferredFinalSceneEffectIndex.has_value() ? 1 : 0,
                         " skipPuppetEffects=", skipPuppetEffects ? 1 : 0,
                         " drawPassIndex=", drawPassIndex,
                         " currentRt=", currentRtName);
            }
            if (canUsePuppetFinalSkinPass) {
                puppetFinalSkinPass = &obj.materialPasses.front();
                finalScenePass = puppetFinalSkinPass;
                texNames[0] = currentRtName.empty() ? baseTextureName : currentRtName;
                combos = puppetFinalSkinPass->combos;
                for (const auto& [k, v] : puppetFinalSkinPass->overrideCombos) combos[k] = v;
                applySamplerComboDefaults(puppetFinalSkinPass->shaderName, texNames, combos);
                if (!combos.contains("MASK")) {
                    const int maskSlot = samplerComboSlot(puppetFinalSkinPass->shaderName, "MASK", 1);
                    combos["MASK"] = (maskSlot >= 0 && maskSlot < 16 && texSlots[maskSlot] != nil) ? 1 : 0;
                }
                applyForceOpaqueAlphaCombo(*puppetFinalSkinPass, texNames, combos, objectAlpha);
                // The texture-space effect chain is stored in the renderer's
                // premultiplied RT domain.  The original puppet material draw
                // consumes that image as straight RGBA (D3D SrcAlpha blend).
                // Straighten exactly at the final skinned boundary; otherwise
                // low-alpha displaced texels are multiplied a second time and
                // show up as dark patches over the assembled face/hair.
                if (textureSpaceEffectPuppetFinalCandidate) {
                    combos["WE_FORCE_STRAIGHT_ALPHA_DOMAIN"] = 1;
                }
                if (puppetCompactEffectsCommitted &&
                    !puppetCompactFinalUvPrepacked) {
                    combos[Metal::kEffectDomainCombo] = 1;
                    if (const int coordinateQuantization =
                            envFlag("SCENE_PUEC_DIAGNOSTIC_OVERRIDES", false)
                                ? envInt("SCENE_PUEC_COORD_QUANTIZATION")
                                      .value_or(0)
                                : 0;
                        coordinateQuantization != 0) {
                        combos["PUEC_COORD_QUANTIZATION"] =
                            coordinateQuantization;
                    }
                }
                applyPuppetCombos(combos);
            } else if (deferredFinalSceneEffectIndex.has_value() && !skipPuppetEffects) {
                const ScenePass& deferredPass = obj.effectPasses[*deferredFinalSceneEffectIndex];
                finalScenePass = &deferredPass;
                id<MTLTexture> deferredMaskSpace = current ? current : full;
                if (!baseTextureName.empty()) {
                    texNames[0] = baseTextureName;
                }
                std::optional<MTLScissorRect> passScissor;
                for (const auto& tb : deferredPass.textures) {
                    if (tb.index < 0 || tb.index >= 16) continue;
                    const std::string tbName = effectiveTextureBindingName(tb, &scene.properties);
                    if (tb.index == 0) continue;
                    if (tbName == "previous") {
                        texSlots[tb.index] = current;
                        texNames[tb.index] = tbName;
                        continue;
                    }
                    if (tbName.rfind("masks/", 0) == 0) {
                        if (id<MTLTexture> fileMask = m_textures.tryLoadTexture(tbName, assets)) {
                            std::string alignedName;
                            id<MTLTexture> boundMask = alignedMaskTextureForObject(tbName, fileMask, deferredMaskSpace, &alignedName);
                            texSlots[tb.index] = boundMask;
                            texNames[tb.index] = (boundMask == fileMask) ? tbName : alignedName;
                            continue;
                        }

                        const std::string key = tbName;
                        if (!generatedMasks.contains(key)) {
                            id<MTLTexture> dstMask = m_rts.getTexture(tbName);
                            if (!dstMask || !maskSource) {
                                continue;
                            }
                            Metal::ShaderKind mk = pickMaskShaderKind();
                            std::array<id<MTLTexture>, 16> mslots = {maskSource, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
                            const FragmentUniforms mu{timeSeconds, vector_float2{(float)dstMask.width, (float)dstMask.height}, sceneMaskFlipYDefaultOn(),
                                                      vector_float2{1.0f, 1.0f}, vector_float2{0.0f, 0.0f}};
                            endSceneEncoder(EncoderBreakReason::MaskBoundary);
                            const bool generated = drawFullscreen(
                                cmd, dstMask, mslots, mk, 0,
                                Metal::BlendMode::Disabled, mu, std::nullopt,
                                false, false, std::nullopt, "maskGen",
                                &ctx.encoderBoundaryStats,
                                StandaloneEncoderSource::Mask);
                            if (!generated) {
                                continue;
                            }
                            generatedMasks.insert(key);
                            frameStats.renderEncoders++;
                            frameStats.maskEncoders++;
                            ctx.encoderBoundaryStats.noteLegacyStandalone(
                                StandaloneEncoderSource::Mask);
                        }

                        texSlots[tb.index] = m_rts.getTexture(tbName);
                        texNames[tb.index] = tbName;
                        continue;
                    }
                    const std::string resolvedName = resolveLocalizedEffectTarget(deferredPass, tbName);
                    const auto t = resolveTextureBinding(m_rts, m_textures, assets, resolvedName, timeSeconds,
                                                         effectiveTextureBindingFallbackName(tb, &scene.properties),
                                                         mediaTextureContext("deferred-effect-texture", deferredPass, tb.index));
                    if (t) texSlots[tb.index] = t;
                    texNames[tb.index] = resolvedName;
                }
                for (const auto& [slot, name] : deferredPass.binds) {
                    if (slot < 0 || slot >= 16) continue;
                    if (name == "previous") {
                        texSlots[slot] = current;
                        texNames[slot] = name;
                        continue;
                    }
                    if (name.rfind("masks/", 0) == 0) {
                        if (id<MTLTexture> fileMask = m_textures.tryLoadTexture(name, assets)) {
                            std::string alignedName;
                            id<MTLTexture> boundMask = alignedMaskTextureForObject(name, fileMask, deferredMaskSpace, &alignedName);
                            texSlots[slot] = boundMask;
                            texNames[slot] = (boundMask == fileMask) ? name : alignedName;
                            continue;
                        }

                        const std::string key = name;
                        if (!generatedMasks.contains(key)) {
                            id<MTLTexture> dstMask = m_rts.getTexture(name);
                            if (!dstMask || !maskSource) {
                                continue;
                            }
                            Metal::ShaderKind mk = pickMaskShaderKind();
                            std::array<id<MTLTexture>, 16> mslots = {maskSource, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil};
                            const FragmentUniforms mu{timeSeconds, vector_float2{(float)dstMask.width, (float)dstMask.height}, sceneMaskFlipYDefaultOn(),
                                                      vector_float2{1.0f, 1.0f}, vector_float2{0.0f, 0.0f}};
                            endSceneEncoder(EncoderBreakReason::MaskBoundary);
                            const bool generated = drawFullscreen(
                                cmd, dstMask, mslots, mk, 0,
                                Metal::BlendMode::Disabled, mu, std::nullopt,
                                false, false, std::nullopt, "maskGen",
                                &ctx.encoderBoundaryStats,
                                StandaloneEncoderSource::Mask);
                            if (!generated) {
                                continue;
                            }
                            generatedMasks.insert(key);
                            frameStats.renderEncoders++;
                            frameStats.maskEncoders++;
                            ctx.encoderBoundaryStats.noteLegacyStandalone(
                                StandaloneEncoderSource::Mask);
                        }

                        texSlots[slot] = m_rts.getTexture(name);
                        texNames[slot] = name;
                        continue;
                    }
                    const std::string resolvedName = resolveLocalizedEffectTarget(deferredPass, name);
                    const auto bound = resolveTextureBinding(m_rts, m_textures, assets, resolvedName, timeSeconds, std::string(),
                                                             mediaTextureContext("deferred-effect-bind", deferredPass, slot));
                    if (bound) texSlots[slot] = bound;
                    texNames[slot] = resolvedName;
                }
                applyLegacyMaskRemap(deferredPass.shaderName, texSlots, texNames);
                combos = deferredPass.combos;
                for (const auto& [k, v] : deferredPass.overrideCombos) combos[k] = v;
                applySamplerComboDefaults(deferredPass.shaderName, texNames, combos);
                if (!combos.contains("MASK")) {
                    const int maskSlot = samplerComboSlot(deferredPass.shaderName, "MASK", 1);
                    combos["MASK"] = (maskSlot >= 0 && maskSlot < 16 && texSlots[maskSlot] != nil) ? 1 : 0;
                }
                if (deferredPass.shaderName == "effects/foliagesway" && !combos.contains("MODE")) {
                    combos["MODE"] = 0;
                }
                if (deferredPass.shaderName == "effects/waterwaves" && !combos.contains("TIMEOFFSET")) {
                    combos["TIMEOFFSET"] = (texSlots[2] != nil) ? 1 : 0;
                }
                if (deferredPass.shaderName == "effects/waterwaves" && !combos.contains("PERSPECTIVE")) {
                    combos["PERSPECTIVE"] = obj.perspective ? 1 : 0;
                }
                applyForceOpaqueAlphaCombo(deferredPass, texNames, combos, objectAlpha);
                if (currentIsStraightEffectSource &&
                    deferredPass.shaderName == "effects/pulse" &&
                    texSlots[0] == current) {
                    combos["WE_PULSE_SOURCE_STRAIGHT"] = 1;
                }
            }
            if (textEffectLocalRTActive && texNames[0].empty()) {
                texNames[0] = currentRtName.empty() ? baseTextureName : currentRtName;
            }
            std::array<id<MTLSamplerState>, 16> samplers;
            {
                Metal::OptionalSignpostScope spFinalSampler(signpostProfile, "image.final_sampler");
                samplers = buildSamplerSlots(texNames);
            }
            std::optional<uint8_t> blendOverride;
            if (blend == Metal::BlendMode::Translucent) blendOverride = (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent;
            else if (blend == Metal::BlendMode::Additive) blendOverride = (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Additive;
            else if (blend == Metal::BlendMode::Normal) blendOverride = (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Normal;
            if (kShapeDirectDrawSrcAlphaAdditive && shapeQuadDirectDrawEffect) {
                blendOverride = Metal::kWEBlendModeSrcAlphaAdditive;
            }
            if (textureSpaceEffectPuppetFinalCandidate &&
                blend == Metal::BlendMode::Translucent) {
                blendOverride = Metal::kWEBlendModeStraightTranslucent;
            }
            Metal::EffectDomainDrawTransform finalEffectDomainTransform;
            auto installFinalPuppetEffectDomainTransform =
                [&](size_t runIndex) -> bool {
                    m_activeEffectDomainTransform = nullptr;
                    if (!puppetCompactEffectsCommitted) return true;
                    if (puppetCompactFinalUvPrepacked) return true;
                    if (!puppetEffectRuntimePlan ||
                        runIndex >= puppetEffectRuntimePlan->orderedRunToGroup.size()) {
                        return false;
                    }
                    const uint32_t groupIndex =
                        puppetEffectRuntimePlan->orderedRunToGroup[runIndex];
                    const auto found = std::find_if(
                        puppetEffectRuntimePlan->compact.groups.begin(),
                        puppetEffectRuntimePlan->compact.groups.end(),
                        [&](const PuppetEffectGroup& group) {
                            return group.groupIndex == groupIndex;
                        });
                    if (found == puppetEffectRuntimePlan->compact.groups.end() ||
                        puppetEffectRuntimePlan->compact.packedWidth == 0 ||
                        puppetEffectRuntimePlan->compact.packedHeight == 0) {
                        return false;
                    }
                    const float packedW = static_cast<float>(
                        puppetEffectRuntimePlan->compact.packedWidth);
                    const float packedH = static_cast<float>(
                        puppetEffectRuntimePlan->compact.packedHeight);
                    finalEffectDomainTransform = {};
                    finalEffectDomainTransform.active = true;
                    finalEffectDomainTransform.textureUvTransform[0] = glm::vec4(
                        static_cast<float>(puppetEffectRuntimePlan->logicalWidth) /
                            packedW,
                        static_cast<float>(puppetEffectRuntimePlan->logicalHeight) /
                            packedH,
                        static_cast<float>(found->storageRect.minX -
                                           found->sourceFootprint.minX) /
                            packedW,
                        static_cast<float>(found->storageRect.minY -
                                           found->sourceFootprint.minY) /
                            packedH);
                    const float logicalW = static_cast<float>(
                        std::max(puppetEffectRuntimePlan->logicalWidth, 1u));
                    const float logicalH = static_cast<float>(
                        std::max(puppetEffectRuntimePlan->logicalHeight, 1u));
                    finalEffectDomainTransform.logicalTextureResolution[0] =
                        glm::vec4(logicalW, logicalH,
                                  logicalW, logicalH);
                    finalEffectDomainTransform.logicalStorageExtent[0] =
                        glm::vec4(
                            logicalW, logicalH,
                            static_cast<float>(
                                puppetEffectRuntimePlan->compact.packedWidth),
                            static_cast<float>(
                                puppetEffectRuntimePlan->compact.packedHeight));
                    m_activeEffectDomainTransform =
                        &finalEffectDomainTransform;
                    return true;
                };
            const bool sceneBlendCanUseRoiScissor =
                deferredFinalRoi.sceneScissor &&
                blendOverride.has_value() &&
                (*blendOverride == (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Translucent ||
                 *blendOverride == (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Additive ||
                 *blendOverride == Metal::kWEBlendModeSrcAlphaAdditive);
            const bool applyAspectFitFinal = false;

            // Phase 4: for autosize/cropOffset objects, narrow the scene
            // composite to the visible content subrect.  WE renders
            // effect-bearing autosize images back as object-sized cropped
            // quads (the local logical canvas is only an implementation
            // detail in this port), so compositing the whole logical canvas
            // makes layers huge and offset.
            std::array<WEQuadVertex, 6> compositeClipQuad = clipQuadVertices;
            std::optional<MTLScissorRect> compositeScissor = fullCompositeScissor;
            if (usesSceneSubrectCanvas &&
                sceneSubrectCanvasSize.x > 0.0f && sceneSubrectCanvasSize.y > 0.0f) {
                const glm::vec2 visibleOffset = visibleOffsetInLogical + effectGuardPadPx;
                const float uL = visibleOffset.x / sceneSubrectCanvasSize.x;
                const float vT = visibleOffset.y / sceneSubrectCanvasSize.y;
                const float uR = (visibleOffset.x + croppedSize.x) / sceneSubrectCanvasSize.x;
                const float vB = (visibleOffset.y + croppedSize.y) / sceneSubrectCanvasSize.y;
                const bool currentIsCroppedBaseTexture =
                    skipMaterialAndEffects || useCroppedAutosizeLocalRT;
                const float srcUL = currentIsCroppedBaseTexture ? 0.0f : uL;
                const float srcVT = currentIsCroppedBaseTexture ? 0.0f : vT;
                const float srcUR = currentIsCroppedBaseTexture ? baseTextureUvMax.x : uR;
                const float srcVB = currentIsCroppedBaseTexture ? baseTextureUvMax.y : vB;

                glm::vec3 visTL;
                glm::vec3 visBL;
                glm::vec3 visTR;
                glm::vec3 visBR;
                const bool croppedLocalDeferredFinalPivot =
                    useCroppedAutosizeLocalRT &&
                    deferredFinalSceneEffectIndex.has_value();
                if (croppedLocalDeferredFinalPivot) {
                    // WE's EID714 -> EID732 topology first crops the source into
                    // a 1243x812 object-local RT, then applies the final effect
                    // with a model matrix centered on that cropped image.  The
                    // logical autosize canvas only reconstructs the unrotated
                    // scene center; its crop offset must not be rotated around
                    // the logical-canvas pivot a second time.
                    const auto placement = resolveCroppedAutosizeScenePlacement(
                        authoredOriginScreen,
                        sceneSubrectCanvasSize,
                        visibleOffset,
                        croppedSize,
                        glm::vec2(drawScale3.x, drawScale3.y),
                        imageAlignmentOffset);
                    const glm::vec2 half = placement.scaledSize * 0.5f;
                    const glm::vec2 contentLeftTop = placement.centerScreen - half;
                    const glm::vec2 contentRightBottom = placement.centerScreen + half;
                    const glm::vec2 contentPivotCentered =
                        screenToCentered(placement.centerScreen, orthoSize) + parallaxOffset;
                    const glm::vec3 contentPivotScene(
                        contentPivotCentered.x,
                        contentPivotCentered.y,
                        objOrigin3.z);
                    const auto rotateContentCorner = [&](const glm::vec2& screenPoint) {
                        const glm::vec2 centered =
                            screenToCentered(screenPoint, orthoSize) + parallaxOffset;
                        const glm::vec3 scenePoint(centered.x, centered.y, 0.0f);
                        const glm::vec4 rotated = objectRotation *
                            glm::vec4(scenePoint - contentPivotScene, 1.0f);
                        return scenePointToPreprojectedClip(
                            glm::vec3(rotated) + contentPivotScene);
                    };
                    visTL = rotateContentCorner(contentLeftTop);
                    visBL = rotateContentCorner(glm::vec2(
                        contentLeftTop.x, contentRightBottom.y));
                    visTR = rotateContentCorner(glm::vec2(
                        contentRightBottom.x, contentLeftTop.y));
                    visBR = rotateContentCorner(contentRightBottom);
                } else {
                    const auto& TL = clipQuadVertices[0];
                    const auto& BL = clipQuadVertices[1];
                    const auto& TR = clipQuadVertices[2];
                    const auto& BR = clipQuadVertices[5];
                    const auto bilerp = [&](float u, float v) -> glm::vec3 {
                        const float a = 1.0f - u, b = 1.0f - v;
                        return glm::vec3(
                            a*b*TL.px + u*b*TR.px + a*v*BL.px + u*v*BR.px,
                            a*b*TL.py + u*b*TR.py + a*v*BL.py + u*v*BR.py,
                            a*b*TL.pz + u*b*TR.pz + a*v*BL.pz + u*v*BR.pz);
                    };
                    visTL = bilerp(uL, vT);
                    visBL = bilerp(uL, vB);
                    visTR = bilerp(uR, vT);
                    visBR = bilerp(uR, vB);
                }

                compositeClipQuad = {
                    makeWEQuadVertex(visTL, srcUL, srcVT),
                    makeWEQuadVertex(visBL, srcUL, srcVB),
                    makeWEQuadVertex(visTR, srcUR, srcVT),
                    makeWEQuadVertex(visTR, srcUR, srcVT),
                    makeWEQuadVertex(visBL, srcUL, srcVB),
                    makeWEQuadVertex(visBR, srcUR, srcVB),
                };
                compositeScissor = scissorFromClipQuad(compositeClipQuad, fullCompositeTarget);

                if (logFinalQuad) {
                    sLog.out("[SceneFinalQuad] obj=", obj.id,
                             " subrect visibleOffset=", visibleOffset.x, ",", visibleOffset.y,
                             " cropped=", croppedSize.x, "x", croppedSize.y,
                             " effectCanvas=", effectCanvasSize.x, "x", effectCanvasSize.y,
                             " sceneCanvas=", sceneSubrectCanvasSize.x, "x", sceneSubrectCanvasSize.y,
                             " uv=", uL, ",", vT, "-", uR, ",", vB,
                             " srcUv=", srcUL, ",", srcVT, "-", srcUR, ",", srcVB,
                             " croppedBase=", currentIsCroppedBaseTexture ? 1 : 0,
                             " croppedPivot=", croppedLocalDeferredFinalPivot ? 1 : 0);
                    for (size_t vi = 0; vi < compositeClipQuad.size(); ++vi) {
                        const auto& v = compositeClipQuad[vi];
                        sLog.out("[SceneFinalQuad] obj=", obj.id, " compositeV", vi,
                                 " pos=", v.px, ",", v.py, ",", v.pz,
                                 " uv=", v.u, ",", v.v);
                    }
                    if (compositeScissor.has_value()) {
                        sLog.out("[SceneFinalQuad] obj=", obj.id,
                                 " compositeScissor=", compositeScissor->x, ",", compositeScissor->y,
                                 " ", compositeScissor->width, "x", compositeScissor->height);
                    }
                }
            }
	            compositeScissor = intersectWithViewportScissor(compositeScissor,
	                                                            fullCompositeTarget,
	                                                            ctx.viewportSceneScissorEnabled,
	                                                            ctx.viewportSceneScissorGuardPx);
	            static const bool kShaderMotionAlphaScissor =
	                envFlag("SCENE_SHADER_MOTION_ALPHA_SCISSOR", false);
	            static const bool kShaderMotionAlphaScissorTrace =
	                envFlag("SCENE_SHADER_MOTION_ALPHA_SCISSOR_TRACE", false);
	            static const int kShaderMotionAlphaScissorGuardEnv = []() {
	                const int v = envInt("SCENE_SHADER_MOTION_ALPHA_SCISSOR_GUARD").value_or(-1);
	                return std::clamp(v, -1, 512);
	            }();
	            const auto alphaScissorGuardPx = [&](id<MTLTexture> target) -> int {
	                if (kShaderMotionAlphaScissorGuardEnv >= 0) return kShaderMotionAlphaScissorGuardEnv;
	                const int edge = target ? (int)std::max<NSUInteger>(target.width, target.height) : 0;
	                return std::clamp((int)std::lround((float)edge * 0.035f), 32, 128);
	            };
	            const auto alphaBoundsScissorForComposite =
	                [&](id<MTLTexture> target,
	                    const std::array<WEQuadVertex, 6>& quad) -> std::optional<MTLScissorRect> {
	                    if (!kShaderMotionAlphaScissor || !target || baseTextureName.empty() || isRtName(baseTextureName)) {
	                        return std::nullopt;
	                    }
	                    const auto bb = m_textures.alphaBounds(baseTextureName);
	                    if (!bb || bb->texWidth == 0 || bb->texHeight == 0) return std::nullopt;
	                    if (bb->minX == 0 && bb->minY == 0 &&
	                        bb->maxX + 1 >= bb->texWidth &&
	                        bb->maxY + 1 >= bb->texHeight) {
	                        return std::nullopt;
	                    }

	                    float quadMinU = std::numeric_limits<float>::infinity();
	                    float quadMinV = std::numeric_limits<float>::infinity();
	                    float quadMaxU = -std::numeric_limits<float>::infinity();
	                    float quadMaxV = -std::numeric_limits<float>::infinity();
	                    for (const auto& v : quad) {
	                        quadMinU = std::min(quadMinU, v.u);
	                        quadMinV = std::min(quadMinV, v.v);
	                        quadMaxU = std::max(quadMaxU, v.u);
	                        quadMaxV = std::max(quadMaxV, v.v);
	                    }
	                    if (!std::isfinite(quadMinU) || !std::isfinite(quadMinV) ||
	                        quadMaxU <= quadMinU + 1.0e-6f ||
	                        quadMaxV <= quadMinV + 1.0e-6f) {
	                        return std::nullopt;
	                    }

	                    const float alphaU0 = (float)bb->minX / std::max(1.0f, (float)bb->texWidth);
	                    const float alphaV0 = (float)bb->minY / std::max(1.0f, (float)bb->texHeight);
	                    const float alphaU1 = (float)(bb->maxX + 1) / std::max(1.0f, (float)bb->texWidth);
	                    const float alphaV1 = (float)(bb->maxY + 1) / std::max(1.0f, (float)bb->texHeight);
	                    const float clippedU0 = std::max(quadMinU, std::min(alphaU0, quadMaxU));
	                    const float clippedV0 = std::max(quadMinV, std::min(alphaV0, quadMaxV));
	                    const float clippedU1 = std::max(quadMinU, std::min(alphaU1, quadMaxU));
	                    const float clippedV1 = std::max(quadMinV, std::min(alphaV1, quadMaxV));
	                    if (clippedU1 <= clippedU0 || clippedV1 <= clippedV0) return std::nullopt;

	                    const float su0 = (clippedU0 - quadMinU) / (quadMaxU - quadMinU);
	                    const float sv0 = (clippedV0 - quadMinV) / (quadMaxV - quadMinV);
	                    const float su1 = (clippedU1 - quadMinU) / (quadMaxU - quadMinU);
	                    const float sv1 = (clippedV1 - quadMinV) / (quadMaxV - quadMinV);
	                    const auto& tl = quad[0];
	                    const auto& bl = quad[1];
	                    const auto& tr = quad[2];
	                    const auto& br = quad[5];
	                    const auto bilerp = [&](float u, float v) -> glm::vec3 {
	                        const float a = 1.0f - u;
	                        const float b = 1.0f - v;
	                        return glm::vec3(
	                            a * b * tl.px + u * b * tr.px + a * v * bl.px + u * v * br.px,
	                            a * b * tl.py + u * b * tr.py + a * v * bl.py + u * v * br.py,
	                            a * b * tl.pz + u * b * tr.pz + a * v * bl.pz + u * v * br.pz);
	                    };
	                    const auto subQuad = std::array<WEQuadVertex, 6>{
	                        makeWEQuadVertex(bilerp(su0, sv0), clippedU0, clippedV0),
	                        makeWEQuadVertex(bilerp(su0, sv1), clippedU0, clippedV1),
	                        makeWEQuadVertex(bilerp(su1, sv0), clippedU1, clippedV0),
	                        makeWEQuadVertex(bilerp(su1, sv0), clippedU1, clippedV0),
	                        makeWEQuadVertex(bilerp(su0, sv1), clippedU0, clippedV1),
	                        makeWEQuadVertex(bilerp(su1, sv1), clippedU1, clippedV1),
	                    };
	                    auto scissor = scissorFromClipQuad(subQuad, target);
	                    if (!scissor.has_value()) return std::nullopt;
	                    const int guard = alphaScissorGuardPx(target);
	                    const int x0 = std::max(0, (int)scissor->x - guard);
	                    const int y0 = std::max(0, (int)scissor->y - guard);
	                    const int x1 = std::min((int)target.width, (int)(scissor->x + scissor->width) + guard);
	                    const int y1 = std::min((int)target.height, (int)(scissor->y + scissor->height) + guard);
	                    if (x1 <= x0 || y1 <= y0) return std::nullopt;
	                    const auto guarded = clampScissorRect(MTLScissorRect{
	                        (NSUInteger)x0,
	                        (NSUInteger)y0,
	                        (NSUInteger)(x1 - x0),
	                        (NSUInteger)(y1 - y0),
	                    }, target.width, target.height);
	                    if (!guarded.has_value() ||
	                        (guarded->x == 0 && guarded->y == 0 &&
	                         guarded->width == target.width && guarded->height == target.height)) {
	                        return std::nullopt;
	                    }
	                    return guarded;
	                };

		            {
		            logAutoSwayRemapForPass(*finalScenePass);
	            const float textureSpaceStrengthScale = textureSpaceStrengthScaleForPass(*finalScenePass);
	            const auto textureSpacePositionScale = autoSwayPositionScaleForPass(*finalScenePass);
	            const auto textureSpacePositionOffset = autoSwayPositionOffsetForPass(*finalScenePass);
	            const float textureSpaceScalarScale = autoSwayScalarScaleForPass(*finalScenePass);
				            const ScenePass* sceneCompositePass = finalScenePass;
                    auto skinFinalCompositeActive = [&]() -> bool {
                        return canUsePuppetFinalSkinPass &&
                               puppetSkinning.has_value() &&
                               puppetFinalSkinPass &&
                               sceneCompositePass == puppetFinalSkinPass;
                    };
                        const bool currentHasBakedObjectColor =
                            !skipMaterialAndEffects && drawPassIndex > 0;
			            bool sceneCompositeHasBakedObjectColor = currentHasBakedObjectColor;
			            float sceneCompositeAlpha = currentHasBakedObjectColor ? 1.0f : objectAlpha;
			            glm::vec4 sceneCompositeColor4 = currentHasBakedObjectColor ? glm::vec4(1.0f) : objectColor4;
                    if (textEffectLocalRTActive && sceneCompositePass == &kFinalCopyPass) {
                        combos["WE_FORCE_PREMUL_OUTPUT"] = 1;
                    }
			            const bool finalSkinGeometryOwnsExtent =
			                skinFinalCompositeActive();
			            std::optional<MTLScissorRect> sceneCompositeScissor = compositeScissor;
			            if (finalSkinGeometryOwnsExtent) {
			                // The quad scissor bounds the unskinned autosize canvas,
		                // not the final MDLV geometry.  A puppet can assemble
		                // atlas islands outside that rectangle (window's torso is
		                // the compact case), so reusing the quad scissor cuts the
		                // valid skinned mesh.  Let triangle coverage clip the
		                // geometry against the active render target instead.
			                sceneCompositeScissor = intersectWithViewportScissor(
			                    std::nullopt,
			                    fullCompositeTarget,
			                    ctx.viewportSceneScissorEnabled,
			                    ctx.viewportSceneScissorGuardPx);
			            }
			            std::optional<MTLScissorRect> motionCompositeScissor = sceneCompositeScissor;
			            if (!finalSkinGeometryOwnsExtent) {
			                if (auto alphaMotionScissor =
			                    alphaBoundsScissorForComposite(fullCompositeTarget, compositeClipQuad)) {
		                if (motionCompositeScissor.has_value()) {
		                    if (auto clipped =
		                            intersectScissorRects(*motionCompositeScissor, *alphaMotionScissor)) {
		                        motionCompositeScissor = clipped;
		                    }
		                } else {
		                    motionCompositeScissor = alphaMotionScissor;
		                }
		                if (kShaderMotionAlphaScissorTrace && motionCompositeScissor.has_value()) {
		                    const double baseArea = sceneCompositeScissor.has_value()
		                        ? (double)sceneCompositeScissor->width * (double)sceneCompositeScissor->height
		                        : (fullCompositeTarget
		                               ? (double)fullCompositeTarget.width * (double)fullCompositeTarget.height
		                               : 0.0);
		                    const double alphaArea =
		                        (double)motionCompositeScissor->width * (double)motionCompositeScissor->height;
			                    sLog.out("[WE-Motion] alpha_scissor obj=", obj.id,
		                             " name=", obj.name,
		                             " base=", baseTextureName,
		                             " bbox_scissor=", alphaMotionScissor->x, ",", alphaMotionScissor->y,
		                             " ", alphaMotionScissor->width, "x", alphaMotionScissor->height,
		                             " motion_scissor=", motionCompositeScissor->x, ",", motionCompositeScissor->y,
		                             " ", motionCompositeScissor->width, "x", motionCompositeScissor->height,
			                             " ratio=", baseArea > 0.0 ? (alphaArea / baseArea) : 1.0);
			                }
			                }
			            }
		            float sceneTextureSpaceStrengthScale = textureSpaceStrengthScale;
		            std::optional<vector_float2> sceneTextureSpacePositionScale = textureSpacePositionScale;
		            std::optional<vector_float2> sceneTextureSpacePositionOffset = textureSpacePositionOffset;
		            float sceneTextureSpaceScalarScale = textureSpaceScalarScale;
	            const bool deferredFinalMotionCarryEnabled =
	                envFlag("SCENE_SHADER_MOTION_DEFERRED_FINAL_CARRY", true);
	            bool currentMotionCompositeEmitted = false;
	            bool currentMotionCarriedByDeferredFinal = false;
		            auto emitCurrentMotionComposite = [&]() {
		                if (!currentMotion || currentMotionCompositeEmitted) return;
		                currentMotionCompositeEmitted =
		                    encodeLocalMotionToTemporal(currentMotion, currentMotionCoverage,
		                                                compositeClipQuad, motionCompositeScissor,
		                                                true, currentMotionPrefersReactiveMask);
		            };

	            if (deferredFinalSceneEffectIndex.has_value() &&
                deferredFinalRTScale < 0.999f &&
                fullCompositeTarget &&
                shaderAllowsDeferredFinalLocalRT(finalScenePass->shaderName)) {
                const auto localBaseScissor = scissorFromClipQuad(compositeClipQuad, fullCompositeTarget);
                const int localBaseW = localBaseScissor.has_value()
                    ? std::max(1, (int)localBaseScissor->width)
                    : std::max(1, (int)fullCompositeTarget.width);
                const int localBaseH = localBaseScissor.has_value()
                    ? std::max(1, (int)localBaseScissor->height)
                    : std::max(1, (int)fullCompositeTarget.height);
                const int localW = std::max(1, (int)std::lround((float)localBaseW * deferredFinalRTScale));
                const int localH = std::max(1, (int)std::lround((float)localBaseH * deferredFinalRTScale));
                if (localW < localBaseW || localH < localBaseH) {
                    const int effectId = finalScenePass->effectInstanceId.value_or((int)*deferredFinalSceneEffectIndex);
                    const std::string localName =
                        "_rt_deferredFinalLocal_" + std::to_string(obj.id) + "_" + std::to_string(effectId);
                    scene.rts.create(localName);
                    m_rts.setFixedSize(localName, localW, localH);
                    m_rts.setAuthoredSize(localName, localBaseW, localBaseH);
                    id<MTLTexture> localRT = m_rts.getTexture(localName);

                    if (localRT) {
                        const std::string roiKey =
                            localName + ":" + finalScenePass->shaderName + ":" +
                            std::to_string(localW) + "x" + std::to_string(localH);
	                        const DeferredFinalRoiPlan roiPlan =
	                            planDeferredFinalRoi(
	                                deferredFinalRoi, roiKey, localW, localH, frameStats);
	                        std::optional<MTLScissorRect> localDrawScissor = roiPlan.scissor;
	                        endSceneEncoder(EncoderBreakReason::ObjectLocalPasses);
                        const auto localVertices = makeLocalDeferredFinalVertices(compositeClipQuad);
	                        id<MTLTexture> localMotionRT = nil;
	                        id<MTLTexture> localMotionCoverageRT = nil;
		                        bool localMotionWrites = false;
		                        bool localMotionCoverageWrites = false;
		                        bool localMotionPrefersReactiveMask = false;
		                        bool localMotionCarriesCurrentMotion = false;
		                        const Metal::WEPipeline* localMotionPreflight = nullptr;
		                        if (localShaderMotionRtEnabled && m_we) {
		                            const uint8_t localSampleCount =
		                                (uint8_t)std::max<NSUInteger>(1u, localRT.sampleCount);
		                            localMotionPreflight =
		                                preflightMotionPipeline(finalScenePass->shaderName,
		                                                        combos,
		                                                        localRT,
		                                                        (uint8_t)WallpaperEngine::Data::Model::BlendingMode_Normal,
		                                                        std::nullopt,
		                                                        -1,
		                                                        localSampleCount,
		                                                        true,
		                                                        "deferred_final_local");
	                            localMotionWrites = localMotionPreflight != nullptr;
	                            if (localMotionWrites) {
	                                localMotionRT = localMotionTextureForColorTarget(localName, localRT);
	                                if (!localMotionRT) {
	                                    localMotionWrites = false;
	                                } else {
	                                    if (localMotionPreflight->writesMotionCoverageOutput) {
	                                        localMotionCoverageRT =
	                                            localMotionCoverageTextureForColorTarget(localName, localRT);
	                                        localMotionCoverageWrites =
	                                            localMotionCoverageRT != nil;
	                                    }
	                                    localMotionPrefersReactiveMask =
	                                        localMotionPreflight->motionOutputPrefersReactiveMask ||
	                                        currentMotionPrefersReactiveMask;
	                                    localMotionCarriesCurrentMotion =
	                                        deferredFinalMotionCarryEnabled &&
	                                        !localMotionPreflight->motionOutputPrefersReactiveMask &&
	                                        !localDrawScissor.has_value();
	                                }
	                            }
	                        }
	                        if (localMotionWrites && localMotionRT &&
	                            !localMotionCarriesCurrentMotion) {
	                            emitCurrentMotionComposite();
	                        }
	                        id<MTLTexture> localMotionZeroSource = nil;
	                        if (envFlag("SCENE_SHADER_MOTION_REACTIVE_ZERO_SOURCE", true) &&
	                            localMotionWrites &&
	                            localMotionRT &&
	                            localMotionCoverageWrites &&
	                            localMotionCoverageRT &&
	                            localMotionPreflight &&
	                            localMotionPreflight->motionOutputPrefersReactiveMask) {
	                            localMotionZeroSource =
	                                ensureShaderMotionZeroTexture(m_device, m_shaderMotionLocalTextures);
	                        }
	                        const bool localMotionUsesZeroSource =
	                            localMotionZeroSource != nil;
	                        const bool drewLocal = drawWEFullscreen(
	                            cmd, assets, scene, *finalScenePass, localRT, texSlots, &texNames, samplers, combos,
	                            std::optional<uint8_t>((uint8_t)WallpaperEngine::Data::Model::BlendingMode_Normal),
                            objectAlpha, objectColor4,
                            std::nullopt, std::nullopt, std::nullopt, localDrawScissor,
                            std::nullopt, std::nullopt,
		                            WEQuadSpace::Copy, localVertices,
		                            false, true, timeSeconds,
		                            &ctx.encoderBoundaryStats,
		                            StandaloneEncoderSource::DeferredFinal,
		                            std::optional<MTLClearColor>(MTLClearColorMake(0.0, 0.0, 0.0, 0.0)),
	                            std::nullopt,
	                            nil,
	                            localMotionRT,
	                            ctx.dtSeconds,
	                            currentMotion,
	                            localMotionCoverageRT,
	                            localMotionPreflight,
	                            localMotionUsesZeroSource);
				                        if (drewLocal) {
				                            frameStats.renderEncoders++;
				                            frameStats.effectEncoders++;
			                                ctx.encoderBoundaryStats.noteLegacyStandalone(
				                                StandaloneEncoderSource::DeferredFinal);
	                            if (localMotionWrites && localMotionRT) {
                                                id<MTLTexture> localMotionCoverageForCopy =
                                                    localMotionCoverageWrites ? localMotionCoverageRT : localRT;
                                                id<MTLTexture> localMotionForCopy =
                                                    localMotionUsesZeroSource ? localMotionZeroSource : localMotionRT;
					                                const bool copiedLocalMotion =
					                                    encodeLocalMotionToTemporal(localMotionForCopy, localMotionCoverageForCopy,
					                                                                compositeClipQuad, motionCompositeScissor,
					                                                                true, localMotionPrefersReactiveMask,
					                                                                false, localMotionUsesZeroSource);
                                                if (copiedLocalMotion && localMotionUsesZeroSource) {
                                                    frameStats.shaderMotionReactiveZeroSources++;
                                                }
				                                if (copiedLocalMotion &&
				                                    localMotionCarriesCurrentMotion &&
				                                    currentMotion &&
				                                    !currentMotionCompositeEmitted) {
				                                    currentMotionCarriedByDeferredFinal = true;
				                                    frameStats.shaderMotionDeferredFinalCarriesCurrent++;
				                                }
				                            }
                            if (applyDeferredFinalRoiPlan(
                                    deferredFinalRoi, roiPlan, roiKey, frameStats, true) &&
                                !scheduleDeferredFinalRoiReadback(
                                    deferredFinalRoi, roiKey, m_device, cmd, localRT,
                                    localW, localH, frameStats,
                                    [&]() { endSceneEncoder(EncoderBreakReason::Probe); })) {
                                cancelDeferredFinalRoiProbe(roiKey);
                            }

                            texSlots = {localRT, nil, nil, nil, nil, nil, nil, nil,
                                        nil, nil, nil, nil, nil, nil, nil, nil};
                            texNames = {"", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""};
                            texNames[0] = localName;
                            samplers = buildSamplerSlots(texNames);
                            combos.clear();
                            sceneCompositePass = &kFinalCopyPass;
                            sceneCompositeAlpha = 1.0f;
                            sceneCompositeColor4 = glm::vec4(1.0f);
                            sceneCompositeHasBakedObjectColor = true;
                            if (sceneBlendCanUseRoiScissor && localDrawScissor.has_value()) {
                                const MTLScissorRect sceneBaseRect = localBaseScissor.value_or(
                                    MTLScissorRect{0, 0,
                                                   (NSUInteger)std::max(1, (int)fullCompositeTarget.width),
                                                   (NSUInteger)std::max(1, (int)fullCompositeTarget.height)});
                                if (auto mappedSceneScissor =
                                        mapLocalRoiScissorToScene(*localDrawScissor,
                                                                  localW,
                                                                  localH,
                                                                  sceneBaseRect,
                                                                  fullCompositeTarget)) {
                                    if (sceneCompositeScissor.has_value()) {
                                        if (auto clipped =
                                                intersectScissorRects(*sceneCompositeScissor,
                                                                      *mappedSceneScissor)) {
                                            sceneCompositeScissor = clipped;
                                        }
                                    } else {
                                        sceneCompositeScissor = mappedSceneScissor;
                                    }
                                }
                            }
                            sceneTextureSpaceStrengthScale = 1.0f;
                            sceneTextureSpacePositionScale = std::nullopt;
                            sceneTextureSpacePositionOffset = std::nullopt;
                            sceneTextureSpaceScalarScale = 1.0f;
                            if (kDeferredFinalLocalRTTrace) {
                                static std::unordered_set<std::string> s_loggedDeferredFinalLocalRT;
                                const std::string logKey = std::to_string(obj.id) + ":" +
                                                           std::to_string(effectId) + ":" +
                                                           std::to_string(localW) + "x" + std::to_string(localH);
                                if (s_loggedDeferredFinalLocalRT.insert(logKey).second) {
                                    sLog.out("[DeferredFinalLocalRT] obj=", obj.id,
                                             " name=", obj.name,
                                             " shader=", finalScenePass->shaderName,
                                             " local=", localName,
                                             " size=", localW, "x", localH,
                                             " authored=", localBaseW, "x", localBaseH,
                                             " scale=", deferredFinalRTScale);
                                }
                            }
                            if (deferredFinalRoi.trace && localDrawScissor.has_value()) {
                                sLog.out("[DeferredFinalROI] apply key=", roiKey,
                                         " scissor=", localDrawScissor->x, ",", localDrawScissor->y,
                                         " ", localDrawScissor->width, "x", localDrawScissor->height);
                            }
                        } else {
                            (void)applyDeferredFinalRoiPlan(
                                deferredFinalRoi, roiPlan, roiKey, frameStats, false);
                        }
                    }
                }
            }
            applyUnbakedObjectColorCombo(sceneCompositeHasBakedObjectColor,
                                         *sceneCompositePass,
                                         combos);
            if (objectMotionGeometryIndex.has_value() &&
                sceneCompositePass == &kFinalCopyPass &&
                !skinFinalCompositeActive() && texSlots[0] != nil) {
                const std::string& sourceName =
                    !texNames[0].empty() ? texNames[0] : baseTextureName;
                const bool rawSourceNeedsAtlasTransform =
                    !sceneCompositeHasBakedObjectColor &&
                    !sourceName.empty() &&
                    m_textures.spritesheetInfo(sourceName).has_value();
                if (!rawSourceNeedsAtlasTransform) {
                    pendingObjectMotionCoverageTexture = texSlots[0];
                    pendingObjectMotionCoverageQuad = compositeClipQuad;
                    pendingObjectMotionCoverageAlphaScale =
                        sceneCompositeAlpha * sceneCompositeColor4.a;
                    pendingObjectMotionCoverageExact = true;
                }
            }
            if (!currentMotionCarriedByDeferredFinal) {
                emitCurrentMotionComposite();
            }
            if (dumpObjectRt) {
                dumpObjectRtTexture(texSlots[0], "final_source");
            }
            if (deferComposeSceneComposites && !skinFinalCompositeActive()) {
                PendingComposeSceneComposite pending;
                pending.pass = sceneCompositePass;
                pending.dst = full;
                pending.texSlots = texSlots;
                pending.texNames = texNames;
                pending.samplers = samplers;
                pending.combos = combos;
                pending.blendOverride = blendOverride;
                pending.objectAlpha = sceneCompositeAlpha;
                pending.objectColor4 = sceneCompositeColor4;
                pending.scissor = sceneCompositeScissor;
                pending.clipQuadVertices = compositeClipQuad;
                pending.writeMask = composeLocalSceneWriteMask;
                pending.textureSpaceStrengthScale = sceneTextureSpaceStrengthScale;
                pending.textureSpacePositionScale = sceneTextureSpacePositionScale;
                pending.textureSpacePositionOffset = sceneTextureSpacePositionOffset;
                pending.textureSpaceScalarScale = sceneTextureSpaceScalarScale;
                pending.debugObjectId = obj.id;
                pending.debugObjectName = obj.name;
                wroteFull = queueComposeSceneComposite(std::move(pending));
                if (!wroteFull) {
                    flushComposeDeferredSceneCompositesCtx(ctx);
                }
            } else if (deferComposeSceneComposites && skinFinalCompositeActive()) {
                // The skinned mesh composite draws immediately, but quad
                // composites of earlier scene-order objects may still sit in
                // the deferred queue for this compose target.  Flush them
                // first to preserve WE composite order — e.g. the 486 face
                // composites after the eyeballs and must close over them at
                // the blink dip, not be overdrawn when the queue flushes
                // later.
                flushComposeDeferredSceneCompositesCtx(ctx);
            }

            auto drawFinalPuppetClipGraph =
                [&](id<MTLTexture> motionTarget,
                    id<MTLTexture> motionCoverageTarget,
                    bool preserveMotionAttachments,
                    const char* stage) -> PuppetClipGraphDrawResult {
                    PuppetClipGraphDrawRequest clipRequest;
                    if (!skinFinalCompositeActive() || !puppetHasClipPasses ||
                        puppetMeshForRender == nullptr) {
                        return {};
                    }
                    clipRequest.plan = &puppetRenderPlan;
                    clipRequest.mesh = puppetMeshForRender;
                    clipRequest.skinning = &*puppetSkinning;
                    clipRequest.pass = sceneCompositePass;
                    clipRequest.colorTarget = full;
                    clipRequest.textures = texSlots;
                    clipRequest.textureNames = texNames;
                    clipRequest.combos = combos;
                    clipRequest.blendOverride = blendOverride;
                    clipRequest.objectAlpha = sceneCompositeAlpha;
                    clipRequest.objectColor4 = sceneCompositeColor4;
                    clipRequest.modelMatrix = puppetModel;
                    clipRequest.modelViewProjMatrix = puppetMvp;
                    clipRequest.scissor = sceneCompositeScissor;
                    clipRequest.uvScale = applyAspectFitFinal
                        ? std::optional<vector_float2>(objPosScale) : std::nullopt;
                    clipRequest.uvOffset = applyAspectFitFinal
                        ? std::optional<vector_float2>(objPosOffset) : std::nullopt;
                    clipRequest.writeMask = composeLocalSceneWriteMask;
                    clipRequest.preserveColor = preserve;
                    clipRequest.colorTargetKnownEmpty = fullKnownEmpty;
                    clipRequest.clearColor = fullKnownEmpty
                        ? std::optional<MTLClearColor>(finalSceneClear) : std::nullopt;
                    clipRequest.motionTarget = motionTarget;
                    clipRequest.motionCoverageTarget = motionCoverageTarget;
                    clipRequest.previousMotionTexture = currentMotion;
                    clipRequest.motionDeltaTime = ctx.dtSeconds;
                    clipRequest.preserveMotionAttachments = preserveMotionAttachments;
                    clipRequest.stage = stage;
                    clipRequest.dumpMasks = dumpObjectRt;
                    clipRequest.dumpIndex = &dumpObjectRtIndex;
                    return drawPuppetClipGraphCtx(ctx, obj, clipRequest);
                };
	            if (!wroteFull) {
			                id<MTLTexture> finalMotionRT = nil;
			                id<MTLTexture> finalMotionCoverageRT = nil;
				                bool finalMotionWrites = false;
				                bool finalMotionCoverageWrites = false;
				                bool finalMotionPrefersReactiveMask = false;
				                const Metal::WEPipeline* finalMotionPreflight = nullptr;
			                const std::string finalMotionName =
			                    fullRtName + "_final_" + std::to_string(obj.id);
			                if (localShaderMotionRtEnabled &&
			                    sceneCompositePass != &kFinalCopyPass &&
			                    full != nil &&
			                    full.sampleCount == 1 &&
			                    m_we) {
			                    const uint8_t finalBlendMode =
			                        blendOverride.has_value()
			                            ? *blendOverride
			                            : (uint8_t)sceneCompositePass->blending;
				                    finalMotionPreflight =
				                        preflightMotionPipeline(sceneCompositePass->shaderName,
				                                                combos,
				                                                full,
				                                                finalBlendMode,
					                                                composeLocalSceneWriteMask,
					                                                -1,
					                                                1,
	                                                true,
	                                                "final_effect",
	                                                skinFinalCompositeActive() ||
                                                        ctx.objectDepthGeometryOutputEnabled);
			                    finalMotionWrites = finalMotionPreflight != nullptr;
			                    if (finalMotionWrites) {
			                        finalMotionRT = localMotionTextureForColorTarget(finalMotionName, full);
			                        if (!finalMotionRT) {
			                            finalMotionWrites = false;
			                        } else {
			                            if (finalMotionPreflight->writesMotionCoverageOutput) {
			                                finalMotionCoverageRT =
			                                    localMotionCoverageTextureForColorTarget(finalMotionName, full);
			                                finalMotionCoverageWrites =
			                                    finalMotionCoverageRT != nil;
			                            }
			                            finalMotionPrefersReactiveMask =
			                                finalMotionPreflight->motionOutputPrefersReactiveMask ||
			                                currentMotionPrefersReactiveMask;
			                        }
			                    }
		                }
		                if (finalMotionWrites && finalMotionRT) {
		                    endSceneEncoder(EncoderBreakReason::MotionBoundary);
                            const bool skinFinalNow = skinFinalCompositeActive();
                            const bool clippedFinalNow =
                                skinFinalNow && puppetHasClipPasses;
			                    if (clippedFinalNow ||
			                        !envFlag("SCENE_SHADER_MOTION_MRT_CLEAR", true)) {
			                        clearLocalMotionTexture(finalMotionRT);
			                        if (finalMotionCoverageWrites && finalMotionCoverageRT) {
			                            clearLocalMotionCoverageTexture(finalMotionCoverageRT);
			                        }
			                    }
                            if (puppetSkinTraceObjectId() >= 0 && obj.id == puppetSkinTraceObjectId()) {
                                sLog.out("[PuppetSkinTrace] frame=", ctx.frameIndex,
                                         " obj=", obj.id,
                                         " route=composite_motion skinFinal=", skinFinalNow ? 1 : 0,
                                         " clipped=", clippedFinalNow ? 1 : 0,
                                         " pass=", sceneCompositePass->shaderName,
                                         " hasSkin=", puppetSkinning.has_value() ? 1 : 0);
                            }
                            bool drewWithMotion = false;
                            size_t finalPartitionDrawCount = 0;
                            if (clippedFinalNow) {
                                const PuppetClipGraphDrawResult clipResult =
                                    drawFinalPuppetClipGraph(
                                        finalMotionRT,
                                        finalMotionCoverageWrites ? finalMotionCoverageRT : nil,
                                        true,
                                        "final_motion");
                                drewWithMotion = clipResult.success;
                            } else {
                                std::optional<std::array<WEQuadVertex, 6>> finalCustomVertices =
                                    skinFinalNow ? std::nullopt
                                                 : std::optional<std::array<WEQuadVertex, 6>>(compositeClipQuad);
                                m_activePuppetSkinning = skinFinalNow ? &*puppetSkinning : nullptr;
                                auto drawMotionPartition = [&](bool preserveColor,
                                                               bool knownEmpty,
                                                               std::optional<MTLClearColor> clearColor,
                                                               bool preserveMotion) {
                                    return drawWEFullscreen(
                                        cmd, assets, scene, *sceneCompositePass, full,
                                        texSlots, &texNames, samplers, combos,
                                        blendOverride, sceneCompositeAlpha,
                                        sceneCompositeColor4,
                                        skinFinalNow
                                            ? std::optional<glm::mat4>(puppetModel)
                                            : std::nullopt,
                                        std::nullopt,
                                        skinFinalNow
                                            ? std::optional<glm::mat4>(puppetMvp)
                                            : std::nullopt,
                                        sceneCompositeScissor,
                                        applyAspectFitFinal
                                            ? std::optional<vector_float2>(objPosScale)
                                            : std::nullopt,
                                        applyAspectFitFinal
                                            ? std::optional<vector_float2>(objPosOffset)
                                            : std::nullopt,
                                        WEQuadSpace::Scene, finalCustomVertices,
                                        preserveColor, knownEmpty, timeSeconds,
                                        &ctx.encoderBoundaryStats,
                                        StandaloneEncoderSource::Motion,
                                        clearColor, composeLocalSceneWriteMask, nil,
                                        finalMotionRT, ctx.dtSeconds, currentMotion,
                                        finalMotionCoverageRT, finalMotionPreflight,
                                        false, std::nullopt, nullptr, nullptr,
                                        preserveMotion);
                                };
                                if (skinFinalNow && partitionFinalPuppetDraw) {
                                    bool allSlices = true;
                                    const auto& runs =
                                        puppetEffectRuntimePlan->topology.orderedRuns;
                                    for (size_t runIndex = 0;
                                         runIndex < runs.size(); ++runIndex) {
                                        const auto& run = runs[runIndex];
                                        puppetSkinning->selectVertices(
                                            run.indexOffset, run.indexCount);
                                        if (!installFinalPuppetEffectDomainTransform(
                                                runIndex)) {
                                            allSlices = false;
                                            break;
                                        }
                                        const bool first = runIndex == 0;
                                        const bool drewSlice = drawMotionPartition(
                                            first ? preserve : true,
                                            first ? fullKnownEmpty : false,
                                            first && fullKnownEmpty
                                                ? std::optional<MTLClearColor>(finalSceneClear)
                                                : std::nullopt,
                                            !first);
                                        m_activeEffectDomainTransform = nullptr;
                                        allSlices = allSlices && drewSlice;
                                        if (!drewSlice) break;
                                        ++finalPartitionDrawCount;
                                    }
                                    puppetSkinning->selectAllVertices();
                                    drewWithMotion =
                                        allSlices && finalPartitionDrawCount == runs.size();
                                } else {
                                    drewWithMotion = drawMotionPartition(
                                        preserve, fullKnownEmpty,
                                        fullKnownEmpty
                                            ? std::optional<MTLClearColor>(finalSceneClear)
                                            : std::nullopt,
                                        false);
                                    finalPartitionDrawCount = drewWithMotion ? 1 : 0;
                                }
                                m_activePuppetSkinning = nullptr;
                            }
			                    if (drewWithMotion) {
			                        if (!clippedFinalNow) {
                                    frameStats.renderEncoders += finalPartitionDrawCount;
	                                frameStats.sceneEncoders += finalPartitionDrawCount;
                                    for (size_t draw = 0; draw < finalPartitionDrawCount; ++draw) {
                                        ctx.encoderBoundaryStats.noteLegacyStandalone(
                                            StandaloneEncoderSource::Motion);
                                    }
                                        }
	                                    if (finalMotionCoverageWrites && finalMotionCoverageRT) {
	                                        scheduleCoverageDump(cmd, finalMotionCoverageRT,
	                                                             "final_effect_coverage_target");
	                                    }
		                                    id<MTLTexture> finalMotionCoverageForCopy =
		                                        (finalMotionCoverageWrites && finalMotionCoverageRT)
		                                            ? finalMotionCoverageRT
		                                            : nil;
					                        encodeLocalMotionToTemporal(finalMotionRT, finalMotionCoverageForCopy,
					                                                    compositeClipQuad, sceneCompositeScissor,
					                                                    true,
					                                                    finalMotionPrefersReactiveMask,
					                                                    true,
					                                                    false,
					                                                    skinFinalNow);
		                        wroteFull = true;
		                    }
	                }
	            }
	            if (!wroteFull) {
                    const bool skinFinalNow = skinFinalCompositeActive();
                    if (puppetSkinTraceObjectId() >= 0 && obj.id == puppetSkinTraceObjectId()) {
                        sLog.out("[PuppetSkinTrace] frame=", ctx.frameIndex,
                                 " obj=", obj.id,
                                 " route=composite skinFinal=", skinFinalNow ? 1 : 0,
                                 " clipped=", (skinFinalNow && puppetHasClipPasses) ? 1 : 0,
                                 " pass=", sceneCompositePass->shaderName,
                                 " hasSkin=", puppetSkinning.has_value() ? 1 : 0);
                    }
                    if (skinFinalNow && puppetHasClipPasses) {
                        const PuppetClipGraphDrawResult clipResult =
                            drawFinalPuppetClipGraph(nil, nil, false, "final_color");
                        wroteFull = clipResult.success;
                    } else {
	                    const Metal::WEPipeline* finalPreflight = nullptr;
		                    Metal::OptionalSignpostScope spFinalEncoderDraw(signpostProfile, "image.final_encoder_draw");
		                    id<MTLRenderCommandEncoder> enc = ensureSceneEncoder(*sceneCompositePass, full, combos, blendOverride,
		                                                                         preserve, fullKnownEmpty,
		                                                                         fullKnownEmpty ? finalSceneClear : std::nullopt,
		                                                                         composeLocalSceneWriteMask,
		                                                                         &finalPreflight);
                        std::optional<std::array<WEQuadVertex, 6>> finalCustomVertices =
                            skinFinalNow ? std::nullopt
                                         : std::optional<std::array<WEQuadVertex, 6>>(compositeClipQuad);
                        m_activePuppetSkinning = skinFinalNow ? &*puppetSkinning : nullptr;
                        auto drawColorPartition = [&]() {
                            return drawWEFullscreenIntoEncoder(
                                enc, assets, scene, *sceneCompositePass, full,
                                texSlots, &texNames, samplers, combos,
                                blendOverride, sceneCompositeAlpha,
                                sceneCompositeColor4,
                                skinFinalNow
                                    ? std::optional<glm::mat4>(puppetModel)
                                    : std::nullopt,
                                std::nullopt,
                                skinFinalNow
                                    ? std::optional<glm::mat4>(puppetMvp)
                                    : std::nullopt,
                                sceneCompositeScissor,
                                applyAspectFitFinal
                                    ? std::optional<vector_float2>(objPosScale)
                                    : std::nullopt,
                                applyAspectFitFinal
                                    ? std::optional<vector_float2>(objPosOffset)
                                    : std::nullopt,
                                WEQuadSpace::Scene, finalCustomVertices,
                                timeSeconds, &sceneBindings,
                                composeLocalSceneWriteMask, -1,
                                sceneTextureSpaceStrengthScale,
                                sceneTextureSpacePositionScale,
                                sceneTextureSpacePositionOffset,
                                sceneTextureSpaceScalarScale,
                                finalPreflight);
                        };
                        if (enc && skinFinalNow && partitionFinalPuppetDraw) {
                            bool allSlices = true;
                            size_t drawnSlices = 0;
                            const auto& runs =
                                puppetEffectRuntimePlan->topology.orderedRuns;
                            for (const auto& run : runs) {
                                const size_t runIndex = drawnSlices;
                                puppetSkinning->selectVertices(
                                    run.indexOffset, run.indexCount);
                                if (!installFinalPuppetEffectDomainTransform(
                                        runIndex)) {
                                    allSlices = false;
                                    break;
                                }
                                const bool drewSlice = drawColorPartition();
                                m_activeEffectDomainTransform = nullptr;
                                allSlices = allSlices && drewSlice;
                                if (!drewSlice) break;
                                ++drawnSlices;
                            }
                            puppetSkinning->selectAllVertices();
                            wroteFull = allSlices && drawnSlices == runs.size();
                        } else {
                            wroteFull = enc && drawColorPartition();
                        }
                        m_activePuppetSkinning = nullptr;
                    }
            }
            }
        } else {
            if (deferComposeSceneComposites) {
                flushComposeDeferredSceneCompositesCtx(ctx);
            }
            const FragmentUniforms u{timeSeconds, vector_float2{(float)full.width, (float)full.height}, sceneMaskFlipYDefaultOn(),
                                     vector_float2{1.0f, 1.0f},
                                     vector_float2{0.0f, 0.0f}};
            endSceneEncoder(EncoderBreakReason::ObjectLocalPasses);
            wroteFull = drawFullscreen(
                cmd, full, texSlots, Metal::ShaderKind::Copy, 0, blend, u,
                fullCompositeScissor, preserve, fullKnownEmpty,
                fullKnownEmpty ? finalSceneClear : std::nullopt,
                "fullComposite", &ctx.encoderBoundaryStats,
                StandaloneEncoderSource::Fallback);
        }
    }
    if (wroteFull) {
        if (pendingObjectMotionCoverageExact &&
            objectMotionGeometryIndex.has_value()) {
            (void)registerObjectMotionCoverageCtx(
                ctx,
                obj.id,
                *objectMotionGeometryIndex,
                pendingObjectMotionCoverageTexture,
                pendingObjectMotionCoverageQuad,
                pendingObjectMotionCoverageAlphaScale);
        }
        if (dumpObjectRt) {
            flushComposeDeferredSceneCompositesCtx(ctx);
            endSceneEncoder(EncoderBreakReason::Debug);
            dumpObjectRtTexture(full, "scene_after");
        }
        fullKnownEmpty = false;
        if (!(obj.colorBlendMode > 0 && m_we)) {
            invalidateFullPingPongSync();
        }
    }

    // Clear puppet skinning state at end of object rendering.
    m_activePuppetSkinning = nullptr;
}

} // namespace SceneRuntime
