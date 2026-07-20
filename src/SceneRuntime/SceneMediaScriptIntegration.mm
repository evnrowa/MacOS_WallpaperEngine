#import "SceneMediaScriptIntegration.h"

#import <Foundation/Foundation.h>

#include "NowPlayingState.h"
#include "RuntimeEnvOptions.h"
#include "SceneRuntime.h"
#include "TextureBindingResolver.h"
#include "Script/WEScriptRuntime.h"

#include "WallpaperEngine/Logging/Log.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>

namespace SceneRuntime {

static std::optional<float> mediaEnvFloatValue(const char* name) {
    static std::unordered_map<const char*, std::optional<float>> s_ptrCache;
    auto it = s_ptrCache.find(name);
    if (it != s_ptrCache.end()) return it->second;

    const char* s = cachedGetenv(name);
    if (!s || !*s) {
        s_ptrCache.emplace(name, std::nullopt);
        return std::nullopt;
    }
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (!end || *end != '\0' || !std::isfinite(v)) {
        s_ptrCache.emplace(name, std::nullopt);
        return std::nullopt;
    }
    s_ptrCache.emplace(name, v);
    return v;
}

// Build now-playing media state from live NowPlaying / SCENE_MEDIA_* and deliver it to the JS scripts as
// mediaPropertiesChanged / mediaPlaybackChanged / mediaThumbnailChanged — only when the state
// changes (tracked via scene.lastMediaSignature). This drives the author's media UI (cover
// panel expand, clock reposition, theme color). Order matters: properties, then playback, then thumbnail LAST — the
// cover placeholder's show() fires from mediaThumbnailChanged once state is already PLAYING.
static std::string artworkFileSignature(const std::string& path) {
    if (path.empty()) return {};
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return path;
    const std::string statKey = std::to_string((long long)st.st_mtimespec.tv_sec) + ":" +
                                std::to_string((long long)st.st_mtimespec.tv_nsec) + ":" +
                                std::to_string((long long)st.st_size);
    struct CachedSignature {
        std::string statKey;
        std::string signature;
    };
    static std::mutex mtx;
    static std::unordered_map<std::string, CachedSignature> cache;
    {
        std::lock_guard<std::mutex> lk(mtx);
        auto it = cache.find(path);
        if (it != cache.end() && it->second.statKey == statKey) {
            return it->second.signature;
        }
    }

    std::string signature = path + ":" + statKey;
    @autoreleasepool {
        NSString* nsPath = [NSString stringWithUTF8String:path.c_str()];
        NSData* data = nsPath ? [NSData dataWithContentsOfFile:nsPath
                                                       options:NSDataReadingMappedIfSafe
                                                         error:nil] : nil;
        if (data) {
            const uint8_t* bytes = static_cast<const uint8_t*>(data.bytes);
            const size_t len = static_cast<size_t>(data.length);
            uint64_t hash = 1469598103934665603ULL;
            for (size_t i = 0; i < len; ++i) {
                hash ^= bytes[i];
                hash *= 1099511628211ULL;
            }
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%016llx",
                          static_cast<unsigned long long>(hash));
            signature = path + ":" + std::to_string((long long)st.st_size) + ":" + buf;
        }
    }
    {
        std::lock_guard<std::mutex> lk(mtx);
        cache[path] = CachedSignature{statKey, signature};
    }
    return signature;
}

static ScriptSharedColorInputs resolveArtworkColorInputsFromPath(const std::string& path,
                                                                 const char* debugLabel) {
    if (path.empty() || path[0] != '/') return {};
    const std::string key = artworkFileSignature(path);
    if (key.empty() || key == path) return {};
    struct CachedPalette {
        bool ok = false;
        ScriptSharedColorInputs colors;
    };
    static std::mutex mtx;
    static std::unordered_map<std::string, CachedPalette> cache;
    {
        std::lock_guard<std::mutex> lk(mtx);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second.ok ? it->second.colors : ScriptSharedColorInputs{};
    }

    glm::vec3 primary(1.0f), secondary(0.0f), tertiary(1.0f);
    CachedPalette result;
    result.ok = extractExternalArtworkColors(path, primary, secondary, tertiary);
    if (result.ok) {
        result.colors.primary = primary;
        result.colors.secondary = secondary;
        result.colors.tertiary = tertiary;
    }
    {
        std::lock_guard<std::mutex> lk(mtx);
        cache[key] = result;
    }
    if (envFlag("SCENE_MEDIA_DEBUG", false)) {
        static std::string lastLogKey;
        const std::string logKey = std::string(debugLabel ? debugLabel : "art") + "|" + key;
        if (logKey != lastLogKey) {
            lastLogKey = logKey;
            sLog.out("[MediaDbg] colors ", debugLabel ? debugLabel : "art", "=", path,
                     " ok=", result.ok ? 1 : 0,
                     result.ok ? " primary=" : "",
                     result.ok ? std::to_string(primary.r) + "," + std::to_string(primary.g) + "," + std::to_string(primary.b) : "");
        }
    }
    return result.ok ? result.colors : ScriptSharedColorInputs{};
}

static ScriptSharedColorInputs resolveEnvMediaArtworkColorInputs() {
    auto envStr = [](const char* k) -> std::string { const char* v = std::getenv(k); return v ? std::string(v) : std::string(); };
    if (!playbackStateExpandsMediaUi(envStr("SCENE_MEDIA_PLAYBACK"))) return {};
    if (!envStr("SCENE_MEDIA_PRIMARY_COLOR").empty()) return {};
    return resolveArtworkColorInputsFromPath(envStr("SCENE_MEDIA_THUMBNAIL"), "envThumb");
}

static ScriptSharedColorInputs resolveLiveMediaArtworkColorInputs(const NowPlayingSnapshot& np) {
    if (!nowPlayingMediaUiActive(np) || np.thumbnailPath.empty()) return {};
    return resolveArtworkColorInputsFromPath(np.thumbnailPath, "liveThumb");
}

ScriptSharedColorInputs resolveNativeMediaArtworkColorInputs() {
    const NowPlayingSnapshot np = nowPlaying().get();
    if (nowPlayingMediaUiActive(np) && !np.hasColors) {
        if (const auto live = resolveLiveMediaArtworkColorInputs(np); live.primary) return live;
    }
    return resolveEnvMediaArtworkColorInputs();
}

// Debug-only: drive the live now-playing (np) code path from headless so the media UI can be
// validated without a real Apple Music/Spotify poll. Mirrors what MacApp's NPPollOnce publishes
// (active + thumbnail + main.mm-equivalent extracted colors). Default OFF; like SCENE_FAKE_CLOCK.
void maybeInjectFakeNowPlaying(float sceneTimeSeconds) {
    static const bool kFake = envFlag("SCENE_FAKE_NOWPLAYING", false);
    if (!kFake) return;
    auto envStr = [](const char* k) -> std::string { const char* v = std::getenv(k); return v ? std::string(v) : std::string(); };
    // SCENE_FAKE_NOWPLAYING_START_AT=<sec>: keep the player absent until this scene time so the
    // mid-session play edge (user presses play while the wallpaper is already running — the live
    // entry-animation scenario) can be exercised headlessly, like STOP_AT for the pause edge.
    static const float startAt = mediaEnvFloatValue("SCENE_FAKE_NOWPLAYING_START_AT").value_or(-1.0f);
    if (startAt >= 0.0f && sceneTimeSeconds < startAt) {
        // Inject an ACTIVE but stopped player (not an absent snapshot): np.active must be true
        // or the SCENE_MEDIA_* env vars used to describe the upcoming track would open the
        // env-media fallback path and expand the UI before the start edge.
        NowPlayingSnapshot stopped;
        stopped.active = true;
        stopped.playback = "stopped";
        nowPlaying().set(stopped);
        return;
    }
    NowPlayingSnapshot snap;
    snap.active = true;
    const std::string pb = envStr("SCENE_MEDIA_PLAYBACK");
    snap.playback = pb.empty() ? std::string("playing") : pb;
    // SCENE_FAKE_NOWPLAYING_STOP_AT=<sec>: flip to paused after this scene time so the stop/collapse
    // transition can be exercised headlessly (reveal completes, then the reverse animation collapses).
    static const float stopAt = mediaEnvFloatValue("SCENE_FAKE_NOWPLAYING_STOP_AT").value_or(-1.0f);
    if (stopAt >= 0.0f && sceneTimeSeconds >= stopAt) snap.playback = "paused";
    // SCENE_FAKE_NOWPLAYING_RESTART_AT=<sec>: resume playing after STOP_AT so the
    // play -> pause -> REPLAY cycle (the user's everyday toggle) can be exercised headlessly.
    static const float restartAt = mediaEnvFloatValue("SCENE_FAKE_NOWPLAYING_RESTART_AT").value_or(-1.0f);
    if (restartAt >= 0.0f && sceneTimeSeconds >= restartAt) snap.playback = pb.empty() ? "playing" : pb;
    // SCENE_FAKE_NOWPLAYING_STOPPED_AT=<sec>: playback STOPS (player still running, nothing
    // playing) so the instant default-cover swap on STOP can be exercised, distinct from the
    // paused edge. Injects ACTIVE+stopped — an inactive snapshot would hand control back to the
    // SCENE_MEDIA_* env fallback used to describe the track (the cont.45 START_AT lesson).
    static const float stoppedAt = mediaEnvFloatValue("SCENE_FAKE_NOWPLAYING_STOPPED_AT").value_or(-1.0f);
    if (stoppedAt >= 0.0f && sceneTimeSeconds >= stoppedAt) {
        NowPlayingSnapshot stopped;
        stopped.active = true;
        stopped.playback = "stopped";
        nowPlaying().set(stopped);
        return;
    }
    snap.title = envStr("SCENE_MEDIA_TITLE");
    snap.artist = envStr("SCENE_MEDIA_ARTIST");
    snap.album = envStr("SCENE_MEDIA_ALBUM");
    snap.durationSeconds = std::max(0.0f, mediaEnvFloatValue("SCENE_MEDIA_DURATION").value_or(0.0f));
    const float defaultPosition = std::max(0.0f, sceneTimeSeconds - std::max(0.0f, startAt));
    snap.positionSeconds = std::max(0.0f, mediaEnvFloatValue("SCENE_MEDIA_POSITION").value_or(defaultPosition));
    if (snap.durationSeconds > 0.0) {
        snap.positionSeconds = std::min(snap.positionSeconds, snap.durationSeconds);
    }
    // Prefer the fake-specific artwork var: it lets the inactive phases (START_AT pre-phase,
    // STOPPED_AT player-quit) stay clean of the SCENE_MEDIA_* env fallback paths entirely.
    std::string thumb = envStr("SCENE_FAKE_NOWPLAYING_THUMBNAIL");
    if (thumb.empty()) thumb = envStr("SCENE_MEDIA_THUMBNAIL");
    if (!thumb.empty()) {
        snap.hasThumbnail = true;
        snap.thumbnailPath = thumb;
        glm::vec3 p(1.0f), s(0.0f), t(1.0f);
        if (extractExternalArtworkColors(thumb, p, s, t)) {
            snap.hasColors = true;
            snap.primaryColor[0] = p.x; snap.primaryColor[1] = p.y; snap.primaryColor[2] = p.z;
            snap.secondaryColor[0] = s.x; snap.secondaryColor[1] = s.y; snap.secondaryColor[2] = s.z;
            snap.tertiaryColor[0] = t.x; snap.tertiaryColor[1] = t.y; snap.tertiaryColor[2] = t.z;
        }
    }
    nowPlaying().set(snap);
}

static std::string mediaColorSignature(const MediaEventData& d) {
    if (!d.hasColors) return "colors=0";
    char buf[192];
    std::snprintf(buf, sizeof(buf),
                  "colors=1:%.4f,%.4f,%.4f:%.4f,%.4f,%.4f:%.4f,%.4f,%.4f",
                  d.primaryColor.x, d.primaryColor.y, d.primaryColor.z,
                  d.secondaryColor.x, d.secondaryColor.y, d.secondaryColor.z,
                  d.tertiaryColor.x, d.tertiaryColor.y, d.tertiaryColor.z);
    return std::string(buf);
}

static std::string mediaTimelineSignature(const MediaEventData& d) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "timeline=%d:%.3f:%.3f",
                  d.timelineEnabled ? 1 : 0,
                  d.timelinePosition,
                  d.timelineDuration);
    return std::string(buf);
}

std::string scriptSharedColorDebugSnapshot(WEScriptRuntime* rt) {
    if (!rt) return {};
    return rt->evalScript(
        "(function(){"
        "function f(v){return v&&typeof v==='object'?"
        "[Number(v.x).toFixed(3),Number(v.y).toFixed(3),Number(v.z).toFixed(3)].join(','):'nil';}"
        "if(!globalThis.shared)return 'shared=nil';"
        "return 'mText='+f(shared.mTextColor)+' textAni='+f(shared.textColorAni)+"
        "' mMixed='+f(shared.mMixedColor)+' mixedAni='+f(shared.mixedColorAni)+"
        "' mBg='+f(shared.mBgColor)+' bgAni='+f(shared.bgColorAni)+"
        "' b='+shared.b+' c='+shared.c+' mafeia='+shared.mafeia+' mafeib='+shared.mafeib;"
        "})()");
}

static void fillFallbackMediaEventColors(const ScriptSharedState& sharedState, MediaEventData& d) {
    if (!d.hasThumbnail || d.hasColors) return;
    if (sharedState.active) {
        d.primaryColor = ScriptVec3(sharedState.textColor.x, sharedState.textColor.y, sharedState.textColor.z);
        d.secondaryColor = ScriptVec3(sharedState.mixedColor.x, sharedState.mixedColor.y, sharedState.mixedColor.z);
        d.tertiaryColor = ScriptVec3(sharedState.backgroundColor.x, sharedState.backgroundColor.y, sharedState.backgroundColor.z);
    } else {
        d.primaryColor = ScriptVec3(0.85, 0.85, 0.85);
        d.secondaryColor = ScriptVec3(0.65, 0.65, 0.65);
        d.tertiaryColor = ScriptVec3(0.75, 0.75, 0.75);
    }
    d.hasColors = true;
}

static double mediaEventLuminance(const ScriptVec3& c) {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

static void fillMediaEventReadableColors(const ScriptSharedState& sharedState, MediaEventData& d) {
    if (sharedState.active) {
        d.textColor = ScriptVec3(sharedState.textColor.x, sharedState.textColor.y, sharedState.textColor.z);
    } else if (d.hasColors) {
        const double bgLum = mediaEventLuminance(d.primaryColor);
        d.textColor = (bgLum < 0.5) ? ScriptVec3(1.0, 1.0, 1.0) : ScriptVec3(0.0, 0.0, 0.0);
    } else {
        d.textColor = ScriptVec3(1.0, 1.0, 1.0);
    }
    const double contrastLum = mediaEventLuminance(d.hasColors ? d.primaryColor : d.textColor);
    d.highContrastColor = (contrastLum < 0.5) ? "white" : "black";
}

void dispatchMediaEventsFromEnv(SceneRuntime& scene, const ScriptSharedState& sharedState,
                                       float timeSeconds) {
    if (!scene.scriptRuntime) return;
    auto envStr = [](const char* k) -> std::string { const char* v = std::getenv(k); return v ? std::string(v) : std::string(); };
    auto envMediaThumbnailPresent = [&]() -> bool {
        std::string ht = envStr("SCENE_MEDIA_HAS_THUMBNAIL");
        std::transform(ht.begin(), ht.end(), ht.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return ht == "1" || ht == "true" || ht == "yes" || ht == "on" ||
               !envStr("SCENE_MEDIA_THUMBNAIL").empty() ||
               !envStr("SCENE_MEDIA_THUMBNAIL_TEXTURE").empty() ||
               !envStr("SCENE_MEDIA_PREVIOUS_THUMBNAIL_TEXTURE").empty();
    };
    // Prefer the live now-playing state (AppleScript poll); fall back to SCENE_MEDIA_* for tests.
    const NowPlayingSnapshot np = nowPlaying().get();
    const std::string envPlayback = envStr("SCENE_MEDIA_PLAYBACK");
    const bool hasEnvPlayback = !envPlayback.empty();
    const bool liveMediaActive = nowPlayingMediaActive(np);
    const bool envMediaActive = !np.active && envMediaThumbnailPresent() &&
                                playbackStateHasCurrentMedia(envPlayback);
    const bool liveMediaUiActive = nowPlayingMediaUiActive(np);
    const bool envMediaUiActive = !np.active && envMediaThumbnailPresent() &&
                                  playbackStateExpandsMediaUi(envPlayback);
    std::string playback = normalizedPlaybackState(np.active ? np.playback : envPlayback);
    if (playback.empty() && (liveMediaActive || envMediaActive)) {
        playback = "playing";
    }
    const bool liveMediaUiInactive = np.active && !liveMediaUiActive;
    const bool envMediaUiInactive = !np.active && hasEnvPlayback && !envMediaUiActive;
    if ((liveMediaUiInactive || envMediaUiInactive) && scene.lastMediaSignature.empty()) {
        // If the wallpaper starts while the player is already paused/stopped, Wallpaper Engine
        // leaves author defaults intact. Sending an initial thumbnail(false) event would hide
        // media's default background via the scene's mediaThumbnailChanged handlers. Once the
        // wallpaper has seen a playing event, paused must still be delivered as PAUSED below
        // instead of being rewritten into STOPPED at the host layer.
        return;
    }
    if ((liveMediaUiInactive || envMediaUiInactive) &&
        !playbackStateHasCurrentMedia(playback)) {
        playback = "stopped";
    } else if (!np.active && !hasEnvPlayback && !envMediaUiActive && !scene.lastMediaSignature.empty()) {
        // A live player disappeared/stopped after having driven the UI; send one stopped
        // transition so the author's hide() path can run instead of leaving the panel open.
        playback = "stopped";
    }
    if (playback.empty()) return;  // no media source active → leave scripts in their no-media state
    MediaEventData d;
    if (playback == "playing" || playback == "1") d.playbackState = 1;
    else if (playback == "paused") d.playbackState = 2;
    else d.playbackState = 0;  // stopped / unknown
    const bool liveMediaDataActive = np.active && nowPlayingMediaActive(np) &&
                                     playbackStateHasCurrentMedia(playback);
    const bool envMediaDataActive = !np.active && envMediaThumbnailPresent() &&
                                    playbackStateHasCurrentMedia(envPlayback);
    // WE keeps hasThumbnail TRUE while paused (artwork persists; user-confirmed: pause keeps
    // the album cover, only STOP swaps to the default cover instantly). Follow the DATA
    // predicate, not the UI predicate, so the paused edge produces no thumbnail event.
    if (np.active) {
        d.hasThumbnail = liveMediaDataActive;
        if (liveMediaDataActive) {
            d.title = np.title; d.artist = np.artist; d.album = np.album;
            d.timelineDuration = std::max(0.0, np.durationSeconds);
            d.timelinePosition = std::max(0.0, np.positionSeconds);
        }
    } else {
        d.hasThumbnail = envMediaDataActive;
        if (envMediaDataActive) {
            d.title = envStr("SCENE_MEDIA_TITLE");
            d.artist = envStr("SCENE_MEDIA_ARTIST");
            d.album = envStr("SCENE_MEDIA_ALBUM");
            d.timelineDuration = std::max(0.0f, mediaEnvFloatValue("SCENE_MEDIA_DURATION").value_or(0.0f));
            d.timelinePosition = std::max(0.0f, mediaEnvFloatValue("SCENE_MEDIA_POSITION").value_or(0.0f));
        }
    }
    d.timelineEnabled = liveMediaDataActive || envMediaDataActive;
    if (d.timelineDuration > 0.0) {
        d.timelinePosition = std::min(d.timelinePosition, d.timelineDuration);
    }
    auto parseVec3 = [](const std::string& s, ScriptVec3& out) -> bool {
        return !s.empty() && std::sscanf(s.c_str(), "%lf %lf %lf", &out.x, &out.y, &out.z) == 3;
    };
    d.hasColors = envMediaUiActive && parseVec3(envStr("SCENE_MEDIA_PRIMARY_COLOR"), d.primaryColor);
    if (envMediaUiActive) parseVec3(envStr("SCENE_MEDIA_SECONDARY_COLOR"), d.secondaryColor);
    if (envMediaUiActive) parseVec3(envStr("SCENE_MEDIA_TERTIARY_COLOR"), d.tertiaryColor);
    if (!d.hasColors && envMediaUiActive) {
        const ScriptSharedColorInputs colors = resolveEnvMediaArtworkColorInputs();
        if (colors.primary) {
            const glm::vec3 p = *colors.primary;
            const glm::vec3 s = colors.secondary.value_or(p);
            const glm::vec3 t = colors.tertiary.value_or(s);
            d.primaryColor = ScriptVec3(p.x, p.y, p.z);
            d.secondaryColor = ScriptVec3(s.x, s.y, s.z);
            d.tertiaryColor = ScriptVec3(t.x, t.y, t.z);
            d.hasColors = true;
        }
    }
    if (!d.hasColors && liveMediaUiActive && np.hasColors) {
        d.primaryColor = ScriptVec3(np.primaryColor[0], np.primaryColor[1], np.primaryColor[2]);
        d.secondaryColor = ScriptVec3(np.secondaryColor[0], np.secondaryColor[1], np.secondaryColor[2]);
        d.tertiaryColor = ScriptVec3(np.tertiaryColor[0], np.tertiaryColor[1], np.tertiaryColor[2]);
        d.hasColors = true;
    }
    if (!d.hasColors && liveMediaUiActive) {
        const ScriptSharedColorInputs colors = resolveLiveMediaArtworkColorInputs(np);
        if (colors.primary) {
            const glm::vec3 p = *colors.primary;
            const glm::vec3 s = colors.secondary.value_or(p);
            const glm::vec3 t = colors.tertiary.value_or(s);
            d.primaryColor = ScriptVec3(p.x, p.y, p.z);
            d.secondaryColor = ScriptVec3(s.x, s.y, s.z);
            d.tertiaryColor = ScriptVec3(t.x, t.y, t.z);
            d.hasColors = true;
        }
    }
    fillFallbackMediaEventColors(sharedState, d);
    fillMediaEventReadableColors(sharedState, d);
    const std::string thumbSig = np.active ? artworkFileSignature(np.thumbnailPath) :
                                 artworkFileSignature(envStr("SCENE_MEDIA_THUMBNAIL"));
    const std::string playbackSig = playback;
    const std::string propertiesSig = d.title + "|" + d.artist + "|" + d.album;
    const std::string thumbnailSig = std::string(d.hasThumbnail ? "1" : "0") + "|" +
                                     thumbSig + "|" + mediaColorSignature(d);
    const std::string timelineSig = mediaTimelineSignature(d);
    const std::string statusSig = d.timelineEnabled ? "enabled=1" : "enabled=0";
    const std::string sig = playbackSig + "|" + (d.hasThumbnail ? "1" : "0") + "|" +
                            propertiesSig + "|" + thumbSig + "|" + mediaColorSignature(d) + "|" +
                            timelineSig + "|" + statusSig;
    if (sig == scene.lastMediaSignature) return;
    const bool firstMediaDispatch = scene.lastMediaSignature.empty();
    const bool playbackChanged = firstMediaDispatch ||
                                 playbackSig != scene.lastMediaPlaybackSignature;
    const bool propertiesChanged = firstMediaDispatch ||
                                   propertiesSig != scene.lastMediaPropertiesSignature;
    const bool timelineChanged = d.timelineEnabled && d.timelineDuration > 0.0 &&
                                 (firstMediaDispatch ||
                                  timelineSig != scene.lastMediaTimelineSignature);
    const bool statusChanged = firstMediaDispatch ||
                               statusSig != scene.lastMediaStatusSignature;
    auto artworkIdentityFromThumbnailSignature = [](const std::string& sig) -> std::string {
        const size_t first = sig.find('|');
        if (first == std::string::npos) return {};
        const size_t second = sig.find('|', first + 1);
        if (second == std::string::npos || second <= first + 1) return {};
        return sig.substr(first + 1, second - first - 1);
    };
    const bool thumbnailChangedRaw = firstMediaDispatch ||
                                     thumbnailSig != scene.lastMediaThumbnailSignature;
    // Legacy A/B hook for the old pause-as-thumbnail(false) bridge. The current WE-faithful
    // semantics keep artwork data on pause and swap only on STOP.
    const bool suppressThumbnailChangedForUiCollapse =
        envFlag("SCENE_MEDIA_SUPPRESS_PAUSED_THUMB", false) &&
        thumbnailChangedRaw &&
        !firstMediaDispatch &&
        !d.hasThumbnail &&
        playbackStateHasCurrentMedia(playback) &&
        !thumbSig.empty() &&
        thumbSig == artworkIdentityFromThumbnailSignature(scene.lastMediaThumbnailSignature);
    // Pausing the same current track keeps the artwork, so it must not dispatch
    // mediaThumbnailChanged. `thumbnailSig` includes colors; pause intentionally swaps the
    // folded capsule back to the authored/default palette via setBasicColor() below, and that
    // color-signature change alone must not re-enter xy's mediaThumbnailChanged handler. If it
    // does, xy runs hide() from mediaPlaybackChanged(paused) and immediately show() from
    // mediaThumbnailChanged(hasThumbnail=true), leaving stale frame-60 slots for replay.
    const bool pausedEdgeWithMediaData =
        playbackChanged && d.playbackState == 2 && d.hasThumbnail;
    const bool pausedEdgeSameArtwork =
        pausedEdgeWithMediaData &&
        !thumbSig.empty() &&
        thumbSig == artworkIdentityFromThumbnailSignature(scene.lastMediaThumbnailSignature);
    const bool suppressThumbnailChangedForPausedData =
        thumbnailChangedRaw &&
        !firstMediaDispatch &&
        pausedEdgeSameArtwork;
    // REPLAY edge with the SAME artwork: the paused edge suppressed the same-artwork
    // mediaThumbnailChanged(hasThumbnail=true) edge and kept the signature, so resuming the same
    // track produces no thumbnail edge at all. But the paused path ran the author's
    // setBasicColor() (default palette), and the album palette only re-applies through the
    // palette script's mediaThumbnailChanged -> mTextColorUpdate ->
    // mPlayTextUpdateAni wipe chain. Without a forced edge here the clock/date stay at the
    // default color on every second+ playback (user-reported). Title/artist survive because
    // their constants read the shared color globals continuously; the clock applies color only
    // at the wipe animation event.
    const bool forceThumbnailReplayOnResume =
        playbackChanged &&
        d.playbackState == 1 &&
        d.hasThumbnail &&
        !thumbnailChangedRaw &&
        scene.mediaScriptAnimationHadPlayback;
    const bool thumbnailChanged =
        (thumbnailChangedRaw &&
         !suppressThumbnailChangedForUiCollapse &&
         !suppressThumbnailChangedForPausedData) ||
        forceThumbnailReplayOnResume;
    scene.lastMediaSignature = sig;
    scene.lastMediaPlaybackSignature = playbackSig;
    scene.lastMediaPropertiesSignature = propertiesSig;
    scene.lastMediaTimelineSignature = timelineSig;
    scene.lastMediaStatusSignature = statusSig;
    if (!suppressThumbnailChangedForUiCollapse &&
        !suppressThumbnailChangedForPausedData) {
        scene.lastMediaThumbnailSignature = thumbnailSig;
    }
    if (playbackChanged) {
        // Primary media-edge owner: JS dispatch sees normalized live/env signatures first.
        // appendMediaScriptAnimationRoots() has a matching fallback for legacy native-root
        // paths that observe playback state without a fresh JS media event.
        if (d.playbackState == 1 && d.hasThumbnail) {
            if (!scene.mediaScriptAnimationPlaying) {
                scene.mediaScriptAnimationPlaying = true;
                scene.mediaScriptAnimationStartTime = std::max(0.0f, timeSeconds);
            }
            scene.mediaScriptAnimationHadPlayback = true;
        } else if (scene.mediaScriptAnimationPlaying || scene.mediaScriptAnimationHadPlayback) {
            scene.mediaScriptAnimationPlaying = false;
            scene.mediaScriptAnimationStopTime = std::max(0.0f, timeSeconds);
        }
    }
    int n1 = 0;
    int n2 = 0;
    int n3 = 0;
    int n4 = 0;
    int n5 = 0;
    // Keep the initial WE-observed ordering, but do not replay thumbnail-driven cover/text
    // transitions for later playback-only or title-only changes.
    if (propertiesChanged) n1 = scene.scriptRuntime->dispatchMediaEvent("mediaPropertiesChanged", d);
    if (playbackChanged) n2 = scene.scriptRuntime->dispatchMediaEvent("mediaPlaybackChanged", d);
    if (timelineChanged) n4 = scene.scriptRuntime->dispatchMediaEvent("mediaTimelineChanged", d);
    if (statusChanged) n5 = scene.scriptRuntime->dispatchMediaEvent("mediaStatusChanged", d);
    if (thumbnailChanged) n3 = scene.scriptRuntime->dispatchMediaEvent("mediaThumbnailChanged", d);
    if (thumbnailChanged && d.hasThumbnail) {
        // Epoch for restartOnMediaThumbnail constant animations (cover crossfade replay).
        scene.lastMediaThumbnailEventTime = timeSeconds;
    }
    // Paused edge with media data persisting (no thumbnail event fires by design): xy's folded
    // capsule returns to the author's default palette via shared.setBasicColor() (user-approved
    // cont.36-42 behavior; in WE the close chain restores it). The resume edge re-applies the
    // album palette through forceThumbnailReplayOnResume. No-op for wallpapers that do not
    // define setBasicColor (media).
    if (suppressThumbnailChangedForUiCollapse || pausedEdgeWithMediaData) {
        scene.scriptRuntime->evalScript(
            "try{if(globalThis.shared&&typeof shared.setBasicColor==='function')"
            "shared.setBasicColor();}catch(e){}");
    }
    if (n3 > 0 && d.hasThumbnail && d.hasColors) {
        scene.scriptRuntime->evalScript(
            "try{if(globalThis.shared&&shared.eventDispatcher&&shared.Event)"
            "shared.eventDispatcher.dispatchEventToAll(new shared.Event('mRefreshTextColor'));}"
            "catch(e){}");
    }
    if (std::getenv("SCENE_JS_ANIM_DEBUG")) {
        sLog.out("[media] dispatched sig='", sig, "' handlers props=", n1, " playback=", n2, " timeline=", n4,
                 " status=", n5, " thumb=", n3,
                 " changed props=", propertiesChanged ? 1 : 0,
                 " playback=", playbackChanged ? 1 : 0,
                 " timeline=", timelineChanged ? 1 : 0,
                 " status=", statusChanged ? 1 : 0,
                 " thumb=", thumbnailChanged ? 1 : 0,
                 " suppressThumbCollapse=", suppressThumbnailChangedForUiCollapse ? 1 : 0,
                 " suppressThumbPaused=", suppressThumbnailChangedForPausedData ? 1 : 0,
                 " state=", d.playbackState, " hasThumb=", (int)d.hasThumbnail,
                 " timelineEnabled=", d.timelineEnabled ? 1 : 0,
                 " position=", d.timelinePosition, " duration=", d.timelineDuration,
                 " hasColors=", (int)d.hasColors);
        sLog.out("[media] shared after dispatch ", scriptSharedColorDebugSnapshot(scene.scriptRuntime.get()));
        const auto& errs = scene.scriptRuntime->errors();
        const size_t begin = errs.size() > 6 ? errs.size() - 6 : 0;
        for (size_t i = begin; i < errs.size(); ++i) sLog.out("[media] recent script error ", errs[i]);
    }
}

void pushSharedColorsToRuntime(SceneRuntime& scene, const ScriptSharedState& sharedState) {
    if (!scene.scriptRuntime || !sharedState.active) return;
    scene.scriptRuntime->setSharedColors(
        ScriptVec3(sharedState.backgroundColor.x, sharedState.backgroundColor.y, sharedState.backgroundColor.z),
        ScriptVec3(sharedState.borderColor.x, sharedState.borderColor.y, sharedState.borderColor.z),
        ScriptVec3(sharedState.textColor.x, sharedState.textColor.y, sharedState.textColor.z),
        ScriptVec3(sharedState.mixedColor.x, sharedState.mixedColor.y, sharedState.mixedColor.z));
}

static std::optional<bool> envFlagOverride(const char* name) {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return std::nullopt;
    std::string v(raw);
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return v == "1" || v == "true" || v == "yes" || v == "on";
}

static bool sceneHasMediaRevealScripts(const SceneRuntime& scene) {
    for (const auto& cs : scene.capturedScripts) {
        const std::string& s = cs.source;
        if (s.find("mediaThumbnailChanged") != std::string::npos ||
            s.find("mediaPlaybackChanged") != std::string::npos ||
            s.find("mediaPropertiesChanged") != std::string::npos ||
            s.find("mPlayTextUpdateAni") != std::string::npos) {
            return true;
        }
    }
    return false;
}

bool sceneHasMediaScriptAnimationRoots(const SceneRuntime& scene) {
    // Static capability check for the author's media scheduler scripts. This deliberately
    // does not inspect live NowPlaying / SCENE_MEDIA_* state: slot priority must not change
    // merely because music is playing in the background while a non-media scene renders.
    if (auto override = envFlagOverride("SCENE_JS_COVER_REVEAL"); override && !*override) {
        return false;
    }
    return sceneHasMediaRevealScripts(scene);
}

bool sceneJsCoverRevealActive(const SceneRuntime& scene) {
    if (auto override = envFlagOverride("SCENE_JS_COVER_REVEAL")) {
        return *override;
    }
    return sceneHasMediaRevealScripts(scene);
}

static bool mediaNativeRootsEnabledForScene(const SceneRuntime& scene) {
    const bool jsOwnsMediaReveal = sceneJsCoverRevealActive(scene);
    if (auto override = envFlagOverride("SCENE_MEDIA_NATIVE_ROOTS")) {
        return jsOwnsMediaReveal ? *override : true;
    }
    // xy's captured CAniClass scheduler owns the real mStart/mStartB media reveal chain.
    // Rebuilding those roots natively in parallel can sample the close root immediately on
    // pause, making the clock/date snap to the collapsed center before the JS close runs.
    return !jsOwnsMediaReveal;
}

bool rendererMediaIntegrationActive() {
    const NowPlayingSnapshot np = nowPlaying().get();
    return mediaUiActiveFromNowPlayingOrEnv(np);
}

bool rendererMediaSignatureStopped(const SceneRuntime& scene) {
    return scene.lastMediaSignature.rfind("stopped|", 0) == 0;
}

void appendMediaScriptAnimationRoots(SceneRuntime& scene,
                                            std::vector<ScriptAnimationRootEvent>& roots,
                                            float timeSeconds) {
    const bool playing = rendererMediaIntegrationActive();
    // This mirrors dispatchMediaEventsFromEnv()'s playback-edge bookkeeping for legacy/no-event
    // paths that still rely on native mStart/mStartB roots. The event dispatcher remains the
    // precise owner for live media signatures; this fallback keeps collapse windows and native
    // roots coherent when no JS media event fires on the current frame.
    if (playing && !scene.mediaScriptAnimationPlaying) {
        scene.mediaScriptAnimationPlaying = true;
        scene.mediaScriptAnimationHadPlayback = true;
        scene.mediaScriptAnimationStartTime = std::max(0.0f, timeSeconds);
    } else if (!playing && scene.mediaScriptAnimationPlaying) {
        scene.mediaScriptAnimationPlaying = false;
        scene.mediaScriptAnimationStopTime = std::max(0.0f, timeSeconds);
    }

    if (!mediaNativeRootsEnabledForScene(scene)) {
        return;
    }

    auto append = [&](const char* name, float t, bool truthyData = false) {
        roots.push_back(ScriptAnimationRootEvent{name, t, truthyData});
    };

    if (scene.mediaScriptAnimationPlaying) {
        const float t = scene.mediaScriptAnimationStartTime;
        append("mStart", t);
        // When the captured JavaScript media scheduler is active, real media callbacks are
        // dispatched by dispatchMediaEventsFromEnv() on signature changes. Re-inserting those
        // callback names into the static animation graph every frame keeps xy's eventDispatcher
        // update-wipe constants alive even while the JS timeline owns the same passes.
        if (!sceneJsCoverRevealActive(scene)) {
            // Legacy/no-JS path: keep the payload-bearing roots so dispatchEventToAll chains
            // parsed from the callbacks can drive color/text update wipes from the playback edge.
            append("mediaThumbnailChanged", t, true);
            append("mediaPropertiesChanged", t, true);
        }
    } else if (scene.mediaScriptAnimationHadPlayback) {
        append("mStartB", scene.mediaScriptAnimationStopTime);
    }
}

} // namespace SceneRuntime
