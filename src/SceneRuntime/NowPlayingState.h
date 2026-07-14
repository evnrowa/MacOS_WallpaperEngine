#pragma once

#include <mutex>
#include <string>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <utility>

namespace SceneRuntime {

// A snapshot of the system now-playing state (Apple Music / Spotify, read via AppleScript on
// macOS since MediaRemote is restricted for 3rd-party apps). The native poll (MacApp) writes it;
// the renderer reads it each frame to dispatch media events and resolve the $mediaThumbnail
// texture. Mirrors the SCENE_MEDIA_* test surface so both feed the same chain.
struct NowPlayingSnapshot {
    bool active = false;          // a supported player is playing or paused
    std::string playback;         // "playing" / "paused" / "stopped"
    std::string title, artist, album;
    bool hasThumbnail = false;
    std::string thumbnailPath;    // absolute path to the artwork file (empty if none)
    double positionSeconds = 0.0;
    double durationSeconds = 0.0;
    bool hasColors = false;
    float primaryColor[3] = {1.0f, 1.0f, 1.0f};
    float secondaryColor[3] = {0.0f, 0.0f, 0.0f};
    float tertiaryColor[3] = {1.0f, 1.0f, 1.0f};
};

inline std::string normalizedPlaybackState(std::string playback) {
    std::transform(playback.begin(), playback.end(), playback.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return playback;
}

inline bool playbackStateIsPlaying(std::string playback) {
    playback = normalizedPlaybackState(std::move(playback));
    return playback == "playing" || playback == "1";
}

inline bool playbackStateHasCurrentMedia(std::string playback) {
    playback = normalizedPlaybackState(std::move(playback));
    return playback.empty() || playback == "playing" || playback == "paused" || playback == "1";
}

inline bool playbackStateExpandsMediaUi(std::string playback) {
    playback = normalizedPlaybackState(std::move(playback));
    return playback.empty() || playback == "playing" || playback == "1";
}

inline bool nowPlayingHasThumbnail(const NowPlayingSnapshot& snap) {
    return snap.hasThumbnail || !snap.thumbnailPath.empty();
}

inline bool nowPlayingMediaActive(const NowPlayingSnapshot& snap) {
    return snap.active && nowPlayingHasThumbnail(snap);
}

inline bool nowPlayingMediaUiActive(const NowPlayingSnapshot& snap) {
    return snap.active && nowPlayingHasThumbnail(snap) &&
           playbackStateExpandsMediaUi(snap.playback);
}

inline bool envValueTruthy(const char* raw) {
    if (!raw || !raw[0]) return false;
    std::string v(raw);
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return v == "1" || v == "true" || v == "yes" || v == "on";
}

inline bool sceneMediaEnvHasThumbnail() {
    return envValueTruthy(std::getenv("SCENE_MEDIA_HAS_THUMBNAIL")) ||
           (std::getenv("SCENE_MEDIA_THUMBNAIL") && std::getenv("SCENE_MEDIA_THUMBNAIL")[0]) ||
           (std::getenv("SCENE_MEDIA_THUMBNAIL_TEXTURE") && std::getenv("SCENE_MEDIA_THUMBNAIL_TEXTURE")[0]) ||
           (std::getenv("SCENE_MEDIA_PREVIOUS_THUMBNAIL_TEXTURE") &&
            std::getenv("SCENE_MEDIA_PREVIOUS_THUMBNAIL_TEXTURE")[0]);
}

inline bool mediaUiActiveFromNowPlayingOrEnv(const NowPlayingSnapshot& snap) {
    if (nowPlayingMediaUiActive(snap)) return true;
    if (snap.active) return false;
    const char* playback = std::getenv("SCENE_MEDIA_PLAYBACK");
    return sceneMediaEnvHasThumbnail() &&
           playbackStateExpandsMediaUi(playback ? std::string(playback) : std::string());
}

inline bool nowPlayingDisabledByEnv() {
    static const bool disabled = [] {
        const char* raw = std::getenv("SCENE_NOWPLAYING_DISABLE");
        if (!raw || !raw[0]) return false;
        std::string v(raw);
        std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return !(v == "0" || v == "false" || v == "no" || v == "off");
    }();
    return disabled;
}

// Thread-safe global now-playing state (the poll runs on a background queue; the renderer reads
// on the render thread). Header-only so both SceneRuntime and MacApp share it without a new TU.
class NowPlaying {
public:
    static NowPlaying& instance() {
        static NowPlaying s;
        return s;
    }
    void set(const NowPlayingSnapshot& snap) {
        if (nowPlayingDisabledByEnv()) return;
        std::lock_guard<std::mutex> lk(m_);
        s_ = snap;
    }
    NowPlayingSnapshot get() const {
        if (nowPlayingDisabledByEnv()) return {};
        std::lock_guard<std::mutex> lk(m_);
        return s_;
    }

private:
    mutable std::mutex m_;
    NowPlayingSnapshot s_;
};

inline NowPlaying& nowPlaying() { return NowPlaying::instance(); }

} // namespace SceneRuntime
