#pragma once

// Texture-binding resolution, including the live/env media-artwork semantics.
// resolveTextureBinding maps a binding name (incl. $mediaThumbnail /
// $mediaPreviousThumbnail) to a Metal texture, preferring live NowPlaying artwork and
// falling back to SCENE_MEDIA_* test overrides; the MediaArtworkRotation tracker holds the
// previous artwork across track changes. Moved verbatim out of SceneRendererHelpers.h.
//
// SENSITIVE: this is the plan's TextureBindingResolver / MediaStateClassifier boundary.
// The live-vs-env media paths are subtle; validate media changes LIVE (headless cannot
// pixel-validate the media UI).

#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <vector>

#include <glm/glm.hpp>

#include "SceneRuntime/NowPlayingState.h"
#include "SceneRuntime/RenderTargetNames.h"
#include "SceneRuntime/RuntimeEnvOptions.h"
#include "SceneRuntime/UserTextureBindings.h"
#include "Metal/RenderTargetPool.h"
#include "Assets/TextureLoader.h"
#include "WallpaperEngine/Assets/AssetLocator.h"
#include "WallpaperEngine/TexturePathUtils.h"
#include "WallpaperEngine/Logging/Log.h"

namespace SceneRuntime {

// A binding name refers to a live runtime render target (RT name or a pool-registered RT).
inline bool isRuntimeTextureBinding(const Metal::RenderTargetPool& rts, const std::string& name) {
    return isRtName(name) || rts.hasRenderTarget(name);
}

inline bool extractExternalArtworkColors(const std::string& path,
                                         glm::vec3& primary,
                                         glm::vec3& secondary,
                                         glm::vec3& tertiary) {
    if (path.empty() || path[0] != '/') return false;
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageSourceRef srcRef = url ? CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr) : nullptr;
        if (!srcRef) return false;
        CGImageRef img = CGImageSourceCreateImageAtIndex(srcRef, 0, nullptr);
        CFRelease(srcRef);
        if (!img) return false;

        constexpr size_t w = 32;
        constexpr size_t h = 32;
        std::vector<uint8_t> pixels(w * h * 4, 0);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        const CGBitmapInfo bitmapInfo =
            static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast) |
            static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big);
        CGContextRef cg = CGBitmapContextCreate(pixels.data(), w, h, 8, w * 4, cs,
                                                 bitmapInfo);
        CGColorSpaceRelease(cs);
        if (!cg) {
            CGImageRelease(img);
            return false;
        }
        CGContextSetBlendMode(cg, kCGBlendModeCopy);
        CGContextDrawImage(cg, CGRectMake(0, 0, w, h), img);
        CGContextRelease(cg);
        CGImageRelease(img);

        double sumR = 0.0, sumG = 0.0, sumB = 0.0, sumW = 0.0;
        double usableSumR = 0.0, usableSumG = 0.0, usableSumB = 0.0, usableSumW = 0.0;
        double bestScore = -1.0;
        double bestR = 1.0, bestG = 1.0, bestB = 1.0;
        for (size_t i = 0; i < w * h; ++i) {
            const uint8_t* px = &pixels[i * 4];
            const double a = px[3] / 255.0;
            if (a <= 0.05) continue;
            double r = (px[0] / 255.0) / a;
            double g = (px[1] / 255.0) / a;
            double b = (px[2] / 255.0) / a;
            r = std::clamp(r, 0.0, 1.0);
            g = std::clamp(g, 0.0, 1.0);
            b = std::clamp(b, 0.0, 1.0);
            const double mx = std::max(r, std::max(g, b));
            const double mn = std::min(r, std::min(g, b));
            const double sat = mx <= 0.0001 ? 0.0 : (mx - mn) / mx;
            const double luma = r * 0.2126 + g * 0.7152 + b * 0.0722;
            const double weight = a * (0.35 + sat);
            sumR += r * weight;
            sumG += g * weight;
            sumB += b * weight;
            sumW += weight;

            const bool nearBlack = mx < 0.14 || luma < 0.10;
            if (!nearBlack) {
                usableSumR += r * weight;
                usableSumG += g * weight;
                usableSumB += b * weight;
                usableSumW += weight;
            }

            // Album art often has black matte/corners around a bright cover. Near-black pixels can
            // have artificially high saturation after compression, so do not let them become the
            // representative accent color that drives xy's border/text palette.
            const double darkPenalty = std::clamp((luma - 0.10) / 0.25, 0.0, 1.0);
            const double score = (sat * 1.3 + (1.0 - std::abs(luma - 0.55))) * darkPenalty;
            if (!nearBlack && score > bestScore) {
                bestScore = score;
                bestR = r;
                bestG = g;
                bestB = b;
            }
        }
        if (sumW <= 0.0) return false;
        const bool useUsableAverage = usableSumW > 0.0 && usableSumW >= sumW * 0.08;
        const double avgR = (useUsableAverage ? usableSumR / usableSumW : sumR / sumW);
        const double avgG = (useUsableAverage ? usableSumG / usableSumW : sumG / sumW);
        const double avgB = (useUsableAverage ? usableSumB / usableSumW : sumB / sumW);
        if (bestScore < 0.0) {
            bestR = avgR;
            bestG = avgG;
            bestB = avgB;
        }
        primary = glm::vec3((float)avgR, (float)avgG, (float)avgB);
        secondary = glm::vec3((float)bestR, (float)bestG, (float)bestB);
        tertiary = glm::vec3((float)((avgR + bestR) * 0.5),
                             (float)((avgG + bestG) * 0.5),
                             (float)((avgB + bestB) * 0.5));
        return true;
    }
}

// Load an external now-playing artwork file (absolute path, outside the wallpaper asset tree)
// into a Metal texture for the $mediaThumbnail system binding. TextureLoader resolves only
// asset-relative paths, so an absolute path (e.g. from the AppleScript bridge or
// SCENE_MEDIA_THUMBNAIL) must be loaded directly. Premultiplied RGBA8 to match the pipeline.
// Do not add a CoreGraphics CTM Y-flip here: the image/effect quad path already samples external
// artwork in the orientation produced by CGBitmapContext. Adding another flip makes album covers
// appear upside down. Cached by path+mtime+size so
// the same path with new content (the bridge overwrites one file per track) reloads.
inline id<MTLTexture> loadExternalArtworkTexture(id<MTLDevice> device, const std::string& path) {
    if (!device || path.empty() || path[0] != '/') return nil;
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return nil;
    // Cache keyed by path+mtime+size. Plain C++ map (ARC manages the id<MTLTexture> values) instead
    // of a static NSMutableDictionary: the cover binds this every frame, and an ObjC static in an
    // inline header across translation units / off the main thread proved crash-prone (EXC_BAD_ACCESS
    // on the cache lookup). A function-local std::unordered_map has well-defined thread-safe init and
    // lifetime; all ObjC/CG work is wrapped in @autoreleasepool so a pool-less render thread is safe.
    const std::string key = path + ":" + std::to_string((long long)st.st_mtimespec.tv_sec) +
                            ":" + std::to_string((long long)st.st_size);
    static std::mutex mtx;
    static std::unordered_map<std::string, id<MTLTexture>> cache;
    {
        std::lock_guard<std::mutex> lk(mtx);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }
    id<MTLTexture> tex = nil;
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageSourceRef srcRef = url ? CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr) : nullptr;
        if (srcRef) {
            CGImageRef img = CGImageSourceCreateImageAtIndex(srcRef, 0, nullptr);
            CFRelease(srcRef);
            if (img) {
                const size_t w = CGImageGetWidth(img), h = CGImageGetHeight(img);
                if (w > 0 && h > 0) {
                    std::vector<uint8_t> rgba((size_t)w * h * 4, 0);
                    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
                    const CGBitmapInfo bitmapInfo =
                        static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast) |
                        static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big);
                    CGContextRef cg = CGBitmapContextCreate(rgba.data(), w, h, 8, w * 4, cs,
                        bitmapInfo);
                    CGColorSpaceRelease(cs);
                    if (cg) {
                        CGContextDrawImage(cg, CGRectMake(0, 0, w, h), img);
                        CGContextRelease(cg);
                        MTLTextureDescriptor* desc = [MTLTextureDescriptor
                            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
                        desc.usage = MTLTextureUsageShaderRead;
                        tex = [device newTextureWithDescriptor:desc];
                        [tex replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:rgba.data() bytesPerRow:(NSUInteger)w * 4];
                    }
                }
                CGImageRelease(img);
            }
        }
    }
    if (tex) { std::lock_guard<std::mutex> lk(mtx); cache[key] = tex; }
    return tex;
}

// Tracks the previous now-playing artwork so $mediaPreviousThumbnail can show the OUTGOING
// art during WE's cover-crossfade window (the blendgradient pass of the standard media-cover
// template). The AppleScript bridge overwrites ONE artwork file per track, so the outgoing
// content only survives as the cached texture — rotate the reference here whenever the
// current artwork's content key (path+mtime+size) changes.
struct MediaArtworkRotation {
    std::mutex m;
    std::string currentKey;
    id<MTLTexture> current = nil;
    id<MTLTexture> previous = nil;
};
inline MediaArtworkRotation& mediaArtworkRotation() {
    static MediaArtworkRotation r;
    return r;
}
inline void rotateMediaArtwork(const std::string& key, id<MTLTexture> tex) {
    auto& r = mediaArtworkRotation();
    std::lock_guard<std::mutex> lk(r.m);
    if (key == r.currentKey) return;
    if (r.current) r.previous = r.current;
    r.current = tex;
    r.currentKey = key;
}
inline id<MTLTexture> previousMediaArtwork() {
    auto& r = mediaArtworkRotation();
    std::lock_guard<std::mutex> lk(r.m);
    return r.previous;
}

inline id<MTLTexture> resolveTextureBinding(Metal::RenderTargetPool& rts,
                                            Assets::TextureLoader& loader,
                                            WallpaperEngine::Assets::AssetLocator& assets,
                                            const std::string& name,
                                            double timeSeconds,
                                            const std::string& fallbackName = std::string(),
                                            const std::string& debugContext = std::string()) {
    if (name.empty()) return nil;
    if (name == "previous") return nil;
    if (name == "$mediaPreviousThumbnail" || name == "$mediaThumbnail") {
        // Prefer the live now-playing artwork (AppleScript poll); fall back to SCENE_MEDIA_* tests.
        const NowPlayingSnapshot np = nowPlaying().get();
        const char* previousOverride = std::getenv("SCENE_MEDIA_PREVIOUS_THUMBNAIL_TEXTURE");
        const char* currentOverride = std::getenv("SCENE_MEDIA_THUMBNAIL_TEXTURE");
        const char* genericOverride = std::getenv("SCENE_MEDIA_THUMBNAIL");
        const char* playbackOverride = std::getenv("SCENE_MEDIA_PLAYBACK");
        const std::string envPlayback = playbackOverride ? std::string(playbackOverride) : std::string();
        const bool envHasArtwork =
            (previousOverride && previousOverride[0]) ||
            (currentOverride && currentOverride[0]) ||
            (genericOverride && genericOverride[0]);
        // WE semantics (user-confirmed): a paused player KEEPS its artwork; only stop/quit
        // swaps to the authored default instantly. Bind the artwork whenever there is current
        // media (playing or paused); 'stopped' fails playbackStateHasCurrentMedia and unbinds
        // immediately. The SCENE_MEDIA_* test path follows the same DATA predicate so paused
        // headless/env tests do not diverge from live now-playing snapshots.
        const bool liveArtworkActive =
            !np.thumbnailPath.empty() &&
            nowPlayingMediaActive(np) &&
            playbackStateHasCurrentMedia(np.playback);
        const bool envArtworkActive = !np.active && envHasArtwork &&
                                      playbackStateHasCurrentMedia(envPlayback);
        const bool mediaArtworkActive = liveArtworkActive || envArtworkActive;
        const char* chosen = nullptr;
        // The xy media cover samples $mediaPreviousThumbnail (its steady-state displayed art; the
        // engine crossfades previous->current on a track change). We don't track the OUTGOING art,
        // so BOTH $mediaThumbnail and $mediaPreviousThumbnail resolve to the live current artwork —
        // otherwise the cover binds a transparent texture and stays blank even when a track plays.
        // An explicit SCENE_MEDIA_PREVIOUS_THUMBNAIL_TEXTURE still overrides the "previous" slot.
        if (name == "$mediaThumbnail" && liveArtworkActive) {
            chosen = np.thumbnailPath.c_str();
        } else if (name == "$mediaPreviousThumbnail" && envArtworkActive && previousOverride && previousOverride[0]) {
            chosen = previousOverride;
        } else if (name == "$mediaPreviousThumbnail" && liveArtworkActive) {
            chosen = np.thumbnailPath.c_str();
        } else if (envArtworkActive && currentOverride && currentOverride[0]) {
            chosen = currentOverride;
        } else if (envArtworkActive && genericOverride && genericOverride[0]) {
            chosen = genericOverride;
        }
        // SCENE_MEDIA_DEBUG: log which artwork the cover binds to + its real pixel dims (deduped),
        // so a live run shows whether the cover texture actually loaded vs fell back to transparent.
        static const bool kMediaDebug = envFlag("SCENE_MEDIA_DEBUG", false);
        auto mediaTexLog = [&](std::string what, id<MTLTexture> t) {
            if (!kMediaDebug) return;
            static std::string s_last;
            std::string key = std::string(name) + "|" + debugContext + "|" + what + "|" +
                              (t ? std::to_string((int)t.width) + "x" + std::to_string((int)t.height) : "nil");
            if (key == s_last) return;
            s_last = key;
            sLog.out("[MediaDbg] tex ", name,
                     debugContext.empty() ? "" : " ",
                     debugContext.empty() ? "" : debugContext,
                     " -> ", what,
                     " ", t ? (std::to_string((int)t.width) + "x" + std::to_string((int)t.height)) : "nil");
        };
        // Keep the previous-artwork tracker rotated off the CURRENT artwork (live wins over
        // env test overrides), no matter which of the two names is being resolved this draw.
        {
            const char* currentPath = nullptr;
            if (liveArtworkActive) currentPath = np.thumbnailPath.c_str();
            else if (envArtworkActive && currentOverride && currentOverride[0]) currentPath = currentOverride;
            else if (envArtworkActive && genericOverride && genericOverride[0]) currentPath = genericOverride;
            if (currentPath && currentPath[0] == '/') {
                struct stat st;
                if (::stat(currentPath, &st) == 0) {
                    if (id<MTLTexture> cur = loadExternalArtworkTexture(rts.device(), currentPath)) {
                        rotateMediaArtwork(std::string(currentPath) + ":" +
                                               std::to_string((long long)st.st_mtimespec.tv_sec) + ":" +
                                               std::to_string((long long)st.st_size),
                                           cur);
                    }
                }
            } else {
                // Artwork unavailable/cleared: rotate the tracker once so future previous-art
                // lookups do not keep serving stale content after a true stop/no-media state.
                rotateMediaArtwork("<cleared>", nil);
            }
        }
        // Serve the rotated previous only while a current artwork-backed media state exists.
        // STOP/no-media is an instant authored-default swap in WE, so stopped passes must not
        // keep sampling stale outgoing artwork: fullscreen blendgradient backdrops can sample the
        // small old cover outside its bounds and collapse the default background to black.
        if (name == "$mediaPreviousThumbnail" &&
            mediaArtworkActive &&
            !(envArtworkActive && previousOverride && previousOverride[0])) {
            if (id<MTLTexture> prev = previousMediaArtwork()) {
                mediaTexLog("previous(rotated)", prev);
                return prev;
            }
        }
        if (chosen && chosen[0]) {
            // Absolute path = an external artwork file (the AppleScript bridge / a temp dump);
            // TextureLoader only resolves asset-relative names, so load it directly.
            if (chosen[0] == '/') {
                if (id<MTLTexture> art = loadExternalArtworkTexture(rts.device(), chosen)) {
                    mediaTexLog(chosen, art);
                    return art;
                }
                mediaTexLog("LOAD-FAILED->transparent", nil);
                return loader.transparentTexture();
            }
            id<MTLTexture> tex = loader.loadTextureAtTime(chosen, assets, timeSeconds);
            mediaTexLog(chosen, tex);
            return tex;
        }
        if (!fallbackName.empty()) {
            id<MTLTexture> fallback = loader.loadTextureAtTime(fallbackName, assets, timeSeconds);
            mediaTexLog(std::string("fallback:") + fallbackName, fallback);
            if (fallback) return fallback;
        }
        if (kMediaDebug) {
            auto present = [](const char* v) { return (v && v[0]) ? "1" : "0"; };
            std::string state = std::string("no-artwork->transparent liveActive=") + (np.active ? "1" : "0") +
                                " livePlayback=" + normalizedPlaybackState(np.playback) +
                                " liveUi=" + (nowPlayingMediaUiActive(np) ? "1" : "0") +
                                " liveHasThumb=" + (np.hasThumbnail ? "1" : "0") +
                                " livePath=" + (np.thumbnailPath.empty() ? "0" : np.thumbnailPath) +
                                " envPlayback=" + normalizedPlaybackState(envPlayback) +
                                " envData=" + (envArtworkActive ? "1" : "0") +
                                " envPrevTex=" + present(previousOverride) +
                                " envCurTex=" + present(currentOverride) +
                                " envThumb=" + present(genericOverride);
            mediaTexLog(state, nil);
        }
        return loader.transparentTexture();
    }
    if (name[0] == '/') {
        if (WallpaperEngine::isVideoTexturePath(std::filesystem::path(name))) {
            struct stat st;
            if (::stat(name.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                if (id<MTLTexture> video = loader.loadTextureAtTime(name, assets, timeSeconds)) {
                    return video;
                }
            }
            if (!fallbackName.empty()) {
                if (id<MTLTexture> fallback = loader.loadTextureAtTime(fallbackName, assets, timeSeconds)) {
                    return fallback;
                }
            }
            return loader.blackTexture();
        }
        if (id<MTLTexture> external = loadExternalArtworkTexture(rts.device(), name)) {
            return external;
        }
        if (!fallbackName.empty()) {
            if (id<MTLTexture> fallback = loader.loadTextureAtTime(fallbackName, assets, timeSeconds)) {
                return fallback;
            }
        }
        return loader.blackTexture();
    }
    if (isRuntimeTextureBinding(rts, name)) return rts.getTexture(name);
    return loader.loadTextureAtTime(name, assets, timeSeconds);
}

inline id<MTLTexture> resolveTextureBinding(Metal::RenderTargetPool& rts,
                                            Assets::TextureLoader& loader,
                                            WallpaperEngine::Assets::AssetLocator& assets,
                                            const TextureBinding& binding,
                                            const Properties* properties,
                                            double timeSeconds,
                                            const std::string& debugContext = std::string()) {
    const std::string name = effectiveTextureBindingName(binding, properties);
    const std::string fallbackName = effectiveTextureBindingFallbackName(binding, properties);
    return resolveTextureBinding(rts, loader, assets, name, timeSeconds, fallbackName, debugContext);
}

}  // namespace SceneRuntime
