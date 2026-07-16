#import "TextureLoader.h"

#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreMedia/CoreMedia.h>
#import <IOSurface/IOSurface.h>
#import <QuartzCore/QuartzCore.h>

#include <vector>
#include <deque>
#include <sstream>
#include <cstring>
#include <cstdlib>
#include <cctype>
#include <unordered_set>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <limits>

#include "WallpaperEngine/Logging/Log.h"
#include "WallpaperEngine/Data/Parsers/TextureParser.h"
#include "WallpaperEngine/Data/JSON.h"
#include "Assets/VideoResourceLedger.h"
#include "Metal/PremulAlphaMode.h"
#include "WallpaperEngine/TexturePathUtils.h"
#define STB_IMAGE_IMPLEMENTATION
#include "third_party/stb/stb_image.h"

@interface TextureVideoHost : NSObject
@property(nonatomic, strong) AVPlayerItem* item;
@property(nonatomic, strong) AVPlayer* player;
@property(nonatomic, strong) AVPlayerItemVideoOutput* output;
@property(nonatomic, strong) id timeObserver;
@property(nonatomic, assign) CMTime observedItemTime;
@property(nonatomic, assign) CFTimeInterval observedHostTime;
@property(nonatomic, assign) BOOL hasObservedItemTime;
@end

@implementation TextureVideoHost
@end

namespace Assets {

static bool cacheDebugEnabled() {
    const char* s = ::getenv("SCENE_CACHE_DEBUG");
    return s && s[0] == '1' && s[1] == '\0';
}

static bool videoResourceStatsEnabled() {
    static const bool enabled = [] {
        const char* value = ::getenv("SCENE_TEXTURE_STATS");
        return value && value[0] != '\0' &&
               !(value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}

static bool selectiveTexMipParseEnabled() {
    static const bool enabled = [] {
        const char* value = ::getenv("SCENE_TEX_SELECTIVE_MIP_PARSE");
        return !(value && value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}

bool TextureLoader::clearVideoConversionResources(TextureLoader::VideoEntry& entry,
                                                  uint64_t expectedSerial) {
    if (expectedSerial != 0 &&
        entry.inFlightConversionSerial != expectedSerial) return false;

    entry.inFlightTexture = nil;
    entry.inFlightHasYPlaneView = false;
    entry.inFlightHasUVPlaneView = false;
    entry.inFlightYPlaneWidth = 0;
    entry.inFlightYPlaneHeight = 0;
    entry.inFlightUVPlaneWidth = 0;
    entry.inFlightUVPlaneHeight = 0;
    if (entry.inFlightPixelBuffer) {
        CVPixelBufferRelease(entry.inFlightPixelBuffer);
        entry.inFlightPixelBuffer = nullptr;
    }
    entry.inFlightConversionSerial = 0;
    entry.inFlightTransportGeneration = 0;
    entry.inFlightBackingIdentity = 0;
    entry.inFlightBackingIsIOSurface = false;
    entry.inFlightBackingBytes = 0;
    entry.inFlightYLogicalBytes = 0;
    entry.inFlightUVLogicalBytes = 0;
    entry.inFlightByteEstimateOverflowed = false;
    entry.conversionInFlight = false;
    return true;
}

void TextureLoader::disposeVideoEntry(TextureLoader::VideoEntry& entry, bool reusable) {
    @autoreleasepool {
        if (entry.lifetimeToken) {
            entry.lifetimeToken->store(false, std::memory_order_release);
        }

        clearVideoConversionResources(entry);
        entry.lastTexture = nil;
        entry.pendingTexture = nil;

        if (entry.host) {
            AVPlayer* player = entry.host.player;
            AVPlayerItem* item = entry.host.item;
            AVPlayerItemVideoOutput* output = entry.host.output;

            [player pause];
            player.rate = 0.0f;
            if (player && entry.host.timeObserver) {
                [player removeTimeObserver:entry.host.timeObserver];
                entry.host.timeObserver = nil;
            }
            if (output) {
                [output setDelegate:nil queue:nil];
            }
            if (item) {
                @try {
                    NSArray<AVPlayerItemOutput*>* outputs = [item.outputs copy];
                    for (AVPlayerItemOutput* itemOutput in outputs) {
                        [item removeOutput:itemOutput];
                    }
                } @catch (...) {
                }
                [item cancelPendingSeeks];
                [item.asset cancelLoading];
            }
            [player replaceCurrentItemWithPlayerItem:nil];

            entry.host.output = nil;
            entry.host.item = nil;
            entry.host.player = nil;
            entry.host = nil;
        }

        if (entry.textureCache) {
            CVMetalTextureCacheFlush(entry.textureCache, 0);
            CFRelease(entry.textureCache);
            entry.textureCache = nullptr;
        }

        entry.durationSeconds = 0.0;
        entry.pendingTime = -1.0;
        entry.lastTime = -1.0;
        entry.width = 0;
        entry.height = 0;
        entry.initializedTimeline = false;
        entry.paused = false;
        entry.pausedAt = 0.0;
        entry.playStartWall = 0.0;
        entry.playStartMedia = 0.0;
        entry.timelineRate = 1.0;
        entry.lastSceneTime = 0.0;
        entry.transportGeneration = 0;
        entry.transportStarted = false;
        entry.prerollReady = false;
        entry.sceneClockSampling = false;
        if (reusable) {
            entry.lifetimeToken = std::make_shared<std::atomic_bool>(true);
        } else {
            entry.lifetimeToken.reset();
        }
    }
}

std::optional<TextureLoader::SpritesheetInfo> TextureLoader::spritesheetInfo(const std::string& name) const {
    if (auto it = m_spritesheets.find(name); it != m_spritesheets.end()) return it->second;
    return std::nullopt;
}

std::optional<int> TextureLoader::texFormat(const std::string& name) const {
    if (auto it = m_texFormats.find(name); it != m_texFormats.end()) return it->second;
    return std::nullopt;
}

std::optional<uint32_t> TextureLoader::texFlags(const std::string& name) const {
    if (auto it = m_texFlags.find(name); it != m_texFlags.end()) return it->second;
    return std::nullopt;
}

std::optional<TextureLoader::TexResolution> TextureLoader::texResolution(const std::string& name) const {
    if (auto it = m_texResolution.find(name); it != m_texResolution.end()) return it->second;
    return std::nullopt;
}

std::optional<bool> TextureLoader::clampUVs(const std::string& name) const {
    if (auto it = m_texClamp.find(name); it != m_texClamp.end()) return it->second;
    return std::nullopt;
}

std::optional<bool> TextureLoader::nonPowerOfTwo(const std::string& name) const {
    if (auto it = m_texNonPowerOfTwo.find(name); it != m_texNonPowerOfTwo.end()) return it->second;
    return std::nullopt;
}

std::optional<bool> TextureLoader::hasAlpha(const std::string& name) const {
    if (auto it = m_texHasAlpha.find(name); it != m_texHasAlpha.end()) return it->second;
    return std::nullopt;
}

void TextureLoader::requestAuthoredMipChain(const std::string& name) {
    if (!name.empty()) m_authoredMipChainRequests.insert(name);
}

void TextureLoader::requestAuthoredStraightAlpha(const std::string& name) {
    if (!name.empty()) m_authoredStraightAlphaRequests.insert(name);
}

bool TextureLoader::preservesAuthoredStraightAlpha(const std::string& name) const {
    return m_authoredStraightAlphaTextures.contains(name);
}

bool TextureLoader::requiresStraightAlphaBlend(const std::string& name) const {
    if (name.empty()) return false;
    if (m_authoredStraightAlphaTextures.contains(name)) return true;
    if (const auto it = m_spritesheets.find(name); it != m_spritesheets.end()) {
        return it->second.requiresStraightAlphaBlend;
    }
    return false;
}

Metal::TextureMemoryStats TextureLoader::memoryStats() const {
    Metal::TextureMemoryStats stats;
    stats.missingTextureCount = m_missingTextures.size();

    // VideoEntry and m_videoCache are owned by m_videoQueue. Metal conversion
    // completions publish last/pending by swapping the two ARC strong slots on
    // that queue, while memoryStats() normally runs on the renderer queue. A
    // direct read here can therefore observe an impossible (A,A)/(B,B) pair
    // and is also an unsynchronized retain racing a release. Copy both slots
    // as one queue-serialized strong snapshot, then inspect Metal properties
    // after leaving the video queue so stats collection does not delay frame
    // publication, pause, or periodic AVPlayer observations.
    struct VideoTextureSnapshot {
        std::string name;
        __strong id<MTLTexture> lastTexture = nil;
        __strong id<MTLTexture> pendingTexture = nil;
        __strong id<MTLTexture> inFlightTexture = nil;
        bool hasYPlaneView = false;
        bool hasUVPlaneView = false;
        size_t yPlaneWidth = 0;
        size_t yPlaneHeight = 0;
        size_t uvPlaneWidth = 0;
        size_t uvPlaneHeight = 0;
        uint64_t transportGeneration = 0;
        uint64_t inFlightTransportGeneration = 0;
        uint64_t conversionSerial = 0;
        uint64_t backingIdentity = 0;
        uint64_t pixelBufferIdentity = 0;
        uint64_t textureCacheIdentity = 0;
        bool backingIsIOSurface = false;
        size_t backingBytes = 0;
        size_t yLogicalBytes = 0;
        size_t uvLogicalBytes = 0;
        bool byteEstimateOverflowed = false;
    };
    std::vector<VideoTextureSnapshot> videoTextures;
    auto captureVideoTextures = [&]() {
        videoTextures.reserve(m_videoCache.size());
        for (const auto& [name, entry] : m_videoCache) {
            if (!entry) continue;
            VideoTextureSnapshot snapshot;
            snapshot.name = name;
            snapshot.lastTexture = entry->lastTexture;
            snapshot.pendingTexture = entry->pendingTexture;
            snapshot.inFlightTexture = entry->inFlightTexture;
            snapshot.hasYPlaneView = entry->inFlightHasYPlaneView;
            snapshot.hasUVPlaneView = entry->inFlightHasUVPlaneView;
            snapshot.yPlaneWidth = entry->inFlightYPlaneWidth;
            snapshot.yPlaneHeight = entry->inFlightYPlaneHeight;
            snapshot.uvPlaneWidth = entry->inFlightUVPlaneWidth;
            snapshot.uvPlaneHeight = entry->inFlightUVPlaneHeight;
            snapshot.transportGeneration = entry->transportGeneration;
            snapshot.inFlightTransportGeneration =
                entry->inFlightTransportGeneration;
            snapshot.conversionSerial = entry->inFlightConversionSerial;
            snapshot.backingIdentity = entry->inFlightBackingIdentity;
            snapshot.pixelBufferIdentity = static_cast<uint64_t>(
                reinterpret_cast<uintptr_t>(entry->inFlightPixelBuffer));
            snapshot.textureCacheIdentity = static_cast<uint64_t>(
                reinterpret_cast<uintptr_t>(entry->textureCache));
            snapshot.backingIsIOSurface =
                entry->inFlightBackingIsIOSurface;
            snapshot.backingBytes = entry->inFlightBackingBytes;
            snapshot.yLogicalBytes = entry->inFlightYLogicalBytes;
            snapshot.uvLogicalBytes = entry->inFlightUVLogicalBytes;
            snapshot.byteEstimateOverflowed =
                entry->inFlightByteEstimateOverflowed;
            videoTextures.push_back(std::move(snapshot));
        }
    };
    if (m_videoQueue && dispatch_get_specific(m_videoQueueKey)) {
        captureVideoTextures();
    } else if (m_videoQueue) {
        dispatch_sync(m_videoQueue, ^{
            captureVideoTextures();
        });
    } else {
        captureVideoTextures();
    }

    std::unordered_set<const void*> seen;
    auto recordUnique = [&](id<MTLTexture> texture, const std::string& name, const std::string& category) -> bool {
        if (!texture) return false;
        const void* key = (__bridge const void*)texture;
        if (!seen.insert(key).second) return false;
        Metal::recordTextureMemory(stats, texture, name, category);
        return true;
    };

    for (const auto& [name, texture] : m_cache) {
        if (recordUnique(texture, name, "file")) {
            stats.fileTextureCount += 1;
        }
    }

    auto describeMetalTexture = [](id<MTLTexture> texture) {
        Detail::VideoResourceDescriptor descriptor;
        if (!texture) return descriptor;
        descriptor.key = {
            static_cast<uint64_t>(
                reinterpret_cast<uintptr_t>((__bridge const void*)texture)),
            0,
            Detail::VideoResourceIdentityDomain::MetalObject,
        };
        descriptor.kind = Detail::VideoResourceKind::MetalTexture;
        descriptor.estimatedBytes = Metal::estimateTextureBytes(texture);
        descriptor.width = std::max<size_t>(1, (size_t)texture.width);
        descriptor.height = std::max<size_t>(1, (size_t)texture.height);
        descriptor.depth = std::max<size_t>(1, (size_t)texture.depth);
        descriptor.pixelFormat = Metal::pixelFormatName(texture.pixelFormat);
        return descriptor;
    };

    Detail::VideoResourceLedger videoLedger;
    for (const VideoTextureSnapshot& video : videoTextures) {
        // Published/spare textures belong to the entry's current transport.
        // Keep the conversion package separate: pause/seek may advance the
        // transport while an older command buffer is still in flight.
        Detail::VideoResourceEntryState publishedState;
        publishedState.name = video.name;
        publishedState.generation = video.transportGeneration;
        if (video.lastTexture) {
            publishedState.last = describeMetalTexture(video.lastTexture);
        }
        if (video.pendingTexture) {
            publishedState.pending = describeMetalTexture(video.pendingTexture);
        }

        if (video.textureCacheIdentity != 0) {
            Detail::VideoResourceDescriptor cache;
            cache.key = {
                video.textureCacheIdentity,
                0,
                Detail::VideoResourceIdentityDomain::CvMetalTextureCache,
            };
            cache.kind = Detail::VideoResourceKind::CvCacheObject;
            cache.pixelFormat = "opaque";
            publishedState.observations.push_back({
                std::move(cache), Detail::VideoResourceRole::CvCache});
        }
        (void)videoLedger.publish(std::move(publishedState));

        if (video.conversionSerial != 0 || video.inFlightTexture ||
            video.hasYPlaneView || video.hasUVPlaneView ||
            video.backingIdentity != 0) {
            Detail::VideoResourceEntryState conversionState;
            // Use a NUL-prefixed internal namespace. Wallpaper resource names
            // originate from JSON/filesystem paths and cannot collide with it.
            conversionState.name.assign(1, '\0');
            conversionState.name.append("conversion:");
            conversionState.name.append(video.name);
            conversionState.generation = video.inFlightTransportGeneration;
            if (video.inFlightTexture) {
                conversionState.current =
                    describeMetalTexture(video.inFlightTexture);
            }

            const size_t decoderWidth = video.inFlightTexture
                ? std::max<size_t>(1, (size_t)video.inFlightTexture.width)
                : (video.hasYPlaneView
                    ? std::max<size_t>(1, video.yPlaneWidth)
                    : 0);
            const size_t decoderHeight = video.inFlightTexture
                ? std::max<size_t>(1, (size_t)video.inFlightTexture.height)
                : (video.hasYPlaneView
                    ? std::max<size_t>(1, video.yPlaneHeight)
                    : 0);
            if (video.backingIdentity != 0) {
                Detail::VideoResourceDescriptor backing;
                backing.key = {
                    video.backingIdentity,
                    0,
                    video.backingIsIOSurface
                        ? Detail::VideoResourceIdentityDomain::IoSurface
                        : Detail::VideoResourceIdentityDomain::CvPixelBuffer,
                };
                backing.kind = Detail::VideoResourceKind::PixelBuffer;
                backing.estimatedBytes = video.backingBytes;
                backing.width = decoderWidth;
                backing.height = decoderHeight;
                backing.depth = 1;
                backing.pixelFormat = video.backingIsIOSurface
                    ? "NV12/IOSurface"
                    : "NV12/CVPixelBuffer";
                conversionState.observations.push_back({
                    backing, Detail::VideoResourceRole::DecoderSurface});

                if (video.hasYPlaneView) {
                    Detail::VideoResourceDescriptor yView = backing;
                    yView.kind = Detail::VideoResourceKind::CvPlane;
                    yView.estimatedBytes = 0;
                    yView.width = std::max<size_t>(1, video.yPlaneWidth);
                    yView.height = std::max<size_t>(1, video.yPlaneHeight);
                    yView.pixelFormat = "R8Unorm";
                    conversionState.observations.push_back({
                        std::move(yView),
                        Detail::VideoResourceRole::YPlaneView});
                }
                if (video.hasUVPlaneView) {
                    Detail::VideoResourceDescriptor uvView = backing;
                    uvView.kind = Detail::VideoResourceKind::CvPlane;
                    uvView.estimatedBytes = 0;
                    uvView.width = std::max<size_t>(1, video.uvPlaneWidth);
                    uvView.height = std::max<size_t>(1, video.uvPlaneHeight);
                    uvView.pixelFormat = "RG8Unorm";
                    conversionState.observations.push_back({
                        std::move(uvView),
                        Detail::VideoResourceRole::UVPlaneView});
                }
                if (video.pixelBufferIdentity != 0) {
                    Detail::VideoResourceDescriptor pixelBufferAlias = backing;
                    pixelBufferAlias.estimatedBytes = 0;
                    conversionState.observations.push_back({
                        std::move(pixelBufferAlias),
                        Detail::VideoResourceRole::PixelBuffer});
                }
            }
            (void)videoLedger.publish(std::move(conversionState));
        }

        if (recordUnique(video.lastTexture, video.name + "#last", "video")) {
            stats.videoTextureCount += 1;
        }
        if (recordUnique(video.pendingTexture, video.name + "#pending", "video")) {
            stats.videoTextureCount += 1;
        }
        if (recordUnique(video.inFlightTexture,
                         video.name + "#inflight", "video-inflight")) {
            stats.videoTextureCount += 1;
        }
        if (video.conversionSerial != 0) {
            stats.videoResources.inFlightConversionCount += 1;
        }
        if (video.hasYPlaneView) {
            stats.videoResources.planeViewCount += 1;
        }
        if (video.hasUVPlaneView) {
            stats.videoResources.planeViewCount += 1;
        }
        if (video.pixelBufferIdentity != 0) {
            stats.videoResources.pixelBufferReferenceCount += 1;
        }
        stats.videoResources.estimatedBytesOverflowed =
            stats.videoResources.estimatedBytesOverflowed ||
            video.byteEstimateOverflowed;
        const size_t remaining = std::numeric_limits<size_t>::max() -
            stats.videoResources.planeLogicalEstimatedBytes;
        const size_t logicalBytes =
            video.yLogicalBytes > std::numeric_limits<size_t>::max() -
                                      video.uvLogicalBytes
                ? std::numeric_limits<size_t>::max()
                : video.yLogicalBytes + video.uvLogicalBytes;
        if (logicalBytes > remaining) {
            stats.videoResources.planeLogicalEstimatedBytes =
                std::numeric_limits<size_t>::max();
            stats.videoResources.estimatedBytesOverflowed = true;
        } else {
            stats.videoResources.planeLogicalEstimatedBytes += logicalBytes;
        }
    }

    const Detail::VideoResourceLedgerSnapshot ledgerSnapshot =
        videoLedger.snapshot();
    const Detail::DeduplicatedVideoResources deduplicated =
        ledgerSnapshot.deduplicatedResources();
    stats.videoResources.invalidDescriptorCount =
        deduplicated.invalidResourceDescriptors;
    stats.videoResources.descriptorConflictCount =
        deduplicated.descriptorConflictCount;
    stats.videoResources.estimatedBytesOverflowed =
        stats.videoResources.estimatedBytesOverflowed ||
        deduplicated.totalBytesOverflowed;

    auto saturatingAdd = [&](size_t& target, size_t value) {
        if (std::numeric_limits<size_t>::max() - target < value) {
            target = std::numeric_limits<size_t>::max();
            stats.videoResources.estimatedBytesOverflowed = true;
        } else {
            target += value;
        }
    };
    for (const Detail::DeduplicatedVideoResource& resource :
         deduplicated.resources) {
        saturatingAdd(stats.videoResources.roleReferenceCount,
                      resource.aliases.size());
        if (resource.aliases.size() > 1) {
            saturatingAdd(stats.videoResources.sharedIdentityAliasCount,
                          resource.aliases.size() - 1);
        }
        if (Detail::videoResourceHasRole(
                resource.roles, Detail::VideoResourceRole::CvCache)) {
            stats.videoResources.textureCacheCount += 1;
        }
        if (!Detail::videoResourceHasRole(
                resource.roles, Detail::VideoResourceRole::DecoderSurface)) {
            continue;
        }

        stats.videoResources.decoderSurfaceCount += 1;
        saturatingAdd(stats.videoResources.decoderSurfaceEstimatedBytes,
                      resource.accountedBytes);
    }

    return stats;
}

static void unpremultiplyBGRA(uint8_t* bgra, size_t w, size_t h, size_t bytesPerRow) {
    if (!bgra || w == 0 || h == 0 || bytesPerRow < w * 4) return;
    for (size_t y = 0; y < h; y++) {
        uint8_t* row = bgra + y * bytesPerRow;
        for (size_t x = 0; x < w; x++) {
            uint8_t* px = row + x * 4;
            const uint8_t b = px[0];
            const uint8_t g = px[1];
            const uint8_t r = px[2];
            const uint8_t a = px[3];
            if (a == 0 || a == 255) {
                continue;
            }
            // Convert from premultiplied to straight alpha: c = c_premul / a
            const uint32_t invA = 255u;
            px[0] = (uint8_t)std::min<uint32_t>(255u, (uint32_t)b * invA / (uint32_t)a);
            px[1] = (uint8_t)std::min<uint32_t>(255u, (uint32_t)g * invA / (uint32_t)a);
            px[2] = (uint8_t)std::min<uint32_t>(255u, (uint32_t)r * invA / (uint32_t)a);
        }
    }
}

static void premultiplyBGRA(uint8_t* bgra, size_t w, size_t h, size_t bytesPerRow) {
    if (!bgra || w == 0 || h == 0 || bytesPerRow < w * 4) return;
    for (size_t y = 0; y < h; y++) {
        uint8_t* row = bgra + y * bytesPerRow;
        for (size_t x = 0; x < w; x++) {
            uint8_t* px = row + x * 4;
            const uint8_t a = px[3];
            if (a == 255) continue;
            if (a == 0) { px[0] = 0; px[1] = 0; px[2] = 0; continue; }
            px[0] = (uint8_t)(((uint32_t)px[0] * (uint32_t)a + 127u) / 255u);
            px[1] = (uint8_t)(((uint32_t)px[1] * (uint32_t)a + 127u) / 255u);
            px[2] = (uint8_t)(((uint32_t)px[2] * (uint32_t)a + 127u) / 255u);
        }
    }
}

// Textures in these name prefixes are DATA textures (noise, masks, gradient
// ramps, util lookup tables, particle sprite masks) sampled as raw
// channel values — NOT image layers that participate in alpha compositing.
// Premultiplying them by their alpha channel corrupts the data:
//   * noise (r=200, g=180, a=100) becomes (78, 70, a=100) — dim noise
//   * gradient lookups shift toward zero at lower stops
//   * particle R8/RG88 sprites have their rgb thrown away by
//     ConvertTexture0Format() anyway — load-time premul is meaningless.
// ARGB particles (halo etc) are handled by a frag-end premul in
// genericparticle.frag instead; load-time premul for them would collide.
static bool isDataTextureName(const std::string& name) {
    if (name.rfind("util/", 0) == 0) return true;
    if (name.rfind("masks/", 0) == 0) return true;
    if (name.rfind("gradient/", 0) == 0) return true;
    if (name.rfind("particle/", 0) == 0) return true;
    return false;
}

// CGContext gives us premultiplied bytes. When the downstream pipeline wants
// straight alpha (default), unpremultiply; when it wants premul
// (SCENE_PREMUL_ALPHA=1), leave as-is — unless this is a data texture, in
// which case always unpremultiply so downstream sees the artist values.
static void normalizeAlphaFromPremulBGRA(uint8_t* bgra, size_t w, size_t h, size_t bytesPerRow,
                                         const std::string& name) {
    if (!WE::premulAlphaEnabled() || isDataTextureName(name)) {
        unpremultiplyBGRA(bgra, w, h, bytesPerRow);
    }
}

// .tex / DXT / raw pixel paths deliver straight-alpha bytes.  When the
// downstream pipeline wants premul (SCENE_PREMUL_ALPHA=1), apply RGB*=A —
// unless this is a data texture (noise/masks/gradient), in which case keep
// the straight values so shaders that sample data channels stay correct.
static void normalizeAlphaFromStraightBGRA(uint8_t* bgra, size_t w, size_t h, size_t bytesPerRow,
                                           const std::string& name) {
    if (!WE::premulAlphaEnabled() || isDataTextureName(name)) return;
    premultiplyBGRA(bgra, w, h, bytesPerRow);
}

static void forceOpaqueAlphaBGRA(uint8_t* bgra, size_t w, size_t h, size_t bytesPerRow) {
    if (!bgra || w == 0 || h == 0 || bytesPerRow < w * 4) return;
    for (size_t y = 0; y < h; y++) {
        uint8_t* row = bgra + y * bytesPerRow;
        for (size_t x = 0; x < w; x++) {
            row[x * 4 + 3] = 0xFF;
        }
    }
}

static void bleedTransparentColorsBGRA(uint8_t* bgra, size_t w, size_t h, size_t bytesPerRow) {
    if (!bgra || w == 0 || h == 0 || bytesPerRow < w * 4) return;

    const size_t total = w * h;
    std::vector<int32_t> source(total, -1);
    std::deque<uint32_t> q;
    q.clear();

    auto pixelAt = [&](size_t idx) -> uint8_t* {
        const size_t y = idx / w;
        const size_t x = idx - y * w;
        return bgra + y * bytesPerRow + x * 4;
    };

    for (size_t i = 0; i < total; ++i) {
        const uint8_t* p = pixelAt(i);
        if (p[3] != 0) {
            source[i] = (int32_t)i;
            q.push_back((uint32_t)i);
        }
    }

    if (q.empty()) return;

    while (!q.empty()) {
        const uint32_t cur = q.front();
        q.pop_front();
        const int32_t srcIdx = source[cur];
        if (srcIdx < 0) continue;

        const uint32_t y = cur / (uint32_t)w;
        const uint32_t x = cur - y * (uint32_t)w;

        if (x > 0) {
            const uint32_t n = cur - 1;
            if (source[n] < 0) {
                source[n] = srcIdx;
                q.push_back(n);
            }
        }
        if (x + 1 < (uint32_t)w) {
            const uint32_t n = cur + 1;
            if (source[n] < 0) {
                source[n] = srcIdx;
                q.push_back(n);
            }
        }
        if (y > 0) {
            const uint32_t n = cur - (uint32_t)w;
            if (source[n] < 0) {
                source[n] = srcIdx;
                q.push_back(n);
            }
        }
        if (y + 1 < (uint32_t)h) {
            const uint32_t n = cur + (uint32_t)w;
            if (source[n] < 0) {
                source[n] = srcIdx;
                q.push_back(n);
            }
        }
    }

    for (size_t i = 0; i < total; ++i) {
        uint8_t* dst = pixelAt(i);
        if (dst[3] != 0) continue;
        const int32_t srcIdx = source[i];
        if (srcIdx < 0) continue;
        const uint8_t* src = pixelAt((size_t)srcIdx);
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
        // Keep alpha untouched (still fully transparent).
    }
}

struct TexJsonMeta {
    std::optional<TextureLoader::SpritesheetInfo> spritesheet;
    std::optional<bool> clampUVs;
    std::optional<bool> nonPowerOfTwo;
    std::optional<std::string> format;
    std::optional<bool> bleedTransparentColors;
};

static bool resolveVideoURL(const std::string& name,
                            WallpaperEngine::Assets::AssetLocator& assets,
                            std::filesystem::path& resolved,
                            std::string& tempPath,
                            NSURL** outURL);

static void labelTexture(id<MTLTexture> tex, const std::string& name, const std::filesystem::path& resolved) {
    if (!tex) return;
    std::string label;
    if (!resolved.empty()) {
        label = resolved.filename().string();
    }
    if (label.empty()) label = name;
    if (label.empty()) return;
    NSString* nsLabel = [NSString stringWithUTF8String:label.c_str()];
    if (nsLabel) tex.label = nsLabel;
}

static TexJsonMeta parseTexJsonMeta(const std::string& jsonText, size_t texW, size_t texH) {
    TexJsonMeta meta;
    if (jsonText.empty()) return meta;
    using JSON = WallpaperEngine::Data::JSON::JSON;
    JSON j;
    try {
        j = JSON::parse(jsonText);
    } catch (...) {
        return meta;
    }

    if (j.contains("clampuvs") && j["clampuvs"].is_boolean()) {
        meta.clampUVs = j["clampuvs"].get<bool>();
    }
    if (j.contains("nonpoweroftwo") && j["nonpoweroftwo"].is_boolean()) {
        meta.nonPowerOfTwo = j["nonpoweroftwo"].get<bool>();
    }
    if (j.contains("format") && j["format"].is_string()) {
        meta.format = j["format"].get<std::string>();
    }
    if (j.contains("bleedtransparentcolors") && j["bleedtransparentcolors"].is_boolean()) {
        meta.bleedTransparentColors = j["bleedtransparentcolors"].get<bool>();
    }

    if (texW == 0 || texH == 0) return meta;
    const auto it = j.find("spritesheetsequences");
    if (it == j.end() || !it->is_array() || it->empty()) return meta;
    const auto& seq = (*it)[0];

    const int frames = seq.value("frames", 0);
    const float duration = (float)seq.value("duration", 0.0);
    const int frameW = (int)std::lround(seq.value("width", 0.0));
    const int frameH = (int)std::lround(seq.value("height", 0.0));
    if (frames <= 0 || duration <= 0.0f || frameW <= 0 || frameH <= 0) return meta;

    const int cols = (int)std::max<long>(1, std::lround((double)texW / (double)frameW));
    const int rows = (int)std::max<long>(1, std::lround((double)texH / (double)frameH));

    TextureLoader::SpritesheetInfo out;
    out.cols = cols;
    out.rows = rows;
    out.frames = frames;
    out.duration = duration;
    out.frameWidthPx = frameW;
    out.frameHeightPx = frameH;
    out.nonPowerOfTwo = meta.nonPowerOfTwo.value_or(false);
    out.clampUVs = meta.clampUVs.value_or(false);
    meta.spritesheet = out;
    return meta;
}

static TexJsonMeta tryLoadTexJsonMeta(const std::filesystem::path& resolvedTexPath,
                                      WallpaperEngine::Assets::AssetLocator& assets,
                                      size_t texW,
                                      size_t texH) {
    TexJsonMeta meta;
    if (resolvedTexPath.empty() || resolvedTexPath.extension() != ".tex") return meta;
    std::filesystem::path metaPath = resolvedTexPath;
    metaPath += "-json"; // e.g. leaves3.tex-json

    std::string metaBytes;
    try {
        const auto phys = assets.physicalPath(metaPath);
        if (!phys.empty() && std::filesystem::exists(phys)) {
            metaBytes = assets.readString(metaPath);
        }
    } catch (...) {
        // ignore; try VFS below
    }

    if (metaBytes.empty()) {
        try {
            metaBytes = assets.readString(metaPath);
        } catch (...) {
            // ignore
        }
    }
    if (metaBytes.empty()) return meta;
    return parseTexJsonMeta(metaBytes, texW, texH);
}

static TexJsonMeta tryLoadVideoTexJsonMeta(const std::filesystem::path& resolvedVideoPath,
                                           WallpaperEngine::Assets::AssetLocator& assets,
                                           size_t texW,
                                           size_t texH) {
    TexJsonMeta meta;
    if (resolvedVideoPath.empty()) return meta;
    std::filesystem::path metaPath = resolvedVideoPath;
    if (metaPath.has_extension()) {
        metaPath.replace_extension(".tex");
    }
    metaPath += "-json";

    std::string metaBytes;
    try {
        const auto phys = assets.physicalPath(metaPath);
        if (!phys.empty() && std::filesystem::exists(phys)) {
            metaBytes = assets.readString(metaPath);
        }
    } catch (...) {
    }
    if (metaBytes.empty()) {
        try {
            metaBytes = assets.readString(metaPath);
        } catch (...) {
        }
    }
    if (metaBytes.empty()) return meta;
    return parseTexJsonMeta(metaBytes, texW, texH);
}

static bool isRenderTargetName(const std::string& s) {
    return s.rfind("_rt_", 0) == 0 || s.rfind("_alias_", 0) == 0;
}

static bool existingRegularFile(const std::filesystem::path& path) {
    std::error_code ec;
    const auto status = std::filesystem::status(path, ec);
    return !ec && std::filesystem::exists(status) && std::filesystem::is_regular_file(status);
}

static bool resolveAbsoluteVideoURL(const std::filesystem::path& path,
                                    std::filesystem::path& resolved,
                                    std::string& tempPath,
                                    NSURL** outURL) {
    if (!path.is_absolute()) return false;

    std::vector<std::filesystem::path> candidates;
    if (WallpaperEngine::isVideoTexturePath(path)) {
        candidates.emplace_back(path);
    } else {
        candidates.emplace_back(path.string() + std::string(".mp4"));
    }

    for (const auto& candidate : candidates) {
        if (!WallpaperEngine::isVideoTexturePath(candidate) || !existingRegularFile(candidate)) continue;
        resolved = candidate;
        tempPath.clear();
        if (outURL) {
            *outURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:candidate.string().c_str()]];
        }
        return outURL ? (*outURL != nil) : true;
    }
    return false;
}

static std::optional<TextureLoader::MaskBounds> computeMaskBoundsBGRA(const uint8_t* bgra,
                                                                     uint32_t w,
                                                                     uint32_t h,
                                                                     uint8_t threshold,
                                                                     bool inverted) {
    if (!bgra || w == 0 || h == 0) return std::nullopt;

    uint32_t minX = w, minY = h;
    uint32_t maxX = 0, maxY = 0;
    bool any = false;

    for (uint32_t y = 0; y < h; y++) {
        const uint8_t* row = bgra + (size_t)y * (size_t)w * 4;
        for (uint32_t x = 0; x < w; x++) {
            const uint8_t b = row[x * 4 + 0];
            const uint8_t g = row[x * 4 + 1];
            const uint8_t r = row[x * 4 + 2];
            const uint8_t v = std::max({b, g, r});
            const bool active = inverted ? (v < (uint8_t)(255 - threshold)) : (v > threshold);
            if (active) {
                any = true;
                minX = std::min(minX, x);
                minY = std::min(minY, y);
                maxX = std::max(maxX, x);
                maxY = std::max(maxY, y);
            }
        }
    }

    if (!any) return std::nullopt;
    return TextureLoader::MaskBounds{w, h, minX, minY, maxX, maxY};
}

static std::optional<TextureLoader::MaskBounds> computeAlphaBoundsBGRA(const uint8_t* bgra,
                                                                       uint32_t w,
                                                                       uint32_t h,
                                                                       uint8_t threshold) {
    if (!bgra || w == 0 || h == 0) return std::nullopt;

    uint32_t minX = w, minY = h;
    uint32_t maxX = 0, maxY = 0;
    bool any = false;

    for (uint32_t y = 0; y < h; y++) {
        const uint8_t* row = bgra + (size_t)y * (size_t)w * 4;
        for (uint32_t x = 0; x < w; x++) {
            const uint8_t a = row[x * 4 + 3];
            if (a > threshold) {
                any = true;
                minX = std::min(minX, x);
                minY = std::min(minY, y);
                maxX = std::max(maxX, x);
                maxY = std::max(maxY, y);
            }
        }
    }

    if (!any) return std::nullopt;
    return TextureLoader::MaskBounds{w, h, minX, minY, maxX, maxY};
}

static std::optional<TextureLoader::MaskBounds> computeMaskBoundsNarrow(const uint8_t* pixels,
                                                                        uint32_t w,
                                                                        uint32_t h,
                                                                        uint32_t channels,
                                                                        uint8_t threshold,
                                                                        bool inverted) {
    if (!pixels || w == 0 || h == 0 || channels == 0 || channels > 2) return std::nullopt;

    uint32_t minX = w, minY = h;
    uint32_t maxX = 0, maxY = 0;
    bool any = false;
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* row = pixels + (size_t)y * (size_t)w * channels;
        for (uint32_t x = 0; x < w; ++x) {
            uint8_t v = row[(size_t)x * channels];
            if (channels == 2) v = std::max(v, row[(size_t)x * channels + 1]);
            const bool active = inverted ? (v < (uint8_t)(255 - threshold)) : (v > threshold);
            if (!active) continue;
            any = true;
            minX = std::min(minX, x);
            minY = std::min(minY, y);
            maxX = std::max(maxX, x);
            maxY = std::max(maxY, y);
        }
    }
    if (!any) return std::nullopt;
    return TextureLoader::MaskBounds{w, h, minX, minY, maxX, maxY};
}

static std::optional<TextureLoader::MaskBounds> computeChannelBoundsNarrow(const uint8_t* pixels,
                                                                           uint32_t w,
                                                                           uint32_t h,
                                                                           uint32_t channels,
                                                                           uint32_t channel,
                                                                           uint8_t threshold) {
    if (!pixels || w == 0 || h == 0 || channels == 0 || channels > 2 || channel >= channels) {
        return std::nullopt;
    }

    uint32_t minX = w, minY = h;
    uint32_t maxX = 0, maxY = 0;
    bool any = false;
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* row = pixels + (size_t)y * (size_t)w * channels;
        for (uint32_t x = 0; x < w; ++x) {
            if (row[(size_t)x * channels + channel] <= threshold) continue;
            any = true;
            minX = std::min(minX, x);
            minY = std::min(minY, y);
            maxX = std::max(maxX, x);
            maxY = std::max(maxY, y);
        }
    }
    if (!any) return std::nullopt;
    return TextureLoader::MaskBounds{w, h, minX, minY, maxX, maxY};
}

static uint8_t alphaFromDXT5Block(const uint8_t* block, uint32_t pixelIndex) {
    const uint8_t a0 = block[0];
    const uint8_t a1 = block[1];
    uint8_t palette[8] = {a0, a1, 0, 0, 0, 0, 0, 0};
    if (a0 > a1) {
        palette[2] = (uint8_t)((6 * a0 + 1 * a1 + 3) / 7);
        palette[3] = (uint8_t)((5 * a0 + 2 * a1 + 3) / 7);
        palette[4] = (uint8_t)((4 * a0 + 3 * a1 + 3) / 7);
        palette[5] = (uint8_t)((3 * a0 + 4 * a1 + 3) / 7);
        palette[6] = (uint8_t)((2 * a0 + 5 * a1 + 3) / 7);
        palette[7] = (uint8_t)((1 * a0 + 6 * a1 + 3) / 7);
    } else {
        palette[2] = (uint8_t)((4 * a0 + 1 * a1 + 2) / 5);
        palette[3] = (uint8_t)((3 * a0 + 2 * a1 + 2) / 5);
        palette[4] = (uint8_t)((2 * a0 + 3 * a1 + 2) / 5);
        palette[5] = (uint8_t)((1 * a0 + 4 * a1 + 2) / 5);
        palette[6] = 0;
        palette[7] = 255;
    }

    uint64_t bits = 0;
    for (int i = 0; i < 6; i++) {
        bits |= (uint64_t)block[2 + i] << (8 * i);
    }
    const uint32_t idx = (uint32_t)((bits >> (3 * pixelIndex)) & 0x7u);
    return palette[idx];
}

static std::optional<TextureLoader::MaskBounds> computeAlphaBoundsDXT5(const uint8_t* data,
                                                                       uint32_t sourceWidth,
                                                                       uint32_t sourceHeight,
                                                                       uint32_t textureWidth,
                                                                       uint32_t textureHeight,
                                                                       uint8_t threshold) {
    if (!data || sourceWidth == 0 || sourceHeight == 0 ||
        textureWidth == 0 || textureHeight == 0) {
        return std::nullopt;
    }

    const uint32_t srcBlocksWide = (sourceWidth + 3) / 4;
    const uint32_t dstBlocksWide = (textureWidth + 3) / 4;
    const uint32_t dstBlocksHigh = (textureHeight + 3) / 4;

    uint32_t minX = textureWidth, minY = textureHeight;
    uint32_t maxX = 0, maxY = 0;
    bool any = false;

    for (uint32_t by = 0; by < dstBlocksHigh; by++) {
        for (uint32_t bx = 0; bx < dstBlocksWide; bx++) {
            const uint8_t* block = data + ((size_t)by * srcBlocksWide + bx) * 16u;
            for (uint32_t py = 0; py < 4; py++) {
                const uint32_t y = by * 4 + py;
                if (y >= textureHeight) continue;
                for (uint32_t px = 0; px < 4; px++) {
                    const uint32_t x = bx * 4 + px;
                    if (x >= textureWidth) continue;
                    const uint8_t a = alphaFromDXT5Block(block, py * 4 + px);
                    if (a > threshold) {
                        any = true;
                        minX = std::min(minX, x);
                        minY = std::min(minY, y);
                        maxX = std::max(maxX, x);
                        maxY = std::max(maxY, y);
                    }
                }
            }
        }
    }

    if (!any) return std::nullopt;
    return TextureLoader::MaskBounds{textureWidth, textureHeight, minX, minY, maxX, maxY};
}

static uint8_t textureAlphaBoundsThreshold() {
    uint8_t thr = 1;
    if (const char* s = ::getenv("SCENE_TEXTURE_ALPHA_BOUNDS_THRESHOLD")) {
        const int t = std::atoi(s);
        if (t >= 0 && t <= 255) thr = (uint8_t)t;
    }
    return thr;
}

static std::optional<TextureLoader::SpritesheetInfo> inferSpritesheetFromTransparentGridBGRA(const uint8_t* bgra,
                                                                                              uint32_t w,
                                                                                              uint32_t h) {
    if (!bgra || w < 64 || h < 64) return std::nullopt;

    std::vector<uint32_t> colCoverage(w, 0);
    std::vector<uint32_t> rowCoverage(h, 0);
    for (uint32_t y = 0; y < h; y++) {
        const uint8_t* row = bgra + (size_t)y * (size_t)w * 4;
        for (uint32_t x = 0; x < w; x++) {
            if (row[x * 4 + 3] > 8) {
                colCoverage[x]++;
                rowCoverage[y]++;
            }
        }
    }

    auto buildRuns = [](const std::vector<uint32_t>& coverage) {
        std::vector<std::pair<int, int>> runs;
        const uint32_t activeThreshold = 2;
        int start = -1;
        for (int i = 0; i < (int)coverage.size(); ++i) {
            const bool active = coverage[(size_t)i] >= activeThreshold;
            if (active && start < 0) start = i;
            if (!active && start >= 0) {
                runs.emplace_back(start, i - 1);
                start = -1;
            }
        }
        if (start >= 0) runs.emplace_back(start, (int)coverage.size() - 1);
        return runs;
    };

    auto mergeRuns = [](std::vector<std::pair<int, int>> runs, int fullSize) {
        if (runs.empty()) return runs;
        auto runWidth = [](const std::pair<int, int>& r) { return r.second - r.first + 1; };
        std::vector<int> widths;
        widths.reserve(runs.size());
        for (const auto& r : runs) widths.push_back(runWidth(r));
        std::sort(widths.begin(), widths.end());
        const int medianWidth = widths[widths.size() / 2];
        const int minRun = std::max(2, medianWidth / 4);
        const int maxGap = std::max(4, fullSize / 64);

        std::vector<std::pair<int, int>> merged;
        for (const auto& r : runs) {
            if (merged.empty()) {
                merged.push_back(r);
                continue;
            }
            auto& back = merged.back();
            const int gap = r.first - back.second - 1;
            const bool tinyPrev = runWidth(back) <= minRun;
            const bool tinyCur = runWidth(r) <= minRun;
            if (gap <= maxGap || tinyPrev || tinyCur) {
                back.second = r.second;
            } else {
                merged.push_back(r);
            }
        }
        return merged;
    };

    auto cols = mergeRuns(buildRuns(colCoverage), (int)w);
    auto rows = mergeRuns(buildRuns(rowCoverage), (int)h);
    if (cols.size() < 2 || rows.size() < 2) return std::nullopt;
    if (cols.size() > 8 || rows.size() > 8) return std::nullopt;

    auto approxUniform = [](const std::vector<std::pair<int, int>>& runs, int fullSize) {
        std::vector<float> spans;
        spans.reserve(runs.size());
        for (const auto& r : runs) spans.push_back((float)(r.second - r.first + 1));
        const float avg = std::accumulate(spans.begin(), spans.end(), 0.0f) / std::max<size_t>(1, spans.size());
        if (avg < 8.0f) return false;
        const float allowed = std::max(4.0f, avg * 0.35f);
        for (float s : spans) {
            if (std::abs(s - avg) > allowed) return false;
        }
        const float cell = (float)fullSize / (float)runs.size();
        return std::abs(cell - avg) <= std::max(8.0f, cell * 0.5f);
    };

    if (!approxUniform(cols, (int)w) || !approxUniform(rows, (int)h)) return std::nullopt;

    TextureLoader::SpritesheetInfo out;
    out.cols = (int)cols.size();
    out.rows = (int)rows.size();
    out.frames = out.cols * out.rows;
    out.duration = 0.0f;
    out.frameWidthPx = (int)std::lround((double)w / (double)out.cols);
    out.frameHeightPx = (int)std::lround((double)h / (double)out.rows);
    return out;
}

static bool sceneInvertMaskDefaultOn() {
    const char* s = ::getenv("SCENE_MASK_INVERT");
    if (!s) return false;
    return s[0] == '1' && s[1] == '\0';
}

static bool sceneFlipMaskYDefaultOn() {
    const char* s = ::getenv("SCENE_MASK_FLIP_Y");
    if (!s) return false;
    return s[0] == '1' && s[1] == '\0';
}

static TextureLoader::MaskBounds flipMaskBoundsY(const TextureLoader::MaskBounds& bb) {
    TextureLoader::MaskBounds out = bb;
    const uint32_t h = bb.texHeight;
    if (h == 0) return out;
    const uint32_t newMinY = (h - 1) - bb.maxY;
    const uint32_t newMaxY = (h - 1) - bb.minY;
    out.minY = newMinY;
    out.maxY = newMaxY;
    return out;
}

static bool cgImageHasAlpha(CGImageRef img) {
    if (!img) return false;
    const CGImageAlphaInfo ai = CGImageGetAlphaInfo(img);
    switch (ai) {
        case kCGImageAlphaNone:
        case kCGImageAlphaNoneSkipFirst:
        case kCGImageAlphaNoneSkipLast:
            return false;
        default:
            return true;
    }
}

static bool texFormatHasAlpha(WallpaperEngine::Data::Assets::TextureFormat fmt, uint32_t flags) {
    using namespace WallpaperEngine::Data::Assets;
    switch (fmt) {
        case TextureFormat_ARGB8888:
        case TextureFormat_DXT1:
        case TextureFormat_DXT3:
        case TextureFormat_DXT5:
        case TextureFormat_BC7:
        case TextureFormat_RGBa1010102:
        case TextureFormat_RGBA16161616f:
            return true;
        case TextureFormat_RG88:
        case TextureFormat_R8:
            return (flags & TextureFlags_AlphaChannelPriority) != 0;
        default:
            return false;
    }
}

namespace {
// Premul-alpha fixup: sample a block-compressed (BC3/BC1/BC7) texture, do
// RGB *= A in linear space, write to an uncompressed BGRA8Unorm render target.
// Runs once per compressed texture at load time when SCENE_PREMUL_ALPHA=1.
// Goal: eliminate the straight-alpha bilinear halo at feather edges.
const char* kPremulFixupMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct VsOut {
    float4 position [[position]];
    float2 uv;
};

vertex VsOut premul_fixup_vs(uint vid [[vertex_id]]) {
    // Fullscreen triangle: (-1,-1), (3,-1), (-1,3).
    float2 pos[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };
    float2 uv[3]  = { float2( 0,  1), float2(2,  1), float2( 0, -1) };
    VsOut o;
    o.position = float4(pos[vid], 0, 1);
    o.uv = uv[vid];
    return o;
}

fragment float4 premul_fixup_fs(VsOut in [[stage_in]],
                                texture2d<float> src [[texture(0)]],
                                constant uint& mipLevel [[buffer(0)]]) {
    // Nearest filter: we render dst at the same resolution as src so each
    // dst pixel corresponds 1:1 to a src pixel.  Linear would average
    // adjacent texels and shift the image by ~half a pixel on the edges.
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);
    float4 c = src.sample(s, in.uv, level(float(mipLevel)));
    return float4(c.rgb * c.a, c.a);
}
)MSL";

const char* kVideoYuvMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void yuv_nv12_to_bgra(texture2d<float, access::sample> yTex [[texture(0)]],
                             texture2d<float, access::sample> uvTex [[texture(1)]],
                             texture2d<float, access::write> outTex [[texture(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;
    constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);

    float y = yTex.sample(s, float2(gid)).r;
    float2 uv = uvTex.sample(s, float2(gid) * 0.5).rg;
    float u = uv.x - 0.5;
    float v = uv.y - 0.5;

    // BT.601 full range conversion
    float r = y + 1.402 * v;
    float g = y - 0.344136 * u - 0.714136 * v;
    float b = y + 1.772 * u;

    float4 out = float4(clamp(r, 0.0, 1.0),
                        clamp(g, 0.0, 1.0),
                        clamp(b, 0.0, 1.0),
                        1.0);
    outTex.write(out, gid);
}
)MSL";
} // namespace

bool TextureLoader::ensurePremulFixupPipeline() {
    if (m_premulFixupReady) return m_premulFixupPipeline != nil;
    m_premulFixupReady = true;
    NSError* err = nil;
    m_premulFixupLibrary = [m_device newLibraryWithSource:@(kPremulFixupMSL) options:nil error:&err];
    if (!m_premulFixupLibrary) {
        sLog.error("[PremulFixup] library compile failed: ", err ? err.localizedDescription.UTF8String : "unknown");
        return false;
    }
    id<MTLFunction> vsFn = [m_premulFixupLibrary newFunctionWithName:@"premul_fixup_vs"];
    id<MTLFunction> fsFn = [m_premulFixupLibrary newFunctionWithName:@"premul_fixup_fs"];
    if (!vsFn || !fsFn) {
        sLog.error("[PremulFixup] function lookup failed");
        return false;
    }
    MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
    desc.vertexFunction = vsFn;
    desc.fragmentFunction = fsFn;
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    desc.colorAttachments[0].blendingEnabled = NO;
    m_premulFixupPipeline = [m_device newRenderPipelineStateWithDescriptor:desc error:&err];
    if (!m_premulFixupPipeline) {
        sLog.error("[PremulFixup] pipeline creation failed: ", err ? err.localizedDescription.UTF8String : "unknown");
        return false;
    }
    if (!m_premulFixupQueue) {
        m_premulFixupQueue = [m_device newCommandQueue];
    }
    return true;
}

// Sample a block-compressed source texture via a one-shot fullscreen pass and
// return a new BGRA8Unorm texture whose RGB has been multiplied by A.
// Downstream bilinear filters now see premul data → no dark-halo artifact at
// feather edges.  Falls back to returning `src` unchanged on pipeline failure.
id<MTLTexture> TextureLoader::premulResolveCompressed(id<MTLTexture> src) {
    if (!src) return nil;
    if (!ensurePremulFixupPipeline()) return src;
    const NSUInteger mipCount = std::max<NSUInteger>(1u, src.mipmapLevelCount);
    MTLTextureDescriptor* d = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                     width:src.width
                                    height:src.height
                                 mipmapped:mipCount > 1];
    d.mipmapLevelCount = mipCount;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> dst = [m_device newTextureWithDescriptor:d];
    if (!dst) return src;

    id<MTLCommandBuffer> cb = [m_premulFixupQueue commandBuffer];
    for (NSUInteger mip = 0; mip < mipCount; ++mip) {
        const NSUInteger width = std::max<NSUInteger>(1u, src.width >> mip);
        const NSUInteger height = std::max<NSUInteger>(1u, src.height >> mip);
        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = dst;
        rpd.colorAttachments[0].level = mip;
        // The resolved texture is a persistent asset, so no texel may retain
        // an undefined value if rasterization misses an edge sample.
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
        [enc setRenderPipelineState:m_premulFixupPipeline];
        [enc setFragmentTexture:src atIndex:0];
        const uint32_t mipLevel = (uint32_t)mip;
        [enc setFragmentBytes:&mipLevel length:sizeof(mipLevel) atIndex:0];
        [enc setViewport:(MTLViewport){0, 0, (double)width, (double)height, 0.0, 1.0}];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        sLog.error("[PremulFixup] command buffer failed: ",
                   cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
        return src;
    }
    return dst;
}

id<MTLTexture> TextureLoader::uploadStaticTexture(MTLPixelFormat pixelFormat,
                                                  size_t width,
                                                  size_t height,
                                                  bool mipmapped,
                                                  const void* bytes,
                                                  size_t bytesPerRow) {
    if (!m_device || !bytes || width == 0 || height == 0 || bytesPerRow == 0) return nil;

    static const bool kPrivateUploads = []() {
        const char* s = ::getenv("SCENE_STATIC_TEXTURE_PRIVATE");
        return !s || !(s[0] == '0' && s[1] == '\0');
    }();

    auto makeShared = [&]() -> id<MTLTexture> {
        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixelFormat
                                                               width:width
                                                              height:height
                                                           mipmapped:mipmapped ? YES : NO];
        desc.usage = MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> texture = [m_device newTextureWithDescriptor:desc];
        if (!texture) return nil;
        [texture replaceRegion:MTLRegionMake2D(0, 0, width, height)
                   mipmapLevel:0
                     withBytes:bytes
                   bytesPerRow:bytesPerRow];
        if (!mipmapped) return texture;

        id<MTLCommandQueue> queue = m_uploadCommandQueue;
        bool mustWait = false;
        if (!queue) {
            if (!m_premulFixupQueue) m_premulFixupQueue = [m_device newCommandQueue];
            queue = m_premulFixupQueue;
            mustWait = true;
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit generateMipmapsForTexture:texture];
        [blit endEncoding];
        [cb commit];
        // Loaders without a render queue cannot establish GPU ordering, so
        // retain the legacy synchronous fallback.  GUI/headless production
        // paths inject their render queue and never wait here.
        if (mustWait) [cb waitUntilCompleted];
        return texture;
    };

    // A Private texture is useful only when the upload blit and subsequent
    // draw are ordered on the same queue.  Without that guarantee, preserve
    // the compatible Shared path instead of introducing a cross-queue race.
    if (!kPrivateUploads || !m_uploadCommandQueue) return makeShared();

    MTLTextureDescriptor* stagingDesc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixelFormat
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    stagingDesc.usage = MTLTextureUsageShaderRead;
    stagingDesc.storageMode = MTLStorageModeShared;
    id<MTLTexture> staging = [m_device newTextureWithDescriptor:stagingDesc];
    if (!staging) return makeShared();
    [staging replaceRegion:MTLRegionMake2D(0, 0, width, height)
               mipmapLevel:0
                 withBytes:bytes
               bytesPerRow:bytesPerRow];

    MTLTextureDescriptor* privateDesc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixelFormat
                                                           width:width
                                                          height:height
                                                       mipmapped:mipmapped ? YES : NO];
    privateDesc.usage = MTLTextureUsageShaderRead;
    privateDesc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> texture = [m_device newTextureWithDescriptor:privateDesc];
    if (!texture) return makeShared();

    id<MTLCommandBuffer> cb = [m_uploadCommandQueue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!cb || !blit) return makeShared();
    [blit copyFromTexture:staging
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(width, height, 1)
                toTexture:texture
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    if (mipmapped) [blit generateMipmapsForTexture:texture];
    [blit endEncoding];
    [cb addCompletedHandler:^(__unused id<MTLCommandBuffer> completed) {
        // Capturing staging keeps it alive until the asynchronous copy has
        // completed; it is released with this block immediately afterwards.
        (void)staging;
    }];
    [cb commit];
    return texture;
}

TextureLoader::TextureLoader(id<MTLDevice> device, id<MTLCommandQueue> uploadCommandQueue)
    : m_device(device), m_uploadCommandQueue(uploadCommandQueue) {
    m_videoQueue = dispatch_queue_create("scene.macos.video", DISPATCH_QUEUE_SERIAL);
    m_videoQueueKey = &m_videoQueueKey;
    dispatch_queue_set_specific(m_videoQueue, m_videoQueueKey, m_videoQueueKey, nullptr);
    // Video conversion output is sampled by the scene renderer. Keep decode
    // conversion and scene rendering on one Metal queue so reuse of the
    // double-buffered video textures is ordered by command-buffer submission,
    // rather than racing a private conversion queue against render reads.
    m_videoCommandQueue = m_uploadCommandQueue ?: [m_device newCommandQueue];

    NSError* err = nil;
    m_videoLibrary = [m_device newLibraryWithSource:@(kVideoYuvMSL) options:nil error:&err];
    if (m_videoLibrary) {
        id<MTLFunction> fn = [m_videoLibrary newFunctionWithName:@"yuv_nv12_to_bgra"];
        if (fn) {
            m_yuvToBgraPipeline = [m_device newComputePipelineStateWithFunction:fn error:&err];
        }
    }
}

void TextureLoader::setUploadCommandQueue(id<MTLCommandQueue> uploadCommandQueue) {
    m_uploadCommandQueue = uploadCommandQueue;
}

TextureLoader::~TextureLoader() {
    @autoreleasepool {
        const size_t texCount = m_cache.size();
        const size_t videoCount = m_videoCache.size();
        const size_t probeCount = m_videoProbeCache.size();
        const size_t missingCount = m_missingTextures.size();

        if (m_videoCommandQueue) {
            id<MTLCommandBuffer> drain = [m_videoCommandQueue commandBuffer];
            if (drain) {
                [drain commit];
                [drain waitUntilCompleted];
            }
        }

        auto clearState = ^{
            @autoreleasepool {
                for (auto& [_, entry] : m_videoCache) {
                    if (!entry) continue;
                    disposeVideoEntry(*entry);
                }

                auto removeTemp = [](const std::string& path) {
                    if (path.empty()) return;
                    std::error_code ec;
                    std::filesystem::remove(path, ec);
                };
                for (const auto& [_, entry] : m_videoCache) {
                    if (entry) removeTemp(entry->tempPath);
                }
                for (const auto& [_, probe] : m_videoProbeCache) {
                    removeTemp(probe.tempPath);
                }

                m_videoCache.clear();
                m_videoEntriesExist.store(false, std::memory_order_release);
                m_videoControls.clear();
                m_videoProbeCache.clear();
                m_cache.clear();
                m_missingTextures.clear();
                m_maskBounds.clear();
                m_alphaBounds.clear();
                m_spritesheets.clear();
                m_texFormats.clear();
                m_texFlags.clear();
                m_texResolution.clear();
                m_texClamp.clear();
                m_texNonPowerOfTwo.clear();
                m_texHasAlpha.clear();

                m_black = nil;
                m_white = nil;
                m_transparent = nil;
                m_debug = nil;
                m_uploadCommandQueue = nil;
                m_videoCommandQueue = nil;
                m_videoLibrary = nil;
                m_yuvToBgraPipeline = nil;
                m_premulFixupQueue = nil;
                m_premulFixupLibrary = nil;
                m_premulFixupPipeline = nil;
                m_premulFixupReady = false;
            }
        };

        if (cacheDebugEnabled()) {
            sLog.out("[CacheDebug] TextureLoader dtor beforeClear tex=", texCount,
                     " video=", videoCount,
                     " probe=", probeCount,
                     " missing=", missingCount);
        }

        if (m_videoQueue && dispatch_get_specific(m_videoQueueKey)) {
            clearState();
        } else if (m_videoQueue) {
            dispatch_sync(m_videoQueue, clearState);
        } else {
            clearState();
        }

        m_videoQueue = nullptr;
        m_videoQueueKey = nullptr;
        m_device = nil;

        if (cacheDebugEnabled()) {
            sLog.out("[CacheDebug] TextureLoader dtor afterClear tex=", m_cache.size(),
                     " video=", m_videoCache.size(),
                     " probe=", m_videoProbeCache.size(),
                     " missing=", m_missingTextures.size());
        }
    }
}

bool TextureLoader::resolveVideoURLCached(const std::string& name,
                                         WallpaperEngine::Assets::AssetLocator& assets,
                                         std::filesystem::path& resolved,
                                         std::string& tempPath,
                                         NSURL** outURL) {
    resolved.clear();
    tempPath.clear();
    if (outURL) *outURL = nil;
    if (name.empty()) return false;

    if (auto it = m_videoProbeCache.find(name); it != m_videoProbeCache.end() && it->second.initialized) {
        const auto& probe = it->second;
        if (!probe.isVideo) return false;
        resolved = probe.resolved;
        tempPath = probe.tempPath;
        if (outURL && !probe.filePath.empty()) {
            *outURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:probe.filePath.c_str()]];
        }
        return outURL ? (*outURL != nil) : true;
    }

    VideoProbe probe;
    probe.initialized = true;
    NSURL* url = nil;
    if (!resolveVideoURL(name, assets, probe.resolved, probe.tempPath, &url)) {
        m_videoProbeCache[name] = probe;
        return false;
    }

    probe.isVideo = true;
    if (url) {
        NSString* path = [url path];
        if (path) probe.filePath = std::string([path UTF8String]);
    }
    m_videoProbeCache[name] = probe;

    resolved = probe.resolved;
    tempPath = probe.tempPath;
    if (outURL && !probe.filePath.empty()) {
        *outURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:probe.filePath.c_str()]];
    }
    return outURL ? (*outURL != nil) : true;
}

static id<MTLTexture> make1x1BGRA(id<MTLDevice> device, uint8_t b, uint8_t g, uint8_t r, uint8_t a) {
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                    width:1
                                                                                   height:1
                                                                                mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModeShared;

    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    const uint8_t bgra[4] = {b, g, r, a};
    [tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:bgra bytesPerRow:4];
    return tex;
}

id<MTLTexture> TextureLoader::blackTexture() {
    if (!m_black) {
        m_black = make1x1BGRA(m_device, 0, 0, 0, 255);
        m_texHasAlpha["util/black"] = false;
    }
    return m_black;
}

id<MTLTexture> TextureLoader::whiteTexture() {
    if (!m_white) {
        m_white = make1x1BGRA(m_device, 255, 255, 255, 255);
        m_texHasAlpha["util/white"] = false;
    }
    return m_white;
}

id<MTLTexture> TextureLoader::transparentTexture() {
    if (!m_transparent) {
        m_transparent = make1x1BGRA(m_device, 0, 0, 0, 0);
        m_texHasAlpha["util/transparent"] = true;
    }
    return m_transparent;
}

id<MTLTexture> TextureLoader::debugTexture() {
    if (!m_debug) {
        m_debug = make1x1BGRA(m_device, 0, 255, 0, 255);
        m_texHasAlpha["util/debug"] = false;
    }
    return m_debug;
}

void TextureLoader::setVideoControl(const std::string& name, const VideoControl& control) {
    if (name.empty()) return;
    auto apply = ^{
        m_videoControls[name] = control;
    };
    if (m_videoQueue && dispatch_get_specific(m_videoQueueKey)) {
        apply();
    } else if (m_videoQueue) {
        dispatch_sync(m_videoQueue, apply);
    } else {
        apply();
    }
}

void TextureLoader::clearVideoControl(const std::string& name) {
    if (name.empty()) return;
    auto apply = ^{
        m_videoControls.erase(name);
    };
    if (m_videoQueue && dispatch_get_specific(m_videoQueueKey)) {
        apply();
    } else if (m_videoQueue) {
        dispatch_sync(m_videoQueue, apply);
    } else {
        apply();
    }
}

void TextureLoader::synchronizeRequestedGlobalPlaybackStateOnVideoQueue(
    bool pauseExistingTransports) {
    Detail::GlobalVideoPlaybackPolicy requested;
    uint64_t requestedRevision = 0;
    {
        std::lock_guard<std::mutex> lock(m_requestedVideoPlaybackMutex);
        requested = m_requestedVideoPlayback;
        requestedRevision =
            m_requestedVideoPlaybackRevision.load(std::memory_order_relaxed);
    }

    const Detail::GlobalVideoPlaybackPolicy previouslyApplied{
        m_globalVideoPaused,
        m_globalVideoPlaybackRate,
    };
    m_globalVideoPaused = requested.paused;
    m_globalVideoPlaybackRate = requested.rate;
    m_appliedVideoPlaybackRevision = requestedRevision;

    const bool enteredTransportPause =
        requested.entersTransportPauseFrom(previouslyApplied);
    const bool enteredExplicitPause =
        requested.entersExplicitPauseFrom(previouslyApplied);
    if (!pauseExistingTransports ||
        (!enteredTransportPause && !enteredExplicitPause)) return;

    // This path is invoked directly by the host pause/rate setter, before the
    // display link is allowed to stop. Do not wait for loadTextureAtTime(): a
    // fully occluded renderer may never submit that next frame. Explicit host
    // pauses freeze at the last Scene sample immediately; a smooth rate ramp
    // reaching zero leaves final anchoring to that ramp's last rendered frame.
    for (auto& [_, entryBox] : m_videoCache) {
        if (!entryBox || !entryBox->host || !entryBox->host.player) continue;

        // Freeze the logical transport at the last Scene sample.  Never query
        // AVPlayer.currentTime here: its media clock may have advanced beyond
        // the last rendered frame, while the renderer's Scene clock is the
        // authoritative timeline shared with particles and scripts.
        // An explicit host pause may stop the display link immediately, so it
        // must also freeze the logical entry here. A zero-rate edge produced
        // by the smooth playback ramp still has a final render in progress;
        // leave that entry unmodified so loadTextureAtTime() can anchor it at
        // this frame's newer Scene time rather than one frame early.
        if (enteredExplicitPause &&
            !entryBox->paused && entryBox->initializedTimeline) {
            const double fallback = (entryBox->lastTime >= 0.0)
                ? entryBox->lastTime
                : entryBox->playStartMedia;
            entryBox->pausedAt =
                Detail::GlobalVideoPlaybackPolicy::sceneAnchoredMediaTime(
                    entryBox->playStartMedia,
                    entryBox->playStartWall,
                    entryBox->lastSceneTime,
                    entryBox->timelineRate,
                    fallback);
            entryBox->paused = true;
            entryBox->playStartWall = entryBox->lastSceneTime;
            entryBox->playStartMedia = entryBox->pausedAt;
            entryBox->prerollReady = false;
            ++entryBox->transportGeneration;
        } else if (enteredTransportPause && !entryBox->paused) {
            // The zero-rate render that follows will establish the exact
            // pausedAt value. Advance the generation now so a conversion from
            // the formerly-running transport cannot publish in between.
            ++entryBox->transportGeneration;
        }
        [entryBox->host.player pause];
        entryBox->host.player.rate = 0.0f;

        // A periodic observation captured before the host pause becomes stale
        // as soon as the player is resumed.  Force the first resumed frame to
        // validate against the scene-clock anchor instead of projecting that
        // old observation across the occluded interval.
        entryBox->host.hasObservedItemTime = NO;
        entryBox->sceneClockSampling = true;
    }
}

void TextureLoader::requestGlobalPlaybackState(std::optional<bool> paused,
                                               std::optional<double> rate) {
    bool changed = false;
    {
        std::lock_guard<std::mutex> lock(m_requestedVideoPlaybackMutex);
        const bool nextPaused = paused.value_or(m_requestedVideoPlayback.paused);
        const double nextRate = rate.value_or(m_requestedVideoPlayback.rate);
        changed = m_requestedVideoPlayback.update(nextPaused, nextRate);
        if (changed) {
            m_requestedVideoPlaybackRevision.fetch_add(
                1, std::memory_order_release);
        }
    }

    // Steady scenes call setGlobalPlaybackState once per rendered frame.  The
    // overwhelmingly common unchanged state must not synchronously enter the
    // serial video queue.  Before the first video entry exists, changed state
    // is retained by the requested policy and consumed during entry creation.
    if (!changed || !m_videoEntriesExist.load(std::memory_order_acquire)) return;

    auto apply = ^{
        synchronizeRequestedGlobalPlaybackStateOnVideoQueue(true);
    };
    if (m_videoQueue && dispatch_get_specific(m_videoQueueKey)) {
        apply();
    } else if (m_videoQueue) {
        dispatch_sync(m_videoQueue, apply);
    } else {
        apply();
    }
}

void TextureLoader::setGlobalPaused(bool paused) {
    requestGlobalPlaybackState(paused, std::nullopt);
}

void TextureLoader::setGlobalPlaybackRate(double rate) {
    requestGlobalPlaybackState(std::nullopt, rate);
}

void TextureLoader::setGlobalPlaybackState(bool paused, double rate) {
    requestGlobalPlaybackState(paused, rate);
}

id<MTLTexture> TextureLoader::loadTexture(const std::string& name, WallpaperEngine::Assets::AssetLocator& assets) {
    // SCENE_DUMP_TEX helper — runs once per matching texture, after the
    // cache has a real entry for it.  Any return path from loadTexture
    // funnels through the cache (positive or blackTexture), so calling
    // this lambda right before every return is noisy — instead run it
    // at the next entry for the same name (which gets a cache hit).
    auto maybeDumpCachedTexture = [&](const std::string& cachedName, id<MTLTexture> tex) {
        static const char* kDumpTex = ::getenv("SCENE_DUMP_TEX");
        static std::unordered_set<std::string> s_dumpedTex;
        if (!kDumpTex || !kDumpTex[0]) return;
        if (!tex || tex == blackTexture() || tex.width == 0 || tex.height == 0) return;
        if (cachedName.find(kDumpTex) == std::string::npos) return;
        if (!s_dumpedTex.insert(cachedName).second) return;
        const NSUInteger w = tex.width;
        const NSUInteger h = tex.height;
        const NSUInteger bpr = w * 4;
        NSMutableData* buf = [NSMutableData dataWithLength:bpr * h];
        [tex getBytes:buf.mutableBytes bytesPerRow:bpr fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGBitmapInfo info = kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaPremultipliedFirst;
        CGContextRef ctx = CGBitmapContextCreate(buf.mutableBytes, w, h, 8, bpr, cs, info);
        CGColorSpaceRelease(cs);
        if (!ctx) return;
        CGImageRef img = CGBitmapContextCreateImage(ctx);
        CGContextRelease(ctx);
        if (!img) return;
        std::string safeName = cachedName;
        for (auto& c : safeName) if (c == '/' || c == '\\') c = '_';
        NSString* outPath = [NSString stringWithFormat:@"/tmp/scene_tex_%s.png",
                             safeName.c_str()];
        NSURL* url = [NSURL fileURLWithPath:outPath];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, kUTTypePNG, 1, NULL);
        if (dst) {
            CGImageDestinationAddImage(dst, img, NULL);
            CGImageDestinationFinalize(dst);
            CFRelease(dst);
            sLog.out("[DumpTex] wrote ", [outPath UTF8String], " (", (int)w, "x", (int)h, ")");
        }
        CGImageRelease(img);
    };

    if (name.empty()) return blackTexture();
    if (isRenderTargetName(name)) {
        // RT 不是文件纹理
        return nil;
    }

    if (auto it = m_cache.find(name); it != m_cache.end()) {
        maybeDumpCachedTexture(name, it->second);
        return it->second;
    }
    if (m_missingTextures.find(name) != m_missingTextures.end()) return blackTexture();

    // 视频纹理：使用按时间路径，避免缓存成静态首帧。
    {
        std::filesystem::path resolved;
        std::string tempPath;
        NSURL* url = nil;
        if (resolveVideoURLCached(name, assets, resolved, tempPath, &url)) {
            return loadTextureAtTime(name, assets, 0.0);
        }
    }

    // 在当前环境里 MTKTextureLoader 会对 PNG 直接报 "Image decoding failed"。
    // 采用 ImageIO 解码 + 手动上传 BGRA8 纹理，确保最小闭环可运行。

    // Wallpaper Engine 资产有时不带扩展名，且材质纹理可能在 materials/ 下。
    // v0.2：做最小候选路径扩展，提升 workshop 兼容性。
    std::vector<std::filesystem::path> candidates;
    candidates.emplace_back(name);

    const std::filesystem::path p(name);
    bool hasExt = false;
    if (p.has_extension()) {
        const std::string ext = p.extension().string();
        hasExt = (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".tex" || ext == ".mp4");
    }
    // NOTE: 即使 name 自带子目录（effects/、masks/），导出资产也经常位于 materials/*。
    // 所以不要用 has_parent_path 来决定是否添加 materials/ 前缀。

    if (!hasExt) {
        // Prefer .tex over .png/.jpg: the native .tex container carries the exact pixel
        // format (e.g. RG88 flowmasks) that shaders rely on; .png/.jpg are visual previews
        // that only contain RGBA approximations of the data.
        candidates.emplace_back(name + std::string(".tex"));
        candidates.emplace_back(name + std::string(".png"));
        candidates.emplace_back(name + std::string(".jpg"));
        candidates.emplace_back(name + std::string(".jpeg"));
        candidates.emplace_back(name + std::string(".mp4"));
    }

    const bool alreadyMaterials = (p.begin() != p.end() && *p.begin() == "materials");
    if (!alreadyMaterials) {
        candidates.emplace_back(std::filesystem::path("materials") / p);
        if (!hasExt) {
            candidates.emplace_back(std::filesystem::path("materials") / std::filesystem::path(name + std::string(".tex")));
            candidates.emplace_back(std::filesystem::path("materials") / std::filesystem::path(name + std::string(".png")));
            candidates.emplace_back(std::filesystem::path("materials") / std::filesystem::path(name + std::string(".jpg")));
            candidates.emplace_back(std::filesystem::path("materials") / std::filesystem::path(name + std::string(".jpeg")));
            candidates.emplace_back(std::filesystem::path("materials") / std::filesystem::path(name + std::string(".mp4")));
        }
    }

    NSData* data = nil;
    WallpaperEngine::Data::Utils::ReadStreamSharedPtr texStream;
    std::filesystem::path resolved;
    std::string rawBytes;
    const bool directTexStream = [] {
        const char* value = ::getenv("SCENE_TEX_STREAM_DIRECT");
        return !(value && value[0] == '0' && value[1] == '\0');
    }();
    auto storeHasAlpha = [&](const std::string& key, const std::filesystem::path& resolvedPath, bool hasAlpha) {
        if (!key.empty()) m_texHasAlpha[key] = hasAlpha;
        if (!resolvedPath.empty() && resolvedPath.string() != key) {
            m_texHasAlpha[resolvedPath.string()] = hasAlpha;
        }
    };

    for (const auto& cand : candidates) {
        // TEX parsing consumes a stream and already copies/decompresses each
        // mip into its final payload. Keep the source file-backed instead of
        // materializing string -> NSData -> istringstream copies first.
        if (directTexStream && cand.has_extension() && cand.extension() == ".tex") {
            try {
                auto candidateStream = assets.read(cand);
                if (candidateStream && candidateStream->peek() != std::char_traits<char>::eof()) {
                    candidateStream->clear();
                    candidateStream->seekg(0, std::ios::beg);
                    texStream = std::move(candidateStream);
                    resolved = cand;
                    data = nil;
                    rawBytes.clear();
                    break;
                }
            } catch (...) {
                // try the physical/image and remaining candidate paths
            }
        }

        // 1) 优先读取 physicalPath（目录资产最稳）
        try {
            const auto phys = assets.physicalPath(cand);
            if (!phys.empty() && std::filesystem::exists(phys)) {
                NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:phys.string().c_str()]];
                data = [NSData dataWithContentsOfURL:url];
                if (data && data.length > 0) {
                    resolved = cand;
                    rawBytes.clear();
                    break;
                }
            }
        } catch (...) {
            // ignore and fallback
        }

        // 2) fallback：VFS 读取 bytes（支持 pkg/vfs-only）
        if (!data) {
            try {
                rawBytes = assets.readString(cand);
            } catch (...) {
                // try next candidate
                continue;
            }

            if (!rawBytes.empty()) {
                data = [NSData dataWithBytes:rawBytes.data() length:rawBytes.size()];
                resolved = cand;
                break;
            }
        }
    }

    if ((!data || data.length == 0) && !texStream) {
        sLog.error("[ERROR] TextureLoader failed to resolve texture: ", name);
        m_missingTextures.insert(name);
        m_cache.emplace(name, blackTexture());
        return blackTexture();
    }

    auto isTexContainer = [&](const std::filesystem::path& path, NSData* d) {
        if (path.has_extension() && path.extension() == ".tex") return true;
        if (!d || d.length < 4) return false;
        const uint8_t* b = (const uint8_t*)d.bytes;
        return b[0] == 'T' && b[1] == 'E' && b[2] == 'X' && b[3] == 'B';
    };

    auto tryLoadAltTexJsonMeta = [&](const std::filesystem::path& resolvedPath, size_t texW, size_t texH) -> TexJsonMeta {
        if (resolvedPath.empty()) return {};
        std::filesystem::path metaPath = resolvedPath;
        if (metaPath.has_extension()) {
            metaPath.replace_extension(".tex");
        }
        metaPath += "-json";

        std::string metaBytes;
        try {
            const auto phys = assets.physicalPath(metaPath);
            if (!phys.empty() && std::filesystem::exists(phys)) {
                metaBytes = assets.readString(metaPath);
            }
        } catch (...) {
        }
        if (metaBytes.empty()) {
            try {
                metaBytes = assets.readString(metaPath);
            } catch (...) {
            }
        }
        if (metaBytes.empty()) return {};
        return parseTexJsonMeta(metaBytes, texW, texH);
    };

    // 0) .tex 容器：走 TextureParser
    if (texStream || isTexContainer(resolved, data)) {
        try {
            WallpaperEngine::Data::Utils::ReadStreamSharedPtr source = texStream;
            if (!source) {
                if (rawBytes.empty()) {
                    rawBytes.assign((const char*)data.bytes, (size_t)data.length);
                }
                source = std::make_shared<std::istringstream>(
                    std::move(rawBytes), std::ios::binary);
            }
            WallpaperEngine::Data::Utils::BinaryReader br(std::move(source));
            const bool needsAuthoredMipChain =
                m_authoredMipChainRequests.contains(name);
            const bool selectiveMipParse = selectiveTexMipParseEnabled();
            WallpaperEngine::Data::Parsers::TextureParseOptions parseOptions;
            parseOptions.mipmapRetention =
                selectiveMipParse && !needsAuthoredMipChain
                    ? WallpaperEngine::Data::Parsers::TextureMipmapRetention::LargestPerImage
                    : WallpaperEngine::Data::Parsers::TextureMipmapRetention::All;
            parseOptions.retainCompressedData = !selectiveMipParse;
            auto tex = WallpaperEngine::Data::Parsers::TextureParser::parse(
                br, parseOptions);
            m_texFlags[name] = tex->flags;

            // v0.2：取 image0 的最大 mipmap（以 area 选最大，避免 mip 顺序不确定）
            if (tex->images.empty() || tex->images.begin()->second.empty()) {
                sLog.error("[ERROR] TextureLoader .tex has no mipmaps: ", name);
                m_missingTextures.insert(name);
                m_cache.emplace(name, blackTexture());
                return blackTexture();
            }

            const auto& mipmaps = tex->images.begin()->second;
            const WallpaperEngine::Data::Assets::Mipmap* best = nullptr;
            uint64_t bestArea = 0;
            for (const auto& m : mipmaps) {
                const uint64_t area = (uint64_t)m->width * (uint64_t)m->height;
                if (area > bestArea) {
                    bestArea = area;
                    best = m.get();
                }
            }
            if (!best) {
                sLog.error("[ERROR] TextureLoader .tex no suitable mipmap: ", name);
                m_missingTextures.insert(name);
                m_cache.emplace(name, blackTexture());
                return blackTexture();
            }
            const bool blockCompressed =
                tex->format == WallpaperEngine::Data::Assets::TextureFormat_DXT1 ||
                tex->format == WallpaperEngine::Data::Assets::TextureFormat_DXT5 ||
                tex->format == WallpaperEngine::Data::Assets::TextureFormat_BC7;

            // Animated TEX containers may split one timeline across multiple
            // image atlases. Frame::frameNumber selects the image, while x/y
            // selects a cell inside that image. Amiya's bird has 44 cells in
            // image 0 and its final 12 frames in image 1; treating frameNumber
            // as a timeline label sampled those final frames from image 0 and
            // made the bird jump back on-screen before disappearing.
            uint32_t maxAnimationImage = 0;
            for (const auto& frame : tex->frames) {
                if (frame) maxAnimationImage = std::max(maxAnimationImage, frame->frameNumber);
            }
            struct AnimationAtlasPlane {
                const WallpaperEngine::Data::Assets::Mipmap* mip = nullptr;
                size_t rowOffsetPixels = 0;
                uint32_t rowOffsetCells = 0;
                uint32_t cols = 0;
                uint32_t rows = 0;
            };
            std::vector<AnimationAtlasPlane> animationAtlasPlanes;
            size_t animationAtlasWidth = best->width;
            size_t animationAtlasHeight = best->height;
            const float animationCellWidth =
                (!tex->frames.empty() && tex->frames.front())
                    ? tex->frames.front()->width1
                    : 0.0f;
            const float animationCellHeight =
                (!tex->frames.empty() && tex->frames.front())
                    ? tex->frames.front()->height1
                    : 0.0f;
            if (tex->hasSpritesheet() && maxAnimationImage > 0 &&
                animationCellWidth > 0.0f && animationCellHeight > 0.0f) {
                animationAtlasPlanes.reserve((size_t)maxAnimationImage + 1u);
                size_t rowOffsetPixels = 0;
                uint32_t rowOffsetCells = 0;
                size_t combinedWidth = 0;
                for (uint32_t imageIndex = 0; imageIndex <= maxAnimationImage; ++imageIndex) {
                    const auto imageIt = tex->images.find(imageIndex);
                    const WallpaperEngine::Data::Assets::Mipmap* imageBest = nullptr;
                    uint64_t imageBestArea = 0;
                    if (imageIt != tex->images.end()) {
                        for (const auto& mip : imageIt->second) {
                            const uint64_t area = (uint64_t)mip->width * (uint64_t)mip->height;
                            if (area > imageBestArea) {
                                imageBestArea = area;
                                imageBest = mip.get();
                            }
                        }
                    }
                    if (!imageBest || !imageBest->uncompressedData) {
                        animationAtlasPlanes.clear();
                        break;
                    }
                    const uint32_t cols = (uint32_t)std::lround(
                        (double)imageBest->width / (double)animationCellWidth);
                    const uint32_t rows = (uint32_t)std::lround(
                        (double)imageBest->height / (double)animationCellHeight);
                    if (cols == 0 || rows == 0 ||
                        std::abs((double)imageBest->width -
                                 (double)cols * animationCellWidth) > 0.5 ||
                        std::abs((double)imageBest->height -
                                 (double)rows * animationCellHeight) > 0.5) {
                        animationAtlasPlanes.clear();
                        break;
                    }
                    animationAtlasPlanes.push_back(AnimationAtlasPlane{
                        imageBest, rowOffsetPixels, rowOffsetCells, cols, rows});
                    combinedWidth = std::max(combinedWidth, (size_t)imageBest->width);
                    rowOffsetPixels += imageBest->height;
                    rowOffsetCells += rows;
                }
                if (!animationAtlasPlanes.empty()) {
                    animationAtlasWidth = combinedWidth;
                    animationAtlasHeight = rowOffsetPixels;
                }
            }
            const bool stackAnimationAtlases =
                blockCompressed && animationAtlasPlanes.size() > 1;

            if (const char* dbg = ::getenv("SCENE_TEX_DEBUG"); dbg && dbg[0] == '1' && dbg[1] == '\0') {
                sLog.out("[INFO] .tex debug name=", name,
                         " format=", (int)tex->format,
                         " flags=0x", std::hex, (uint32_t)tex->flags, std::dec,
                         " fif=", (int)tex->freeImageFormat,
                         " isVideoMp4=", tex->isVideoMp4 ? 1 : 0,
                         " container=", (int)tex->containerVersion,
                         " texW/H=", tex->textureWidth, "x", tex->textureHeight,
                         " w/h=", tex->width, "x", tex->height,
                         " imageCount=", tex->imageCount,
                         " images=", tex->images.size(),
                         " best=", best->width, "x", best->height,
                         " compression=", best->compression,
                         " bytes=", best->uncompressedSize,
                         " animated=", tex->isAnimated() ? 1 : 0,
                         " animFrames=", tex->frames.size(),
                         " sprite=", tex->spritesheetCols, "x", tex->spritesheetRows,
                         "/", tex->spritesheetFrames,
                         " atlasImages=", animationAtlasPlanes.size(),
                         " duration=", tex->spritesheetDuration);
                for (const auto& [imageIndex, imageMips] : tex->images) {
                    for (const auto& mip : imageMips) {
                        sLog.out("[INFO] .tex image=", imageIndex,
                                 " mip=", mip->width, "x", mip->height,
                                 " bytes=", mip->uncompressedSize,
                                 " compression=", mip->compression);
                    }
                }
                if (!tex->frames.empty() && tex->frames.front()) {
                    const auto& f = *tex->frames.front();
                    sLog.out("[INFO] .tex animation first frame number=", f.frameNumber,
                             " time=", f.frametime,
                             " xy=", f.x, ",", f.y,
                             " width=", f.width1, ",", f.width2,
                             " height=", f.height1, ",", f.height2);
                }
                if (!tex->spritesheetSequenceCells.empty()) {
                    std::ostringstream sequence;
                    for (size_t i = 0; i < tex->spritesheetSequenceCells.size(); ++i) {
                        if (i) sequence << ',';
                        sequence << tex->spritesheetSequenceCells[i];
                    }
                    sLog.out("[INFO] .tex animation cells=", sequence.str());
                    std::ostringstream timeline;
                    for (size_t i = 0; i < tex->frames.size(); ++i) {
                        const auto& frame = tex->frames[i];
                        if (!frame) continue;
                        if (timeline.tellp() > 0) timeline << ',';
                        timeline << i << ':' << frame->frameNumber
                                 << '@' << frame->frametime
                                 << "->" << tex->spritesheetSequenceCells[i];
                    }
                    sLog.out("[INFO] .tex animation timeline=index:frameNumber@seconds->cell ",
                             timeline.str());
                }
                if (!best->json.empty()) {
                    const size_t n = std::min<size_t>(best->json.size(), 400);
                    sLog.out("[INFO] .tex debug mip.json[0..", n, "]:", best->json.substr(0, n));
                }
            }

            const size_t w = best->width;
            const size_t h = best->height;
            if (w == 0 || h == 0 || !best->uncompressedData) {
                sLog.error("[ERROR] TextureLoader .tex invalid mipmap: ", name);
                m_missingTextures.insert(name);
                m_cache.emplace(name, blackTexture());
                return blackTexture();
            }
            const TexJsonMeta meta = tryLoadTexJsonMeta(resolved, assets, w, h);
            // Animated atlases can be enormous (Amiya's bird atlas is
            // 7680x7920). Expanding one to BGRA8 merely to premultiply it costs
            // 4x the BC3 storage and, on large render targets, is not a robust
            // one-shot conversion path. Keep compressed spritesheets in their
            // authored straight-alpha domain and select straight-source blend
            // factors when compositing into the renderer's premultiplied target.
            const bool compressedSpritesheetStaysStraight =
                WE::premulAlphaEnabled() &&
                blockCompressed &&
                (tex->hasSpritesheet() || meta.spritesheet.has_value()) &&
                !isDataTextureName(name);
            auto applyTexJsonMeta = [&](const TexJsonMeta& m) {
                if (m.spritesheet.has_value()) m_spritesheets[name] = *m.spritesheet;
                if (m.clampUVs.has_value()) m_texClamp[name] = *m.clampUVs;
                if (m.nonPowerOfTwo.has_value()) m_texNonPowerOfTwo[name] = *m.nonPowerOfTwo;
            };
            auto applyParsedTexSpritesheet = [&]() {
                if (!tex->hasSpritesheet()) return;
                TextureLoader::SpritesheetInfo info;
                info.cols = stackAnimationAtlases
                    ? (int)std::lround((double)animationAtlasWidth /
                                       (double)animationCellWidth)
                    : (int)tex->spritesheetCols;
                info.rows = stackAnimationAtlases
                    ? (int)std::lround((double)animationAtlasHeight /
                                       (double)animationCellHeight)
                    : (int)tex->spritesheetRows;
                info.frames = (int)tex->spritesheetFrames;
                info.duration = tex->spritesheetDuration;
                info.sequenceCells.reserve(tex->spritesheetSequenceCells.size());
                for (size_t i = 0; i < tex->spritesheetSequenceCells.size(); ++i) {
                    uint32_t cell = tex->spritesheetSequenceCells[i];
                    if (stackAnimationAtlases && i < tex->frames.size() && tex->frames[i] &&
                        tex->frames[i]->frameNumber < animationAtlasPlanes.size()) {
                        const auto& frame = *tex->frames[i];
                        const auto& plane = animationAtlasPlanes[frame.frameNumber];
                        const uint32_t col = (uint32_t)std::lround(
                            (double)frame.x / (double)animationCellWidth);
                        const uint32_t row = (uint32_t)std::lround(
                            (double)frame.y / (double)animationCellHeight);
                        cell = (plane.rowOffsetCells + row) * (uint32_t)info.cols + col;
                    }
                    info.sequenceCells.push_back((int)cell);
                }
                info.frameDurations = tex->spritesheetFrameDurations;
                info.frameWidthPx = (int)std::lround(animationCellWidth);
                info.frameHeightPx = (int)std::lround(animationCellHeight);
                info.clampUVs = (tex->flags & WallpaperEngine::Data::Assets::TextureFlags_ClampUVs) != 0 ||
                                (tex->flags & WallpaperEngine::Data::Assets::TextureFlags_ClampUVsBorder) != 0;
                info.nonPowerOfTwo = ((tex->textureWidth != 0 && tex->width != tex->textureWidth) ||
                                      (tex->textureHeight != 0 && tex->height != tex->textureHeight));
                info.requiresStraightAlphaBlend = compressedSpritesheetStaysStraight;
                if (info.cols > 0 && info.rows > 0 && info.frames > 0) {
                    m_spritesheets[name] = info;
                }
            };
            applyParsedTexSpritesheet();

            // Some .tex files store either:
            // - raw pixels (ARGB8888/RGB888/...)
            // - block-compressed payloads (DXT1/DXT5/BC7)
            // - or an embedded image file stream (PNG/JPEG/WebP/...) per mip
            // We handle all three in a best-effort manner.

            auto expectedBytesForFormat = [&](WallpaperEngine::Data::Assets::TextureFormat fmt, size_t ww, size_t hh) -> size_t {
                switch (fmt) {
                    case WallpaperEngine::Data::Assets::TextureFormat_ARGB8888: return ww * hh * 4;
                    case WallpaperEngine::Data::Assets::TextureFormat_RGB888: return ww * hh * 3;
                    case WallpaperEngine::Data::Assets::TextureFormat_RG88: return ww * hh * 2;
                    case WallpaperEngine::Data::Assets::TextureFormat_R8: return ww * hh;
                    case WallpaperEngine::Data::Assets::TextureFormat_DXT1: {
                        const size_t bw = (ww + 3) / 4;
                        const size_t bh = (hh + 3) / 4;
                        return bw * bh * 8;
                    }
                    case WallpaperEngine::Data::Assets::TextureFormat_DXT5:
                    case WallpaperEngine::Data::Assets::TextureFormat_BC7: {
                        const size_t bw = (ww + 3) / 4;
                        const size_t bh = (hh + 3) / 4;
                        return bw * bh * 16;
                    }
                    default:
                        return 0;
                }
            };

            auto tryDecodeViaImageIO = [&](const void* bytes, size_t len, bool* outHasAlpha) -> id<MTLTexture> {
                if (!bytes || len == 0) return nil;
                NSData* d = [NSData dataWithBytes:bytes length:len];
                CGImageSourceRef srcRef = CGImageSourceCreateWithData((__bridge CFDataRef)d, nullptr);
                if (!srcRef) return nil;
                CGImageRef img = CGImageSourceCreateImageAtIndex(srcRef, 0, nullptr);
                CFRelease(srcRef);
                if (!img) return nil;
                const bool hasAlpha = cgImageHasAlpha(img);
                if (outHasAlpha) *outHasAlpha = hasAlpha;

                const size_t iw = CGImageGetWidth(img);
                const size_t ih = CGImageGetHeight(img);
                if (iw == 0 || ih == 0) {
                    CGImageRelease(img);
                    return nil;
                }

                const size_t bytesPerRow = iw * 4;
                NSMutableData* rgba = [NSMutableData dataWithLength:bytesPerRow * ih];

                CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
                // Use premultiplied alpha to ensure CGContext creation succeeds on all macOS versions,
                // then un-premultiply on CPU to match Linux/stb's straight alpha expectation.
                CGBitmapInfo info = kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaPremultipliedFirst; // BGRA8
                CGContextRef ctx = CGBitmapContextCreate(rgba.mutableBytes, iw, ih, 8, bytesPerRow, cs, info);
                CGColorSpaceRelease(cs);
                if (!ctx) {
                    CGImageRelease(img);
                    return nil;
                }

                CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)iw, (CGFloat)ih), img);
                CGContextRelease(ctx);
                CGImageRelease(img);

                if (!hasAlpha) {
                    forceOpaqueAlphaBGRA((uint8_t*)rgba.mutableBytes, iw, ih, bytesPerRow);
                }
                normalizeAlphaFromPremulBGRA((uint8_t*)rgba.mutableBytes, iw, ih, bytesPerRow, name);
                if (!WE::premulAlphaEnabled() && meta.bleedTransparentColors.value_or(false)) {
                    bleedTransparentColorsBGRA((uint8_t*)rgba.mutableBytes, iw, ih, bytesPerRow);
                }
                if (hasAlpha) {
                    if (auto bb = computeAlphaBoundsBGRA((const uint8_t*)rgba.bytes,
                                                         (uint32_t)iw,
                                                         (uint32_t)ih,
                                                         textureAlphaBoundsThreshold())) {
                        m_alphaBounds[name] = *bb;
                    }
                }

                if (name.rfind("masks/", 0) == 0) {
                    uint8_t thr = 1;
                    if (const char* s = ::getenv("SCENE_MASK_BOUNDS_THRESHOLD")) {
                        const int t = std::atoi(s);
                        if (t >= 0 && t <= 255) thr = (uint8_t)t;
                    }
                    if (auto bb = computeMaskBoundsBGRA((const uint8_t*)rgba.bytes, (uint32_t)iw, (uint32_t)ih, thr, sceneInvertMaskDefaultOn())) {
                        m_maskBounds[name] = sceneFlipMaskYDefaultOn() ? flipMaskBoundsY(*bb) : *bb;
                    }
                }

                id<MTLTexture> mtl = uploadStaticTexture(MTLPixelFormatBGRA8Unorm,
                                                         iw,
                                                         ih,
                                                         false,
                                                         rgba.bytes,
                                                         bytesPerRow);
                if (!mtl) return nil;
                // ImageIO payloads are uploaded at the decoded image size, not
                // at the POT container dimensions recorded in the TEX header.
                // Keep UVs at 0..1 so cropped freeimage textures are not sampled
                // from only the header's real/padded fraction and stretched.
                m_texResolution[name] = TexResolution{(float)iw, (float)ih, (float)iw, (float)ih};
                // SCENE_TEX_DIM_LOG=1 — dump texture padded vs content
                // dimensions for every decoded .tex to verify whether
                // padded==content (no autosize cropping needed) or
                // content<padded (autosize should shrink the quad to content).
                static const bool kTexDimLog = []() {
                    const char* s = ::getenv("SCENE_TEX_DIM_LOG");
                    return s && s[0] == '1' && s[1] == '\0';
                }();
                if (kTexDimLog) {
                    sLog.out("[TexDim] ", name, " padded=", (int)iw, "x", (int)ih,
                             " real=", (int)iw, "x", (int)ih,
                             " decoded=", (int)iw, "x", (int)ih);
                }
                return mtl;
            };

            auto tryDecodeAuthoredStraightViaStb = [&](const void* bytes,
                                                        size_t len,
                                                        bool* outHasAlpha) -> id<MTLTexture> {
                if (!bytes || len == 0 || len > (size_t)std::numeric_limits<int>::max()) return nil;
                int iw = 0;
                int ih = 0;
                int sourceChannels = 0;
                stbi_uc* rgba = stbi_load_from_memory(
                    static_cast<const stbi_uc*>(bytes),
                    static_cast<int>(len),
                    &iw,
                    &ih,
                    &sourceChannels,
                    4);
                if (!rgba || iw <= 0 || ih <= 0) {
                    if (rgba) stbi_image_free(rgba);
                    return nil;
                }

                const bool hasAlpha = sourceChannels == 2 || sourceChannels == 4;
                if (outHasAlpha) *outHasAlpha = hasAlpha;
                if (!hasAlpha) {
                    forceOpaqueAlphaBGRA(rgba, (size_t)iw, (size_t)ih, (size_t)iw * 4u);
                }

                // stb_image returns the straight RGBA bytes stored in the
                // embedded PNG. Unlike a CGContext premultiplied decode, this
                // preserves authored RGB when alpha is zero. Wallpaper
                // Engine's original CTexture path also uses stb for FreeImage
                // payloads; Arona EID1048 depends on those hidden blue texels.
                id<MTLTexture> texture = uploadStaticTexture(
                    MTLPixelFormatRGBA8Unorm,
                    (size_t)iw,
                    (size_t)ih,
                    false,
                    rgba,
                    (size_t)iw * 4u);
                if (texture && hasAlpha) {
                    if (auto bb = computeAlphaBoundsBGRA(
                            rgba,
                            (uint32_t)iw,
                            (uint32_t)ih,
                            textureAlphaBoundsThreshold())) {
                        m_alphaBounds[name] = *bb;
                    }
                }
                stbi_image_free(rgba);
                if (!texture) return nil;
                m_texResolution[name] = TexResolution{
                    (float)iw, (float)ih, (float)iw, (float)ih};
                return texture;
            };

            const size_t expectedSize = expectedBytesForFormat(tex->format, w, h);
            const size_t gotBytes = (size_t)best->uncompressedSize;

            // 0-pre) Detect embedded MP4 video masquerading as a pixel
            // format.  Some workshop .tex files (observed in
            // workshop/3410266156 遐蝶 4k60帧_1_batch) declare
            // format=ARGB8888 in the TEXB0003 header but the actual
            // uncompressed payload is an H.264 MP4 file starting with
            // `size ftyp isom`.  Without this detection, the MP4 bytes
            // get interpreted as raw ARGB and render as noise.
            //
            // ISO base media files always start with a box:
            //   4 bytes size (big-endian)
            //   4 bytes type ('ftyp' for the file type box)
            // We look for the ASCII signature "ftyp" at bytes 4..7.
            const bool looksLikeMp4 =
                gotBytes >= 12 &&
                ((const uint8_t*)best->uncompressedData.get())[4] == 'f' &&
                ((const uint8_t*)best->uncompressedData.get())[5] == 't' &&
                ((const uint8_t*)best->uncompressedData.get())[6] == 'y' &&
                ((const uint8_t*)best->uncompressedData.get())[7] == 'p';
            if (looksLikeMp4) {
                // Write the payload to a temp file and use the same
                // first-frame extraction path used for video textures.
                NSData* mp4Data = [NSData dataWithBytes:best->uncompressedData.get()
                                                  length:(NSUInteger)gotBytes];
                NSString* tmpName = [NSString stringWithFormat:@"scene_tex_mp4_%u.mp4",
                                     (unsigned)std::hash<std::string>{}(name)];
                NSString* tmpPath = [NSTemporaryDirectory() stringByAppendingPathComponent:tmpName];
                [mp4Data writeToFile:tmpPath atomically:YES];
                NSURL* videoURL = [NSURL fileURLWithPath:tmpPath];

                AVURLAsset* asset = [AVURLAsset assetWithURL:videoURL];
                AVAssetImageGenerator* gen = [[AVAssetImageGenerator alloc] initWithAsset:asset];
                gen.appliesPreferredTrackTransform = YES;
                CMTime t = CMTimeMakeWithSeconds(0.0, 600);
                NSError* err = nil;
                CGImageRef img = [gen copyCGImageAtTime:t actualTime:nullptr error:&err];
                if (img) {
                    const bool hasAlpha = cgImageHasAlpha(img);
                    const size_t iw = CGImageGetWidth(img);
                    const size_t ih = CGImageGetHeight(img);
                    if (iw > 0 && ih > 0) {
                        const size_t bytesPerRow = iw * 4;
                        NSMutableData* rgba = [NSMutableData dataWithLength:bytesPerRow * ih];
                        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
                        CGBitmapInfo bi = kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaPremultipliedFirst;
                        CGContextRef ctx = CGBitmapContextCreate(rgba.mutableBytes, iw, ih, 8, bytesPerRow, cs, bi);
                        CGColorSpaceRelease(cs);
                        if (ctx) {
                            CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)iw, (CGFloat)ih), img);
                            CGContextRelease(ctx);
                            if (!hasAlpha) {
                                forceOpaqueAlphaBGRA((uint8_t*)rgba.mutableBytes, iw, ih, bytesPerRow);
                            }
                            normalizeAlphaFromPremulBGRA((uint8_t*)rgba.mutableBytes, iw, ih, bytesPerRow, name);

                            MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                                            width:iw
                                                                                                           height:ih
                                                                                                        mipmapped:NO];
                            desc.usage = MTLTextureUsageShaderRead;
                            desc.storageMode = MTLStorageModeShared;
                            id<MTLTexture> mtl = [m_device newTextureWithDescriptor:desc];
                            [mtl replaceRegion:MTLRegionMake2D(0, 0, iw, ih) mipmapLevel:0
                                   withBytes:rgba.bytes bytesPerRow:bytesPerRow];
                            m_texResolution[name] = TexResolution{(float)iw, (float)ih, (float)iw, (float)ih};

                            if (meta.spritesheet.has_value() || meta.clampUVs.has_value() || meta.nonPowerOfTwo.has_value()) {
                                applyTexJsonMeta(meta);
                            }
                            if (!resolved.empty() && resolved.string() != name) {
                                sLog.out("[INFO] TextureLoader resolved ", name, " -> ", resolved.string());
                            }
                            sLog.out("[INFO] .tex embedded mp4 first frame decoded: ", name,
                                     " ", iw, "x", ih,
                                     " bytes=", (uint64_t)gotBytes);
                            if (hasAlpha) {
                                if (auto bb = computeAlphaBoundsBGRA((const uint8_t*)rgba.bytes,
                                                                     (uint32_t)iw,
                                                                     (uint32_t)ih,
                                                                     textureAlphaBoundsThreshold())) {
                                    m_alphaBounds[name] = *bb;
                                }
                            }
                            labelTexture(mtl, name, resolved);
                            storeHasAlpha(name, resolved, hasAlpha);
                            m_cache.emplace(name, mtl);
                            CGImageRelease(img);
                            return mtl;
                        }
                    }
                    CGImageRelease(img);
                }
                if (err) {
                    sLog.error("[ERROR] .tex embedded mp4 decode failed: ", name,
                               " err=", err.localizedDescription.UTF8String);
                }
            }

            // 0) FreeImage-encoded payloads (e.g. PNG/JPEG) stored in .tex containers.
            // Effect-bearing puppet sources must use the same straight decode
            // as the original CTexture path. Arona declares ARGB8888 in TEXI
            // but stores PNG bytes in TEXB, so testing only `format==UNKNOWN`
            // misses precisely the source used by EID1048.
            if (tex->freeImageFormat != WallpaperEngine::Data::Assets::FIF_UNKNOWN &&
                m_authoredStraightAlphaRequests.contains(name) &&
                gotBytes > 0) {
                bool hasAlpha = true;
                id<MTLTexture> decoded = tryDecodeAuthoredStraightViaStb(
                    best->uncompressedData.get(), gotBytes, &hasAlpha);
                if (decoded) {
                    m_authoredStraightAlphaTextures.insert(name);
                    m_texFormats[name] = (int)tex->format;
                    if (meta.spritesheet.has_value() || meta.clampUVs.has_value() ||
                        meta.nonPowerOfTwo.has_value()) {
                        applyTexJsonMeta(meta);
                    }
                    if (!resolved.empty() && resolved.string() != name) {
                        sLog.out("[INFO] TextureLoader resolved ", name, " -> ", resolved.string());
                    }
                    sLog.out("[INFO] .tex FreeImage payload decoded as authored straight RGBA: ",
                             name, " ", (int)decoded.width, "x", (int)decoded.height,
                             " bytes=", (uint64_t)gotBytes);
                    labelTexture(decoded, name, resolved);
                    storeHasAlpha(name, resolved, hasAlpha);
                    m_cache.emplace(name, decoded);
                    return decoded;
                }
            }

            if (tex->format == WallpaperEngine::Data::Assets::TextureFormat_UNKNOWN &&
                tex->freeImageFormat != WallpaperEngine::Data::Assets::FIF_UNKNOWN &&
                gotBytes > 0) {
                bool hasAlpha = true;
                id<MTLTexture> decoded = tryDecodeViaImageIO(best->uncompressedData.get(), gotBytes, &hasAlpha);
                if (decoded) {
                    sLog.out("[INFO] .tex payload decoded via ImageIO (freeimage): ", name,
                             " fif=", (uint32_t)tex->freeImageFormat,
                             " bytes=", (uint64_t)gotBytes);
                    if (meta.spritesheet.has_value() || meta.clampUVs.has_value() || meta.nonPowerOfTwo.has_value()) {
                        applyTexJsonMeta(meta);
                    }
                    if (!resolved.empty() && resolved.string() != name) {
                        sLog.out("[INFO] TextureLoader resolved ", name, " -> ", resolved.string());
                    }
                    labelTexture(decoded, name, resolved);
                    storeHasAlpha(name, resolved, hasAlpha);
                    m_cache.emplace(name, decoded);
                    return decoded;
                }
                static std::unordered_set<std::string> s_freeImageFailLogged;
                if (s_freeImageFailLogged.insert(name).second) {
                    sLog.error("[ERROR] .tex freeimage decode failed: ", name,
                               " fif=", (uint32_t)tex->freeImageFormat,
                               " bytes=", (uint64_t)gotBytes);
                }
            }

            // 0a) Block-compressed upload (no CPU decode).
            //
            // TODO(premul-alpha): compressed DXT5/BC1/BC7 textures are
            // uploaded as-is (straight-alpha).  When SCENE_PREMUL_ALPHA=1
            // the GPU bilinear filter still sees straight-alpha data, so
            // the classic dark-halo artifact at feather edges survives on
            // compressed textures.  Proper fix: decompress on GPU via a
            // one-shot MSL compute kernel and re-upload as premul
            // BGRA8Unorm.  Deferred to Phase 6.2.
            const bool animationAtlasPayloadsValid =
                !stackAnimationAtlases ||
                std::all_of(animationAtlasPlanes.begin(), animationAtlasPlanes.end(),
                            [&](const auto& plane) {
                                const auto* mip = plane.mip;
                                return mip && (size_t)mip->uncompressedSize >=
                                    expectedBytesForFormat(tex->format, mip->width, mip->height);
                            });
            if ((tex->format == WallpaperEngine::Data::Assets::TextureFormat_DXT1 ||
                 tex->format == WallpaperEngine::Data::Assets::TextureFormat_DXT5 ||
                 tex->format == WallpaperEngine::Data::Assets::TextureFormat_BC7) &&
                expectedSize != 0 && gotBytes >= expectedSize &&
                animationAtlasPayloadsValid) {
                MTLPixelFormat pf = MTLPixelFormatInvalid;
                size_t blockSize = 0;
                if (tex->format == WallpaperEngine::Data::Assets::TextureFormat_DXT1) {
                    pf = MTLPixelFormatBC1_RGBA;
                    blockSize = 8;
                } else if (tex->format == WallpaperEngine::Data::Assets::TextureFormat_DXT5) {
                    pf = MTLPixelFormatBC3_RGBA;
                    blockSize = 16;
                } else {
                    pf = MTLPixelFormatBC7_RGBAUnorm;
                    blockSize = 16;
                }

                // The mipmap data has dimensions w×h (the GPU-friendly padded
                // size, e.g. 512×448 for visible 474×442).  The visible
                // content sits at the top-left — any rightward / bottom
                // padding beyond tex->width × tex->height is transparent.
                //
                // When a shader samples with UV [0,1], a texture created at
                // the full padded size maps the padding into the visible UV
                // range, compressing the content and shifting it left/up by
                // (padW−visW)/2.  This is the root cause of the per-element
                // ~15-28 px X drift observed in autosize+cropOffset objects
                // (m头, m主发, etc.) relative to puppets (m眼睛) that have
                // no padding.
                //
                // Fix: create the MTLTexture at the visible content size
                // (block-aligned up to the next 4-pixel boundary), and use
                // the padded row stride so Metal reads the correct blocks
                // from each row while skipping the right-edge padding.
                const size_t visW = (tex->width > 0 && tex->width <= w) ? tex->width : w;
                const size_t visH = (tex->height > 0 && tex->height <= h) ? tex->height : h;
                // BC block alignment: round up to the next multiple of 4.
                const size_t alignedVisW = ((visW + 3) / 4) * 4;
                const size_t alignedVisH = ((visH + 3) / 4) * 4;
                const size_t atlasPlaneCount = stackAnimationAtlases
                    ? animationAtlasPlanes.size()
                    : 1u;
                const size_t combinedVisW = stackAnimationAtlases
                    ? ((animationAtlasWidth + 3u) / 4u) * 4u
                    : alignedVisW;
                const size_t combinedVisH = stackAnimationAtlases
                    ? ((animationAtlasHeight + 3u) / 4u) * 4u
                    : alignedVisH;

                // All Metal GPU families supported by this macOS target expose
                // a 16384-pixel maximum 2-D texture dimension.
                constexpr size_t kMetalMaxTextureDimension2D = 16384u;
                if (combinedVisH > kMetalMaxTextureDimension2D) {
                    sLog.error("[ERROR] TextureLoader multi-image atlas exceeds Metal 2-D limit: ",
                               name, " height=", combinedVisH,
                               " limit=", (uint64_t)kMetalMaxTextureDimension2D);
                    m_missingTextures.insert(name);
                    m_cache.emplace(name, blackTexture());
                    return blackTexture();
                }

                // Static block-compressed TEX assets already contain the mip
                // chain authored by Wallpaper Engine. Keep it when the GPU
                // texture has the same base extent. Previously we uploaded
                // only the largest level, even though captures bind all nine
                // levels for Saturn's ring/debris textures; minification then
                // sampled level 0 and turned distant geometry into sparkling
                // white noise. Cropped/stacked atlases retain the conservative
                // level-0 path because their repacked dimensions no longer
                // match the source mip hierarchy.
                std::vector<const WallpaperEngine::Data::Assets::Mipmap*> authoredMipChain;
                const bool powerOfTwoBase =
                    w > 0 && h > 0 &&
                    (w & (w - 1u)) == 0u &&
                    (h & (h - 1u)) == 0u;
                const bool authoredMipsEnabled = []() {
                    const char* raw = ::getenv("SCENE_TEX_AUTHORED_MIPS");
                    return !raw || !(raw[0] == '0' && raw[1] == '\0');
                }();
                const bool authoredMipChainRequested =
                    m_authoredMipChainRequests.find(name) != m_authoredMipChainRequests.end();
                if (authoredMipsEnabled && authoredMipChainRequested &&
                    !stackAnimationAtlases && powerOfTwoBase &&
                    combinedVisW == w && combinedVisH == h) {
                    authoredMipChain.reserve(mipmaps.size());
                    for (const auto& mip : mipmaps) {
                        if (mip && mip->uncompressedData) authoredMipChain.push_back(mip.get());
                    }
                    std::sort(authoredMipChain.begin(), authoredMipChain.end(),
                              [](const auto* lhs, const auto* rhs) {
                                  const uint64_t lhsArea =
                                      (uint64_t)lhs->width * (uint64_t)lhs->height;
                                  const uint64_t rhsArea =
                                      (uint64_t)rhs->width * (uint64_t)rhs->height;
                                  return lhsArea > rhsArea;
                              });
                    bool validChain = !authoredMipChain.empty();
                    for (size_t level = 0; validChain && level < authoredMipChain.size(); ++level) {
                        const auto* mip = authoredMipChain[level];
                        const size_t expectedWidth = std::max<size_t>(1u, w >> level);
                        const size_t expectedHeight = std::max<size_t>(1u, h >> level);
                        const size_t expectedBytes =
                            expectedBytesForFormat(tex->format, mip->width, mip->height);
                        validChain = mip->width == expectedWidth &&
                                     mip->height == expectedHeight &&
                                     expectedBytes > 0 &&
                                     (size_t)mip->uncompressedSize >= expectedBytes;
                    }
                    if (!validChain) authoredMipChain.clear();
                }
                const bool preserveAuthoredMipChain = authoredMipChain.size() > 1;
                if (authoredMipChain.empty()) authoredMipChain.push_back(best);

                MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf
                                                                                                width:combinedVisW
                                                                                               height:combinedVisH
                                                                                            mipmapped:authoredMipChain.size() > 1];
                desc.mipmapLevelCount = authoredMipChain.size();
                desc.usage = MTLTextureUsageShaderRead;
                desc.storageMode = MTLStorageModeShared;
                id<MTLTexture> mtl = [m_device newTextureWithDescriptor:desc];
                if (stackAnimationAtlases) {
                    for (const auto& plane : animationAtlasPlanes) {
                        const auto* mip = plane.mip;
                        const size_t planeBlocksWide = (mip->width + 3u) / 4u;
                        const size_t planeBytesPerRow = planeBlocksWide * blockSize;
                        [mtl replaceRegion:MTLRegionMake2D(
                                               0, plane.rowOffsetPixels,
                                               mip->width, mip->height)
                              mipmapLevel:0
                                withBytes:mip->uncompressedData.get()
                              bytesPerRow:planeBytesPerRow];
                    }
                } else if (preserveAuthoredMipChain) {
                    for (size_t level = 0; level < authoredMipChain.size(); ++level) {
                        const auto* mip = authoredMipChain[level];
                        const size_t mipBlocksWide = (mip->width + 3u) / 4u;
                        [mtl replaceRegion:MTLRegionMake2D(0, 0, mip->width, mip->height)
                              mipmapLevel:level
                                withBytes:mip->uncompressedData.get()
                              bytesPerRow:mipBlocksWide * blockSize];
                    }
                } else {
                    const size_t sourceBlocksWide = (w + 3u) / 4u;
                    [mtl replaceRegion:MTLRegionMake2D(0, 0, alignedVisW, alignedVisH)
                          mipmapLevel:0
                            withBytes:best->uncompressedData.get()
                          bytesPerRow:sourceBlocksWide * blockSize];
                }

                // Premul-alpha resolve for compressed textures.  Raw BC3/BC1/BC7
                // samples as straight-alpha (artist-painted RGB in transparent
                // regions) and produces dark-halo artifacts at feather edges
                // when bilinear-filtered in a premul pipeline.  We decompress +
                // premul in one GPU pass and use the resulting uncompressed
                // BGRA8Unorm texture from here on.  Costs ~4× VRAM per texture.
                const bool preserveAuthoredStraightAlpha =
                    m_authoredStraightAlphaRequests.contains(name);
                if (WE::premulAlphaEnabled() &&
                    !::getenv("SCENE_PREMUL_SKIP_COMPRESSED") &&
                    !isDataTextureName(name) &&
                    !compressedSpritesheetStaysStraight &&
                    !preserveAuthoredStraightAlpha) {
                    id<MTLTexture> resolved = premulResolveCompressed(mtl);
                    if (resolved && resolved != mtl) {
                        mtl = resolved;
                    }
                }
                if (preserveAuthoredStraightAlpha) {
                    m_authoredStraightAlphaTextures.insert(name);
                }

                // Store resolution metadata: the GPU texture is alignedVis×,
                // and real content is vis× (the scene.json / TEXI sizes).
                m_texResolution[name] = TexResolution{
                    (float)combinedVisW, (float)combinedVisH,
                    (float)(stackAnimationAtlases ? animationAtlasWidth : visW),
                    (float)(stackAnimationAtlases ? animationAtlasHeight : visH)};
                m_texFormats[name] = (int)tex->format;
                if (tex->format == WallpaperEngine::Data::Assets::TextureFormat_DXT5) {
                    if (auto bb = computeAlphaBoundsDXT5((const uint8_t*)best->uncompressedData.get(),
                                                         (uint32_t)w,
                                                         (uint32_t)h,
                                                         (uint32_t)alignedVisW,
                                                         (uint32_t)alignedVisH,
                                                         textureAlphaBoundsThreshold())) {
                        m_alphaBounds[name] = *bb;
                    }
                }
                {
                    static const bool kTexDimLog = []() {
                        const char* s = ::getenv("SCENE_TEX_DIM_LOG");
                        return s && s[0] == '1' && s[1] == '\0';
                    }();
                    if (kTexDimLog) {
                        sLog.out("[TexDim] ", name, " [BC path] padded=", (int)w, "x", (int)h,
                                 " vis=", (int)visW, "x", (int)visH,
                                 " alignedVis=", (int)combinedVisW, "x", (int)combinedVisH,
                                 " atlasPlanes=", atlasPlaneCount,
                                 " authoredMips=", authoredMipChain.size(),
                                 " finalMips=", mtl.mipmapLevelCount,
                                 " format=", (int)tex->format);
                    }
                }

                if (meta.spritesheet.has_value() || meta.clampUVs.has_value() || meta.nonPowerOfTwo.has_value()) {
                    applyTexJsonMeta(meta);
                }
                if (compressedSpritesheetStaysStraight) {
                    if (auto it = m_spritesheets.find(name); it != m_spritesheets.end()) {
                        it->second.requiresStraightAlphaBlend = true;
                    }
                }

                if (!resolved.empty() && resolved.string() != name) {
                    sLog.out("[INFO] TextureLoader resolved ", name, " -> ", resolved.string());
                }
                labelTexture(mtl, name, resolved);
                storeHasAlpha(name, resolved, texFormatHasAlpha(tex->format, tex->flags));
                m_cache.emplace(name, mtl);
                return mtl;
            }

            // 0b) Embedded image stream fallback.
            if (expectedSize != 0 && gotBytes < expectedSize) {
                bool hasAlpha = true;
                id<MTLTexture> decoded = tryDecodeViaImageIO(best->uncompressedData.get(), gotBytes, &hasAlpha);
                if (decoded) {
                    sLog.out("[WARN] .tex mipmap payload decoded via ImageIO (not raw pixels): ", name,
                             " fmt=", (uint32_t)tex->format,
                             " mip=", (uint64_t)w, "x", (uint64_t)h,
                             " bytes=", (uint64_t)gotBytes);
                    m_texFormats[name] = (int)tex->format;
                    if (!resolved.empty() && resolved.string() != name) {
                        sLog.out("[INFO] TextureLoader resolved ", name, " -> ", resolved.string());
                    }
                    if (auto meta = tryLoadTexJsonMeta(resolved, assets, (size_t)decoded.width, (size_t)decoded.height); meta.spritesheet.has_value() || meta.clampUVs.has_value() || meta.nonPowerOfTwo.has_value()) {
                        if (meta.spritesheet.has_value()) m_spritesheets[name] = *meta.spritesheet;
                        if (meta.clampUVs.has_value()) m_texClamp[name] = *meta.clampUVs;
                        if (meta.nonPowerOfTwo.has_value()) m_texNonPowerOfTwo[name] = *meta.nonPowerOfTwo;
                    }
                    labelTexture(decoded, name, resolved);
                    storeHasAlpha(name, resolved, hasAlpha);
                    m_cache.emplace(name, decoded);
                    return decoded;
                }

                sLog.error("[ERROR] TextureLoader .tex mipmap data too small: ", name,
                           " fmt=", (uint32_t)tex->format,
                           " size=", (uint64_t)w, "x", (uint64_t)h,
                           " expectedBytes=", (uint64_t)expectedSize,
                           " gotBytes=", (uint64_t)gotBytes);
                m_cache.emplace(name, blackTexture());
                return blackTexture();
            }

            const uint8_t* src = (const uint8_t*)best->uncompressedData.get();
            auto effectiveFormat = tex->format;
            if (tex->format == WallpaperEngine::Data::Assets::TextureFormat_RGB888 && gotBytes == w * h * 4) {
                effectiveFormat = WallpaperEngine::Data::Assets::TextureFormat_ARGB8888;
            }

            static const bool kNativeR8RG8 = []() {
                const char* s = ::getenv("SCENE_NATIVE_R8_RG8");
                return !s || !(s[0] == '0' && s[1] == '\0');
            }();
            static const bool kNativeR8 = []() {
                const char* s = ::getenv("SCENE_NATIVE_R8");
                return !s || !(s[0] == '0' && s[1] == '\0');
            }();
            static const bool kNativeRG8 = []() {
                const char* s = ::getenv("SCENE_NATIVE_RG8");
                return !s || !(s[0] == '0' && s[1] == '\0');
            }();
            const bool nativeNarrow = kNativeR8RG8 &&
                ((effectiveFormat == WallpaperEngine::Data::Assets::TextureFormat_R8 && kNativeR8) ||
                 (effectiveFormat == WallpaperEngine::Data::Assets::TextureFormat_RG88 && kNativeRG8));

            std::vector<uint8_t> bgra;
            if (!nativeNarrow) bgra.resize(w * h * 4);
            std::vector<uint8_t> adjustedRG;
            const uint8_t* uploadBytes = nullptr;
            size_t uploadBytesPerRow = 0;
            uint32_t nativeChannels = 0;
            uint32_t nativeAlphaChannel = 0;
            MTLPixelFormat uploadPixelFormat = MTLPixelFormatBGRA8Unorm;

            // one-time sanity log per texture key
            static std::unordered_set<std::string> s_texLogged;
            if (s_texLogged.insert(name).second) {
                uint32_t b0 = 0;
                for (size_t i = 0; i < std::min<size_t>(4, gotBytes); ++i) {
                    b0 |= (uint32_t)src[i] << (8 * i);
                }
                sLog.out("[INFO] .tex decode ", name,
                         " fmt=", (uint32_t)tex->format,
                         " size=", (uint64_t)w, "x", (uint64_t)h,
                         " first4=0x", std::hex, b0, std::dec);
            }
            switch (effectiveFormat) {
                case WallpaperEngine::Data::Assets::TextureFormat_ARGB8888: {
                    // Despite the enum name, exported assets commonly label this as "rgba8888" (see *.tex-json)
                    // and Linux uploads the raw payload as GL_RGBA. Treat this as RGBA8888.
                    bool alphaFirst = false;
                    if (meta.format.has_value()) {
                        std::string fmt = *meta.format;
                        std::transform(fmt.begin(), fmt.end(), fmt.begin(), [](unsigned char c) {
                            return (char)std::tolower(c);
                        });
                        if (fmt == "argb8888") {
                            alphaFirst = true;
                        } else if (fmt == "rgba8888") {
                            alphaFirst = false;
                        }
                    }
                    if (!meta.format.has_value() && meta.bleedTransparentColors.value_or(false)) {
                        const size_t total = w * h;
                        const size_t step = std::max<size_t>(1, total / 1024);
                        size_t count = 0;
                        size_t a0Var = 0;
                        size_t a3Var = 0;
                        for (size_t i = 0; i < total; i += step) {
                            const uint8_t a0 = src[i * 4 + 0];
                            const uint8_t a3 = src[i * 4 + 3];
                            if (a0 > 8 && a0 < 247) a0Var++;
                            if (a3 > 8 && a3 < 247) a3Var++;
                            count++;
                        }
                        if (count > 0) {
                            const size_t a3Loose = std::max<size_t>(1, count / 100);
                            const size_t a0Strong = std::max<size_t>(1, count / 20);
                            if (a3Var <= a3Loose && a0Var >= a0Strong) {
                                alphaFirst = true;
                            }
                        }
                    }
                    for (size_t i = 0; i < w * h; i++) {
                        const uint8_t r = alphaFirst ? src[i * 4 + 1] : src[i * 4 + 0];
                        const uint8_t g = alphaFirst ? src[i * 4 + 2] : src[i * 4 + 1];
                        const uint8_t b = alphaFirst ? src[i * 4 + 3] : src[i * 4 + 2];
                        const uint8_t a = alphaFirst ? src[i * 4 + 0] : src[i * 4 + 3];
                        bgra[i * 4 + 0] = b;
                        bgra[i * 4 + 1] = g;
                        bgra[i * 4 + 2] = r;
                        bgra[i * 4 + 3] = a;
                    }
                    break;
                }
                case WallpaperEngine::Data::Assets::TextureFormat_RGB888: {
                    for (size_t i = 0; i < w * h; i++) {
                        const uint8_t r = src[i * 3 + 0];
                        const uint8_t g = src[i * 3 + 1];
                        const uint8_t b = src[i * 3 + 2];
                        bgra[i * 4 + 0] = b;
                        bgra[i * 4 + 1] = g;
                        bgra[i * 4 + 2] = r;
                        bgra[i * 4 + 3] = 255;
                    }
                    break;
                }
                case WallpaperEngine::Data::Assets::TextureFormat_RG88: {
                    // RG88 particle assets pack (luminance, alpha) into (R, G).
                    // The shader's ConvertTexture0Format() reads `.rrrg`, so
                    // the G channel must carry the alpha mask.  Some legacy
                    // particle textures (long_island fog) authored the
                    // channels swapped (alpha in R, opaque-1 in G); detect
                    // that by mean and reverse the assignment.  beam_1 etc.
                    // use the standard (R=luminance=255, G=alpha gradient)
                    // layout where meanR > meanG and the swap MUST NOT
                    // trigger — otherwise the alpha mask is replaced by a
                    // constant 1.0 and the ribbon renders fully opaque
                    // without the soft fade WE relies on.
                    bool alphaFromR = false;
                    const bool legacyHeuristic =
                        name.find("particle/fog/") != std::string::npos ||
                        name.find("particle/light/light_shafts") != std::string::npos;
                    if (legacyHeuristic) {
                        const size_t total = w * h;
                        const size_t step = std::max<size_t>(1, total / 1024);
                        double sumR = 0.0;
                        double sumG = 0.0;
                        size_t count = 0;
                        for (size_t i = 0; i < total; i += step) {
                            sumR += src[i * 2 + 0];
                            sumG += src[i * 2 + 1];
                            count++;
                        }
                        if (count > 0) {
                            const double meanR = sumR / (double)count;
                            const double meanG = sumG / (double)count;
                            if (meanR < meanG * 0.75) alphaFromR = true;
                        }
                    }
                    if (nativeNarrow) {
                        uploadPixelFormat = MTLPixelFormatRG8Unorm;
                        uploadBytesPerRow = w * 2;
                        nativeChannels = 2;
                        nativeAlphaChannel = 1;
                        if (alphaFromR) {
                            adjustedRG.resize(w * h * 2);
                            for (size_t i = 0; i < w * h; ++i) {
                                const uint8_t r = src[i * 2];
                                adjustedRG[i * 2] = r;
                                adjustedRG[i * 2 + 1] = r;
                            }
                            uploadBytes = adjustedRG.data();
                        } else {
                            uploadBytes = src;
                        }
                    } else {
                        for (size_t i = 0; i < w * h; i++) {
                            const uint8_t r = src[i * 2 + 0];
                            const uint8_t g = src[i * 2 + 1];
                            const uint8_t gOut = alphaFromR ? r : g;
                            // ConvertTexture0Format uses .rrrg, so make sure
                            // .g carries alpha when needed.
                            bgra[i * 4 + 0] = r;
                            bgra[i * 4 + 1] = gOut;
                            bgra[i * 4 + 2] = r;
                            bgra[i * 4 + 3] = 255;
                        }
                    }
                    break;
                }
                case WallpaperEngine::Data::Assets::TextureFormat_R8: {
                    if (nativeNarrow) {
                        uploadPixelFormat = MTLPixelFormatR8Unorm;
                        uploadBytes = src;
                        uploadBytesPerRow = w;
                        nativeChannels = 1;
                        nativeAlphaChannel = 0;
                    } else {
                        for (size_t i = 0; i < w * h; i++) {
                            const uint8_t r = src[i];
                            bgra[i * 4 + 0] = r;
                            bgra[i * 4 + 1] = r;
                            bgra[i * 4 + 2] = r;
                            bgra[i * 4 + 3] = 255;
                        }
                    }
                    break;
                }
                default: {
                    sLog.error("[ERROR] TextureLoader unsupported .tex format: ", (uint32_t)tex->format, " name=", name);
                    m_cache.emplace(name, blackTexture());
                    return blackTexture();
                }
            }

            if (!nativeNarrow) {
                if (meta.bleedTransparentColors.value_or(false)) {
                    bleedTransparentColorsBGRA(bgra.data(), w, h, w * 4);
                }

                // Raw-decoded RGBA data is straight-alpha.  R8/RG8 carry
                // scalar channels, not premultiplied color, and bypass this.
                normalizeAlphaFromStraightBGRA(bgra.data(), w, h, w * 4, name);
                uploadBytes = bgra.data();
                uploadBytesPerRow = w * 4;
            }

            // Record original .tex container format for raw-decoded textures.
            // (For ImageIO-decoded fallbacks, we intentionally leave it unknown.)
            m_texFormats[name] = (int)tex->format;

            // Particle brush textures get a mip chain so GPU sampler can
            // pick a downsampled level when the ribbon's cross-quad U
            // direction minifies the 350-px-wide brush onto a ~30-px
            // ribbon (11x downsample).  Without mipmaps, even Linear
            // minFilter only averages 2x2 texels per fragment — for an
            // 11x ratio that misses ~80% of the texels and produces
            // U-direction noise that prints as the inter-particle gaps.
            // Scoped to "particle/" prefix so non-particle textures
            // (chill_ocean water/sky etc.) keep their original level-0
            // upload — preserves the chill_ocean md5 invariant.
            const bool wantMips = (name.rfind("particle/", 0) == 0)
                && (tex->format == WallpaperEngine::Data::Assets::TextureFormat_ARGB8888
                    || tex->format == WallpaperEngine::Data::Assets::TextureFormat_RGB888
                    || tex->format == WallpaperEngine::Data::Assets::TextureFormat_RG88
                    || tex->format == WallpaperEngine::Data::Assets::TextureFormat_R8)
                && std::min<size_t>(w, h) >= 2;
            id<MTLTexture> mtl = uploadStaticTexture(uploadPixelFormat,
                                                     w,
                                                     h,
                                                     wantMips,
                                                     uploadBytes,
                                                     uploadBytesPerRow);
            if (!mtl) {
                sLog.error("[ERROR] TextureLoader static upload failed: ", name);
                m_cache.emplace(name, blackTexture());
                return blackTexture();
            }

            const float texW = (tex->textureWidth > 0) ? (float)tex->textureWidth : (float)w;
            const float texH = (tex->textureHeight > 0) ? (float)tex->textureHeight : (float)h;
            const float realW = (tex->width > 0) ? (float)tex->width : (float)w;
            const float realH = (tex->height > 0) ? (float)tex->height : (float)h;
            m_texResolution[name] = TexResolution{texW, texH, realW, realH};
            {
                static const bool kTexDimLog = []() {
                    const char* s = ::getenv("SCENE_TEX_DIM_LOG");
                    return s && s[0] == '1' && s[1] == '\0';
                }();
                if (kTexDimLog) {
                    sLog.out("[TexDim] ", name, " padded=", (int)texW, "x", (int)texH,
                             " real=", (int)realW, "x", (int)realH,
                             " decoded=", (int)w, "x", (int)h);
                }
            }

            if (meta.spritesheet.has_value() || meta.clampUVs.has_value() || meta.nonPowerOfTwo.has_value()) {
                applyTexJsonMeta(meta);
            }

            if (name.rfind("masks/", 0) == 0) {
                uint8_t thr = 1;
                if (const char* s = ::getenv("SCENE_MASK_BOUNDS_THRESHOLD")) {
                    const int t = std::atoi(s);
                    if (t >= 0 && t <= 255) thr = (uint8_t)t;
                }
                const auto bb = nativeNarrow
                    ? computeMaskBoundsNarrow(uploadBytes,
                                              (uint32_t)w,
                                              (uint32_t)h,
                                              nativeChannels,
                                              thr,
                                              sceneInvertMaskDefaultOn())
                    : computeMaskBoundsBGRA((const uint8_t*)bgra.data(),
                                            (uint32_t)w,
                                            (uint32_t)h,
                                            thr,
                                            sceneInvertMaskDefaultOn());
                if (bb) {
                    m_maskBounds[name] = sceneFlipMaskYDefaultOn() ? flipMaskBoundsY(*bb) : *bb;
                }
            }
            if (texFormatHasAlpha(tex->format, tex->flags)) {
                const auto bb = nativeNarrow
                    ? computeChannelBoundsNarrow(uploadBytes,
                                                 (uint32_t)w,
                                                 (uint32_t)h,
                                                 nativeChannels,
                                                 nativeAlphaChannel,
                                                 textureAlphaBoundsThreshold())
                    : computeAlphaBoundsBGRA((const uint8_t*)bgra.data(),
                                             (uint32_t)w,
                                             (uint32_t)h,
                                             textureAlphaBoundsThreshold());
                if (bb) {
                    m_alphaBounds[name] = *bb;
                }
            }

            if (!resolved.empty() && resolved.string() != name) {
                sLog.out("[INFO] TextureLoader resolved ", name, " -> ", resolved.string());
            }
            labelTexture(mtl, name, resolved);
            storeHasAlpha(name, resolved, texFormatHasAlpha(tex->format, tex->flags));
            m_cache.emplace(name, mtl);
            return mtl;
        } catch (...) {
            sLog.error("[ERROR] TextureLoader .tex parse failed: ", name);
            m_cache.emplace(name, blackTexture());
            return blackTexture();
        }
    }

    // 1) If this is a video texture, extract the first frame via AVFoundation.
    if (resolved.has_extension() && resolved.extension() == ".mp4") {
        NSURL* videoURL = nil;
        std::string phys;
        try {
            phys = assets.physicalPath(resolved);
        } catch (...) {
        }
        if (!phys.empty() && std::filesystem::exists(phys)) {
            videoURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:phys.c_str()]];
        } else {
            // Fallback: write temp file from VFS bytes.
            NSString* tmpName = [NSString stringWithFormat:@"scene_video_%u.mp4", (unsigned)std::hash<std::string>{}(name)];
            NSString* tmpPath = [NSTemporaryDirectory() stringByAppendingPathComponent:tmpName];
            [data writeToFile:tmpPath atomically:YES];
            videoURL = [NSURL fileURLWithPath:tmpPath];
        }

        if (videoURL) {
            AVURLAsset* asset = [AVURLAsset assetWithURL:videoURL];
            AVAssetImageGenerator* gen = [[AVAssetImageGenerator alloc] initWithAsset:asset];
            gen.appliesPreferredTrackTransform = YES;
            CMTime t = CMTimeMakeWithSeconds(0.0, 600);
            NSError* err = nil;
            CGImageRef img = [gen copyCGImageAtTime:t actualTime:nullptr error:&err];
            if (img) {
                const bool hasAlpha = cgImageHasAlpha(img);
                const size_t w = CGImageGetWidth(img);
                const size_t h = CGImageGetHeight(img);
                if (w > 0 && h > 0) {
                    const size_t bytesPerRow = w * 4;
                    NSMutableData* rgba = [NSMutableData dataWithLength:bytesPerRow * h];

                    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
                    CGBitmapInfo info = kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaPremultipliedFirst;
                    CGContextRef ctx = CGBitmapContextCreate(rgba.mutableBytes, w, h, 8, bytesPerRow, cs, info);
                    CGColorSpaceRelease(cs);
                    if (ctx) {
                        CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), img);
                        CGContextRelease(ctx);
                        if (!hasAlpha) {
                            forceOpaqueAlphaBGRA((uint8_t*)rgba.mutableBytes, w, h, bytesPerRow);
                        }
                        normalizeAlphaFromPremulBGRA((uint8_t*)rgba.mutableBytes, w, h, bytesPerRow, name);

                        MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                                        width:w
                                                                                                       height:h
                                                                                                    mipmapped:NO];
                        desc.usage = MTLTextureUsageShaderRead;
                        desc.storageMode = MTLStorageModeShared;

                        id<MTLTexture> tex = [m_device newTextureWithDescriptor:desc];
                        [tex replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:rgba.bytes bytesPerRow:bytesPerRow];

                        m_texResolution[name] = TexResolution{(float)w, (float)h, (float)w, (float)h};

                        if (auto meta = tryLoadAltTexJsonMeta(resolved, w, h); meta.spritesheet.has_value() || meta.clampUVs.has_value() || meta.nonPowerOfTwo.has_value()) {
                            if (meta.spritesheet.has_value()) m_spritesheets[name] = *meta.spritesheet;
                            if (meta.clampUVs.has_value()) m_texClamp[name] = *meta.clampUVs;
                            if (meta.nonPowerOfTwo.has_value()) m_texNonPowerOfTwo[name] = *meta.nonPowerOfTwo;
                        }

                        if (!resolved.empty() && resolved.string() != name) {
                            sLog.out("[INFO] TextureLoader resolved ", name, " -> ", resolved.string());
                        }
                        labelTexture(tex, name, resolved);
                        storeHasAlpha(name, resolved, hasAlpha);
                        m_missingTextures.erase(name);
                        m_cache.emplace(name, tex);
                        CGImageRelease(img);
                        return tex;
                    }
                }
                CGImageRelease(img);
            }
        }
    }

    CGImageSourceRef src = CGImageSourceCreateWithData((__bridge CFDataRef)data, nullptr);
    if (!src) {
        sLog.error("[ERROR] TextureLoader ImageIO decode failed: ", name);
        m_missingTextures.insert(name);
        m_cache.emplace(name, blackTexture());
        return blackTexture();
    }
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) {
        sLog.error("[ERROR] TextureLoader ImageIO image create failed: ", name);
        m_missingTextures.insert(name);
        m_cache.emplace(name, blackTexture());
        return blackTexture();
    }

    const bool hasAlpha = cgImageHasAlpha(img);
    const size_t w = CGImageGetWidth(img);
    const size_t h = CGImageGetHeight(img);
    if (w == 0 || h == 0) {
        CGImageRelease(img);
        m_missingTextures.insert(name);
        m_cache.emplace(name, blackTexture());
        return blackTexture();
    }

    const size_t bytesPerRow = w * 4;
    NSMutableData* rgba = [NSMutableData dataWithLength:bytesPerRow * h];

    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    // Use premultiplied alpha for broad CGContext support, then un-premultiply to match Linux.
    CGBitmapInfo info = kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaPremultipliedFirst; // BGRA8
    CGContextRef ctx = CGBitmapContextCreate(rgba.mutableBytes, w, h, 8, bytesPerRow, cs, info);
    CGColorSpaceRelease(cs);
    if (!ctx) {
        CGImageRelease(img);
        m_missingTextures.insert(name);
        m_cache.emplace(name, blackTexture());
        return blackTexture();
    }

    CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), img);
    CGContextRelease(ctx);
    CGImageRelease(img);

    if (!hasAlpha) {
        forceOpaqueAlphaBGRA((uint8_t*)rgba.mutableBytes, w, h, bytesPerRow);
    }
    normalizeAlphaFromPremulBGRA((uint8_t*)rgba.mutableBytes, w, h, bytesPerRow, name);
    if (hasAlpha) {
        if (auto bb = computeAlphaBoundsBGRA((const uint8_t*)rgba.bytes,
                                             (uint32_t)w,
                                             (uint32_t)h,
                                             textureAlphaBoundsThreshold())) {
            m_alphaBounds[name] = *bb;
        }
    }

    if (name.rfind("masks/", 0) == 0) {
        uint8_t thr = 1;
        if (const char* s = ::getenv("SCENE_MASK_BOUNDS_THRESHOLD")) {
            const int t = std::atoi(s);
            if (t >= 0 && t <= 255) thr = (uint8_t)t;
        }
        if (auto bb = computeMaskBoundsBGRA((const uint8_t*)rgba.bytes, (uint32_t)w, (uint32_t)h, thr, sceneInvertMaskDefaultOn())) {
            m_maskBounds[name] = sceneFlipMaskYDefaultOn() ? flipMaskBoundsY(*bb) : *bb;
        }
    }

    id<MTLTexture> tex = uploadStaticTexture(MTLPixelFormatBGRA8Unorm,
                                             w,
                                             h,
                                             false,
                                             rgba.bytes,
                                             bytesPerRow);
    if (!tex) {
        m_missingTextures.insert(name);
        m_cache.emplace(name, blackTexture());
        return blackTexture();
    }

    m_texResolution[name] = TexResolution{(float)w, (float)h, (float)w, (float)h};

    if (!resolved.empty() && resolved.string() != name) {
        sLog.out("[INFO] TextureLoader resolved ", name, " -> ", resolved.string());
    }
    labelTexture(tex, name, resolved);
    storeHasAlpha(name, resolved, hasAlpha);
    m_missingTextures.erase(name);
    m_cache.emplace(name, tex);
    return tex;
}

// Try to extract an MP4 payload embedded inside a .tex container.
// Some workshop scenes (e.g. workshop/3410266156 遐蝶 4k60帧_1_batch)
// declare the .tex format as ARGB8888 in the TEXB0003 header but store
// an actual H.264 MP4 file in the mipmap payload.  The payload starts
// with the ISO base media signature: big-endian size + "ftyp" + brand.
//
// Returns the number of bytes in `outBytes` if extraction succeeds,
// otherwise returns 0 and leaves outBytes empty.
static size_t extractEmbeddedMp4FromTex(const std::string& texBytes,
                                         std::vector<char>& outBytes) {
    outBytes.clear();
    if (texBytes.size() < 32) return 0;
    // First 9 bytes should be a TEXV magic string for a valid .tex.
    if (texBytes.compare(0, 4, "TEXV") != 0) return 0;
    try {
        auto ss = std::make_shared<std::istringstream>(texBytes, std::ios::binary);
        WallpaperEngine::Data::Utils::BinaryReader br(ss);
        const bool selectiveMipParse = selectiveTexMipParseEnabled();
        WallpaperEngine::Data::Parsers::TextureParseOptions parseOptions;
        parseOptions.mipmapRetention = selectiveMipParse
            ? WallpaperEngine::Data::Parsers::TextureMipmapRetention::LargestPerImage
            : WallpaperEngine::Data::Parsers::TextureMipmapRetention::All;
        parseOptions.retainCompressedData = !selectiveMipParse;
        auto tex = WallpaperEngine::Data::Parsers::TextureParser::parse(
            br, parseOptions);
        if (!tex || tex->images.empty()) return 0;
        const auto& mipmaps = tex->images.begin()->second;
        if (mipmaps.empty()) return 0;
        // Use the largest mipmap (same choice loadTexture makes).
        const WallpaperEngine::Data::Assets::Mipmap* best = nullptr;
        uint64_t bestArea = 0;
        for (const auto& m : mipmaps) {
            const uint64_t area = (uint64_t)m->width * (uint64_t)m->height;
            if (area > bestArea) {
                bestArea = area;
                best = m.get();
            }
        }
        if (!best || !best->uncompressedData || best->uncompressedSize < 12) return 0;
        const uint8_t* d = (const uint8_t*)best->uncompressedData.get();
        // ISO base media: bytes 4..7 = "ftyp"
        if (d[4] != 'f' || d[5] != 't' || d[6] != 'y' || d[7] != 'p') return 0;
        outBytes.assign(d, d + best->uncompressedSize);
        return outBytes.size();
    } catch (...) {
        return 0;
    }
}

static bool resolveVideoURL(const std::string& name,
                            WallpaperEngine::Assets::AssetLocator& assets,
                            std::filesystem::path& resolved,
                            std::string& tempPath,
                            NSURL** outURL) {
    if (name.empty()) return false;

    std::vector<std::filesystem::path> candidates;
    const std::filesystem::path p(name);
    if (p.is_absolute()) {
        return resolveAbsoluteVideoURL(p, resolved, tempPath, outURL);
    }

    const bool hasExt = WallpaperEngine::isVideoTexturePath(p);

    if (hasExt) {
        candidates.emplace_back(p);
    } else {
        candidates.emplace_back(name + std::string(".mp4"));
    }

    const bool alreadyMaterials = (p.begin() != p.end() && *p.begin() == "materials");
    if (!alreadyMaterials) {
        for (const auto& c : std::vector<std::filesystem::path>{p, std::filesystem::path(name + std::string(".mp4"))}) {
            if (c.empty()) continue;
            candidates.emplace_back(std::filesystem::path("materials") / c);
        }
    }

    for (const auto& cand : candidates) {
        try {
            const auto phys = assets.physicalPath(cand);
            if (!phys.empty() && std::filesystem::exists(phys)) {
                resolved = cand;
                if (outURL) {
                    *outURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:phys.string().c_str()]];
                }
                return outURL && *outURL;
            }
        } catch (...) {
        }

        // Try VFS bytes and write temp file.
        try {
            const std::string bytes = assets.readString(cand);
            if (!bytes.empty()) {
                NSString* tmpName = [NSString stringWithFormat:@"scene_video_%u.mp4", (unsigned)std::hash<std::string>{}(cand.string())];
                NSString* tmpPath = [NSTemporaryDirectory() stringByAppendingPathComponent:tmpName];
                NSData* data = [NSData dataWithBytes:bytes.data() length:bytes.size()];
                [data writeToFile:tmpPath atomically:YES];
                resolved = cand;
                tempPath = std::string([tmpPath UTF8String]);
                if (outURL) {
                    *outURL = [NSURL fileURLWithPath:tmpPath];
                }
                return outURL && *outURL;
            }
        } catch (...) {
        }
    }

    // Last resort: try the `.tex` file corresponding to `name`. If its
    // uncompressed payload is an embedded MP4 (not a pixel format),
    // extract those bytes to a temp file and use them as the video URL.
    // This handles workshop scenes that stash full-length video into
    // .tex containers with format=ARGB8888 / fif=UNKNOWN headers.
    {
        std::vector<std::filesystem::path> texCandidates;
        if (!hasExt) {
            // Only try .tex when the name doesn't already look like a video.
            const std::filesystem::path texExt(name + std::string(".tex"));
            texCandidates.push_back(texExt);
            if (!alreadyMaterials) {
                texCandidates.push_back(std::filesystem::path("materials") / texExt);
            }
        }
        for (const auto& cand : texCandidates) {
            std::string texBytes;
            try {
                texBytes = assets.readString(cand);
            } catch (...) {
                continue;
            }
            if (texBytes.empty()) continue;
            std::vector<char> mp4Bytes;
            if (extractEmbeddedMp4FromTex(texBytes, mp4Bytes) == 0) continue;

            NSString* tmpName = [NSString stringWithFormat:@"scene_tex_mp4_%u.mp4",
                                 (unsigned)std::hash<std::string>{}(cand.string())];
            NSString* tmpPath = [NSTemporaryDirectory() stringByAppendingPathComponent:tmpName];
            NSData* data = [NSData dataWithBytes:mp4Bytes.data() length:mp4Bytes.size()];
            if (![data writeToFile:tmpPath atomically:YES]) continue;
            resolved = cand;
            tempPath = std::string([tmpPath UTF8String]);
            if (outURL) {
                *outURL = [NSURL fileURLWithPath:tmpPath];
            }
            sLog.out("[INFO] .tex embedded mp4 extracted for video playback: ", name,
                     " bytes=", (uint64_t)mp4Bytes.size());
            return outURL && *outURL;
        }
    }

    return false;
}

static id<MTLTexture> textureFromCGImage(id<MTLDevice> device,
                                         CGImageRef img,
                                         id<MTLTexture> reuseTex,
                                         size_t& outW,
                                         size_t& outH) {
    if (!img) return nil;
    const size_t w = CGImageGetWidth(img);
    const size_t h = CGImageGetHeight(img);
    if (w == 0 || h == 0) return nil;

    const size_t bytesPerRow = w * 4;
    NSMutableData* rgba = [NSMutableData dataWithLength:bytesPerRow * h];

    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGBitmapInfo info = kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaPremultipliedFirst;
    CGContextRef ctx = CGBitmapContextCreate(rgba.mutableBytes, w, h, 8, bytesPerRow, cs, info);
    CGColorSpaceRelease(cs);
    if (!ctx) return nil;

    CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), img);
    CGContextRelease(ctx);

    // Video-frame helper; always treat as image layer (never a data texture).
    normalizeAlphaFromPremulBGRA((uint8_t*)rgba.mutableBytes, w, h, bytesPerRow, std::string());

    id<MTLTexture> tex = reuseTex;
    if (!tex || tex.width != w || tex.height != h) {
        MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                        width:w
                                                                                       height:h
                                                                                    mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModeShared;
        tex = [device newTextureWithDescriptor:desc];
    }
    [tex replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:rgba.bytes bytesPerRow:bytesPerRow];

    outW = w;
    outH = h;
    return tex;
}

static id<MTLTexture> textureFromPixelBuffer(id<MTLDevice> device,
                                             CVMetalTextureCacheRef cache,
                                             CVPixelBufferRef pixelBuffer,
                                             id<MTLTexture> reuseTex,
                                             size_t& outW,
                                             size_t& outH) {
    if (!pixelBuffer) return nil;
    const size_t w = CVPixelBufferGetWidth(pixelBuffer);
    const size_t h = CVPixelBufferGetHeight(pixelBuffer);
    if (w == 0 || h == 0) return nil;

    CVMetalTextureRef cvTex = nullptr;
    CVReturn rc = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault,
                                                            cache,
                                                            pixelBuffer,
                                                            nullptr,
                                                            MTLPixelFormatBGRA8Unorm,
                                                            w,
                                                            h,
                                                            0,
                                                            &cvTex);
    if (rc != kCVReturnSuccess || !cvTex) return nil;

    id<MTLTexture> tex = CVMetalTextureGetTexture(cvTex);
    if (!tex) {
        CFRelease(cvTex);
        return nil;
    }

    outW = w;
    outH = h;
    CFRelease(cvTex);
    return tex;
}

static id<MTLTexture> textureFromNV12(id<MTLDevice> device,
                                      id<MTLCommandQueue> queue,
                                      id<MTLComputePipelineState> pipeline,
                                      CVMetalTextureCacheRef cache,
                                      CVPixelBufferRef pixelBuffer,
                                      id<MTLTexture> reuseTex,
                                      size_t& outW,
                                      size_t& outH) {
    if (!device || !queue || !pipeline || !cache || !pixelBuffer) return nil;

    const size_t w = CVPixelBufferGetWidth(pixelBuffer);
    const size_t h = CVPixelBufferGetHeight(pixelBuffer);
    if (w == 0 || h == 0) return nil;

    CVMetalTextureRef yRef = nullptr;
    CVMetalTextureRef uvRef = nullptr;
    const CVReturn yRc = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault,
                                                                   cache,
                                                                   pixelBuffer,
                                                                   nullptr,
                                                                   MTLPixelFormatR8Unorm,
                                                                   w,
                                                                   h,
                                                                   0,
                                                                   &yRef);
    const CVReturn uvRc = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault,
                                                                    cache,
                                                                    pixelBuffer,
                                                                    nullptr,
                                                                    MTLPixelFormatRG8Unorm,
                                                                    w / 2,
                                                                    h / 2,
                                                                    1,
                                                                    &uvRef);
    if (yRc != kCVReturnSuccess || uvRc != kCVReturnSuccess || !yRef || !uvRef) {
        if (yRef) CFRelease(yRef);
        if (uvRef) CFRelease(uvRef);
        return nil;
    }

    id<MTLTexture> yTex = CVMetalTextureGetTexture(yRef);
    id<MTLTexture> uvTex = CVMetalTextureGetTexture(uvRef);
    if (!yTex || !uvTex) {
        CFRelease(yRef);
        CFRelease(uvRef);
        return nil;
    }

    id<MTLTexture> outTex = reuseTex;
    if (!outTex || outTex.width != w || outTex.height != h) {
        MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                        width:w
                                                                                       height:h
                                                                                    mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        desc.storageMode = MTLStorageModePrivate;
        outTex = [device newTextureWithDescriptor:desc];
    }

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipeline];
    [enc setTexture:yTex atIndex:0];
    [enc setTexture:uvTex atIndex:1];
    [enc setTexture:outTex atIndex:2];
    const MTLSize grid = MTLSizeMake(w, h, 1);
    const MTLSize tg = MTLSizeMake(16, 16, 1);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    CFRelease(yRef);
    CFRelease(uvRef);

    outW = w;
    outH = h;
    return outTex;
}

static bool scheduleTextureFromNV12(id<MTLDevice> device,
                                    id<MTLCommandQueue> queue,
                                    id<MTLComputePipelineState> pipeline,
                                    CVMetalTextureCacheRef cache,
                                    CVPixelBufferRef pixelBuffer,
                                    id<MTLTexture> reuseTex,
                                    dispatch_queue_t publishQueue,
                                    void (^willCommit)(id<MTLTexture> outputTexture,
                                                       CVPixelBufferRef pixelBuffer,
                                                       size_t width,
                                                       size_t height),
                                    void (^publish)(id<MTLTexture> tex, size_t w, size_t h)) {
    if (!device || !queue || !pipeline || !cache || !pixelBuffer || !publish) return false;

    const size_t w = CVPixelBufferGetWidth(pixelBuffer);
    const size_t h = CVPixelBufferGetHeight(pixelBuffer);
    if (w == 0 || h == 0) return false;

    CVMetalTextureRef yRef = nullptr;
    CVMetalTextureRef uvRef = nullptr;
    const CVReturn yRc = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault,
                                                                   cache,
                                                                   pixelBuffer,
                                                                   nullptr,
                                                                   MTLPixelFormatR8Unorm,
                                                                   w,
                                                                   h,
                                                                   0,
                                                                   &yRef);
    const CVReturn uvRc = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault,
                                                                    cache,
                                                                    pixelBuffer,
                                                                    nullptr,
                                                                    MTLPixelFormatRG8Unorm,
                                                                    w / 2,
                                                                    h / 2,
                                                                    1,
                                                                    &uvRef);
    if (yRc != kCVReturnSuccess || uvRc != kCVReturnSuccess || !yRef || !uvRef) {
        if (yRef) CFRelease(yRef);
        if (uvRef) CFRelease(uvRef);
        return false;
    }

    id<MTLTexture> yTex = CVMetalTextureGetTexture(yRef);
    id<MTLTexture> uvTex = CVMetalTextureGetTexture(uvRef);
    if (!yTex || !uvTex) {
        CFRelease(yRef);
        CFRelease(uvRef);
        return false;
    }

    id<MTLTexture> outTex = reuseTex;
    if (!outTex || outTex.width != w || outTex.height != h) {
        MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                        width:w
                                                                                       height:h
                                                                                    mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        desc.storageMode = MTLStorageModePrivate;
        outTex = [device newTextureWithDescriptor:desc];
    }

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (!cb) {
        CFRelease(yRef);
        CFRelease(uvRef);
        return false;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) {
        CFRelease(yRef);
        CFRelease(uvRef);
        return false;
    }
    CVPixelBufferRetain(pixelBuffer);
    CFRetain(cache);
    [enc setComputePipelineState:pipeline];
    [enc setTexture:yTex atIndex:0];
    [enc setTexture:uvTex atIndex:1];
    [enc setTexture:outTex atIndex:2];
    const MTLSize grid = MTLSizeMake(w, h, 1);
    const MTLSize tg = MTLSizeMake(16, 16, 1);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    // Register diagnostic ownership before commit. A tiny conversion can
    // complete before this function returns, so post-return registration would
    // permit completion to clear a ticket that has not been published yet.
    if (willCommit) {
        willCommit(outTex, pixelBuffer, w, h);
    }
    [cb addCompletedHandler:^(id<MTLCommandBuffer> _) {
        // The GPU is finished with the decoder surface at this point. Release
        // all CoreVideo resources before making the entry available for the
        // next conversion, so the ledger's publish/clear edge matches physical
        // ownership and cache flush cannot overlap the next frame reservation.
        CFRelease(yRef);
        CFRelease(uvRef);
        CVMetalTextureCacheFlush(cache, 0);
        CFRelease(cache);
        CVPixelBufferRelease(pixelBuffer);

        auto publishBlock = ^{
            publish(outTex, w, h);
        };
        if (publishQueue) {
            dispatch_async(publishQueue, publishBlock);
        } else {
            publishBlock();
        }
    }];
    [cb commit];
    return true;
}

id<MTLTexture> TextureLoader::loadTextureAtTime(const std::string& name,
                                                WallpaperEngine::Assets::AssetLocator& assets,
                                                double timeSeconds) {
    if (name.empty()) return blackTexture();
    if (isRenderTargetName(name)) return nil;

    static const bool kDumpTexEnabled = []() {
        const char* s = ::getenv("SCENE_DUMP_TEX");
        return s && s[0] != '\0';
    }();
    // Most image/effect bindings are static textures.  Once loaded, skip the
    // video-probe path and return the cached texture directly.
    if (!kDumpTexEnabled) {
        if (auto it = m_cache.find(name); it != m_cache.end()) {
            return it->second;
        }
        if (m_missingTextures.find(name) != m_missingTextures.end()) {
            return blackTexture();
        }
    }

    std::filesystem::path resolved;
    std::string tempPath;
    NSURL* url = nil;
    auto storeHasAlpha = [&](const std::string& key, const std::filesystem::path& resolvedPath, bool hasAlpha) {
        if (!key.empty()) m_texHasAlpha[key] = hasAlpha;
        if (!resolvedPath.empty() && resolvedPath.string() != key) {
            m_texHasAlpha[resolvedPath.string()] = hasAlpha;
        }
    };
    if (!resolveVideoURLCached(name, assets, resolved, tempPath, &url)) {
        return loadTexture(name, assets);
    }

    __block VideoEntry* entryPtr = nullptr;
    __block VideoControl control{};
    __block double duration = 1.0;
    __block double start = 0.0;
    __block double end = 1.0;
    __block double mediaTime = 0.0;
    __block bool stopped = false;
    __block CVPixelBufferRef pb = nullptr;
    __block id<MTLTexture> visibleTexture = nil;
    __block double visibleTime = -1.0;
    __block bool resumePrepared = false;
    __block bool usedOutputClock = false;
    __block bool usedPlayerClock = false;
    __block bool globalPausedSnapshot = false;
    __block double globalPlaybackRateSnapshot = 1.0;
    __block double playerRateSnapshot = 0.0;
    __block int playerTimeControlSnapshot = -1;
    __block double requestedMediaTime = std::numeric_limits<double>::quiet_NaN();
    __block double displayMediaTime = std::numeric_limits<double>::quiet_NaN();

    auto fetchFrame = ^{
        @autoreleasepool {
            auto& entryBox = m_videoCache[name];
            if (!entryBox) {
                entryBox = std::make_unique<VideoEntry>();
                m_videoEntriesExist.store(true, std::memory_order_release);
            }

            // Global state changes made before the first video existed do not
            // need a standalone queue hop.  Consume the latest request here;
            // the revision check keeps this out of the steady per-frame path.
            if (m_appliedVideoPlaybackRevision !=
                m_requestedVideoPlaybackRevision.load(std::memory_order_acquire)) {
                synchronizeRequestedGlobalPlaybackStateOnVideoQueue(true);
            }
            globalPausedSnapshot = m_globalVideoPaused;
            globalPlaybackRateSnapshot = m_globalVideoPlaybackRate;
            auto& entry = *entryBox;
            entry.lastSceneTime = timeSeconds;
            entryPtr = &entry;
            visibleTexture = entry.lastTexture;
            visibleTime = entry.lastTime;
            if (!entry.host || (!tempPath.empty() && entry.tempPath != tempPath)) {
                disposeVideoEntry(entry, true);

                AVURLAsset* asset = [AVURLAsset assetWithURL:url];
                AVPlayerItem* item = [AVPlayerItem playerItemWithAsset:asset];

                NSDictionary* attrs = @{
                    (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange),
                    (id)kCVPixelBufferMetalCompatibilityKey : @YES,
                    (id)kCVPixelBufferIOSurfacePropertiesKey : @{}
                };
                AVPlayerItemVideoOutput* output = [[AVPlayerItemVideoOutput alloc] initWithPixelBufferAttributes:attrs];
                output.suppressesPlayerRendering = YES;
                [item addOutput:output];

                AVPlayer* player = [AVPlayer playerWithPlayerItem:item];
                player.actionAtItemEnd = AVPlayerActionAtItemEndNone;
                if (@available(macOS 10.12, *)) {
                    // Material videos are local files sampled by the renderer;
                    // waiting heuristics intended for network playback turn a
                    // continuous rate ramp into visible stop/start stalls.
                    player.automaticallyWaitsToMinimizeStalling = NO;
                }
                [player pause];

                TextureVideoHost* host = [[TextureVideoHost alloc] init];
                host.item = item;
                host.output = output;
                host.player = player;
                host.observedItemTime = kCMTimeInvalid;
                host.observedHostTime = 0.0;
                host.hasObservedItemTime = NO;
                __weak TextureVideoHost* weakHost = host;
                host.timeObserver = [player
                    addPeriodicTimeObserverForInterval:CMTimeMake(1, 120)
                                                 queue:m_videoQueue
                                            usingBlock:^(CMTime observedTime) {
                    TextureVideoHost* strongHost = weakHost;
                    if (!strongHost) return;
                    strongHost.observedItemTime = observedTime;
                    strongHost.observedHostTime = CACurrentMediaTime();
                    strongHost.hasObservedItemTime = YES;
                }];
                entry.host = host;
                entry.tempPath = tempPath;

                const CMTime dur = asset.duration;
                const double d = CMTimeGetSeconds(dur);
                entry.durationSeconds = (std::isfinite(d) && d > 0.0) ? d : 0.0;
                entry.lastTime = -1.0;
                entry.width = 0;
                entry.height = 0;
                entry.lastTexture = nil;
                entry.pendingTexture = nil;
                entry.pendingTime = -1.0;
                entry.conversionInFlight = false;
                entry.initializedTimeline = false;
                entry.paused = false;
                entry.pausedAt = 0.0;
                entry.playStartWall = 0.0;
                entry.playStartMedia = 0.0;
                entry.timelineRate = 1.0;
                entry.lastSceneTime = timeSeconds;
                entry.transportGeneration = 0;
                entry.transportStarted = false;
                entry.prerollReady = false;
                entry.sceneClockSampling = false;

                CVMetalTextureCacheCreate(kCFAllocatorDefault, nullptr, m_device, nullptr, &entry.textureCache);
                visibleTexture = nil;
                visibleTime = -1.0;
            }

            if (auto it = m_videoControls.find(name); it != m_videoControls.end()) {
                control = it->second;
            }

            duration = (entry.durationSeconds > 0.0) ? entry.durationSeconds : 1.0;
            start = std::clamp(control.start, 0.0, 1.0) * duration;
            end = std::clamp(control.end, 0.0, 1.0) * duration;
            if (end <= start) end = duration;

            if (!entry.initializedTimeline) {
                entry.initializedTimeline = true;
                entry.playStartWall = timeSeconds;
                entry.playStartMedia = start;
                entry.timelineRate = control.rate;
                // The newly-created AVPlayer is always paused. Reflect the
                // actual transport state so the first authored play request
                // goes through the same exact start path as a resume instead
                // of merely assigning `rate` to an unstarted player.
                entry.paused = true;
                entry.pausedAt = start;
            }

            TextureVideoHost* host = entry.host;
            if (!host) return;
            AVPlayer* player = host.player;
            AVPlayerItem* item = host.item;
            AVPlayerItemVideoOutput* output = host.output;
            if (!item || !output) return;
            if (item.status != AVPlayerItemStatusReadyToPlay) return;

            auto scheduleSeek = [&](CMTime seekTime) {
                auto seekToken = entry.lifetimeToken;
#if __has_feature(objc_arc)
                __weak AVPlayerItem* weakItem = item;
                dispatch_async(dispatch_get_main_queue(), ^{
                    @autoreleasepool {
                        if (!seekToken || !seekToken->load(std::memory_order_acquire)) return;
                        AVPlayerItem* strongItem = weakItem;
                        if (!strongItem) return;
                        [strongItem seekToTime:seekTime
                               toleranceBefore:kCMTimeZero
                                toleranceAfter:kCMTimeZero
                             completionHandler:nil];
                    }
                });
#else
                AVPlayerItem* retainedItem = [item retain];
                dispatch_async(dispatch_get_main_queue(), ^{
                    @autoreleasepool {
                        if (seekToken && seekToken->load(std::memory_order_acquire)) {
                            [retainedItem seekToTime:seekTime
                                     toleranceBefore:kCMTimeZero
                                      toleranceAfter:kCMTimeZero
                                   completionHandler:nil];
                        }
                        [retainedItem release];
                    }
                });
#endif
            };

            const bool policyPaused = !control.play || m_globalVideoPaused;
            const double effectiveRate = std::clamp(
                control.rate * m_globalVideoPlaybackRate, -16.0, 16.0);
            const bool shouldPlay =
                !policyPaused && std::fabs(effectiveRate) > 1e-4;
            const bool hostScaleAtFullSpeed =
                m_globalVideoPlaybackRate >= 0.9999;
            CMTime curTime = kCMTimeInvalid;
            double curSeconds = std::numeric_limits<double>::quiet_NaN();

            // `timeSeconds` is the renderer's accumulated scene clock. It has
            // already integrated the host playback scale for every elapsed
            // interval, including the 0->1 and 1->0 ramps. Use that clock as
            // the authoritative video timeline instead of asking
            // AVPlayerItemVideoOutput to remap the current host time while its
            // timebase rate is changing. AVFoundation can briefly return a
            // stale/future mapping after resume (mumu jumped from 0.15 s to
            // exactly 1.0 s and then repeated that frame for the entire ramp).
            // The anchored scene clock is non-blocking and gives the video the
            // exact same integrated transport as particles and puppets.
            auto anchoredMediaTime = [&]() {
                return entry.playStartMedia +
                    (timeSeconds - entry.playStartWall) * entry.timelineRate;
            };
            curSeconds = entry.paused ? entry.pausedAt : anchoredMediaTime();
            if (!hostScaleAtFullSpeed || policyPaused) {
                entry.sceneClockSampling = true;
            }

            // Preserve continuity if an authored script changes the material
            // rate. Re-anchor at the current media position before applying
            // the new slope.
            if (std::fabs(entry.timelineRate - control.rate) > 1e-9) {
                entry.playStartMedia = curSeconds;
                entry.playStartWall = timeSeconds;
                entry.timelineRate = control.rate;
            }

            if (shouldPlay) {
                const bool rateChanged =
                    std::fabs((double)player.rate - effectiveRate) > 1e-4;
                if (entry.paused) {
                    const bool initialTransportStart = !entry.transportStarted;
                    entry.transportStarted = true;
                    resumePrepared = entry.prerollReady;
                    entry.prerollReady = false;
                    ++entry.transportGeneration;
                    entry.paused = false;
                    entry.playStartWall = timeSeconds;
                    entry.playStartMedia = entry.pausedAt;
                    entry.timelineRate = control.rate;
                    curSeconds = entry.pausedAt;
                    // Pause entry already aligned AVPlayer to the exact
                    // scene-clock position and preroll kept its decoder warm.
                    // Resume that prepared transport in place: setting its
                    // item time again here would invalidate the preroll and
                    // turn the first part of the acceleration into a held
                    // frame while AVFoundation reloads the same position.
                    curTime = CMTimeMakeWithSeconds(curSeconds, 60000);
                    if (initialTransportStart) {
                        // Match the original steady-state startup contract:
                        // start the ready local player normally, then set its
                        // authored rate. `setRate:time:atHostTime:` is useful
                        // for a resume fallback but can leave a brand-new
                        // suppressed-rendering output at a non-advancing host
                        // mapping on some AVFoundation paths.
                        [player play];
                        player.rate = (float)effectiveRate;
                    } else if (resumePrepared) {
                        [player playImmediatelyAtRate:(float)effectiveRate];
                    } else {
                        // A very fast pause/resume can beat asynchronous
                        // preroll. In that case prefer an exact restart over
                        // advancing from an unknown decoder position.
                        [player setRate:(float)effectiveRate
                                   time:curTime
                             atHostTime:kCMTimeInvalid];
                        [player playImmediatelyAtRate:(float)effectiveRate];
                    }
                } else if (rateChanged) {
                    // A pause/resume ramp updates the rate every display tick.
                    // Reissuing playImmediatelyAtRate: for every small change
                    // repeatedly restarts AVPlayer's playback scheduling and
                    // makes high-resolution 60 fps material videos stutter.
                    // Once transport is running, changing `rate` preserves the
                    // existing timebase and decoder pipeline.
                    player.rate = (float)effectiveRate;
                }

                // `AVPlayerItem.currentTime` can block the renderer while
                // AVFoundation folds its timebase, and the output's direct
                // host mapping can become stale after a suppressed-rendering
                // seek. Periodic observation runs asynchronously on the
                // serial video queue. Project its latest sample to now so
                // steady pulls follow the decoder without a synchronous
                // player query.
                if (hostScaleAtFullSpeed && host.hasObservedItemTime) {
                    const double observedSeconds =
                        CMTimeGetSeconds(host.observedItemTime);
                    const double observedAge = std::max(
                        0.0, CACurrentMediaTime() - host.observedHostTime);
                    const double playerSeconds = observedSeconds +
                        observedAge * (double)player.rate;
                    if (std::isfinite(playerSeconds) &&
                        (!entry.sceneClockSampling ||
                         std::fabs(playerSeconds - curSeconds) <= (1.0 / 15.0))) {
                        curSeconds = playerSeconds;
                        curTime = CMTimeMakeWithSeconds(curSeconds, 60000);
                        entry.sceneClockSampling = false;
                        usedPlayerClock = true;
                        entry.playStartWall = timeSeconds;
                        entry.playStartMedia = curSeconds;
                        entry.timelineRate = control.rate;
                    }
                }

                if (!CMTIME_IS_VALID(curTime)) {
                    curTime = CMTimeMakeWithSeconds(curSeconds, 60000);
                }
            } else {
                if (!entry.paused) {
                    entry.paused = true;
                    entry.pausedAt = std::isfinite(curSeconds)
                        ? curSeconds
                        : ((entry.lastTime >= 0.0) ? entry.lastTime : start);
                    entry.prerollReady = false;
                    const uint64_t transportGeneration =
                        ++entry.transportGeneration;
                    const CMTime stopTime =
                        CMTimeMakeWithSeconds(entry.pausedAt, 60000);
                    [player pause];
                    // Seeking and prerolling back-to-back is racy: the seek can
                    // invalidate a preroll that has already started. Complete
                    // the exact stop-position seek first, then prime decode
                    // while the renderer is genuinely suspended. Generation
                    // checks cancel stale completions after a fast resume or
                    // entry disposal.
                    auto transportToken = entry.lifetimeToken;
                    VideoEntry* transportEntry = &entry;
                    dispatch_queue_t videoQueue = m_videoQueue;
                    __weak AVPlayerItem* weakItem = item;
                    __weak AVPlayer* weakPlayer = player;
                    const float prerollRate = (float)std::max(
                        0.01, std::fabs(control.rate));
                    dispatch_async(dispatch_get_main_queue(), ^{
                        AVPlayerItem* strongItem = weakItem;
                        AVPlayer* strongPlayer = weakPlayer;
                        if (!strongItem || !strongPlayer) return;
                        [strongItem seekToTime:stopTime
                              toleranceBefore:kCMTimeZero
                               toleranceAfter:kCMTimeZero
                            completionHandler:^(BOOL seekFinished) {
                            dispatch_async(videoQueue, ^{
                                if (!seekFinished || !transportToken ||
                                    !transportToken->load(std::memory_order_acquire) ||
                                    !transportEntry->paused ||
                                    transportEntry->transportGeneration !=
                                        transportGeneration ||
                                    strongPlayer.status != AVPlayerStatusReadyToPlay) {
                                    return;
                                }
                                [strongPlayer prerollAtRate:prerollRate
                                         completionHandler:^(BOOL prerollFinished) {
                                    dispatch_async(videoQueue, ^{
                                        if (!transportToken ||
                                            !transportToken->load(std::memory_order_acquire) ||
                                            !transportEntry->paused ||
                                            transportEntry->transportGeneration !=
                                                transportGeneration) {
                                            return;
                                        }
                                        transportEntry->prerollReady = prerollFinished;
                                    });
                                }];
                            });
                        }];
                    });
                }
                curSeconds = entry.pausedAt;
                // Authored pauses may last while the scene clock continues.
                // Continuously re-anchor the held position so resume does not
                // absorb the stopped wall/scene interval.
                entry.playStartWall = timeSeconds;
                entry.playStartMedia = entry.pausedAt;
                entry.timelineRate = control.rate;
                curTime = CMTimeMakeWithSeconds(curSeconds, 60000);
            }

            if (!std::isfinite(curSeconds)) {
                curSeconds = (entry.lastTime >= 0.0) ? entry.lastTime : start;
                curTime = CMTimeMakeWithSeconds(curSeconds, 60000);
            }

            stopped = false;
            if (end > start) {
                if (control.loop && (curSeconds >= end || curSeconds < start)) {
                    const double span = end - start;
                    double wrapped = std::fmod(curSeconds - start, span);
                    if (wrapped < 0.0) wrapped += span;
                    curSeconds = start + wrapped;
                    curTime = CMTimeMakeWithSeconds(curSeconds, 60000);
                    entry.playStartWall = timeSeconds;
                    entry.playStartMedia = curSeconds;
                    const CMTime seekTime = curTime;
                    if (shouldPlay) {
                        host.hasObservedItemTime = NO;
                        entry.sceneClockSampling = true;
                        [player setRate:(float)effectiveRate
                                   time:seekTime
                             atHostTime:kCMTimeInvalid];
                    } else {
                        scheduleSeek(seekTime);
                    }
                } else if (!control.loop && curSeconds >= end) {
                    stopped = true;
                } else if (curSeconds < start && shouldPlay) {
                    curSeconds = start;
                    curTime = CMTimeMakeWithSeconds(curSeconds, 60000);
                    entry.playStartWall = timeSeconds;
                    entry.playStartMedia = curSeconds;
                    host.hasObservedItemTime = NO;
                    entry.sceneClockSampling = true;
                    scheduleSeek(curTime);
                }
            }

            // A zero host ramp rate is a visible freeze, not an authored
            // `pause` command. Do not hide the stopped frame for materials
            // whose own control only requests hideWhenPaused.
            if (policyPaused && control.hideWhenPaused) return;
            if (stopped && control.hideWhenStopped) return;

            CMTime sampleTime = curTime;
            playerRateSnapshot = player.rate;
            if (@available(macOS 10.12, *)) {
                playerTimeControlSnapshot = (int)player.timeControlStatus;
            }
            if (shouldPlay) {
                mediaTime = CMTimeGetSeconds(sampleTime);
                if (![output hasNewPixelBufferForItemTime:sampleTime]) {
                    return;
                }
            } else {
                const double pausedTime = (entry.pausedAt >= 0.0) ? entry.pausedAt : curSeconds;
                sampleTime = CMTimeMakeWithSeconds(pausedTime, 60000);
            }

            CMTime itemTimeForDisplay = kCMTimeInvalid;
            pb = [output copyPixelBufferForItemTime:sampleTime
                                itemTimeForDisplay:&itemTimeForDisplay];
            displayMediaTime = CMTimeGetSeconds(itemTimeForDisplay);
            mediaTime = CMTimeGetSeconds(sampleTime);
            requestedMediaTime = mediaTime;
            if (pb && shouldPlay && std::isfinite(displayMediaTime)) {
                // The requested scene-clock time keeps pause/resume and all
                // non-video animation on one timeline. Feed the true PTS of
                // each acquired buffer back into that anchor so tiny decoder
                // drift cannot accumulate into bursts and long empty gaps at
                // steady speed. A large mismatch is a stale pre-seek/output
                // sequence; drop it instead of publishing a visible jump.
                if (std::fabs(displayMediaTime - mediaTime) <= 0.25) {
                    mediaTime = displayMediaTime;
                    entry.playStartWall = timeSeconds;
                    entry.playStartMedia = displayMediaTime;
                    entry.timelineRate = control.rate;
                    usedOutputClock = true;
                } else {
                    CVPixelBufferRelease(pb);
                    pb = nullptr;
                }
            }
        }
    };

    if (m_videoQueue && dispatch_get_specific(m_videoQueueKey)) {
        fetchFrame();
    } else {
        dispatch_sync(m_videoQueue, fetchFrame);
    }

    if (!entryPtr) {
        return blackTexture();
    }

    if ((!control.play || globalPausedSnapshot) && control.hideWhenPaused) {
        return transparentTexture();
    }
    if (stopped && control.hideWhenStopped) return transparentTexture();

    static const bool kVideoRampTrace = [] {
        const char* value = ::getenv("SCENE_VIDEO_RAMP_TRACE");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    static const bool kVideoClockTrace = [] {
        const char* value = ::getenv("SCENE_VIDEO_CLOCK_TRACE");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    if (kVideoClockTrace ||
        (kVideoRampTrace && globalPlaybackRateSnapshot < 0.9999)) {
        sLog.out("[VideoRamp] name=", name,
                 " hostRate=", globalPlaybackRateSnapshot,
                 " mediaTime=", mediaTime,
                 " visibleTime=", visibleTime,
                 " decoded=", pb ? 1 : 0,
                 " prepared=", resumePrepared ? 1 : 0,
                 " clock=", usedOutputClock ? "output" : "scene",
                 " requestClock=", usedPlayerClock ? "player" : "scene",
                 " playerRate=", playerRateSnapshot,
                 " timeControl=", playerTimeControlSnapshot);
        if (std::isfinite(displayMediaTime)) {
            sLog.out("[VideoRampDisplay] name=", name,
                     " requested=", requestedMediaTime,
                     " display=", displayMediaTime);
        }
    }

    if (visibleTexture && visibleTime >= 0.0 &&
        std::fabs(visibleTime - mediaTime) < (1.0 / 120.0)) {
        if (pb) CVPixelBufferRelease(pb);
        return visibleTexture;
    }
    if (!pb) {
        if (visibleTexture) return visibleTexture;
        return blackTexture();
    }

    size_t w = 0;
    size_t h = 0;
    w = CVPixelBufferGetWidth(pb);
    h = CVPixelBufferGetHeight(pb);
    m_texResolution[name] = TexResolution{(float)w, (float)h, (float)w, (float)h};

    // Reserve the conversion slot and snapshot the currently published frame
    // on the serial video queue. Completion also publishes on this queue, so
    // renderer-side reads never race the asynchronous Metal callback.
    __block bool conversionReserved = false;
    __block id<MTLTexture> reusableTexture = nil;
    __block std::shared_ptr<std::atomic_bool> entryToken;
    __block uint64_t conversionTransportGeneration = 0;
    __block uint64_t conversionSerial = 0;
    auto reserveConversion = ^{
        visibleTexture = entryPtr->lastTexture;
        visibleTime = entryPtr->lastTime;
        if (!entryPtr->conversionInFlight) {
            entryPtr->conversionInFlight = true;
            entryPtr->pendingTime = mediaTime;
            reusableTexture = entryPtr->pendingTexture;
            entryToken = entryPtr->lifetimeToken;
            conversionTransportGeneration = entryPtr->transportGeneration;
            conversionSerial = m_nextVideoConversionSerial++;
            if (conversionSerial == 0) {
                conversionSerial = m_nextVideoConversionSerial++;
            }
            entryPtr->inFlightConversionSerial = conversionSerial;
            entryPtr->inFlightTransportGeneration =
                conversionTransportGeneration;
            conversionReserved = true;
        }
    };
    if (m_videoQueue && dispatch_get_specific(m_videoQueueKey)) {
        reserveConversion();
    } else {
        dispatch_sync(m_videoQueue, reserveConversion);
    }

    if (!conversionReserved) {
        CVPixelBufferRelease(pb);
        if (visibleTexture) return visibleTexture;
        return blackTexture();
    }

    const double publishTime = mediaTime;
    void (^willCommit)(id<MTLTexture>, CVPixelBufferRef,
                       size_t, size_t) = nil;
    if (videoResourceStatsEnabled()) {
        willCommit = ^(id<MTLTexture> outputTexture,
                       CVPixelBufferRef sourcePixelBuffer,
                       size_t readyW,
                       size_t readyH) {
            uint64_t backingIdentity =
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(sourcePixelBuffer));
            bool backingIsIOSurface = false;
            size_t backingBytes = 0;
            IOSurfaceRef surface = CVPixelBufferGetIOSurface(sourcePixelBuffer);
            if (surface) {
                const IOSurfaceID surfaceID = IOSurfaceGetID(surface);
                if (surfaceID != 0) {
                    backingIdentity = static_cast<uint64_t>(surfaceID);
                    backingIsIOSurface = true;
                }
                backingBytes = IOSurfaceGetAllocSize(surface);
            }

            size_t yLogicalBytes = 0;
            size_t uvLogicalBytes = 0;
            bool byteEstimateOverflowed = false;
            auto saturatingMultiply = [&](size_t lhs, size_t rhs) {
                if (lhs != 0 && rhs >
                        std::numeric_limits<size_t>::max() / lhs) {
                    byteEstimateOverflowed = true;
                    return std::numeric_limits<size_t>::max();
                }
                return lhs * rhs;
            };
            auto saturatingAdd = [&](size_t lhs, size_t rhs) {
                if (rhs > std::numeric_limits<size_t>::max() - lhs) {
                    byteEstimateOverflowed = true;
                    return std::numeric_limits<size_t>::max();
                }
                return lhs + rhs;
            };
            if (CVPixelBufferIsPlanar(sourcePixelBuffer) &&
                CVPixelBufferGetPlaneCount(sourcePixelBuffer) >= 2) {
                yLogicalBytes = saturatingMultiply(
                    CVPixelBufferGetBytesPerRowOfPlane(sourcePixelBuffer, 0),
                    CVPixelBufferGetHeightOfPlane(sourcePixelBuffer, 0));
                uvLogicalBytes = saturatingMultiply(
                    CVPixelBufferGetBytesPerRowOfPlane(sourcePixelBuffer, 1),
                    CVPixelBufferGetHeightOfPlane(sourcePixelBuffer, 1));
            }
            if (backingBytes == 0) {
                backingBytes = saturatingAdd(yLogicalBytes, uvLogicalBytes);
            }

            auto registerResources = ^{
                if (!entryToken ||
                    !entryToken->load(std::memory_order_acquire) ||
                    !entryPtr ||
                    entryPtr->inFlightConversionSerial != conversionSerial) {
                    return;
                }
                entryPtr->inFlightTexture = outputTexture;
                entryPtr->inFlightHasYPlaneView = true;
                entryPtr->inFlightHasUVPlaneView = true;
                entryPtr->inFlightYPlaneWidth = readyW;
                entryPtr->inFlightYPlaneHeight = readyH;
                entryPtr->inFlightUVPlaneWidth = readyW / 2;
                entryPtr->inFlightUVPlaneHeight = readyH / 2;
                if (entryPtr->inFlightPixelBuffer) {
                    CVPixelBufferRelease(entryPtr->inFlightPixelBuffer);
                }
                entryPtr->inFlightPixelBuffer =
                    CVPixelBufferRetain(sourcePixelBuffer);
                entryPtr->inFlightBackingIdentity = backingIdentity;
                entryPtr->inFlightBackingIsIOSurface = backingIsIOSurface;
                entryPtr->inFlightBackingBytes = backingBytes;
                entryPtr->inFlightYLogicalBytes = yLogicalBytes;
                entryPtr->inFlightUVLogicalBytes = uvLogicalBytes;
                entryPtr->inFlightByteEstimateOverflowed =
                    byteEstimateOverflowed;
            };
            if (m_videoQueue && dispatch_get_specific(m_videoQueueKey)) {
                registerResources();
            } else {
                dispatch_sync(m_videoQueue, registerResources);
            }
        };
    }
    const bool scheduled = scheduleTextureFromNV12(m_device,
                                                   m_videoCommandQueue,
                                                   m_yuvToBgraPipeline,
                                                   entryPtr->textureCache,
                                                   pb,
                                                   reusableTexture,
                                                   m_videoQueue,
                                                   willCommit,
                                                   ^(id<MTLTexture> tex, size_t readyW, size_t readyH) {
        if (!entryToken || !entryToken->load(std::memory_order_acquire)) return;
        if (!entryPtr) return;
        // Completion always releases the reservation. A pause/resume or seek
        // may have advanced the logical transport while this GPU conversion
        // was in flight; retain the texture only as an invisible spare in that
        // case so a stale frame cannot flash after resume.
        if (!clearVideoConversionResources(*entryPtr, conversionSerial)) return;
        if (entryPtr->transportGeneration != conversionTransportGeneration) {
            entryPtr->pendingTexture = tex;
            entryPtr->pendingTime = -1.0;
            return;
        }
        // Publish by swapping the completed destination with the previously
        // displayed texture. The old frame becomes the next conversion target;
        // the visible frame is never overwritten in place. Because conversion
        // and rendering share one Metal queue, reuse is ordered after every
        // render command that sampled the old frame.
        id<MTLTexture> oldVisibleTexture = entryPtr->lastTexture;
        entryPtr->lastTexture = tex;
        entryPtr->pendingTexture = oldVisibleTexture;
        entryPtr->lastTime = publishTime;
        entryPtr->width = readyW;
        entryPtr->height = readyH;
    });
    if (!scheduled) {
        auto cancelReservation = ^{
            if (entryToken && entryToken->load(std::memory_order_acquire)) {
                clearVideoConversionResources(*entryPtr, conversionSerial);
            }
        };
        if (m_videoQueue && dispatch_get_specific(m_videoQueueKey)) {
            cancelReservation();
        } else {
            dispatch_sync(m_videoQueue, cancelReservation);
        }
        CVPixelBufferRelease(pb);
        if (visibleTexture) return visibleTexture;
        return blackTexture();
    }
    CVPixelBufferRelease(pb);

    if (auto meta = tryLoadVideoTexJsonMeta(resolved, assets, w, h); meta.spritesheet.has_value() || meta.clampUVs.has_value() || meta.nonPowerOfTwo.has_value()) {
        if (meta.spritesheet.has_value()) m_spritesheets[name] = *meta.spritesheet;
        if (meta.clampUVs.has_value()) m_texClamp[name] = *meta.clampUVs;
        if (meta.nonPowerOfTwo.has_value()) m_texNonPowerOfTwo[name] = *meta.nonPowerOfTwo;
    }
    if (visibleTexture) {
        labelTexture(visibleTexture, name, resolved);
    }
    storeHasAlpha(name, resolved, false);
    if (visibleTexture) return visibleTexture;
    return blackTexture();
}

id<MTLTexture> TextureLoader::tryLoadTexture(const std::string& name, WallpaperEngine::Assets::AssetLocator& assets) {
    if (name.empty()) return nil;
    if (isRenderTargetName(name)) {
        // RT 不是文件纹理
        return nil;
    }

    if (m_missingTextures.find(name) != m_missingTextures.end()) {
        return nil;
    }

    if (auto it = m_cache.find(name); it != m_cache.end()) {
        if (it->second == blackTexture()) return nil;
        return it->second;
    }

    // 复用 loadTexture；若解析失败，loadTexture 会回退到 blackTexture 并写入缓存。
    // tryLoadTexture 语义要求“不污染缓存”，因此这里把黑图项移除并返回 nil。
    id<MTLTexture> t = loadTexture(name, assets);
    if (!t) return nil;
    if (t == blackTexture()) {
        m_cache.erase(name);
        m_maskBounds.erase(name);
        m_alphaBounds.erase(name);
        return nil;
    }
    return t;
}

std::optional<TextureLoader::MaskBounds> TextureLoader::maskBounds(const std::string& name) const {
    if (auto it = m_maskBounds.find(name); it != m_maskBounds.end()) return it->second;
    return std::nullopt;
}

std::optional<TextureLoader::MaskBounds> TextureLoader::alphaBounds(const std::string& name) const {
    if (auto it = m_alphaBounds.find(name); it != m_alphaBounds.end()) return it->second;
    return std::nullopt;
}

} // namespace Assets
