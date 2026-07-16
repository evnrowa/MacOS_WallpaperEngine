#pragma once

#include <atomic>
#include <map>
#include <mutex>
#include <optional>
#include <cstdint>
#include <string>
#include <memory>
#include <filesystem>
#include <unordered_map>
#include <unordered_set>

#ifdef __OBJC__
#import <Metal/Metal.h>
#import <AVFoundation/AVFoundation.h>
#import <dispatch/dispatch.h>
@class TextureVideoHost;
#endif

#include "Assets/VideoPlaybackPolicy.h"
#include "Metal/TextureMemoryStats.h"
#include "WallpaperEngine/Assets/AssetLocator.h"

namespace Assets {

// v0.1：最小纹理加载（png/jpg）。
class TextureLoader {
  public:
#ifdef __OBJC__
    TextureLoader(id<MTLDevice> device, id<MTLCommandQueue> uploadCommandQueue = nil);
    ~TextureLoader();

    // Static uploads use this queue so their blits are ordered before the
    // render command buffer that is committed later on the same queue.  This
    // permits Shared staging -> Private without a CPU wait.
    void setUploadCommandQueue(id<MTLCommandQueue> uploadCommandQueue);

    // name: 来自 ScenePass TextureBinding.name（可能是文件名，也可能是 _rt_*）
    // 若是文件名，则从 AssetLocator 读 bytes 并用 MTKTextureLoader 解码。
    id<MTLTexture> loadTexture(const std::string& name, WallpaperEngine::Assets::AssetLocator& assets);

    // 与 loadTexture 类似，但允许基于时间驱动视频纹理（.mp4）。
    // 非视频资源会回退到 loadTexture。
    id<MTLTexture> loadTextureAtTime(const std::string& name,
                     WallpaperEngine::Assets::AssetLocator& assets,
                     double timeSeconds);

    // Request preservation of an authored TEX mip chain before the texture
    // is first loaded. Direct 3-D model materials use this; ordinary 2-D
    // image/effect assets stay level-0 unless another subsystem opts in.
    void requestAuthoredMipChain(const std::string& name);

    // Preserve the authored straight-alpha texels of a packaged texture.
    // Some texture-space effect graphs intentionally read RGB where alpha is
    // zero (notably puppet source textures). Embedded FreeImage payloads must
    // therefore bypass premultiplying platform decoders, while compressed
    // payloads must bypass the normal premultiply resolve.
    void requestAuthoredStraightAlpha(const std::string& name);
    bool preservesAuthoredStraightAlpha(const std::string& name) const;
    // True when the resolved GPU texture still carries straight-alpha RGB and
    // a translucent consumer must perform the straight -> premultiplied
    // conversion at its draw boundary. This deliberately covers both
    // authored-straight file textures and compressed spritesheet textures so
    // callers do not have to reconstruct alpha-domain policy from unrelated
    // metadata containers.
    bool requiresStraightAlphaBlend(const std::string& name) const;

    struct VideoControl {
      bool play = true;
      bool loop = true;
      double rate = 1.0;
      double start = 0.0; // normalized 0..1
      double end = 1.0;   // normalized 0..1
      bool hideWhenPaused = false;
      bool hideWhenStopped = false;
    };

    void setVideoControl(const std::string& name, const VideoControl& control);
    void clearVideoControl(const std::string& name);
    void setGlobalPaused(bool paused);
    // Host playback multiplier for smooth pause/resume. This is independent
    // from authored per-video `rate`; the effective AVPlayer rate is their
    // product. A zero multiplier freezes the current decoded media position.
    void setGlobalPlaybackRate(double rate);
    // Per-frame fast path: updates host pause and rate in one video-queue hop.
    void setGlobalPlaybackState(bool paused, double rate);

    // 与 loadTexture 类似，但解析失败时返回 nil（不回退黑图，也不写入缓存）。
    // 用途：像 masks/* 这种“可能是文件资产、也可能是运行时 RT”的名字，需要先探测文件是否存在。
    id<MTLTexture> tryLoadTexture(const std::string& name, WallpaperEngine::Assets::AssetLocator& assets);

    struct MaskBounds {
      uint32_t texWidth;
      uint32_t texHeight;
      uint32_t minX;
      uint32_t minY;
      uint32_t maxX; // inclusive
      uint32_t maxY; // inclusive
    };

    std::optional<MaskBounds> maskBounds(const std::string& name) const;
    std::optional<MaskBounds> alphaBounds(const std::string& name) const;

    struct SpritesheetInfo {
      int cols = 0;
      int rows = 0;
      int frames = 0;
      float duration = 0.0f;
      int frameWidthPx = 0;
      int frameHeightPx = 0;
      bool nonPowerOfTwo = false;
      bool clampUVs = false;
      // The GPU texture remains block-compressed straight-alpha. The draw
      // shader must premultiply its final output when the renderer uses
      // premultiplied blending.
      bool requiresStraightAlphaBlend = false;
      std::vector<int> sequenceCells;
      std::vector<float> frameDurations;
    };

    std::optional<SpritesheetInfo> spritesheetInfo(const std::string& name) const;
    std::optional<bool> clampUVs(const std::string& name) const;
    std::optional<bool> nonPowerOfTwo(const std::string& name) const;
    std::optional<bool> hasAlpha(const std::string& name) const;

    // For .tex textures, returns the original container format enum value
    // (e.g. TextureFormat_DXT5=4, TextureFormat_R8=9, TextureFormat_RG88=8).
    std::optional<int> texFormat(const std::string& name) const;

    // For .tex textures, returns the original TextureFlags bit field.  This
    // includes WE import metadata such as TextureFlags_FormatCombo.
    std::optional<uint32_t> texFlags(const std::string& name) const;

    struct TexResolution {
      float texWidth = 0.0f;
      float texHeight = 0.0f;
      float realWidth = 0.0f;
      float realHeight = 0.0f;
    };

    std::optional<TexResolution> texResolution(const std::string& name) const;

    // Utility textures (1x1) for predictable default bindings.
    id<MTLTexture> blackTexture();
    id<MTLTexture> whiteTexture();
    id<MTLTexture> transparentTexture();
    id<MTLTexture> debugTexture();

    size_t cacheSize() const { return m_cache.size(); }
    size_t videoCount() const { return m_videoCache.size(); }
    size_t videoProbeCount() const { return m_videoProbeCache.size(); }
    size_t missingTextureCount() const { return m_missingTextures.size(); }
    Metal::TextureMemoryStats memoryStats() const;

  private:
    struct VideoProbe {
      bool initialized = false;
      bool isVideo = false;
      std::filesystem::path resolved;
      std::string tempPath;
      std::string filePath;
    };

    bool resolveVideoURLCached(const std::string& name,
                               WallpaperEngine::Assets::AssetLocator& assets,
                               std::filesystem::path& resolved,
                               std::string& tempPath,
                               NSURL** outURL);

    id<MTLDevice> m_device;
    id<MTLCommandQueue> m_uploadCommandQueue = nil;
    std::map<std::string, id<MTLTexture>> m_cache;
    std::map<std::string, VideoProbe> m_videoProbeCache;
    std::unordered_set<std::string> m_missingTextures;
    std::map<std::string, MaskBounds> m_maskBounds;
    std::map<std::string, MaskBounds> m_alphaBounds;
    std::map<std::string, SpritesheetInfo> m_spritesheets;
    std::map<std::string, int> m_texFormats;
    std::map<std::string, uint32_t> m_texFlags;
    std::unordered_set<std::string> m_authoredMipChainRequests;
    std::unordered_set<std::string> m_authoredStraightAlphaRequests;
    std::unordered_set<std::string> m_authoredStraightAlphaTextures;
    std::unordered_map<std::string, TexResolution> m_texResolution;
    std::map<std::string, bool> m_texClamp;
    std::map<std::string, bool> m_texNonPowerOfTwo;
    std::map<std::string, bool> m_texHasAlpha;

    struct VideoEntry {
      std::shared_ptr<std::atomic_bool> lifetimeToken = std::make_shared<std::atomic_bool>(true);
      __strong TextureVideoHost* host = nil;
      CVMetalTextureCacheRef textureCache = nullptr;
      double durationSeconds = 0.0;
      size_t width = 0;
      size_t height = 0;
      double lastTime = -1.0;
      id<MTLTexture> lastTexture = nil;
      // Spare conversion target. Completed conversion and visible textures
      // swap roles; conversion never overwrites the currently displayed frame.
      id<MTLTexture> pendingTexture = nil;
      double pendingTime = -1.0;
      bool conversionInFlight = false;
      // Diagnostic ownership ticket for the single asynchronous NV12 -> BGRA
      // conversion allowed per entry.  These fields are populated before the
      // Metal command buffer is committed and cleared on m_videoQueue only.
      // They are retained only when texture resource diagnostics are enabled,
      // so the normal renderer path does not add another queue transaction or
      // prolong decoder-surface lifetimes.
      uint64_t inFlightConversionSerial = 0;
      uint64_t inFlightTransportGeneration = 0;
      id<MTLTexture> inFlightTexture = nil;
      bool inFlightHasYPlaneView = false;
      bool inFlightHasUVPlaneView = false;
      size_t inFlightYPlaneWidth = 0;
      size_t inFlightYPlaneHeight = 0;
      size_t inFlightUVPlaneWidth = 0;
      size_t inFlightUVPlaneHeight = 0;
      CVPixelBufferRef inFlightPixelBuffer = nullptr;
      uint64_t inFlightBackingIdentity = 0;
      bool inFlightBackingIsIOSurface = false;
      size_t inFlightBackingBytes = 0;
      size_t inFlightYLogicalBytes = 0;
      size_t inFlightUVLogicalBytes = 0;
      bool inFlightByteEstimateOverflowed = false;
      std::string tempPath;
      bool initializedTimeline = false;
      bool paused = false;
      double pausedAt = 0.0;
      // Scene-clock/media-clock anchor. The scene clock already integrates
      // the host pause/resume scale, so sampling from this anchor keeps video
      // on the same timeline without querying AVPlayer's changing timebase.
      double playStartWall = 0.0;
      double playStartMedia = 0.0;
      double timelineRate = 1.0;
      // Most recent renderer Scene time supplied to loadTextureAtTime(). This
      // clock is already host-rate integrated and therefore remains frozen
      // while the display link is suspended.
      double lastSceneTime = 0.0;
      uint64_t transportGeneration = 0;
      bool transportStarted = false;
      bool prerollReady = false;
      // Transition sampling follows the integrated scene clock. At steady
      // speed a non-blocking periodic AVPlayer observation is authoritative.
      bool sceneClockSampling = false;
    };
    static bool clearVideoConversionResources(VideoEntry& entry,
                                              uint64_t expectedSerial = 0);
    static void disposeVideoEntry(VideoEntry& entry, bool reusable = false);
    std::map<std::string, std::unique_ptr<VideoEntry>> m_videoCache;
    std::map<std::string, VideoControl> m_videoControls;

    dispatch_queue_t m_videoQueue = nullptr;
    void* m_videoQueueKey = nullptr;
    // Requested state can change on the host/main thread after the render
    // display link has already stopped.  It is therefore kept separately
    // from the video-queue-owned effective state.  Repeated steady-state
    // updates return before touching the dispatch queue.
    std::mutex m_requestedVideoPlaybackMutex;
    Detail::GlobalVideoPlaybackPolicy m_requestedVideoPlayback;
    std::atomic_uint64_t m_requestedVideoPlaybackRevision{0};
    uint64_t m_appliedVideoPlaybackRevision = 0; // video queue only
    std::atomic_bool m_videoEntriesExist{false};
    bool m_globalVideoPaused = false;
    double m_globalVideoPlaybackRate = 1.0;
    uint64_t m_nextVideoConversionSerial = 1; // video queue only
    void requestGlobalPlaybackState(std::optional<bool> paused,
                                    std::optional<double> rate);
    void synchronizeRequestedGlobalPlaybackStateOnVideoQueue(
        bool pauseExistingTransports);
    id<MTLCommandQueue> m_videoCommandQueue = nil;
    id<MTLLibrary> m_videoLibrary = nil;
    id<MTLComputePipelineState> m_yuvToBgraPipeline = nil;

    // Premul-alpha fixup pipeline for block-compressed (DXT/BC) textures.
    // Lazily built on first use when SCENE_PREMUL_ALPHA=1.
    id<MTLCommandQueue> m_premulFixupQueue = nil;
    id<MTLLibrary> m_premulFixupLibrary = nil;
    id<MTLRenderPipelineState> m_premulFixupPipeline = nil;
    bool m_premulFixupReady = false;
    bool ensurePremulFixupPipeline();
    id<MTLTexture> premulResolveCompressed(id<MTLTexture> src);
    id<MTLTexture> uploadStaticTexture(MTLPixelFormat pixelFormat,
                                       size_t width,
                                       size_t height,
                                       bool mipmapped,
                                       const void* bytes,
                                       size_t bytesPerRow);

    id<MTLTexture> m_black = nil;
    id<MTLTexture> m_white = nil;
    id<MTLTexture> m_transparent = nil;
    id<MTLTexture> m_debug = nil;
#endif
};

} // namespace Assets
