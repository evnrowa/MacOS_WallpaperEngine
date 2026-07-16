#pragma once

#include <optional>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

#include "SceneRuntime/RenderTargetRegistry.h"
#include "SceneRuntime/RenderResolutionPolicy.h"
#include "Metal/TextureMemoryStats.h"
#include "Metal/TransientTextureRetentionPolicy.h"

namespace Metal {

struct TransientRtCacheStats {
    size_t freeCount = 0;
    size_t freeAllocatedBytes = 0;
    size_t budgetAllocatedBytes = 0;
    size_t countLimit = 0;
    size_t allocationCount = 0;
    size_t allocationAllocatedBytes = 0;
    size_t reuseCount = 0;
    size_t reuseAllocatedBytes = 0;
    size_t evictionCount = 0;
    size_t evictionAllocatedBytes = 0;
    size_t uncachedReleaseCount = 0;
    size_t uncachedReleaseAllocatedBytes = 0;
};

struct TransientRtTrimResult {
    bool stateChanged = false;
    size_t beforeCount = 0;
    size_t beforeAllocatedBytes = 0;
    size_t releasedCount = 0;
    size_t releasedAllocatedBytes = 0;
    size_t afterCount = 0;
    size_t afterAllocatedBytes = 0;
    size_t budgetAllocatedBytes = 0;
    size_t countLimit = 0;
};

// v0.1：把 Step-1 的“名字系统”升级成“名字 -> MTLTexture”。
class RenderTargetPool {
  public:
#ifdef __OBJC__
    RenderTargetPool(id<MTLDevice> device, SceneRuntime::RenderTargetRegistry& registry);
    ~RenderTargetPool();

    // The Metal device backing this pool (used e.g. to load an external now-playing artwork
    // file into a texture for the $mediaThumbnail system binding).
    id<MTLDevice> device() const { return m_device; }

    void resize(int drawableWidth, int drawableHeight);
    void setBaseSize(int width, int height);
    void setFixedSize(const std::string& name, int width, int height);

    // Atomically publish the target's physical allocation and logical shader
    // resolution.  This avoids a frame where setFixedSize has rebuilt a
    // texture but the old authored-size reverse mapping is still visible.
    void configureExtent(const std::string& name,
                         const SceneRuntime::RenderTargetExtent& extent);
    std::optional<SceneRuntime::RenderTargetExtent> configuredExtentFor(
        const std::string& name) const;

    // Request an MSAA variant of an RT.  When sampleCount > 1:
    //   - `getTexture(name)` returns the MSAA texture (the render target)
    //   - `getResolveTexture(name)` returns a non-MSAA texture of the same
    //     size used as the MSAA resolve destination (sampled downstream)
    // When sampleCount <= 1, the RT is single-sample and getResolveTexture
    // returns the same texture as getTexture.
    //
    // The sample count must be set BEFORE the RT is first materialized.
    // Changing it later drops the existing texture(s) so the next
    // getTexture call rebuilds them.
    void setSampleCount(const std::string& name, int sampleCount);

    // Phase 3.6a — authored/logical resolution override for RTs whose
    // actual GPU size differs from what shaders should see.  Use case:
    // effect ping-pong RTs downsized by the UI "效果画质" tier — shaders
    // compute UV offsets as displacement_px / g_TextureNResolution, so
    // reporting the half-res GPU size would double the effective offset
    // and overshoot the RT bounds (see Phase 3.6a tree-clipping bug).
    // Instead we set the authored size (pre-scale), and the uniform
    // binding code reports that to the shader while hardware still
    // draws into the actual smaller RT.  Net result: identical final-
    // screen displacement, half the fill cost.
    //
    // Cleared automatically on setFixedSize / setSampleCount rebuilds.
    void setAuthoredSize(const std::string& name, int width, int height);
    // Lookup authored size by texture pointer (not name) so the
    // uniform-binding code can find it without routing texture names
    // through the shader's "previous" alias.
    std::optional<std::pair<int, int>> authoredSizeFor(id<MTLTexture> tex) const;

    void registerTexture(const std::string& name, id<MTLTexture> tex);
    bool hasRenderTarget(const std::string& name) const;
    id<MTLTexture> getTexture(const std::string& name);
    // Acquire/release an explicitly scope-bounded RT. Released textures stay
    // owned by the pool and may satisfy a later compatible transient name.
    // SCENE_TRANSIENT_RT_REUSE=0 restores one persistent texture per name.
    id<MTLTexture> getTransientTexture(const std::string& name);
    void releaseTransientTexture(const std::string& name);
    // Returns the single-sample "resolved" form of an MSAA RT (same as
    // getTexture when the RT is not MSAA).  Use this wherever the RT is
    // sampled as a texture.
    id<MTLTexture> getResolveTexture(const std::string& name);
    // Returns the MSAA sample count for a named RT (1 if not MSAA).
    int getSampleCount(const std::string& name) const;

    // R5 lifetime observation. These calls are behavior-neutral and become
    // near-zero-cost branches unless SCENE_RT_LIFETIME_STATS=1 is set.
    // beginFrame finalizes the previous frame, while the read/write calls use
    // the physical texture identity to recover the resolved RT name. This
    // keeps aliases and call sites that only carry id<MTLTexture> observable.
    void beginFrame(uint64_t frameIndex);
    void endFrame(uint64_t frameIndex);
    void noteTextureRead(id<MTLTexture> texture, const char* stage);
    void noteTextureWrite(id<MTLTexture> texture, const char* stage);

    // PERF-21: transient reuse is bounded by both entry count and actual Metal
    // allocation bytes. Memory pressure and surface suspension only trim the
    // free list; active transient names and persistent/resolve RTs are never
    // touched. All calls stay on the renderer's serial queue.
    TransientRtTrimResult setTransientMemoryPressure(MemoryPressureLevel level);
    TransientRtTrimResult setTransientSurfaceSuspended(bool suspended);
    TransientRtCacheStats transientStats() const;

    // 返回 _rt_FullFrameBuffer 对应 texture
    id<MTLTexture> fullFramebuffer();

    size_t textureCount() const { return m_textures.size() + m_transientFreeTextures.size(); }
    TextureMemoryStats memoryStats() const;

  private:
    id<MTLDevice> m_device;
    SceneRuntime::RenderTargetRegistry& m_registry;

    int m_w = 0;
    int m_h = 0;
    int m_baseW = 0;
    int m_baseH = 0;

    // MSAA = m_textures[name] (multisample), and m_resolveTextures[name]
    // (single-sample resolve target).  Non-MSAA = only m_textures[name];
    // getResolveTexture falls back to m_textures.
    std::unordered_map<std::string, id<MTLTexture>> m_textures;
    std::unordered_map<std::string, id<MTLTexture>> m_resolveTextures;
    struct TransientFreeTexture {
        id<MTLTexture> texture = nil;
        size_t allocatedBytes = 0;
    };
    std::vector<TransientFreeTexture> m_transientFreeTextures;
    size_t m_transientFreeAllocatedBytes = 0;
    std::unordered_set<std::string> m_activeTransientNames;
    bool m_transientReuseEnabled = true;
    Detail::TransientTextureRetentionBudgets m_transientBudgets;
    MemoryPressureLevel m_transientMemoryPressure = MemoryPressureLevel::Normal;
    bool m_transientSurfaceSuspended = false;
    size_t m_transientAllocationCount = 0;
    size_t m_transientAllocationAllocatedBytes = 0;
    size_t m_transientReuseCount = 0;
    size_t m_transientReuseAllocatedBytes = 0;
    size_t m_transientEvictionCount = 0;
    size_t m_transientEvictionAllocatedBytes = 0;
    size_t m_transientUncachedReleaseCount = 0;
    size_t m_transientUncachedReleaseAllocatedBytes = 0;
    bool m_transientRecoveryPending = false;
    bool m_transientRecoveryActive = false;
    uint64_t m_transientRecoveryFrame = 0;
    size_t m_transientRecoveryAllocationCount = 0;
    size_t m_transientRecoveryAllocationAllocatedBytes = 0;
    size_t m_transientRecoveryReuseCount = 0;
    size_t m_transientRecoveryReuseAllocatedBytes = 0;
    mutable std::unordered_map<std::string, std::string> m_resolvedNames;
    std::unordered_map<std::string, std::pair<int, int>> m_fixedSizes;
    std::unordered_map<std::string, SceneRuntime::RenderTargetExtent> m_configuredExtents;
    std::unordered_map<std::string, int> m_sampleCounts;
    // Phase 3.6a — authored sizes (pre-scale) keyed by resolved name,
    // and a reverse map from texture pointer → (w, h) so the uniform
    // binding code can do O(1) lookup by texture.  The pointer map is
    // rebuilt lazily on lookup — if a texture in it no longer matches
    // the current binding under its name, we drop and refresh.
    std::unordered_map<std::string, std::pair<int, int>> m_authoredSizes;
    mutable std::unordered_map<const void*, std::pair<int, int>> m_authoredSizesByTexture;

    struct LifetimeObservation {
        uint64_t firstSeenFrame = std::numeric_limits<uint64_t>::max();
        uint64_t lastSeenFrame = 0;
        uint64_t accessFrames = 0;
        uint64_t readFrames = 0;
        uint64_t writeFrames = 0;
        uint64_t readBeforeWriteFrames = 0;
        uint64_t totalReads = 0;
        uint64_t totalWrites = 0;
        uint64_t estimatedBytes = 0;
        uint32_t minFirstWrite = std::numeric_limits<uint32_t>::max();
        uint32_t maxFirstWrite = 0;
        uint32_t minLastRead = std::numeric_limits<uint32_t>::max();
        uint32_t maxLastRead = 0;
        bool external = false;

        bool touchedThisFrame = false;
        bool readThisFrame = false;
        bool writeThisFrame = false;
        bool firstAccessWasRead = false;
        uint32_t firstWriteThisFrame = std::numeric_limits<uint32_t>::max();
        uint32_t lastReadThisFrame = 0;
    };
    bool m_lifetimeStatsEnabled = false;
    bool m_lifetimeReportEmitted = false;
    uint64_t m_lifetimeReportFrame = 120;
    uint64_t m_lifetimeCurrentFrame = std::numeric_limits<uint64_t>::max();
    uint32_t m_lifetimeAccessOrdinal = 0;
    std::unordered_map<std::string, LifetimeObservation> m_lifetimeObservations;
    std::unordered_map<const void*, std::string> m_lifetimeNameByTexture;
    std::unordered_set<std::string> m_externalTextureNames;

    const std::string& resolveNameCached(const std::string& name) const;
    id<MTLTexture> ensureTextureForResolvedName(const std::string& resolvedName);
    id<MTLTexture> ensureResolveTextureForResolvedName(const std::string& resolvedName);
    bool textureMatchesResolvedName(id<MTLTexture> texture,
                                    const std::string& resolvedName) const;
    Detail::TransientTextureRetentionLimits currentTransientLimits() const;
    TransientRtTrimResult trimTransientFreeTextures(
        Detail::TransientTextureRetentionLimits limits,
        bool armRecoveryFrame);
    size_t transientTextureAllocatedBytes(id<MTLTexture> texture) const;
    void noteTransientAllocation(size_t allocatedBytes);
    void noteTransientReuse(size_t allocatedBytes);

    // Compute the expected (w, h) for an entry under current base / drawable
    // sizes.  Used by resize/setBaseSize to keep entries whose target size
    // didn't change instead of clearing the whole pool.
    std::pair<int, int> computeExpectedSize(const std::string& resolvedName) const;
    bool expectedMipmapped(const std::string& resolvedName) const;
    int expectedSampleCount(const std::string& resolvedName) const;
    void trackLifetimeTexture(const std::string& resolvedName,
                              id<MTLTexture> texture,
                              bool external,
                              bool resolveTexture = false);
    void noteTextureAccess(id<MTLTexture> texture, const char* stage, bool write);
    void finalizeLifetimeFrame();
    void emitLifetimeReport() const;
    // Erase entries whose actual texture size differs from the expected size
    // computed by computeExpectedSize().  Also clears the matching resolve
    // sibling.  Returns the number of entries dropped.
    size_t rebuildMismatched();
#endif
};

} // namespace Metal
