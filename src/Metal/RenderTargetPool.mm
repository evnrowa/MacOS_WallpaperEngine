#import "RenderTargetPool.h"
#import "SignpostScope.h"

#import <Foundation/Foundation.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
#include <unordered_set>

namespace Metal {

static bool cacheDebugEnabled() {
    const char* s = ::getenv("SCENE_CACHE_DEBUG");
    return s && s[0] == '1' && s[1] == '\0';
}

static size_t transientBudgetFromEnvironment(const char* name, size_t fallback) {
    const char* value = ::getenv(name);
    if (!value || !value[0]) return fallback;
    const auto parsed = Detail::parseWholeMiB(value);
    return parsed.value_or(fallback);
}

static MTLPixelFormat metalPixelFormat(SceneRuntime::RenderTargetPixelFormat format) {
    using SceneRuntime::RenderTargetPixelFormat;
    switch (format) {
        case RenderTargetPixelFormat::R8Unorm: return MTLPixelFormatR8Unorm;
        case RenderTargetPixelFormat::RG8Unorm: return MTLPixelFormatRG8Unorm;
        case RenderTargetPixelFormat::R16Float: return MTLPixelFormatR16Float;
        case RenderTargetPixelFormat::RG16Float: return MTLPixelFormatRG16Float;
        case RenderTargetPixelFormat::R32Float: return MTLPixelFormatR32Float;
        case RenderTargetPixelFormat::RGBA16Float: return MTLPixelFormatRGBA16Float;
        case RenderTargetPixelFormat::RGBA32Float: return MTLPixelFormatRGBA32Float;
        case RenderTargetPixelFormat::R11G11B10Float: return MTLPixelFormatRG11B10Float;
        case RenderTargetPixelFormat::BGRA8Unorm:
        default: return MTLPixelFormatBGRA8Unorm;
    }
}

static MTLStorageMode metalStorageMode(SceneRuntime::RenderTargetStorageMode mode) {
    return mode == SceneRuntime::RenderTargetStorageMode::Shared
        ? MTLStorageModeShared
        : MTLStorageModePrivate;
}

static MTLTextureUsage metalTextureUsage(uint32_t usageBits) {
    MTLTextureUsage usage = MTLTextureUsageUnknown;
    if (usageBits & SceneRuntime::RenderTargetUsageShaderRead) usage |= MTLTextureUsageShaderRead;
    if (usageBits & SceneRuntime::RenderTargetUsageShaderWrite) usage |= MTLTextureUsageShaderWrite;
    if (usageBits & SceneRuntime::RenderTargetUsageRenderTarget) usage |= MTLTextureUsageRenderTarget;
    if (usageBits & SceneRuntime::RenderTargetUsagePixelFormatView) usage |= MTLTextureUsagePixelFormatView;
    return usage;
}

static SceneRuntime::RenderTargetRegistry::RenderTargetSpec defaultSpec(bool mipmapped = false) {
    SceneRuntime::RenderTargetRegistry::RenderTargetSpec spec;
    spec.mipmapped = mipmapped;
    return spec;
}

static id<MTLTexture> makeTexture(id<MTLDevice> device,
                                  int w,
                                  int h,
                                  const SceneRuntime::RenderTargetRegistry::RenderTargetSpec& spec) {
    // MTLTextureUsageShaderWrite disables Apple-GPU lossless framebuffer
    // compression for the texture, which inflates every tile store/load on
    // this TBDR architecture (measured as the dominant per-frame bandwidth on
    // effect-heavy scenes).  No pooled RT is ever written by a shader: the
    // only compute pass binds its source texture access::read and writes to a
    // device buffer, fragment shaders write color attachments via the
    // RenderTarget path (not ShaderWrite), and MTLFX textures are allocated
    // separately.  So we drop ShaderWrite to let the driver compress these
    // RTs.  Escape hatch (should never be needed): SCENE_RT_ALLOW_SHADER_WRITE=1.
    static const bool allowShaderWrite = []() {
        const char* s = ::getenv("SCENE_RT_ALLOW_SHADER_WRITE");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:metalPixelFormat(spec.pixelFormat)
                                                                                    width:w
                                                                                   height:h
                                                                                mipmapped:spec.mipmapped ? YES : NO];
    MTLTextureUsage usage = metalTextureUsage(spec.usage);
    if (allowShaderWrite) {
        usage |= MTLTextureUsageShaderWrite;
    }
    desc.usage = usage;
    desc.storageMode = metalStorageMode(spec.storageMode);
    return [device newTextureWithDescriptor:desc];
}

static id<MTLTexture> makeMultisampleTexture(id<MTLDevice> device,
                                             int w,
                                             int h,
                                             int sampleCount,
                                             SceneRuntime::RenderTargetPixelFormat pixelFormat) {
    MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
    desc.textureType = MTLTextureType2DMultisample;
    desc.pixelFormat = metalPixelFormat(pixelFormat);
    desc.width = w;
    desc.height = h;
    desc.sampleCount = sampleCount;
    // MSAA textures in Metal can only be used as render targets — they
    // cannot be sampled in shaders; we resolve them into a single-sample
    // texture first.  storageMode MUST be Private for MSAA on Apple GPUs.
    desc.usage = MTLTextureUsageRenderTarget;
    desc.storageMode = MTLStorageModePrivate;
    return [device newTextureWithDescriptor:desc];
}

RenderTargetPool::RenderTargetPool(id<MTLDevice> device, SceneRuntime::RenderTargetRegistry& registry)
    : m_device(device), m_registry(registry) {
    const char* enabled = ::getenv("SCENE_RT_LIFETIME_STATS");
    m_lifetimeStatsEnabled = enabled && enabled[0] != '\0' &&
        !(enabled[0] == '0' && enabled[1] == '\0');
    if (const char* frame = ::getenv("SCENE_RT_LIFETIME_STATS_FRAME"); frame && frame[0]) {
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(frame, &end, 10);
        if (end != frame && parsed > 0) m_lifetimeReportFrame = parsed;
    }
    const char* transientReuse = ::getenv("SCENE_TRANSIENT_RT_REUSE");
    m_transientReuseEnabled = !(transientReuse && transientReuse[0] == '0' &&
                                transientReuse[1] == '\0');
    m_transientBudgets.normalBytes = transientBudgetFromEnvironment(
        "SCENE_TRANSIENT_RT_BUDGET_MIB",
        Detail::kDefaultTransientTextureBudgetBytes);
    m_transientBudgets.warningBytes = transientBudgetFromEnvironment(
        "SCENE_TRANSIENT_RT_WARN_BUDGET_MIB",
        Detail::kDefaultTransientTextureWarningBudgetBytes);
    m_transientBudgets.maxCount = Detail::kDefaultTransientTextureCountLimit;
    m_transientBudgets = Detail::sanitizeBudgets(m_transientBudgets);
}

RenderTargetPool::~RenderTargetPool() {
    @autoreleasepool {
        if (m_lifetimeStatsEnabled && !m_lifetimeReportEmitted) {
            finalizeLifetimeFrame();
            emitLifetimeReport();
            m_lifetimeReportEmitted = true;
        }
        if (cacheDebugEnabled()) {
            NSLog(@"[CacheDebug] RenderTargetPool dtor textures=%zu base=%dx%d drawable=%dx%d",
                  m_textures.size(), m_baseW, m_baseH, m_w, m_h);
        }
        (void)trimTransientFreeTextures({}, false);
        m_textures.clear();
        m_resolveTextures.clear();
        m_activeTransientNames.clear();
        m_resolvedNames.clear();
        m_fixedSizes.clear();
        m_sampleCounts.clear();
        m_authoredSizes.clear();
        m_authoredSizesByTexture.clear();
        m_lifetimeObservations.clear();
        m_lifetimeNameByTexture.clear();
        m_externalTextureNames.clear();
        m_device = nil;
    }
}

const std::string& RenderTargetPool::resolveNameCached(const std::string& name) const {
    if (auto it = m_resolvedNames.find(name); it != m_resolvedNames.end()) return it->second;
    auto [it, inserted] = m_resolvedNames.emplace(name, m_registry.resolve(name));
    (void)inserted;
    return it->second;
}

std::pair<int, int> RenderTargetPool::computeExpectedSize(const std::string& resolvedName) const {
    if (auto fs = m_fixedSizes.find(resolvedName); fs != m_fixedSizes.end()) {
        return {std::max(1, fs->second.first), std::max(1, fs->second.second)};
    }
    float scale = 1.0f;
    if (auto spec = m_registry.getSpec(resolvedName)) {
        if (spec->fixedWidth > 0 && spec->fixedHeight > 0) {
            return {(int)spec->fixedWidth, (int)spec->fixedHeight};
        }
        scale = spec->scale;
    } else if (resolvedName == "_rt_4FrameBuffer") {
        scale = 0.25f;
    } else if (resolvedName == "_rt_8FrameBuffer" || resolvedName == "_rt_Bloom") {
        scale = 0.125f;
    }
    const int baseW = (m_baseW > 0) ? m_baseW : m_w;
    const int baseH = (m_baseH > 0) ? m_baseH : m_h;
    const int w = std::max(1, (int)std::lround(baseW * scale));
    const int h = std::max(1, (int)std::lround(baseH * scale));
    return {w, h};
}

bool RenderTargetPool::expectedMipmapped(const std::string& resolvedName) const {
    if (auto spec = m_registry.getSpec(resolvedName)) {
        return spec->mipmapped;
    }
    return resolvedName == "_rt_MipMappedFrameBuffer";
}

int RenderTargetPool::expectedSampleCount(const std::string& resolvedName) const {
    if (auto it = m_sampleCounts.find(resolvedName); it != m_sampleCounts.end()) {
        return std::max(1, it->second);
    }
    if (auto spec = m_registry.getSpec(resolvedName)) {
        return std::max(1, (int)spec->sampleCount);
    }
    return 1;
}

size_t RenderTargetPool::rebuildMismatched() {
    size_t dropped = 0;
    for (auto it = m_textures.begin(); it != m_textures.end();) {
        const auto [expW, expH] = computeExpectedSize(it->first);
        const int curW = (int)it->second.width;
        const int curH = (int)it->second.height;
        const bool needsMipmaps = expectedMipmapped(it->first);
        const int sampleCount = expectedSampleCount(it->first);
        const bool missingMipmaps = sampleCount == 1 && needsMipmaps && it->second.mipmapLevelCount <= 1;
        const auto spec = m_registry.getSpec(it->first).value_or(defaultSpec(needsMipmaps));
        const bool formatMismatch = it->second.pixelFormat != metalPixelFormat(spec.pixelFormat);
        const MTLStorageMode expectedStorage = sampleCount > 1
            ? MTLStorageModePrivate
            : metalStorageMode(spec.storageMode);
        const bool storageMismatch = it->second.storageMode != expectedStorage;
        const bool sampleMismatch = (int)it->second.sampleCount != sampleCount;
        if (curW != expW || curH != expH || missingMipmaps ||
            formatMismatch || storageMismatch || sampleMismatch) {
            m_resolveTextures.erase(it->first);
            it = m_textures.erase(it);
            ++dropped;
        } else {
            ++it;
        }
    }
    return dropped;
}

bool RenderTargetPool::textureMatchesResolvedName(id<MTLTexture> texture,
                                                  const std::string& resolvedName) const {
    if (!texture) return false;
    const auto [expectedW, expectedH] = computeExpectedSize(resolvedName);
    const bool mipmapped = expectedMipmapped(resolvedName);
    const int sampleCount = expectedSampleCount(resolvedName);
    const auto spec = m_registry.getSpec(resolvedName).value_or(defaultSpec(mipmapped));
    const MTLStorageMode storage = sampleCount > 1
        ? MTLStorageModePrivate : metalStorageMode(spec.storageMode);
    return (int)texture.width == expectedW &&
           (int)texture.height == expectedH &&
           texture.pixelFormat == metalPixelFormat(spec.pixelFormat) &&
           texture.storageMode == storage &&
           (int)texture.sampleCount == sampleCount &&
           (sampleCount > 1 || !mipmapped || texture.mipmapLevelCount > 1);
}

size_t RenderTargetPool::transientTextureAllocatedBytes(id<MTLTexture> texture) const {
    if (!texture) return 0;
    const size_t allocated = static_cast<size_t>(texture.allocatedSize);
    // allocatedSize is the budget authority because it includes Metal's real
    // page/alignment cost. Keep a logical fallback for unusual proxy resources
    // that report zero rather than silently making them free to retain.
    return allocated > 0 ? allocated : estimateTextureBytes(texture);
}

Detail::TransientTextureRetentionLimits RenderTargetPool::currentTransientLimits() const {
    if (!m_transientReuseEnabled) return {};
    return Detail::transientTextureLimits(
        m_transientBudgets,
        m_transientMemoryPressure,
        m_transientSurfaceSuspended);
}

void RenderTargetPool::noteTransientAllocation(size_t allocatedBytes) {
    m_transientAllocationCount = Detail::saturatingAdd(m_transientAllocationCount, 1);
    m_transientAllocationAllocatedBytes = Detail::saturatingAdd(
        m_transientAllocationAllocatedBytes, allocatedBytes);
    if (m_transientRecoveryActive) {
        m_transientRecoveryAllocationCount = Detail::saturatingAdd(
            m_transientRecoveryAllocationCount, 1);
        m_transientRecoveryAllocationAllocatedBytes = Detail::saturatingAdd(
            m_transientRecoveryAllocationAllocatedBytes, allocatedBytes);
    }
}

void RenderTargetPool::noteTransientReuse(size_t allocatedBytes) {
    m_transientReuseCount = Detail::saturatingAdd(m_transientReuseCount, 1);
    m_transientReuseAllocatedBytes = Detail::saturatingAdd(
        m_transientReuseAllocatedBytes, allocatedBytes);
    if (m_transientRecoveryActive) {
        m_transientRecoveryReuseCount = Detail::saturatingAdd(
            m_transientRecoveryReuseCount, 1);
        m_transientRecoveryReuseAllocatedBytes = Detail::saturatingAdd(
            m_transientRecoveryReuseAllocatedBytes, allocatedBytes);
    }
}

TransientRtTrimResult RenderTargetPool::trimTransientFreeTextures(
    Detail::TransientTextureRetentionLimits limits,
    bool armRecoveryFrame) {
    const auto decision = Detail::decideTransientTextureTrim(
        m_transientFreeTextures.begin(),
        m_transientFreeTextures.end(),
        m_transientFreeAllocatedBytes,
        limits,
        [](const TransientFreeTexture& entry) { return entry.allocatedBytes; });

    for (size_t i = 0; i < decision.releasedCount; ++i) {
        id<MTLTexture> texture = m_transientFreeTextures[i].texture;
        if (texture) {
            m_lifetimeNameByTexture.erase((__bridge const void*)texture);
        }
    }
    if (decision.releasedCount > 0) {
        m_transientFreeTextures.erase(
            m_transientFreeTextures.begin(),
            m_transientFreeTextures.begin() +
                static_cast<std::ptrdiff_t>(decision.releasedCount));
        m_transientEvictionCount = Detail::saturatingAdd(
            m_transientEvictionCount, decision.releasedCount);
        m_transientEvictionAllocatedBytes = Detail::saturatingAdd(
            m_transientEvictionAllocatedBytes, decision.releasedBytes);
        if (armRecoveryFrame) m_transientRecoveryPending = true;
    }
    m_transientFreeAllocatedBytes = decision.retainedBytes;

    TransientRtTrimResult result;
    result.beforeCount = decision.beforeCount;
    result.beforeAllocatedBytes = decision.beforeBytes;
    result.releasedCount = decision.releasedCount;
    result.releasedAllocatedBytes = decision.releasedBytes;
    result.afterCount = decision.retainedCount;
    result.afterAllocatedBytes = decision.retainedBytes;
    result.budgetAllocatedBytes = limits.maxBytes;
    result.countLimit = limits.maxCount;
    return result;
}

TransientRtCacheStats RenderTargetPool::transientStats() const {
    const auto limits = currentTransientLimits();
    TransientRtCacheStats stats;
    stats.freeCount = m_transientFreeTextures.size();
    stats.freeAllocatedBytes = m_transientFreeAllocatedBytes;
    stats.budgetAllocatedBytes = limits.maxBytes;
    stats.countLimit = limits.maxCount;
    stats.allocationCount = m_transientAllocationCount;
    stats.allocationAllocatedBytes = m_transientAllocationAllocatedBytes;
    stats.reuseCount = m_transientReuseCount;
    stats.reuseAllocatedBytes = m_transientReuseAllocatedBytes;
    stats.evictionCount = m_transientEvictionCount;
    stats.evictionAllocatedBytes = m_transientEvictionAllocatedBytes;
    stats.uncachedReleaseCount = m_transientUncachedReleaseCount;
    stats.uncachedReleaseAllocatedBytes =
        m_transientUncachedReleaseAllocatedBytes;
    return stats;
}

TransientRtTrimResult RenderTargetPool::setTransientMemoryPressure(
    MemoryPressureLevel level) {
    const bool changed = level != m_transientMemoryPressure;
    m_transientMemoryPressure = level;
    const auto limits = currentTransientLimits();
    if (level == MemoryPressureLevel::Critical) {
        // CRITICAL is an immediate stale-cache purge, not a permanent
        // retention=0 mode for a visible dynamic surface. Subsequent frames
        // may rebuild only the elevated-pressure working set; keeping zero
        // until NORMAL would allocate and drop tens of MiB every frame.
        auto result = trimTransientFreeTextures({}, true);
        result.budgetAllocatedBytes = limits.maxBytes;
        result.countLimit = limits.maxCount;
        result.stateChanged = changed;
        return result;
    }
    if (m_transientSurfaceSuspended) {
        auto result = trimTransientFreeTextures(limits, true);
        result.stateChanged = changed;
        return result;
    }

    // WARN lowers the limit for future releases but intentionally avoids an
    // immediate cache walk. The next transient release applies the tighter
    // limit; NORMAL simply restores the regular budget.
    TransientRtTrimResult result;
    result.stateChanged = changed;
    result.beforeCount = m_transientFreeTextures.size();
    result.beforeAllocatedBytes = m_transientFreeAllocatedBytes;
    result.afterCount = result.beforeCount;
    result.afterAllocatedBytes = result.beforeAllocatedBytes;
    result.budgetAllocatedBytes = limits.maxBytes;
    result.countLimit = limits.maxCount;
    return result;
}

TransientRtTrimResult RenderTargetPool::setTransientSurfaceSuspended(bool suspended) {
    const bool changed = suspended != m_transientSurfaceSuspended;
    m_transientSurfaceSuspended = suspended;
    const auto limits = currentTransientLimits();
    if (suspended) {
        auto result = trimTransientFreeTextures(limits, true);
        result.stateChanged = changed;
        return result;
    }

    TransientRtTrimResult result;
    result.stateChanged = changed;
    result.beforeCount = m_transientFreeTextures.size();
    result.beforeAllocatedBytes = m_transientFreeAllocatedBytes;
    result.afterCount = result.beforeCount;
    result.afterAllocatedBytes = result.beforeAllocatedBytes;
    result.budgetAllocatedBytes = limits.maxBytes;
    result.countLimit = limits.maxCount;
    return result;
}

void RenderTargetPool::resize(int drawableWidth, int drawableHeight) {
    if (drawableWidth <= 0 || drawableHeight <= 0) return;

    if (m_w == drawableWidth && m_h == drawableHeight) return;
    SignpostScope sp("rt.resize");

    const int oldW = m_w;
    const int oldH = m_h;
    const size_t oldCount = m_textures.size();

    m_w = drawableWidth;
    m_h = drawableHeight;

    // A drawable-size change may also alter object-local fixed sizes. Avoid
    // retaining stale free textures; active/persistent entries are handled by
    // rebuildMismatched below.
    (void)trimTransientFreeTextures({}, false);

    const size_t dropped = rebuildMismatched();
    if (dropped > 0) m_authoredSizesByTexture.clear();

    if (cacheDebugEnabled()) {
        NSLog(@"[RenderTargetPool] resize %dx%d -> %dx%d kept=%zu dropped=%zu",
              oldW, oldH, drawableWidth, drawableHeight, oldCount - dropped, dropped);
    }

    (void)fullFramebuffer();
}

void RenderTargetPool::setBaseSize(int width, int height) {
    if (width <= 0 || height <= 0) return;
    if (m_baseW == width && m_baseH == height) return;
    SignpostScope sp("rt.setBaseSize");

    const size_t oldCount = m_textures.size();
    m_baseW = width;
    m_baseH = height;

    (void)trimTransientFreeTextures({}, false);

    const size_t dropped = rebuildMismatched();
    if (dropped > 0) m_authoredSizesByTexture.clear();

    if (cacheDebugEnabled()) {
        NSLog(@"[RenderTargetPool] setBaseSize %dx%d kept=%zu dropped=%zu",
              width, height, oldCount - dropped, dropped);
    }
    (void)fullFramebuffer();
}

void RenderTargetPool::setFixedSize(const std::string& name, int width, int height) {
    if (name.empty() || width <= 0 || height <= 0) return;
    const std::string& resolved = resolveNameCached(name);
    const auto it = m_fixedSizes.find(resolved);
    if (it != m_fixedSizes.end() && it->second.first == width && it->second.second == height) return;
    m_fixedSizes[resolved] = {width, height};
    if (auto texIt = m_textures.find(resolved); texIt != m_textures.end()) {
        const int tw = (int)texIt->second.width;
        const int th = (int)texIt->second.height;
        if (tw != width || th != height) {
            m_textures.erase(texIt);
            m_resolveTextures.erase(resolved);
            m_authoredSizesByTexture.clear();
        }
    }
}

void RenderTargetPool::configureExtent(
    const std::string& name,
    const SceneRuntime::RenderTargetExtent& extent) {
    if (name.empty() || !extent.valid()) return;
    const std::string resolved = resolveNameCached(name);
    const std::pair<int, int> physical{extent.physical.width, extent.physical.height};
    const std::pair<int, int> logical{extent.logical.width, extent.logical.height};

    const auto fixedIt = m_fixedSizes.find(resolved);
    const bool physicalChanged =
        fixedIt == m_fixedSizes.end() || fixedIt->second != physical;
    const auto logicalIt = m_authoredSizes.find(resolved);
    const bool needsLogicalOverride = logical != physical;
    const bool logicalChanged = needsLogicalOverride
        ? (logicalIt == m_authoredSizes.end() || logicalIt->second != logical)
        : (logicalIt != m_authoredSizes.end());

    m_fixedSizes[resolved] = physical;
    if (needsLogicalOverride) {
        m_authoredSizes[resolved] = logical;
    } else {
        m_authoredSizes.erase(resolved);
    }
    m_configuredExtents[resolved] = extent;

    // Invalidate the materialized storage only when the physical contract
    // changed.  A logical-only change merely rebuilds the pointer metadata.
    if (physicalChanged) {
        m_textures.erase(resolved);
        m_resolveTextures.erase(resolved);
    }
    if (physicalChanged || logicalChanged) {
        m_authoredSizesByTexture.clear();
    }
}

std::optional<SceneRuntime::RenderTargetExtent>
RenderTargetPool::configuredExtentFor(const std::string& name) const {
    if (name.empty()) return std::nullopt;
    const std::string& resolved = resolveNameCached(name);
    const auto it = m_configuredExtents.find(resolved);
    if (it == m_configuredExtents.end()) return std::nullopt;
    return it->second;
}

void RenderTargetPool::setAuthoredSize(const std::string& name, int width, int height) {
    if (name.empty() || width <= 0 || height <= 0) return;
    const std::string& resolved = resolveNameCached(name);
    m_authoredSizes[resolved] = {width, height};
    if (auto texIt = m_textures.find(resolved); texIt != m_textures.end() && texIt->second) {
        m_authoredSizesByTexture[(__bridge const void*)texIt->second] = {width, height};
    }
    if (auto resolveIt = m_resolveTextures.find(resolved); resolveIt != m_resolveTextures.end() && resolveIt->second) {
        m_authoredSizesByTexture[(__bridge const void*)resolveIt->second] = {width, height};
    }
}

std::optional<std::pair<int, int>> RenderTargetPool::authoredSizeFor(id<MTLTexture> tex) const {
    if (!tex || m_authoredSizes.empty()) return std::nullopt;
    const void* key = (__bridge const void*)tex;
    if (auto cached = m_authoredSizesByTexture.find(key); cached != m_authoredSizesByTexture.end()) {
        return cached->second;
    }
    for (const auto& [name, authored] : m_authoredSizes) {
        const auto texIt = m_textures.find(name);
        if (texIt != m_textures.end() && texIt->second == tex) {
            m_authoredSizesByTexture[key] = authored;
            return authored;
        }
        if (texIt != m_textures.end() && texIt->second) {
            m_authoredSizesByTexture[(__bridge const void*)texIt->second] = authored;
        }
        const auto resolveIt = m_resolveTextures.find(name);
        if (resolveIt != m_resolveTextures.end() && resolveIt->second == tex) {
            m_authoredSizesByTexture[key] = authored;
            return authored;
        }
        if (resolveIt != m_resolveTextures.end() && resolveIt->second) {
            m_authoredSizesByTexture[(__bridge const void*)resolveIt->second] = authored;
        }
    }
    return std::nullopt;
}

void RenderTargetPool::setSampleCount(const std::string& name, int sampleCount) {
    if (name.empty()) return;
    if (sampleCount < 1) sampleCount = 1;
    const std::string& resolved = resolveNameCached(name);
    const int existing = expectedSampleCount(resolved);
    if (existing == sampleCount) return;
    m_sampleCounts[resolved] = sampleCount;
    // Drop any materialized textures so the next getTexture rebuilds
    // with the new sample count.
    m_textures.erase(resolved);
    m_resolveTextures.erase(resolved);
    m_authoredSizesByTexture.clear();
}

void RenderTargetPool::registerTexture(const std::string& name, id<MTLTexture> tex) {
    if (name.empty() || tex == nil) return;
    const std::string& resolved = resolveNameCached(name);
    m_textures[resolved] = tex;
    m_authoredSizesByTexture.clear();
    trackLifetimeTexture(resolved, tex, true);
}

bool RenderTargetPool::hasRenderTarget(const std::string& name) const {
    if (name.empty()) return false;
    return m_registry.exists(name);
}

id<MTLTexture> RenderTargetPool::ensureTextureForResolvedName(const std::string& resolvedName) {
    if (auto it = m_textures.find(resolvedName); it != m_textures.end()) return it->second;

    float scale = 1.0f;
    if (auto spec = m_registry.getSpec(resolvedName)) {
        scale = spec->scale;
    } else {
        if (resolvedName == "_rt_4FrameBuffer") scale = 0.25f;
        else if (resolvedName == "_rt_8FrameBuffer") scale = 0.125f;
        else if (resolvedName == "_rt_Bloom") scale = 0.125f;
    }

    int baseW = (m_baseW > 0) ? m_baseW : m_w;
    int baseH = (m_baseH > 0) ? m_baseH : m_h;

    int w = std::max(1, (int)std::lround(baseW * scale));
    int h = std::max(1, (int)std::lround(baseH * scale));

    if (auto registered = m_registry.getSpec(resolvedName);
        registered && registered->fixedWidth > 0 && registered->fixedHeight > 0) {
        w = (int)registered->fixedWidth;
        h = (int)registered->fixedHeight;
    }

    if (auto fs = m_fixedSizes.find(resolvedName); fs != m_fixedSizes.end()) {
        w = std::max(1, fs->second.first);
        h = std::max(1, fs->second.second);
    }

    auto spec = m_registry.getSpec(resolvedName).value_or(defaultSpec(expectedMipmapped(resolvedName)));
    spec.mipmapped = expectedMipmapped(resolvedName);
    const int sampleCount = expectedSampleCount(resolvedName);
    id<MTLTexture> tex = (sampleCount > 1)
        ? makeMultisampleTexture(m_device, w, h, sampleCount, spec.pixelFormat)
        : makeTexture(m_device, w, h, spec);
    m_textures.emplace(resolvedName, tex);
    trackLifetimeTexture(resolvedName, tex, false);
    if (auto authored = m_authoredSizes.find(resolvedName); authored != m_authoredSizes.end()) {
        m_authoredSizesByTexture[(__bridge const void*)tex] = authored->second;
    }
    return tex;
}

id<MTLTexture> RenderTargetPool::ensureResolveTextureForResolvedName(const std::string& resolvedName) {
    const int sampleCount = expectedSampleCount(resolvedName);
    if (sampleCount <= 1) {
        // Non-MSAA RTs: the "resolve" texture IS the render target.
        return ensureTextureForResolvedName(resolvedName);
    }
    if (auto it = m_resolveTextures.find(resolvedName); it != m_resolveTextures.end()) return it->second;

    // Ensure the MSAA texture exists so we know the dimensions.
    id<MTLTexture> msaa = ensureTextureForResolvedName(resolvedName);
    if (!msaa) return nil;
    auto resolveSpec = m_registry.getSpec(resolvedName).value_or(defaultSpec(false));
    resolveSpec.mipmapped = false;
    resolveSpec.sampleCount = 1;
    id<MTLTexture> resolveTex = makeTexture(m_device, (int)msaa.width, (int)msaa.height, resolveSpec);
    m_resolveTextures.emplace(resolvedName, resolveTex);
    trackLifetimeTexture(resolvedName, resolveTex, false, true);
    if (auto authored = m_authoredSizes.find(resolvedName); authored != m_authoredSizes.end()) {
        m_authoredSizesByTexture[(__bridge const void*)resolveTex] = authored->second;
    }
    return resolveTex;
}

id<MTLTexture> RenderTargetPool::getTexture(const std::string& name) {
    const std::string& resolved = resolveNameCached(name);
    return ensureTextureForResolvedName(resolved);
}

id<MTLTexture> RenderTargetPool::getTransientTexture(const std::string& name) {
    if (!m_transientReuseEnabled) return getTexture(name);
    const std::string& resolved = resolveNameCached(name);
    if (auto it = m_textures.find(resolved); it != m_textures.end()) {
        m_activeTransientNames.insert(resolved);
        return it->second;
    }
    for (auto it = m_transientFreeTextures.begin(); it != m_transientFreeTextures.end(); ++it) {
        if (!textureMatchesResolvedName(it->texture, resolved)) continue;
        id<MTLTexture> texture = it->texture;
        const size_t allocatedBytes = it->allocatedBytes;
        m_transientFreeAllocatedBytes = allocatedBytes > m_transientFreeAllocatedBytes
            ? 0
            : m_transientFreeAllocatedBytes - allocatedBytes;
        m_transientFreeTextures.erase(it);
        m_textures.emplace(resolved, texture);
        m_activeTransientNames.insert(resolved);
        if (auto authored = m_authoredSizes.find(resolved); authored != m_authoredSizes.end()) {
            m_authoredSizesByTexture[(__bridge const void*)texture] = authored->second;
        }
        trackLifetimeTexture(resolved, texture, false);
        noteTransientReuse(allocatedBytes);
        return texture;
    }
    id<MTLTexture> texture = ensureTextureForResolvedName(resolved);
    if (texture) {
        m_activeTransientNames.insert(resolved);
        noteTransientAllocation(transientTextureAllocatedBytes(texture));
    }
    return texture;
}

void RenderTargetPool::releaseTransientTexture(const std::string& name) {
    if (!m_transientReuseEnabled || name.empty()) return;
    const std::string& resolved = resolveNameCached(name);
    if (!m_activeTransientNames.erase(resolved)) return;
    const auto it = m_textures.find(resolved);
    if (it == m_textures.end() || !it->second) return;
    id<MTLTexture> texture = it->second;
    m_textures.erase(it);
    if (auto resolveIt = m_resolveTextures.find(resolved);
        resolveIt != m_resolveTextures.end()) {
        if (resolveIt->second) {
            m_lifetimeNameByTexture.erase(
                (__bridge const void*)resolveIt->second);
        }
        m_resolveTextures.erase(resolveIt);
    }
    m_authoredSizesByTexture.erase((__bridge const void*)texture);
    const size_t allocatedBytes = transientTextureAllocatedBytes(texture);
    const auto limits = currentTransientLimits();

    // An individually oversized resource must not flush a useful smaller
    // cache before being rejected itself. Drop it directly; aggregate
    // overages continue to use oldest-first eviction below.
    if (limits.maxCount == 0 || allocatedBytes > limits.maxBytes) {
        m_lifetimeNameByTexture.erase((__bridge const void*)texture);
        m_transientUncachedReleaseCount = Detail::saturatingAdd(
            m_transientUncachedReleaseCount, 1);
        m_transientUncachedReleaseAllocatedBytes = Detail::saturatingAdd(
            m_transientUncachedReleaseAllocatedBytes, allocatedBytes);
        // WARN intentionally defers its cache walk until the next release.
        // Rejecting an oversized new entry must preserve an old cache that is
        // already within limits, while still shrinking an old cache that was
        // above the newly tightened budget.
        (void)trimTransientFreeTextures(limits, false);
        return;
    }
    m_transientFreeTextures.push_back({texture, allocatedBytes});
    m_transientFreeAllocatedBytes = Detail::saturatingAdd(
        m_transientFreeAllocatedBytes, allocatedBytes);
    (void)trimTransientFreeTextures(limits, false);
}

id<MTLTexture> RenderTargetPool::getResolveTexture(const std::string& name) {
    const std::string& resolved = resolveNameCached(name);
    return ensureResolveTextureForResolvedName(resolved);
}

int RenderTargetPool::getSampleCount(const std::string& name) const {
    const std::string& resolved = resolveNameCached(name);
    return expectedSampleCount(resolved);
}

void RenderTargetPool::trackLifetimeTexture(const std::string& resolvedName,
                                            id<MTLTexture> texture,
                                            bool external,
                                            bool resolveTexture) {
    if (!m_lifetimeStatsEnabled || !texture) return;
    std::string observationName = resolvedName;
    if (resolveTexture) observationName += "#resolve";
    m_lifetimeNameByTexture[(__bridge const void*)texture] = observationName;
    auto& observation = m_lifetimeObservations[observationName];
    observation.estimatedBytes = estimateTextureBytes(texture);
    observation.external = observation.external || external;
    if (external) m_externalTextureNames.insert(observationName);
}

void RenderTargetPool::finalizeLifetimeFrame() {
    if (!m_lifetimeStatsEnabled ||
        m_lifetimeCurrentFrame == std::numeric_limits<uint64_t>::max()) return;
    for (auto& [name, observation] : m_lifetimeObservations) {
        (void)name;
        if (!observation.touchedThisFrame) continue;
        observation.accessFrames++;
        observation.firstSeenFrame = std::min(observation.firstSeenFrame, m_lifetimeCurrentFrame);
        observation.lastSeenFrame = std::max(observation.lastSeenFrame, m_lifetimeCurrentFrame);
        if (observation.readThisFrame) observation.readFrames++;
        if (observation.writeThisFrame) observation.writeFrames++;
        if (observation.firstAccessWasRead) observation.readBeforeWriteFrames++;
        if (observation.firstWriteThisFrame != std::numeric_limits<uint32_t>::max()) {
            observation.minFirstWrite = std::min(observation.minFirstWrite,
                                                 observation.firstWriteThisFrame);
            observation.maxFirstWrite = std::max(observation.maxFirstWrite,
                                                 observation.firstWriteThisFrame);
        }
        if (observation.readThisFrame) {
            observation.minLastRead = std::min(observation.minLastRead,
                                               observation.lastReadThisFrame);
            observation.maxLastRead = std::max(observation.maxLastRead,
                                               observation.lastReadThisFrame);
        }
        observation.touchedThisFrame = false;
        observation.readThisFrame = false;
        observation.writeThisFrame = false;
        observation.firstAccessWasRead = false;
        observation.firstWriteThisFrame = std::numeric_limits<uint32_t>::max();
        observation.lastReadThisFrame = 0;
    }
}

void RenderTargetPool::emitLifetimeReport() const {
    struct ReportRow {
        const std::string* name = nullptr;
        const LifetimeObservation* observation = nullptr;
    };
    std::vector<ReportRow> rows;
    uint64_t totalBytes = 0;
    uint64_t sameFrameOverwriteBytes = 0;
    for (const auto& [name, observation] : m_lifetimeObservations) {
        if (observation.accessFrames == 0) continue;
        rows.push_back(ReportRow{&name, &observation});
        totalBytes += observation.estimatedBytes;
        if (!observation.external && observation.readBeforeWriteFrames == 0 &&
            observation.writeFrames == observation.accessFrames) {
            sameFrameOverwriteBytes += observation.estimatedBytes;
        }
    }
    std::sort(rows.begin(), rows.end(), [](const ReportRow& a, const ReportRow& b) {
        if (a.observation->estimatedBytes != b.observation->estimatedBytes) {
            return a.observation->estimatedBytes > b.observation->estimatedBytes;
        }
        return *a.name < *b.name;
    });
    std::fprintf(stderr,
                 "[RTLifetime] frame=%llu accessed=%zu logicalMiB=%.2f "
                 "sameFrameOverwriteMiB=%.2f\n",
                 static_cast<unsigned long long>(m_lifetimeCurrentFrame), rows.size(),
                 static_cast<double>(totalBytes) / (1024.0 * 1024.0),
                 static_cast<double>(sameFrameOverwriteBytes) / (1024.0 * 1024.0));
    for (const ReportRow& row : rows) {
        const LifetimeObservation& observation = *row.observation;
        const auto specName = row.name->ends_with("#resolve")
            ? row.name->substr(0, row.name->size() - 8)
            : *row.name;
        const auto spec = m_registry.getSpec(specName);
        const char* lifetime = "scene";
        if (spec) {
            using SceneRuntime::RenderTargetLifetimeClass;
            switch (spec->lifetimeClass) {
                case RenderTargetLifetimeClass::Frame: lifetime = "frame"; break;
                case RenderTargetLifetimeClass::Pass: lifetime = "pass"; break;
                case RenderTargetLifetimeClass::History: lifetime = "history"; break;
                case RenderTargetLifetimeClass::Scene: default: lifetime = "scene"; break;
            }
        }
        const long long minFirstWrite =
            observation.minFirstWrite == std::numeric_limits<uint32_t>::max()
                ? -1 : static_cast<long long>(observation.minFirstWrite);
        const long long minLastRead =
            observation.minLastRead == std::numeric_limits<uint32_t>::max()
                ? -1 : static_cast<long long>(observation.minLastRead);
        std::fprintf(stderr,
                     "[RTLifetime] name=%s bytes=%llu frames=%llu reads=%llu writes=%llu "
                     "readBeforeWrite=%llu firstWrite=%lld..%u lastRead=%lld..%u "
                     "external=%d declared=%s\n",
                     row.name->c_str(),
                     static_cast<unsigned long long>(observation.estimatedBytes),
                     static_cast<unsigned long long>(observation.accessFrames),
                     static_cast<unsigned long long>(observation.totalReads),
                     static_cast<unsigned long long>(observation.totalWrites),
                     static_cast<unsigned long long>(observation.readBeforeWriteFrames),
                     minFirstWrite, observation.maxFirstWrite,
                     minLastRead, observation.maxLastRead,
                     observation.external ? 1 : 0, lifetime);
    }
}

void RenderTargetPool::beginFrame(uint64_t frameIndex) {
    if (m_transientRecoveryPending) {
        m_transientRecoveryPending = false;
        m_transientRecoveryActive = true;
        m_transientRecoveryFrame = frameIndex;
        m_transientRecoveryAllocationCount = 0;
        m_transientRecoveryAllocationAllocatedBytes = 0;
        m_transientRecoveryReuseCount = 0;
        m_transientRecoveryReuseAllocatedBytes = 0;
    } else if (m_transientRecoveryActive) {
        // A static/conditional first frame may not need any transient RT. Keep
        // the recovery window armed until the first frame that actually
        // allocates or reuses one, rather than logging a misleading zero spike.
        m_transientRecoveryFrame = frameIndex;
    }
    if (!m_lifetimeStatsEnabled) return;
    if (m_lifetimeCurrentFrame != frameIndex) {
        finalizeLifetimeFrame();
        if (!m_lifetimeReportEmitted &&
            m_lifetimeCurrentFrame != std::numeric_limits<uint64_t>::max() &&
            m_lifetimeCurrentFrame >= m_lifetimeReportFrame) {
            emitLifetimeReport();
            m_lifetimeReportEmitted = true;
        }
        m_lifetimeCurrentFrame = frameIndex;
        m_lifetimeAccessOrdinal = 0;
    }
}

void RenderTargetPool::endFrame(uint64_t frameIndex) {
    if (!m_transientRecoveryActive || frameIndex != m_transientRecoveryFrame) return;
    if (m_transientRecoveryAllocationCount == 0 &&
        m_transientRecoveryReuseCount == 0) {
        return;
    }
    const auto cache = transientStats();
    std::fprintf(stderr,
                 "[TransientRT] recoveryFrame=%llu allocations=%zu allocatedMiB=%.3f "
                 "reuses=%zu reusedMiB=%.3f freeCount=%zu freeMiB=%.3f budgetMiB=%.3f\n",
                 static_cast<unsigned long long>(frameIndex),
                 m_transientRecoveryAllocationCount,
                 static_cast<double>(m_transientRecoveryAllocationAllocatedBytes) /
                     static_cast<double>(Detail::kMiB),
                 m_transientRecoveryReuseCount,
                 static_cast<double>(m_transientRecoveryReuseAllocatedBytes) /
                     static_cast<double>(Detail::kMiB),
                 cache.freeCount,
                 static_cast<double>(cache.freeAllocatedBytes) /
                     static_cast<double>(Detail::kMiB),
                 static_cast<double>(cache.budgetAllocatedBytes) /
                     static_cast<double>(Detail::kMiB));
    m_transientRecoveryActive = false;
}

void RenderTargetPool::noteTextureAccess(id<MTLTexture> texture,
                                         const char* stage,
                                         bool write) {
    (void)stage;
    if (!m_lifetimeStatsEnabled || !texture ||
        m_lifetimeCurrentFrame == std::numeric_limits<uint64_t>::max()) return;
    const auto nameIt = m_lifetimeNameByTexture.find((__bridge const void*)texture);
    if (nameIt == m_lifetimeNameByTexture.end()) return;
    auto& observation = m_lifetimeObservations[nameIt->second];
    const uint32_t ordinal = ++m_lifetimeAccessOrdinal;
    if (!observation.touchedThisFrame) {
        observation.touchedThisFrame = true;
        observation.firstAccessWasRead = !write;
    }
    if (write) {
        observation.writeThisFrame = true;
        observation.totalWrites++;
        if (observation.firstWriteThisFrame == std::numeric_limits<uint32_t>::max()) {
            observation.firstWriteThisFrame = ordinal;
        }
    } else {
        observation.readThisFrame = true;
        observation.totalReads++;
        observation.lastReadThisFrame = ordinal;
    }
}

void RenderTargetPool::noteTextureRead(id<MTLTexture> texture, const char* stage) {
    noteTextureAccess(texture, stage, false);
}

void RenderTargetPool::noteTextureWrite(id<MTLTexture> texture, const char* stage) {
    noteTextureAccess(texture, stage, true);
}

TextureMemoryStats RenderTargetPool::memoryStats() const {
    TextureMemoryStats stats;
    std::unordered_set<const void*> seen;
    auto recordUnique = [&](id<MTLTexture> texture, const std::string& name, const std::string& category) -> bool {
        if (!texture) return false;
        const void* key = (__bridge const void*)texture;
        if (!seen.insert(key).second) return false;
        recordTextureMemory(stats, texture, name, category);
        return true;
    };

    for (const auto& [name, texture] : m_textures) {
        if (recordUnique(texture, name, "rt")) {
            stats.renderTargetCount += 1;
        }
    }
    for (const auto& [name, texture] : m_resolveTextures) {
        if (recordUnique(texture, name, "resolve")) {
            stats.resolveTextureCount += 1;
        }
    }
    size_t transientIndex = 0;
    for (const TransientFreeTexture& entry : m_transientFreeTextures) {
        const std::string name = "_transient_free_" + std::to_string(transientIndex++);
        if (recordUnique(entry.texture, name, "rt-transient-free")) {
            stats.renderTargetCount += 1;
        }
    }
    return stats;
}

id<MTLTexture> RenderTargetPool::fullFramebuffer() {
    return getTexture("_rt_FullFrameBuffer");
}

} // namespace Metal
