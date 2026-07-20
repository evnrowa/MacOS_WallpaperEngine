#pragma once

#include <cstdint>
#include <memory>
#include <string>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

#include "SceneRuntime/PuppetEffectDirtyTracker.h"

namespace Metal {

struct PuppetSparseEffectCacheRequest {
    static constexpr uint64_t kDefaultMaxEntryBytes =
        112ull * 1024ull * 1024ull;
    static constexpr uint64_t kDefaultTotalBytes =
        128ull * 1024ull * 1024ull;
    int objectId = -1;
    std::string planIdentitySha256;
    uint32_t width = 0;
    uint32_t height = 0;
#ifdef __OBJC__
    MTLPixelFormat pixelFormat = MTLPixelFormatInvalid;
#else
    uint64_t pixelFormat = 0;
#endif
    bool forceAllocationFailure = false;
    uint64_t maxEntryBytes = kDefaultMaxEntryBytes;
    uint64_t totalByteBudget = kDefaultTotalBytes;
};

struct PuppetSparseEffectCacheLedger {
    uint64_t epoch = 0;
    uint64_t textureBytes = 0;
    uint64_t allocationFailures = 0;
    uint64_t transactionalRebuilds = 0;
    uint64_t purges = 0;
    uint32_t textureCount = 0;
    uint32_t cacheEntryCount = 0;
};

#ifdef __OBJC__
struct PuppetSparseEffectCacheResources {
    std::string key;
    uint64_t epoch = 0;
    id<MTLTexture> bank0 = nil;
    id<MTLTexture> bank1 = nil;
    id<MTLTexture> final = nil;
    SceneRuntime::PuppetSparseEffectRuntimeState state;

    [[nodiscard]] id<MTLTexture> bank(uint8_t index) const noexcept {
        return index == 0 ? bank0 : (index == 1 ? bank1 : nil);
    }
};

// Renderer-owned exact logical-coordinate cache. `final` aliases bank0 while
// bank1 is the divergent scratch surface: two full-coordinate textures are
// sufficient because any failed encode invalidates the mutated final before
// the caller executes the complete baseline route. Both surfaces are allocated
// before replacing the previous entry. Runtime generations live beside the
// resources and reset on every key/epoch rebuild.
class PuppetSparseEffectCache {
  public:
    explicit PuppetSparseEffectCache(id<MTLDevice> device);
    ~PuppetSparseEffectCache();

    PuppetSparseEffectCache(const PuppetSparseEffectCache&) = delete;
    PuppetSparseEffectCache& operator=(const PuppetSparseEffectCache&) = delete;

    [[nodiscard]] PuppetSparseEffectCacheResources* acquire(
        const PuppetSparseEffectCacheRequest& request,
        std::string* failureDetail = nullptr);
    void purgeObject(int objectId);
    void purgeAll();
    [[nodiscard]] PuppetSparseEffectCacheLedger ledger() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
#endif

}  // namespace Metal
