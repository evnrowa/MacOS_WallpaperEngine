#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Metal {

struct PuppetEffectCompactAuxSpec {
    std::string name;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct PuppetEffectCompactAtlasRequest {
    int objectId = -1;
    std::string planIdentitySha256;
    uint32_t width = 0;
    uint32_t height = 0;
#ifdef __OBJC__
    MTLPixelFormat pixelFormat = MTLPixelFormatInvalid;
#else
    uint64_t pixelFormat = 0;
#endif
    std::vector<PuppetEffectCompactAuxSpec> auxiliary;
};

struct PuppetEffectCompactAtlasLedger {
    uint64_t epoch = 0;
    uint64_t mainBytes = 0;
    uint64_t auxiliaryBytes = 0;
    uint64_t totalBytes = 0;
    uint32_t mainTextureCount = 0;
    uint32_t auxiliaryTextureCount = 0;
    uint32_t cacheEntryCount = 0;
    uint64_t allocationFailures = 0;
    uint64_t transactionalRebuilds = 0;
    uint64_t purges = 0;
};

#ifdef __OBJC__
struct PuppetEffectCompactAtlasResources {
    std::string key;
    uint64_t epoch = 0;
    id<MTLTexture> ping = nil;
    id<MTLTexture> pong = nil;
    std::vector<std::pair<std::string, id<MTLTexture>>> auxiliary;

    [[nodiscard]] id<MTLTexture> auxiliaryTexture(
        const std::string& name) const noexcept;
};

// Persistent, renderer-owned compact RT cache.  Acquire is transactional: a
// changed key/extent/format is fully allocated before the old entry is
// replaced, so resource failure cannot publish a partial atlas.
class PuppetEffectCompactAtlas {
  public:
    explicit PuppetEffectCompactAtlas(id<MTLDevice> device);
    ~PuppetEffectCompactAtlas();

    PuppetEffectCompactAtlas(const PuppetEffectCompactAtlas&) = delete;
    PuppetEffectCompactAtlas& operator=(const PuppetEffectCompactAtlas&) = delete;

    [[nodiscard]] const PuppetEffectCompactAtlasResources* acquire(
        const PuppetEffectCompactAtlasRequest& request,
        std::string* failureDetail = nullptr);
    void purgeObject(int objectId);
    void purgeAll();
    [[nodiscard]] PuppetEffectCompactAtlasLedger ledger() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
#endif

}  // namespace Metal
