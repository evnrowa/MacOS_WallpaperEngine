#import "PuppetSparseEffectCache.h"

#import <Foundation/Foundation.h>

#include <limits>
#include <unordered_map>

namespace Metal {
namespace {

uint64_t bytesPerPixel(MTLPixelFormat format) {
    switch (format) {
        case MTLPixelFormatRGBA16Float: return 8;
        case MTLPixelFormatRGBA32Float: return 16;
        case MTLPixelFormatRG16Float: return 4;
        case MTLPixelFormatR16Float: return 2;
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatBGRA8Unorm_sRGB:
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB: return 4;
        case MTLPixelFormatRG8Unorm: return 2;
        case MTLPixelFormatR8Unorm: return 1;
        default: return 0;
    }
}

uint64_t textureBytes(uint32_t width, uint32_t height, MTLPixelFormat format) {
    const uint64_t bpp = bytesPerPixel(format);
    if (width == 0 || height == 0 || bpp == 0) return 0;
    const uint64_t pixels = static_cast<uint64_t>(width) * height;
    return pixels > std::numeric_limits<uint64_t>::max() / bpp
        ? 0
        : pixels * bpp;
}

std::string requestKey(const PuppetSparseEffectCacheRequest& request) {
    return std::to_string(request.objectId) + ":" +
           request.planIdentitySha256 + ":" +
           std::to_string(request.width) + "x" +
           std::to_string(request.height) + ":" +
           std::to_string(static_cast<uint64_t>(request.pixelFormat));
}

id<MTLTexture> makeTexture(id<MTLDevice> device,
                           uint32_t width,
                           uint32_t height,
                           MTLPixelFormat format,
                           NSString* label) {
    if (!device || width == 0 || height == 0 ||
        format == MTLPixelFormatInvalid) {
        return nil;
    }
    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    descriptor.textureType = MTLTextureType2D;
    descriptor.storageMode = MTLStorageModePrivate;
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    texture.label = label;
    return texture;
}

}  // namespace

struct PuppetSparseEffectCache::Impl {
    id<MTLDevice> device = nil;
    std::unordered_map<int, PuppetSparseEffectCacheResources> entries;
    PuppetSparseEffectCacheLedger ledger;
};

PuppetSparseEffectCache::PuppetSparseEffectCache(id<MTLDevice> device)
    : m_impl(std::make_unique<Impl>()) {
    m_impl->device = device;
}

PuppetSparseEffectCache::~PuppetSparseEffectCache() = default;

PuppetSparseEffectCacheResources* PuppetSparseEffectCache::acquire(
    const PuppetSparseEffectCacheRequest& request,
    std::string* failureDetail) {
    if (failureDetail) failureDetail->clear();
    if (!m_impl || !m_impl->device || request.objectId < 0 ||
        request.planIdentitySha256.size() != 64 || request.width == 0 ||
        request.height == 0 || request.pixelFormat == MTLPixelFormatInvalid ||
        bytesPerPixel(request.pixelFormat) == 0 ||
        request.forceAllocationFailure) {
        if (m_impl) ++m_impl->ledger.allocationFailures;
        if (failureDetail) *failureDetail = request.forceAllocationFailure
            ? "injected allocation failure"
            : "invalid sparse cache request";
        return nullptr;
    }
    const std::string key = requestKey(request);
    if (const auto found = m_impl->entries.find(request.objectId);
        found != m_impl->entries.end() && found->second.key == key) {
        return &found->second;
    }

    const uint64_t oneTextureBytes = textureBytes(
        request.width, request.height, request.pixelFormat);
    if (oneTextureBytes == 0 ||
        oneTextureBytes > std::numeric_limits<uint64_t>::max() / 2) {
        ++m_impl->ledger.allocationFailures;
        if (failureDetail) *failureDetail = "persistent_byte_size_overflow";
        return nullptr;
    }
    const uint64_t requestedBytes = oneTextureBytes * 2;
    uint64_t retainedBytes = 0;
    for (const auto& [objectId, entry] : m_impl->entries) {
        if (objectId == request.objectId) continue;
        for (id<MTLTexture> texture : {entry.final, entry.bank1}) {
            if (!texture) continue;
            const uint64_t bytes = textureBytes(
                static_cast<uint32_t>(texture.width),
                static_cast<uint32_t>(texture.height), texture.pixelFormat);
            if (retainedBytes > std::numeric_limits<uint64_t>::max() - bytes) {
                retainedBytes = std::numeric_limits<uint64_t>::max();
                break;
            }
            retainedBytes += bytes;
        }
    }
    const bool entryOverBudget = request.maxEntryBytes == 0 ||
                                 requestedBytes > request.maxEntryBytes;
    const bool totalOverBudget = request.totalByteBudget == 0 ||
        retainedBytes > request.totalByteBudget ||
        requestedBytes > request.totalByteBudget - retainedBytes;
    if (entryOverBudget || totalOverBudget) {
        ++m_impl->ledger.allocationFailures;
        if (failureDetail) {
            *failureDetail = entryOverBudget
                ? "persistent_entry_budget_exceeded"
                : "persistent_total_budget_exceeded";
        }
        return nullptr;
    }

    PuppetSparseEffectCacheResources candidate;
    candidate.key = key;
    candidate.epoch = ++m_impl->ledger.epoch;
    candidate.final = makeTexture(
        m_impl->device, request.width, request.height, request.pixelFormat,
        [NSString stringWithFormat:@"pste/%d/final-bank0", request.objectId]);
    candidate.bank0 = candidate.final;
    candidate.bank1 = makeTexture(
        m_impl->device, request.width, request.height, request.pixelFormat,
        [NSString stringWithFormat:@"pste/%d/scratch-bank1", request.objectId]);
    if (!candidate.bank0 || !candidate.bank1 || !candidate.final) {
        ++m_impl->ledger.allocationFailures;
        if (failureDetail) *failureDetail = "logical final/scratch allocation failed";
        return nullptr;
    }

    ++m_impl->ledger.transactionalRebuilds;
    auto [position, inserted] = m_impl->entries.insert_or_assign(
        request.objectId, std::move(candidate));
    (void)inserted;
    return &position->second;
}

void PuppetSparseEffectCache::purgeObject(int objectId) {
    if (!m_impl) return;
    if (m_impl->entries.erase(objectId) != 0) ++m_impl->ledger.purges;
}

void PuppetSparseEffectCache::purgeAll() {
    if (!m_impl) return;
    if (!m_impl->entries.empty()) ++m_impl->ledger.purges;
    m_impl->entries.clear();
}

PuppetSparseEffectCacheLedger PuppetSparseEffectCache::ledger() const noexcept {
    if (!m_impl) return {};
    PuppetSparseEffectCacheLedger result = m_impl->ledger;
    result.cacheEntryCount = static_cast<uint32_t>(m_impl->entries.size());
    for (const auto& [_, entry] : m_impl->entries) {
        for (id<MTLTexture> texture : {entry.final, entry.bank1}) {
            if (!texture) continue;
            result.textureBytes += textureBytes(
                static_cast<uint32_t>(texture.width),
                static_cast<uint32_t>(texture.height), texture.pixelFormat);
            ++result.textureCount;
        }
    }
    return result;
}

}  // namespace Metal
