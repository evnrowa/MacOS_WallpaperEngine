#import "PuppetEffectCompactAtlas.h"

#import <Foundation/Foundation.h>

#include <algorithm>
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
    if (pixels > std::numeric_limits<uint64_t>::max() / bpp) return 0;
    return pixels * bpp;
}

std::string requestKey(const PuppetEffectCompactAtlasRequest& request) {
    std::vector<PuppetEffectCompactAuxSpec> auxiliary = request.auxiliary;
    std::sort(auxiliary.begin(), auxiliary.end(), [](const auto& lhs,
                                                     const auto& rhs) {
        if (lhs.name != rhs.name) return lhs.name < rhs.name;
        if (lhs.width != rhs.width) return lhs.width < rhs.width;
        return lhs.height < rhs.height;
    });
    std::string key = std::to_string(request.objectId) + ":" +
        request.planIdentitySha256 + ":" +
        std::to_string(request.width) + "x" +
        std::to_string(request.height) + ":" +
        std::to_string(static_cast<uint64_t>(request.pixelFormat));
    for (const auto& spec : auxiliary) {
        key += ":aux=" + spec.name + "@" +
            std::to_string(spec.width) + "x" +
            std::to_string(spec.height);
    }
    return key;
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

id<MTLTexture> PuppetEffectCompactAtlasResources::auxiliaryTexture(
    const std::string& name) const noexcept {
    const auto found = std::find_if(
        auxiliary.begin(), auxiliary.end(),
        [&](const auto& item) { return item.first == name; });
    return found == auxiliary.end() ? nil : found->second;
}

struct PuppetEffectCompactAtlas::Impl {
    id<MTLDevice> device = nil;
    std::unordered_map<int, PuppetEffectCompactAtlasResources> entries;
    PuppetEffectCompactAtlasLedger ledger;
};

PuppetEffectCompactAtlas::PuppetEffectCompactAtlas(id<MTLDevice> device)
    : m_impl(std::make_unique<Impl>()) {
    m_impl->device = device;
}

PuppetEffectCompactAtlas::~PuppetEffectCompactAtlas() = default;

const PuppetEffectCompactAtlasResources* PuppetEffectCompactAtlas::acquire(
    const PuppetEffectCompactAtlasRequest& request,
    std::string* failureDetail) {
    if (failureDetail) failureDetail->clear();
    if (!m_impl || !m_impl->device || request.objectId < 0 ||
        request.planIdentitySha256.size() != 64 || request.width == 0 ||
        request.height == 0 || request.pixelFormat == MTLPixelFormatInvalid ||
        bytesPerPixel(request.pixelFormat) == 0) {
        if (m_impl) ++m_impl->ledger.allocationFailures;
        if (failureDetail) *failureDetail = "invalid compact atlas request";
        return nullptr;
    }
    const std::string key = requestKey(request);
    if (const auto found = m_impl->entries.find(request.objectId);
        found != m_impl->entries.end() && found->second.key == key) {
        return &found->second;
    }

    PuppetEffectCompactAtlasResources candidate;
    candidate.key = key;
    candidate.epoch = ++m_impl->ledger.epoch;
    candidate.ping = makeTexture(
        m_impl->device, request.width, request.height, request.pixelFormat,
        [NSString stringWithFormat:@"puec/%d/ping", request.objectId]);
    candidate.pong = makeTexture(
        m_impl->device, request.width, request.height, request.pixelFormat,
        [NSString stringWithFormat:@"puec/%d/pong", request.objectId]);
    if (!candidate.ping || !candidate.pong) {
        ++m_impl->ledger.allocationFailures;
        if (failureDetail) *failureDetail = "main ping/pong allocation failed";
        return nullptr;
    }
    candidate.auxiliary.reserve(request.auxiliary.size());
    for (const auto& spec : request.auxiliary) {
        if (spec.name.empty() || spec.width == 0 || spec.height == 0 ||
            candidate.auxiliaryTexture(spec.name) != nil) {
            ++m_impl->ledger.allocationFailures;
            if (failureDetail) *failureDetail = "invalid auxiliary target spec";
            return nullptr;
        }
        NSString* label = [NSString stringWithFormat:@"puec/%d/aux/%s",
                                                     request.objectId,
                                                     spec.name.c_str()];
        id<MTLTexture> texture = makeTexture(
            m_impl->device, spec.width, spec.height, request.pixelFormat, label);
        if (!texture) {
            ++m_impl->ledger.allocationFailures;
            if (failureDetail) *failureDetail = "auxiliary target allocation failed";
            return nullptr;
        }
        candidate.auxiliary.emplace_back(spec.name, texture);
    }

    ++m_impl->ledger.transactionalRebuilds;
    auto [it, inserted] = m_impl->entries.insert_or_assign(
        request.objectId, std::move(candidate));
    (void)inserted;
    return &it->second;
}

void PuppetEffectCompactAtlas::purgeObject(int objectId) {
    if (!m_impl) return;
    if (m_impl->entries.erase(objectId) != 0) ++m_impl->ledger.purges;
}

void PuppetEffectCompactAtlas::purgeAll() {
    if (!m_impl) return;
    if (!m_impl->entries.empty()) ++m_impl->ledger.purges;
    m_impl->entries.clear();
}

PuppetEffectCompactAtlasLedger PuppetEffectCompactAtlas::ledger() const noexcept {
    if (!m_impl) return {};
    PuppetEffectCompactAtlasLedger value = m_impl->ledger;
    value.cacheEntryCount = static_cast<uint32_t>(m_impl->entries.size());
    for (const auto& [_, entry] : m_impl->entries) {
        if (entry.ping) {
            value.mainBytes += textureBytes(
                static_cast<uint32_t>(entry.ping.width),
                static_cast<uint32_t>(entry.ping.height), entry.ping.pixelFormat);
            ++value.mainTextureCount;
        }
        if (entry.pong) {
            value.mainBytes += textureBytes(
                static_cast<uint32_t>(entry.pong.width),
                static_cast<uint32_t>(entry.pong.height), entry.pong.pixelFormat);
            ++value.mainTextureCount;
        }
        for (const auto& [__, texture] : entry.auxiliary) {
            if (!texture) continue;
            value.auxiliaryBytes += textureBytes(
                static_cast<uint32_t>(texture.width),
                static_cast<uint32_t>(texture.height), texture.pixelFormat);
            ++value.auxiliaryTextureCount;
        }
    }
    value.totalBytes = value.mainBytes + value.auxiliaryBytes;
    return value;
}

}  // namespace Metal
