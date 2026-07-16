// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Assets::Detail {

enum class VideoResourceIdentityDomain : std::uint8_t {
    MetalObject = 0,
    IoSurface,
    CvPixelBuffer,
    CvMetalTextureCache,
    External,
};

// The Objective-C++ adapter supplies an opaque allocation identity. Plain
// Metal textures can use their object identity; CV/IOSurface-backed resources
// should use the same backing-allocation identity and subresource for every
// alias that shares physical bytes. A distinct subresource is appropriate only
// when it owns bytes independently. The domain prevents an unrelated Metal
// pointer, IOSurfaceID, or CoreVideo pointer with the same numeric value from
// aliasing accidentally.
struct VideoResourceKey {
    std::uint64_t allocationIdentity = 0;
    std::uint32_t subresource = 0;
    VideoResourceIdentityDomain domain =
        VideoResourceIdentityDomain::MetalObject;

    [[nodiscard]] bool valid() const noexcept {
        return allocationIdentity != 0;
    }

    friend bool operator==(const VideoResourceKey& lhs,
                           const VideoResourceKey& rhs) noexcept {
        return lhs.allocationIdentity == rhs.allocationIdentity &&
               lhs.subresource == rhs.subresource &&
               lhs.domain == rhs.domain;
    }

    friend bool operator<(const VideoResourceKey& lhs,
                          const VideoResourceKey& rhs) noexcept {
        if (lhs.domain != rhs.domain) {
            return static_cast<std::uint8_t>(lhs.domain) <
                   static_cast<std::uint8_t>(rhs.domain);
        }
        if (lhs.allocationIdentity != rhs.allocationIdentity) {
            return lhs.allocationIdentity < rhs.allocationIdentity;
        }
        return lhs.subresource < rhs.subresource;
    }
};

enum class VideoResourceKind : std::uint8_t {
    MetalTexture = 0,
    CvPlane,
    PixelBuffer,
    CvCacheObject,
};

enum class VideoResourceRole : std::uint8_t {
    Current = 0, // conversion output retained by an in-flight command buffer
    Last,        // currently published/visible frame
    Pending,     // spare conversion target
    DecoderSurface,
    YPlaneView,
    UVPlaneView,
    PixelBuffer,
    CvCache,
};

using VideoResourceRoleMask = std::uint32_t;

[[nodiscard]] inline constexpr VideoResourceRoleMask videoResourceRoleBit(
    VideoResourceRole role) noexcept {
    return VideoResourceRoleMask{1} << static_cast<std::uint8_t>(role);
}

[[nodiscard]] inline constexpr bool videoResourceHasRole(
    VideoResourceRoleMask mask,
    VideoResourceRole role) noexcept {
    return (mask & videoResourceRoleBit(role)) != 0;
}

struct VideoResourceDescriptor {
    VideoResourceKey key;
    VideoResourceKind kind = VideoResourceKind::MetalTexture;
    std::size_t estimatedBytes = 0;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t depth = 1;
    std::string pixelFormat;

    [[nodiscard]] bool valid() const noexcept { return key.valid(); }
};

[[nodiscard]] inline bool equivalentVideoResourceDescriptors(
    const VideoResourceDescriptor& lhs,
    const VideoResourceDescriptor& rhs) noexcept {
    return lhs.key == rhs.key &&
           lhs.kind == rhs.kind &&
           lhs.estimatedBytes == rhs.estimatedBytes &&
           lhs.width == rhs.width &&
           lhs.height == rhs.height &&
           lhs.depth == rhs.depth &&
           lhs.pixelFormat == rhs.pixelFormat;
}

struct VideoResourceObservation {
    VideoResourceDescriptor descriptor;
    VideoResourceRole role = VideoResourceRole::DecoderSurface;
};

// One immutable package describes every role belonging to one video entry at
// one generation. publish() replaces this package atomically, so snapshot()
// cannot combine current from generation N with last/pending from N+1.
struct VideoResourceEntryState {
    std::string name;
    std::uint64_t generation = 0;
    std::optional<VideoResourceDescriptor> current;
    std::optional<VideoResourceDescriptor> last;
    std::optional<VideoResourceDescriptor> pending;
    // Decoder surfaces, Y/UV views, CVPixelBuffers, and cache instances are
    // explicit observations. Multiple observations may intentionally share an
    // IOSurface key: the allocation carries allocSize while aliases/views use
    // zero bytes, preserving roles without double-accounting the backing.
    std::vector<VideoResourceObservation> observations;
};

struct VideoResourceAlias {
    std::string entryName;
    std::uint64_t generation = 0;
    VideoResourceRole role = VideoResourceRole::Current;

    friend bool operator==(const VideoResourceAlias& lhs,
                           const VideoResourceAlias& rhs) noexcept {
        return lhs.entryName == rhs.entryName &&
               lhs.generation == rhs.generation &&
               lhs.role == rhs.role;
    }
};

struct DeduplicatedVideoResource {
    VideoResourceDescriptor representative;
    // Conflicting observations are never summed. The largest observed value
    // is the conservative single-allocation accounting value.
    std::size_t accountedBytes = 0;
    VideoResourceRoleMask roles = 0;
    std::vector<VideoResourceAlias> aliases;
    bool descriptorConflict = false;
};

struct DeduplicatedVideoResources {
    std::vector<DeduplicatedVideoResource> resources;
    std::size_t totalEstimatedBytes = 0;
    std::size_t invalidResourceDescriptors = 0;
    std::size_t descriptorConflictCount = 0;
    bool totalBytesOverflowed = false;

    [[nodiscard]] const DeduplicatedVideoResource* find(
        VideoResourceKey key) const noexcept {
        const auto it = std::lower_bound(
            resources.begin(), resources.end(), key,
            [](const DeduplicatedVideoResource& resource,
               VideoResourceKey wanted) {
                return resource.representative.key < wanted;
            });
        return it != resources.end() && it->representative.key == key
            ? &*it
            : nullptr;
    }

    [[nodiscard]] bool internallyConsistent() const noexcept {
        std::size_t recomputedBytes = 0;
        std::size_t recomputedConflicts = 0;
        bool recomputedOverflow = false;
        std::optional<VideoResourceKey> previousKey;

        for (const DeduplicatedVideoResource& resource : resources) {
            const VideoResourceKey key = resource.representative.key;
            if (!key.valid() || resource.aliases.empty() || resource.roles == 0) {
                return false;
            }
            if (previousKey.has_value() && !(previousKey.value() < key)) {
                return false;
            }
            previousKey = key;

            VideoResourceRoleMask aliasRoles = 0;
            for (const VideoResourceAlias& alias : resource.aliases) {
                if (alias.entryName.empty()) return false;
                aliasRoles |= videoResourceRoleBit(alias.role);
            }
            if (aliasRoles != resource.roles ||
                resource.accountedBytes < resource.representative.estimatedBytes) {
                return false;
            }

            if (resource.descriptorConflict) ++recomputedConflicts;
            if (std::numeric_limits<std::size_t>::max() - recomputedBytes <
                resource.accountedBytes) {
                recomputedBytes = std::numeric_limits<std::size_t>::max();
                recomputedOverflow = true;
            } else if (!recomputedOverflow) {
                recomputedBytes += resource.accountedBytes;
            }
        }

        return recomputedBytes == totalEstimatedBytes &&
               recomputedConflicts == descriptorConflictCount &&
               recomputedOverflow == totalBytesOverflowed;
    }
};

struct VideoResourceLedgerDiagnostics {
    std::uint64_t rejectedStalePublishes = 0;
    std::uint64_t rejectedStaleErases = 0;
    std::uint64_t rejectedEmptyNames = 0;
    std::size_t tombstones = 0;
};

struct VideoResourceLedgerSnapshot {
    std::uint64_t revision = 0;
    VideoResourceLedgerDiagnostics diagnostics;
    std::unordered_map<std::string, VideoResourceEntryState> entries;

    [[nodiscard]] bool internallyConsistent() const noexcept {
        for (const auto& [name, entry] : entries) {
            if (name.empty() || entry.name != name) return false;
        }
        return deduplicatedResources().internallyConsistent();
    }

    [[nodiscard]] DeduplicatedVideoResources deduplicatedResources() const {
        struct WorkingResource {
            DeduplicatedVideoResource result;
        };

        std::map<VideoResourceKey, WorkingResource> working;
        DeduplicatedVideoResources output;

        // unordered_map iteration is deliberately normalized so the selected
        // representative and alias order are reproducible across processes.
        std::vector<const VideoResourceEntryState*> orderedEntries;
        orderedEntries.reserve(entries.size());
        for (const auto& [name, entry] : entries) {
            (void)name;
            orderedEntries.push_back(&entry);
        }
        std::sort(orderedEntries.begin(), orderedEntries.end(),
                  [](const VideoResourceEntryState* lhs,
                     const VideoResourceEntryState* rhs) {
                      return lhs->name < rhs->name;
                  });

        auto add = [&](const VideoResourceEntryState& entry,
                       const VideoResourceDescriptor& descriptor,
                       VideoResourceRole role) {
            if (!descriptor.valid()) {
                ++output.invalidResourceDescriptors;
                return;
            }

            auto [it, inserted] = working.try_emplace(descriptor.key);
            DeduplicatedVideoResource& resource = it->second.result;
            if (inserted) {
                resource.representative = descriptor;
                resource.accountedBytes = descriptor.estimatedBytes;
            } else {
                // Zero-byte observations describe views/aliases or opaque
                // cache objects. They intentionally may carry different view
                // metadata for the same physical allocation and therefore do
                // not conflict with the allocation descriptor. Two non-zero
                // physical observations must agree or are diagnosed.
                if (resource.representative.estimatedBytes > 0 &&
                    descriptor.estimatedBytes > 0 &&
                    !equivalentVideoResourceDescriptors(
                        resource.representative, descriptor)) {
                    resource.descriptorConflict = true;
                }
                if (descriptor.estimatedBytes >
                    resource.representative.estimatedBytes) {
                    resource.representative = descriptor;
                }
                resource.accountedBytes =
                    std::max(resource.accountedBytes, descriptor.estimatedBytes);
            }

            resource.roles |= videoResourceRoleBit(role);
            VideoResourceAlias alias{entry.name, entry.generation, role};
            if (std::find(resource.aliases.begin(), resource.aliases.end(), alias) ==
                resource.aliases.end()) {
                resource.aliases.push_back(std::move(alias));
            }
        };

        for (const VideoResourceEntryState* entry : orderedEntries) {
            if (entry->current) add(*entry, *entry->current, VideoResourceRole::Current);
            if (entry->last) add(*entry, *entry->last, VideoResourceRole::Last);
            if (entry->pending) add(*entry, *entry->pending, VideoResourceRole::Pending);
            for (const VideoResourceObservation& observation :
                 entry->observations) {
                add(*entry, observation.descriptor, observation.role);
            }
        }

        output.resources.reserve(working.size());
        for (auto& [key, value] : working) {
            (void)key;
            DeduplicatedVideoResource& resource = value.result;
            std::sort(resource.aliases.begin(), resource.aliases.end(),
                      [](const VideoResourceAlias& lhs,
                         const VideoResourceAlias& rhs) {
                          if (lhs.entryName != rhs.entryName) {
                              return lhs.entryName < rhs.entryName;
                          }
                          if (lhs.generation != rhs.generation) {
                              return lhs.generation < rhs.generation;
                          }
                          return static_cast<std::uint8_t>(lhs.role) <
                                 static_cast<std::uint8_t>(rhs.role);
                      });
            if (resource.descriptorConflict) ++output.descriptorConflictCount;
            if (std::numeric_limits<std::size_t>::max() -
                    output.totalEstimatedBytes < resource.accountedBytes) {
                output.totalEstimatedBytes =
                    std::numeric_limits<std::size_t>::max();
                output.totalBytesOverflowed = true;
            } else if (!output.totalBytesOverflowed) {
                output.totalEstimatedBytes += resource.accountedBytes;
            }
            output.resources.push_back(std::move(resource));
        }
        return output;
    }
};

// Thread-safe publication ledger. A tombstone preserves the latest generation
// after erase(), preventing a delayed completion from resurrecting an older
// entry. Equal-generation replacement is allowed while an entry is present;
// callers with multiple concurrent producers should assign monotonically
// increasing generations to define their desired publication order.
class VideoResourceLedger {
public:
    VideoResourceLedger() = default;
    VideoResourceLedger(const VideoResourceLedger&) = delete;
    VideoResourceLedger& operator=(const VideoResourceLedger&) = delete;

    [[nodiscard]] bool publish(VideoResourceEntryState state) {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (state.name.empty()) {
            ++m_diagnostics.rejectedEmptyNames;
            return false;
        }

        const std::string name = state.name;
        auto [it, inserted] = m_slots.try_emplace(name);
        EntrySlot& slot = it->second;
        if (!inserted &&
            (state.generation < slot.generation ||
             (state.generation == slot.generation && !slot.present))) {
            ++m_diagnostics.rejectedStalePublishes;
            return false;
        }

        slot.generation = state.generation;
        slot.present = true;
        slot.state = std::move(state);
        ++m_revision;
        return true;
    }

    [[nodiscard]] bool erase(std::string_view name,
                             std::uint64_t generation) {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (name.empty()) {
            ++m_diagnostics.rejectedEmptyNames;
            return false;
        }

        auto [it, inserted] = m_slots.try_emplace(std::string(name));
        EntrySlot& slot = it->second;
        if (!inserted && generation < slot.generation) {
            ++m_diagnostics.rejectedStaleErases;
            return false;
        }
        if (!inserted && generation == slot.generation && !slot.present) {
            return true; // idempotent erase
        }

        slot.generation = generation;
        slot.present = false;
        slot.state = {};
        ++m_revision;
        return true;
    }

    [[nodiscard]] VideoResourceLedgerSnapshot snapshot() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        VideoResourceLedgerSnapshot result;
        result.revision = m_revision;
        result.diagnostics = m_diagnostics;
        result.entries.reserve(m_slots.size());
        for (const auto& [name, slot] : m_slots) {
            if (slot.present) {
                result.entries.emplace(name, slot.state);
            } else {
                ++result.diagnostics.tombstones;
            }
        }
        return result;
    }

private:
    struct EntrySlot {
        std::uint64_t generation = 0;
        bool present = false;
        VideoResourceEntryState state;
    };

    mutable std::mutex m_mutex;
    std::uint64_t m_revision = 0;
    VideoResourceLedgerDiagnostics m_diagnostics;
    std::unordered_map<std::string, EntrySlot> m_slots;
};

} // namespace Assets::Detail
