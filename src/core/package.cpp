// SPDX-License-Identifier: Apache-2.0
#include "scene_core/package.hpp"

#include <limits>
#include <utility>

namespace scene_core {

std::shared_ptr<PackageArchive> PackageArchive::parse (std::shared_ptr<const std::vector<std::byte>> bytes,
                                                       PackageLimits limits) {
    if (!bytes) {
        throw Error (ErrorCode::malformed_data, "cannot parse a package from null storage");
    }

    ByteReader reader (std::span<const std::byte> (*bytes), "package");
    std::string version = reader.read_sized_string (64);
    if (!version.starts_with ("PKGV")) {
        throw Error (ErrorCode::unsupported, "unsupported package header: " + version, {}, 0);
    }

    const std::size_t file_count = reader.read_u32_le ();
    if (file_count > limits.maximum_files) {
        throw Error (ErrorCode::resource_limit, "package file count exceeds configured limit", {},
                     reader.position () - 4);
    }

    auto archive = std::shared_ptr<PackageArchive> (new PackageArchive ());
    archive->bytes_ = std::move (bytes);
    archive->version_ = std::move (version);
    archive->entries_.reserve (file_count);
    archive->index_.reserve (file_count);

    for (std::size_t index = 0; index < file_count; ++index) {
        const std::string raw_name = reader.read_sized_string (limits.maximum_filename_bytes);
        if (!raw_name.empty () && (raw_name.front () == '/' || raw_name.front () == '\\')) {
            throw Error (ErrorCode::invalid_path, "package entry name must be relative: " + raw_name, {},
                         reader.position ());
        }
        std::string name = normalize_asset_path (raw_name);
        PackageEntry entry {std::move (name), reader.read_u32_le (), reader.read_u32_le ()};
        if (archive->index_.contains (entry.name)) {
            throw Error (ErrorCode::malformed_data, "duplicate package entry: " + entry.name, {}, reader.position ());
        }
        archive->index_.emplace (entry.name, archive->entries_.size ());
        archive->entries_.push_back (std::move (entry));
    }

    archive->payload_offset_ = reader.position ();
    const std::size_t payload_size = archive->bytes_->size () - archive->payload_offset_;
    for (const auto& entry : archive->entries_) {
        const std::size_t offset = entry.relative_offset;
        const std::size_t length = entry.length;
        if (offset > payload_size || length > payload_size - offset) {
            throw Error (ErrorCode::malformed_data, "package entry points outside payload: " + entry.name, {},
                         archive->payload_offset_);
        }
    }

    return archive;
}

bool PackageArchive::contains (std::string_view path) const noexcept {
    try {
        return index_.contains (normalize_asset_path (path));
    } catch (...) {
        return false;
    }
}

ByteAsset PackageArchive::load (std::string_view path) const {
    const std::string normalized = normalize_asset_path (path);
    const auto iterator = index_.find (normalized);
    if (iterator == index_.end ()) {
        throw Error (ErrorCode::not_found, "package entry not found: " + normalized, normalized);
    }
    const auto& entry = entries_.at (iterator->second);
    return {bytes_, payload_offset_ + entry.relative_offset, entry.length};
}

ByteAsset PackageStore::load (std::string_view path) const {
    if (!archive_) {
        throw Error (ErrorCode::malformed_data, "package store has no archive");
    }
    return archive_->load (path);
}

bool PackageStore::contains (std::string_view path) const noexcept {
    return archive_ && archive_->contains (path);
}

} // namespace scene_core
