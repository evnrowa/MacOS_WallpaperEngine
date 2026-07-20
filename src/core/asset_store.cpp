// SPDX-License-Identifier: Apache-2.0
#include "scene_core/asset_store.hpp"

#include "scene_core/byte_reader.hpp"

#include <algorithm>
#include <cstring>
#include <system_error>
#include <utility>

namespace scene_core {

namespace {

[[nodiscard]] bool component_prefix (const std::filesystem::path& root, const std::filesystem::path& candidate) {
    auto root_part = root.begin ();
    auto candidate_part = candidate.begin ();
    for (; root_part != root.end (); ++root_part, ++candidate_part) {
        if (candidate_part == candidate.end () || *candidate_part != *root_part) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool mount_matches (std::string_view mount, std::string_view path) noexcept {
    return mount.empty () || path == mount ||
           (path.size () > mount.size () && path.starts_with (mount) && path [mount.size ()] == '/');
}

} // namespace

std::span<const std::byte> ByteAsset::bytes () const {
    if (!storage || offset > storage->size () || length > storage->size () - offset) {
        throw Error (ErrorCode::malformed_data, "invalid immutable byte-asset bounds");
    }
    return std::span<const std::byte> (*storage).subspan (offset, length);
}

std::string ByteAsset::text () const {
    const auto view = bytes ();
    return {reinterpret_cast<const char*> (view.data ()), view.size ()};
}

std::string normalize_asset_path (std::string_view input, bool allow_empty) {
    if (input.find ('\0') != std::string_view::npos) {
        throw Error (ErrorCode::invalid_path, "asset path contains a NUL byte");
    }

    std::string portable (input);
    std::replace (portable.begin (), portable.end (), '\\', '/');
    if (portable.size () >= 2 &&
        ((portable [0] >= 'A' && portable [0] <= 'Z') || (portable [0] >= 'a' && portable [0] <= 'z')) &&
        portable [1] == ':') {
        throw Error (ErrorCode::invalid_path, "host-absolute paths are not valid asset paths");
    }

    std::vector<std::string> components;
    std::size_t position = 0;
    while (position < portable.size ()) {
        while (position < portable.size () && portable [position] == '/') {
            ++position;
        }
        const std::size_t start = position;
        while (position < portable.size () && portable [position] != '/') {
            ++position;
        }
        if (position == start) {
            continue;
        }
        std::string component = portable.substr (start, position - start);
        if (component == ".") {
            continue;
        }
        if (component == "..") {
            throw Error (ErrorCode::invalid_path, "asset path traversal is not allowed");
        }
        components.push_back (std::move (component));
    }

    std::string normalized;
    for (const auto& component : components) {
        if (!normalized.empty ()) {
            normalized.push_back ('/');
        }
        normalized.append (component);
    }
    if (normalized.empty () && !allow_empty) {
        throw Error (ErrorCode::invalid_path, "asset path is empty");
    }
    return normalized;
}

std::optional<std::filesystem::path> AssetStore::physical_path (std::string_view) const {
    return std::nullopt;
}

void MemoryStore::put (std::string path, std::vector<std::byte> bytes) {
    path = normalize_asset_path (path);
    auto storage = std::make_shared<const std::vector<std::byte>> (std::move (bytes));
    std::lock_guard lock (mutex_);
    files_.insert_or_assign (std::move (path), std::move (storage));
}

void MemoryStore::put_text (std::string path, std::string_view text) {
    std::vector<std::byte> bytes (text.size ());
    if (!text.empty ()) {
        std::memcpy (bytes.data (), text.data (), text.size ());
    }
    put (std::move (path), std::move (bytes));
}

void MemoryStore::replace (std::map<std::string, std::vector<std::byte>> files) {
    std::map<std::string, std::shared_ptr<const std::vector<std::byte>>> replacement;
    for (auto& [path, bytes] : files) {
        const std::string normalized = normalize_asset_path (path);
        auto storage = std::make_shared<const std::vector<std::byte>> (std::move (bytes));
        if (!replacement.emplace (normalized, std::move (storage)).second) {
            throw Error (ErrorCode::invalid_path,
                         "duplicate normalized memory asset path: " + normalized,
                         normalized);
        }
    }
    std::lock_guard lock (mutex_);
    files_.swap (replacement);
}

void MemoryStore::clear () noexcept {
    std::lock_guard lock (mutex_);
    files_.clear ();
}

std::size_t MemoryStore::size () const noexcept {
    std::lock_guard lock (mutex_);
    return files_.size ();
}

ByteAsset MemoryStore::load (std::string_view path) const {
    const std::string normalized = normalize_asset_path (path);
    std::lock_guard lock (mutex_);
    const auto iterator = files_.find (normalized);
    if (iterator == files_.end ()) {
        throw Error (ErrorCode::not_found, "asset not found: " + normalized, normalized);
    }
    return {iterator->second, 0, iterator->second->size ()};
}

bool MemoryStore::contains (std::string_view path) const noexcept {
    try {
        const std::string normalized = normalize_asset_path (path);
        std::lock_guard lock (mutex_);
        return files_.contains (normalized);
    } catch (...) {
        return false;
    }
}

DirectoryStore::DirectoryStore (std::filesystem::path root, std::size_t maximum_file_size) :
    maximum_file_size_ (maximum_file_size) {
    std::error_code error;
    root_ = std::filesystem::canonical (root, error);
    if (error || !std::filesystem::is_directory (root_)) {
        throw Error (ErrorCode::invalid_path, "directory asset root is not a readable directory", root);
    }
}

std::filesystem::path DirectoryStore::resolve (std::string_view path) const {
    const std::string normalized = normalize_asset_path (path);
    std::error_code error;
    const auto candidate = std::filesystem::weakly_canonical (root_ / normalized, error);
    if (error || !component_prefix (root_, candidate)) {
        throw Error (ErrorCode::invalid_path, "asset path escapes directory store root", normalized);
    }
    if (!std::filesystem::is_regular_file (candidate, error) || error) {
        throw Error (ErrorCode::not_found, "asset is not a regular file", candidate);
    }
    return candidate;
}

ByteAsset DirectoryStore::load (std::string_view path) const {
    const auto resolved = resolve (path);
    auto bytes = read_binary_file (resolved, maximum_file_size_);
    auto storage = std::make_shared<const std::vector<std::byte>> (std::move (bytes));
    return {storage, 0, storage->size ()};
}

bool DirectoryStore::contains (std::string_view path) const noexcept {
    try {
        static_cast<void> (resolve (path));
        return true;
    } catch (...) {
        return false;
    }
}

std::optional<std::filesystem::path> DirectoryStore::physical_path (std::string_view path) const {
    return resolve (path);
}

void OverlayStore::mount (std::string mount_point, std::shared_ptr<AssetStore> store) {
    if (!store) {
        throw Error (ErrorCode::invalid_path, "cannot mount a null asset store");
    }
    mount_point = normalize_asset_path (mount_point, true);
    std::lock_guard lock (mutex_);
    mounts_.push_back (Mount {std::move (mount_point), std::move (store), next_sequence_++});
}

std::vector<OverlayStore::Resolution> OverlayStore::candidates (std::string_view path) const {
    const std::string normalized = normalize_asset_path (path);
    std::vector<Mount> matching;
    {
        std::lock_guard lock (mutex_);
        for (const auto& mount : mounts_) {
            if (mount_matches (mount.point, normalized)) {
                matching.push_back (mount);
            }
        }
    }
    std::sort (matching.begin (), matching.end (), [] (const Mount& left, const Mount& right) {
        if (left.point.size () != right.point.size ()) {
            return left.point.size () > right.point.size ();
        }
        return left.sequence > right.sequence;
    });

    std::vector<Resolution> result;
    result.reserve (matching.size ());
    for (const auto& mount : matching) {
        std::string relative = normalized;
        if (!mount.point.empty ()) {
            relative.erase (0, mount.point.size ());
            if (!relative.empty () && relative.front () == '/') {
                relative.erase (relative.begin ());
            }
        }
        if (!relative.empty ()) {
            result.push_back ({mount.store, std::move (relative)});
        }
    }
    return result;
}

ByteAsset OverlayStore::load (std::string_view path) const {
    const auto normalized = normalize_asset_path (path);
    for (const auto& candidate : candidates (normalized)) {
        if (candidate.store->contains (candidate.relative_path)) {
            return candidate.store->load (candidate.relative_path);
        }
    }
    throw Error (ErrorCode::not_found, "asset not found in mounted stores: " + normalized, normalized);
}

bool OverlayStore::contains (std::string_view path) const noexcept {
    try {
        for (const auto& candidate : candidates (path)) {
            if (candidate.store->contains (candidate.relative_path)) {
                return true;
            }
        }
    } catch (...) {}
    return false;
}

std::optional<std::filesystem::path> OverlayStore::physical_path (std::string_view path) const {
    for (const auto& candidate : candidates (path)) {
        if (!candidate.store->contains (candidate.relative_path)) {
            continue;
        }
        if (auto physical = candidate.store->physical_path (candidate.relative_path)) {
            return physical;
        }
    }
    return std::nullopt;
}

} // namespace scene_core
