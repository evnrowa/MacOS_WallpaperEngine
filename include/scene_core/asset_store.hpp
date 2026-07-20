// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scene_core/errors.hpp"

#include <cstddef>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace scene_core {

struct ByteAsset final {
    std::shared_ptr<const std::vector<std::byte>> storage;
    std::size_t offset = 0;
    std::size_t length = 0;

    [[nodiscard]] std::span<const std::byte> bytes () const;
    [[nodiscard]] std::string text () const;

    [[nodiscard]] bool empty () const noexcept {
        return length == 0;
    }
};

[[nodiscard]] std::string normalize_asset_path (std::string_view input, bool allow_empty = false);

class AssetStore {
  public:
    virtual ~AssetStore () = default;
    [[nodiscard]] virtual ByteAsset load (std::string_view path) const = 0;
    [[nodiscard]] virtual bool contains (std::string_view path) const noexcept = 0;
    [[nodiscard]] virtual std::optional<std::filesystem::path> physical_path (std::string_view path) const;
};

class MemoryStore final : public AssetStore {
  public:
    void put (std::string path, std::vector<std::byte> bytes);
    void put_text (std::string path, std::string_view text);
    // Atomically replace the complete in-memory namespace. Every path is
    // normalized before the single locked swap, so readers observe either the
    // previous complete overlay or the next complete overlay, never a prefix.
    void replace (std::map<std::string, std::vector<std::byte>> files);
    void clear () noexcept;
    [[nodiscard]] std::size_t size () const noexcept;

    [[nodiscard]] ByteAsset load (std::string_view path) const override;
    [[nodiscard]] bool contains (std::string_view path) const noexcept override;

  private:
    mutable std::mutex mutex_;
    std::map<std::string, std::shared_ptr<const std::vector<std::byte>>> files_;
};

class DirectoryStore final : public AssetStore {
  public:
    explicit DirectoryStore (std::filesystem::path root, std::size_t maximum_file_size = 2U * 1024U * 1024U * 1024U);

    [[nodiscard]] ByteAsset load (std::string_view path) const override;
    [[nodiscard]] bool contains (std::string_view path) const noexcept override;
    [[nodiscard]] std::optional<std::filesystem::path> physical_path (std::string_view path) const override;

  private:
    [[nodiscard]] std::filesystem::path resolve (std::string_view path) const;

    std::filesystem::path root_;
    std::size_t maximum_file_size_;
};

class OverlayStore final : public AssetStore {
  public:
    void mount (std::string mount_point, std::shared_ptr<AssetStore> store);

    [[nodiscard]] ByteAsset load (std::string_view path) const override;
    [[nodiscard]] bool contains (std::string_view path) const noexcept override;
    [[nodiscard]] std::optional<std::filesystem::path> physical_path (std::string_view path) const override;

  private:
    struct Mount final {
        std::string point;
        std::shared_ptr<AssetStore> store;
        std::size_t sequence = 0;
    };

    struct Resolution final {
        std::shared_ptr<AssetStore> store;
        std::string relative_path;
    };

    [[nodiscard]] std::vector<Resolution> candidates (std::string_view path) const;

    mutable std::mutex mutex_;
    std::vector<Mount> mounts_;
    std::size_t next_sequence_ = 1;
};

} // namespace scene_core
