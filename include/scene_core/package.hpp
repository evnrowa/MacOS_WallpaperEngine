// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scene_core/asset_store.hpp"
#include "scene_core/byte_reader.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace scene_core {

struct PackageLimits final {
    std::size_t maximum_files = 1'000'000;
    std::size_t maximum_filename_bytes = 16U * 1024U;
};

struct PackageEntry final {
    std::string name;
    std::uint32_t relative_offset = 0;
    std::uint32_t length = 0;
};

class PackageArchive final {
  public:
    [[nodiscard]] static std::shared_ptr<PackageArchive> parse (std::shared_ptr<const std::vector<std::byte>> bytes,
                                                                PackageLimits limits = {});

    [[nodiscard]] const std::string& version () const noexcept {
        return version_;
    }

    [[nodiscard]] const std::vector<PackageEntry>& entries () const noexcept {
        return entries_;
    }

    [[nodiscard]] bool contains (std::string_view path) const noexcept;
    [[nodiscard]] ByteAsset load (std::string_view path) const;

  private:
    std::shared_ptr<const std::vector<std::byte>> bytes_;
    std::string version_;
    std::size_t payload_offset_ = 0;
    std::vector<PackageEntry> entries_;
    std::unordered_map<std::string, std::size_t> index_;
};

class PackageStore final : public AssetStore {
  public:
    explicit PackageStore (std::shared_ptr<const PackageArchive> archive) : archive_ (std::move (archive)) {}

    [[nodiscard]] ByteAsset load (std::string_view path) const override;
    [[nodiscard]] bool contains (std::string_view path) const noexcept override;

  private:
    std::shared_ptr<const PackageArchive> archive_;
};

} // namespace scene_core
