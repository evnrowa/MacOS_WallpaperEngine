// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scene_core/asset_store.hpp"
#include "scene_core/diagnostics.hpp"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace scene_core {

class AssetRepository final {
  public:
    explicit AssetRepository (std::shared_ptr<const AssetStore> store, DiagnosticSink* diagnostics = nullptr);

    [[nodiscard]] ByteAsset load (std::string_view path) const;
    [[nodiscard]] std::string read_text (std::string_view path) const;
    [[nodiscard]] ByteAsset texture (std::string_view name) const;
    [[nodiscard]] std::string shader (std::string_view name) const;
    [[nodiscard]] std::string vertex_shader (std::string_view name) const;
    [[nodiscard]] std::string fragment_shader (std::string_view name) const;
    [[nodiscard]] std::string include_shader (std::string_view name) const;
    [[nodiscard]] std::optional<std::filesystem::path> physical_path (std::string_view path) const;

  private:
    [[nodiscard]] std::string shader_with_extension (std::string_view name, std::string_view extension) const;

    std::shared_ptr<const AssetStore> store_;
    DiagnosticSink* diagnostics_ = nullptr;
};

} // namespace scene_core
