// SPDX-License-Identifier: Apache-2.0
#include "scene_core/asset_repository.hpp"

#include <filesystem>
#include <sstream>
#include <utility>
#include <vector>

namespace scene_core {

namespace {

[[nodiscard]] std::vector<std::string> components (std::string_view path) {
    const std::string normalized = normalize_asset_path (path);
    std::vector<std::string> result;
    std::size_t start = 0;
    while (start < normalized.size ()) {
        const std::size_t separator = normalized.find ('/', start);
        if (separator == std::string::npos) {
            result.push_back (normalized.substr (start));
            break;
        }
        result.push_back (normalized.substr (start, separator - start));
        start = separator + 1;
    }
    return result;
}

[[nodiscard]] std::string join_from (const std::vector<std::string>& parts, std::size_t start) {
    std::string result;
    for (std::size_t index = start; index < parts.size (); ++index) {
        if (!result.empty ()) {
            result.push_back ('/');
        }
        result.append (parts [index]);
    }
    return result;
}

} // namespace

AssetRepository::AssetRepository (std::shared_ptr<const AssetStore> store, DiagnosticSink* diagnostics) :
    store_ (std::move (store)),
    diagnostics_ (diagnostics) {
    if (!store_) {
        throw Error (ErrorCode::invalid_path, "asset repository requires a store");
    }
}

ByteAsset AssetRepository::load (std::string_view path) const {
    return store_->load (normalize_asset_path (path));
}

std::string AssetRepository::read_text (std::string_view path) const {
    const std::string normalized = normalize_asset_path (path);
    if (store_->contains (normalized)) {
        return store_->load (normalized).text ();
    }

    const auto parts = components (normalized);
    if (parts.size () >= 3 && parts [0] == "materials" && parts [1] == "effects") {
        const std::string effect_name =
            parts.size () == 3 ? std::filesystem::path (parts [2]).stem ().string () : parts [2];
        const std::string fallback = "effects/" + effect_name + "/materials/" + join_from (parts, 1);
        if (store_->contains (fallback)) {
            report (diagnostics_, DiagnosticLevel::debug,
                    "resolved packaged effect material " + normalized + " as " + fallback);
            return store_->load (fallback).text ();
        }
    }

    return store_->load (normalized).text ();
}

ByteAsset AssetRepository::texture (std::string_view name) const {
    const std::string normalized = normalize_asset_path (name);
    return store_->load ("materials/" + normalized + ".tex");
}

std::string AssetRepository::shader (std::string_view name) const {
    const std::string normalized = normalize_asset_path (name);
    const auto parts = components (normalized);

    if (parts.size () >= 4 && parts [0] == "workshop") {
        const std::string compatibility = "zcompat/scene/shaders/" + parts [1] + "/" + parts.back ();
        if (store_->contains (compatibility)) {
            report (diagnostics_, DiagnosticLevel::info,
                    "using compatibility shader " + compatibility + " for " + normalized);
            return store_->load (compatibility).text ();
        }
    }

    const std::string regular = "shaders/" + normalized;
    if (store_->contains (regular)) {
        return store_->load (regular).text ();
    }

    if (parts.size () >= 2 && parts [0] == "effects") {
        const std::string effect_name =
            parts.size () == 2 ? std::filesystem::path (parts [1]).stem ().string () : parts [1];
        const std::string fallback = "effects/" + effect_name + "/shaders/" + normalized;
        if (store_->contains (fallback)) {
            report (diagnostics_, DiagnosticLevel::debug,
                    "resolved packaged effect shader " + normalized + " as " + fallback);
            return store_->load (fallback).text ();
        }
    }

    return store_->load (regular).text ();
}

std::string AssetRepository::shader_with_extension (std::string_view name, std::string_view extension) const {
    std::filesystem::path path (normalize_asset_path (name));
    path.replace_extension (std::string (extension));
    return shader (path.generic_string ());
}

std::string AssetRepository::vertex_shader (std::string_view name) const {
    return shader_with_extension (name, ".vert");
}

std::string AssetRepository::fragment_shader (std::string_view name) const {
    return shader_with_extension (name, ".frag");
}

std::string AssetRepository::include_shader (std::string_view name) const {
    return shader_with_extension (name, ".h");
}

std::optional<std::filesystem::path> AssetRepository::physical_path (std::string_view path) const {
    return store_->physical_path (normalize_asset_path (path));
}

} // namespace scene_core
