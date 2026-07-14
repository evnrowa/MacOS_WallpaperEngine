// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

namespace scene_core {

enum class ErrorCode {
    io,
    not_found,
    invalid_path,
    malformed_data,
    unsupported,
    resource_limit,
};

class Error final : public std::runtime_error {
  public:
    Error (ErrorCode code, std::string message, std::filesystem::path path = {}, std::size_t offset = 0) :
        std::runtime_error (std::move (message)),
        code_ (code),
        path_ (std::move (path)),
        offset_ (offset) {}

    [[nodiscard]] ErrorCode code () const noexcept {
        return code_;
    }

    [[nodiscard]] const std::filesystem::path& path () const noexcept {
        return path_;
    }

    [[nodiscard]] std::size_t offset () const noexcept {
        return offset_;
    }

  private:
    ErrorCode code_;
    std::filesystem::path path_;
    std::size_t offset_;
};

} // namespace scene_core
