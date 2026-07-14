// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace scene_core {

class ByteReader final {
  public:
    explicit ByteReader (std::span<const std::byte> bytes, std::string source_name = "<memory>");

    [[nodiscard]] std::size_t position () const noexcept {
        return position_;
    }

    [[nodiscard]] std::size_t remaining () const noexcept;

    [[nodiscard]] const std::string& source_name () const noexcept {
        return source_name_;
    }

    [[nodiscard]] std::uint8_t read_u8 ();
    [[nodiscard]] std::uint32_t read_u32_le ();
    [[nodiscard]] std::int32_t read_i32_le ();
    [[nodiscard]] float read_f32_le ();
    [[nodiscard]] std::span<const std::byte> read_bytes (std::size_t count);
    [[nodiscard]] std::string read_fixed_string (std::size_t count);
    [[nodiscard]] std::string read_sized_string (std::size_t maximum = 16U * 1024U * 1024U);
    [[nodiscard]] std::string read_c_string (std::size_t maximum = 16U * 1024U * 1024U);
    void skip (std::size_t count);

  private:
    void require (std::size_t count) const;

    std::span<const std::byte> bytes_;
    std::string source_name_;
    std::size_t position_ = 0;
};

[[nodiscard]] std::vector<std::byte> read_binary_file (const std::filesystem::path& path,
                                                       std::size_t maximum = 2U * 1024U * 1024U * 1024U);

} // namespace scene_core
