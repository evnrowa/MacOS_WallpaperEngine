// SPDX-License-Identifier: Apache-2.0
#include "scene_core/byte_reader.hpp"

#include "scene_core/errors.hpp"

#include <bit>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace scene_core {

namespace {

[[nodiscard]] std::string at_offset (std::string_view source, std::size_t offset, std::string_view message) {
    return std::string (message) + " at byte " + std::to_string (offset) + " in " + std::string (source);
}

} // namespace

ByteReader::ByteReader (std::span<const std::byte> bytes, std::string source_name) :
    bytes_ (bytes),
    source_name_ (std::move (source_name)) {}

std::size_t ByteReader::remaining () const noexcept {
    return bytes_.size () - position_;
}

void ByteReader::require (std::size_t count) const {
    if (count > remaining ()) {
        throw Error (ErrorCode::malformed_data, at_offset (source_name_, position_, "unexpected end of binary input"),
                     source_name_, position_);
    }
}

std::uint8_t ByteReader::read_u8 () {
    require (1);
    return std::to_integer<std::uint8_t> (bytes_ [position_++]);
}

std::uint32_t ByteReader::read_u32_le () {
    const auto data = read_bytes (4);
    return std::to_integer<std::uint32_t> (data [0]) | (std::to_integer<std::uint32_t> (data [1]) << 8U) |
           (std::to_integer<std::uint32_t> (data [2]) << 16U) | (std::to_integer<std::uint32_t> (data [3]) << 24U);
}

std::int32_t ByteReader::read_i32_le () {
    return std::bit_cast<std::int32_t> (read_u32_le ());
}

float ByteReader::read_f32_le () {
    const std::uint32_t bits = read_u32_le ();
    return std::bit_cast<float> (bits);
}

std::span<const std::byte> ByteReader::read_bytes (std::size_t count) {
    require (count);
    const auto result = bytes_.subspan (position_, count);
    position_ += count;
    return result;
}

std::string ByteReader::read_fixed_string (std::size_t count) {
    const auto data = read_bytes (count);
    return {reinterpret_cast<const char*> (data.data ()), data.size ()};
}

std::string ByteReader::read_sized_string (std::size_t maximum) {
    const std::size_t length = read_u32_le ();
    if (length > maximum) {
        throw Error (ErrorCode::resource_limit,
                     at_offset (source_name_, position_ - 4, "length-prefixed string exceeds configured limit"),
                     source_name_, position_ - 4);
    }
    return read_fixed_string (length);
}

std::string ByteReader::read_c_string (std::size_t maximum) {
    const std::size_t start = position_;
    const std::size_t scan_length =
        std::min (remaining (), maximum + (maximum != std::numeric_limits<std::size_t>::max ()));
    for (std::size_t index = 0; index < scan_length; ++index) {
        if (bytes_ [position_ + index] == std::byte {0}) {
            const auto data = bytes_.subspan (position_, index);
            position_ += index + 1;
            return {reinterpret_cast<const char*> (data.data ()), data.size ()};
        }
    }
    if (remaining () > maximum) {
        throw Error (ErrorCode::resource_limit,
                     at_offset (source_name_, start, "NUL-terminated string exceeds configured limit"), source_name_,
                     start);
    }
    throw Error (ErrorCode::malformed_data, at_offset (source_name_, start, "unterminated string in binary input"),
                 source_name_, start);
}

void ByteReader::skip (std::size_t count) {
    static_cast<void> (read_bytes (count));
}

std::vector<std::byte> read_binary_file (const std::filesystem::path& path, std::size_t maximum) {
    std::error_code error;
    const auto size = std::filesystem::file_size (path, error);
    if (error) {
        throw Error (ErrorCode::io, "cannot determine file size: " + error.message (), path);
    }
    if (size > maximum || size > std::numeric_limits<std::size_t>::max () ||
        size > static_cast<std::uintmax_t> (std::numeric_limits<std::streamsize>::max ())) {
        throw Error (ErrorCode::resource_limit, "file exceeds configured size limit", path);
    }

    std::ifstream input (path, std::ios::binary);
    if (!input) {
        throw Error (ErrorCode::io, "cannot open file for reading", path);
    }

    std::vector<std::byte> bytes (static_cast<std::size_t> (size));
    if (!bytes.empty ()) {
        input.read (reinterpret_cast<char*> (bytes.data ()), static_cast<std::streamsize> (bytes.size ()));
        if (!input || input.gcount () != static_cast<std::streamsize> (bytes.size ())) {
            throw Error (ErrorCode::io, "short read while loading file", path);
        }
    }
    return bytes;
}

} // namespace scene_core
