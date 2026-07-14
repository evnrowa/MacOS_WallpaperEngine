// SPDX-License-Identifier: Apache-2.0
#include "scene_core/texture.hpp"

#include "scene_core/errors.hpp"

#include <lz4.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

namespace scene_core {

namespace {

struct MipHeader final {
    TextureMip mip;
    std::size_t encoded_size = 0;
    std::size_t decoded_size = 0;
};

[[nodiscard]] std::string read_magic (ByteReader& reader) {
    const std::string bytes = reader.read_fixed_string (9);
    if (bytes.back () != '\0') {
        throw Error (ErrorCode::malformed_data, "texture section identifier is not NUL terminated", {},
                     reader.position () - 9);
    }
    return bytes.substr (0, 8);
}

void expect_magic (ByteReader& reader, std::string_view expected) {
    const std::size_t offset = reader.position ();
    const std::string actual = read_magic (reader);
    if (actual != expected) {
        throw Error (ErrorCode::unsupported,
                     "expected texture section '" + std::string (expected) + "', found '" + actual + "'", {}, offset);
    }
}

[[nodiscard]] TextureFormat texture_format (std::uint32_t raw, std::size_t offset) {
    switch (raw) {
        case 0:
        case 1:
        case 2:
        case 4:
        case 6:
        case 7:
        case 8:
        case 9:
        case 10:
        case 11:
        case 12:
        case 13:
        case 14:
        case 15:
        case 0xFFFFFFFFU: return static_cast<TextureFormat> (raw);
        default:
            throw Error (ErrorCode::unsupported, "unknown texture pixel format " + std::to_string (raw), {}, offset);
    }
}

[[nodiscard]] std::optional<std::uint32_t> source_format (std::uint32_t raw, std::size_t offset) {
    if (raw == 0xFFFFFFFFU) {
        return std::nullopt;
    }
    if (raw > 36U) {
        throw Error (ErrorCode::unsupported, "unknown source image format " + std::to_string (raw), {}, offset);
    }
    return raw;
}

[[nodiscard]] MipHeader parse_mip_header (ByteReader& reader, TextureContainerVersion layout,
                                          const TextureParseLimits& limits) {
    MipHeader header;
    if (layout == TextureContainerVersion::v4) {
        reader.skip (8);
        header.mip.metadata_json = reader.read_c_string (limits.maximum_embedded_json_bytes);
        reader.skip (4);
    }

    header.mip.width = reader.read_u32_le ();
    header.mip.height = reader.read_u32_le ();
    std::int32_t decoded_size = 0;
    if (layout == TextureContainerVersion::v2 || layout == TextureContainerVersion::v3 ||
        layout == TextureContainerVersion::v4) {
        header.mip.compression = reader.read_u32_le ();
        decoded_size = reader.read_i32_le ();
    }
    const std::int32_t encoded_size = reader.read_i32_le ();
    if (header.mip.compression == 0) {
        decoded_size = encoded_size;
    } else if (header.mip.compression != 1) {
        throw Error (ErrorCode::unsupported,
                     "unsupported texture mip compression " + std::to_string (header.mip.compression), {},
                     reader.position ());
    }
    if (encoded_size < 0 || decoded_size < 0) {
        throw Error (ErrorCode::malformed_data, "texture mip declares a negative byte length", {}, reader.position ());
    }
    header.encoded_size = static_cast<std::size_t> (encoded_size);
    header.decoded_size = static_cast<std::size_t> (decoded_size);
    if (header.encoded_size > limits.maximum_mip_bytes || header.decoded_size > limits.maximum_mip_bytes ||
        header.encoded_size > static_cast<std::size_t> (std::numeric_limits<int>::max ()) ||
        header.decoded_size > static_cast<std::size_t> (std::numeric_limits<int>::max ())) {
        throw Error (ErrorCode::resource_limit, "texture mip exceeds configured byte limit", {}, reader.position ());
    }
    if (header.mip.compression == 1 && (header.encoded_size == 0 || header.decoded_size == 0)) {
        throw Error (ErrorCode::malformed_data, "compressed texture mip has an empty payload", {}, reader.position ());
    }
    return header;
}

void read_mip_payload (ByteReader& reader, MipHeader& header, bool retain_compressed) {
    const auto encoded = reader.read_bytes (header.encoded_size);
    if (retain_compressed && header.mip.compression == 1) {
        header.mip.compressed_bytes.assign (encoded.begin (), encoded.end ());
    }
    if (header.mip.compression == 0) {
        header.mip.decoded_bytes.assign (encoded.begin (), encoded.end ());
        return;
    }

    header.mip.decoded_bytes.resize (header.decoded_size);
    const int decoded = LZ4_decompress_safe (
        reinterpret_cast<const char*> (encoded.data ()), reinterpret_cast<char*> (header.mip.decoded_bytes.data ()),
        static_cast<int> (header.encoded_size), static_cast<int> (header.decoded_size));
    if (decoded < 0) {
        throw Error (ErrorCode::malformed_data, "LZ4 rejected compressed texture mip payload", {},
                     reader.position () - header.encoded_size);
    }
    if (static_cast<std::size_t> (decoded) != header.decoded_size) {
        throw Error (ErrorCode::malformed_data, "LZ4 output length does not match texture mip header", {},
                     reader.position () - header.encoded_size);
    }
}

[[nodiscard]] std::uint32_t rounded_positive (float value, std::string_view context) {
    if (!std::isfinite (value) || value <= 0.0F ||
        value > static_cast<float> (std::numeric_limits<std::uint32_t>::max ())) {
        throw Error (ErrorCode::malformed_data, std::string (context) + " is not a positive finite size");
    }
    const long rounded = std::lround (value);
    if (rounded <= 0 || static_cast<unsigned long> (rounded) > std::numeric_limits<std::uint32_t>::max ()) {
        throw Error (ErrorCode::malformed_data, std::string (context) + " rounds outside the size range");
    }
    return static_cast<std::uint32_t> (rounded);
}

[[nodiscard]] std::optional<std::uint32_t> grid_dimension (double value) {
    if (!std::isfinite (value) || value < 0.5 ||
        value > static_cast<double> (std::numeric_limits<std::uint32_t>::max ())) {
        return std::nullopt;
    }
    const long long rounded = std::llround (value);
    if (rounded <= 0 || static_cast<unsigned long long> (rounded) > std::numeric_limits<std::uint32_t>::max ()) {
        return std::nullopt;
    }
    return static_cast<std::uint32_t> (rounded);
}

void derive_spritesheet (TextureAsset& texture) {
    if (texture.frames.empty () || texture.width == 0 || texture.height == 0) {
        return;
    }
    const float frame_width = texture.frames.front ().width_a;
    const float frame_height = texture.frames.front ().height_a;
    if (!std::isfinite (frame_width) || !std::isfinite (frame_height) || frame_width <= 0.0F || frame_height <= 0.0F) {
        return;
    }

    const auto columns_value = grid_dimension (static_cast<double> (texture.width) / frame_width);
    const auto rows_value = grid_dimension (static_cast<double> (texture.height) / frame_height);
    if (!columns_value || !rows_value || static_cast<std::uint64_t> (*columns_value) * *rows_value <= 1) {
        return;
    }
    const std::uint32_t columns = *columns_value;
    const std::uint32_t rows = *rows_value;

    std::vector<std::uint32_t> cells;
    std::vector<float> durations;
    cells.reserve (texture.frames.size ());
    durations.reserve (texture.frames.size ());
    float total_duration = 0.0F;

    for (const auto& frame : texture.frames) {
        std::uint32_t image_columns = columns;
        std::uint32_t image_rows = rows;
        if (const auto image = texture.images.find (frame.image_index); image != texture.images.end ()) {
            const TextureMip* largest = nullptr;
            std::uint64_t largest_area = 0;
            for (const auto& mip : image->second) {
                const std::uint64_t area = static_cast<std::uint64_t> (mip.width) * mip.height;
                if (area > largest_area) {
                    largest_area = area;
                    largest = std::addressof (mip);
                }
            }
            if (largest != nullptr) {
                const auto candidate_columns = grid_dimension (static_cast<double> (largest->width) / frame_width);
                const auto candidate_rows = grid_dimension (static_cast<double> (largest->height) / frame_height);
                if (!candidate_columns || !candidate_rows) {
                    return;
                }
                image_columns = *candidate_columns;
                image_rows = *candidate_rows;
            }
        }

        const long column = std::lround (frame.x / frame_width);
        const long row = std::lround (frame.y / frame_height);
        if (image_columns == 0 || image_rows == 0 || column < 0 || row < 0 ||
            static_cast<unsigned long> (column) >= image_columns || static_cast<unsigned long> (row) >= image_rows) {
            return;
        }
        cells.push_back (static_cast<std::uint32_t> (row) * image_columns + static_cast<std::uint32_t> (column));
        const float duration = std::max (0.0F, frame.duration);
        durations.push_back (duration);
        total_duration += duration;
    }

    texture.spritesheet_columns = columns;
    texture.spritesheet_rows = rows;
    texture.spritesheet_frame_count = static_cast<std::uint32_t> (texture.frames.size ());
    texture.spritesheet_duration = total_duration;
    texture.spritesheet_cells = std::move (cells);
    texture.spritesheet_frame_durations = std::move (durations);
}

void parse_animation (TextureAsset& texture, ByteReader& reader, const TextureParseLimits& limits) {
    const std::size_t magic_offset = reader.position ();
    const std::string magic = read_magic (reader);
    if (magic == "TEXS0002") {
        texture.animation = TextureAnimationVersion::v2;
    } else if (magic == "TEXS0003") {
        texture.animation = TextureAnimationVersion::v3;
    } else {
        throw Error (ErrorCode::unsupported, "unknown texture animation section '" + magic + "'", {}, magic_offset);
    }

    const std::size_t frame_count = reader.read_u32_le ();
    if (frame_count > limits.maximum_frames || frame_count > std::numeric_limits<std::uint32_t>::max ()) {
        throw Error (ErrorCode::resource_limit, "texture animation frame count exceeds configured limit", {},
                     reader.position () - 4);
    }
    if (texture.animation == TextureAnimationVersion::v3) {
        texture.animation_width = reader.read_u32_le ();
        texture.animation_height = reader.read_u32_le ();
    }

    texture.frames.reserve (frame_count);
    for (std::size_t index = 0; index < frame_count; ++index) {
        TextureFrame frame;
        frame.image_index = reader.read_u32_le ();
        frame.duration = reader.read_f32_le ();
        frame.x = reader.read_f32_le ();
        frame.y = reader.read_f32_le ();
        frame.width_a = reader.read_f32_le ();
        frame.width_b = reader.read_f32_le ();
        frame.height_b = reader.read_f32_le ();
        frame.height_a = reader.read_f32_le ();
        if (!std::isfinite (frame.duration) || !std::isfinite (frame.x) || !std::isfinite (frame.y) ||
            !std::isfinite (frame.width_a) || !std::isfinite (frame.width_b) || !std::isfinite (frame.height_a) ||
            !std::isfinite (frame.height_b)) {
            throw Error (ErrorCode::malformed_data, "texture animation frame contains a non-finite number", {},
                         reader.position ());
        }
        texture.frames.push_back (frame);
    }

    if (texture.animation == TextureAnimationVersion::v2) {
        if (texture.frames.empty ()) {
            throw Error (ErrorCode::malformed_data, "TEXS0002 animation contains no frames", {}, reader.position ());
        }
        texture.animation_width = rounded_positive (texture.frames.front ().width_a, "TEXS0002 animation width");
        texture.animation_height = rounded_positive (texture.frames.front ().height_a, "TEXS0002 animation height");
    }
    derive_spritesheet (texture);
}

} // namespace

TextureAsset parse_texture (ByteReader& reader, const TextureParseOptions& options, DiagnosticSink* diagnostics) {
    TextureAsset texture;
    expect_magic (reader, "TEXV0005");
    expect_magic (reader, "TEXI0001");

    const std::size_t format_offset = reader.position ();
    texture.format = texture_format (reader.read_u32_le (), format_offset);
    texture.flags = reader.read_u32_le ();
    const std::uint32_t unknown_flags = texture.flags & ~TextureFlag::known_mask;
    if (unknown_flags != 0) {
        report (
            diagnostics, DiagnosticLevel::warning, "preserving unknown texture flag bits 0x" + [&unknown_flags] {
                constexpr char digits [] = "0123456789abcdef";
                std::string output (8, '0');
                for (std::size_t index = 0; index < output.size (); ++index) {
                    const std::size_t shift = (output.size () - 1 - index) * 4;
                    output [index] = digits [(unknown_flags >> shift) & 0xFU];
                }
                return output;
            }());
    }
    texture.storage_width = reader.read_u32_le ();
    texture.storage_height = reader.read_u32_le ();
    texture.width = reader.read_u32_le ();
    texture.height = reader.read_u32_le ();
    reader.skip (4);

    const std::size_t container_offset = reader.position ();
    const std::string container = read_magic (reader);
    const std::size_t image_count = reader.read_u32_le ();
    if (image_count > options.limits.maximum_images || image_count > std::numeric_limits<std::uint32_t>::max ()) {
        throw Error (ErrorCode::resource_limit, "texture image count exceeds configured limit", {},
                     reader.position () - 4);
    }

    if (container == "TEXB0001") {
        texture.declared_container = TextureContainerVersion::v1;
        texture.storage_layout = TextureContainerVersion::v1;
    } else if (container == "TEXB0002") {
        texture.declared_container = TextureContainerVersion::v2;
        texture.storage_layout = TextureContainerVersion::v2;
    } else if (container == "TEXB0003") {
        texture.declared_container = TextureContainerVersion::v3;
        texture.storage_layout = TextureContainerVersion::v3;
        const std::size_t source_offset = reader.position ();
        texture.source_image_format = source_format (reader.read_u32_le (), source_offset);
    } else if (container == "TEXB0004") {
        texture.declared_container = TextureContainerVersion::v4;
        const std::size_t source_offset = reader.position ();
        texture.source_image_format = source_format (reader.read_u32_le (), source_offset);
        texture.is_mp4 = reader.read_u32_le () == 1U;
        texture.storage_layout = texture.is_mp4 ? TextureContainerVersion::v4 : TextureContainerVersion::v3;
        if (texture.is_mp4 && !texture.source_image_format) {
            texture.source_image_format = 35U;
        }
    } else {
        throw Error (ErrorCode::unsupported, "unknown texture image container '" + container + "'", {},
                     container_offset);
    }

    std::size_t decoded_work = 0;
    for (std::size_t image = 0; image < image_count; ++image) {
        const std::size_t mip_count = reader.read_u32_le ();
        if (mip_count > options.limits.maximum_mips_per_image) {
            throw Error (ErrorCode::resource_limit, "texture mip count exceeds configured per-image limit", {},
                         reader.position () - 4);
        }

        std::vector<TextureMip> retained;
        retained.reserve (options.mip_retention == MipRetention::all ? mip_count : 1);
        std::uint64_t largest_area = 0;
        for (std::size_t mip_index = 0; mip_index < mip_count; ++mip_index) {
            MipHeader header = parse_mip_header (reader, texture.storage_layout, options.limits);
            const std::uint64_t area = static_cast<std::uint64_t> (header.mip.width) * header.mip.height;
            const bool keep = options.mip_retention == MipRetention::all || area > largest_area;
            if (!keep) {
                reader.skip (header.encoded_size);
                continue;
            }
            if (decoded_work > options.limits.maximum_total_decoded_bytes ||
                header.decoded_size > options.limits.maximum_total_decoded_bytes - decoded_work) {
                throw Error (ErrorCode::resource_limit, "texture decoded bytes exceed configured total limit", {},
                             reader.position ());
            }
            decoded_work += header.decoded_size;
            read_mip_payload (reader, header, options.retain_compressed_bytes);
            if (options.mip_retention == MipRetention::largest_per_image) {
                retained.clear ();
                largest_area = area;
            }
            retained.push_back (std::move (header.mip));
        }
        texture.images.emplace (static_cast<std::uint32_t> (image), std::move (retained));
    }

    if (texture.animated ()) {
        parse_animation (texture, reader, options.limits);
    }
    return texture;
}

TextureAsset parse_texture (ByteReader& reader, std::string_view filename, const TextureMetadataLoader& metadata_loader,
                            const TextureParseOptions& options, DiagnosticSink* diagnostics) {
    TextureAsset texture = parse_texture (reader, options, diagnostics);
    if (metadata_loader) {
        const std::string metadata_name = std::string (filename) + ".tex-json";
        if (const auto metadata = metadata_loader (metadata_name)) {
            apply_spritesheet_metadata (texture, *metadata, diagnostics);
        }
    }
    return texture;
}

void apply_spritesheet_metadata (TextureAsset& texture, std::string_view metadata_json, DiagnosticSink* diagnostics) {
    try {
        const nlohmann::json root = nlohmann::json::parse (metadata_json);
        const auto iterator = root.find ("spritesheetsequences");
        if (iterator == root.end () || !iterator->is_array () || iterator->empty ()) {
            return;
        }
        const auto& sequence = iterator->front ();
        const std::int64_t frames = sequence.value ("frames", 0);
        const double frame_width = sequence.value ("width", 0.0);
        const double frame_height = sequence.value ("height", 0.0);
        const double duration = sequence.value ("duration", 1.0);
        if (frames <= 0 || frames > static_cast<std::int64_t> (std::numeric_limits<std::uint32_t>::max ()) ||
            !std::isfinite (frame_width) || !std::isfinite (frame_height) || !std::isfinite (duration) ||
            frame_width <= 0.0 || frame_height <= 0.0 || duration < 0.0 || texture.width == 0 || texture.height == 0) {
            report (diagnostics, DiagnosticLevel::warning, "ignoring invalid spritesheet sequence metadata");
            return;
        }
        const auto columns = grid_dimension (texture.width / frame_width);
        const auto rows = grid_dimension (texture.height / frame_height);
        if (!columns || !rows) {
            report (diagnostics, DiagnosticLevel::warning, "ignoring spritesheet metadata with invalid grid size");
            return;
        }
        texture.spritesheet_columns = *columns;
        texture.spritesheet_rows = *rows;
        texture.spritesheet_frame_count = static_cast<std::uint32_t> (frames);
        texture.spritesheet_duration = static_cast<float> (duration);
    } catch (const std::exception& exception) {
        report (diagnostics, DiagnosticLevel::warning,
                "ignoring malformed spritesheet metadata: " + std::string (exception.what ()));
    }
}

} // namespace scene_core
