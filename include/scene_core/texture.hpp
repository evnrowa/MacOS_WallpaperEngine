// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scene_core/byte_reader.hpp"
#include "scene_core/diagnostics.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace scene_core {

enum class TextureContainerVersion {
    unknown,
    v1,
    v2,
    v3,
    v4
};
enum class TextureAnimationVersion {
    none,
    v2,
    v3
};

enum class TextureFormat : std::uint32_t {
    argb8888 = 0,
    rgb888 = 1,
    rgb565 = 2,
    dxt5 = 4,
    dxt3 = 6,
    dxt1 = 7,
    rg88 = 8,
    r8 = 9,
    rg1616f = 10,
    r16f = 11,
    bc7 = 12,
    rgba1010102 = 13,
    rgba16161616f = 14,
    rgb161616f = 15,
    unknown = 0xFFFFFFFFU,
};

namespace TextureFlag {
inline constexpr std::uint32_t no_interpolation = 1U;
inline constexpr std::uint32_t clamp_uv = 2U;
inline constexpr std::uint32_t animated = 4U;
inline constexpr std::uint32_t clamp_border = 8U;
inline constexpr std::uint32_t alpha_channel_priority = 524'288U;
inline constexpr std::uint32_t format_combo = 8'388'608U;
inline constexpr std::uint32_t known_mask =
    no_interpolation | clamp_uv | animated | clamp_border | alpha_channel_priority | format_combo;
} // namespace TextureFlag

struct TextureMip final {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t compression = 0;
    std::vector<std::byte> compressed_bytes;
    std::vector<std::byte> decoded_bytes;
    std::string metadata_json;
};

struct TextureFrame final {
    std::uint32_t image_index = 0;
    float duration = 0.0F;
    float x = 0.0F;
    float y = 0.0F;
    float width_a = 0.0F;
    float width_b = 0.0F;
    float height_a = 0.0F;
    float height_b = 0.0F;
};

struct TextureAsset final {
    TextureContainerVersion declared_container = TextureContainerVersion::unknown;
    TextureContainerVersion storage_layout = TextureContainerVersion::unknown;
    TextureAnimationVersion animation = TextureAnimationVersion::none;
    TextureFormat format = TextureFormat::unknown;
    std::uint32_t flags = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t storage_width = 0;
    std::uint32_t storage_height = 0;
    std::uint32_t animation_width = 0;
    std::uint32_t animation_height = 0;
    std::optional<std::uint32_t> source_image_format;
    bool is_mp4 = false;
    std::map<std::uint32_t, std::vector<TextureMip>> images;
    std::vector<TextureFrame> frames;
    std::uint32_t spritesheet_columns = 0;
    std::uint32_t spritesheet_rows = 0;
    std::uint32_t spritesheet_frame_count = 0;
    float spritesheet_duration = 0.0F;
    std::vector<std::uint32_t> spritesheet_cells;
    std::vector<float> spritesheet_frame_durations;

    [[nodiscard]] bool animated () const noexcept {
        return (flags & TextureFlag::animated) != 0;
    }

    [[nodiscard]] bool has_spritesheet () const noexcept {
        return spritesheet_frame_count != 0;
    }
};

enum class MipRetention {
    all,
    largest_per_image
};

struct TextureParseLimits final {
    std::size_t maximum_images = 4'096;
    std::size_t maximum_mips_per_image = 64;
    std::size_t maximum_frames = 1'000'000;
    std::size_t maximum_mip_bytes = 512U * 1024U * 1024U;
    std::size_t maximum_total_decoded_bytes = 2U * 1024U * 1024U * 1024U;
    std::size_t maximum_embedded_json_bytes = 16U * 1024U * 1024U;
};

struct TextureParseOptions final {
    MipRetention mip_retention = MipRetention::all;
    bool retain_compressed_bytes = true;
    TextureParseLimits limits;
};

using TextureMetadataLoader = std::function<std::optional<std::string> (std::string_view)>;

[[nodiscard]] TextureAsset parse_texture (ByteReader& reader, const TextureParseOptions& options = {},
                                          DiagnosticSink* diagnostics = nullptr);

[[nodiscard]] TextureAsset parse_texture (ByteReader& reader, std::string_view filename,
                                          const TextureMetadataLoader& metadata_loader,
                                          const TextureParseOptions& options = {},
                                          DiagnosticSink* diagnostics = nullptr);

void apply_spritesheet_metadata (TextureAsset& texture, std::string_view metadata_json,
                                 DiagnosticSink* diagnostics = nullptr);

} // namespace scene_core
