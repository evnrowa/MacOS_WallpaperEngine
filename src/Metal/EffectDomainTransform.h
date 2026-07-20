#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>

#include <glm/glm.hpp>

namespace Metal {

inline constexpr const char* kEffectDomainCombo = "PUEC_COMPACT";
inline constexpr uint32_t kEffectDomainTextureSlotCount = 16;
inline constexpr uint32_t kEffectDomainBatchGroupCount = 16;

// Per-draw separation between the coordinates visible to an authored shader
// and the physical texture storage used by PUEC.  Identity entries preserve
// ordinary file masks/default textures while compact bindings receive an
// affine logical-UV -> storage-UV map.
struct EffectDomainDrawTransform {
    bool active = false;
    bool overrideDestinationExtent = false;
    glm::vec2 logicalDestinationExtent = glm::vec2(0.0f);
    std::array<glm::vec4, kEffectDomainTextureSlotCount> textureUvTransform = [] {
        std::array<glm::vec4, kEffectDomainTextureSlotCount> value{};
        value.fill(glm::vec4(1.0f, 1.0f, 0.0f, 0.0f));
        return value;
    }();
    std::array<std::optional<glm::vec4>, kEffectDomainTextureSlotCount>
        logicalTextureResolution{};
    // {logicalWidth, logicalHeight, storageWidth, storageHeight}.  Present
    // only for physically compact bindings.  Diagnostic coordinate
    // quantization uses this to reproduce the source texture sampler's
    // normalized-coordinate precision before applying the integer storage
    // translation.
    std::array<std::optional<glm::vec4>, kEffectDomainTextureSlotCount>
        logicalStorageExtent{};
    // Main-atlas batching: one draw contains up to sixteen disjoint packed
    // rectangles.  The fragment position selects the matching affine map;
    // auxiliary and ordinary textures continue to use the per-slot maps
    // above.  This collapses groups x passes draw calls to roughly passes.
    uint32_t batchGroupCount = 0;
    uint16_t batchTextureMask = 0;
    std::array<glm::vec4, kEffectDomainBatchGroupCount> batchStorageRects{};
    std::array<glm::vec4, kEffectDomainBatchGroupCount> batchTextureTransforms{};
};

struct EffectDomainRewriteResult {
    bool requested = false;
    bool changed = false;
    bool malformed = false;
    uint16_t remappedTextureMask = 0;
    std::string detail;
};

[[nodiscard]] const char* effectDomainTransformUniformName(uint32_t slot) noexcept;
[[nodiscard]] const char* effectDomainExtentUniformName(uint32_t slot) noexcept;
[[nodiscard]] const char* effectDomainBatchRectsUniformName() noexcept;
[[nodiscard]] const char* effectDomainBatchTransformsUniformName() noexcept;

// Rewrites only statically named g_Texture0..15 sampling calls.  The parser is
// balanced-parenthesis aware, so arbitrary coordinate expressions remain
// intact.  Unknown/dynamic samplers are deliberately left untouched and are
// rejected by the independent reach classifier before runtime admission.
[[nodiscard]] EffectDomainRewriteResult rewriteEffectDomainTextureSamples(
    std::string& source,
    bool isVertex,
    const std::map<std::string, int>& combos);

// Extract the marker mask emitted by the rewrite.  This is persisted on the
// compiled pipeline and checked before a compact draw is published.
[[nodiscard]] uint16_t effectDomainRemapMaskFromSource(
    const std::string& source) noexcept;

}  // namespace Metal
