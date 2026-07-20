#include "EffectDomainTransform.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <string_view>
#include <vector>

namespace Metal {
namespace {

constexpr std::array<const char*, kEffectDomainTextureSlotCount> kUniformNames = {{
    "g_PuecTextureTransform0", "g_PuecTextureTransform1",
    "g_PuecTextureTransform2", "g_PuecTextureTransform3",
    "g_PuecTextureTransform4", "g_PuecTextureTransform5",
    "g_PuecTextureTransform6", "g_PuecTextureTransform7",
    "g_PuecTextureTransform8", "g_PuecTextureTransform9",
    "g_PuecTextureTransform10", "g_PuecTextureTransform11",
    "g_PuecTextureTransform12", "g_PuecTextureTransform13",
    "g_PuecTextureTransform14", "g_PuecTextureTransform15",
}};

constexpr std::array<const char*, kEffectDomainTextureSlotCount> kExtentUniformNames = {{
    "g_PuecTextureExtent0", "g_PuecTextureExtent1",
    "g_PuecTextureExtent2", "g_PuecTextureExtent3",
    "g_PuecTextureExtent4", "g_PuecTextureExtent5",
    "g_PuecTextureExtent6", "g_PuecTextureExtent7",
    "g_PuecTextureExtent8", "g_PuecTextureExtent9",
    "g_PuecTextureExtent10", "g_PuecTextureExtent11",
    "g_PuecTextureExtent12", "g_PuecTextureExtent13",
    "g_PuecTextureExtent14", "g_PuecTextureExtent15",
}};

constexpr const char* kBatchRectsUniformName = "g_PuecBatchRects";
constexpr const char* kBatchTransformsUniformName = "g_PuecBatchTransforms";

bool comboEnabled(const std::map<std::string, int>& combos) {
    const auto it = combos.find(kEffectDomainCombo);
    return it != combos.end() && it->second != 0;
}

bool identifierChar(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

size_t skipWhitespace(const std::string& text, size_t offset) {
    while (offset < text.size() &&
           std::isspace(static_cast<unsigned char>(text[offset]))) {
        ++offset;
    }
    return offset;
}

std::string_view trim(std::string_view value) {
    while (!value.empty() &&
           std::isspace(static_cast<unsigned char>(value.front()))) {
        value.remove_prefix(1);
    }
    while (!value.empty() &&
           std::isspace(static_cast<unsigned char>(value.back()))) {
        value.remove_suffix(1);
    }
    return value;
}

std::optional<uint32_t> textureSlot(std::string_view argument) {
    argument = trim(argument);
    constexpr std::string_view prefix = "g_Texture";
    if (!argument.starts_with(prefix)) return std::nullopt;
    argument.remove_prefix(prefix.size());
    if (argument.empty() || argument.size() > 2) return std::nullopt;
    uint32_t value = 0;
    for (const char c : argument) {
        if (c < '0' || c > '9') return std::nullopt;
        value = value * 10u + static_cast<uint32_t>(c - '0');
    }
    if (value >= kEffectDomainTextureSlotCount) return std::nullopt;
    return value;
}

bool sampleFunction(std::string_view identifier) {
    return identifier == "texSample2D" ||
           identifier == "texSample2DLod" ||
           identifier == "texSample2DBias" ||
           identifier == "texSample2DGrad" ||
           identifier == "texSample2DProj";
}

struct CallEdit {
    size_t coordinateBegin = 0;
    size_t coordinateEnd = 0;
    uint32_t slot = 0;
};

}  // namespace

const char* effectDomainTransformUniformName(uint32_t slot) noexcept {
    return slot < kUniformNames.size() ? kUniformNames[slot] : "";
}

const char* effectDomainExtentUniformName(uint32_t slot) noexcept {
    return slot < kExtentUniformNames.size() ? kExtentUniformNames[slot] : "";
}

const char* effectDomainBatchRectsUniformName() noexcept {
    return kBatchRectsUniformName;
}

const char* effectDomainBatchTransformsUniformName() noexcept {
    return kBatchTransformsUniformName;
}

EffectDomainRewriteResult rewriteEffectDomainTextureSamples(
    std::string& source,
    bool isVertex,
    const std::map<std::string, int>& combos) {
    EffectDomainRewriteResult result;
    result.requested = comboEnabled(combos);
    // The admitted PUEC set performs texture-space effects in the fragment
    // stage.  Vertex-stage skin/morph reads remain in their original resources.
    if (!result.requested || isVertex) {
        result.detail = result.requested ? "fragment-stage-only" : "combo-disabled";
        return result;
    }

    std::vector<CallEdit> edits;
    enum class Lex : uint8_t { Code, LineComment, BlockComment, String };
    Lex state = Lex::Code;
    char stringDelimiter = '\0';
    for (size_t i = 0; i < source.size();) {
        if (state == Lex::LineComment) {
            if (source[i] == '\n') state = Lex::Code;
            ++i;
            continue;
        }
        if (state == Lex::BlockComment) {
            if (i + 1 < source.size() && source[i] == '*' && source[i + 1] == '/') {
                state = Lex::Code;
                i += 2;
            } else {
                ++i;
            }
            continue;
        }
        if (state == Lex::String) {
            if (source[i] == '\\' && i + 1 < source.size()) {
                i += 2;
            } else if (source[i] == stringDelimiter) {
                state = Lex::Code;
                ++i;
            } else {
                ++i;
            }
            continue;
        }
        if (i + 1 < source.size() && source[i] == '/' && source[i + 1] == '/') {
            state = Lex::LineComment;
            i += 2;
            continue;
        }
        if (i + 1 < source.size() && source[i] == '/' && source[i + 1] == '*') {
            state = Lex::BlockComment;
            i += 2;
            continue;
        }
        if (source[i] == '\'' || source[i] == '"') {
            state = Lex::String;
            stringDelimiter = source[i++];
            continue;
        }
        if (!std::isalpha(static_cast<unsigned char>(source[i])) && source[i] != '_') {
            ++i;
            continue;
        }

        const size_t identifierBegin = i++;
        while (i < source.size() && identifierChar(source[i])) ++i;
        const std::string_view identifier(source.data() + identifierBegin,
                                          i - identifierBegin);
        if (!sampleFunction(identifier)) continue;
        size_t open = skipWhitespace(source, i);
        if (open >= source.size() || source[open] != '(') continue;

        size_t cursor = open + 1;
        size_t firstComma = std::string::npos;
        size_t secondComma = std::string::npos;
        size_t close = std::string::npos;
        int depth = 1;
        Lex callState = Lex::Code;
        char callDelimiter = '\0';
        for (; cursor < source.size(); ++cursor) {
            const char c = source[cursor];
            if (callState == Lex::LineComment) {
                if (c == '\n') callState = Lex::Code;
                continue;
            }
            if (callState == Lex::BlockComment) {
                if (cursor + 1 < source.size() && c == '*' && source[cursor + 1] == '/') {
                    callState = Lex::Code;
                    ++cursor;
                }
                continue;
            }
            if (callState == Lex::String) {
                if (c == '\\' && cursor + 1 < source.size()) {
                    ++cursor;
                } else if (c == callDelimiter) {
                    callState = Lex::Code;
                }
                continue;
            }
            if (cursor + 1 < source.size() && c == '/' && source[cursor + 1] == '/') {
                callState = Lex::LineComment;
                ++cursor;
                continue;
            }
            if (cursor + 1 < source.size() && c == '/' && source[cursor + 1] == '*') {
                callState = Lex::BlockComment;
                ++cursor;
                continue;
            }
            if (c == '\'' || c == '"') {
                callState = Lex::String;
                callDelimiter = c;
                continue;
            }
            if (c == '(' || c == '[' || c == '{') {
                ++depth;
            } else if (c == ')' || c == ']' || c == '}') {
                --depth;
                if (depth == 0) {
                    close = cursor;
                    break;
                }
            } else if (c == ',' && depth == 1) {
                if (firstComma == std::string::npos) firstComma = cursor;
                else if (secondComma == std::string::npos) secondComma = cursor;
            }
        }
        if (close == std::string::npos || firstComma == std::string::npos) {
            result.malformed = true;
            result.detail = "malformed texture sample call";
            return result;
        }
        const auto slot = textureSlot(std::string_view(
            source.data() + open + 1, firstComma - open - 1));
        if (!slot) {
            i = close + 1;
            continue;
        }
        const size_t coordinateBegin = skipWhitespace(source, firstComma + 1);
        size_t coordinateEnd = secondComma == std::string::npos ? close : secondComma;
        while (coordinateEnd > coordinateBegin &&
               std::isspace(static_cast<unsigned char>(source[coordinateEnd - 1]))) {
            --coordinateEnd;
        }
        if (coordinateBegin >= coordinateEnd) {
            result.malformed = true;
            result.detail = "empty texture coordinate expression";
            return result;
        }
        edits.push_back({coordinateBegin, coordinateEnd, *slot});
        result.remappedTextureMask |= static_cast<uint16_t>(1u << *slot);
        i = close + 1;
    }

    if (edits.empty()) {
        result.detail = "no statically named 2D samples";
        return result;
    }

    const int coordinateQuantization = [&]() {
        const auto found = combos.find("PUEC_COORD_QUANTIZATION");
        return found == combos.end() ? 0 : found->second;
    }();
    const uint32_t batchGroupCount = [&]() {
        const auto found = combos.find("PUEC_BATCH_GROUPS");
        if (found == combos.end()) return 0u;
        return static_cast<uint32_t>(std::clamp(
            found->second, 0,
            static_cast<int>(kEffectDomainBatchGroupCount)));
    }();
    const uint16_t batchTextureMask = [&]() {
        const auto found = combos.find("PUEC_BATCH_TEXTURE_MASK");
        if (found == combos.end() || found->second <= 0) return uint16_t{0};
        return static_cast<uint16_t>(found->second & 0xffff);
    }();
    for (auto it = edits.rbegin(); it != edits.rend(); ++it) {
        const std::string original = source.substr(
            it->coordinateBegin, it->coordinateEnd - it->coordinateBegin);
        std::string replacement;
        const bool batchMain = batchGroupCount > 0 &&
            (batchTextureMask & static_cast<uint16_t>(1u << it->slot)) != 0;
        if (batchMain) {
            std::string logical = original;
            if (coordinateQuantization != 0) {
                const int quantum = std::max(1, std::abs(coordinateQuantization));
                const std::string rounding = coordinateQuantization > 0
                    ? "floor((" + original + ") * " +
                          effectDomainExtentUniformName(it->slot) + ".xy * " +
                          std::to_string(quantum) + ".0 + vec2(0.5))"
                    : "floor((" + original + ") * " +
                          effectDomainExtentUniformName(it->slot) + ".xy * " +
                          std::to_string(quantum) + ".0)";
                logical = "(" + rounding + " / (" +
                    effectDomainExtentUniformName(it->slot) + ".xy * " +
                    std::to_string(quantum) + ".0))";
            }
            replacement = "puecBatchMainCoord(" + logical + ")";
        } else if (coordinateQuantization != 0) {
            const int quantum = std::max(1, std::abs(coordinateQuantization));
            const std::string rounding = coordinateQuantization > 0
                ? "floor((" + original + ") * " +
                      effectDomainExtentUniformName(it->slot) + ".xy * " +
                      std::to_string(quantum) + ".0 + vec2(0.5))"
                : "floor((" + original + ") * " +
                      effectDomainExtentUniformName(it->slot) + ".xy * " +
                      std::to_string(quantum) + ".0)";
            replacement = std::string("((") + effectDomainExtentUniformName(it->slot) +
                ".x > 0.0) ? ((" + rounding + " / " +
                std::to_string(quantum) + ".0 + " +
                effectDomainTransformUniformName(it->slot) + ".zw * " +
                effectDomainExtentUniformName(it->slot) + ".zw) / " +
                effectDomainExtentUniformName(it->slot) + ".zw) : ((" +
                original + ") * " +
                effectDomainTransformUniformName(it->slot) + ".xy + " +
                effectDomainTransformUniformName(it->slot) + ".zw))";
        } else {
            replacement = "((" + original + ") * " +
                effectDomainTransformUniformName(it->slot) + ".xy + " +
                effectDomainTransformUniformName(it->slot) + ".zw)";
        }
        source.replace(it->coordinateBegin,
                       it->coordinateEnd - it->coordinateBegin,
                       replacement);
    }

    std::string declarations;
    declarations.reserve(4096);
    declarations += "\n// PUEC_EFFECT_DOMAIN_BEGIN\n";
    for (uint32_t slot = 0; slot < kEffectDomainTextureSlotCount; ++slot) {
        if ((result.remappedTextureMask & (1u << slot)) == 0) continue;
        declarations += "uniform vec4 ";
        declarations += effectDomainTransformUniformName(slot);
        declarations += "; // PUEC_SLOT_" + std::to_string(slot) + "\n";
        if (coordinateQuantization != 0) {
            declarations += "uniform vec4 ";
            declarations += effectDomainExtentUniformName(slot);
            declarations += ";\n";
        }
    }
    if (batchGroupCount > 0 && batchTextureMask != 0) {
        declarations += "uniform vec4 ";
        declarations += effectDomainBatchRectsUniformName();
        declarations += "[16];\n";
        declarations += "uniform vec4 ";
        declarations += effectDomainBatchTransformsUniformName();
        declarations += "[16];\n";
        declarations += "vec2 puecBatchMainCoord(vec2 puecCoord) {\n";
        declarations += "  vec2 puecPixel = gl_FragCoord.xy;\n";
        for (uint32_t group = 0; group < batchGroupCount; ++group) {
            declarations += "  if (puecPixel.x >= ";
            declarations += effectDomainBatchRectsUniformName();
            declarations += "[" + std::to_string(group) + "].x && puecPixel.y >= ";
            declarations += effectDomainBatchRectsUniformName();
            declarations += "[" + std::to_string(group) + "].y && puecPixel.x < ";
            declarations += effectDomainBatchRectsUniformName();
            declarations += "[" + std::to_string(group) + "].z && puecPixel.y < ";
            declarations += effectDomainBatchRectsUniformName();
            declarations += "[" + std::to_string(group) + "].w) return puecCoord * ";
            declarations += effectDomainBatchTransformsUniformName();
            declarations += "[" + std::to_string(group) + "].xy + ";
            declarations += effectDomainBatchTransformsUniformName();
            declarations += "[" + std::to_string(group) + "].zw;\n";
        }
        // The batched geometry is the exact union of the declared rectangles,
        // so this is unreachable.  Keeping a deterministic fallback makes a
        // malformed runtime state visibly wrong instead of sampling an
        // unrelated texture slot with an uninitialized affine map.
        declarations += "  return puecCoord * ";
        declarations += effectDomainBatchTransformsUniformName();
        declarations += "[0].xy + ";
        declarations += effectDomainBatchTransformsUniformName();
        declarations += "[0].zw;\n}\n";
    }
    declarations += "// PUEC_EFFECT_DOMAIN_END\n";
    source.insert(0, declarations);
    result.changed = true;
    result.detail = "logical-to-storage sample remap injected";
    return result;
}

uint16_t effectDomainRemapMaskFromSource(const std::string& source) noexcept {
    uint16_t mask = 0;
    for (uint32_t slot = 0; slot < kEffectDomainTextureSlotCount; ++slot) {
        const std::string marker = "PUEC_SLOT_" + std::to_string(slot);
        const size_t found = source.find(marker);
        const bool delimited = found != std::string::npos &&
            (found + marker.size() >= source.size() ||
             !std::isdigit(static_cast<unsigned char>(
                 source[found + marker.size()])));
        if (delimited) {
            mask |= static_cast<uint16_t>(1u << slot);
        }
    }
    return mask;
}

}  // namespace Metal
