#pragma once

// Pure post-processing passes over the SPIRV-Cross-emitted MSL text: parse the entry-point's
// [[buffer(N)]] argument bindings, and fix the address space of plain-uniform constant arrays.
// String-only (no spirv-cross / Metal types); pulled out of WEEffectPipelineCache.mm.

#include <algorithm>
#include <cctype>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ShaderStringUtils.h"  // isMslIdentifierChar

namespace Metal {

inline std::optional<size_t> findMatchingParen(const std::string& s, size_t openPos) {
    if (openPos >= s.size() || s[openPos] != '(') return std::nullopt;
    int depth = 1;
    for (size_t i = openPos + 1; i < s.size(); ++i) {
        if (s[i] == '(') {
            ++depth;
        } else if (s[i] == ')') {
            --depth;
            if (depth == 0) return i;
        }
    }
    return std::nullopt;
}

inline std::vector<std::string_view> splitMslArguments(std::string_view args) {
    std::vector<std::string_view> out;
    size_t start = 0;
    int parenDepth = 0;
    int angleDepth = 0;
    int squareDepth = 0;
    for (size_t i = 0; i < args.size(); ++i) {
        const char c = args[i];
        if (c == '(') ++parenDepth;
        else if (c == ')') parenDepth = std::max(0, parenDepth - 1);
        else if (c == '<') ++angleDepth;
        else if (c == '>') angleDepth = std::max(0, angleDepth - 1);
        else if (c == '[') ++squareDepth;
        else if (c == ']') squareDepth = std::max(0, squareDepth - 1);
        else if (c == ',' && parenDepth == 0 && angleDepth == 0 && squareDepth == 0) {
            out.push_back(args.substr(start, i - start));
            start = i + 1;
        }
    }
    if (start < args.size()) out.push_back(args.substr(start));
    return out;
}

inline std::unordered_map<std::string, uint32_t> parseMslEntryBufferBindings(const std::string& msl,
                                                                             const char* entryName) {
    std::unordered_map<std::string, uint32_t> out;
    if (!entryName || !entryName[0]) return out;

    const std::string needle = std::string(entryName) + "(";
    const size_t namePos = msl.find(needle);
    if (namePos == std::string::npos) return out;
    const size_t argsOpen = msl.find('(', namePos);
    if (argsOpen == std::string::npos) return out;
    const auto argsClose = findMatchingParen(msl, argsOpen);
    if (!argsClose) return out;

    const std::string_view args(msl.data() + argsOpen + 1, *argsClose - argsOpen - 1);
    for (const std::string_view arg : splitMslArguments(args)) {
        const size_t attrPos = arg.find("[[buffer(");
        if (attrPos == std::string_view::npos) continue;

        size_t numStart = attrPos + std::string_view("[[buffer(").size();
        size_t numEnd = numStart;
        while (numEnd < arg.size() && arg[numEnd] >= '0' && arg[numEnd] <= '9') ++numEnd;
        if (numEnd == numStart) continue;

        size_t nameEnd = attrPos;
        while (nameEnd > 0 && std::isspace((unsigned char)arg[nameEnd - 1])) --nameEnd;
        size_t nameStart = nameEnd;
        while (nameStart > 0 && isMslIdentifierChar(arg[nameStart - 1])) --nameStart;
        if (nameEnd <= nameStart) continue;

        try {
            out.emplace(std::string(arg.substr(nameStart, nameEnd - nameStart)),
                        (uint32_t)std::stoul(std::string(arg.substr(numStart, numEnd - numStart))));
        } catch (...) {
        }
    }
    return out;
}

inline void fixMslPlainUniformArrayAddressSpaces(std::string& msl, const char* entryName) {
    if (!entryName || !entryName[0]) return;
    if (msl.find("spvUnsafeArray") == std::string::npos) return;

    const std::string needle = std::string(entryName) + "(";
    const size_t namePos = msl.find(needle);
    if (namePos == std::string::npos) return;
    const size_t argsOpen = msl.find('(', namePos);
    if (argsOpen == std::string::npos) return;
    const auto argsClose = findMatchingParen(msl, argsOpen);
    if (!argsClose) return;

    std::unordered_set<std::string> constantArrayUniforms;
    const std::string_view args(msl.data() + argsOpen + 1, *argsClose - argsOpen - 1);
    for (const std::string_view arg : splitMslArguments(args)) {
        if (arg.find("constant spvUnsafeArray") == std::string_view::npos) continue;
        const size_t attrPos = arg.find("[[buffer(");
        if (attrPos == std::string_view::npos) continue;

        size_t nameEnd = attrPos;
        while (nameEnd > 0 && std::isspace((unsigned char)arg[nameEnd - 1])) --nameEnd;
        size_t nameStart = nameEnd;
        while (nameStart > 0 && isMslIdentifierChar(arg[nameStart - 1])) --nameStart;
        if (nameEnd > nameStart) {
            constantArrayUniforms.emplace(arg.substr(nameStart, nameEnd - nameStart));
        }
    }
    if (constantArrayUniforms.empty()) return;

    const std::string marker = "thread const spvUnsafeArray";
    size_t pos = 0;
    while ((pos = msl.find(marker, pos)) != std::string::npos) {
        const size_t amp = msl.find('&', pos + marker.size());
        if (amp == std::string::npos) break;

        size_t uniformStart = amp + 1;
        while (uniformStart < msl.size() && std::isspace((unsigned char)msl[uniformStart])) ++uniformStart;
        size_t uniformEnd = uniformStart;
        while (uniformEnd < msl.size() && isMslIdentifierChar(msl[uniformEnd])) ++uniformEnd;
        if (uniformEnd <= uniformStart) {
            pos = amp + 1;
            continue;
        }

        const std::string uniformName = msl.substr(uniformStart, uniformEnd - uniformStart);
        if (constantArrayUniforms.contains(uniformName)) {
            msl.replace(pos, std::string("thread const").size(), "constant");
            pos += std::string("constant").size();
        } else {
            pos = uniformEnd;
        }
    }
}

}  // namespace Metal
