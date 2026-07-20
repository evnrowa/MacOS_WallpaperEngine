#pragma once

// Comment/string-aware GLSL source scanning: whole-identifier token containment tests that skip
// // line comments, /* */ block comments, and string/char literals. Pure; pulled out of
// WEEffectPipelineCache.mm (used by the source-rewrite and motion-injection layers).

#include <cctype>
#include <cstring>
#include <initializer_list>
#include <string>

namespace Metal {

inline bool glslSourceContainsIdentifierToken(const std::string& src, const char* token) {
    if (!token || !*token) return false;
    const size_t tokenLen = std::strlen(token);
    bool inLineComment = false;
    bool inBlockComment = false;
    bool inString = false;
    bool inChar = false;
    bool escaped = false;

    auto isIdent = [](unsigned char c) {
        return std::isalnum(c) || c == '_';
    };

    for (size_t i = 0; i < src.size(); ++i) {
        const char c = src[i];
        const char next = (i + 1 < src.size()) ? src[i + 1] : '\0';

        if (inLineComment) {
            if (c == '\n' || c == '\r') inLineComment = false;
            continue;
        }
        if (inBlockComment) {
            if (c == '*' && next == '/') {
                inBlockComment = false;
                ++i;
            }
            continue;
        }
        if (inString || inChar) {
            if (escaped) {
                escaped = false;
                continue;
            }
            if (c == '\\') {
                escaped = true;
                continue;
            }
            if (inString && c == '"') inString = false;
            else if (inChar && c == '\'') inChar = false;
            continue;
        }

        if (c == '/' && next == '/') {
            inLineComment = true;
            ++i;
            continue;
        }
        if (c == '/' && next == '*') {
            inBlockComment = true;
            ++i;
            continue;
        }
        if (c == '"') {
            inString = true;
            continue;
        }
        if (c == '\'') {
            inChar = true;
            continue;
        }

        if (i + tokenLen <= src.size() &&
            src.compare(i, tokenLen, token) == 0) {
            const bool leftOk = (i == 0) || !isIdent((unsigned char)src[i - 1]);
            const bool rightOk = (i + tokenLen >= src.size()) ||
                                 !isIdent((unsigned char)src[i + tokenLen]);
            if (leftOk && rightOk) return true;
        }
    }
    return false;
}

inline bool glslSourceContainsAnyIdentifierToken(const std::string& src,
                                                 std::initializer_list<const char*> tokens) {
    for (const char* token : tokens) {
        if (glslSourceContainsIdentifierToken(src, token)) return true;
    }
    return false;
}

// Uniform declarations describe values that the host may bind, not values the
// compiled shader actually consumes.  Temporal dependency classification must
// therefore ignore declaration-only identifiers: otherwise a pass such as
//
//     uniform float g_Time;
//
// is treated as animated even when g_Time is never referenced by executable
// code.  Keep line endings so diagnostics and any later line-oriented scans
// retain their original shape.  Exported WE GLSL emits one uniform declaration
// per line; comments and leading whitespace are handled explicitly.
inline std::string glslSourceWithoutUniformDeclarationLines(
    const std::string& src) {
    std::string filtered;
    filtered.reserve(src.size());

    size_t start = 0;
    while (start < src.size()) {
        size_t end = src.find_first_of("\r\n", start);
        if (end == std::string::npos) end = src.size();

        size_t first = start;
        while (first < end &&
               (src[first] == ' ' || src[first] == '\t')) {
            ++first;
        }
        constexpr const char* kUniform = "uniform";
        constexpr size_t kUniformLength = 7;
        const bool uniformDeclaration =
            first + kUniformLength <= end &&
            src.compare(first, kUniformLength, kUniform) == 0 &&
            (first + kUniformLength == end ||
             !std::isalnum(static_cast<unsigned char>(
                 src[first + kUniformLength])) &&
                 src[first + kUniformLength] != '_');

        if (!uniformDeclaration) {
            filtered.append(src, start, end - start);
        }

        if (end < src.size()) {
            if (src[end] == '\r' && end + 1 < src.size() &&
                src[end + 1] == '\n') {
                filtered.append("\r\n");
                start = end + 2;
            } else {
                filtered.push_back(src[end]);
                start = end + 1;
            }
        } else {
            start = end;
        }
    }
    return filtered;
}

inline bool glslExecutableSourceContainsAnyIdentifierToken(
    const std::string& src,
    std::initializer_list<const char*> tokens) {
    return glslSourceContainsAnyIdentifierToken(
        glslSourceWithoutUniformDeclarationLines(src), tokens);
}

}  // namespace Metal
