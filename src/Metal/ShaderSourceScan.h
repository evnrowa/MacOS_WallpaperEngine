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

}  // namespace Metal
