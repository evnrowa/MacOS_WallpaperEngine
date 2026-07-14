#pragma once

// Identifier-aware string utilities for shader-source rewriting: whole-word (identifier
// boundary) containment test and find/replace. Pure std::string logic pulled out of
// WEEffectPipelineCache.mm as part of the ShaderPipeline source-rewrite-layer split.

#include <string>

namespace Metal {

inline bool isIdentChar(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

inline bool containsIdentifier(const std::string& s, const std::string& ident) {
    if (ident.empty()) return false;
    size_t pos = 0;
    while ((pos = s.find(ident, pos)) != std::string::npos) {
        const bool leftOk = (pos == 0) || !isIdentChar(s[pos - 1]);
        const bool rightOk = (pos + ident.size() >= s.size()) || !isIdentChar(s[pos + ident.size()]);
        if (leftOk && rightOk) return true;
        pos += ident.size();
    }
    return false;
}

inline void replaceIdentifier(std::string& s, const std::string& ident, const std::string& replacement) {
    if (ident.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(ident, pos)) != std::string::npos) {
        const bool leftOk = (pos == 0) || !isIdentChar(s[pos - 1]);
        const bool rightOk = (pos + ident.size() >= s.size()) || !isIdentChar(s[pos + ident.size()]);
        if (!leftOk || !rightOk) {
            pos += ident.size();
            continue;
        }
        s.replace(pos, ident.size(), replacement);
        pos += replacement.size();
    }
}

inline bool replaceFirst(std::string& s, const std::string& from, const std::string& to) {
    const size_t pos = s.find(from);
    if (pos == std::string::npos) return false;
    s.replace(pos, from.size(), to);
    return true;
}

inline void replaceAll(std::string& s, const std::string& from, const std::string& to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

inline bool isMslIdentifierChar(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

}  // namespace Metal
