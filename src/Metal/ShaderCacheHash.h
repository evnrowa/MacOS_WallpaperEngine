#pragma once

// FNV-1a 64-bit hashing of shader define/combo keys for the pipeline cache. Pure, leaf-level
// utilities pulled out of WEEffectPipelineCache.mm — first step of separating cache/backend
// helpers from the shader source-rewrite layer (Phase 6 / ShaderPipeline split).

#include <cstdint>
#include <map>
#include <string>

namespace Metal {

inline uint64_t fnv1a64Bytes(const std::string& s, uint64_t h = 1469598103934665603ull) {
    for (unsigned char c : s) {
        h ^= (uint64_t)c;
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t fnv1a64U64(uint64_t v, uint64_t h = 1469598103934665603ull) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xffu;
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t hashComboMap(const std::map<std::string, int>& combos) {
    uint64_t h = fnv1a64U64((uint64_t)combos.size());
    for (const auto& [k, v] : combos) {
        h = fnv1a64Bytes(k, h);
        h = fnv1a64U64((uint64_t)(uint32_t)v, h);
    }
    return h;
}

}  // namespace Metal
