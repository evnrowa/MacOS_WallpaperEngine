#pragma once

// Minimal SCENE_* boolean env-flag reader for the Metal backend (uncached). Pulled out of
// WEEffectPipelineCache.mm so its shader-rewrite helpers can share one definition.

#include <cstdlib>

namespace Metal {

inline bool envFlag(const char* name, bool defaultValue) {
    const char* s = ::getenv(name);
    if (!s) return defaultValue;
    return s[0] == '1' && s[1] == '\0';
}

}  // namespace Metal
