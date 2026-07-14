#pragma once

#include <cstdlib>

namespace SceneRuntime {

inline bool envFlagValue(const char* value, bool defaultValue) {
    if (!value || !value[0]) return defaultValue;
    return value[0] == '1' && value[1] == '\0';
}

inline bool uncachedEnvFlag(const char* name, bool defaultValue) {
    return envFlagValue(::getenv(name), defaultValue);
}

} // namespace SceneRuntime
