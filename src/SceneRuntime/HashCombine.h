#pragma once

// Boost-style hash combiner for building composite cache keys. Pure; pulled out of
// SceneRendererImageObject.mm.

#include <cstddef>
#include <functional>

namespace SceneRuntime {

template <typename T>
inline void hashCombineValue(size_t& seed, const T& value) {
    seed ^= std::hash<T>{}(value) + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2);
}

}  // namespace SceneRuntime
