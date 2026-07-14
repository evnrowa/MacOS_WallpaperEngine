#pragma once

#include <map>
#include <string>

namespace Metal {

inline bool preservesStraightEffectSource(const std::map<std::string, int>& combos) {
    const auto it = combos.find("WE_STRAIGHT_EFFECT_SOURCE");
    return it != combos.end() && it->second != 0;
}

}  // namespace Metal
