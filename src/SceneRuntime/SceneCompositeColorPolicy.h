#pragma once

#include <map>
#include <string>

#include "ScenePass.h"

namespace SceneRuntime {

inline void applyUnbakedObjectColorCombo(bool objectColorAlreadyBaked,
                                         const ScenePass& pass,
                                         std::map<std::string, int>& combos) {
    if (!objectColorAlreadyBaked && pass.shaderName == "genericimage2") {
        combos["VERSION"] = 2;
    }
}

} // namespace SceneRuntime
