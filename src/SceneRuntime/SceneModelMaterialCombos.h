#pragma once

#include <map>
#include <string>

#include "ScenePass.h"

namespace SceneRuntime {

std::map<std::string, int> modelMaterialCombosForPass(
    const ScenePass& pass,
    bool slot2IsFormatCombo = false);

} // namespace SceneRuntime
