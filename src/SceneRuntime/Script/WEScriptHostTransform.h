#pragma once

#include <vector>

#include "WEScriptRuntime.h"

namespace SceneRuntime {

ScriptMat4 scriptObjectWorldMatrix(const std::vector<ScriptObjectState>& objects, int objId);

} // namespace SceneRuntime
