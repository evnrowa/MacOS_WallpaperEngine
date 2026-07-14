#pragma once

// Parse a material/effect "combos" JSON object into the int-only combo map used for shader macro
// definition (ShaderUnit.cpp). Pure; pulled out of SceneLoader.cpp as part of the SceneLoading
// parser split. The "version" key is canonicalized to "VERSION". NB: the project JSON type is
// WallpaperEngine::Data::JSON::JSON (qualified here since this header is in namespace SceneRuntime
// and lacks SceneLoader.cpp's using directives).
// 来源：src/WallpaperEngine/Data/Parsers/MaterialParser.cpp::parseCombos

#include <map>
#include <string>

#include "WallpaperEngine/Data/JSON.h"
#include "WallpaperEngine/Logging/Log.h"

namespace SceneRuntime {

inline std::string canonicalComboKey(std::string key) {
    if (key == "version") return "VERSION";
    return key;
}

inline std::map<std::string, int> parseCombosObjectIntOnly(const WallpaperEngine::Data::JSON::JSON& it) {
    std::map<std::string, int> out;
    if (!it.is_object()) return out;

    for (const auto& cur : it.items()) {
        // combos 在仓库内最终以 int 参与宏定义（ShaderUnit.cpp）
        // 这里严格只接受 number_integer
        if (cur.value().is_number_integer()) {
            out.emplace(canonicalComboKey(cur.key()), cur.value().get<int>());
        } else {
            sLog.error("Non-integer combo ignored: ", cur.key(), " = ", cur.value().dump());
        }
    }

    return out;
}

}  // namespace SceneRuntime
