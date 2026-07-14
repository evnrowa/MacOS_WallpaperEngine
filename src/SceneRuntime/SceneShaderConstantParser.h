#pragma once

// Parse a material/effect "constantshadervalues" JSON object into a ShaderConstantMap (one
// UserSetting per named constant, via UserSettingParser). Pure load-time parser; pulled out of
// SceneLoader.cpp as part of the SceneLoading parser split. NB: this header is in namespace
// SceneRuntime and lacks SceneLoader.cpp's using directives, so the names are introduced below.
// 来源：src/WallpaperEngine/Data/Parsers/ShaderConstantParser.cpp::parse

#include "WallpaperEngine/Data/JSON.h"
#include "WallpaperEngine/Data/Model/Types.h"
#include "WallpaperEngine/Data/Parsers/UserSettingParser.h"

namespace SceneRuntime {

using JSON = WallpaperEngine::Data::JSON::JSON;
using WallpaperEngine::Data::Model::Properties;
using WallpaperEngine::Data::Model::ShaderConstantMap;
using WallpaperEngine::Data::Parsers::UserSettingParser;

inline ShaderConstantMap parseShaderConstants(const JSON& it, const Properties& properties) {
    if (!it.is_object()) return {};

    ShaderConstantMap out;
    for (const auto& cur : it.items()) {
        out.emplace(cur.key(), UserSettingParser::parse(cur.value(), properties));
    }
    return out;
}

}  // namespace SceneRuntime
