#pragma once

// Deep-clone a UserSetting (and a whole ShaderConstantMap of them), preserving the DynamicValue,
// the bound property connection, and any attached condition so the clone tracks the same property.
// Pulled out of SceneLoader.cpp as part of the SceneLoading parser split. NB: this header is in
// namespace SceneRuntime and lacks SceneLoader.cpp's using directives, so the Model names are
// introduced via the using-declarations below.

#include <memory>
#include <utility>

#include "WallpaperEngine/Data/Model/DynamicValue.h"
#include "WallpaperEngine/Data/Model/Types.h"
#include "WallpaperEngine/Data/Model/UserSetting.h"

namespace SceneRuntime {

using WallpaperEngine::Data::Model::DynamicValue;
using WallpaperEngine::Data::Model::ShaderConstantMap;
using WallpaperEngine::Data::Model::UserSetting;
using WallpaperEngine::Data::Model::UserSettingUniquePtr;

inline UserSettingUniquePtr cloneUserSetting(const UserSettingUniquePtr& in) {
    if (!in) return nullptr;
    auto value = std::make_unique<DynamicValue>();
    if (in->value) {
        value->update(*in->value);
    }
    if (in->property != nullptr) {
        if (in->condition.has_value()) {
            value->attachCondition(*in->condition);
        }
        value->connect(in->property.get());
    }
    return std::make_unique<UserSetting>(UserSetting{
        .value = std::move(value),
        .property = in->property,
        .condition = in->condition,
    });
}

inline ShaderConstantMap cloneShaderConstantMap(const ShaderConstantMap& in) {
    ShaderConstantMap out;
    for (const auto& [k, v] : in) {
        out.emplace(k, cloneUserSetting(v));
    }
    return out;
}

}  // namespace SceneRuntime
