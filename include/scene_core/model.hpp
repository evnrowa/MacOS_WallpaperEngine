// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "scene_core/user_setting.hpp"

#include <map>
#include <string>
#include <vector>

namespace scene_core {

enum class BlendMode {
    unknown,
    normal,
    translucent,
    additive
};
enum class CullMode {
    unknown,
    normal,
    disabled
};
enum class DepthMode {
    unknown,
    disabled,
    enabled
};

struct MaterialPass final {
    BlendMode blending = BlendMode::unknown;
    CullMode culling = CullMode::unknown;
    DepthMode depth_test = DepthMode::unknown;
    DepthMode depth_write = DepthMode::unknown;
    std::string shader;
    std::map<int, std::string> textures;
    std::map<int, std::string> user_textures;
    std::map<std::string, int> combinations;
    std::map<std::string, UserSetting> constants;
};

struct Material final {
    std::string filename;
    std::vector<MaterialPass> passes;
};

} // namespace scene_core
