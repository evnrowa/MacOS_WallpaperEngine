#pragma once

// Parse a puppet object's "animationlayers" array into SceneObject::PuppetAnimationLayer entries
// (id/name/rate/visible/blend/animation/additive/blendin/blendout/blendtime + initial playback
// progress from a scriptProperties.percentage slider). Pure; pulled out of SceneLoader.cpp as part
// of the SceneLoading parser split. NB: this header is in namespace SceneRuntime and lacks
// SceneLoader.cpp's using directives, so JSON / Properties are declared below.

#include <algorithm>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "WallpaperEngine/Data/JSON.h"
#include "WallpaperEngine/Data/Model/Property.h"
#include "WallpaperEngine/Data/Model/Types.h"
#include "SceneObject.h"             // SceneObject::PuppetAnimationLayer
#include "ScenePropertyReaders.h"    // readScriptPropertyFloat / readScriptPropertyBool / readScriptInitialProgress / parseFloatLike

namespace SceneRuntime {

using JSON = WallpaperEngine::Data::JSON::JSON;
using WallpaperEngine::Data::Model::Properties;

inline std::vector<SceneObject::PuppetAnimationLayer> parsePuppetAnimationLayers(
    const JSON& it,
    const Properties& properties) {
    std::vector<SceneObject::PuppetAnimationLayer> out;
    if (!it.is_array()) return out;

    out.reserve(it.size());
    for (const auto& cur : it) {
        if (!cur.is_object()) continue;
        SceneObject::PuppetAnimationLayer layer;
        if (const auto jt = cur.find("id"); jt != cur.end() && jt->is_number_integer()) layer.id = jt->get<int>();
        if (const auto jt = cur.find("name"); jt != cur.end() && jt->is_string()) layer.name = jt->get<std::string>();
        if (const auto jt = cur.find("rate"); jt != cur.end()) {
            if (auto parsed = readScriptPropertyFloat(*jt, properties)) layer.rate = *parsed;
        }
        if (const auto jt = cur.find("visible"); jt != cur.end()) {
            if (auto parsed = readScriptPropertyBool(*jt, properties)) {
                layer.visible = *parsed;
            }
            if (jt->is_object()) {
                if (auto progress = readScriptInitialProgress(*jt)) {
                    layer.initialProgress = *progress;
                }
            }
        }
        if (const auto jt = cur.find("blend"); jt != cur.end()) {
            if (auto parsed = readScriptPropertyFloat(*jt, properties)) layer.blend = *parsed;
        }
        if (const auto jt = cur.find("animation"); jt != cur.end() && jt->is_number_integer()) layer.animation = jt->get<int>();
        if (const auto jt = cur.find("additive"); jt != cur.end()) {
            if (jt->is_boolean()) layer.additive = jt->get<bool>();
            else if (jt->is_number()) layer.additive = jt->get<float>() != 0.0f;
        }
        if (const auto jt = cur.find("blendin"); jt != cur.end()) {
            if (jt->is_boolean()) layer.blendIn = jt->get<bool>();
            else if (jt->is_number()) layer.blendIn = jt->get<float>() != 0.0f;
        }
        if (const auto jt = cur.find("blendout"); jt != cur.end()) {
            if (jt->is_boolean()) layer.blendOut = jt->get<bool>();
            else if (jt->is_number()) layer.blendOut = jt->get<float>() != 0.0f;
        }
        if (const auto jt = cur.find("blendtime"); jt != cur.end() && jt->is_number()) layer.blendTime = jt->get<float>();
        if (const auto jt = cur.find("scriptproperties");
            jt != cur.end()) {
            if (auto progress = readScriptInitialProgress(cur)) {
                layer.initialProgress = *progress;
            }
        }
        if (const auto jt = cur.find("percentage");
            jt != cur.end()) {
            if (auto progress = parseFloatLike(*jt)) {
                layer.initialProgress = std::clamp(*progress, 0.0f, 1.0f);
            }
        }
        out.push_back(std::move(layer));
    }

    return out;
}

}  // namespace SceneRuntime
