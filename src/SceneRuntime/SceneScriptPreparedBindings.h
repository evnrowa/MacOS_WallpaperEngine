#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace WallpaperEngine::Data::Model {
class DynamicValue;
}

namespace SceneRuntime {

struct SceneRuntime;
struct SceneParticleObject;
struct SceneObject;

struct PreparedScriptConstantBinding {
    int runtimeObjectId = -1;
    int effectInstanceId = -1;
    std::string propertyName;
    WallpaperEngine::Data::Model::DynamicValue* value = nullptr;
};

struct PreparedScriptEffectVisibleBinding {
    int runtimeObjectId = -1;
    int effectInstanceId = -1;
    WallpaperEngine::Data::Model::DynamicValue* value = nullptr;
};

enum class PreparedParticleInstanceField : uint8_t {
    Count,
    Rate,
    Lifetime,
    Alpha,
    Size,
    Speed,
    Brightness,
    ColorN,
};

struct PreparedScriptParticleBinding {
    int runtimeObjectId = -1;
    std::string propertyName;
    SceneParticleObject* object = nullptr;
    PreparedParticleInstanceField field = PreparedParticleInstanceField::Count;
};

enum class PreparedPuppetLayerField : uint8_t {
    Rate,
    Blend,
    Visible,
};

struct PreparedScriptPuppetLayerBinding {
    int runtimeObjectId = -1;
    int bindingInstanceId = -1;
    std::string propertyName;
    SceneObject* object = nullptr;
    size_t layerIndex = 0;
    PreparedPuppetLayerField field = PreparedPuppetLayerField::Rate;
};

// R4 stable script binding layout. The pointed-to DynamicValue and particle
// objects are owned by a loaded SceneRuntime; the plan is invalidated whenever
// the backing scene/script/object/particle vectors or runtime-id map changes.
struct PreparedScriptBindingPlan {
    const SceneRuntime* scene = nullptr;
    const void* capturedScriptsData = nullptr;
    size_t capturedScriptsSize = 0;
    const void* objectsData = nullptr;
    size_t objectsSize = 0;
    const void* particlesData = nullptr;
    size_t particlesSize = 0;
    size_t runtimeObjectIdCount = 0;
    bool valid = false;
    std::vector<PreparedScriptConstantBinding> constants;
    std::vector<PreparedScriptEffectVisibleBinding> effectVisibility;
    std::vector<PreparedScriptParticleBinding> particleInstances;
    std::vector<PreparedScriptPuppetLayerBinding> puppetLayers;
};

bool scriptPreparedBindingsEnabled();
const PreparedScriptBindingPlan& preparedScriptBindingPlan(SceneRuntime& scene);

} // namespace SceneRuntime
