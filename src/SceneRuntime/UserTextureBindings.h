#pragma once

#include <cctype>
#include <string>
#include <vector>

#include "ScenePass.h"
#include "SceneValueStringify.h"
#include "WallpaperEngine/Data/JSON.h"
#include "WallpaperEngine/Data/Model/Property.h"
#include "WallpaperEngine/Data/Model/Types.h"

namespace SceneRuntime {

using JSON = WallpaperEngine::Data::JSON::JSON;
using WallpaperEngine::Data::Model::DynamicValue;
using WallpaperEngine::Data::Model::Properties;
using WallpaperEngine::Data::Model::PropertyFile;
using WallpaperEngine::Data::Model::PropertySceneTexture;

inline std::string trimTextureBindingValue(std::string value) {
    size_t begin = 0;
    while (begin < value.size() &&
           std::isspace(static_cast<unsigned char>(value[begin]))) {
        ++begin;
    }
    size_t end = value.size();
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }
    return value.substr(begin, end - begin);
}

inline bool isSystemMediaTextureName(const std::string& name) {
    return name == "$mediaPreviousThumbnail" || name == "$mediaThumbnail";
}

inline bool canUseAsUserTextureFallback(const std::string& name) {
    if (name.empty() || name == "previous") return false;
    if (isSystemMediaTextureName(name)) return false;
    return name.rfind("_rt_", 0) != 0;
}

inline std::string textureValueFromProperty(const WallpaperEngine::Data::Model::PropertySharedPtr& property) {
    if (!property) return std::string();
    if (const auto* sceneTexture = dynamic_cast<const PropertySceneTexture*>(property.get())) {
        return trimTextureBindingValue(sceneTexture->value());
    }
    if (const auto* file = dynamic_cast<const PropertyFile*>(property.get())) {
        return trimTextureBindingValue(file->value());
    }
    if (property->getType() == DynamicValue::String) {
        return trimTextureBindingValue(property->getString());
    }
    return std::string();
}

inline std::string textureValueForPropertyName(const Properties& properties,
                                               const std::string& propertyName) {
    if (propertyName.empty()) return std::string();
    const auto it = properties.find(propertyName);
    if (it == properties.end()) return std::string();
    return textureValueFromProperty(it->second);
}

struct UserTextureBindingValue {
    std::string textureName;
    std::string propertyName;
};

inline std::string textureNameFromJsonScalar(const JSON& value) {
    if (value.is_string()) return trimTextureBindingValue(value.get<std::string>());
    return trimTextureBindingValue(jsonScalarToString(value));
}

inline UserTextureBindingValue resolveUserTextureBindingValue(const JSON& value,
                                                              const Properties& properties) {
    if (value.is_null()) return {};

    if (value.is_string()) {
        const std::string propertyName = trimTextureBindingValue(value.get<std::string>());
        return UserTextureBindingValue{
            .textureName = textureValueForPropertyName(properties, propertyName),
            .propertyName = propertyName,
        };
    }

    if (!value.is_object()) {
        return UserTextureBindingValue{.textureName = textureNameFromJsonScalar(value)};
    }

    const auto typeIt = value.find("type");
    const auto nameIt = value.find("name");
    if (typeIt != value.end() && typeIt->is_string() &&
        typeIt->get<std::string>() == "system" &&
        nameIt != value.end() && nameIt->is_string()) {
        return UserTextureBindingValue{
            .textureName = trimTextureBindingValue(nameIt->get<std::string>()),
        };
    }

    std::string propertyName;
    if (const auto userIt = value.find("user");
        userIt != value.end() && userIt->is_string()) {
        propertyName = trimTextureBindingValue(userIt->get<std::string>());
    } else if (nameIt != value.end() && nameIt->is_string()) {
        propertyName = trimTextureBindingValue(nameIt->get<std::string>());
    }

    std::string textureName = textureValueForPropertyName(properties, propertyName);
    if (textureName.empty()) {
        if (const auto fallbackIt = value.find("value"); fallbackIt != value.end()) {
            textureName = textureNameFromJsonScalar(*fallbackIt);
        }
    }

    return UserTextureBindingValue{
        .textureName = textureName,
        .propertyName = propertyName,
    };
}

inline void attachUserTextureProperty(std::vector<TextureBinding>& bindings,
                                      int index,
                                      std::string propertyName) {
    if (index < 0 || propertyName.empty()) return;
    for (auto& binding : bindings) {
        if (binding.index != index) continue;
        if (binding.fallbackName.empty() && canUseAsUserTextureFallback(binding.name)) {
            binding.fallbackName = binding.name;
        }
        binding.userTexturePropertyName = std::move(propertyName);
        return;
    }
    bindings.push_back(TextureBinding{
        .index = index,
        .userTexturePropertyName = std::move(propertyName),
    });
}

inline void setTextureBindingNameIfMissing(std::vector<TextureBinding>& bindings,
                                           int index,
                                           std::string name) {
    if (index < 0) return;
    name = trimTextureBindingValue(std::move(name));
    if (name.empty()) return;
    for (auto& binding : bindings) {
        if (binding.index != index) continue;
        if (binding.name.empty()) {
            binding.name = std::move(name);
        }
        return;
    }
    bindings.push_back(TextureBinding{
        .index = index,
        .name = std::move(name),
    });
}

inline void upsertTextureBinding(std::vector<TextureBinding>& bindings,
                                 int index,
                                 std::string name,
                                 std::string propertyName = std::string()) {
    if (index < 0) return;
    name = trimTextureBindingValue(std::move(name));
    if (name.empty() && propertyName.empty()) return;

    for (auto& binding : bindings) {
        if (binding.index != index) continue;
        const bool shouldPreserveFallback =
            (isSystemMediaTextureName(name) || !propertyName.empty()) &&
            binding.fallbackName.empty() &&
            canUseAsUserTextureFallback(binding.name);
        if (shouldPreserveFallback) {
            binding.fallbackName = binding.name;
        }
        if (!name.empty()) {
            binding.name = std::move(name);
        }
        if (!propertyName.empty()) {
            binding.userTexturePropertyName = std::move(propertyName);
        }
        return;
    }

    bindings.push_back(TextureBinding{
        .index = index,
        .name = std::move(name),
        .userTexturePropertyName = std::move(propertyName),
    });
}

inline void applyUserTextureBindings(std::vector<TextureBinding>& bindings,
                                     const JSON& userTextures,
                                     const Properties& properties) {
    if (!userTextures.is_array()) return;

    int index = 0;
    for (const auto& entry : userTextures) {
        const auto resolved = resolveUserTextureBindingValue(entry, properties);
        if (!resolved.propertyName.empty()) {
            attachUserTextureProperty(bindings, index, resolved.propertyName);
            setTextureBindingNameIfMissing(bindings, index, resolved.textureName);
        } else if (!resolved.textureName.empty()) {
            upsertTextureBinding(bindings, index, resolved.textureName);
        }
        ++index;
    }
}

inline std::string effectiveTextureBindingName(const TextureBinding& binding,
                                               const Properties* properties) {
    if (properties && !binding.userTexturePropertyName.empty()) {
        const std::string value = textureValueForPropertyName(*properties,
                                                              binding.userTexturePropertyName);
        if (!value.empty()) return value;
    }
    return binding.name;
}

inline std::string effectiveTextureBindingFallbackName(const TextureBinding& binding,
                                                       const Properties* properties) {
    if (properties && !binding.userTexturePropertyName.empty() &&
        !textureValueForPropertyName(*properties, binding.userTexturePropertyName).empty() &&
        binding.fallbackName.empty() &&
        canUseAsUserTextureFallback(binding.name)) {
        return binding.name;
    }
    return binding.fallbackName;
}

}  // namespace SceneRuntime
