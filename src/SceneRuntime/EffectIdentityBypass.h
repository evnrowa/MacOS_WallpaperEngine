#pragma once

#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>

#include "SceneObject.h"

namespace SceneRuntime {

inline bool effectIdentityBypassEnabled() {
    const char* value = std::getenv("SCENE_EFFECT_IDENTITY_BYPASS");
    return value && value[0] == '1' && value[1] == '\0';
}

inline std::optional<float> effectIdentityScalar(
    const WallpaperEngine::Data::Model::ShaderConstantMap& constants,
    const char* name) {
    const auto it = constants.find(name);
    if (it == constants.end()) return std::nullopt;
    if (!it->second || !it->second->value) return std::numeric_limits<float>::quiet_NaN();
    using DynamicValue = WallpaperEngine::Data::Model::DynamicValue;
    switch (it->second->value->getType()) {
    case DynamicValue::UnderlyingType::Float:
        return it->second->value->getFloat();
    case DynamicValue::UnderlyingType::Int:
        return static_cast<float>(it->second->value->getInt());
    default:
        return std::numeric_limits<float>::quiet_NaN();
    }
}

inline std::optional<float> effectIdentityMappedAlpha(
    const WallpaperEngine::Data::Model::ShaderConstantMap& constants) {
    const bool hasMaterialKey = constants.contains("alpha");
    const bool hasShaderKey = constants.contains("g_UserAlpha");
    if (hasMaterialKey && hasShaderKey) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (hasMaterialKey) return effectIdentityScalar(constants, "alpha");
    if (hasShaderKey) return effectIdentityScalar(constants, "g_UserAlpha");
    return std::nullopt;
}

inline int effectIdentityAlphaAlias(
    const WallpaperEngine::Data::Model::ShaderConstantMap& constants) {
    const bool hasMaterialKey = constants.contains("alpha");
    const bool hasShaderKey = constants.contains("g_UserAlpha");
    if (hasMaterialKey && hasShaderKey) return -1;
    if (hasMaterialKey) return 1;
    if (hasShaderKey) return 2;
    return 0;
}

inline bool passHasExplicitTextureSlot(const ScenePass& pass, int slot) {
    if (pass.binds.contains(slot)) return true;
    for (const TextureBinding& binding : pass.textures) {
        if (binding.index == slot &&
            (!binding.name.empty() || !binding.fallbackName.empty() ||
             !binding.userTexturePropertyName.empty())) {
            return true;
        }
    }
    return false;
}

inline bool provablyNeutralOpacityPass(const ScenePass& pass) {
    using namespace WallpaperEngine::Data::Model;
    if (pass.certifiedIdentityClass != ScenePass::CertifiedIdentityClass::NeutralOpacity ||
        pass.type != PassType::Material || pass.auxiliary ||
        pass.source.has_value() || pass.target.has_value() ||
        pass.blending != BlendingMode_Normal ||
        pass.depthtest != DepthtestMode_Disabled ||
        pass.depthwrite != DepthwriteMode_Disabled ||
        pass.alphaWriting == ScenePass::AlphaWritingMode::Disabled) {
        return false;
    }

    // Runtime combo precedence is override -> authored -> inferred sampler.
    std::optional<int> mask;
    if (const auto it = pass.overrideCombos.find("MASK"); it != pass.overrideCombos.end()) {
        mask = it->second;
    } else if (const auto it = pass.combos.find("MASK"); it != pass.combos.end()) {
        mask = it->second;
    } else if (const auto it = pass.comboDefaults.find("MASK");
               it != pass.comboDefaults.end()) {
        mask = it->second;
    }
    if (mask.value_or(passHasExplicitTextureSlot(pass, 1) ? 1 : 0) != 0) return false;

    // Slot 0 must remain the implicit current image. Other explicitly bound
    // slots are rejected even though the certified shader does not reference
    // them, keeping the proof independent of backend binding side effects.
    if (passHasExplicitTextureSlot(pass, 0)) return false;
    for (const auto& [slot, _] : pass.binds) {
        if (slot != 1) return false;
    }
    for (const TextureBinding& binding : pass.textures) {
        if (binding.index != 1 &&
            (!binding.name.empty() || !binding.fallbackName.empty() ||
             !binding.userTexturePropertyName.empty())) {
            return false;
        }
    }

    const int authoredAlias = effectIdentityAlphaAlias(pass.constants);
    const int overrideAlias = effectIdentityAlphaAlias(pass.overrideConstants);
    if (authoredAlias < 0 || overrideAlias < 0 ||
        (authoredAlias > 0 && overrideAlias > 0 && authoredAlias != overrideAlias)) {
        return false;
    }

    const std::optional<float> authoredAlpha =
        effectIdentityMappedAlpha(pass.constants);
    const std::optional<float> overrideAlpha =
        effectIdentityMappedAlpha(pass.overrideConstants);
    if ((authoredAlpha.has_value() && !std::isfinite(*authoredAlpha)) ||
        (overrideAlpha.has_value() && !std::isfinite(*overrideAlpha))) {
        return false;
    }
    // Runtime constant precedence is override over authored.  Identical aliases
    // may exist in both maps, which is the normal built-in material + effect
    // override shape.
    const std::optional<float> alpha =
        overrideAlpha.has_value() ? overrideAlpha : authoredAlpha;
    // Missing uniform state is not evidence of the shader's runtime default.
    // Require an actual parsed value rather than assuming the neutral scalar.
    return alpha.has_value() && std::isfinite(*alpha) && *alpha == 1.0f;
}

// Deliberately narrow opt-in prototype shape. Requiring one untargeted material
// pass and exactly one effect lets the existing first/last blend relocation
// collapse to the authored material blend without command-pass ping-pong.
inline bool canBypassNeutralOpacityEffect(const SceneObject& object,
                                          std::size_t effectPassIndex) {
    using namespace WallpaperEngine::Data::Model;
    if (!effectIdentityBypassEnabled() || object.colorBlendMode != 0 ||
        object.materialPasses.size() != 1 || object.effectPasses.size() != 1 ||
        effectPassIndex != 0) {
        return false;
    }
    const ScenePass& material = object.materialPasses.front();
    if (material.type != PassType::Material || material.target.has_value() ||
        material.source.has_value() || material.blending == BlendingMode_Unknown) {
        return false;
    }
    const ScenePass& effect = object.effectPasses.front();
    return scenePassEffectVisible(effect) && provablyNeutralOpacityPass(effect);
}

} // namespace SceneRuntime
