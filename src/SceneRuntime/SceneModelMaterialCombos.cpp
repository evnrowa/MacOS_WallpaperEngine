#include "SceneModelMaterialCombos.h"

#include <algorithm>

namespace SceneRuntime {
namespace {

bool hasTextureSlot(const ScenePass& pass, int slot) {
    return std::any_of(pass.textures.begin(), pass.textures.end(), [&](const TextureBinding& binding) {
        return binding.index == slot && !binding.name.empty();
    });
}

bool authoredCombo(const ScenePass& pass, const std::string& name) {
    return pass.combos.find(name) != pass.combos.end();
}

void enableInferredCombo(const ScenePass& pass,
                         std::map<std::string, int>& combos,
                         const char* name) {
    if (authoredCombo(pass, name)) return;
    combos[name] = 1;
}

void disableUnsupportedCombo(std::map<std::string, int>& combos, const char* name) {
    if (auto it = combos.find(name); it != combos.end()) {
        it->second = 0;
    }
}

} // namespace

std::map<std::string, int> modelMaterialCombosForPass(
    const ScenePass& pass,
    bool slot2IsFormatCombo) {
    std::map<std::string, int> combos = pass.comboDefaults;
    for (const auto& [key, value] : pass.combos) {
        combos[key] = value;
    }

    // `textures[2]` alone does not mean that generic4 compiled the packed PBR
    // path.  WE records that decision on the imported .tex via
    // TextureFlags_FormatCombo.  Saturn has a 32x32 ordinary placeholder in
    // slot 2 and its original EID232 binds only the albedo; threebody's real
    // masks carry the format-combo bit and its original draws bind slot 2.
    if (pass.shaderName == "generic4" &&
        hasTextureSlot(pass, 2) &&
        slot2IsFormatCombo) {
        enableInferredCombo(pass, combos, "PBRMASKS");
        enableInferredCombo(pass, combos, "METALLIC_MAP");
        enableInferredCombo(pass, combos, "ROUGHNESS_MAP");
        enableInferredCombo(pass, combos, "REFLECTION_MAP");
        enableInferredCombo(pass, combos, "EMISSIVE_MAP");
    }

    if (pass.shaderName == "generic4" && hasTextureSlot(pass, 1)) {
        enableInferredCombo(pass, combos, "NORMALMAP");
    }

    // Fog still needs scene-level distance/height parameter plumbing for model
    // passes. Keep it disabled until those uniforms are populated.
    disableUnsupportedCombo(combos, "FOG");

    return combos;
}

} // namespace SceneRuntime
