#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "SceneConstantAnimation.h"
#include "SceneScriptSharedState.h"
#include "WallpaperEngine/Data/Model/UserSetting.h"
#include "WallpaperEngine/Data/Model/Material.h"
#include "WallpaperEngine/Data/Model/Types.h"

namespace SceneRuntime {

// 来源：src/WallpaperEngine/Data/Parsers/MaterialParser.cpp::parseTextures / parsePass
//       src/WallpaperEngine/Data/Parsers/EffectParser.cpp::parseBinds
struct TextureBinding {
    // 来源：MaterialParser::parseTextures 索引（array 下标） / EffectParser::parseBinds("index")
    int index = 0;
    // 来源：MaterialParser::parseTextures 数组元素字符串 / EffectParser::parseBinds("name")
    std::string name;
    // 来源：MaterialParser::parseTextures 原始贴图；当 usertextures 用 system
    // artwork 覆盖该 slot 时，保留作者贴图供无媒体封面时回退。
    std::string fallbackName;
    // 来源：MaterialParser::parsePass("usertextures")：非 system 项通常是 project
    // property key（scenetexture/file）。保留 key，使 UI/持久化属性更新后每帧可解析到
    // 当前贴图，而不是只在 loadScene 时烘焙一次。
    std::string userTexturePropertyName;
};

// 来源：src/WallpaperEngine/Data/Model/Effect.h enum PassCommandType
// 以及 src/WallpaperEngine/Render/Objects/CImage.cpp 对 command pass 的特殊处理
enum class PassType {
    // 普通 material pass（MaterialParser::parsePass -> MaterialPass.shader/textures/combos/constants）
    Material = 0,
    // effect command == "copy"（EffectParser::parseEffectPasses + CImage.cpp 生成虚拟 copy pass）
    Copy = 1,
    // effect command != "copy" 视为 swap（EffectParser::parseEffectPasses 里默认 Command_Swap）
    Swap = 2,
};

// ScenePass：数据层对齐 MaterialParser / EffectParser / ObjectParser 的“pass 事实语义”
struct ScenePass {
    enum class CertifiedIdentityClass {
        None = 0,
        NeutralOpacity = 1,
    };

    // 来源：MaterialParser::parsePass("shader") -> MaterialPass.shader
    //       对于 command pass：不强制存在（此时 type != Material）
    std::string shaderName;

    // 来源：MaterialParser::parseTextures("textures") -> MaterialPass.textures
    //       对于 command pass：通常使用 source/target 表达（见下面字段），textures 可为空
    std::vector<TextureBinding> textures;

    // 来源：MaterialParser::parseCombos("combos") -> MaterialPass.combos（int only）
    std::map<std::string, int> combos;
    // Shader-authored combo defaults parsed from `// [COMBO]` metadata. These
    // stay separate from authored combos so runtime inference such as MASK
    // binding can still tell whether a wallpaper explicitly set a combo.
    std::map<std::string, int> comboDefaults;

    // 来源：ObjectParser::parseEffectPass（effect pass override） -> ImageEffectPassOverride.combos
    //       渲染侧在 CPass::setupShaders 里作为 overrideCombos 传给 Shader（Render/Objects/Effects/CPass.cpp）
    std::map<std::string, int> overrideCombos;

    // 来源：MaterialParser::parsePass("constantshadervalues") -> MaterialPass.constants
    //       以及 ObjectParser::parseEffectPass("constantshadervalues") -> ImageEffectPassOverride.constants
    // NOTE：本 Step 不做 uniform 注入，但需要保留这些“数据事实”供 Step-2 使用
    WallpaperEngine::Data::Model::ShaderConstantMap constants;
    WallpaperEngine::Data::Model::ShaderConstantMap overrideConstants;
    std::vector<ShaderConstantAnimation> constantAnimations;
    std::vector<std::string> timeStageConstantNames;
    std::vector<ScriptSharedColorBinding> scriptSharedColorBindings;
    // Source effect instance visibility. Dynamic/user-bound effects must stay
    // loaded so changing a project property can enable their passes later.
    WallpaperEngine::Data::Model::UserSettingUniquePtr effectVisible;

    // 来源：EffectParser::parseEffectPasses: pass.bind（TextureMap: index -> fbo name）
    //       渲染侧 CPass::resolveTexture 使用（Render/Objects/Effects/CPass.cpp::resolveTexture）
    std::map<int, std::string> binds;

    // 来源：EffectParser::parseEffectPasses: command/source/target
    //       渲染侧：CImage.cpp 处理 target，并对无 material 的 copy 创建虚拟 pass
    std::optional<std::string> source;
    std::optional<std::string> target;

    // Absolute index in the owning SceneObject::effectPasses vector.  When
    // present, this pass receives a value-only snapshot of that source pass's
    // material/override constants once per frame, after scripts/properties have
    // been evaluated and before any draw is encoded.  No script or animation is
    // duplicated.  This is used by explicit offline-generated helper passes;
    // normal authored passes leave it unset.
    std::optional<size_t> constantSourceEffectPass;
    // An explicit-target helper pass that must not advance the image chain's
    // logical draw cursor or participate in first/last blend relocation.
    // Default false; exported WE passes retain their historical behavior.
    bool auxiliary = false;
    // Set only by SceneLoader after the complete fragment and vertex entry
    // bodies match a conservative built-in semantic template. The renderer
    // never infers identity from a filename alone.
    CertifiedIdentityClass certifiedIdentityClass = CertifiedIdentityClass::None;

    // 来源：EffectParser::parseEffectPasses: command -> Command_Copy / Command_Swap
    //       MaterialParser::parsePasses 对应 type == Material
    PassType type = PassType::Material;

    // ---- render state (MaterialPass fields) ----
    // 来源：MaterialParser::parsePass("blending"/"cullmode"/"depthtest"/"depthwrite")
    // 目前 macOS-only 主要用 blending 来对齐 Linux 版效果；其他字段先保留。
    WallpaperEngine::Data::Model::BlendingMode blending = WallpaperEngine::Data::Model::BlendingMode_Normal;
    WallpaperEngine::Data::Model::CullingMode cullmode = WallpaperEngine::Data::Model::CullingMode_Disable;
    WallpaperEngine::Data::Model::DepthtestMode depthtest = WallpaperEngine::Data::Model::DepthtestMode_Disabled;
    WallpaperEngine::Data::Model::DepthwriteMode depthwrite = WallpaperEngine::Data::Model::DepthwriteMode_Disabled;

    enum class AlphaWritingMode {
        Default = 0,
        Enabled,
        Disabled,
    };
    AlphaWritingMode alphaWriting = AlphaWritingMode::Default;

    // 可选：该 pass 来源的 effect 实例名字（Image's effects[].name），用于 runtime 决策
    std::optional<std::string> effectName;
    // 可选：该 pass 来源的 effect 实例 id（Image's effects[].id）
    std::optional<int> effectInstanceId;
};

inline bool scenePassEffectVisible(const ScenePass& pass) {
    if (!pass.effectVisible || !pass.effectVisible->value) return true;
    return pass.effectVisible->value->getBool();
}

} // namespace SceneRuntime
