#include "SceneLoader.h"
#include "SceneParallaxPolicy.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>

#include <glm/glm.hpp>

#include "WallpaperEngine/Data/JSON.h"
#include "WallpaperEngine/Data/Builders/UserSettingBuilder.h"
#include "WallpaperEngine/Data/Parsers/PropertyParser.h"
#include "WallpaperEngine/Data/Parsers/PuppetParser.h"
#include "WallpaperEngine/Data/Parsers/UserSettingParser.h"
#include "WallpaperEngine/Data/Model/Property.h"
#include "WallpaperEngine/Data/Model/UserSetting.h"
#include "WallpaperEngine/Logging/Log.h"

#include "PuppetAnimationController.h"
#include "PuppetEffectRuntimePlan.h"
#include "PuppetSparseEffectPlan.h"
#include "RenderTargetNames.h"
#include "RuntimeEnvOptions.h"
#include "SceneAnimation.h"
#include "SceneAudioReactiveParsers.h"
#include "SceneCombosParser.h"
#include "SceneConstantAnimation.h"
#include "SceneEffectParsers.h"
#include "SceneFieldParsers.h"
#include "SceneModelGeometry.h"
#include "SceneModelParser.h"
#include "SceneProjectPropertiesParser.h"
#include "ScenePropertyReaders.h"
#include "ScenePuppetAnimationParser.h"
#include "SceneRuntimeInputParsers.h"
#include "SceneScriptedTransformParsers.h"
#include "SceneSettingClone.h"
#include "SceneShaderConstantParser.h"
#include "SceneValueStringify.h"
#include "UserSettingAccessors.h"
#include "SceneParticleObject.h"
#include "ScenePassModeParsers.h"
#include "SceneScriptSharedState.h"
#include "SceneShaderMetadata.h"
#include "SceneTimeStage.h"
#include "UserTextureBindings.h"

using JSON = WallpaperEngine::Data::JSON::JSON;
using namespace WallpaperEngine::Data::Model;
using namespace WallpaperEngine::Data::Parsers;

namespace SceneRuntime {
namespace {

// parseVec3String / parseVec3Flexible / parseSettingVec3Value / parseVec2String /
// parseVec2FlexibleValue / parseVec2Flexible / parseAlignmentMode / parseLightType /
// parseFloatFlexible now live in SceneFieldParsers.h (included above).

// parseBoolFlexibleOptional now lives in SceneFieldParsers.h (included above).

// parseFloatLike / parseTextLike / parseTextScriptProperties / floatFromDynamicValue /
// readScriptPropertyFloat / boolFromDynamicValue / readProjectPropertyBool / readProjectPropertyFloat
// now live in ScenePropertyReaders.h (included above).
// dynamicValueToString / jsonScalarToString live in SceneValueStringify.h (included above).

// compactScriptForPatternMatch / evaluateScriptedOriginProperties / isCanvasPositionScript /
// evaluateCanvasPositionScript now live in SceneScriptedTransformParsers.h (included above).

// parseAudioReactiveScaleConfig / parseAudioReactiveAnglesZScript / isScriptIdentChar /
// findBareValueAssignment / parseAudioReactiveScalarScript now live in
// SceneAudioReactiveParsers.h (included above).

static UserSettingUniquePtr parseTransformVec3Setting(const JSON& parent,
                                                      const char* key,
                                                      const Properties& properties,
                                                      const glm::vec3& def,
                                                      const glm::vec2& canvasSize) {
    const auto it = parent.find(key);
    if (it != parent.end()) {
        if (auto evaluated = evaluateCanvasPositionScript(*it, properties, canvasSize, def)) {
            return WallpaperEngine::Data::Builders::UserSettingBuilder::fromValue(*evaluated);
        }
        if (std::string(key) == "origin") {
            if (auto evaluated = evaluateScriptedOriginProperties(*it, properties, def)) {
                return WallpaperEngine::Data::Builders::UserSettingBuilder::fromValue(*evaluated);
            }
        }
    }
    return parent.user(key, properties, def);
}

// readScriptInitialProgress / readScriptPropertyBool now live in ScenePropertyReaders.h
// (included above).

// parsePuppetAnimationLayers now lives in ScenePuppetAnimationParser.h (included above).
// parseDependencies now lives in SceneFieldParsers.h (included above).
// floatOrDefault now lives in UserSettingAccessors.h (included above).

// vec3OrDefault now lives in UserSettingAccessors.h (included above).
// normalizeColorSettingIfNeeded now lives in UserSettingAccessors.h (included above).

// cloneUserSetting / cloneShaderConstantMap now live in SceneSettingClone.h (included above).

// settingJsonHasRuntimeInput / scriptFromSettingJson / appendScriptRuntimeBindings /
// settingHasRuntimeInput now live in SceneRuntimeInputParsers.h (included above).
// ---- helpers: property parsing ----
// 来源：src/WallpaperEngine/Data/Parsers/ProjectParser.cpp::parseProperties（private，逻辑在此复刻）
// parseProjectProperties / applyProjectPropertyEnvOverrides now live in
// SceneProjectPropertiesParser.h (included above).
// ---- helpers: textures/combos/constants parsing ----
// 来源：src/WallpaperEngine/Data/Parsers/MaterialParser.cpp::parseTextures
std::vector<TextureBinding> parseTextureBindingsArray(const JSON& it) {
    std::vector<TextureBinding> out;
    if (!it.is_array()) return out;

    int index = 0;
    for (const auto& cur : it) {
        if (!cur.is_null()) {
            if (cur.is_string()) {
                out.push_back(TextureBinding{.index = index, .name = cur.get<std::string>()});
            } else {
                // 对齐 MaterialParser：遇到非 string texture 记为 "" 并报错
                sLog.error("Detected a non-string texture, most likely a special value: ", cur.dump());
                out.push_back(TextureBinding{.index = index, .name = ""});
            }
        }
        index++;
    }

    return out;
}

// canonicalComboKey / parseCombosObjectIntOnly now live in SceneCombosParser.h (included above).

// 来源：src/WallpaperEngine/Data/Parsers/ShaderConstantParser.cpp::parse
// parseShaderConstants now lives in SceneShaderConstantParser.h (included above).

// ---- helpers: material render-state parsing ----
// 来源：src/WallpaperEngine/Data/Parsers/MaterialParser.cpp
// parseBlendMode / parseCullMode / parseDepthtestMode / parseDepthwriteMode now live in
// ScenePassModeParsers.h (included above).

// ---- helpers: effect parsing ----
// EffectFboDecl / EffectPassDecl / EffectDecl + parseEffectBinds / parseEffectFbos /
// parseEffectPasses / loadEffect now live in SceneEffectParsers.h (included above).

// ---- helpers: material parsing ----
// parseEffectCommandToType now lives in SceneEffectParsers.h (included above).

struct MaterialPassDecl {
    std::string shader;
    BlendingMode blending = BlendingMode_Normal;
    CullingMode cullmode = CullingMode_Disable;
    DepthtestMode depthtest = DepthtestMode_Disabled;
    DepthwriteMode depthwrite = DepthwriteMode_Disabled;
    ScenePass::AlphaWritingMode alphaWriting = ScenePass::AlphaWritingMode::Default;
    std::vector<TextureBinding> textures;
    std::map<std::string, int> combos;
    std::map<std::string, int> comboDefaults;
    ShaderConstantMap constants;
    std::vector<ShaderConstantAnimation> constantAnimations;
    std::vector<std::string> timeStageConstantNames;
    std::vector<ScriptSharedColorBinding> scriptSharedColorBindings;
    ScenePass::CertifiedIdentityClass certifiedIdentityClass =
        ScenePass::CertifiedIdentityClass::None;
};

std::string normalizedIdentityShaderSource(const std::string& source) {
    std::string withoutComments;
    withoutComments.reserve(source.size());
    for (size_t i = 0; i < source.size();) {
        if (i + 1 < source.size() && source[i] == '/' && source[i + 1] == '/') {
            while (i < source.size() && source[i] != '\n') ++i;
            continue;
        }
        if (i + 1 < source.size() && source[i] == '/' && source[i + 1] == '*') {
            i += 2;
            bool closed = false;
            while (i + 1 < source.size() &&
                   !(source[i] == '*' && source[i + 1] == '/')) {
                ++i;
            }
            if (i + 1 < source.size()) {
                i += 2;
                closed = true;
            }
            if (!closed) return {};
            continue;
        }
        withoutComments.push_back(source[i++]);
    }

    std::string normalized;
    normalized.reserve(withoutComments.size());
    for (const char byte : withoutComments) {
        const unsigned char c = static_cast<unsigned char>(byte);
        if (!std::isspace(c)) normalized.push_back(static_cast<char>(c));
    }
    return normalized;
}

ScenePass::CertifiedIdentityClass certifyIdentityShader(
    const std::string& shader,
    WallpaperEngine::Assets::AssetLocator& assets) {
    if (shader != "effects/opacity") return ScenePass::CertifiedIdentityClass::None;
    try {
        const std::string fragment = assets.fragmentShader(shader);
        const std::string vertex = assets.vertexShader(shader);
        if (fragment.find("#define") != std::string::npos ||
            fragment.find("#include") != std::string::npos ||
            vertex.find("#define") != std::string::npos ||
            vertex.find("#include") != std::string::npos) {
            return ScenePass::CertifiedIdentityClass::None;
        }
        // Compare the complete normalized sources, not only main().  A file
        // with the canonical entry body but an extra helper/overload or altered
        // global declaration is not the built-in semantic template.
        static const std::string kFragment = normalizedIdentityShaderSource(R"GLSL(
varying vec4 v_TexCoord;
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
uniform float g_UserAlpha;
void main() {
    vec4 albedo = texSample2D(g_Texture0, v_TexCoord.xy);
#if MASK
    float mask = texSample2D(g_Texture1, v_TexCoord.zw).r;
#else
    float mask = 1.0;
#endif
    albedo.a *= mask * g_UserAlpha;
    gl_FragColor = albedo;
}
)GLSL");
        static const std::string kVertex = normalizedIdentityShaderSource(R"GLSL(
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture1Resolution;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec4 v_TexCoord;
void main() {
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
    v_TexCoord.xy = a_TexCoord;
    v_TexCoord.zw = vec2(v_TexCoord.x * g_Texture1Resolution.z / g_Texture1Resolution.x,
                         v_TexCoord.y * g_Texture1Resolution.w / g_Texture1Resolution.y);
}
)GLSL");
        if (normalizedIdentityShaderSource(fragment) == kFragment &&
            normalizedIdentityShaderSource(vertex) == kVertex) {
            return ScenePass::CertifiedIdentityClass::NeutralOpacity;
        }
    } catch (...) {
    }
    return ScenePass::CertifiedIdentityClass::None;
}

std::vector<MaterialPassDecl> loadMaterialPasses(const std::string& filename, WallpaperEngine::Assets::AssetLocator& assets, const Properties& properties) {
    const auto materialJson = JSON::parse(assets.readString(filename));
    const auto passesJson = materialJson.require("passes", "Material must have passes to render");

    std::vector<MaterialPassDecl> out;
    if (!passesJson.is_array()) return out;

    for (const auto& cur : passesJson) {
        const auto textures = cur.optional("textures");
        const auto usertextures = cur.optional("usertextures");
        const auto combos = cur.optional("combos");
        const auto constants = cur.optional("constantshadervalues");

        const auto blending = cur.optional<std::string>("blending", std::string("normal"));
        // SCENE_MATERIAL_BLEND_LOG=1 — log every material-pass blending
        // string as parsed, so we can see whether any scene's materials
        // specify "alphatocoverage" that our parseBlendMode silently
        // collapses to "normal".  Important for DXT5 puppet textures
        // whose original WE material likely uses alphatocoverage to
        // suppress decompression halos.
        static const bool kBlendLog = []() {
            const char* s = ::getenv("SCENE_MATERIAL_BLEND_LOG");
            return s && s[0] == '1' && s[1] == '\0';
        }();
        if (kBlendLog) {
            sLog.out("[MatBlend] shader=", cur.require<std::string>("shader", ""),
                     " blending=", blending);
        }
        const auto cullmode = cur.optional<std::string>("cullmode", std::string("nocull"));
        const auto depthtest = cur.optional<std::string>("depthtest", std::string("disabled"));
        const auto depthwrite = cur.optional<std::string>("depthwrite", std::string("disabled"));
        const auto alphawriting = cur.optional<std::string>("alphawriting", std::string("default"));

        MaterialPassDecl p;
        p.shader = cur.require<std::string>("shader", "Material pass must have a shader");
        p.blending = parseBlendMode(blending);
        p.cullmode = parseCullMode(cullmode);
        p.depthtest = parseDepthtestMode(depthtest);
        p.depthwrite = parseDepthwriteMode(depthwrite);
        p.textures = textures.has_value() ? parseTextureBindingsArray(*textures) : std::vector<TextureBinding>{};
        if (usertextures.has_value()) applyUserTextureBindings(p.textures, *usertextures, properties);
        p.combos = combos.has_value() ? parseCombosObjectIntOnly(*combos) : std::map<std::string, int>{};
        p.comboDefaults = loadShaderComboDefaults(p.shader, assets);
        p.certifiedIdentityClass = certifyIdentityShader(p.shader, assets);
        p.constants = constants.has_value() ? parseShaderConstants(*constants, properties) : ShaderConstantMap{};
        p.constantAnimations = constants.has_value()
            ? parseShaderConstantAnimations(*constants, p.constants, false)
            : std::vector<ShaderConstantAnimation>{};
        p.timeStageConstantNames = constants.has_value()
            ? parseTimeStageConstantBindings(*constants)
            : std::vector<std::string>{};
        p.scriptSharedColorBindings = constants.has_value()
            ? parseScriptSharedColorBindings(*constants, false)
            : std::vector<ScriptSharedColorBinding>{};
        if (alphawriting == "enabled") {
            p.alphaWriting = ScenePass::AlphaWritingMode::Enabled;
        } else if (alphawriting == "disabled") {
            p.alphaWriting = ScenePass::AlphaWritingMode::Disabled;
        } else {
            p.alphaWriting = ScenePass::AlphaWritingMode::Default;
        }

        out.push_back(std::move(p));
    }

    return out;
}

// ---- helpers: model parsing (material + flags) ----
// struct ModelInfo + loadModelInfo now live in SceneModelParser.h (included above).

// ---- helpers: image effect overrides parsing ----
// 来源：src/WallpaperEngine/Data/Parsers/ObjectParser.cpp::parseEffect / parseEffectPass
struct ImageEffectOverrideDecl {
    std::map<std::string, int> combos;
    std::vector<TextureBinding> textures;
    ShaderConstantMap constants;
    std::vector<ShaderConstantAnimation> constantAnimations;
    // (constant name, audio binding) — populated for any constantshadervalues
    // entry whose JSON value is a script that matches the mumu-style
    // scalar-output audio preset.  Owner attaches one
    // AudioReactiveConstantBinding per (object, passIndex, constantName) at
    // the point where the override gets applied to a concrete pass.
    std::vector<std::pair<std::string, AudioReactiveScalar>> audioBindings;
    std::vector<std::string> timeStageConstantNames;
    std::vector<ScriptSharedColorBinding> scriptSharedColorBindings;
};

std::vector<ImageEffectOverrideDecl> parseImageEffectOverrides(const JSON& it, const Properties& properties) {
    std::vector<ImageEffectOverrideDecl> out;
    if (!it.is_array()) return out;

    for (const auto& cur : it) {
        const auto combos = cur.optional("combos");
        const auto textures = cur.optional("textures");
        const auto usertextures = cur.optional("usertextures");
        const auto constants = cur.optional("constantshadervalues");

        ImageEffectOverrideDecl ov;
        ov.combos = combos.has_value() ? parseCombosObjectIntOnly(*combos) : std::map<std::string, int>{};
        ov.textures = textures.has_value() ? parseTextureBindingsArray(*textures) : std::vector<TextureBinding>{};
        if (usertextures.has_value()) applyUserTextureBindings(ov.textures, *usertextures, properties);
        ov.constants = constants.has_value() ? parseShaderConstants(*constants, properties) : ShaderConstantMap{};
        ov.constantAnimations = constants.has_value()
            ? parseShaderConstantAnimations(*constants, ov.constants, true)
            : std::vector<ShaderConstantAnimation>{};
        ov.timeStageConstantNames = constants.has_value()
            ? parseTimeStageConstantBindings(*constants)
            : std::vector<std::string>{};
        ov.scriptSharedColorBindings = constants.has_value()
            ? parseScriptSharedColorBindings(*constants, true)
            : std::vector<ScriptSharedColorBinding>{};

        // Scan the raw constantshadervalues JSON for audio scripts.
        // parseShaderConstants above already consumed the script content into
        // a UserSetting and lost the JS source; re-walk the JSON here so we
        // can stash bindings alongside the parsed UserSetting values.
        if (constants.has_value() && constants->is_object()) {
            for (const auto& kv : constants->items()) {
                if (auto cfg = parseAudioReactiveScalarScript(kv.value())) {
                    ov.audioBindings.emplace_back(kv.key(), *cfg);
                }
            }
        }

        out.push_back(std::move(ov));
    }

    return out;
}

void registerRtIfNeeded(RenderTargetRegistry& rts, const std::string& name) {
    if (name.empty()) return;
    if (isRtName(name)) rts.create(name);
}

void appendMaterialPassDecls(SceneRuntime& runtime,
                             std::vector<ScenePass>& out,
                             std::vector<MaterialPassDecl>&& materialPasses) {
    for (auto& mp : materialPasses) {
        ScenePass p;
        p.type = PassType::Material;
        p.shaderName = mp.shader;
        p.blending = mp.blending;
        p.cullmode = mp.cullmode;
        p.depthtest = mp.depthtest;
        p.depthwrite = mp.depthwrite;
        p.alphaWriting = mp.alphaWriting;
        p.textures = mp.textures;
        p.combos = mp.combos;
        p.comboDefaults = mp.comboDefaults;
        p.constants = std::move(mp.constants);
        p.constantAnimations = std::move(mp.constantAnimations);
        p.timeStageConstantNames = std::move(mp.timeStageConstantNames);
        p.scriptSharedColorBindings = std::move(mp.scriptSharedColorBindings);
        p.certifiedIdentityClass = mp.certifiedIdentityClass;
        if (!p.timeStageConstantNames.empty()) {
            runtime.timeStage.hasBindings = true;
        }
        for (const auto& tb : p.textures) {
            registerRtIfNeeded(runtime.rts, tb.name);
        }
        out.push_back(std::move(p));
    }
}

static void parseParticleDefinition(SceneParticleObject& pobj,
                                    const JSON& particleJson,
                                    WallpaperEngine::Assets::AssetLocator& assets,
                                    const Properties& properties) {
    pobj.flags = particleJson.optional("flags", pobj.flags);
    // Particle-definition flag bit 2 is WE's 3-D/perspective-space marker.
    // Preset filenames often repeat the intent (rainperspective, etc.), but
    // that is only a naming convention: stock presets such as leaves5 carry
    // the same flag without "perspective" in their path.  The Windows Amiya
    // capture renders leaves5 at EID2102 through the perspective particle
    // camera, so keep the serialized flag as the authoritative signal.
    pobj.usesPerspectiveProjection =
        pobj.usesPerspectiveProjection ||
        ((pobj.flags & SceneParticleObject::kPerspectiveProjectionFlag) != 0u);
    pobj.maxCount = particleJson.optional("maxcount", pobj.maxCount);
    pobj.startTime = particleJson.optional("starttime", pobj.startTime);

    // Emitters.
    const auto emitterIt = particleJson.find("emitter");
    if (emitterIt != particleJson.end() && emitterIt->is_array() && !emitterIt->empty()) {
        pobj.emitters.clear();
        for (const auto& e0 : *emitterIt) {
            if (!e0.is_object()) continue;
            SceneParticleObject::ParticleEmitter emitter;
            const std::string ename = e0.optional<std::string>("name", "");
            if (ename == "sphererandom") emitter.type = SceneParticleObject::EmitterType::SphereRandom;
            else if (ename == "boxrandom") emitter.type = SceneParticleObject::EmitterType::BoxRandom;
            else emitter.type = SceneParticleObject::EmitterType::Unknown;

            emitter.flags = e0.optional("flags", emitter.flags);
            emitter.rate = e0.optional("rate", emitter.rate);
            emitter.duration = e0.optional("duration", emitter.duration);
            emitter.origin = parseVec3Flexible(e0, "origin", emitter.origin);
            emitter.directions = parseVec3Flexible(e0, "directions", emitter.directions);
            emitter.sign = parseVec3Flexible(e0, "sign", emitter.sign);
            emitter.distanceMin = parseVec3Flexible(e0, "distancemin", emitter.distanceMin);
            emitter.distanceMax = parseVec3Flexible(e0, "distancemax", emitter.distanceMax);
            emitter.instantaneous = e0.optional("instantaneous", emitter.instantaneous);
            emitter.speedMin = e0.optional("speedmin", emitter.speedMin);
            emitter.speedMax = e0.optional("speedmax", emitter.speedMax);
            emitter.controlPoint = e0.optional("controlpoint", emitter.controlPoint);

            pobj.emitters.push_back(emitter);
        }

        // Legacy single-emitter fields: mirror the first emitter for older code paths.
        if (!pobj.emitters.empty()) {
            const auto& e0 = pobj.emitters.front();
            pobj.emitterType = e0.type;
            pobj.rate = e0.rate;
            pobj.emitterOrigin = e0.origin;
            pobj.emitterDirections = e0.directions;
            pobj.distanceMin = e0.distanceMin;
            pobj.distanceMax = e0.distanceMax;
        }
    }

    // Control points (note: field is named "controlpoint").
    const auto controlPointsIt = particleJson.find("controlpoint");
    if (controlPointsIt != particleJson.end() && controlPointsIt->is_array()) {
        pobj.controlPoints.clear();
        for (const auto& cp : *controlPointsIt) {
            if (!cp.is_object()) continue;
            SceneParticleObject::ControlPoint def;
            def.id = cp.optional("id", def.id);
            def.flags = cp.optional("flags", def.flags);
            def.offset = parseVec3Flexible(cp, "offset", def.offset);
            def.lockToPointer = cp.optional("locktopointer", def.lockToPointer);
            pobj.controlPoints.push_back(def);
        }
    }

    // Child particle descriptors.
    const auto childrenIt = particleJson.find("children");
    if (childrenIt != particleJson.end() && childrenIt->is_array()) {
        pobj.children.clear();
        for (const auto& ch : *childrenIt) {
            if (!ch.is_object()) continue;
            SceneParticleObject::ChildParticle child;
            child.id = ch.optional("id", child.id);
            const std::string type = ch.optional<std::string>("type", "static");
            if (type == "static") child.type = SceneParticleObject::ChildType::Static;
            else if (type == "eventfollow") child.type = SceneParticleObject::ChildType::EventFollow;
            else if (type == "eventspawn") child.type = SceneParticleObject::ChildType::EventSpawn;
            else if (type == "eventdeath") child.type = SceneParticleObject::ChildType::EventDeath;
            else child.type = SceneParticleObject::ChildType::Unknown;
            child.name = ch.optional<std::string>("name", child.name);
            child.flags = ch.optional("flags", child.flags);
            child.controlPointStartIndex = ch.optional("controlpointstartindex", child.controlPointStartIndex);
            child.probability = ch.optional("probability", child.probability);
            child.maxCount = ch.optional("maxcount", child.maxCount);
            child.origin = parseVec3Flexible(ch, "origin", child.origin);
            child.angles = parseVec3Flexible(ch, "angles", child.angles);
            child.scale = parseVec3Flexible(ch, "scale", child.scale);
            pobj.children.push_back(std::move(child));
        }
    }

    // Initializers.
    const auto initIt = particleJson.find("initializer");
    if (initIt != particleJson.end() && initIt->is_array()) {
        pobj.initializerOrder.clear();
        for (const auto& init : *initIt) {
            const std::string name = init.optional<std::string>("name", "");
            if (name == "sizerandom") {
                pobj.initializerOrder.push_back(SceneParticleObject::InitializerKind::SizeRandom);
                pobj.hasSizeRandom = true;
                auto mn = init.user("min", properties, 0.0f);
                auto mx = init.user("max", properties, 20.0f);
                pobj.sizeMin = floatOrDefault(mn, pobj.sizeMin);
                pobj.sizeMax = floatOrDefault(mx, pobj.sizeMax);
                pobj.sizeExponent = init.optional("exponent", pobj.sizeExponent);
            } else if (name == "alpharandom") {
                pobj.initializerOrder.push_back(SceneParticleObject::InitializerKind::AlphaRandom);
                pobj.hasAlphaRandom = true;
                auto mn = init.user("min", properties, 0.05f);
                auto mx = init.user("max", properties, 1.0f);
                pobj.alphaMin = floatOrDefault(mn, pobj.alphaMin);
                pobj.alphaMax = floatOrDefault(mx, pobj.alphaMax);
                pobj.alphaExponent = init.optional("exponent", pobj.alphaExponent);
            } else if (name == "lifetimerandom") {
                pobj.initializerOrder.push_back(SceneParticleObject::InitializerKind::LifetimeRandom);
                pobj.hasLifetimeRandom = true;
                auto mn = init.user("min", properties, 0.0f);
                auto mx = init.user("max", properties, 1.0f);
                pobj.lifetimeMin = floatOrDefault(mn, pobj.lifetimeMin);
                pobj.lifetimeMax = floatOrDefault(mx, pobj.lifetimeMax);
            } else if (name == "colorrandom") {
                pobj.initializerOrder.push_back(SceneParticleObject::InitializerKind::ColorRandom);
                pobj.hasColorRandom = true;
                auto mn = init.user("min", properties, glm::vec3(0.0f));
                auto mx = init.user("max", properties, glm::vec3(255.0f));
                normalizeColorSettingIfNeeded(mn);
                normalizeColorSettingIfNeeded(mx);
                pobj.colorMin = vec3OrDefault(mn, pobj.colorMin);
                pobj.colorMax = vec3OrDefault(mx, pobj.colorMax);
            } else if (name == "velocityrandom") {
                pobj.initializerOrder.push_back(SceneParticleObject::InitializerKind::VelocityRandom);
                pobj.hasVelocityRandom = true;
                pobj.velocityMin = parseVec3Flexible(init, "min", pobj.velocityMin);
                pobj.velocityMax = parseVec3Flexible(init, "max", pobj.velocityMax);
            } else if (name == "rotationrandom") {
                pobj.initializerOrder.push_back(SceneParticleObject::InitializerKind::RotationRandom);
                pobj.hasRotationRandom = true;
                if (init.find("min") != init.end() && init.find("max") != init.end()) {
                    if (init["min"].is_number() || init["max"].is_number()) {
                        const float mn = parseFloatFlexible(init, "min", 0.0f);
                        const float mx = parseFloatFlexible(init, "max", 0.0f);
                        pobj.rotationMin = glm::vec3(0.0f, 0.0f, mn);
                        pobj.rotationMax = glm::vec3(0.0f, 0.0f, mx);
                    } else {
                        pobj.rotationMin = parseVec3Flexible(init, "min", glm::vec3(0.0f));
                        pobj.rotationMax = parseVec3Flexible(init, "max", glm::vec3(0.0f));
                    }
                } else {
                    // Common case: no explicit range -> random full rotation.
                    pobj.rotationMin = glm::vec3(0.0f, 0.0f, 0.0f);
                    pobj.rotationMax = glm::vec3(0.0f, 0.0f, 6.28318530718f);
                }
            } else if (name == "angularvelocityrandom") {
                pobj.initializerOrder.push_back(SceneParticleObject::InitializerKind::AngularVelocityRandom);
                pobj.hasAngularVelocityRandom = true;
                pobj.angularVelocityMin = parseVec3Flexible(init, "min", glm::vec3(0.0f));
                pobj.angularVelocityMax = parseVec3Flexible(init, "max", glm::vec3(0.0f));
            } else if (name == "turbulentvelocityrandom") {
                pobj.initializerOrder.push_back(SceneParticleObject::InitializerKind::TurbulentVelocityRandom);
                pobj.hasTurbulentVelocityRandom = true;
                pobj.turbulentScale = init.optional("scale", pobj.turbulentScale);
                // Reference Windows WE (IDA sub_140186070) installs defaults
                // speedmin=100 / speedmax=250 for turbulentvelocityrandom when
                // the JSON omits the field.  long_island sparks
                // (new_particle_system.json) relies on this: it specifies only
                // `scale=0.1` and counts on the defaulted speed to seed the
                // ember drift.  Our previous 0.0 default silently disabled
                // the initializer entirely.
                // Defaults match the Wallpaper Engine scene contract.
                // (ObjectParser.cpp turbulentvelocityrandom block).
                // Real WE binary defaults are unknown — IDA case 8 of
                // sub_1401F1210 reads forward.y/forward.z/right.x as the
                // input vec, all of which default to 0 in JSON when the
                // field is absent, so this initializer contributes zero
                // velocity for ember_small-style presets without explicit
                // forward/right fields.
                // Defaults reverted from upstream's 0/100 to 100/250
                // because the user's Windows WE probe (test 03 of
                // /tmp/we_probe/) demonstrated that the baseline real-
                // WE render of ember_small matches when JSON explicitly
                // adds these values — the upstream 0/100 produces
                // sparks too slow to escape the halo radius (~250 px).
                pobj.turbulentSpeedMin = init.optional("speedmin", 100.0f);
                pobj.turbulentSpeedMax = init.optional("speedmax", 250.0f);
                pobj.turbulentTimescale = init.optional("timescale", 1.0f);
                pobj.turbulentPhaseMax = init.optional("phasemax", 0.0f);
                pobj.turbulentVectorParametersAuthored =
                    init.find("forward") != init.end() ||
                    init.find("right") != init.end() ||
                    init.find("offset") != init.end();
                pobj.turbulentForward = parseVec3Flexible(init, "forward", pobj.turbulentForward);
                pobj.turbulentRight = parseVec3Flexible(init, "right", pobj.turbulentRight);
                pobj.turbulentOffset = init.optional("offset", 0.0f);
                pobj.turbulentScale = init.optional("scale", pobj.turbulentScale);
            }
        }
    }

    // Operators.
    const auto opIt = particleJson.find("operator");
    if (opIt != particleJson.end() && opIt->is_array()) {
        for (const auto& op : *opIt) {
            const std::string name = op.optional<std::string>("name", "");
            if (name == "movement") {
                pobj.opMovement = true;
                pobj.gravity = parseVec3Flexible(op, "gravity", pobj.gravity);
                pobj.drag = op.optional("drag", pobj.drag);
            } else if (name == "angularmovement") {
                pobj.opAngularMovement = true;
                pobj.angularDrag = op.optional("drag", pobj.angularDrag);
                pobj.angularForce = parseVec3Flexible(op, "force", pobj.angularForce);
            } else if (name == "alphafade") {
                pobj.opAlphaFade = true;
                // Keep defaults aligned with ObjectParser::parseParticleOperator /
                // CParticle::createAlphaFadeOperator. Missing fadeouttime still
                // fades over the back half of life; otherwise particles pop when
                // their lifetime expires (over_seas EID1386-1694).
                pobj.fadeIn = op.optional("fadeintime", 0.5f);
                pobj.fadeOut = op.optional("fadeouttime", 0.5f);
            } else if (name == "sizechange") {
                pobj.opSizeChange = true;
                SceneParticleObject::ScalarChangeOp change;
                change.startTime = op.optional("starttime", change.startTime);
                change.endTime = op.optional("endtime", change.endTime);
                change.startValue = op.optional("startvalue", change.startValue);
                change.endValue = op.optional("endvalue", change.endValue);
                pobj.sizeChanges.push_back(change);
                pobj.sizeChangeStartTime = change.startTime;
                pobj.sizeChangeEndTime = change.endTime;
                pobj.sizeChangeStartValue = change.startValue;
                pobj.sizeChangeEndValue = change.endValue;
            } else if (name == "alphachange") {
                pobj.opAlphaChange = true;
                pobj.alphaChangeStartTime = op.optional("starttime", pobj.alphaChangeStartTime);
                pobj.alphaChangeEndTime = op.optional("endtime", pobj.alphaChangeEndTime);
                pobj.alphaChangeStartValue = op.optional("startvalue", pobj.alphaChangeStartValue);
                pobj.alphaChangeEndValue = op.optional("endvalue", pobj.alphaChangeEndValue);
            } else if (name == "colorchange") {
                pobj.opColorChange = true;
                pobj.colorChangeStartTime = op.optional("starttime", pobj.colorChangeStartTime);
                pobj.colorChangeEndTime = op.optional("endtime", pobj.colorChangeEndTime);
                {
                    auto sv = op.user("startvalue", properties, glm::vec3(1.0f));
                    auto ev = op.user("endvalue", properties, glm::vec3(1.0f));
                    normalizeColorSettingIfNeeded(sv);
                    normalizeColorSettingIfNeeded(ev);
                    pobj.colorChangeStartValue = vec3OrDefault(sv, pobj.colorChangeStartValue);
                    pobj.colorChangeEndValue = vec3OrDefault(ev, pobj.colorChangeEndValue);
                }
            } else if (name == "oscillateposition") {
                pobj.opOscillatePosition = true;
                pobj.oscPosMask = parseVec3Flexible(op, "mask", pobj.oscPosMask);
                pobj.oscPosFreqMin = op.optional("frequencymin", pobj.oscPosFreqMin);
                pobj.oscPosFreqMax = op.optional("frequencymax", pobj.oscPosFreqMax);
                pobj.oscPosPhaseMin = op.optional("phasemin", pobj.oscPosPhaseMin);
                pobj.oscPosPhaseMax = op.optional("phasemax", pobj.oscPosPhaseMax);
                pobj.oscPosScaleMin = op.optional("scalemin", pobj.oscPosScaleMin);
                pobj.oscPosScaleMax = op.optional("scalemax", pobj.oscPosScaleMax);
            } else if (name == "oscillatealpha") {
                pobj.opOscillateAlpha = true;
                pobj.oscAlphaFreqMin = op.optional("frequencymin", pobj.oscAlphaFreqMin);
                pobj.oscAlphaFreqMax = op.optional("frequencymax", pobj.oscAlphaFreqMax);
                pobj.oscAlphaPhaseMin = op.optional("phasemin", pobj.oscAlphaPhaseMin);
                pobj.oscAlphaPhaseMax = op.optional("phasemax", pobj.oscAlphaPhaseMax);
                pobj.oscAlphaScaleMin = op.optional("scalemin", pobj.oscAlphaScaleMin);
                pobj.oscAlphaScaleMax = op.optional("scalemax", pobj.oscAlphaScaleMax);
            } else if (name == "oscillatesize") {
                pobj.opOscillateSize = true;
                pobj.oscSizeFreqMin = op.optional("frequencymin", pobj.oscSizeFreqMin);
                pobj.oscSizeFreqMax = op.optional("frequencymax", pobj.oscSizeFreqMax);
                pobj.oscSizePhaseMin = op.optional("phasemin", pobj.oscSizePhaseMin);
                pobj.oscSizePhaseMax = op.optional("phasemax", pobj.oscSizePhaseMax);
                pobj.oscSizeScaleMin = op.optional("scalemin", pobj.oscSizeScaleMin);
                pobj.oscSizeScaleMax = op.optional("scalemax", pobj.oscSizeScaleMax);
            } else if (name == "controlpointattract") {
                pobj.opControlPointAttract = true;
                const int opControlPoint = op.optional("controlpoint", 0);
                const glm::vec3 opOrigin = parseVec3Flexible(op, "origin", glm::vec3(0.0f));
                const float opScale = op.optional("scale", 0.0f);
                const float opThreshold = op.optional("threshold", 0.0f);
                pobj.controlPoint = opControlPoint;
                pobj.controlPointOrigin = opOrigin;
                pobj.controlPointScale = opScale;
                pobj.controlPointThreshold = opThreshold;
                SceneParticleObject::ControlPointAttractOp attract;
                attract.controlPoint = opControlPoint;
                attract.origin = opOrigin;
                attract.scale = opScale;
                attract.threshold = opThreshold;
                pobj.controlPointAttractOps.push_back(attract);
            } else if (name == "vortex") {
                pobj.opVortex = true;
                SceneParticleObject::VortexOp vortex;
                vortex.controlPoint = op.optional("controlpoint", 0);
                vortex.axis = parseVec3Flexible(op, "axis", vortex.axis);
                vortex.offset = parseVec3Flexible(op, "offset", vortex.offset);
                vortex.distanceInner = op.optional("distanceinner", vortex.distanceInner);
                vortex.distanceOuter = op.optional("distanceouter", vortex.distanceOuter);
                vortex.speedInner = op.optional("speedinner", vortex.speedInner);
                vortex.speedOuter = op.optional("speedouter", vortex.speedOuter);
                vortex.audioProcessingMode = op.optional("audioprocessingmode", vortex.audioProcessingMode);
                pobj.vortexOps.push_back(vortex);
            } else if (name == "turbulence") {
                // The `turbulence` per-frame OPERATOR — distinct from the
                // `turbulentvelocityrandom` INITIALIZER above.  WE binary
                // (sub_140189BF0) defaults: timescale=1, mask="1 1 1",
                // scale=0.5, speedmin/max=0, phasemin/max=0.
                pobj.opTurbulenceContinuous = true;
                pobj.turbOpMask = parseVec3Flexible(op, "mask", glm::vec3(1.0f));
                pobj.turbOpScale = op.optional("scale", 0.5f);
                pobj.turbOpSpeedMin = op.optional("speedmin", 0.0f);
                pobj.turbOpSpeedMax = op.optional("speedmax", 0.0f);
                pobj.turbOpPhaseMin = op.optional("phasemin", 0.0f);
                pobj.turbOpPhaseMax = op.optional("phasemax", 0.0f);
                pobj.turbOpTimescale = op.optional("timescale", 1.0f);
                pobj.turbOpAudioProcessingMode =
                    op.optional("audioprocessingmode", 0);
                pobj.turbOpAudioProcessingBounds = parseVec2Flexible(
                    op, "audioprocessingbounds", glm::vec2(0.0f, 1.0f));
                pobj.turbOpAudioProcessingFrequencyEnd =
                    op.optional("audioprocessingfrequencyend", 64);
            }
        }
    }

    // Animation settings (particle root, matches Linux ObjectParser).
    {
        const auto animModeIt = particleJson.find("animationmode");
        pobj.hasExplicitAnimationMode = (animModeIt != particleJson.end() && !animModeIt->is_null());
        const std::string animMode = particleJson.optional<std::string>("animationmode", "sequence");
        if (animMode == "clamp" || animMode == "once") pobj.animationMode = 1;
        else if (animMode == "randomframe") pobj.animationMode = 2;
        else pobj.animationMode = 0; // loop/sequence
        const auto seqMultIt = particleJson.find("sequencemultiplier");
        pobj.hasExplicitSequenceMultiplier = (seqMultIt != particleJson.end() && !seqMultIt->is_null());
        pobj.sequenceMultiplier = particleJson.optional("sequencemultiplier", pobj.sequenceMultiplier);
    }

    const auto rendererIt = particleJson.find("renderer");
    if (rendererIt != particleJson.end() && rendererIt->is_array() && !rendererIt->empty()) {
        const auto& r0 = (*rendererIt)[0];
        const std::string rname = r0.optional<std::string>("name", "sprite");
        if (rname == "spritetrail") pobj.rendererType = SceneParticleObject::RendererType::SpriteTrail;
        else if (rname == "ropetrail") pobj.rendererType = SceneParticleObject::RendererType::RopeTrail;
        else if (rname == "rope") pobj.rendererType = SceneParticleObject::RendererType::Rope;
        else if (rname == "sprite") pobj.rendererType = SceneParticleObject::RendererType::Sprite;
        else pobj.rendererType = SceneParticleObject::RendererType::Unknown;

        pobj.trailLength = r0.optional("length", pobj.trailLength);
        const bool hasMaxLength = r0.find("maxlength") != r0.end();
        pobj.trailMaxLength = r0.optional("maxlength", pobj.trailMaxLength);
        pobj.trailMinLength = r0.optional("minlength", pobj.trailMinLength);
        pobj.trailSubdivision = r0.optional("subdivision", pobj.trailSubdivision);
        if (pobj.rendererType == SceneParticleObject::RendererType::RopeTrail) {
            // IDA sub_14018C1A0 injects the omitted `segments=4` default;
            // sub_14018FC90 then parses it independently from spline
            // subdivision and clamps it to [2, 32]. EID508's four records per
            // mature particle corroborate that path. sub_1401975D0 sets the
            // snapshot interval to length/segments (3/4 = 0.75 s for Arona).
            pobj.trailSegments = std::clamp(r0.optional("segments", 4), 2, 32);
            // EID508's default RopeTrail compiles TRAILSUBDIVISION=1, giving
            // two cubic pieces per source history segment.
            pobj.trailSubdivision = r0.optional("subdivision", 1);
            if (pobj.trailSubdivision < 0) pobj.trailSubdivision = 0;
            if (pobj.trailSubdivision > 32) pobj.trailSubdivision = 32;
            pobj.trailFadeAlpha = r0.optional("fadealpha", pobj.trailFadeAlpha);
            pobj.trailFadeSize = r0.optional("fadesize", pobj.trailFadeSize);
            pobj.trailUVScrolling = r0.optional("uvscrolling", pobj.trailUVScrolling);
        }
        pobj.rendererOrientation =
            parseParticleRendererOrientation(r0, "orientation", pobj.rendererOrientation);
        pobj.rendererFlags = r0.optional("flags", pobj.rendererFlags);
        if (pobj.rendererType != SceneParticleObject::RendererType::RopeTrail &&
            pobj.trailSubdivision < 1) {
            pobj.trailSubdivision = 1;
        }

        // For plain "rope" without explicit length: WE renders the particle
        // ribbon along its lifetime velocity vector at full extent.
        if (pobj.rendererType == SceneParticleObject::RendererType::Rope && pobj.trailLength <= 0.0f) {
            pobj.trailLength = 1.0f;
        }

        // SpriteTrail max-length default. RopeTrail is a distinct renderer in
        // the Windows parser: it consumes length/segments/subdivision/fades/UV
        // fields, but has no min/max-length fields. The Metal path therefore
        // reconstructs it from per-particle position history instead of
        // routing it through SpriteTrail's instantaneous-velocity stretch.
        // The TRAILRENDERER vertex shader (genericparticle.vert L88) computes:
        //   trailExtent = max(g_RenderVar0.z, min(velocityMag * g_RenderVar0.x, g_RenderVar0.y))
        // where x=length, y=maxLength, z=minLength.  If maxLength is 0 (the
        // default when JSON omits it), the inner min() always returns 0 and
        // the trail collapses to a single point — sparks become invisible.
        // Original WE supplies 10.0 for omitted maxLength (long_island
        // EID730 GS cbuffer: g_RenderVar0 = 0.007,10,0,20), so use that
        // instead of an effectively infinite cap.
        const bool isAnyTrail = (pobj.rendererType == SceneParticleObject::RendererType::SpriteTrail ||
                                 pobj.rendererType == SceneParticleObject::RendererType::RopeTrail ||
                                 pobj.rendererType == SceneParticleObject::RendererType::Rope);
        pobj.ignoreStartTimeDelay = isAnyTrail;
        if (pobj.rendererType == SceneParticleObject::RendererType::SpriteTrail &&
            pobj.trailMaxLength <= 0.0f) {
            pobj.trailMaxLength = 10.0f;
        }

        // (Earlier I tried a ×100 boost for tiny `length` values, but that
        // misread the shader formula — common_particles.h:51 multiplies the
        // trail extent BY THE PARTICLE SIZE inside ComputeParticlePosition,
        // so length=0.007 with velocity=125 and size=90 already produces a
        // 78-px streak (90 * 125 * 0.007 = 78), well within visible range.
        // The previous boost over-elongated mumu rain by saturating its
        // maxlength cap.  No length scaling is needed — the bug was missing
        // velocity from the unimplemented `turbulence` per-frame operator,
        // which the stop-gap turbulentvelocityrandom-piggyback now supplies.)
        (void)hasMaxLength;
    }

    // Material (particles reference materials directly, not models).
    const auto materialIt = particleJson.find("material");
    if (materialIt != particleJson.end() && materialIt->is_string()) {
        const std::string materialFile = materialIt->get<std::string>();
        auto passes = loadMaterialPasses(materialFile, assets, properties);
        if (!passes.empty()) {
            pobj.blendingMode = (int)passes[0].blending;
            for (const auto& tb : passes[0].textures) {
                if (tb.index == 0 && !tb.name.empty()) {
                    pobj.texture0 = tb.name;
                    break;
                }
            }

            // Shader constants (genericparticle).  Material JSONs in WE
            // can use EITHER the shader-uniform name (g_Overbright) OR
            // the editor-property name from the shader doc-comment
            // (ui_editor_properties_overbright).  long_island's
            // materials/particle/ember_1.json uses the editor name and
            // sets overbright=2 — without checking that key we leave
            // sparks at default 1.0, which produces invisible-grey
            // ember sprites instead of the brighter look real WE has.
            const auto& constants = passes[0].constants;
            if (auto it = constants.find("g_Overbright"); it != constants.end()) {
                pobj.overbright = floatOrDefault(it->second, pobj.overbright);
            } else if (auto it = constants.find("ui_editor_properties_overbright"); it != constants.end()) {
                pobj.overbright = floatOrDefault(it->second, pobj.overbright);
            }
            if (auto it = constants.find("g_CutoutStart"); it != constants.end()) {
                pobj.cutoutStart = floatOrDefault(it->second, pobj.cutoutStart);
            }
            if (auto it = constants.find("g_CutoutEnd"); it != constants.end()) {
                pobj.cutoutEnd = floatOrDefault(it->second, pobj.cutoutEnd);
            }
            if (auto it = constants.find("g_CutoutOpacity"); it != constants.end()) {
                pobj.cutoutOpacity = floatOrDefault(it->second, pobj.cutoutOpacity);
            }

            // Combo: CUTOUT
            if (auto it = passes[0].combos.find("CUTOUT"); it != passes[0].combos.end()) {
                pobj.cutoutEnabled = (it->second != 0);
            }
            if (auto it = passes[0].combos.find("ALPHATOCOVERAGE"); it != passes[0].combos.end()) {
                pobj.alphaToCoverage = (it->second != 0);
            }
            if (auto it = passes[0].combos.find("SPRITESHEETBLEND"); it != passes[0].combos.end()) {
                pobj.spritesheetBlend = (it->second != 0);
            }
            if (auto it = passes[0].combos.find("SPRITESHEETBLENDNPOT"); it != passes[0].combos.end()) {
                pobj.spritesheetBlendNPOT = (it->second != 0);
            }

            // NEW: Advanced feature combos (NORMALMAP, REFRACT, LIGHTING)
            if (auto it = passes[0].combos.find("NORMALMAP"); it != passes[0].combos.end()) {
                pobj.normalmapEnabled = (it->second != 0);
            }
            if (auto it = passes[0].combos.find("REFRACT"); it != passes[0].combos.end()) {
                pobj.refractEnabled = (it->second != 0);
            }
            if (auto it = passes[0].combos.find("LIGHTING"); it != passes[0].combos.end()) {
                pobj.lightingEnabled = (it->second != 0);
            }
            if (auto it = passes[0].combos.find("DOUBLESIDEDLIGHTING"); it != passes[0].combos.end()) {
                pobj.doubleSidedLighting = (it->second != 0);
            }
            if (auto it = passes[0].combos.find("FOG"); it != passes[0].combos.end()) {
                pobj.fogEnabled = (it->second != 0);
            }

            // NEW: Material constants for advanced features
            if (auto it = constants.find("g_RefractAmount"); it != constants.end()) {
                pobj.refractStrength = floatOrDefault(it->second, pobj.refractStrength);
            } else if (auto it = constants.find("g_RefractStrength"); it != constants.end()) {
                pobj.refractStrength = floatOrDefault(it->second, pobj.refractStrength);
            } else if (auto it = constants.find("ui_editor_properties_refract_amount"); it != constants.end()) {
                pobj.refractStrength = floatOrDefault(it->second, pobj.refractStrength);
            }
            if (auto it = constants.find("g_LightAmbientColor"); it != constants.end()) {
                pobj.lightAmbientColor = vec3OrDefault(it->second, pobj.lightAmbientColor);
            }
            if (auto it = constants.find("g_LightSkylightColor"); it != constants.end()) {
                pobj.lightSkylightColor = vec3OrDefault(it->second, pobj.lightSkylightColor);
            }
            if (auto it = constants.find("g_LightSunColor"); it != constants.end()) {
                pobj.lightSunColor = vec3OrDefault(it->second, pobj.lightSunColor);
            }
            if (auto it = constants.find("g_LightSunDir"); it != constants.end()) {
                pobj.lightSunDir = normalize(vec3OrDefault(it->second, pobj.lightSunDir));
            }
            if (auto it = constants.find("g_FogStartDistance"); it != constants.end()) {
                pobj.fogStartDistance = floatOrDefault(it->second, pobj.fogStartDistance);
            }
            if (auto it = constants.find("g_FogEndDistance"); it != constants.end()) {
                pobj.fogEndDistance = floatOrDefault(it->second, pobj.fogEndDistance);
            }
            if (auto it = constants.find("g_FogColor"); it != constants.end()) {
                pobj.fogColor = vec3OrDefault(it->second, pobj.fogColor);
            }

            // Texture bindings for advanced features
            if (passes[0].textures.size() > 1) {
                pobj.texture1_normalmap = passes[0].textures[1].name;
                if ((pobj.refractEnabled || pobj.lightingEnabled) &&
                    passes[0].combos.find("NORMALMAP") == passes[0].combos.end()) {
                    pobj.normalmapEnabled = true;
                }
            }
            if (passes[0].textures.size() > 2) {
                pobj.texture2_refraction = passes[0].textures[2].name;
            }
        }
    }
}

// --- SCENE_JS_RUNTIME=1 capture: collect raw object scripts + user properties.
//     Pure data, NO JavaScriptCore dependency here — the renderer builds the runtime. ---
bool jsRuntimeEnabled() {
    static const bool on = [] {
        const char* v = ::getenv("SCENE_JS_RUNTIME");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

void collectJsScripts(const JSON& node, int objId, const std::string& objName,
                      const std::string& path, const std::string& containingKey,
                      std::vector<CapturedScript>& out) {
    if (node.is_object()) {
        for (auto it = node.begin(); it != node.end(); ++it) {
            if (it.key() == "script" && it.value().is_string()) {
                std::string s = it.value().get<std::string>();
                std::string scriptPropertiesJson = "{}";
                if (const auto propsIt = node.find("scriptproperties");
                    propsIt != node.end() && propsIt->is_object()) {
                    scriptPropertiesJson = propsIt->dump();
                }
                // boundProperty = the key whose object holds this script (handles names
                // that themselves contain '/', e.g. constant "Lower/Upper Bar Bounds").
                if (!s.empty()) out.push_back({objId, objName, path, containingKey, std::move(s),
                                               std::move(scriptPropertiesJson)});
            } else {
                collectJsScripts(it.value(), objId, objName, path + "/" + it.key(), it.key(), out);
            }
        }
    } else if (node.is_array()) {
        for (std::size_t i = 0; i < node.size(); ++i)
            collectJsScripts(node[i], objId, objName, path + "[" + std::to_string(i) + "]", containingKey, out);
    }
}

std::string buildUserPropertiesJson(const JSON& projectJson) {
    JSON out = JSON::object();
    if (const auto genIt = projectJson.find("general"); genIt != projectJson.end()) {
        if (const auto propIt = genIt->find("properties");
            propIt != genIt->end() && propIt->is_object()) {
            for (auto it = propIt->begin(); it != propIt->end(); ++it) {
                if (!it.value().is_object()) continue;
                const auto vIt = it.value().find("value");
                if (vIt == it.value().end()) continue;
                const auto tIt = it.value().find("type");
                const std::string type = (tIt != it.value().end() && tIt->is_string()) ? tIt->get<std::string>() : "";
                // WE exposes color properties to scripts as Vec3 {x,y,z}, not "r g b".
                if (type == "color" && vIt->is_string()) {
                    float r = 1.f, g = 1.f, b = 1.f;
                    std::sscanf(vIt->get<std::string>().c_str(), "%f %f %f", &r, &g, &b);
                    out[it.key()] = JSON{{"x", r}, {"y", g}, {"z", b}};
                } else {
                    out[it.key()] = *vIt;
                }
            }
        }
    }
    return out.dump();
}

JSON dynamicValueJson(const WallpaperEngine::Data::Model::DynamicValue& value) {
    using WallpaperEngine::Data::Model::DynamicValue;
    switch (value.getType()) {
        case DynamicValue::Vec4: {
            const glm::vec4 v = value.getVec4();
            return JSON{{"x", v.x}, {"y", v.y}, {"z", v.z}, {"w", v.w}};
        }
        case DynamicValue::Vec3: {
            const glm::vec3 v = value.getVec3();
            return JSON{{"x", v.x}, {"y", v.y}, {"z", v.z}};
        }
        case DynamicValue::Vec2: {
            const glm::vec2 v = value.getVec2();
            return JSON{{"x", v.x}, {"y", v.y}};
        }
        case DynamicValue::IVec4: {
            const glm::ivec4 v = value.getIVec4();
            return JSON{{"x", v.x}, {"y", v.y}, {"z", v.z}, {"w", v.w}};
        }
        case DynamicValue::IVec3: {
            const glm::ivec3 v = value.getIVec3();
            return JSON{{"x", v.x}, {"y", v.y}, {"z", v.z}};
        }
        case DynamicValue::IVec2: {
            const glm::ivec2 v = value.getIVec2();
            return JSON{{"x", v.x}, {"y", v.y}};
        }
        case DynamicValue::Float:
            return value.getFloat();
        case DynamicValue::Int:
            return value.getInt();
        case DynamicValue::Boolean:
            return value.getBool();
        case DynamicValue::String:
            return value.getString();
        case DynamicValue::Null:
        default:
            return nullptr;
    }
}

std::string buildUserPropertiesJson(const Properties& properties) {
    JSON out = JSON::object();
    for (const auto& [name, property] : properties) {
        if (!property) continue;
        out[name] = dynamicValueJson(*property);
    }
    return out.dump();
}

} // namespace

SceneRuntime loadScene(const std::string& projectJsonPath, WallpaperEngine::Assets::AssetLocator& assets) {
    SceneRuntime runtime;

    const auto objectDebugFilter = []() -> std::string {
        const char* v = ::getenv("SCENE_OBJECT_DEBUG_FILTER");
        return v ? std::string(v) : std::string();
    }();
    const bool objectDebugEnabled = !objectDebugFilter.empty();

    // 对齐渲染侧：CWallpaper::setupFramebuffers 创建 full-frame RT 和用于材质反射的 mipmapped snapshot RT
    runtime.rts.create("_rt_FullFrameBuffer", {.scale = 1.0f, .unique = false});
    runtime.rts.create("_rt_FullFrameBuffer_Copy", {.scale = 1.0f, .unique = false});
    runtime.rts.create("_rt_MipMappedFrameBuffer", {.scale = 1.0f, .unique = false, .mipmapped = true});

    // 对齐渲染侧：CScene::setupFramebuffers 创建的 scene 级 RT（这里只注册名字，不创建资源）
    runtime.rts.create("_rt_shadowAtlas", {.scale = 1.0f, .unique = false});
    runtime.rts.alias("_alias_lightCookie", "_rt_shadowAtlas");
    runtime.rts.create("_rt_4FrameBuffer", {.scale = 0.25f, .unique = false});
    runtime.rts.create("_rt_8FrameBuffer", {.scale = 0.125f, .unique = false});
    runtime.rts.create("_rt_Bloom", {.scale = 0.125f, .unique = false});

    const auto projectJson = JSON::parse(assets.readString(projectJsonPath));

    // 兼容两种入口：
    // 1) project wrapper（含 type/file/properties）
    // 2) 直接导出的 scene.json（顶层就是 camera/general/objects，没有 type/file）
    Properties properties;
    JSON sceneJson;

    const auto directObjects = projectJson.find("objects");
    if (directObjects != projectJson.end() && directObjects->is_array()) {
        sceneJson = projectJson;
        properties = Properties{};
    } else {
        std::string type = projectJson.require<std::string>("type", "Project type missing");
        std::ranges::transform(type, type.begin(), ::tolower);
        if (type != "scene") {
            sLog.exception("SceneLoader only supports project type 'scene' in Step-1. type=", type);
        }

        properties = parseProjectProperties(projectJson);
        applyProjectPropertyEnvOverrides(properties);

        const std::string sceneFile = projectJson.require<std::string>("file", "Project's main file missing");
        sceneJson = JSON::parse(assets.readString(sceneFile));
    }
    runtime.properties = properties;
    if (jsRuntimeEnabled()) {
        runtime.userPropertiesJson = properties.empty()
            ? buildUserPropertiesJson(projectJson)
            : buildUserPropertiesJson(properties);
    }
    configureTimeStageRuntime(runtime.timeStage, properties);

    auto enableAudioFromGeneral = [&](const JSON& json) {
        const auto generalIt = json.find("general");
        if (generalIt == json.end() || !generalIt->is_object()) return;
        if (auto enabled = parseBoolFlexibleOptional(*generalIt, "supportsaudioprocessing")) {
            runtime.audio.enabled = runtime.audio.enabled || *enabled;
        }
    };
    enableAudioFromGeneral(projectJson);
    enableAudioFromGeneral(sceneJson);

    // Scene format version. Controls coordinate conventions: v4+ scenes
    // author object origins in Y-up (0 at scene bottom) while older v1/v3
    // scenes use screen Y-down.  See applyYUpOriginIfNeeded below.
    try {
        if (auto vIt = sceneJson.find("version"); vIt != sceneJson.end() && vIt->is_number()) {
            runtime.sceneVersion = vIt->get<int>();
        }
    } catch (...) {}

    // Parse general (orthographic projection size / clear / parallax / lighting).
    try {
        const auto generalIt = sceneJson.find("general");
        if (generalIt != sceneJson.end() && generalIt->is_object()) {
            const auto orthoIt = generalIt->find("orthogonalprojection");
            if (orthoIt != generalIt->end() && orthoIt->is_object()) {
                const float w = orthoIt->optional("width", runtime.orthoSize.x);
                const float h = orthoIt->optional("height", runtime.orthoSize.y);
                if (w > 0.0f && h > 0.0f) runtime.orthoSize = glm::vec2(w, h);
            }
            const float nearZ = generalIt->optional("nearz", runtime.cameraNear);
            const float farZ = generalIt->optional("farz", runtime.cameraFar);
            runtime.cameraFov = generalIt->optional("fov", runtime.cameraFov);
            runtime.cameraPerspectiveOverrideFov =
                generalIt->optional("perspectiveoverridefov", runtime.cameraPerspectiveOverrideFov);
            runtime.cameraZoom = parseFloatFlexible(*generalIt, "zoom", runtime.cameraZoom);
            if (farZ > nearZ) {
                runtime.cameraNear = nearZ;
                runtime.cameraFar = farZ;
            }

            // Lighting + clear color
            runtime.lightAmbient = parseVec3Flexible(*generalIt, "ambientcolor", runtime.lightAmbient);
            runtime.lightSkylight = parseVec3Flexible(*generalIt, "skylightcolor", runtime.lightSkylight);
            runtime.clearColor = parseVec3Flexible(*generalIt, "clearcolor", runtime.clearColor);
            if (auto clearEnabled = parseBoolFlexibleOptional(*generalIt, "clearenabled")) {
                runtime.clearEnabled = *clearEnabled;
            }

            // Parallax settings in "general" (exported as cameraparallax*)
            if (auto enabled = parseBoolFlexibleOptional(*generalIt, "cameraparallax")) {
                runtime.parallax.enabled = *enabled;
            }
            runtime.parallax.amount = parseFloatFlexible(*generalIt, "cameraparallaxamount", runtime.parallax.amount);
            runtime.parallax.delay = parseFloatFlexible(*generalIt, "cameraparallaxdelay", runtime.parallax.delay);
            runtime.parallax.mouseInfluence = parseFloatFlexible(*generalIt, "cameraparallaxmouseinfluence", runtime.parallax.mouseInfluence);

            if (auto enabled = parseBoolFlexibleOptional(*generalIt, "bloom")) {
                runtime.bloom.enabled = *enabled;
            }
            runtime.bloom.strength = parseFloatFlexible(*generalIt, "bloomstrength", runtime.bloom.strength);
            runtime.bloom.threshold = parseFloatFlexible(*generalIt, "bloomthreshold", runtime.bloom.threshold);
            runtime.bloom.tint = parseVec3Flexible(*generalIt, "bloomtint", runtime.bloom.tint);
        }
    } catch (...) {
        // Keep defaults.
    }

    // Parse camera (eye/center/up) for particle projection alignment.
    try {
        const auto camIt = sceneJson.find("camera");
        if (camIt != sceneJson.end() && camIt->is_object()) {
            runtime.cameraEye = parseVec3Flexible(*camIt, "eye", runtime.cameraEye);
            runtime.cameraCenter = parseVec3Flexible(*camIt, "center", runtime.cameraCenter);
            runtime.cameraUp = parseVec3Flexible(*camIt, "up", runtime.cameraUp);

            const auto parallaxIt = camIt->find("parallax");
            if (parallaxIt != camIt->end() && parallaxIt->is_object()) {
                if (auto enabled = parseBoolFlexibleOptional(*parallaxIt, "enabled")) {
                    runtime.parallax.enabled = *enabled;
                }
                runtime.parallax.amount = parseFloatFlexible(*parallaxIt, "amount", runtime.parallax.amount);
                runtime.parallax.delay = parseFloatFlexible(*parallaxIt, "delay", runtime.parallax.delay);
                runtime.parallax.mouseInfluence =
                    parseFloatFlexible(*parallaxIt, "mouseInfluence", runtime.parallax.mouseInfluence);
            }
        }
    } catch (...) {
        // Keep defaults.
    }

    const auto objectsJson = sceneJson.require("objects", "Scenes must have an objects section");
    if (!objectsJson.is_array()) {
        sLog.exception("Scene objects must be an array");
    }

    int sceneIndex = 0;
    for (const auto& objJson : objectsJson) {
        const int currentSceneIndex = sceneIndex++;
        const auto imageIt = objJson.find("image");
        const auto textIt = objJson.find("text");
        const auto particleIt = objJson.find("particle");
        const auto lightIt = objJson.find("light");
        const auto cameraIt = objJson.find("camera");
        const auto soundIt = objJson.find("sound");

        // ---- base fields（对齐 ObjectParser::parse 的兜底行为）----
        int baseId = -1;
        std::string baseName = "unknown";
        try {
            baseId = objJson.require<int>("id", "Object must have an id");
        } catch (...) {
            baseId = -1;
        }
        try {
            baseName = objJson.require<std::string>("name", "Object must have a name");
        } catch (...) {
            const auto nameIt = objJson.find("name");
            if (nameIt != objJson.end() && nameIt->is_number()) {
                baseName = std::to_string(nameIt->get<int>());
            } else {
                baseName = "unknown";
            }
        }

        if (jsRuntimeEnabled() && baseId >= 0) {
            const size_t scriptStart = runtime.capturedScripts.size();
            collectJsScripts(objJson, baseId, baseName, "object", "", runtime.capturedScripts);
            // Tag effect-pass scripts with their effect instance id (effects[N].id), parsed from
            // the propertyPath's array index. Lets the runtime key each animation timeline per
            // effect pass so the cover's two visible_area `Area` passes (a 60f reveal + a 120f
            // startpaused title-wipe) don't share one frame — which would drag the paused wipe to
            // a zero-width (culling) Area. Indices align with the array collectJsScripts walked.
            std::vector<int> effIds;
            if (const auto effs = objJson.optional("effects"); effs.has_value() && effs->is_array()) {
                for (const auto& effJson : *effs) {
                    const auto idIt = effJson.optional("id");
                    effIds.push_back(idIt.has_value() && idIt->is_number_integer() ? idIt->get<int>() : -1);
                }
            }
            for (size_t i = scriptStart; i < runtime.capturedScripts.size(); ++i) {
                auto& cs = runtime.capturedScripts[i];
                if (const auto pos = cs.propertyPath.find("effects[");
                    pos != std::string::npos) {
                    const int idx = std::atoi(cs.propertyPath.c_str() + pos + 8);
                    if (idx >= 0 && idx < static_cast<int>(effIds.size())) {
                        cs.effectInstanceId = effIds[idx];
                        cs.bindingInstanceId = cs.effectInstanceId;
                    }
                }
                if (const auto pos = cs.propertyPath.find("animationlayers[");
                    pos != std::string::npos) {
                    const int idx = std::atoi(cs.propertyPath.c_str() + pos + 16);
                    if (idx >= 0) {
                        cs.animationLayerIndex = idx;
                        cs.bindingInstanceId = -2 - idx;
                    }
                }
            }
        }

        // Record node transforms for parent chains (including non-image nodes).
        if (baseId >= 0) {
            const auto originSetting = parseTransformVec3Setting(objJson, "origin", properties, glm::vec3(0.0f), runtime.orthoSize);
            const auto scaleSetting = parseTransformVec3Setting(objJson, "scale", properties, glm::vec3(1.0f), runtime.orthoSize);
            const auto anglesSetting = parseTransformVec3Setting(objJson, "angles", properties, glm::vec3(0.0f), runtime.orthoSize);
            SceneRuntime::NodeTransform node;
            node.name = baseName;
            if (originSetting && originSetting->value) node.origin = originSetting->value->getVec3();
            if (const auto originIt = objJson.find("origin"); originIt != objJson.end()) {
                node.canvasPositionScriptOrigin = isCanvasPositionScript(*originIt);
            }
            if (scaleSetting && scaleSetting->value) node.scale = scaleSetting->value->getVec3();
            if (const auto originIt = objJson.find("origin");
                originIt != objJson.end() && originIt->is_object()) {
                if (const auto animIt = originIt->find("animation");
                    animIt != originIt->end() && animIt->is_object()) {
                    SceneObject::OriginKeyframeAnimation anim;
                    KeyframeOptions1D options = parseKeyframeOptions1D(*animIt);
                    applyScriptSchedulerInitialPause(options, *originIt);
                    anim.x = parseKeyframeTrack1D(*animIt, "c0", options);
                    anim.y = parseKeyframeTrack1D(*animIt, "c1", options);
                    anim.z = parseKeyframeTrack1D(*animIt, "c2", options);
                    anim.relative = parseAnimationRelative(*animIt, anim.relative);
                    if (!anim.x.keys.empty() || !anim.y.keys.empty() || !anim.z.keys.empty()) {
                        anim.base = node.origin;
                        node.originAnimation = std::move(anim);
                    }
                }
            }
            if (const auto scaleIt = objJson.find("scale");
                scaleIt != objJson.end() && scaleIt->is_object()) {
                if (const auto animIt = scaleIt->find("animation");
                    animIt != scaleIt->end() && animIt->is_object()) {
                    SceneObject::ScaleKeyframeAnimation anim;
                    KeyframeOptions1D options = parseKeyframeOptions1D(*animIt);
                    applyScriptSchedulerInitialPause(options, *scaleIt);
                    if (options.parentKey.has_value() &&
                        *options.parentKey == "origin" &&
                        node.originAnimation.has_value() &&
                        !options.startPausedSpecified) {
                        options.startPaused = node.originAnimation->x.startPaused ||
                                              node.originAnimation->y.startPaused ||
                                              node.originAnimation->z.startPaused;
                    }
                    anim.x = parseKeyframeTrack1D(*animIt, "c0", options);
                    anim.y = parseKeyframeTrack1D(*animIt, "c1", options);
                    anim.z = parseKeyframeTrack1D(*animIt, "c2", options);
                    anim.relative = parseAnimationRelative(*animIt, anim.relative);
                    if (!anim.x.keys.empty() || !anim.y.keys.empty() || !anim.z.keys.empty()) {
                        anim.base = node.scale;
                        node.scaleAnimation = std::move(anim);
                    }
                }
            }
            node.audioScale = parseAudioReactiveScaleConfig(objJson, "scale", properties, glm::vec3(1.0f));
            if (node.audioScale) {
                runtime.audio.enabled = true;
                node.scale = node.audioScale->baseScale;
            }
            if (anglesSetting && anglesSetting->value) node.anglesDeg = anglesSetting->value->getVec3();
            node.parentId = objJson.optional<int>("parent", -1);
            node.attachment = objJson.optional<std::string>("attachment", std::string(""));
            node.visible = objJson.user("visible", properties, true);
            if (const auto visibleIt = objJson.find("visible"); visibleIt != objJson.end()) {
                appendScriptRuntimeBindings(runtime, *visibleIt);
                if (detectTimeStageControllerScript(*visibleIt)) {
                    runtime.timeStage.controllerPresent = true;
                }
                node.timeStageVisibility = parseTimeStageVisibilityBinding(*visibleIt);
                if (node.timeStageVisibility != TimeStageVisibilityBinding::None) {
                    runtime.timeStage.hasBindings = true;
                }
            }
            node.hasParallaxDepth = (objJson.find("parallaxDepth") != objJson.end());
            node.parallaxDepth = parseVec2Flexible(objJson, "parallaxDepth", glm::vec2(0.0f));
            node.disablePropagation = objJson.optional("disablepropagation", false);
            node.solid = objJson.optional("solid", false);
            if (objectDebugEnabled && baseName.find(objectDebugFilter) != std::string::npos) {
                sLog.out("[NodeDebug] id=", baseId,
                         " name=", baseName,
                         " parent=", node.parentId,
                         " attachment=", node.attachment.empty() ? "<none>" : node.attachment,
                         " origin=", node.origin.x, ",", node.origin.y, ",", node.origin.z,
                         " scale=", node.scale.x, ",", node.scale.y, ",", node.scale.z,
                         " angles=", node.anglesDeg.x, ",", node.anglesDeg.y, ",", node.anglesDeg.z,
                         " parallaxDepth=", node.parallaxDepth.x, ",", node.parallaxDepth.y);
            }
            runtime.nodeTransforms.insert_or_assign(baseId, std::move(node));
        }

        if (baseId >= 0 && cameraIt != objJson.end()) {
            SceneRuntime::CameraLayer cameraLayer;
            cameraLayer.id = baseId;
            cameraLayer.name = baseName;
            if (cameraIt->is_string()) {
                cameraLayer.cameraName = cameraIt->get<std::string>();
            }
            cameraLayer.fov = objJson.user("fov", properties, runtime.cameraFov);
            cameraLayer.zoom = objJson.user("zoom", properties, runtime.cameraZoom);

            if (!runtime.cameraLayer ||
                cameraLayer.cameraName == "default" ||
                runtime.cameraLayer->cameraName != "default") {
                runtime.cameraLayer = std::move(cameraLayer);
            }
        }

        const bool isImage = (imageIt != objJson.end() && imageIt->is_string());
        const auto modelIt = objJson.find("model");
        const bool isModel = (modelIt != objJson.end() && modelIt->is_string());
        const bool isText = (textIt != objJson.end());
        const bool isParticle = (particleIt != objJson.end());
        const bool isLight = (lightIt != objJson.end());
        if (soundIt != objJson.end()) {
            if (soundIt->is_array()) {
                for (const auto& item : *soundIt) {
                    if (item.is_string()) runtime.audio.soundFiles.push_back(item.get<std::string>());
                }
            } else if (soundIt->is_string()) {
                runtime.audio.soundFiles.push_back(soundIt->get<std::string>());
            }
            if (!runtime.audio.soundFiles.empty()) runtime.audio.enabled = true;
        }
        // shape:"quad" 是 WE 的裸 quad 类型（无 image/particle/light），渲染
        // 依赖 effects 里的 shader 自行 procedurally 生成内容（如 light shafts
        // 的径向光束）。走 image 的渲染路径，只是没有材质纹理。
        const auto shapeIt = objJson.find("shape");
        const bool isShapeQuad = (shapeIt != objJson.end() && shapeIt->is_string()
                                  && shapeIt->get<std::string>() == "quad");
        if (!isImage && !isModel && !isText && !isParticle && !isLight && !isShapeQuad) {
            continue;
        }

        if (isModel && !isImage) {
            SceneModelObject model;
            model.id = baseId;
            model.sceneIndex = currentSceneIndex;
            model.name = baseName;
            model.parentId = objJson.optional<int>("parent", -1);
            model.attachment = objJson.optional<std::string>("attachment", std::string(""));
            model.dependencies = parseDependencies(objJson);
            model.modelFile = modelIt->get<std::string>();
            model.castShadow = objJson.optional("castshadow", true);

            model.origin = parseTransformVec3Setting(objJson, "origin", properties, glm::vec3(0.0f), runtime.orthoSize);
            model.scale = parseTransformVec3Setting(objJson, "scale", properties, glm::vec3(1.0f), runtime.orthoSize);
            model.angles = parseTransformVec3Setting(objJson, "angles", properties, glm::vec3(0.0f), runtime.orthoSize);
            model.visible = objJson.user("visible", properties, true);
            model.alpha = objJson.user("alpha", properties, 1.0f);
            model.color = objJson.user("color", properties, glm::vec4(1.0f));
            if (model.color && model.color->value) {
                if (model.color->value->getType() == DynamicValue::UnderlyingType::Vec3) {
                    model.color->value->update(glm::vec4(model.color->value->getVec3(), 1.0f));
                } else if (model.color->value->getType() == DynamicValue::UnderlyingType::IVec3) {
                    model.color->value->update(glm::vec4(model.color->value->getIVec3(), 255));
                }
            }

            try {
                std::optional<WallpaperEngine::Data::Utils::ReadOnlyFileView> fileView;
                std::string ownedModelBytes;
                std::string_view modelBytes;
                if (envFlag("SCENE_FILE_BACKED_ASSET_VIEWS", true)) {
                    fileView = assets.readFileView(model.modelFile);
                }
                if (fileView && *fileView) {
                    modelBytes = std::string_view(fileView->data, fileView->size);
                } else {
                    ownedModelBytes = assets.readString(model.modelFile);
                    modelBytes = ownedModelBytes;
                }
                if (envFlag("SCENE_MODEL_METADATA_ONLY_LOAD", true)) {
                    if (auto materialFiles = parseSceneModelMaterialFilesFromMdl(modelBytes, model.modelFile);
                        materialFiles.has_value() && !materialFiles->empty()) {
                        model.materialFile = materialFiles->front();
                    }
                } else if (auto parsedMesh = parseSceneModelMeshFromMdl(modelBytes, model.modelFile);
                           parsedMesh.has_value() && !parsedMesh->materialFiles.empty()) {
                    model.materialFile = parsedMesh->materialFiles.front();
                }
            } catch (const std::exception& e) {
                sLog.error("Cannot load model file: ", model.modelFile, " - ", e.what());
            }

            if (!model.materialFile.empty()) {
                try {
                    appendMaterialPassDecls(runtime, model.materialPasses,
                                            loadMaterialPasses(model.materialFile, assets, properties));
                } catch (const std::exception& e) {
                    sLog.error("Cannot load model material: ", model.materialFile, " - ", e.what());
                }
            }

            runtime.models.push_back(std::move(model));
            continue;
        }

        if (isParticle && !isImage) {
            SceneParticleObject pobj;
            pobj.id = baseId;
            pobj.sceneIndex = currentSceneIndex;
            pobj.parentId = objJson.optional<int>("parent", -1);
            pobj.name = baseName;
            pobj.dependencies = parseDependencies(objJson);

            // Align with ObjectParser::parseParticle: transform-ish settings live on the object.
            pobj.origin = parseTransformVec3Setting(objJson, "origin", properties, glm::vec3(0.0f), runtime.orthoSize);
            pobj.scale = parseTransformVec3Setting(objJson, "scale", properties, glm::vec3(1.0f), runtime.orthoSize);
            pobj.angles = parseTransformVec3Setting(objJson, "angles", properties, glm::vec3(0.0f), runtime.orthoSize);
            pobj.visible = objJson.user("visible", properties, true);
            if (const auto visibleIt = objJson.find("visible"); visibleIt != objJson.end()) {
                pobj.timeStageVisibility = parseTimeStageVisibilityBinding(*visibleIt);
                if (pobj.timeStageVisibility != TimeStageVisibilityBinding::None) {
                    runtime.timeStage.hasBindings = true;
                }
            }
            pobj.hasParallaxDepth = (objJson.find("parallaxDepth") != objJson.end());
            pobj.parallaxDepth = parseVec2Flexible(objJson, "parallaxDepth", glm::vec2(0.0f));
            pobj.disablePropagation = objJson.optional("disablepropagation", false);

            // Scene-level `color` (the "颜色" column in WE's editor for
            // every object — image, particle, light).  For images we
            // already apply this; we missed it for particles, which left
            // gray-textured ember sparks rendering as gray instead of the
            // authored orange.  Treat as a per-particle color multiplier.
            // Parse directly from JSON since SceneLoader doesn't have
            // the renderer-side `vec*FromSetting` helpers.
            pobj.objectColor = parseVec3Flexible(objJson, "color", glm::vec3(1.0f));
            if (pobj.objectColor.x > 1.0f || pobj.objectColor.y > 1.0f || pobj.objectColor.z > 1.0f) {
                pobj.objectColor /= 255.0f;
            }

            // Instance overrides (scene-level tweaks)
            const auto instIt = objJson.find("instanceoverride");
            if (instIt != objJson.end() && instIt->is_object()) {
                const auto& inst = *instIt;
                const auto enabledOpt = parseBoolFlexibleOptional(inst, "enabled");
                if (!enabledOpt.has_value() || *enabledOpt) {
                    if (inst.find("count") != inst.end()) {
                        pobj.instanceCount = parseFloatFlexible(inst, "count", pobj.instanceCount);
                        pobj.hasInstanceCountOverride = true;
                    }
                    if (inst.find("rate") != inst.end()) {
                        pobj.instanceRate = parseFloatFlexible(inst, "rate", pobj.instanceRate);
                        pobj.hasInstanceRateOverride = true;
                    }
                    pobj.instanceLifetime = parseFloatFlexible(inst, "lifetime", pobj.instanceLifetime);
                    pobj.instanceAlpha = parseFloatFlexible(inst, "alpha", pobj.instanceAlpha);
                    pobj.instanceSize = parseFloatFlexible(inst, "size", pobj.instanceSize);
                    pobj.instanceSpeed = parseFloatFlexible(inst, "speed", pobj.instanceSpeed);
                    pobj.instanceBrightness = parseFloatFlexible(inst, "brightness", pobj.instanceBrightness);
                    if (inst.find("colorn") != inst.end()) {
                        pobj.instanceColorN = parseVec3Flexible(inst, "colorn", pobj.instanceColorN);
                        pobj.hasInstanceColorNOverride = true;
                    }

                    // Normalize if authored in 0..255
                    if (pobj.instanceColorN.x > 1.0f || pobj.instanceColorN.y > 1.0f || pobj.instanceColorN.z > 1.0f) {
                        pobj.instanceColorN /= 255.0f;
                    }
                    for (int cpIndex = 0; cpIndex < 8; ++cpIndex) {
                        const std::string key = std::string("controlpoint") + std::to_string(cpIndex);
                        if (inst.find(key) == inst.end()) continue;
                        SceneParticleObject::ControlPoint cp;
                        cp.id = cpIndex;
                        cp.offset = parseVec3Flexible(inst, key.c_str(), glm::vec3(0.0f));
                        pobj.instanceControlPoints.push_back(cp);
                    }
                }
            }

            // Load particle definition: string reference, or inline object.
            std::string particleFile;
            JSON particleJson = JSON::object();
            if (particleIt->is_string()) {
                particleFile = particleIt->get<std::string>();
                pobj.particleFilePath = particleFile;
                // WE "*perspective" presets (snowperspective / rainperspective)
                // are authored in 3D and rendered through the scene's
                // perspective camera; flag them so the particle renderer
                // foreshortens by depth instead of using the flat 2D ortho.
                auto containsPerspectiveToken = [](std::string value) {
                    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
                        return static_cast<char>(std::tolower(c));
                    });
                    return value.find("perspective") != std::string::npos;
                };
                pobj.usesPerspectiveProjection =
                    containsPerspectiveToken(particleFile) || containsPerspectiveToken(pobj.name);
                try {
                    particleJson = JSON::parse(assets.readString(particleFile));
                } catch (std::runtime_error& e) {
                    sLog.error("Cannot load particle file: ", particleFile, " - ", e.what());
                }
            } else if (particleIt->is_object()) {
                particleJson = *particleIt;
            }

            auto resolveParticleChildDefinitions = [&](SceneParticleObject& target) {
                for (auto& childDecl : target.children) {
                    if (childDecl.name.empty()) continue;
                    try {
                        auto childDef = std::make_shared<SceneParticleObject>();
                        childDef->id = childDecl.id;
                        childDef->name = childDecl.name;
                        const auto childJson = JSON::parse(assets.readString(childDecl.name));
                        parseParticleDefinition(*childDef, childJson, assets, properties);
                        childDecl.definition = std::move(childDef);
                    } catch (std::runtime_error& e) {
                        sLog.error("Cannot load particle child file: ", childDecl.name, " - ", e.what());
                    }
                }
            };

            parseParticleDefinition(pobj, particleJson, assets, properties);
            resolveParticleChildDefinitions(pobj);

            // Legacy fallback for child renderers the parent particle path
            // still cannot handle.  Event-follow sprite children are simulated
            // per parent particle.  Static/unknown children are child systems
            // in the Windows runtime, so promote them once instead of cloning
            // one child emitter for every alive parent particle.
            static const bool kPromoteDbg = []() {
                const char* s = ::getenv("SCENE_CHILD_PROMOTE_DEBUG");
                return s && s[0] == '1' && s[1] == '\0';
            }();
            std::vector<std::unique_ptr<SceneParticleObject>> promotedChildren;
            for (const auto& childDecl : pobj.children) {
                if (kPromoteDbg) {
                    sLog.out("[ChildPromote] parent=", pobj.name, " childName=", childDecl.name,
                             " childType=", (int)childDecl.type,
                             " hasDef=", childDecl.definition ? 1 : 0,
                             " childTex=", childDecl.definition ? childDecl.definition->texture0 : std::string("-"),
                             " childBlend=", childDecl.definition ? childDecl.definition->blendingMode : -1,
                             " parentTex=", pobj.texture0, " parentBlend=", pobj.blendingMode);
                }
                if (!childDecl.definition) continue;
                if (childDecl.type != SceneParticleObject::ChildType::Static &&
                    childDecl.type != SceneParticleObject::ChildType::EventFollow &&
                    childDecl.type != SceneParticleObject::ChildType::Unknown) continue;
                const auto& childObj = *childDecl.definition;
                const bool parentRendererHandlesChild =
                    childObj.rendererType == SceneParticleObject::RendererType::Sprite &&
                    childDecl.type == SceneParticleObject::ChildType::EventFollow;
                if (parentRendererHandlesChild) continue;
                if (childObj.texture0.empty()) continue;
                if (childDecl.name.empty()) continue;

                auto syn = std::make_unique<SceneParticleObject>();
                try {
                    const auto childJson = JSON::parse(assets.readString(childDecl.name));
                    parseParticleDefinition(*syn, childJson, assets, properties);
                    resolveParticleChildDefinitions(*syn);
                } catch (...) {
                    if (kPromoteDbg) sLog.out("[ChildPromote] re-parse FAILED for ", childDecl.name);
                    continue;
                }
                if (kPromoteDbg) sLog.out("[ChildPromote] PROMOTED ", childDecl.name,
                                          " synTex=", syn->texture0,
                                          " synBlend=", syn->blendingMode,
                                          " synMaxCount=", syn->maxCount);
                const int parentKey = pobj.id != 0 ? std::abs(pobj.id) : (100000 + pobj.sceneIndex);
                const int childKey = childDecl.id > 0 ? childDecl.id : (int)promotedChildren.size() + 1;
                syn->id = 1000000 + parentKey * 1000 + childKey;
                syn->rngSeedId = childDecl.id > 0 ? childDecl.id : syn->id;
                syn->name = pobj.name + "/child:" + childDecl.name;
                syn->parentId = pobj.parentId;
                syn->visibilitySourceParticleId = pobj.id;
                // Render promoted child systems at the parent's authoring
                // slot.  The interleaved particle map uses (sceneIndex, id),
                // so children no longer collide with the parent and still draw
                // immediately after it instead of after later top-level
                // particles.
                syn->sceneIndex = pobj.sceneIndex;
                const glm::vec3 parentOrigin = vec3OrDefault(pobj.origin, glm::vec3(0.0f));
                const glm::vec3 parentScale = vec3OrDefault(pobj.scale, glm::vec3(1.0f));
                const glm::vec3 parentAngles = vec3OrDefault(pobj.angles, glm::vec3(0.0f));
                const float cz = std::cos(parentAngles.z);
                const float sz = std::sin(parentAngles.z);
                const glm::vec3 scaledChildOrigin = childDecl.origin * parentScale;
                const glm::vec3 rotatedChildOrigin(
                    scaledChildOrigin.x * cz - scaledChildOrigin.y * sz,
                    scaledChildOrigin.x * sz + scaledChildOrigin.y * cz,
                    scaledChildOrigin.z);
                // Promoted static children keep their own authored child
                // transform under the parent object. They are not event-follow
                // particles hosted by every live parent particle; long_island's
                // campfire halo is a separate static child system whose local Y
                // stays at 0 even while the parent spritetrail sparks rise.
                syn->origin = WallpaperEngine::Data::Builders::UserSettingBuilder::fromValue(parentOrigin + rotatedChildOrigin);
                // A non-unit parent layer scale is a UNIFORM scale of the whole
                // child system: it must scale particle size/velocity, not just
                // the emitter placement (which scaledChildOrigin already bakes
                // in).  Previously only placement was scaled, leaving matrix
                // glyphs at half WE's size (the layer is 2x) — too small/sparse.
                // Carry parentScale into the system scale for a consistent
                // uniform scale (parentScale == 1 for unscaled layers, so other
                // promoted-child scenes are unaffected).
                syn->scale = WallpaperEngine::Data::Builders::UserSettingBuilder::fromValue(childDecl.scale * parentScale);
                syn->angles = WallpaperEngine::Data::Builders::UserSettingBuilder::fromValue(parentAngles + childDecl.angles);
                syn->visible = objJson.user("visible", properties, true);
                syn->timeStageVisibility = pobj.timeStageVisibility;
                syn->parallaxDepth = pobj.parallaxDepth;
                syn->objectColor *= pobj.objectColor;
                syn->instanceCount = pobj.instanceCount;
                syn->instanceRate = pobj.instanceRate;
                syn->hasInstanceCountOverride = pobj.hasInstanceCountOverride;
                syn->hasInstanceRateOverride = pobj.hasInstanceRateOverride;
                syn->instanceLifetime = pobj.instanceLifetime;
                syn->instanceAlpha = pobj.instanceAlpha;
                syn->instanceSize = pobj.instanceSize;
                syn->instanceSpeed = pobj.instanceSpeed;
                syn->instanceBrightness = pobj.instanceBrightness;
                syn->instanceColorN *= pobj.instanceColorN;
                syn->hasInstanceColorNOverride =
                    syn->hasInstanceColorNOverride || pobj.hasInstanceColorNOverride;
                syn->ignoreStartTimeDelay = pobj.ignoreStartTimeDelay;
                syn->instanceColorNInherited = true;
                promotedChildren.push_back(std::move(syn));
            }

            runtime.particles.push_back(std::move(pobj));
            for (auto& syn : promotedChildren) {
                runtime.particles.push_back(std::move(*syn));
            }
            continue;
        }

        if (isLight && !isImage && !isParticle) {
            SceneLight light;
            light.id = baseId;
            light.sceneIndex = currentSceneIndex;
            light.name = baseName;
            light.parentId = objJson.optional<int>("parent", -1);
            light.dependencies = parseDependencies(objJson);

            light.origin = parseTransformVec3Setting(objJson, "origin", properties, glm::vec3(0.0f), runtime.orthoSize);
            light.scale = parseTransformVec3Setting(objJson, "scale", properties, glm::vec3(1.0f), runtime.orthoSize);
            light.angles = parseTransformVec3Setting(objJson, "angles", properties, glm::vec3(0.0f), runtime.orthoSize);
            light.visible = objJson.user("visible", properties, true);

            light.color = objJson.user("color", properties, glm::vec3(1.0f));
            light.intensity = objJson.user("intensity", properties, 1.0f);
            light.radius = objJson.user("radius", properties, 1000.0f);
            light.exponent = objJson.user("exponent", properties, 8.0f);
            light.innerCone = objJson.user("innercone", properties, 30.0f);
            light.outerCone = objJson.user("outercone", properties, 45.0f);
            light.density = objJson.user("density", properties, 1.0f);
            light.volumetricsExponent = objJson.user("volumetricsexponent", properties, 1.0f);
            light.cascadeDistance0 = objJson.user("cascadedistance0", properties, 0.0f);
            light.cascadeDistance1 = objJson.user("cascadedistance1", properties, 0.0f);
            light.cascadeDistance2 = objJson.user("cascadedistance2", properties, 0.0f);
            light.lightSourceSize = objJson.user("lightsourcesize", properties, 0.0f);

            light.type = parseLightType(objJson);
            light.castShadow = objJson.optional("castshadow", false);
            light.useCookie = objJson.optional("usecookie", false);
            light.castVolumetrics = objJson.optional("castvolumetrics", false);
            light.controlPoint = objJson.optional("controlpoint", -1);

            if (light.color && light.color->value) {
                const glm::vec3 color = light.color->value->getVec3();
                if (color.x > 1.0f || color.y > 1.0f || color.z > 1.0f) {
                    light.color->value->update(color / 255.0f);
                }
            }

            runtime.lights.push_back(std::move(light));
            continue;
        }

        if (!isImage && !isText && !isShapeQuad) {
            continue;
        }

        SceneObject obj;
        obj.id = baseId;
        obj.sceneIndex = currentSceneIndex;
        obj.name = baseName;
        if (isShapeQuad) obj.shape = shapeIt->get<std::string>();
        obj.textLayer = isText && !isImage && !isShapeQuad;

        // ---- parseImage 字段对齐 ----
        obj.origin = parseTransformVec3Setting(objJson, "origin", properties, glm::vec3(0.0f), runtime.orthoSize);
        // origin 关键帧动画：origin.animation.{c0,c1,c2} + options{fps,length,mode} + relative。
        // base 取已解析的 obj.origin（origin.value）；运行时 updateOriginAnimations 每帧把
        // base+采样偏移写回 obj.origin->value，evaluateScene/TransformResolver 随后读到动画位置。
        // over_seas 的 4 列滚动火车（base origin 在屏外）依赖此路径才能进屏。
        // parseTransformVec3Setting 不翻转/居中 origin，故偏移可直接相加。
        if (const auto originIt = objJson.find("origin");
            originIt != objJson.end() && originIt->is_object()) {
            if (const auto animIt = originIt->find("animation");
                animIt != originIt->end() && animIt->is_object()) {
                SceneObject::OriginKeyframeAnimation anim;
                KeyframeOptions1D options = parseKeyframeOptions1D(*animIt);
                applyScriptSchedulerInitialPause(options, *originIt);
                anim.x = parseKeyframeTrack1D(*animIt, "c0", options);
                anim.y = parseKeyframeTrack1D(*animIt, "c1", options);
                anim.z = parseKeyframeTrack1D(*animIt, "c2", options);
                anim.relative = parseAnimationRelative(*animIt, anim.relative);
                if (!anim.x.keys.empty() || !anim.y.keys.empty() || !anim.z.keys.empty()) {
                    anim.base = (obj.origin && obj.origin->value) ? obj.origin->value->getVec3() : glm::vec3(0.0f);
                    obj.originAnimation = std::move(anim);
                }
            }
        }
        obj.scale = parseTransformVec3Setting(objJson, "scale", properties, glm::vec3(1.0f), runtime.orthoSize);
        // scale 关键帧动画：scale.animation.{c0,c1,c2} + options{fps,length,mode} + relative。
        // Some WE component animations export scale as a child of an origin
        // animation.  In that form, the child track inherits the parent's
        // startpaused clock unless it explicitly carries its own flag.
        if (const auto scaleIt = objJson.find("scale");
            scaleIt != objJson.end() && scaleIt->is_object()) {
            if (const auto animIt = scaleIt->find("animation");
                animIt != scaleIt->end() && animIt->is_object()) {
                SceneObject::ScaleKeyframeAnimation anim;
                KeyframeOptions1D options = parseKeyframeOptions1D(*animIt);
                applyScriptSchedulerInitialPause(options, *scaleIt);
                if (options.parentKey.has_value() &&
                    *options.parentKey == "origin" &&
                    obj.originAnimation.has_value() &&
                    !options.startPausedSpecified) {
                    options.startPaused = obj.originAnimation->x.startPaused ||
                                          obj.originAnimation->y.startPaused ||
                                          obj.originAnimation->z.startPaused;
                }
                anim.x = parseKeyframeTrack1D(*animIt, "c0", options);
                anim.y = parseKeyframeTrack1D(*animIt, "c1", options);
                anim.z = parseKeyframeTrack1D(*animIt, "c2", options);
                anim.relative = parseAnimationRelative(*animIt, anim.relative);
                if (!anim.x.keys.empty() || !anim.y.keys.empty() || !anim.z.keys.empty()) {
                    anim.base = (obj.scale && obj.scale->value) ? obj.scale->value->getVec3() : glm::vec3(1.0f);
                    obj.scaleAnimation = std::move(anim);
                }
            }
        }
        obj.audioScale = parseAudioReactiveScaleConfig(objJson, "scale", properties, glm::vec3(1.0f));
        if (obj.audioScale) {
            runtime.audio.enabled = true;
            if (obj.scale && obj.scale->value) {
                obj.scale->value->update(obj.audioScale->baseScale);
            }
        }
        obj.angles = parseTransformVec3Setting(objJson, "angles", properties, glm::vec3(0.0f), runtime.orthoSize);
        obj.audioAnglesZ = parseAudioReactiveAnglesZScript(objJson, "angles", glm::vec3(0.0f));
        if (obj.audioAnglesZ) {
            runtime.audio.enabled = true;
            if (obj.angles && obj.angles->value) {
                glm::vec3 baseAngles = obj.angles->value->getVec3();
                obj.audioAnglesZ->baseAngleZ = baseAngles.z;
            }
            if (const char* dbg = std::getenv("SCENE_AUDIO_DEBUG"); dbg && dbg[0] == '1') {
                const auto& a = *obj.audioAnglesZ;
                std::printf("[SceneLoader] audioAnglesZ obj=%d name=%s freq=%d/%d "
                            "smoothing=%.3g range=[%.3g,%.3g] mult=%.3g baseZ=%.4f\n",
                            obj.id, obj.name.c_str(), a.frequency, a.frequencyResolution,
                            a.smoothing, a.smoothMin, a.smoothMax, a.multiplier, a.baseAngleZ);
            }
        }
        obj.visible = objJson.user("visible", properties, true);
        obj.alpha = objJson.user("alpha", properties, 1.0f);
        obj.brightness = objJson.user("brightness", properties, 1.0f);
        if (const auto visibleIt = objJson.find("visible"); visibleIt != objJson.end()) {
            obj.timeStageVisibility = parseTimeStageVisibilityBinding(*visibleIt);
            if (obj.timeStageVisibility != TimeStageVisibilityBinding::None) {
                runtime.timeStage.hasBindings = true;
            }
        }
        if (const auto alphaIt = objJson.find("alpha"); alphaIt != objJson.end()) {
            obj.timeStageAlpha = parseTimeStageAlphaBinding(*alphaIt);
            if (obj.timeStageAlpha != TimeStageAlphaBinding::None) {
                runtime.timeStage.hasBindings = true;
            }
        }
        // 关键帧动画：alpha.animation.c0 数组 + options{fps, length, mode, wraploop}。
        // 火焰 flipbook（9 个子对象轮流 alpha=0↔1 出现）就是这条路径。
        if (const auto alphaIt = objJson.find("alpha");
            alphaIt != objJson.end() && alphaIt->is_object()) {
            if (const auto animIt = alphaIt->find("animation");
                animIt != alphaIt->end() && animIt->is_object()) {
                KeyframeOptions1D options = parseKeyframeOptions1D(*animIt);
                applyScriptSchedulerInitialPause(options, *alphaIt);
                auto track = parseKeyframeTrack1D(*animIt, "c0", options);
                if (!track.keys.empty()) obj.alphaAnimation = std::move(track);
            }
        }
        obj.color = objJson.user("color", properties, glm::vec4(1.0f));
        if (const auto colorIt = objJson.find("color"); colorIt != objJson.end()) {
            obj.scriptSharedBackgroundColorController =
                parseScriptSharedBackgroundColorController(*colorIt);
        }
        obj.colorBlendMode = objJson.optional("colorBlendMode", 0);
        obj.perspective = objJson.optional("perspective", false);
        obj.size = parseVec2Flexible(objJson, "size", glm::vec2(0.0f));
        obj.hasParallaxDepth = (objJson.find("parallaxDepth") != objJson.end());
        obj.parallaxDepth = parseVec2Flexible(objJson, "parallaxDepth", glm::vec2(0.0f));
        obj.disablePropagation = objJson.optional("disablepropagation", false);
        obj.alignment = objJson.optional<std::string>("alignment", std::string("center"));
        obj.alignmentMode = parseAlignmentMode(obj.alignment);
        obj.parentId = objJson.optional<int>("parent", -1);
        obj.attachment = objJson.optional<std::string>("attachment", std::string(""));
        obj.dependencies = parseDependencies(objJson);

        // 对齐 ObjectParser::parseImage 的 color vec3/ivec3 修正逻辑
        if (obj.color && obj.color->value) {
            if (obj.color->value->getType() == DynamicValue::UnderlyingType::Vec3) {
                obj.color->value->update(glm::vec4(obj.color->value->getVec3(), 1.0f));
            } else if (obj.color->value->getType() == DynamicValue::UnderlyingType::IVec3) {
                obj.color->value->update(glm::vec4(obj.color->value->getIVec3(), 255));
            }
        }

        std::string modelFile;
        std::string materialFile;
        if (isImage) {
            modelFile = imageIt->get<std::string>();
            obj.imageModelFile = modelFile;
            const auto modelInfo = loadModelInfo(modelFile, assets);
            obj.fullscreen = modelInfo.fullscreen;
            obj.solidLayer = modelInfo.solidLayer;
            obj.autosize = modelInfo.autosize;
            obj.nopadding = modelInfo.nopadding;
            obj.passthrough = modelInfo.passthrough;
            obj.projectLayer = modelInfo.projectLayer;
            obj.copybackgroundSpecified = objJson.find("copybackground") != objJson.end();
            obj.copybackground = objJson.optional("copybackground", false);
            obj.cropOffset = modelInfo.cropOffset;
            obj.puppetFile = modelInfo.puppet;
            materialFile = modelInfo.material;
        } else if (obj.textLayer) {
            obj.text = parseTextLike(*textIt, properties);
            if (textIt->is_object()) {
                if (const auto scriptIt = textIt->find("script");
                    scriptIt != textIt->end() && scriptIt->is_string()) {
                    obj.textScript = scriptIt->get<std::string>();
                    appendScriptRuntimeBindings(runtime, *textIt);
                }
                obj.textScriptProperties = parseTextScriptProperties(*textIt, properties);
            }
            obj.textFont = objJson.optional<std::string>("font", std::string());
            obj.textPointSize = std::max(1.0f, parseFloatFlexible(objJson, "pointsize", 24.0f));
            obj.textPadding = std::max(0.0f, parseFloatFlexible(objJson, "padding", 0.0f));
            obj.textLimitWidth = objJson.optional("limitwidth", false);
            obj.textLimitUseEllipsis = objJson.optional("limituseellipsis", false);
            obj.textBlockAlign = objJson.optional("blockalign", false);
            obj.textMaxWidth = std::max(0.0f, parseFloatFlexible(objJson, "maxwidth", 0.0f));
            const bool textLimitRows = objJson.optional("limitrows", false);
            obj.textMaxRows = textLimitRows
                ? std::max(0, (int)std::lround(parseFloatFlexible(objJson, "maxrows", 0.0f)))
                : 0;
            obj.textAnchor = objJson.optional<std::string>("anchor", std::string("none"));
            obj.textHorizontalAlign = objJson.optional<std::string>("horizontalalign", std::string("left"));
            obj.textVerticalAlign = objJson.optional<std::string>("verticalalign", std::string("top"));
            obj.textDepthTest = objJson.optional<std::string>("depthtest", std::string("disabled"));
            obj.textOpaqueBackground = objJson.optional("opaquebackground", false);
            obj.textBackgroundColor = parseVec3Flexible(objJson, "backgroundcolor", glm::vec3(0.0f));
        } else {
            // shape:"quad": no source model, no base texture, size defaults
            // to scene extent via solidLayer fallback in the evaluator.
            obj.solidLayer = true;
            obj.copybackgroundSpecified = objJson.find("copybackground") != objJson.end();
            obj.copybackground = objJson.optional("copybackground", false);
        }
        if (const auto animationLayersJson = objJson.optional("animationlayers"); animationLayersJson.has_value()) {
            obj.puppetAnimationLayers = parsePuppetAnimationLayers(*animationLayersJson, properties);
            // SCENE_PUPPET_ANIM_DUMP=1 — dump raw animationlayers JSON
            // plus the parsed layer data so we can check for fields the
            // parser doesn't handle (e.g. "percentage" — initial time
            // offset that positions the mesh into its on-screen shape).
            static const bool kAnimDump = []() {
                const char* s = ::getenv("SCENE_PUPPET_ANIM_DUMP");
                return s && s[0] == '1' && s[1] == '\0';
            }();
            if (kAnimDump) {
                sLog.out("[PuppetAnimDump] obj id=", obj.id, " name=", obj.name);
                sLog.out("  raw animationlayers JSON:");
                sLog.out("    ", animationLayersJson->dump());
                sLog.out("  parsed layers: count=", (int)obj.puppetAnimationLayers.size());
                for (const auto& l : obj.puppetAnimationLayers) {
                    sLog.out("    id=", l.id, " name=", l.name,
                             " animation=", l.animation,
                             " rate=", l.rate, " blend=", l.blend,
                             " visible=", l.visible ? 1 : 0,
                             " initialProgress=", l.initialProgress,
                             " additive=", l.additive ? 1 : 0);
                }
            }
        }
        // ---- material pass 链 ----
        // shape:quad 对象没有 material 文件，跳过解析；effect 链 shader 自行生成内容
        auto materialPasses = materialFile.empty()
                                  ? std::vector<MaterialPassDecl>{}
                                  : loadMaterialPasses(materialFile, assets, properties);
        for (auto& mp : materialPasses) {
            ScenePass p;
            p.type = PassType::Material;
            p.shaderName = mp.shader;
            p.blending = mp.blending;
            p.cullmode = mp.cullmode;
            p.depthtest = mp.depthtest;
            p.depthwrite = mp.depthwrite;
            p.alphaWriting = mp.alphaWriting;
            p.textures = mp.textures;
            p.combos = mp.combos;
            p.comboDefaults = mp.comboDefaults;
            p.constants = std::move(mp.constants);
            p.constantAnimations = std::move(mp.constantAnimations);
            p.timeStageConstantNames = std::move(mp.timeStageConstantNames);
            p.scriptSharedColorBindings = std::move(mp.scriptSharedColorBindings);
            p.certifiedIdentityClass = mp.certifiedIdentityClass;
            if (!p.timeStageConstantNames.empty()) {
                runtime.timeStage.hasBindings = true;
            }

            // 注册所有 textures 中引用到的 RT 名字（_rt_*/_alias_*）
            for (const auto& tb : p.textures) {
                registerRtIfNeeded(runtime.rts, tb.name);
            }

            obj.materialPasses.push_back(std::move(p));
        }

        // ---- per-image pingpong RT 命名（对齐 CImage.cpp 构造）----
        // 来源：src/WallpaperEngine/Render/Objects/CImage.cpp 里 nameA/nameB
        //
        // Size is finalized at render time via setFixedSize — see the
        // Phase 3.6a SCENE_EFFECT_RT_SCALE gate in SceneRendererImageObject.
        const std::string pingA = "_rt_imageLayerComposite_" + std::to_string(obj.id) + "_a";
        const std::string pingB = "_rt_imageLayerComposite_" + std::to_string(obj.id) + "_b";
        runtime.rts.create(pingA);
        runtime.rts.create(pingB);

        // ---- effects（对齐 ObjectParser::parseEffects/parseEffect/parseEffectPass）----
        const auto effectsJson = objJson.optional("effects");
        if (effectsJson.has_value() && effectsJson->is_array()) {
            for (const auto& effJson : *effectsJson) {
                // visible（UserSetting）
                const auto visibleIt = effJson.find("visible");
                auto visible = effJson.user("visible", properties, true);
                const bool isVisible = visible && visible->value ? visible->value->getBool() : true;
                const bool dynamicVisible =
                    settingHasRuntimeInput(visible, visibleIt != effJson.end() ? &*visibleIt : nullptr);
                if (!isVisible && !dynamicVisible) continue;

                const std::string effectFile = effJson.require<std::string>("file", "Image effect must have an effect");
                if (effectFile.find("audio") != std::string::npos) {
                    runtime.audio.enabled = true;
                }
                const auto overridesJson = effJson.optional("passes");
                const auto overrides = overridesJson.has_value() ? parseImageEffectOverrides(*overridesJson, properties)
                                                                 : std::vector<ImageEffectOverrideDecl>{};

                const EffectDecl effect = loadEffect(effectFile, assets);

                const size_t effectPassBase = obj.effectPasses.size();
                std::vector<size_t> effectDeclFirstExpandedPass(
                    effect.passes.size(), std::numeric_limits<size_t>::max());
                std::vector<std::pair<size_t, uint32_t>> pendingConstantSources;

                // effect 自定义 fbos 必须被注册（含 scale/unique）
                for (const auto& fbo : effect.fbos) {
                    runtime.rts.create(fbo.name, {
                        .scale = fbo.scale,
                        .unique = fbo.unique,
                        .pixelFormat = fbo.pixelFormat,
                        .fixedWidth = fbo.fixedWidth,
                        .fixedHeight = fbo.fixedHeight,
                    });
                }

                // 展开 effect pass：一个 effect pass 可能带 material（且 material 可能含多个 passes）
                // 对齐 CImage.cpp：对每个 effect pass，如果 material 缺失则按 command 生成 command pass；否则展开 material passes
                size_t overrideIndex = 0;
                for (size_t effectDeclIndex = 0;
                     effectDeclIndex < effect.passes.size();
                     ++effectDeclIndex) {
                    const auto& ep = effect.passes[effectDeclIndex];
                    // command pass（无 material）
                    if (!ep.material.has_value()) {
                        ScenePass p;
                        p.type = parseEffectCommandToType(ep.command);
                        p.binds = ep.binds;
                        p.source = ep.source;
                        p.target = ep.target;
                        p.auxiliary = ep.auxiliary;
                        p.effectVisible = cloneUserSetting(visible);

                        // preserve effect instance metadata when available
                        const auto effName = effJson.optional("name");
                        if (effName.has_value() && effName->is_string()) p.effectName = effName->get<std::string>();
                        const auto effId = effJson.optional("id");
                        if (effId.has_value() && effId->is_number_integer()) p.effectInstanceId = effId->get<int>();

                        if (p.source.has_value()) runtime.rts.create(*p.source);
                        if (p.target.has_value()) runtime.rts.create(*p.target);
                        for (const auto& [idx, nm] : p.binds) {
                            (void)idx;
                            runtime.rts.create(nm);
                        }

                        const size_t newPassIndex = obj.effectPasses.size();
                        effectDeclFirstExpandedPass[effectDeclIndex] = newPassIndex;
                        obj.effectPasses.push_back(std::move(p));
                        if (ep.constantSourcePass.has_value()) {
                            pendingConstantSources.emplace_back(
                                newPassIndex, *ep.constantSourcePass);
                        }
                        continue;
                    }

                    // material-backed effect pass
                    // overrides 内含 ShaderConstantMap(unique_ptr)，不可拷贝；这里用指针引用。
                    const ImageEffectOverrideDecl* passOverrides =
                        ep.consumesOverride && overrideIndex < overrides.size()
                            ? &overrides[overrideIndex]
                            : nullptr;

                    auto effectMaterialPasses = loadMaterialPasses(*ep.material, assets, properties);
                    for (auto& mp : effectMaterialPasses) {
                        ScenePass p;
                        p.type = PassType::Material;
                        p.shaderName = mp.shader;
                        p.blending = mp.blending;
                        p.cullmode = mp.cullmode;
                        p.depthtest = mp.depthtest;
                        p.depthwrite = mp.depthwrite;
                        p.alphaWriting = mp.alphaWriting;
                        p.textures = mp.textures;
                        p.combos = mp.combos;
                        p.comboDefaults = mp.comboDefaults;
                        p.constants = std::move(mp.constants);
                        p.constantAnimations = std::move(mp.constantAnimations);
                        p.timeStageConstantNames = std::move(mp.timeStageConstantNames);
                        p.scriptSharedColorBindings = std::move(mp.scriptSharedColorBindings);
                        p.certifiedIdentityClass = mp.certifiedIdentityClass;
                        if (!p.timeStageConstantNames.empty()) {
                            runtime.timeStage.hasBindings = true;
                        }
                        p.binds = ep.binds;
                        p.source = ep.source;
                        p.target = ep.target;
                        p.auxiliary = ep.auxiliary;
                        p.effectVisible = cloneUserSetting(visible);

                        // preserve effect instance metadata when available
                        const auto effName = effJson.optional("name");
                        if (effName.has_value() && effName->is_string()) p.effectName = effName->get<std::string>();
                        const auto effId = effJson.optional("id");
                        if (effId.has_value() && effId->is_number_integer()) p.effectInstanceId = effId->get<int>();

                        if (passOverrides != nullptr) {
                            p.overrideCombos = passOverrides->combos;
                            // overrides 可能需要应用到 material 的多个 pass 上，因此这里做深拷贝
                            p.overrideConstants = cloneShaderConstantMap(passOverrides->constants);
                            p.constantAnimations.insert(p.constantAnimations.end(),
                                                        passOverrides->constantAnimations.begin(),
                                                        passOverrides->constantAnimations.end());
                            p.timeStageConstantNames.insert(p.timeStageConstantNames.end(),
                                                            passOverrides->timeStageConstantNames.begin(),
                                                            passOverrides->timeStageConstantNames.end());
                            p.scriptSharedColorBindings.insert(p.scriptSharedColorBindings.end(),
                                                               passOverrides->scriptSharedColorBindings.begin(),
                                                               passOverrides->scriptSharedColorBindings.end());
                            if (!passOverrides->timeStageConstantNames.empty()) {
                                runtime.timeStage.hasBindings = true;
                            }
                            // override textures 语义：ObjectParser::parseEffectPass("textures") 是一个数组
                            // 这里将 override textures 也记录进 textures（以 index+name 形式），供 Step-2 决策覆盖策略
                            for (const auto& tb : passOverrides->textures) {
                                p.textures.push_back(tb);
                            }
                        }

                        // 注册 RT 名字
                        for (const auto& tb : p.textures) {
                            registerRtIfNeeded(runtime.rts, tb.name);
                        }
                        for (const auto& [idx, nm] : p.binds) {
                            (void)idx;
                            runtime.rts.create(nm);
                        }
                        if (p.source.has_value()) runtime.rts.create(*p.source);
                        if (p.target.has_value()) runtime.rts.create(*p.target);

                        const int newPassIndex = (int)obj.effectPasses.size();
                        if (effectDeclFirstExpandedPass[effectDeclIndex] ==
                            std::numeric_limits<size_t>::max()) {
                            effectDeclFirstExpandedPass[effectDeclIndex] =
                                (size_t)newPassIndex;
                        }
                        obj.effectPasses.push_back(std::move(p));
                        if (ep.constantSourcePass.has_value()) {
                            pendingConstantSources.emplace_back(
                                (size_t)newPassIndex, *ep.constantSourcePass);
                        }

                        // Audio-script-driven override constants on this
                        // pass (mumu's shake-effect `audioamount` is the
                        // canonical case).  Bind once per material pass; the
                        // override is shared across all material passes
                        // expanded from this single effect pass JSON entry.
                        if (passOverrides != nullptr) {
                            for (const auto& [name, cfg] : passOverrides->audioBindings) {
                                AudioReactiveConstantBinding b;
                                b.passIndex = newPassIndex;
                                b.constantName = name;
                                b.cfg = cfg;
                                obj.audioConstantBindings.push_back(std::move(b));
                                runtime.audio.enabled = true;
                                if (const char* dbg = std::getenv("SCENE_AUDIO_DEBUG"); dbg && dbg[0] == '1') {
                                    std::printf("[SceneLoader] audioConstant obj=%d name=%s pass=%d "
                                                "const=%s freq=%d/%d smoothing=%.3g range=[%.3g,%.3g] mult=%.3g\n",
                                                obj.id, obj.name.c_str(), newPassIndex, name.c_str(),
                                                cfg.frequency, cfg.frequencyResolution,
                                                cfg.smoothing, cfg.smoothMin, cfg.smoothMax, cfg.multiplier);
                                }
                            }
                        }
                    }

                    if (ep.consumesOverride && overrideIndex < overrides.size()) {
                        overrideIndex++;
                    }
                }

                // Resolve only within this effect instance and fail closed for
                // invalid/empty/self references.  The source may be a forward
                // reference because all values are synchronized at frame start.
                for (const auto& [destinationIndex, sourceDeclIndex] :
                     pendingConstantSources) {
                    if (destinationIndex < effectPassBase ||
                        destinationIndex >= obj.effectPasses.size() ||
                        sourceDeclIndex >= effectDeclFirstExpandedPass.size()) {
                        continue;
                    }
                    const size_t sourceIndex =
                        effectDeclFirstExpandedPass[sourceDeclIndex];
                    if (sourceIndex == std::numeric_limits<size_t>::max() ||
                        sourceIndex == destinationIndex ||
                        sourceIndex < effectPassBase ||
                        sourceIndex >= obj.effectPasses.size()) {
                        continue;
                    }
                    obj.effectPasses[destinationIndex]
                        .constantSourceEffectPass = sourceIndex;

                    // Allocate the stable destination slots once at load time;
                    // frame synchronization below only updates DynamicValue
                    // payloads and performs no map insertion/allocation.
                    auto seed = [&](const ShaderConstantMap& constants) {
                        for (const auto& [key, setting] : constants) {
                            obj.effectPasses[destinationIndex]
                                .overrideConstants[key] = cloneUserSetting(setting);
                        }
                    };
                    seed(obj.effectPasses[sourceIndex].constants);
                    seed(obj.effectPasses[sourceIndex].overrideConstants);
                }
            }
        }

        // Phase: detect EffectPerspectiveUV gizmo anchor for shape:quad.
        //
        // When a shape:quad object carries an effect whose shader uses a
        // squareToQuad perspective warp driven by point0..point3 (e.g.
        // lightshafts.vert), the *visible* content converges at the
        // centroid of those 4 UV points, which is not (0.5, 0.5) in
        // general.  Authors place obj.origin at the intended visual
        // center (the sun, the radial burst origin, etc.), not at the
        // quad's geometric center — so the renderer needs to offset the
        // quad so that the polygon centroid lands on obj.origin.  Here
        // we scan each effect pass (combined constants + overrideConstants)
        // for point0..point3 and stash the centroid on the object.  Only
        // flip hasEffectAnchorUV if the centroid differs from (0.5, 0.5)
        // by more than a trivial epsilon; default-symmetric gizmos don't
        // need any compensation.
        if (obj.shape == "quad" && !obj.effectPasses.empty()) {
            auto readVec2 = [](const ShaderConstantMap& m, const char* key) -> std::optional<glm::vec2> {
                auto it = m.find(key);
                if (it == m.end() || !it->second || !it->second->value) return std::nullopt;
                return it->second->value->getVec2();
            };
            // Y-flip the polygon UV in the stored shader constants.  Why:
            // our Metal pipeline (or the SPIRV→MSL translation) interprets
            // varying v_TexCoordFx.y in the OPPOSITE direction from WE's
            // OpenGL pipeline (confirmed empirically: the anchor-shift Y
            // sign had to be flipped to `-= dy` to land the polygon
            // centroid on the sun).  As a side-effect the lightshafts'
            // angular emission pattern is also Y-mirrored — long_island's
            // half-fan lightshafts (which the author placed to fan UPWARD
            // from the sun into the sky) end up fanning DOWNWARD into the
            // ocean, where they are obscured / wasted.
            //
            // Cleanest contained fix: for any effect pass on a shape:quad
            // that carries point0..point3, replace each point's Y with
            // (1 - y).  This makes the shader see a pre-flipped polygon
            // such that, after the pipeline's implicit Y inversion, the
            // perspective warp + atan2 angle computation produce the
            // original WE-intended emission direction.  centroid is then
            // also mirror-flipped (centroid.y → 1 - centroid.y), and the
            // anchor shift (which uses the stored centroid) automatically
            // tracks the new convergence point.
            //
            // Tradeoff: this only fixes shape:quad effects that go through
            // this loader path.  Other GL→MSL UV-direction mismatches
            // elsewhere (image effects, particle quads, etc.) are not
            // addressed; if/when they surface as visual bugs we should
            // hunt the root cause in the SPIRV-Cross / Metal viewport
            // configuration.
            //
            // This correction is experimental: the regression baseline keeps
            // WE's authored point constants as-is.  Enable explicitly for
            // before/after testing of shape:quad EffectPerspectiveUV paths.
            // SCENE_QUAD_ANCHOR_NOFLIP=1 remains a hard override for older
            // diagnostic commands.
            static const bool kFlipY = []() {
                if (const char* noflip = ::getenv("SCENE_QUAD_ANCHOR_NOFLIP")) {
                    if (noflip[0] == '1' && noflip[1] == '\0') return false;
                }
                const char* s = ::getenv("SCENE_QUAD_ANCHOR_FLIP_Y");
                return s && s[0] == '1' && s[1] == '\0';
            }();
            for (auto& ep : obj.effectPasses) {
                std::optional<glm::vec2> p0, p1, p2, p3;
                p0 = readVec2(ep.overrideConstants, "point0"); if (!p0) p0 = readVec2(ep.constants, "point0");
                p1 = readVec2(ep.overrideConstants, "point1"); if (!p1) p1 = readVec2(ep.constants, "point1");
                p2 = readVec2(ep.overrideConstants, "point2"); if (!p2) p2 = readVec2(ep.constants, "point2");
                p3 = readVec2(ep.overrideConstants, "point3"); if (!p3) p3 = readVec2(ep.constants, "point3");
                if (p0 && p1 && p2 && p3) {
                    auto flipUVy = [&](const char* key, glm::vec2& v) {
                        v.y = 1.0f - v.y;
                        // Update overrideConstants if the value was sourced from
                        // there; otherwise update constants.
                        auto setIn = [&](ShaderConstantMap& m) -> bool {
                            auto it = m.find(key);
                            if (it == m.end() || !it->second || !it->second->value) return false;
                            it->second->value->update(v);
                            return true;
                        };
                        if (!setIn(ep.overrideConstants)) setIn(ep.constants);
                    };
                    if (kFlipY) {
                        flipUVy("point0", *p0);
                        flipUVy("point1", *p1);
                        flipUVy("point2", *p2);
                        flipUVy("point3", *p3);
                    }
                    obj.hasEffectQuadPoints = true;
                    obj.effectQuadPoints = {*p0, *p1, *p2, *p3};
                    glm::vec2 centroid = (*p0 + *p1 + *p2 + *p3) * 0.25f;
                    if (std::abs(centroid.x - 0.5f) > 0.01f || std::abs(centroid.y - 0.5f) > 0.01f) {
                        obj.hasEffectAnchorUV = true;
                        obj.effectAnchorUV = centroid;
                        sLog.out("[ShapeQuadAnchor] obj=", obj.id, " name=", obj.name,
                                 " effect=", ep.shaderName,
                                 " p0=(", p0->x, ",", p0->y, ")",
                                 " p1=(", p1->x, ",", p1->y, ")",
                                 " p2=(", p2->x, ",", p2->y, ")",
                                 " p3=(", p3->x, ",", p3->y, ")",
                                 " anchor=(", centroid.x, ",", centroid.y, ")",
                                 " yFlipped=", kFlipY ? 1 : 0);
                        break;
                    }
                }
            }
        }

        if (!obj.puppetFile.empty()) {
            auto puppetData = PuppetParser::load(assets, obj.puppetFile);
            if (puppetData) {
                auto controller = std::make_unique<WallpaperEngine::SceneRuntime::PuppetAnimationController>();
                controller->loadPuppet(std::shared_ptr<PuppetData>(std::move(puppetData)));
                controller->setAnimationLayers(obj.puppetAnimationLayers);
                obj.puppetController = controller.get();
                runtime.puppetControllers.push_back(std::move(controller));
            } else {
                sLog.error("Failed to load puppet runtime data for object ", obj.name, " from ", obj.puppetFile);
            }
        }

        if (objectDebugEnabled && obj.name.find(objectDebugFilter) != std::string::npos) {
            const glm::vec3 debugOrigin =
                (obj.origin && obj.origin->value) ? obj.origin->value->getVec3() : glm::vec3(0.0f);
            const glm::vec3 debugScale =
                (obj.scale && obj.scale->value) ? obj.scale->value->getVec3() : glm::vec3(1.0f);
            const glm::vec3 debugAngles =
                (obj.angles && obj.angles->value) ? obj.angles->value->getVec3() : glm::vec3(0.0f);
            sLog.out("[ObjectDebug] obj=", obj.id,
                     " name=", obj.name,
                     " parent=", obj.parentId,
                     " attachment=", obj.attachment.empty() ? "<none>" : obj.attachment,
                     " model=", modelFile,
                     " origin=", debugOrigin.x, ",", debugOrigin.y, ",", debugOrigin.z,
                     " scale=", debugScale.x, ",", debugScale.y, ",", debugScale.z,
                     " angles=", debugAngles.x, ",", debugAngles.y, ",", debugAngles.z,
                     " autosize=", obj.autosize ? 1 : 0,
                     " cropOffset=", obj.cropOffset.x, ",", obj.cropOffset.y,
                     " puppet=", obj.puppetFile.empty() ? "<none>" : obj.puppetFile);
        }

        runtime.objects.push_back(std::move(obj));
    }

    // ---- Detect Y-up authoring on legacy (v1/v3) scenes ----
    // Some pre-v4 scenes (e.g. workshop/fantasy) were saved by editor
    // versions that author origins in Y-up (0 at scene bottom).  Heuristic:
    // any root SceneObject or SceneParticleObject whose origin.y sits outside
    // [0, orthoSize.y] must be y-up (it would be off the canvas under
    // screen-space Y-down).
    if (runtime.sceneVersion < 4) {
        const float canvasH = runtime.orthoSize.y;
        auto originY = [](const auto& o) -> float {
            if (!o.origin || !o.origin->value) return 0.0f;
            return o.origin->value->getVec3().y;
        };
        bool yUp = false;
        for (const auto& o : runtime.objects) {
            if (o.parentId >= 0) continue;
            const float y = originY(o);
            if (y < 0.0f || y > canvasH) { yUp = true; break; }
        }
        if (!yUp) {
            for (const auto& po : runtime.particles) {
                const float y = originY(po);
                if (y < 0.0f || y > canvasH) { yUp = true; break; }
            }
        }
        runtime.sceneAuthoredYUp = yUp;
        if (yUp) {
            sLog.out("[SceneLoader] detected Y-up authoring on legacy scene (v=",
                     runtime.sceneVersion, ", canvasH=", canvasH, ")");
        }
    }

    // ---- Detect shader-domain pixel motion (large-amplitude only) ----
    // Effects that translate texture sample positions per-frame produce
    // motion the FI MV pass cannot describe; FI streaming with MV=0
    // blends prev/cur sample states into a visible double-image ghost.
    //
    // Limit detection to the LARGE-AMPLITUDE effects:
    //   - shake:  translates whole texture (girl_with_headphone main char)
    //   - scroll: continuously scrolls texture
    //
    // Subtle ripple-style shifts (waterwaves, foliagesway, depthparallax,
    // auto_sway) appear in basically every scene's background and produce
    // amplitude small enough that MetalFX FI's optical-flow fallback
    // handles them acceptably — gating on those would defeat FI globally.
    {
        static const char* kShaderDomainEffects[] = {
            "effects/shake",
            "effects/scroll",
        };
        bool found = false;
        std::string trigger;
        for (const auto& obj : runtime.objects) {
            const bool visible =
                (obj.visible && obj.visible->value)
                    ? obj.visible->value->getBool()
                    : true;
            if (!visible) continue;
            for (const auto& ep : obj.effectPasses) {
                for (const char* needle : kShaderDomainEffects) {
                    if (ep.shaderName.find(needle) != std::string::npos) {
                        found = true;
                        trigger = ep.shaderName + " on obj " + std::to_string(obj.id) +
                                  " (" + obj.name + ")";
                        break;
                    }
                }
                if (found) break;
            }
            if (found) break;
        }
        runtime.sceneHasShaderDomainMotion = found;
        if (found) {
            sLog.out("[SceneLoader] scene has shader-domain motion (",
                     trigger, ") — FI streaming will be suppressed");
        }
    }

    // ---- shape:quad EffectPerspectiveUV — snap-to-particle pass ----
    //
    // For shape:quad objects whose effect uses point0..point3 (e.g.
    // lightshafts), the polygon-UV centroid converges where the radial
    // shader content meets — this should match the visual sun/source the
    // effect emanates from.  The renderer already shifts the quad so that
    // the centroid lands on obj.origin (see SceneRendererImageObject.mm).
    //
    // BUT: in long_island the author placed the 光束 (rays) shape:quad at
    // origin (2578, 1227 Y-UP) while the actual sun is the Lens Flare
    // particle at origin (2668, 1121 Y-UP) — ~140 author units apart.
    // Without help, rays converge at obj 330's authored origin, not the
    // sun.  Reference WE renders show rays converging exactly on the sun;
    // since `locktransforms` is editor-only (verified via IDA: the runtime
    // binary has zero string xrefs to it), WE achieves co-location through
    // some implicit grouping we haven't yet identified.
    //
    // Pragmatic substitute: scan all SceneParticleObjects for one within a
    // small author-distance threshold (300 units) of the shape:quad's
    // origin AND with similar parallaxDepth (within ±0.05).  If found,
    // store its origin as effectAnchorOriginOverride; the renderer uses
    // that instead of obj.origin as the polygon centroid target.
    //
    // SCENE_QUAD_SNAP_DEBUG=1 logs the snap decision for every shape:quad
    // anchored object.
    {
        static const bool kSnapDebug = []() {
            const char* s = ::getenv("SCENE_QUAD_SNAP_DEBUG");
            return s && s[0] == '1' && s[1] == '\0';
        }();
        constexpr float kSnapDistMax = 300.0f;
        constexpr float kParallaxTol = 0.05f;
        for (auto& obj : runtime.objects) {
            if (obj.shape != "quad" || !obj.hasEffectAnchorUV) continue;
            if (!obj.origin || !obj.origin->value) continue;
            const glm::vec3 quadOriginV = obj.origin->value->getVec3();
            const glm::vec2 quadOrigin(quadOriginV.x, quadOriginV.y);
            const glm::vec2 quadParallax = obj.parallaxDepth;

            const SceneParticleObject* best = nullptr;
            float bestDist2 = std::numeric_limits<float>::max();

            for (const auto& pobj : runtime.particles) {
                if (!pobj.origin || !pobj.origin->value) continue;
                // parallaxDepth filter — skip obvious non-siblings (e.g.
                // Stars at depth 0.50 vs lightshaft at 0.60)
                if (std::abs(pobj.parallaxDepth.x - quadParallax.x) > kParallaxTol ||
                    std::abs(pobj.parallaxDepth.y - quadParallax.y) > kParallaxTol) {
                    continue;
                }
                const glm::vec3 pV = pobj.origin->value->getVec3();
                const glm::vec2 d = glm::vec2(pV.x, pV.y) - quadOrigin;
                const float dist2 = d.x * d.x + d.y * d.y;
                if (dist2 < bestDist2) {
                    bestDist2 = dist2;
                    best = &pobj;
                }
            }

            if (best && bestDist2 <= kSnapDistMax * kSnapDistMax) {
                const glm::vec3 newOrigin = best->origin->value->getVec3();
                obj.effectAnchorOriginOverride = glm::vec2(newOrigin.x, newOrigin.y);
                obj.effectAnchorParallaxDepthOverride = best->parallaxDepth;
                if (kSnapDebug) {
                    sLog.out("[ShapeQuadSnap] obj=", obj.id, " name=", obj.name,
                             " quad-origin=(", quadOrigin.x, ",", quadOrigin.y, ")",
                             " snap-to particle obj=", best->id, " name=", best->name,
                             " origin=(", newOrigin.x, ",", newOrigin.y, ")",
                             " parallax=", best->parallaxDepth.x, ",", best->parallaxDepth.y,
                             " dist=", std::sqrt(bestDist2));
                }
            } else if (kSnapDebug) {
                sLog.out("[ShapeQuadSnap] obj=", obj.id, " name=", obj.name,
                         " no-particle-found; nearest dist=",
                         best ? std::sqrt(bestDist2) : -1.0f,
                         " (threshold ", kSnapDistMax, ")");
            }
        }
    }

    // ---- compose layer grouping ----
    // A passthrough (compose layer) object owns every renderable object
    // whose parentId chain transitively reaches it.  Critically, the
    // chain must be walked through `runtime.nodeTransforms` (the full
    // JSON object graph), NOT through `runtime.objects`: image-less grouping
    // nodes are filtered out of `runtime.objects` at parse time but still
    // serve as parent anchors in the JSON. Without walking nodeTransforms,
    // the chain breaks and renderable descendants get misclassified.
    //
    // The previous "ordinal boundary" algorithm (objects in scene.objects
    // order between two passthroughs are children of the first) also
    // misclassified independent top-level objects (parent=None) sitting
    // between passthroughs, which made unrelated top-level layers share
    // another compose layer's RT.
    {
        // Map JSON id of every passthrough → its runtime.objects index.
        std::unordered_map<int, int> passthroughOwnerIndexById;
        for (size_t i = 0; i < runtime.objects.size(); ++i) {
            const auto& obj = runtime.objects[i];
            if (obj.passthrough) {
                passthroughOwnerIndexById.emplace(obj.id, static_cast<int>(i));
            }
            runtime.objects[i].composeLayerOwner = -1;
        }
        if (passthroughOwnerIndexById.empty()) {
            // No compose layers in the scene — nothing to do.
        } else {
            // For each renderable object, walk its JSON parent chain via
            // nodeTransforms until we hit a passthrough or run out of
            // chain.  First passthrough hit becomes the owner.
            for (size_t i = 0; i < runtime.objects.size(); ++i) {
                auto& obj = runtime.objects[i];
                if (obj.passthrough) continue;       // owner can't own itself
                if (obj.parentId < 0) continue;      // top-level, no compose owner
                int ancestorId = obj.parentId;
                int hops = 0;                        // cycle guard (defensive)
                while (ancestorId >= 0 && hops++ < 1024) {
                    auto ownerIt = passthroughOwnerIndexById.find(ancestorId);
                    if (ownerIt != passthroughOwnerIndexById.end()) {
                        obj.composeLayerOwner = ownerIt->second;
                        break;
                    }
                    auto nodeIt = runtime.nodeTransforms.find(ancestorId);
                    if (nodeIt == runtime.nodeTransforms.end()) break;
                    ancestorId = nodeIt->second.parentId;
                }
            }

            // Some WE projectlayer assets are authored as a final passthrough
            // object that wraps the preceding top-level scene objects without
            // writing `parent` links into scene.json.  Keep the strict parent
            // chain rule for ordinary composelayers, but recover this explicit
            // projectlayer wrapper when it otherwise has no children.
            for (size_t ownerIdx = 0; ownerIdx < runtime.objects.size(); ++ownerIdx) {
                const auto& owner = runtime.objects[ownerIdx];
                if (!owner.passthrough || !owner.projectLayer) continue;
                bool hasParentChainChildren = false;
                for (const auto& candidate : runtime.objects) {
                    if (candidate.composeLayerOwner == static_cast<int>(ownerIdx)) {
                        hasParentChainChildren = true;
                        break;
                    }
                }
                if (hasParentChainChildren) continue;

                // Childless passthroughs (e.g. media's hidden 底部触摸滑块遮挡s
                // snapshot sources and their clipping_mask consumers) are
                // adopted too, so they interleave with the other children at
                // their authored scene-order slot — rendering them outside the
                // projectlayer group breaks WE's snapshot-then-cover ordering.
                // Passthroughs that own children keep their own compose group.
                std::unordered_set<int> passthroughOwnersWithChildren;
                for (const auto& candidate : runtime.objects) {
                    if (candidate.composeLayerOwner >= 0) {
                        passthroughOwnersWithChildren.insert(candidate.composeLayerOwner);
                    }
                }
                int adopted = 0;
                for (size_t i = 0; i < ownerIdx; ++i) {
                    auto& candidate = runtime.objects[i];
                    if (candidate.projectLayer) continue;
                    if (candidate.passthrough &&
                        passthroughOwnersWithChildren.count(static_cast<int>(i)) != 0) {
                        continue;
                    }
                    if (candidate.composeLayerOwner >= 0) continue;
                    candidate.composeLayerOwner = static_cast<int>(ownerIdx);
                    adopted++;
                }
                if (adopted > 0) {
                    sLog.out("[ComposeLayer] projectlayer fallback id=", owner.id,
                             " name=", owner.name,
                             " adopted=", adopted);
                }
            }
        }
        // Log compose layer assignments for debugging.
        for (size_t i = 0; i < runtime.objects.size(); ++i) {
            const auto& obj = runtime.objects[i];
            if (obj.passthrough) {
                sLog.out("[ComposeLayer] id=", obj.id, " name=", obj.name,
                         " passthrough=1 origin=",
                         obj.origin ? obj.origin->value->getVec3().x : 0.0f, ",",
                         obj.origin ? obj.origin->value->getVec3().y : 0.0f,
                         " size=", obj.size.x, "x", obj.size.y);
            } else if (obj.composeLayerOwner >= 0) {
                const auto& owner = runtime.objects[obj.composeLayerOwner];
                sLog.out("[ComposeLayer] id=", obj.id, " name=", obj.name,
                         " -> owner id=", owner.id, " (", owner.name, ")");
            }
        }

        // ---- Compose-layer effects for PARTICLES (targeted) ---------------
        // The compose-FBO path above is image-object-only; particles never
        // get a composeLayerOwner and so bypass their parent composelayer's
        // effects.  For the "particle under a tint+opacity composelayer" case
        // (m3 matrix id 4183 under composite 1322) extract the parent
        // composelayer's additive tint (BLENDMODE 31) + opacity-mask values
        // and copy them onto each affected particle; fs_particle_sprites
        // replicates them at draw time.  Kill switch: SCENE_PARTICLE_COMPOSE_FX=0.
        {
            const char* fxEnv = ::getenv("SCENE_PARTICLE_COMPOSE_FX");
            const bool composeFxEnabled = !(fxEnv && fxEnv[0] == '0' && fxEnv[1] == '\0');
            struct ComposeFx {
                bool hasTint = false; glm::vec3 tintColor{0.0f}; float tintAlpha = 1.0f;
                bool hasMask = false; std::string maskPath; float maskAlpha = 1.0f;
            };
            std::unordered_map<int, ComposeFx> fxByLayerId;
            if (composeFxEnabled) {
                for (const auto& objJson : objectsJson) {
                    const auto idIt = objJson.find("id");
                    if (idIt == objJson.end() || !idIt->is_number()) continue;
                    const int layerId = idIt->get<int>();
                    const auto imgIt = objJson.find("image");
                    const bool isComposeLayer = imgIt != objJson.end() && imgIt->is_string() &&
                        imgIt->get<std::string>().find("composelayer") != std::string::npos;
                    if (!isComposeLayer) continue;
                    const auto effIt = objJson.find("effects");
                    if (effIt == objJson.end() || !effIt->is_array()) continue;
                    ComposeFx fx;
                    for (const auto& eff : *effIt) {
                        const auto vIt = eff.find("visible");
                        if (vIt != eff.end() && vIt->is_boolean() && !vIt->get<bool>()) continue;
                        const auto fIt = eff.find("file");
                        const std::string file = (fIt != eff.end() && fIt->is_string())
                            ? fIt->get<std::string>() : std::string();
                        const auto pIt = eff.find("passes");
                        if (pIt == eff.end() || !pIt->is_array() || pIt->empty()) continue;
                        const auto& pass = (*pIt)[0];
                        if (file.find("/tint/") != std::string::npos) {
                            int blendmode = 31; // additive (the only mode replicated)
                            if (auto cIt = pass.find("combos"); cIt != pass.end() && cIt->is_object()) {
                                if (auto bIt = cIt->find("BLENDMODE"); bIt != cIt->end() && bIt->is_number())
                                    blendmode = bIt->get<int>();
                            }
                            if (blendmode != 31) continue;
                            if (auto csv = pass.find("constantshadervalues");
                                csv != pass.end() && csv->is_object()) {
                                if (auto colIt = csv->find("color");
                                    colIt != csv->end() && colIt->is_string()) {
                                    fx.tintColor = parseVec3String(colIt->get<std::string>(),
                                                                   glm::vec3(0.0f));
                                    fx.hasTint = true;
                                }
                                if (auto aIt = csv->find("alpha");
                                    aIt != csv->end() && aIt->is_number())
                                    fx.tintAlpha = aIt->get<float>();
                            }
                        } else if (file.find("/opacity/") != std::string::npos) {
                            if (auto tIt = pass.find("textures");
                                tIt != pass.end() && tIt->is_array() && tIt->size() >= 2) {
                                const auto& m = (*tIt)[1];
                                if (m.is_string()) {
                                    fx.maskPath = m.get<std::string>();
                                    fx.hasMask = !fx.maskPath.empty();
                                }
                            }
                            if (auto csv = pass.find("constantshadervalues");
                                csv != pass.end() && csv->is_object()) {
                                if (auto aIt = csv->find("alpha");
                                    aIt != csv->end() && aIt->is_number())
                                    fx.maskAlpha = aIt->get<float>();
                            }
                        }
                    }
                    if (fx.hasTint || fx.hasMask)
                        fxByLayerId.emplace(layerId, std::move(fx));
                }
            }
            if (!fxByLayerId.empty()) {
                for (auto& p : runtime.particles) {
                    int ancestorId = p.parentId;
                    int hops = 0;
                    while (ancestorId >= 0 && hops++ < 1024) {
                        auto fxIt = fxByLayerId.find(ancestorId);
                        if (fxIt != fxByLayerId.end()) {
                            const ComposeFx& fx = fxIt->second;
                            // Apply to the system AND recurse into inline child
                            // definitions: the matrix's matrix_trail grandchild is
                            // rendered inside the promoted matrix_code system using
                            // its ChildParticle::definition (not a top-level
                            // runtime.particle), so it must be tagged here too or it
                            // renders untinted (green) over the tinted glyphs.
                            std::function<void(SceneParticleObject&)> applyFx =
                                [&](SceneParticleObject& obj) {
                                    if (fx.hasTint) {
                                        obj.composeTintEnabled = true;
                                        obj.composeTintColor = fx.tintColor;
                                        obj.composeTintAlpha = fx.tintAlpha;
                                    }
                                    if (fx.hasMask) {
                                        obj.composeMaskEnabled = true;
                                        obj.composeMaskPath = fx.maskPath;
                                        obj.composeMaskAlpha = fx.maskAlpha;
                                    }
                                    for (auto& ch : obj.children) {
                                        if (ch.definition) applyFx(*ch.definition);
                                    }
                                };
                            applyFx(p);
                            sLog.out("[ComposeParticle] id=", p.id, " name=", p.name,
                                     " <- composelayer ", ancestorId,
                                     " tint=", (int)fx.hasTint,
                                     " mask=", fx.hasMask ? fx.maskPath : std::string("-"));
                            break;
                        }
                        auto nodeIt = runtime.nodeTransforms.find(ancestorId);
                        if (nodeIt == runtime.nodeTransforms.end()) break;
                        ancestorId = nodeIt->second.parentId;
                    }
                }
            }
        }

        // Build composeGroups side-table for the experimental FBO path.
        // One entry per passthrough object; enumerates children by id in
        // scene.objects order.  The "contiguous" flag records whether the
        // children form an unbroken run (interleaved with unrelated objects
        // in the source JSON is legal but worth noting for diagnostics).
        std::unordered_map<int, size_t> groupIndexByOwnerIdx;
        for (size_t i = 0; i < runtime.objects.size(); ++i) {
            const auto& obj = runtime.objects[i];
            if (!obj.passthrough) continue;
            SceneRuntime::ComposeGroup g;
            g.composeOwnerId = obj.id;
            g.composeOwnerIndex = static_cast<int>(i);
            g.contiguousInSceneObjects = true;
            groupIndexByOwnerIdx.emplace(static_cast<int>(i), runtime.composeGroups.size());
            runtime.composeGroups.push_back(std::move(g));
        }
        int prevChildGroupIdx = -1;
        int lastChildSceneIndex = -1;
        for (size_t i = 0; i < runtime.objects.size(); ++i) {
            const auto& obj = runtime.objects[i];
            // A passthrough with a compose owner (projectlayer-adopted childless
            // passthrough) is BOTH the owner of its own (empty) group and a
            // child slot in its adopter's group, so it keeps its scene-order
            // interleave inside the projectlayer composite.
            if (obj.composeLayerOwner < 0) {
                // Any non-child between compose children implies non-contiguous.
                if (prevChildGroupIdx >= 0) {
                    // If we just left a contiguous run, reset prev tracker.
                    prevChildGroupIdx = -1;
                }
                continue;
            }
            auto it = groupIndexByOwnerIdx.find(obj.composeLayerOwner);
            if (it == groupIndexByOwnerIdx.end()) continue;
            auto& group = runtime.composeGroups[it->second];
            if (!group.childIds.empty() && prevChildGroupIdx != (int)it->second) {
                // We're adding a child to a group that had been "closed" by an
                // intervening unrelated object — mark non-contiguous.
                group.contiguousInSceneObjects = false;
            }
            group.childIds.push_back(obj.id);
            prevChildGroupIdx = static_cast<int>(it->second);
            lastChildSceneIndex = static_cast<int>(i);
        }
        (void)lastChildSceneIndex;
        for (size_t gi = 0; gi < runtime.composeGroups.size(); ++gi) {
            const auto& g = runtime.composeGroups[gi];
            runtime.composeGroupByOwnerId.emplace(g.composeOwnerId, gi);
            sLog.out("[ComposeGroup] owner_id=", g.composeOwnerId,
                     " owner_index=", g.composeOwnerIndex,
                     " children=", g.childIds.size(),
                     " contiguous=", g.contiguousInSceneObjects ? 1 : 0);
        }
    }

    // Publish immutable PUEC topology/reach plans at the load boundary for
    // every Puppet object. This is CPU-only metadata: the renderer allocates no
    // compact atlas until the GUI setting or the environment capability route
    // selects a registered plan. Keeping publication independent of activation
    // lets the experimental switch take effect without a wallpaper reload.
    for (auto& object : runtime.objects) {
        if (!object.puppetController) continue;
        object.puppetEffectRuntimePlan =
            buildPuppetEffectRuntimePlan(object, runtime, assets);
        const auto& runtimePlan = *object.puppetEffectRuntimePlan;
        std::vector<uint32_t> shaderDependencyMasks;
        shaderDependencyMasks.reserve(object.effectPasses.size());
        for (const auto& pass : object.effectPasses) {
            shaderDependencyMasks.push_back(
                loadShaderRuntimeDependencyMask(pass.shaderName, assets));
        }
        object.puppetSparseEffectPlan =
            std::make_shared<const PuppetSparseEffectPlan>(
                buildPuppetSparseEffectPlan({
                    .object = &object,
                    .domain = &runtimePlan.compact,
                    .dependency = &runtimePlan.dependency,
                    .reach = &runtimePlan.reach,
                    .shaderRuntimeDependencyMasks =
                        std::move(shaderDependencyMasks),
                }));
    }

    // Auto-detect: scenes that have any camera-parallax-eligible image with
    // nonzero parallaxDepth are eligible for SCENE_AUTO_PARALLAX_STATIC. Scans
    // both
    // runtime.objects (visible images) and runtime.nodeTransforms (the full
    // graph including image="" container nodes that propagate depth to
    // children).  When neither yields a nonzero depth, the scene's render
    // is byte-identical with or without the static-parallax shift, so the
    // flag stays false → no behavior change.
    if (runtime.parallax.enabled) {
        bool eligible = false;
        std::unordered_set<int> ineligibleImageRootIds;
        for (const auto& obj : runtime.objects) {
            if (!imageRootAcceptsCameraParallax(obj.fullscreen, obj.autosize)) {
                ineligibleImageRootIds.insert(obj.id);
                continue;
            }
            if (obj.parallaxDepth.x != 0.0f || obj.parallaxDepth.y != 0.0f) {
                eligible = true;
                break;
            }
        }
        if (!eligible) {
            for (const auto& [id, node] : runtime.nodeTransforms) {
                if (ineligibleImageRootIds.contains(id)) continue;
                if (node.hasParallaxDepth &&
                    (node.parallaxDepth.x != 0.0f || node.parallaxDepth.y != 0.0f)) {
                    eligible = true;
                    break;
                }
            }
        }
        if (!eligible) {
            for (const auto& particle : runtime.particles) {
                if (particle.hasParallaxDepth &&
                    (particle.parallaxDepth.x != 0.0f || particle.parallaxDepth.y != 0.0f)) {
                    eligible = true;
                    break;
                }
            }
        }
        runtime.parallax.staticAutoEligible = eligible;
        sLog.out("[ParallaxAuto] staticAutoEligible=", eligible ? 1 : 0,
                 " scene-parallax.enabled=1 amount=", runtime.parallax.amount);
    } else {
        sLog.out("[ParallaxAuto] staticAutoEligible=0 (scene parallax disabled)");
    }

    return runtime;
}

} // namespace SceneRuntime
