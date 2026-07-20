#include "EffectSampleReach.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <limits>
#include <set>
#include <sstream>
#include <string_view>
#include <unordered_set>

#include "EffectOptimization/EffectSourceIdentity.h"
#include "SceneObject.h"
#include "SceneRuntime.h"
#include "WallpaperEngine/Assets/AssetLocator.h"
#include "WallpaperEngine/Data/Model/DynamicValue.h"
#include "WallpaperEngine/Data/Model/Property.h"

namespace SceneRuntime {
namespace {

using DynamicValue = WallpaperEngine::Data::Model::DynamicValue;
using PropertySlider = WallpaperEngine::Data::Model::PropertySlider;
using ShaderConstantMap = WallpaperEngine::Data::Model::ShaderConstantMap;
using UserSetting = WallpaperEngine::Data::Model::UserSetting;

constexpr double kEpsilon = 1.0e-9;

bool finitePositive(double value) {
    return std::isfinite(value) && value > 0.0;
}

std::string lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

std::string compactSource(std::string_view source) {
    std::string out;
    out.reserve(source.size());
    bool lineComment = false;
    bool blockComment = false;
    for (size_t i = 0; i < source.size();) {
        if (lineComment) {
            if (source[i] == '\n') lineComment = false;
            ++i;
            continue;
        }
        if (blockComment) {
            if (i + 1 < source.size() && source[i] == '*' && source[i + 1] == '/') {
                blockComment = false;
                i += 2;
            } else {
                ++i;
            }
            continue;
        }
        if (i + 1 < source.size() && source[i] == '/' && source[i + 1] == '/') {
            lineComment = true;
            i += 2;
            continue;
        }
        if (i + 1 < source.size() && source[i] == '/' && source[i + 1] == '*') {
            blockComment = true;
            i += 2;
            continue;
        }
        const unsigned char byte = static_cast<unsigned char>(source[i]);
        if (!std::isspace(byte)) out.push_back(static_cast<char>(byte));
        ++i;
    }
    return out;
}

bool containsAny(std::string_view source,
                 std::initializer_list<std::string_view> tokens) {
    for (const auto token : tokens) {
        if (source.find(token) != std::string_view::npos) return true;
    }
    return false;
}

bool containsAll(std::string_view source,
                 std::initializer_list<std::string_view> tokens) {
    for (const auto token : tokens) {
        if (source.find(token) == std::string_view::npos) return false;
    }
    return true;
}

int effectiveCombo(const ScenePass& pass, const std::string& key, int fallback = 0) {
    if (const auto it = pass.overrideCombos.find(key); it != pass.overrideCombos.end()) {
        return it->second;
    }
    if (const auto it = pass.combos.find(key); it != pass.combos.end()) {
        return it->second;
    }
    if (const auto it = pass.comboDefaults.find(key); it != pass.comboDefaults.end()) {
        return it->second;
    }
    return fallback;
}

std::vector<double> numericValue(const DynamicValue& value) {
    switch (value.getType()) {
        case DynamicValue::UnderlyingType::IVec4: {
            const auto v = value.getIVec4();
            return {(double)v.x, (double)v.y, (double)v.z, (double)v.w};
        }
        case DynamicValue::UnderlyingType::IVec3: {
            const auto v = value.getIVec3();
            return {(double)v.x, (double)v.y, (double)v.z};
        }
        case DynamicValue::UnderlyingType::IVec2: {
            const auto v = value.getIVec2();
            return {(double)v.x, (double)v.y};
        }
        case DynamicValue::UnderlyingType::Vec4: {
            const auto v = value.getVec4();
            return {(double)v.x, (double)v.y, (double)v.z, (double)v.w};
        }
        case DynamicValue::UnderlyingType::Vec3: {
            const auto v = value.getVec3();
            return {(double)v.x, (double)v.y, (double)v.z};
        }
        case DynamicValue::UnderlyingType::Vec2: {
            const auto v = value.getVec2();
            return {(double)v.x, (double)v.y};
        }
        case DynamicValue::UnderlyingType::Boolean:
            return {value.getBool() ? 1.0 : 0.0};
        case DynamicValue::UnderlyingType::Int:
            return {(double)value.getInt()};
        case DynamicValue::UnderlyingType::Float:
            return {(double)value.getFloat()};
        default:
            return {};
    }
}

const UserSetting* effectiveSetting(const ScenePass& pass, const std::string& key) {
    if (const auto it = pass.overrideConstants.find(key);
        it != pass.overrideConstants.end() && it->second) {
        return it->second.get();
    }
    if (const auto it = pass.constants.find(key);
        it != pass.constants.end() && it->second) {
        return it->second.get();
    }
    return nullptr;
}

bool boundUsesAnimation(const ScenePass& pass, const std::string& key) {
    return std::any_of(pass.constantAnimations.begin(), pass.constantAnimations.end(),
                       [&](const ShaderConstantAnimation& animation) {
                           return animation.constantName == key;
                       });
}

bool boundUsesTimeStage(const ScenePass& pass, const std::string& key) {
    return std::find(pass.timeStageConstantNames.begin(),
                     pass.timeStageConstantNames.end(), key) !=
           pass.timeStageConstantNames.end();
}

const AudioReactiveConstantBinding* audioBindingFor(
    const SceneObject* object,
    size_t passIndex,
    const std::string& key) {
    if (object == nullptr) return nullptr;
    for (const auto& binding : object->audioConstantBindings) {
        if (binding.passIndex == static_cast<int>(passIndex) &&
            binding.constantName == key) {
            return &binding;
        }
    }
    return nullptr;
}

EffectConstantBound constantBound(const ScenePass& pass,
                                  size_t passIndex,
                                  const SceneObject* object,
                                  const std::string& key) {
    EffectConstantBound result;
    result.key = key;
    const UserSetting* setting = effectiveSetting(pass, key);
    if (setting == nullptr || !setting->value) {
        result.provenance = "missing";
        return result;
    }
    result.found = true;
    result.current = numericValue(*setting->value);
    if (result.current.empty() ||
        !std::all_of(result.current.begin(), result.current.end(),
                     [](double value) { return std::isfinite(value); })) {
        result.provenance = "non-finite-current";
        return result;
    }

    if (const auto* audio = audioBindingFor(object, passIndex, key)) {
        const double a = (double)audio->cfg.multiplier * audio->cfg.smoothMin;
        const double b = (double)audio->cfg.multiplier * audio->cfg.smoothMax;
        if (!std::isfinite(a) || !std::isfinite(b)) {
            result.dynamic = true;
            result.provenance = "audio-unbounded";
            return result;
        }
        result.dynamic = true;
        result.proven = true;
        result.minimum = {std::min(a, b)};
        result.maximum = {std::max(a, b)};
        result.provenance = "audio-clamp";
        return result;
    }

    if (boundUsesAnimation(pass, key) || boundUsesTimeStage(pass, key)) {
        result.dynamic = true;
        result.provenance = boundUsesTimeStage(pass, key)
                                ? "time-stage-unmodeled"
                                : "keyframe-interpolation-unmodeled";
        return result;
    }

    if (setting->property) {
        if (const auto* slider = dynamic_cast<const PropertySlider*>(setting->property.get())) {
            if (std::isfinite(slider->slider.min) && std::isfinite(slider->slider.max)) {
                result.dynamic = true;
                result.proven = true;
                const double lo = std::min((double)slider->slider.min,
                                           (double)slider->slider.max);
                const double hi = std::max((double)slider->slider.min,
                                           (double)slider->slider.max);
                result.minimum.assign(result.current.size(), lo);
                result.maximum.assign(result.current.size(), hi);
                result.provenance = "property-slider";
                return result;
            }
        }
        result.dynamic = true;
        result.provenance = "non-slider-property-unmodeled";
        return result;
    }

    result.proven = true;
    result.minimum = result.current;
    result.maximum = result.current;
    result.provenance = "static-exact";
    return result;
}

std::optional<double> maxAbs(const EffectConstantBound& bound,
                             size_t component = 0) {
    if (!bound.proven || bound.minimum.empty() || bound.maximum.empty()) {
        return std::nullopt;
    }
    const size_t i = std::min(component, bound.minimum.size() - 1);
    const size_t j = std::min(component, bound.maximum.size() - 1);
    const double result = std::max(std::abs(bound.minimum[i]),
                                   std::abs(bound.maximum[j]));
    if (!std::isfinite(result)) return std::nullopt;
    return result;
}

std::optional<std::pair<double, double>> minMax(
    const EffectConstantBound& bound,
    size_t component = 0) {
    if (!bound.proven || bound.minimum.empty() || bound.maximum.empty()) {
        return std::nullopt;
    }
    const size_t i = std::min(component, bound.minimum.size() - 1);
    const size_t j = std::min(component, bound.maximum.size() - 1);
    const double lo = std::min(bound.minimum[i], bound.maximum[j]);
    const double hi = std::max(bound.minimum[i], bound.maximum[j]);
    if (!std::isfinite(lo) || !std::isfinite(hi)) return std::nullopt;
    return std::pair<double, double>{lo, hi};
}

void fail(EffectPassSampleReach& result,
          EffectSampleReachReason reason,
          std::string detail,
          EffectSampleReachClass reachClass = EffectSampleReachClass::Unknown) {
    result.supported = false;
    result.reason = reason;
    result.detail = std::move(detail);
    result.reachClass = reachClass;
}

void succeed(EffectPassSampleReach& result,
             EffectSampleReachClass reachClass,
             std::string detail) {
    result.supported = true;
    result.reason = EffectSampleReachReason::None;
    result.detail = std::move(detail);
    result.reachClass = reachClass;
}

void setLogicalReach(EffectPassSampleReach& result,
                     double logicalX,
                     double logicalY,
                     uint32_t width,
                     uint32_t height) {
    result.logicalReachX = std::max(0.0, logicalX);
    result.logicalReachY = std::max(0.0, logicalY);
    result.normalizedReachX = width == 0 ? 0.0 : result.logicalReachX / width;
    result.normalizedReachY = height == 0 ? 0.0 : result.logicalReachY / height;
}

void setNormalizedReach(EffectPassSampleReach& result,
                        double normalizedX,
                        double normalizedY,
                        uint32_t width,
                        uint32_t height) {
    result.normalizedReachX = std::max(0.0, normalizedX);
    result.normalizedReachY = std::max(0.0, normalizedY);
    result.logicalReachX = result.normalizedReachX * width;
    result.logicalReachY = result.normalizedReachY * height;
}

bool bindingLooksLikeMask(const TextureBinding& binding) {
    const std::string path = lowercase(
        binding.name.empty() ? binding.fallbackName : binding.name);
    return path.starts_with("masks/") || path.find("mask") != std::string::npos;
}

std::vector<std::string> primarySampleCoordinates(std::string_view compact) {
    std::vector<std::string> result;
    constexpr std::array<std::string_view, 4> functions = {
        "texSample2D(", "texture2D(", "texture(", "texSample2DLod("};
    for (const auto function : functions) {
        size_t cursor = 0;
        while ((cursor = compact.find(function, cursor)) != std::string_view::npos) {
            const size_t begin = cursor + function.size();
            size_t end = begin;
            int depth = 1;
            for (; end < compact.size() && depth > 0; ++end) {
                if (compact[end] == '(') ++depth;
                if (compact[end] == ')') --depth;
            }
            if (depth != 0 || end <= begin) break;
            const std::string_view args = compact.substr(begin, end - begin - 1);
            size_t comma = std::string_view::npos;
            int nested = 0;
            for (size_t i = 0; i < args.size(); ++i) {
                if (args[i] == '(' || args[i] == '[') ++nested;
                if (args[i] == ')' || args[i] == ']') --nested;
                if (args[i] == ',' && nested == 0) {
                    comma = i;
                    break;
                }
            }
            if (comma != std::string_view::npos &&
                args.substr(0, comma) == "g_Texture0") {
                result.emplace_back(args.substr(comma + 1));
            }
            cursor = end;
        }
    }
    return result;
}

bool isPointwiseCoordinate(std::string_view coordinate) {
    return coordinate == "v_TexCoord.xy" || coordinate == "v_TexCoord.zw" ||
           coordinate == "a_TexCoord" || coordinate == "a_TexCoord.xy" ||
           coordinate == "texCoord" || coordinate == "texCoords";
}

bool allPrimarySamplesPointwise(const std::vector<std::string>& coordinates) {
    return std::all_of(coordinates.begin(), coordinates.end(),
                       [](const std::string& coordinate) {
                           return isPointwiseCoordinate(coordinate);
                       });
}

std::string sourceClosureHash(const EffectPassSourceBundle& sources) {
    std::ostringstream canonical;
    canonical << "vertex\0" << sources.vertex << "\0fragment\0" << sources.fragment;
    for (const auto& [name, source] : sources.includes) {
        canonical << "\0include\0" << name << '\0' << source;
    }
    return EffectOptimization::sha256Bytes(canonical.str());
}

std::string basename(const std::string& shaderName) {
    const size_t slash = shaderName.find_last_of("/\\");
    return lowercase(slash == std::string::npos ? shaderName
                                                : shaderName.substr(slash + 1));
}

bool isHistoryName(std::string_view raw) {
    const std::string value = lowercase(std::string(raw));
    if (value == "previous" || value == "current") return false;
    return containsAny(value, {"history", "previousframe", "prevframe", "feedback",
                               "temporal"});
}

bool isGlobalTargetName(std::string_view raw) {
    const std::string value = lowercase(std::string(raw));
    return containsAny(value, {"fullframe", "scene", "screen", "global"});
}

void collectIncludes(const std::string& source,
                     WallpaperEngine::Assets::AssetLocator& assets,
                     std::map<std::string, std::string>& includes,
                     unsigned depth = 0) {
    if (depth > 16 || includes.size() >= 64) return;
    size_t cursor = 0;
    while ((cursor = source.find("#include", cursor)) != std::string::npos) {
        const size_t quote = source.find('"', cursor + 8);
        if (quote == std::string::npos) break;
        const size_t end = source.find('"', quote + 1);
        if (end == std::string::npos) break;
        const std::string name = source.substr(quote + 1, end - quote - 1);
        cursor = end + 1;
        if (name.empty() || includes.contains(name)) continue;
        try {
            std::string bytes = assets.includeShader(name);
            includes.emplace(name, bytes);
            collectIncludes(bytes, assets, includes, depth + 1);
        } catch (...) {
            includes.emplace(name, std::string{});
        }
    }
}

EffectPassSourceBundle loadSources(const ScenePass& pass,
                                   WallpaperEngine::Assets::AssetLocator& assets) {
    EffectPassSourceBundle result;
    if (pass.shaderName.empty()) return result;
    try {
        result.vertex = assets.vertexShader(pass.shaderName);
    } catch (...) {
    }
    try {
        result.fragment = assets.fragmentShader(pass.shaderName);
    } catch (...) {
    }
    collectIncludes(result.vertex, assets, result.includes);
    collectIncludes(result.fragment, assets, result.includes);
    return result;
}

std::pair<double, double> targetScaleFor(
    const ScenePass& pass,
    const SceneRuntime& scene) {
    if (!pass.target || pass.target->empty()) return {1.0, 1.0};
    const auto spec = scene.rts.getSpec(scene.rts.resolve(*pass.target));
    if (!spec) return {1.0, 1.0};
    if (spec->fixedWidth > 0 && spec->fixedHeight > 0) {
        return {1.0, 1.0};
    }
    const double scale = finitePositive(spec->scale) ? spec->scale : 1.0;
    return {scale, scale};
}

}  // namespace

const char* effectSampleReachClassName(EffectSampleReachClass value) noexcept {
    switch (value) {
        case EffectSampleReachClass::Pointwise: return "pointwise";
        case EffectSampleReachClass::FixedLocal: return "fixed-local";
        case EffectSampleReachClass::PropertyBounded: return "property-bounded";
        case EffectSampleReachClass::Multirate: return "multirate";
        case EffectSampleReachClass::Global: return "global";
        case EffectSampleReachClass::Unknown: return "unknown";
    }
    return "unknown";
}

const char* effectSampleReachReasonName(EffectSampleReachReason value) noexcept {
    switch (value) {
        case EffectSampleReachReason::None: return "none";
        case EffectSampleReachReason::Inactive: return "inactive";
        case EffectSampleReachReason::SwapCommand: return "swap-command";
        case EffectSampleReachReason::SourceUnavailable: return "source-unavailable";
        case EffectSampleReachReason::SourceShapeMismatch: return "source-shape-mismatch";
        case EffectSampleReachReason::UnsupportedShader: return "unsupported-shader";
        case EffectSampleReachReason::DynamicBoundUnknown: return "dynamic-bound-unknown";
        case EffectSampleReachReason::NonFiniteBound: return "non-finite-bound";
        case EffectSampleReachReason::ImplicitLodUnmodeled: return "implicit-lod-unmodeled";
        case EffectSampleReachReason::DerivativeUnmodeled: return "derivative-unmodeled";
        case EffectSampleReachReason::WrapUnmodeled: return "wrap-unmodeled";
        case EffectSampleReachReason::ExternalTarget: return "external-target";
        case EffectSampleReachReason::HistoryFeedback: return "history-feedback";
        case EffectSampleReachReason::GlobalRead: return "global-read";
        case EffectSampleReachReason::UnsupportedRenderState: return "unsupported-render-state";
        case EffectSampleReachReason::UnsupportedCommand: return "unsupported-command";
    }
    return "unknown";
}

std::vector<double> effectConstantCurrentValue(
    const ScenePass& pass,
    const std::string& key) {
    const UserSetting* setting = effectiveSetting(pass, key);
    if (setting == nullptr || !setting->value) return {};
    return numericValue(*setting->value);
}

EffectPassSampleReach analyzeEffectPassSampleReach(
    const ScenePass& pass,
    size_t passIndex,
    const EffectPassSourceBundle& sources,
    const EffectSampleReachContext& context) {
    EffectPassSampleReach result;
    result.passIndex = passIndex;
    result.active = scenePassEffectVisible(pass);
    result.shaderName = pass.shaderName;
    result.targetScaleX = finitePositive(context.targetScaleX)
                              ? context.targetScaleX
                              : 1.0;
    result.targetScaleY = finitePositive(context.targetScaleY)
                              ? context.targetScaleY
                              : 1.0;
    result.vertexSourceSha256 =
        EffectOptimization::sha256Bytes(sources.vertex);
    result.fragmentSourceSha256 =
        EffectOptimization::sha256Bytes(sources.fragment);
    result.sourceClosureSha256 = sourceClosureHash(sources);

    for (const auto& binding : pass.textures) {
        const std::string name = !binding.name.empty() ? binding.name
                                                       : binding.fallbackName;
        result.sampledBindings.push_back(
            "texture[" + std::to_string(binding.index) + "]=" + name);
        if (binding.index > 0 && bindingLooksLikeMask(binding)) {
            result.usesMask = true;
        }
    }
    for (const auto& [index, name] : pass.binds) {
        result.sampledBindings.push_back(
            "bind[" + std::to_string(index) + "]=" + name);
        result.usesNamedTarget = result.usesNamedTarget ||
                                 (name != "previous" && name != "current");
    }
    result.usesMask = result.usesMask || effectiveCombo(pass, "MASK", 0) != 0;

    if (!result.active) {
        result.supported = true;
        result.reason = EffectSampleReachReason::Inactive;
        result.detail = "inactive pass contributes no reach";
        result.reachClass = EffectSampleReachClass::Pointwise;
        return result;
    }
    if (pass.type == PassType::Swap) {
        result.supported = true;
        result.reason = EffectSampleReachReason::SwapCommand;
        result.detail = "swap mutates logical ping identity without sampling";
        result.reachClass = EffectSampleReachClass::Pointwise;
        return result;
    }
    if (context.historyFeedback) {
        fail(result, EffectSampleReachReason::HistoryFeedback,
             "named binding has frame-history/feedback semantics");
        return result;
    }
    if (!context.namedTargetsLocal) {
        fail(result, EffectSampleReachReason::ExternalTarget,
             "named binding has no reaching definition in this object");
        return result;
    }
    if (pass.type == PassType::Copy) {
        result.samplerGuardX = 1;
        result.samplerGuardY = 1;
        succeed(result, EffectSampleReachClass::FixedLocal,
                "local copy preserves the same logical footprint");
        result.proofAnchors = {"command=copy", "source/target reaching definition"};
        return result;
    }
    if (pass.type != PassType::Material) {
        fail(result, EffectSampleReachReason::UnsupportedCommand,
             "unknown pass command");
        return result;
    }
    if (sources.vertex.empty() || sources.fragment.empty()) {
        fail(result, EffectSampleReachReason::SourceUnavailable,
             "vertex or fragment source unavailable");
        return result;
    }

    const std::string vertex = compactSource(sources.vertex);
    const std::string fragment = compactSource(sources.fragment);
    const std::string combined = vertex + fragment;
    result.usesLogicalFragmentCoordinate =
        containsAny(combined, {"gl_FragCoord", "v_ScreenCoord", "g_EffectModelViewProjectionMatrix"});
    result.usesLogicalResolution =
        containsAny(combined, {"g_Texture0Resolution", "g_Texture1Resolution",
                               "g_Resolution", "g_ScreenSize"});
    result.usesMip = containsAny(combined, {"texSample2DLod(", "texture2DLod(",
                                            "textureLod(", "textureGather(",
                                            "texelFetch("});
    result.usesDerivative = containsAny(combined, {"dFdx(", "dFdy(", "fwidth(",
                                                   "dfdx(", "dfdy("});
    result.usesRepeatOrMirror =
        containsAny(lowercase(sources.vertex + sources.fragment),
                    {"addressmode\":\"repeat", "addressmode\":\"mirror",
                     "wrap\":\"repeat", "wrap\":\"mirror"});
    if (result.usesMip) {
        fail(result, EffectSampleReachReason::ImplicitLodUnmodeled,
             "explicit mip/load/gather footprint is not modeled");
        return result;
    }
    if (result.usesDerivative) {
        fail(result, EffectSampleReachReason::DerivativeUnmodeled,
             "derivative footprint is not modeled");
        return result;
    }
    if (result.usesRepeatOrMirror) {
        fail(result, EffectSampleReachReason::WrapUnmodeled,
             "repeat/mirror address mode is not modeled");
        return result;
    }

    const std::string shader = basename(pass.shaderName);
    const uint32_t width = context.logicalWidth;
    const uint32_t height = context.logicalHeight;
    const auto primaryCoordinates = primarySampleCoordinates(fragment);
    if (!primaryCoordinates.empty()) {
        result.samplerGuardX = static_cast<uint32_t>(
            std::ceil(1.0 / result.targetScaleX));
        result.samplerGuardY = static_cast<uint32_t>(
            std::ceil(1.0 / result.targetScaleY));
    }

    if (shader == "shake") {
        if (!containsAll(fragment,
                         {"g_Amp*g_Amp", "flowMask", "texCoordOffset+v_TexCoord.xy"})) {
            fail(result, EffectSampleReachReason::SourceShapeMismatch,
                 "shake source anchors changed");
            return result;
        }
        auto strength = constantBound(pass, passIndex, context.object, "strength");
        result.constantBounds.push_back(strength);
        const auto amp = maxAbs(strength);
        if (!amp) {
            fail(result, EffectSampleReachReason::DynamicBoundUnknown,
                 "shake strength has no proven domain");
            return result;
        }
        const double temporal = effectiveCombo(pass, "AUDIOPROCESSING", 0) == 0
                                    ? 1.0
                                    : 2.0;
        const double radius = (*amp) * (*amp) * 1.004 * temporal;
        if (!std::isfinite(radius)) {
            fail(result, EffectSampleReachReason::NonFiniteBound,
                 "shake radius is non-finite");
            return result;
        }
        setNormalizedReach(result, radius, radius, width, height);
        result.proofAnchors = {"g_Amp*g_Amp", "flow channel in [0,1]",
                               "temporal offset bounded"};
        succeed(result, EffectSampleReachClass::PropertyBounded,
                "bounded primary displacement in normalized logical UV");
        return result;
    }

    if (shader == "waterwaves") {
        if (!containsAll(fragment,
                         {"g_Strength*g_Strength", "texCoord+=", "texSample2D(g_Texture0,texCoord)"})) {
            fail(result, EffectSampleReachReason::SourceShapeMismatch,
                 "waterwaves source anchors changed");
            return result;
        }
        if (effectiveCombo(pass, "PERSPECTIVE", 0) != 0) {
            fail(result, EffectSampleReachReason::DynamicBoundUnknown,
                 "projective UV denominator is not bounded");
            return result;
        }
        auto strength = constantBound(pass, passIndex, context.object, "strength");
        result.constantBounds.push_back(strength);
        const auto value = maxAbs(strength);
        if (!value) {
            fail(result, EffectSampleReachReason::DynamicBoundUnknown,
                 "waterwaves strength has no proven domain");
            return result;
        }
        const double radius = (*value) * (*value);
        setNormalizedReach(result, radius, radius, width, height);
        result.proofAnchors = {"abs(sin)^exponent <= 1", "unit rotated direction",
                               "g_Strength^2"};
        succeed(result, EffectSampleReachClass::PropertyBounded,
                "bounded wave displacement in normalized logical UV");
        return result;
    }

    if (shader == "iris") {
        if (!containsAll(vertex,
                         {"da*=g_Scale*0.001", "g_NoiseAmount", "v_TexCoordIris=da.xy"}) ||
            !containsAll(fragment,
                         {"v_TexCoord.xy+v_TexCoordIris.xy", "texSample2D(g_Texture0"})) {
            fail(result, EffectSampleReachReason::SourceShapeMismatch,
                 "iris source anchors changed");
            return result;
        }
        auto scale = constantBound(pass, passIndex, context.object, "scale");
        auto noise = constantBound(pass, passIndex, context.object, "noiseamount");
        result.constantBounds.push_back(scale);
        result.constantBounds.push_back(noise);
        const auto sx = maxAbs(scale, 0);
        const auto sy = maxAbs(scale, 1);
        const auto n = maxAbs(noise);
        if (!sx || !sy || !n) {
            fail(result, EffectSampleReachReason::DynamicBoundUnknown,
                 "iris scale/noise domain is not proven");
            return result;
        }
        // motion2 + motion4 contributes at most two; authored noise adds one
        // bounded sine per component.
        setNormalizedReach(result, (2.0 + *n) * *sx * 0.001,
                           (2.0 + *n) * *sy * 0.001, width, height);
        result.proofAnchors = {"two base sine terms", "one noise sine term",
                               "g_Scale*0.001"};
        succeed(result, EffectSampleReachClass::PropertyBounded,
                "bounded iris displacement in normalized logical UV");
        return result;
    }

    if (shader == "shine_cast") {
        if (!containsAll(fragment,
                         {"dist*=g_Length", "direction=direction*dist/sampleDrop",
                          "texSample2D(g_Texture0,texCoords)"}) ||
            !containsAll(vertex, {"vec2(0,0.5)", "g_Texture0Resolution.x/g_Texture0Resolution.y"})) {
            fail(result, EffectSampleReachReason::SourceShapeMismatch,
                 "shine_cast source anchors changed");
            return result;
        }
        auto length = constantBound(pass, passIndex, context.object, "raylength");
        result.constantBounds.push_back(length);
        const auto value = maxAbs(length);
        if (!value || height == 0) {
            fail(result, EffectSampleReachReason::DynamicBoundUnknown,
                 "shine ray length has no proven domain");
            return result;
        }
        const double x = 0.5 * *value;
        const double y = x * static_cast<double>(width) /
                         static_cast<double>(height);
        setNormalizedReach(result, x, y, width, height);
        result.proofAnchors = {"base direction magnitude 0.5", "g_Length",
                               "aspect correction"};
        succeed(result, EffectSampleReachClass::PropertyBounded,
                "bounded multirate ray gather");
        return result;
    }

    if (shader == "shine_gaussian") {
        const auto include = sources.includes.find("common_blur.h");
        if (!containsAll(fragment, {"blur13a(", "blur7a(", "blur3a("}) ||
            include == sources.includes.end() ||
            !containsAll(compactSource(include->second),
                         {"5.2062900776825969", "3.2979348079914822", "2.3515644035337887"})) {
            fail(result, EffectSampleReachReason::SourceShapeMismatch,
                 "shine_gaussian/common_blur source anchors changed");
            return result;
        }
        auto scale = constantBound(pass, passIndex, context.object, "scale");
        result.constantBounds.push_back(scale);
        const int kernel = effectiveCombo(pass, "KERNEL", 0);
        const double tap = kernel == 0 ? 5.2062900777 : (kernel == 1 ? 3.0 : 1.0);
        const auto sx = maxAbs(scale, 0);
        const auto sy = maxAbs(scale, 1);
        if (!sx || !sy) {
            fail(result, EffectSampleReachReason::DynamicBoundUnknown,
                 "gaussian scale has no proven domain");
            return result;
        }
        const bool vertical = effectiveCombo(pass, "VERTICAL", 0) != 0;
        setLogicalReach(result,
                        vertical ? 0.0 : tap * *sx / result.targetScaleX,
                        vertical ? tap * *sy / result.targetScaleY : 0.0,
                        width, height);
        result.proofAnchors = {"common_blur maximum tap", "KERNEL combo",
                               "target scale conversion"};
        succeed(result, EffectSampleReachClass::Multirate,
                "fixed gaussian taps converted to original logical pixels");
        return result;
    }

    if (shader == "shine_downsample2") {
        if (!containsAll(fragment,
                         {"texSample2D(g_Texture0,v_TexCoord.xy)", "g_Threshold"})) {
            fail(result, EffectSampleReachReason::SourceShapeMismatch,
                 "shine_downsample2 source anchors changed");
            return result;
        }
        result.samplerGuardX = 1;
        result.samplerGuardY = 1;
        result.proofAnchors = {"point source sample", "half-resolution target"};
        succeed(result, EffectSampleReachClass::Multirate,
                "point sample into a reduced-resolution target");
        return result;
    }

    if (shader == "shine_combine") {
        if (!containsAll(fragment,
                         {"texSample2D(g_Texture0,v_TexCoord.zw)",
                          "texSample2D(g_Texture1,v_TexCoord.xy)"})) {
            fail(result, EffectSampleReachReason::SourceShapeMismatch,
                 "shine_combine source anchors changed");
            return result;
        }
        if (effectiveCombo(pass, "COPYBG", 0) != 0) {
            fail(result, EffectSampleReachReason::GlobalRead,
                 "COPYBG samples the full-frame target",
                 EffectSampleReachClass::Global);
            return result;
        }
        result.samplerGuardX = std::max<uint32_t>(result.samplerGuardX, 2);
        result.samplerGuardY = std::max<uint32_t>(result.samplerGuardY, 2);
        result.proofAnchors = {"pointwise full input", "pointwise half input",
                               "COPYBG=0"};
        succeed(result, EffectSampleReachClass::Multirate,
                "pointwise reconstruction from local full/half inputs");
        return result;
    }

    if (shader == "foliagesway") {
        if (effectiveCombo(pass, "MODE", 0) != 0) {
            fail(result, EffectSampleReachReason::UnsupportedShader,
                 "vertex-displacement foliage mode needs output-domain proof");
            return result;
        }
        if (!containsAll(fragment,
                         {"v_Params.z", "dot(sines,CAST4(amp))",
                          "texCoordOffset+v_TexCoord.xy"}) ||
            !containsAll(vertex,
                         {"g_Strength*g_Strength*0.005", "vec2(1.0/aspect,aspect)"})) {
            fail(result, EffectSampleReachReason::SourceShapeMismatch,
                 "foliagesway UV source anchors changed");
            return result;
        }
        auto strength = constantBound(pass, passIndex, context.object, "strength");
        auto ratio = constantBound(pass, passIndex, context.object, "ratio");
        result.constantBounds.push_back(strength);
        result.constantBounds.push_back(ratio);
        const auto s = maxAbs(strength);
        const auto r = minMax(ratio);
        if (!s || !r || width == 0 || height == 0 || r->first <= 0.0) {
            fail(result, EffectSampleReachReason::DynamicBoundUnknown,
                 "foliage strength/ratio domain is not finite and positive");
            return result;
        }
        const double baseAspect = static_cast<double>(width) / height;
        const auto normAt = [&](double ratioValue) {
            const double aspect = baseAspect * ratioValue;
            return std::sqrt(aspect * aspect + 1.0 / (aspect * aspect));
        };
        const double directionNorm = std::max(normAt(r->first), normAt(r->second));
        const double radius = (*s) * (*s) * 0.005 * 4.0 * directionNorm;
        setNormalizedReach(result, radius, radius, width, height);
        result.proofAnchors = {"four bounded sine terms", "g_Strength^2*0.005",
                               "rotated direction norm"};
        succeed(result, EffectSampleReachClass::PropertyBounded,
                "bounded foliage UV displacement");
        return result;
    }

    if (allPrimarySamplesPointwise(primaryCoordinates)) {
        result.proofAnchors = primaryCoordinates.empty()
                                  ? std::vector<std::string>{"no primary-chain sample"}
                                  : std::vector<std::string>{"all g_Texture0 samples use logical point coordinates"};
        succeed(result, EffectSampleReachClass::Pointwise,
                "source-byte scan proves pointwise primary-chain access");
        return result;
    }

    fail(result, EffectSampleReachReason::UnsupportedShader,
         "primary-chain sample coordinate is not classified");
    return result;
}

EffectChainSampleReach analyzeEffectChainSampleReach(
    const SceneObject& object,
    const SceneRuntime& scene,
    WallpaperEngine::Assets::AssetLocator& assets,
    uint32_t logicalWidth,
    uint32_t logicalHeight) {
    EffectChainSampleReach chain;
    chain.supported = true;
    chain.logicalWidth = logicalWidth;
    chain.logicalHeight = logicalHeight;

    std::unordered_set<std::string> producedTargets;
    producedTargets.insert("previous");
    producedTargets.insert("current");

    for (size_t passIndex = 0; passIndex < object.effectPasses.size(); ++passIndex) {
        const ScenePass& pass = object.effectPasses[passIndex];
        bool namedTargetsLocal = true;
        bool historyFeedback = false;
        auto inspectName = [&](const std::string& raw) {
            if (raw.empty() || raw == "previous" || raw == "current") return;
            if (isHistoryName(raw)) {
                historyFeedback = true;
                return;
            }
            if (isGlobalTargetName(raw)) {
                namedTargetsLocal = false;
                return;
            }
            if (!producedTargets.contains(scene.rts.resolve(raw))) {
                namedTargetsLocal = false;
            }
        };
        if (pass.source) inspectName(*pass.source);
        for (const auto& [_, name] : pass.binds) inspectName(name);

        const auto [scaleX, scaleY] = targetScaleFor(pass, scene);
        EffectSampleReachContext context{
            .logicalWidth = logicalWidth,
            .logicalHeight = logicalHeight,
            .targetScaleX = scaleX,
            .targetScaleY = scaleY,
            .namedTargetsLocal = namedTargetsLocal,
            .historyFeedback = historyFeedback,
            .object = &object,
        };
        EffectPassSampleReach reach = analyzeEffectPassSampleReach(
            pass, passIndex, loadSources(pass, assets), context);
        if (pass.target && !pass.target->empty()) {
            producedTargets.insert(scene.rts.resolve(*pass.target));
        }
        if (reach.active && pass.type != PassType::Swap) {
            chain.cumulativeLogicalReachX +=
                reach.logicalReachX + reach.samplerGuardX;
            chain.cumulativeLogicalReachY +=
                reach.logicalReachY + reach.samplerGuardY;
        }
        if (!reach.supported && chain.supported) {
            chain.supported = false;
            chain.reason = reach.reason;
            chain.detail = "pass " + std::to_string(passIndex) + ": " + reach.detail;
        }
        chain.passes.push_back(std::move(reach));
    }

    if (!std::isfinite(chain.cumulativeLogicalReachX) ||
        !std::isfinite(chain.cumulativeLogicalReachY) ||
        chain.cumulativeLogicalReachX > std::numeric_limits<uint32_t>::max() ||
        chain.cumulativeLogicalReachY > std::numeric_limits<uint32_t>::max()) {
        chain.supported = false;
        chain.reason = EffectSampleReachReason::NonFiniteBound;
        chain.detail = "cumulative reach overflow";
        chain.cumulativeGuardX = 0;
        chain.cumulativeGuardY = 0;
    } else {
        chain.cumulativeGuardX = static_cast<uint32_t>(
            std::ceil(chain.cumulativeLogicalReachX - kEpsilon));
        chain.cumulativeGuardY = static_cast<uint32_t>(
            std::ceil(chain.cumulativeLogicalReachY - kEpsilon));
    }
    if (chain.supported) {
        chain.reason = EffectSampleReachReason::None;
        chain.detail = "all active pass reaches are proven";
    }
    return chain;
}

}  // namespace SceneRuntime
