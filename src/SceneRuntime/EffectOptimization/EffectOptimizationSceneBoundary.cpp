#include "EffectOptimizationSceneBoundary.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <utility>

#include <nlohmann/json.hpp>

#include "SceneRuntime/SceneRuntime.h"
#include "WallpaperEngine/Assets/AssetLocator.h"

namespace SceneRuntime::EffectOptimization {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kEffectPath = "effects/333/effect.json";
constexpr std::string_view kMaterialPath = "materials/effects/333.json";
constexpr std::string_view kShaderPath = "shaders/effects/333.frag";
constexpr std::string_view kVertexPath = "shaders/effects/333.vert";
constexpr std::string_view kComboPropertyClass =
    "WE_FRAME_UNIFORM_LIFT_GPU=1;activeBlobCount=33;fusion=[0,2]";

[[nodiscard]] std::optional<double> numericValue(const Json& value) {
    if (value.is_number()) return value.get<double>();
    if (value.is_string()) {
        try {
            size_t consumed = 0;
            const double parsed = std::stod(value.get<std::string>(), &consumed);
            if (consumed == value.get_ref<const std::string&>().size() &&
                std::isfinite(parsed)) {
                return parsed;
            }
        } catch (...) {
        }
    }
    if (value.is_object()) {
        const auto found = value.find("value");
        if (found != value.end()) return numericValue(*found);
    }
    return std::nullopt;
}

void collectStrings(const Json& value, std::set<std::string>* output) {
    if (value.is_string()) {
        output->insert(value.get<std::string>());
        return;
    }
    if (value.is_array()) {
        for (const auto& child : value) collectStrings(child, output);
        return;
    }
    if (value.is_object()) {
        for (const auto& [key, child] : value.items()) {
            (void)key;
            collectStrings(child, output);
        }
    }
}

void collectEffectEntries(
    const Json& value,
    std::vector<const Json*>* matches) {
    if (value.is_object()) {
        const auto file = value.find("file");
        if (file != value.end() && file->is_string() &&
            file->get<std::string>() == kEffectPath) {
            matches->push_back(&value);
        }
        for (const auto& [key, child] : value.items()) {
            (void)key;
            collectEffectEntries(child, matches);
        }
    } else if (value.is_array()) {
        for (const auto& child : value) collectEffectEntries(child, matches);
    }
}

[[nodiscard]] std::optional<uint32_t> activeSphereCount(
    const Json& project,
    const Json& effectEntry) {
    try {
        const auto passes = effectEntry.find("passes");
        if (passes != effectEntry.end() && passes->is_array()) {
            for (const auto& pass : *passes) {
                if (!pass.is_object()) continue;
                const auto constants = pass.find("constantshadervalues");
                if (constants == pass.end() || !constants->is_object()) continue;
                const auto count = constants->find("球体数量");
                if (count == constants->end()) continue;
                const auto number = numericValue(*count);
                if (number.has_value() && *number >= 0.0 &&
                    *number <= static_cast<double>(
                        std::numeric_limits<uint32_t>::max())) {
                    return static_cast<uint32_t>(std::llround(*number));
                }
            }
        }
        const auto general = project.find("general");
        if (general != project.end() && general->is_object()) {
            const auto properties = general->find("properties");
            if (properties != general->end() && properties->is_object()) {
                const auto property = properties->find("newproperty11");
                if (property != properties->end()) {
                    const auto number = numericValue(*property);
                    if (number.has_value() && *number >= 0.0 &&
                        *number <= static_cast<double>(
                            std::numeric_limits<uint32_t>::max())) {
                        return static_cast<uint32_t>(std::llround(*number));
                    }
                }
            }
        }
    } catch (...) {
    }
    return std::nullopt;
}

[[nodiscard]] std::string extentBucket(const Json& scene) {
    try {
        const auto& projection = scene.at("general").at("orthogonalprojection");
        const auto width = numericValue(projection.at("width"));
        const auto height = numericValue(projection.at("height"));
        if (width.has_value() && height.has_value() && *width > 0.0 &&
            *height > 0.0) {
            return std::to_string(static_cast<uint32_t>(std::llround(*width))) +
                "x" +
                std::to_string(static_cast<uint32_t>(std::llround(*height)));
        }
    } catch (...) {
    }
    return {};
}

void collectOccupiedSlots(
    const Json& material,
    const Json& effectEntry,
    std::set<uint32_t>* slots) {
    try {
        const auto& passes = material.at("passes");
        for (const auto& pass : passes) {
            if (!pass.is_object()) continue;
            const auto textures = pass.find("textures");
            if (textures != pass.end() && textures->is_array()) {
                for (size_t index = 0; index < textures->size(); ++index) {
                    slots->insert(static_cast<uint32_t>(index));
                }
            }
        }
    } catch (...) {
    }
    try {
        const auto& passes = effectEntry.at("passes");
        for (const auto& pass : passes) {
            if (!pass.is_object()) continue;
            const auto textures = pass.find("textures");
            if (textures != pass.end() && textures->is_array()) {
                for (size_t index = 0; index < textures->size(); ++index) {
                    slots->insert(static_cast<uint32_t>(index));
                }
            }
        }
    } catch (...) {
    }
}

}  // namespace

EffectOptimizationSceneScan scanFrameUniformLiftScene(
    std::string_view projectLogicalPath,
    WallpaperEngine::Assets::AssetLocator& assets) {
    EffectOptimizationSceneScan result;
    try {
        if (!isSafeRelativeAssetPath(projectLogicalPath)) {
            result.reason = FallbackReason::RequestInvalid;
            result.detail = "project path is not a safe relative asset path";
            return result;
        }
        const std::string projectBytes = assets.readString(
            std::filesystem::path(std::string(projectLogicalPath)));
        const Json project = Json::parse(projectBytes);
        Json scene;
        std::string sceneBytes;
        if (project.contains("objects") && project["objects"].is_array()) {
            scene = project;
            sceneBytes = projectBytes;
        } else {
            const std::string scenePath = project.at("file").get<std::string>();
            if (!isSafeRelativeAssetPath(scenePath)) {
                result.reason = FallbackReason::RequestInvalid;
                result.detail = "scene path is not a safe relative asset path";
                return result;
            }
            sceneBytes = assets.readString(scenePath);
            scene = Json::parse(sceneBytes);
        }
        result.projectSha256 = sha256Bytes(projectBytes);
        result.sceneSha256 = sha256Bytes(sceneBytes);
        result.logicalExtentBucket = extentBucket(scene);

        std::vector<const Json*> matches;
        collectEffectEntries(scene, &matches);
        if (matches.size() != 1) {
            result.reason = FallbackReason::LoweringPreconditionFailed;
            result.detail = "exact EC1 scene must reference effects/333 exactly once";
            return result;
        }
        const auto spheres = activeSphereCount(project, *matches.front());
        if (!spheres.has_value()) {
            result.reason = FallbackReason::LoweringPreconditionFailed;
            result.detail = "active sphere count could not be resolved";
            return result;
        }

        const std::string effectBytes = assets.readString(std::string(kEffectPath));
        const std::string materialBytes = assets.readString(std::string(kMaterialPath));
        const Json effect = Json::parse(effectBytes);
        const Json material = Json::parse(materialBytes);
        const std::string shaderBytes = assets.readString(std::string(kShaderPath));
        const std::string commonBytes = assets.includeShader("common.h");
        const auto sourceIdentity = buildEffectSourceIdentity(
            shaderBytes,
            {{.logicalPath = std::string(kFrameUniformLiftCommonIncludePath),
              .bytes = commonBytes}});
        if (!sourceIdentity) {
            result.reason = FallbackReason::IncludeClosureMismatch;
            result.detail = sourceIdentity.error;
            return result;
        }

        std::vector<std::string> existingAssets = {
            std::string(kEffectPath), std::string(kMaterialPath),
            std::string(kShaderPath), std::string(kVertexPath),
        };
        for (const std::string_view derived : {
                 "materials/effects/333_blob_state.json",
                 "shaders/effects/333_blob_state.vert",
                 "shaders/effects/333_blob_state.frag",
                 "effect-optimizer/frame-uniform-lift.json"}) {
            if (assets.readFileView(std::filesystem::path(derived)).has_value()) {
                existingAssets.emplace_back(derived);
            }
        }

        std::set<std::string> strings;
        collectStrings(scene, &strings);
        collectStrings(effect, &strings);
        std::vector<std::string> renderTargets;
        for (const auto& value : strings) {
            if (value.rfind("_rt_", 0) == 0) renderTargets.push_back(value);
        }
        std::sort(renderTargets.begin(), renderTargets.end());
        renderTargets.erase(
            std::unique(renderTargets.begin(), renderTargets.end()),
            renderTargets.end());

        std::set<uint32_t> occupied;
        collectOccupiedSlots(material, *matches.front(), &occupied);
        if (occupied.empty()) occupied.insert(0);

        FrameUniformLiftRequest request;
        request.candidateId = std::string(kFrameUniformLiftCandidateId);
        request.recipeVersion = std::string(kFrameUniformLiftRecipeVersion);
        request.comboPropertyClass = std::string(kComboPropertyClass);
        request.effectLogicalPath = std::string(kEffectPath);
        request.effectBytes = effectBytes;
        request.shaderLogicalPath = std::string(kShaderPath);
        request.shaderBytes = shaderBytes;
        request.sourceIdentity = *sourceIdentity.identity;
        request.activeSphereCount = *spheres;
        request.existingAssetPaths = std::move(existingAssets);
        request.existingRenderTargetNames = std::move(renderTargets);
        request.occupiedTextureSlots.assign(occupied.begin(), occupied.end());
        result.loweringRequest = std::move(request);
        result.reason = FallbackReason::None;
        result.detail.clear();
        return result;
    } catch (const std::exception& error) {
        result.reason = FallbackReason::LoweringPreconditionFailed;
        result.detail = error.what();
        return result;
    }
}

bool publishPreparedEffectAssets(
    const PreparedEffectOptimization& prepared,
    WallpaperEngine::Assets::AssetLocator& assets,
    std::string* error) {
    if (!prepared.selected()) {
        if (error != nullptr) *error = "prepared plan is baseline";
        return false;
    }
    try {
        std::vector<std::pair<std::filesystem::path, std::string>> files;
        files.reserve(prepared.plan.payloads.size());
        for (const auto& payload : prepared.plan.payloads) {
            if (!isSafeRelativeAssetPath(payload.logicalPath) ||
                sha256Bytes(payload.bytes) != payload.sha256) {
                if (error != nullptr) *error = "prepared payload validation failed";
                return false;
            }
            files.emplace_back(payload.logicalPath, payload.bytes);
        }
        assets.replaceDerivedTextAssets(files);
        return assets.derivedAssetCount() == files.size();
    } catch (const std::exception& exception) {
        if (error != nullptr) *error = exception.what();
        return false;
    }
}

void rollbackPreparedEffectAssets(
    WallpaperEngine::Assets::AssetLocator& assets) noexcept {
    assets.clearDerivedAssets();
}

bool applyPreparedEffectPlan(
    const PreparedEffectOptimization& prepared,
    SceneRuntime& scene,
    std::string* error) {
    if (!prepared.selected()) {
        if (error != nullptr) *error = "prepared plan is baseline";
        return false;
    }
    ScenePass* helper = nullptr;
    ScenePass* mainPass = nullptr;
    size_t helperIndex = 0;
    size_t mainIndex = 0;
    SceneObject* owner = nullptr;
    for (auto& object : scene.objects) {
        for (size_t index = 0; index < object.effectPasses.size(); ++index) {
            auto& pass = object.effectPasses[index];
            if (pass.shaderName == "effects/333_blob_state") {
                if (helper != nullptr) {
                    if (error != nullptr) *error = "multiple helper passes found";
                    return false;
                }
                helper = &pass;
                helperIndex = index;
                owner = &object;
            } else if (pass.shaderName == "effects/333") {
                if (mainPass != nullptr) {
                    if (error != nullptr) *error = "multiple EC1 main passes found";
                    return false;
                }
                mainPass = &pass;
                mainIndex = index;
                if (owner != nullptr && owner != &object) {
                    if (error != nullptr) *error = "helper and main pass owners differ";
                    return false;
                }
                owner = &object;
            }
        }
    }
    if (helper == nullptr || mainPass == nullptr || owner == nullptr ||
        mainIndex != helperIndex + 1 || !helper->auxiliary ||
        !helper->target.has_value() ||
        *helper->target != kFrameUniformLiftStateTarget ||
        !helper->constantSourceEffectPass.has_value() ||
        *helper->constantSourceEffectPass != mainIndex ||
        mainPass->binds.find(static_cast<int>(kFrameUniformLiftTextureSlot)) ==
            mainPass->binds.end() ||
        mainPass->binds.at(static_cast<int>(kFrameUniformLiftTextureSlot)) !=
            kFrameUniformLiftStateTarget) {
        if (error != nullptr) *error = "candidate pass plan shape mismatch";
        return false;
    }
    mainPass->combos["WE_FRAME_UNIFORM_LIFT_GPU"] = 1;
    return true;
}

}  // namespace SceneRuntime::EffectOptimization
