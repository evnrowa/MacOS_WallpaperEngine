#include "EffectOptimizedSceneLoader.h"

#import <Foundation/Foundation.h>

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/sysctl.h>

#include <nlohmann/json.hpp>

#include "EffectOptimizationMetalPreflight.h"
#include "EffectOptimizationSceneBoundary.h"
#include "SceneRuntime/SceneLoader.h"
#include "WallpaperEngine/Assets/AssetLocator.h"

namespace SceneRuntime::EffectOptimization {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;

[[nodiscard]] std::optional<std::string> environment(std::string_view name) {
    const std::string key(name);
    const char* value = std::getenv(key.c_str());
    if (value == nullptr || value[0] == '\0') return std::nullopt;
    return std::string(value);
}

[[nodiscard]] ActivationPreference activationPreference(
    const std::optional<std::string>& value) {
    if (!value.has_value()) return ActivationPreference::Inherit;
    if (*value == "0" || *value == "off" || *value == "disable" ||
        *value == "disabled") {
        return ActivationPreference::Disable;
    }
    if (*value == "1" || *value == "on" || *value == "enable" ||
        *value == "enabled") {
        return ActivationPreference::Enable;
    }
    return ActivationPreference::Inherit;
}

[[nodiscard]] EffectOptimizationLoadFailureStage failureStageFromEnvironment() {
    const auto value = environment("SCENE_EFFECT_OPTIMIZER_FAIL_STAGE");
    if (!value.has_value()) return EffectOptimizationLoadFailureStage::None;
    if (*value == "registry") return EffectOptimizationLoadFailureStage::Registry;
    if (*value == "runtime_key") return EffectOptimizationLoadFailureStage::RuntimeKey;
    if (*value == "publish") return EffectOptimizationLoadFailureStage::Publish;
    if (*value == "candidate_load") return EffectOptimizationLoadFailureStage::CandidateLoad;
    if (*value == "apply") return EffectOptimizationLoadFailureStage::Apply;
    if (*value == "shader") return EffectOptimizationLoadFailureStage::ShaderCompile;
    if (*value == "pipeline") return EffectOptimizationLoadFailureStage::PipelineCreation;
    if (*value == "resource") return EffectOptimizationLoadFailureStage::ResourceAllocation;
    if (*value == "scene_changed") return EffectOptimizationLoadFailureStage::SceneChanged;
    return EffectOptimizationLoadFailureStage::None;
}

[[nodiscard]] fs::path bundleOptimizerRoot() {
    NSURL* resourceURL = NSBundle.mainBundle.resourceURL;
    if (resourceURL == nil) return {};
    const fs::path root([[resourceURL path] fileSystemRepresentation]);
    const fs::path candidate = root / "EffectOptimizer";
    std::error_code error;
    if (fs::is_directory(candidate, error) && !error) return candidate;
    return {};
}

[[nodiscard]] fs::path configuredRepositoryRoot() {
    if (const auto explicitRoot =
            environment("SCENE_EFFECT_OPTIMIZER_REPOSITORY_ROOT")) {
        return fs::path(*explicitRoot);
    }
    if (const fs::path bundled = bundleOptimizerRoot(); !bundled.empty()) {
        return bundled;
    }
#ifdef SCENE_EFFECT_OPTIMIZER_SOURCE_ROOT
    return fs::path(SCENE_EFFECT_OPTIMIZER_SOURCE_ROOT);
#else
    return {};
#endif
}

[[nodiscard]] EffectOptimizerConfiguration optimizerConfiguration() {
    EffectOptimizerConfiguration result;
    result.registryValidation.repositoryRoot = configuredRepositoryRoot();
    result.registryValidation.validateReferencedFiles = true;
    if (const auto explicitRegistry =
            environment("SCENE_EFFECT_OPTIMIZER_REGISTRY")) {
        result.registryPath = fs::path(*explicitRegistry);
        if (result.registryValidation.repositoryRoot.empty()) {
            const fs::path parent = result.registryPath.parent_path();
            result.registryValidation.repositoryRoot =
                parent.filename() == "config" ? parent.parent_path() : parent;
        }
    } else if (!result.registryValidation.repositoryRoot.empty()) {
        result.registryPath = result.registryValidation.repositoryRoot /
            "config/effect_optimizer_candidates.v1.json";
    }

    fs::path cacheRoot;
    if (const auto explicitCache =
            environment("SCENE_EFFECT_OPTIMIZER_CACHE_DIR")) {
        cacheRoot = fs::path(*explicitCache);
    } else {
        NSArray<NSString*>* paths = NSSearchPathForDirectoriesInDomains(
            NSCachesDirectory, NSUserDomainMask, YES);
        if (paths.count > 0) {
            cacheRoot = fs::path([paths.firstObject fileSystemRepresentation]) /
                "io.scene-macos.app/effect-optimizer";
        } else {
            cacheRoot = fs::temp_directory_path() /
                "io.scene-macos.app/effect-optimizer";
        }
    }
    result.cache.root = cacheRoot / "derived";
    result.cache.cacheNamespace = "effect-optimizer-candidates-v1";
    result.diagnosticsPath = cacheRoot / "diagnostics/events.json";
    return result;
}

[[nodiscard]] std::string osBuildVersion() {
    size_t size = 0;
    if (::sysctlbyname("kern.osversion", nullptr, &size, nullptr, 0) != 0 ||
        size == 0 || size > 1024) {
        return "unknown";
    }
    std::string value(size, '\0');
    if (::sysctlbyname("kern.osversion", value.data(), &size, nullptr, 0) != 0) {
        return "unknown";
    }
    while (!value.empty() && value.back() == '\0') value.pop_back();
    return value.empty() ? "unknown" : value;
}

[[nodiscard]] std::string osCompilerClass() {
    const NSOperatingSystemVersion version =
        NSProcessInfo.processInfo.operatingSystemVersion;
    return "macOS-" + std::to_string(version.majorVersion) + "." +
        std::to_string(version.minorVersion) + "-build-" + osBuildVersion();
}

[[nodiscard]] NSInteger highestSupportedFamilyRaw(
    id<MTLDevice> device,
    NSInteger first,
    NSInteger last) {
    if (device == nil) return 0;
    for (NSInteger raw = last; raw >= first; --raw) {
        if ([device supportsFamily:static_cast<MTLGPUFamily>(raw)]) return raw;
    }
    return 0;
}

[[nodiscard]] std::string gpuCapabilityClass(id<MTLDevice> device) {
    if (device == nil) return "unknown";

    // Never key promotion from the user-facing device name alone. Metal's
    // capability families are stable API identities and distinguish the
    // compiler/resource contracts that matter to a derived shader variant.
    const NSInteger appleRaw = highestSupportedFamilyRaw(device, 1001, 1010);
    const NSInteger macRaw = highestSupportedFamilyRaw(device, 2001, 2002);
    const NSInteger commonRaw = highestSupportedFamilyRaw(device, 3001, 3003);
    const NSInteger metalRaw = highestSupportedFamilyRaw(device, 5001, 5002);
    const NSInteger apple = appleRaw == 0 ? 0 : appleRaw - 1000;
    const NSInteger mac = macRaw == 0 ? 0 : macRaw - 2000;
    const NSInteger common = commonRaw == 0 ? 0 : commonRaw - 3000;
    const NSInteger metal = metalRaw == 0 ? 0 : metalRaw - 4998;
    return "apple" + std::to_string(apple) +
        "-mac" + std::to_string(mac) +
        "-common" + std::to_string(common) +
        "-metal" + std::to_string(metal) +
        "-rw" + std::to_string(
            static_cast<NSInteger>(device.readWriteTextureSupport)) +
        "-ab" + std::to_string(
            static_cast<NSInteger>(device.argumentBuffersSupport));
}

[[nodiscard]] std::string configuredGpuCapabilityClass(id<MTLDevice> device) {
    if (const auto override = environment("SCENE_EFFECT_OPTIMIZER_GPU_FAMILY")) {
        return *override;
    }
    return gpuCapabilityClass(device);
}

[[nodiscard]] ActivationPreference productPreference() {
    if (const auto override =
            environment("SCENE_EFFECT_OPTIMIZER_PRODUCT_SETTING")) {
        return activationPreference(override);
    }
    NSString* value = [NSUserDefaults.standardUserDefaults
        stringForKey:@"scene_macos.effectOptimizerMode"];
    if (value == nil) return ActivationPreference::Inherit;
    return activationPreference(std::string([value UTF8String]));
}

[[nodiscard]] bool documentStillCurrent(
    const std::string& projectPath,
    WallpaperEngine::Assets::AssetLocator& assets,
    const EffectOptimizationSceneScan& scan) {
    try {
        const std::string project = assets.readString(projectPath);
        if (sha256Bytes(project) != scan.projectSha256) return false;
        const Json parsed = Json::parse(project);
        if (parsed.contains("objects") && parsed["objects"].is_array()) {
            return scan.sceneSha256 == scan.projectSha256;
        }
        const std::string scenePath = parsed.at("file").get<std::string>();
        if (!isSafeRelativeAssetPath(scenePath)) return false;
        return sha256Bytes(assets.readString(scenePath)) == scan.sceneSha256;
    } catch (...) {
        return false;
    }
}

[[nodiscard]] bool callbackStillCurrent(
    const EffectOptimizedSceneLoadOptions& options) {
    return !options.sceneStillCurrent || options.sceneStillCurrent();
}

void recordEarlyPlan(
    const EffectOptimizerConfiguration& configuration,
    const EffectOptimizationPlan& plan,
    std::string_view phase) {
    EffectOptimizationDiagnostics(configuration.diagnosticsPath).record(plan, phase);
}

}  // namespace

std::string effectOptimizerGpuCapabilityClass(id<MTLDevice> device) {
    return gpuCapabilityClass(device);
}

EffectOptimizedSceneLoadOptions defaultEffectOptimizedSceneLoadOptions(
    id<MTLDevice> device) {
    EffectOptimizedSceneLoadOptions result;
    result.optimizer = optimizerConfiguration();
    result.runtime.inputFormat = "BGRA8Unorm-current";
    result.runtime.outputFormat = "BGRA8Unorm";
    result.runtime.gpuFamily = configuredGpuCapabilityClass(device);
    result.runtime.osCompilerClass = osCompilerClass();
    if (const auto physical =
            environment("SCENE_EFFECT_OPTIMIZER_PHYSICAL_EXTENT_BUCKET")) {
        result.runtime.physicalExtentBucket = *physical;
    }
    result.activation.environment = activationPreference(
        environment("SCENE_EFFECT_OPTIMIZER"));
    result.activation.productSetting = productPreference();
    result.activation.candidateEnvironmentValue =
        environment("SCENE_EFFECT_EXPERIMENT_COMBO");
    result.failureStage = failureStageFromEnvironment();
    if (const auto failure = environment("SCENE_EFFECT_OPTIMIZER_FAIL_PREPARE")) {
        if (*failure == "lowering") result.optimizerFailure.forceLoweringFailure = true;
        if (*failure == "cache_permission") {
            result.optimizerFailure.cache.denyWrites = true;
        }
        if (*failure == "cache_partial_write") {
            result.optimizerFailure.cache.failAfterBytes = 1;
        }
    }
    result.sceneStillCurrent = [] { return true; };
    return result;
}

SceneRuntime loadSceneWithEffectOptimization(
    const std::string& projectJsonPath,
    WallpaperEngine::Assets::AssetLocator& assets,
    id<MTLDevice> device,
    EffectOptimizedSceneLoadOptions options) {
    // Reusing an AssetLocator for hot reload must never inherit a prior
    // candidate overlay. The immutable source mounts become authoritative
    // before baseline parsing starts.
    rollbackPreparedEffectAssets(assets);
    SceneRuntime baseline = loadScene(projectJsonPath, assets);

    auto returnBaseline = [&](FallbackReason reason,
                              std::string detail,
                              std::string_view phase) -> SceneRuntime {
        rollbackPreparedEffectAssets(assets);
        auto plan = makeCommittedBaselineEffectOptimizationPlan(
            reason, std::move(detail));
        recordEarlyPlan(options.optimizer, *plan, phase);
        baseline.effectOptimizationPlan = std::move(plan);
        return std::move(baseline);
    };

    if (options.failureStage == EffectOptimizationLoadFailureStage::Registry) {
        options.optimizer.registryPath += ".injected-missing";
    }
    const EffectOptimizationSceneScan scan =
        scanFrameUniformLiftScene(projectJsonPath, assets);
    if (!scan) return returnBaseline(scan.reason, scan.detail, "scan");

    options.runtime.logicalExtentBucket = scan.logicalExtentBucket;
    if (options.runtime.physicalExtentBucket.empty()) {
        options.runtime.physicalExtentBucket =
            scan.logicalExtentBucket + "@load";
    }
    if (options.failureStage == EffectOptimizationLoadFailureStage::RuntimeKey) {
        options.runtime.gpuFamily += "-injected-mismatch";
    }
    EffectOptimizerRequest request{
        .lowering = *scan.loweringRequest,
        .runtime = options.runtime,
        .activation = options.activation,
    };
    EffectOptimizer optimizer(options.optimizer);
    const PreparedEffectOptimization prepared =
        optimizer.prepare(request, options.optimizerFailure);
    if (!prepared.selected()) {
        baseline.effectOptimizationPlan = optimizer.finalize(prepared, {});
        return baseline;
    }

    const bool prePublishCurrent =
        options.failureStage != EffectOptimizationLoadFailureStage::SceneChanged &&
        callbackStillCurrent(options) &&
        documentStillCurrent(projectJsonPath, assets, scan);
    if (!prePublishCurrent) {
        EffectOptimizationValidationResult validation;
        validation.sceneStillCurrent = false;
        validation.detail = "scene was unloaded or changed before candidate publication";
        baseline.effectOptimizationPlan = optimizer.finalize(prepared, validation);
        return baseline;
    }

    std::string publicationError;
    if (options.failureStage == EffectOptimizationLoadFailureStage::Publish ||
        !publishPreparedEffectAssets(prepared, assets, &publicationError)) {
        return returnBaseline(
            FallbackReason::ValidationFailure,
            publicationError.empty() ? "injected candidate publication failure" :
                                       publicationError,
            "publish");
    }

    SceneRuntime candidate;
    try {
        if (options.failureStage ==
            EffectOptimizationLoadFailureStage::CandidateLoad) {
            throw std::runtime_error("injected candidate load failure");
        }
        candidate = loadScene(projectJsonPath, assets);
    } catch (const std::exception& error) {
        return returnBaseline(
            FallbackReason::ValidationFailure,
            std::string("isolated candidate load failed: ") + error.what(),
            "candidate_load");
    }

    std::string applyError;
    if (options.failureStage == EffectOptimizationLoadFailureStage::Apply ||
        !applyPreparedEffectPlan(prepared, candidate, &applyError)) {
        return returnBaseline(
            FallbackReason::ValidationFailure,
            applyError.empty() ? "injected candidate pass-plan failure" : applyError,
            "apply");
    }

    EffectOptimizationMetalPreflightInjection preflightInjection;
    preflightInjection.shaderCompileFailure =
        options.failureStage == EffectOptimizationLoadFailureStage::ShaderCompile;
    preflightInjection.pipelineCreationFailure =
        options.failureStage == EffectOptimizationLoadFailureStage::PipelineCreation;
    preflightInjection.resourceAllocationFailure =
        options.failureStage == EffectOptimizationLoadFailureStage::ResourceAllocation;
    const auto preflight = preflightFrameUniformLiftCandidate(
        candidate, assets, device, preflightInjection);

    EffectOptimizationValidationResult validation;
    validation.shaderCompileSucceeded = preflight.shaderCompileSucceeded;
    validation.pipelineCreationSucceeded = preflight.pipelineCreationSucceeded;
    validation.resourceAllocationSucceeded = preflight.resourceAllocationSucceeded;
    validation.sceneStillCurrent = callbackStillCurrent(options) &&
        documentStillCurrent(projectJsonPath, assets, scan);
    validation.detail = preflight.detail;
    if (!validation.sceneStillCurrent) {
        validation.detail = "scene was unloaded or changed during candidate preflight";
    }
    const auto finalPlan = optimizer.finalize(prepared, validation);
    if (!finalPlan->selected()) {
        rollbackPreparedEffectAssets(assets);
        baseline.effectOptimizationPlan = finalPlan;
        return baseline;
    }

    candidate.effectOptimizationPlan = finalPlan;
    return candidate;
}

SceneRuntime loadSceneWithEffectOptimization(
    const std::string& projectJsonPath,
    WallpaperEngine::Assets::AssetLocator& assets,
    id<MTLDevice> device) {
    return loadSceneWithEffectOptimization(
        projectJsonPath,
        assets,
        device,
        defaultEffectOptimizedSceneLoadOptions(device));
}

}  // namespace SceneRuntime::EffectOptimization
