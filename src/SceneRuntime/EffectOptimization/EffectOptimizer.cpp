#include "EffectOptimizer.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <system_error>

#include <nlohmann/json.hpp>

namespace SceneRuntime::EffectOptimization {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kComboPropertyClass =
    "WE_FRAME_UNIFORM_LIFT_GPU=1;activeBlobCount=33;fusion=[0,2]";

[[nodiscard]] bool explicitlyDisabled(
    const EffectOptimizerActivationInputs& activation) noexcept {
    return activation.environment == ActivationPreference::Disable ||
           activation.productSetting == ActivationPreference::Disable;
}

[[nodiscard]] bool explicitlyEnabled(
    const EffectOptimizerActivationInputs& activation,
    const EffectCandidate& candidate) noexcept {
    if (explicitlyDisabled(activation)) return false;
    if (activation.environment == ActivationPreference::Enable ||
        activation.productSetting == ActivationPreference::Enable) {
        return true;
    }
    return activation.candidateEnvironmentValue.has_value() &&
           *activation.candidateEnvironmentValue == candidate.value.activation.value;
}

[[nodiscard]] std::optional<EffectCandidate> exactCandidate(
    const EffectCandidateRegistry& registry,
    const EffectCandidateKey& key) {
    const auto found = std::find_if(
        registry.candidates.begin(), registry.candidates.end(),
        [&](const EffectCandidate& candidate) { return candidate.key == key; });
    if (found == registry.candidates.end()) return std::nullopt;
    return *found;
}

[[nodiscard]] std::vector<std::string> expectedPayloadPaths() {
    return {
        "effect-optimizer/frame-uniform-lift.json",
        "effects/333/effect.json",
        "materials/effects/333_blob_state.json",
        "shaders/effects/333.frag",
        "shaders/effects/333_blob_state.frag",
        "shaders/effects/333_blob_state.vert",
    };
}

[[nodiscard]] bool validateCachedVariant(
    const DerivedEffectVariant& variant,
    std::string* detail) {
    std::vector<std::string> paths;
    paths.reserve(variant.files.size());
    for (const auto& file : variant.files) paths.push_back(file.logicalPath);
    if (paths != expectedPayloadPaths()) {
        if (detail != nullptr) *detail = "derived payload path set mismatch";
        return false;
    }
    const auto metadata = std::find_if(
        variant.files.begin(), variant.files.end(), [](const auto& file) {
            return file.logicalPath == "effect-optimizer/frame-uniform-lift.json";
        });
    if (metadata == variant.files.end()) {
        if (detail != nullptr) *detail = "lowering metadata missing";
        return false;
    }
    try {
        const Json manifest = Json::parse(metadata->bytes);
        if (manifest.value("schema", "") !=
                "scene_macos.frame-uniform-lift-lowering.v1" ||
            manifest.value("candidateId", "") != kFrameUniformLiftCandidateId ||
            manifest.value("recipeVersion", "") != kFrameUniformLiftRecipeVersion ||
            manifest.value("loweringAbi", "") != kFrameUniformLiftLoweringAbi ||
            manifest.at("input").at("sourceClosure").value("closureHash", "") !=
                kFrameUniformLiftSourceClosureHash ||
            manifest.at("resourceContract").value("stateTarget", "") !=
                kFrameUniformLiftStateTarget ||
            manifest.at("resourceContract").value("format", "") !=
                kFrameUniformLiftStateFormat ||
            manifest.at("resourceContract").value("textureSlot", 99U) !=
                kFrameUniformLiftTextureSlot) {
            if (detail != nullptr) *detail = "lowering metadata contract mismatch";
            return false;
        }
        const Json passPlan = Json::parse(variant.passPlanJson);
        if (passPlan.value("schema", "") !=
                "scene_macos.effect-optimization-pass-plan.v1" ||
            passPlan.value("candidateId", "") != kFrameUniformLiftCandidateId) {
            if (detail != nullptr) *detail = "pass plan contract mismatch";
            return false;
        }
    } catch (const std::exception& error) {
        if (detail != nullptr) *detail = std::string("derived JSON invalid: ") + error.what();
        return false;
    }
    return true;
}

[[nodiscard]] std::string planDigest(const EffectOptimizationPlan& plan) {
    Json payloads = Json::array();
    for (const auto& payload : plan.payloads) {
        payloads.push_back({
            {"path", payload.logicalPath},
            {"sha256", payload.sha256},
        });
    }
    const Json identity = {
        {"schema", kEffectOptimizationPlanSchema},
        {"variant", toString(plan.variant)},
        {"candidateId", plan.candidateId},
        {"registrySha256", plan.registrySha256},
        {"sourceClosureHash", plan.sourceClosureHash},
        {"derivedCacheKey", plan.derivedCacheKey},
        {"passPlanSha256", sha256Bytes(plan.passPlanJson)},
        {"payloads", std::move(payloads)},
        {"rollbackId", plan.rollbackId},
    };
    return sha256Bytes(identity.dump());
}

[[nodiscard]] std::string utcTimestamp() {
    const auto now = std::chrono::system_clock::now();
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(
        now.time_since_epoch()).count();
    return std::to_string(seconds);
}

}  // namespace

std::string_view toString(ActivationPreference value) noexcept {
    switch (value) {
        case ActivationPreference::Enable: return "enable";
        case ActivationPreference::Disable: return "disable";
        case ActivationPreference::Inherit: return "inherit";
    }
    return "inherit";
}

EffectOptimizationDiagnostics::EffectOptimizationDiagnostics(
    std::filesystem::path path)
    : path_(std::move(path)) {}

void EffectOptimizationDiagnostics::record(
    const EffectOptimizationPlan& plan,
    std::string_view phase) noexcept {
    if (path_.empty()) return;
    try {
        static std::mutex diagnosticsMutex;
        std::lock_guard lock(diagnosticsMutex);
        Json root = {
            {"schema", kEffectOptimizationDiagnosticsSchema},
            {"events", Json::array()},
        };
        {
            std::ifstream input(path_, std::ios::binary);
            if (input) {
                std::ostringstream bytes;
                bytes << input.rdbuf();
                try {
                    Json existing = Json::parse(bytes.str());
                    if (existing.value("schema", "") ==
                            kEffectOptimizationDiagnosticsSchema &&
                        existing.contains("events") &&
                        existing["events"].is_array()) {
                        root = std::move(existing);
                    }
                } catch (...) {
                    // Corrupt diagnostics are non-authoritative; replace them.
                }
            }
        }
        const std::string dedupeKey = sha256Bytes(
            plan.planIdentity + "\n" + std::string(toString(plan.reason)) +
            "\n" + std::string(phase));
        bool updated = false;
        for (auto& event : root["events"]) {
            if (event.value("dedupeKey", "") == dedupeKey) {
                event["occurrences"] = event.value("occurrences", 1U) + 1U;
                event["lastSeenEpochSeconds"] = utcTimestamp();
                updated = true;
                break;
            }
        }
        if (!updated) {
            root["events"].push_back({
                {"dedupeKey", dedupeKey},
                {"phase", phase},
                {"variant", toString(plan.variant)},
                {"reason", toString(plan.reason)},
                {"candidateId", plan.candidateId},
                {"registrySha256", plan.registrySha256},
                {"sourceClosureHash", plan.sourceClosureHash},
                {"derivedCacheKey", plan.derivedCacheKey},
                {"planIdentity", plan.planIdentity},
                {"rollbackId", plan.rollbackId},
                {"cacheResolution", plan.cacheResolution},
                {"occurrences", 1},
                {"firstSeenEpochSeconds", utcTimestamp()},
                {"lastSeenEpochSeconds", utcTimestamp()},
            });
        }
        std::error_code error;
        std::filesystem::create_directories(path_.parent_path(), error);
        if (error) return;
        const auto temporary = path_.parent_path() /
            (path_.filename().string() + ".tmp");
        {
            std::ofstream output(
                temporary, std::ios::binary | std::ios::trunc);
            if (!output) return;
            const std::string bytes = root.dump(2) + "\n";
            output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            output.flush();
            if (!output) return;
        }
        std::filesystem::rename(temporary, path_, error);
        if (error) {
            std::filesystem::remove(path_, error);
            error.clear();
            std::filesystem::rename(temporary, path_, error);
        }
    } catch (...) {
    }
}

EffectOptimizer::EffectOptimizer(EffectOptimizerConfiguration configuration)
    : configuration_(std::move(configuration)),
      diagnostics_(configuration_.diagnosticsPath) {}

EffectOptimizationPlan EffectOptimizer::baseline(
    FallbackReason reason,
    std::string detail,
    std::string candidateId,
    std::string registrySha256) const {
    EffectOptimizationPlan plan;
    plan.variant = EffectVariant::Baseline;
    plan.reason = reason;
    plan.detail = std::move(detail);
    plan.candidateId = std::move(candidateId);
    plan.registrySha256 = std::move(registrySha256);
    plan.committed = false;
    plan.planIdentity = sha256Bytes(
        std::string(kEffectOptimizationPlanSchema) + "\n" +
        std::string(toString(reason)) + "\n" + plan.candidateId + "\n" +
        plan.registrySha256);
    return plan;
}

PreparedEffectOptimization EffectOptimizer::prepare(
    const EffectOptimizerRequest& request,
    const EffectOptimizerFailureInjection& injection) {
    if (explicitlyDisabled(request.activation)) {
        return {.plan = baseline(
            FallbackReason::ExplicitlyDisabled,
            "an explicit optimizer disable overrides all enable sources")};
    }

    const auto registryLoad = loadEffectCandidateRegistryFile(
        configuration_.registryPath, configuration_.registryValidation);
    if (!registryLoad) {
        return {.plan = baseline(registryLoad.reason, registryLoad.detail)};
    }
    const EffectCandidateRegistry& registry = *registryLoad.registry;

    EffectOptimizationRequest resolutionRequest;
    resolutionRequest.key = {
        .shaderSourceHash = request.lowering.sourceIdentity.primarySourceHash,
        .comboPropertyClass = request.lowering.comboPropertyClass,
        .inputFormat = request.runtime.inputFormat,
        .outputFormat = request.runtime.outputFormat,
        .extentBucket = request.runtime.logicalExtentBucket,
        .gpuFamily = request.runtime.gpuFamily,
        .osCompilerClass = request.runtime.osCompilerClass,
    };
    const auto candidate = exactCandidate(registry, resolutionRequest.key);
    resolutionRequest.allowExperimental =
        candidate.has_value() && explicitlyEnabled(request.activation, *candidate);
    const EffectOptimizationDecision decision =
        resolveEffectCandidate(registry, resolutionRequest);
    if (!decision.selected()) {
        return {.plan = baseline(
            decision.reason,
            "candidate resolver returned baseline",
            decision.candidateId,
            decision.registrySha256)};
    }
    if (!candidate.has_value() || candidate->id != decision.candidateId ||
        candidate->value.variant != EffectVariant::FrameUniformLift) {
        return {.plan = baseline(
            FallbackReason::RegistryInvalid,
            "selected candidate does not map to the EC1 lowering owner",
            decision.candidateId,
            decision.registrySha256)};
    }
    if (request.lowering.candidateId != decision.candidateId ||
        request.lowering.recipeVersion != kFrameUniformLiftRecipeVersion ||
        request.lowering.comboPropertyClass != kComboPropertyClass) {
        return {.plan = baseline(
            FallbackReason::RequestInvalid,
            "lowering request and selected registry candidate disagree",
            decision.candidateId,
            decision.registrySha256)};
    }
    if (request.lowering.sourceIdentity.orderedIncludes.size() != 1 ||
        request.lowering.sourceIdentity.orderedIncludes.front().logicalPath !=
            kFrameUniformLiftCommonIncludePath ||
        request.lowering.sourceIdentity.orderedIncludes.front().sha256 !=
            kFrameUniformLiftCommonIncludeHash ||
        request.lowering.sourceIdentity.closureHash !=
            kFrameUniformLiftSourceClosureHash) {
        return {.plan = baseline(
            FallbackReason::IncludeClosureMismatch,
            "selected source include closure does not match the frozen recipe",
            decision.candidateId,
            decision.registrySha256)};
    }

    DerivedEffectVariantIdentity identity{
        .optimizerKeySchema = std::string(kEffectOptimizerKeySchema),
        .cacheNamespace = configuration_.cache.cacheNamespace,
        .registrySha256 = registry.registrySha256,
        .candidateId = candidate->id,
        .candidateRecipeVersion = std::string(kFrameUniformLiftRecipeVersion),
        .sourceIdentity = request.lowering.sourceIdentity,
        .comboPropertyClass = request.lowering.comboPropertyClass,
        .inputFormat = request.runtime.inputFormat,
        .outputFormat = request.runtime.outputFormat,
        .colorDomain = request.runtime.colorDomain,
        .alphaDomain = request.runtime.alphaDomain,
        .logicalExtentBucket = request.runtime.logicalExtentBucket,
        .physicalExtentBucket = request.runtime.physicalExtentBucket,
        .gpuFamily = request.runtime.gpuFamily,
        .osCompilerClass = request.runtime.osCompilerClass,
        .loweringAbi = std::string(kFrameUniformLiftLoweringAbi),
        .shaderCompilerAbi = request.runtime.shaderCompilerAbi,
        .qualityGateVersion = candidate->value.qualityGateVersion,
    };

    DerivedEffectVariantCache cache(configuration_.cache);
    const auto cacheResult = cache.resolve(
        identity,
        [&](std::string* error) -> DerivedEffectBuilder::result_type {
            if (injection.forceLoweringFailure) {
                if (error != nullptr) *error = "injected lowering failure";
                return std::nullopt;
            }
            const auto lowered = lowerFrameUniformLift(request.lowering);
            if (!lowered) {
                if (error != nullptr) *error = lowered.detail;
                return std::nullopt;
            }
            DerivedEffectBuildOutput output;
            output.passPlanJson = lowered.variant->passPlanJson;
            output.files.reserve(lowered.variant->files.size());
            for (const auto& file : lowered.variant->files) {
                output.files.push_back({
                    .logicalPath = file.logicalPath,
                    .bytes = file.bytes,
                });
            }
            return output;
        },
        injection.cache);
    if (!cacheResult) {
        return {
            .plan = baseline(
                cacheResult.reason,
                cacheResult.detail.empty() ?
                    "derived cache did not return a complete variant" :
                    cacheResult.detail,
                decision.candidateId,
                decision.registrySha256),
            .cacheIdentity = std::move(identity),
        };
    }
    std::string validationDetail;
    if (!validateCachedVariant(*cacheResult.variant, &validationDetail)) {
        return {
            .plan = baseline(
                FallbackReason::LoweringOutputInvalid,
                validationDetail,
                decision.candidateId,
                decision.registrySha256),
            .cacheIdentity = std::move(identity),
        };
    }

    EffectOptimizationPlan plan;
    plan.variant = decision.variant;
    plan.reason = FallbackReason::ExactKeySelected;
    plan.detail = "exact registry key, deterministic lowering and cache validation passed";
    plan.candidateId = decision.candidateId;
    plan.registrySha256 = decision.registrySha256;
    plan.sourceClosureHash = request.lowering.sourceIdentity.closureHash;
    plan.derivedCacheKey = cacheResult.variant->cacheKey;
    plan.rollbackId = decision.rollbackId;
    plan.passPlanJson = cacheResult.variant->passPlanJson;
    plan.cacheResolution = std::string(toString(cacheResult.kind));
    plan.payloads.reserve(cacheResult.variant->files.size());
    for (const auto& file : cacheResult.variant->files) {
        plan.payloads.push_back({
            .logicalPath = file.logicalPath,
            .bytes = file.bytes,
            .sha256 = sha256Bytes(file.bytes),
        });
    }
    plan.planIdentity = planDigest(plan);
    return {
        .plan = std::move(plan),
        .cacheIdentity = std::move(identity),
        .cacheHit = cacheResult.kind == DerivedCacheResolutionKind::Hit,
    };
}

std::shared_ptr<const EffectOptimizationPlan> EffectOptimizer::finalize(
    const PreparedEffectOptimization& prepared,
    const EffectOptimizationValidationResult& validation) {
    EffectOptimizationPlan finalPlan = prepared.plan;
    if (prepared.selected()) {
        std::optional<FallbackReason> failure;
        std::string detail = validation.detail;
        if (!validation.sceneStillCurrent) {
            failure = FallbackReason::ValidationFailure;
            if (detail.empty()) detail = "scene changed during candidate preparation";
        } else if (!validation.shaderCompileSucceeded) {
            failure = FallbackReason::CompileFailure;
            if (detail.empty()) detail = "shader translation/compile preflight failed";
        } else if (!validation.pipelineCreationSucceeded) {
            failure = FallbackReason::PipelineFailure;
            if (detail.empty()) detail = "Metal pipeline preflight failed";
        } else if (!validation.resourceAllocationSucceeded) {
            failure = FallbackReason::ResourceLimit;
            if (detail.empty()) detail = "helper resource allocation preflight failed";
        }
        if (failure.has_value()) {
            finalPlan = baseline(
                *failure, std::move(detail), prepared.plan.candidateId,
                prepared.plan.registrySha256);
            finalPlan.sourceClosureHash = prepared.plan.sourceClosureHash;
            finalPlan.derivedCacheKey = prepared.plan.derivedCacheKey;
            finalPlan.rollbackId = prepared.plan.rollbackId;
            finalPlan.cacheResolution = prepared.plan.cacheResolution;
        }
    }
    finalPlan.committed = true;
    diagnostics_.record(finalPlan, "finalize");
    return std::make_shared<const EffectOptimizationPlan>(std::move(finalPlan));
}

std::string effectOptimizationPlanJson(const EffectOptimizationPlan& plan) {
    Json payloads = Json::array();
    for (const auto& payload : plan.payloads) {
        payloads.push_back({
            {"path", payload.logicalPath},
            {"bytes", payload.bytes.size()},
            {"sha256", payload.sha256},
        });
    }
    const Json output = {
        {"schema", plan.schema},
        {"variant", toString(plan.variant)},
        {"reason", toString(plan.reason)},
        {"detail", plan.detail},
        {"candidateId", plan.candidateId},
        {"registrySha256", plan.registrySha256},
        {"sourceClosureHash", plan.sourceClosureHash},
        {"derivedCacheKey", plan.derivedCacheKey},
        {"planIdentity", plan.planIdentity},
        {"rollbackId", plan.rollbackId},
        {"passPlanSha256", sha256Bytes(plan.passPlanJson)},
        {"cacheResolution", plan.cacheResolution},
        {"committed", plan.committed},
        {"payloads", std::move(payloads)},
    };
    return output.dump(2) + "\n";
}

std::shared_ptr<const EffectOptimizationPlan>
makeCommittedBaselineEffectOptimizationPlan(
    FallbackReason reason,
    std::string detail,
    std::string candidateId,
    std::string registrySha256) {
    EffectOptimizationPlan plan;
    plan.variant = EffectVariant::Baseline;
    plan.reason = reason;
    plan.detail = std::move(detail);
    plan.candidateId = std::move(candidateId);
    plan.registrySha256 = std::move(registrySha256);
    plan.committed = true;
    plan.planIdentity = sha256Bytes(
        std::string(kEffectOptimizationPlanSchema) + "\n" +
        std::string(toString(reason)) + "\n" + plan.candidateId + "\n" +
        plan.registrySha256);
    return std::make_shared<const EffectOptimizationPlan>(std::move(plan));
}

}  // namespace SceneRuntime::EffectOptimization
