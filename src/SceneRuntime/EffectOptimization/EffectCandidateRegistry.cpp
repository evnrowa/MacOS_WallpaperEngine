#include "EffectCandidateRegistry.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <initializer_list>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>

#include <nlohmann/json.hpp>

#include "EffectSourceIdentity.h"

namespace SceneRuntime::EffectOptimization {
namespace {

using Json = nlohmann::json;

class RegistryValidationError final : public std::runtime_error {
  public:
    RegistryValidationError(FallbackReason reason, std::string detail)
        : std::runtime_error(std::move(detail)), reason_(reason) {}

    [[nodiscard]] FallbackReason reason() const noexcept { return reason_; }

  private:
    FallbackReason reason_;
};

[[noreturn]] void invalid(std::string detail) {
    throw RegistryValidationError(FallbackReason::RegistryInvalid, std::move(detail));
}

[[noreturn]] void hashMismatch(std::string detail) {
    throw RegistryValidationError(FallbackReason::RegistryHashMismatch,
                                  std::move(detail));
}

void require(bool condition, const std::string& detail) {
    if (!condition) invalid(detail);
}

std::set<std::string> fieldSet(
    std::initializer_list<std::string_view> fields) {
    std::set<std::string> result;
    for (const auto field : fields) result.emplace(field);
    return result;
}

void exactFields(
    const Json& value,
    std::initializer_list<std::string_view> expectedFields,
    const std::string& label) {
    require(value.is_object(), label + " must be an object");
    std::set<std::string> actual;
    for (auto iterator = value.begin(); iterator != value.end(); ++iterator) {
        actual.insert(iterator.key());
    }
    const std::set<std::string> expected = fieldSet(expectedFields);
    if (actual == expected) return;

    std::ostringstream detail;
    detail << label << " fields mismatch; missing=";
    bool first = true;
    for (const auto& field : expected) {
        if (actual.contains(field)) continue;
        detail << (first ? "" : ",") << field;
        first = false;
    }
    detail << " unknown=";
    first = true;
    for (const auto& field : actual) {
        if (expected.contains(field)) continue;
        detail << (first ? "" : ",") << field;
        first = false;
    }
    invalid(detail.str());
}

std::string requiredString(
    const Json& object,
    const char* field,
    const std::string& label) {
    const auto& value = object.at(field);
    require(value.is_string(), label + "." + field + " must be a string");
    const std::string result = value.get<std::string>();
    require(!result.empty(), label + "." + field + " must be non-empty");
    return result;
}

std::string trimAsciiWhitespace(std::string value) {
    const auto notSpace = [](unsigned char character) {
        return std::isspace(character) == 0;
    };
    const auto first = std::find_if(value.begin(), value.end(), notSpace);
    const auto last = std::find_if(value.rbegin(), value.rend(), notSpace).base();
    if (first >= last) return {};
    return std::string(first, last);
}

bool pathWithin(
    const std::filesystem::path& root,
    const std::filesystem::path& candidate) {
    auto rootIterator = root.begin();
    auto candidateIterator = candidate.begin();
    while (rootIterator != root.end()) {
        if (candidateIterator == candidate.end() ||
            *rootIterator != *candidateIterator) {
            return false;
        }
        ++rootIterator;
        ++candidateIterator;
    }
    return true;
}

std::filesystem::path validatedReferencePath(
    const std::filesystem::path& repositoryRoot,
    const std::string& relativePath,
    const std::string& label) {
    require(isSafeRelativeAssetPath(relativePath),
            label + ".path must be a safe relative path");
    require(!repositoryRoot.empty(),
            label + " requires a repository root for reference validation");

    std::error_code error;
    const auto canonicalRoot = std::filesystem::weakly_canonical(repositoryRoot, error);
    require(!error, label + " repository root canonicalization failed");
    error.clear();
    const auto candidate = std::filesystem::weakly_canonical(
        canonicalRoot / std::filesystem::path(relativePath), error);
    require(!error, label + ".path canonicalization failed");
    require(pathWithin(canonicalRoot, candidate),
            label + ".path escapes repository root");
    require(std::filesystem::is_regular_file(candidate, error) && !error,
            label + ".path is missing or not a regular file: " +
                candidate.string());
    return candidate;
}

std::string readFileBytes(
    const std::filesystem::path& path,
    const std::string& label) {
    std::ifstream input(path, std::ios::binary);
    require(static_cast<bool>(input), label + " open failed: " + path.string());
    std::ostringstream bytes;
    bytes << input.rdbuf();
    require(input.eof() || static_cast<bool>(input),
            label + " read failed: " + path.string());
    return bytes.str();
}

EffectEvidenceRef parseEvidence(
    const Json& row,
    const RegistryValidationOptions& options,
    const std::string& label) {
    exactFields(row, {"kind", "path", "sha256"}, label);
    EffectEvidenceRef result{
        .kind = requiredString(row, "kind", label),
        .path = requiredString(row, "path", label),
        .sha256 = requiredString(row, "sha256", label),
    };
    require(result.kind == "quality" || result.kind == "performance" ||
                result.kind == "rollback" || result.kind == "gate",
            label + ".kind unsupported");
    require(isLowercaseSha256(result.sha256), label + ".sha256 invalid");
    require(isSafeRelativeAssetPath(result.path),
            label + ".path must be a safe relative path");
    if (options.validateReferencedFiles) {
        const auto path = validatedReferencePath(
            options.repositoryRoot, result.path, label);
        std::string error;
        const auto digest = sha256File(path, &error);
        require(digest.has_value(), label + " " + error);
        if (*digest != result.sha256) {
            hashMismatch(label + ".sha256 mismatch: " + path.string());
        }
    }
    return result;
}

EffectSourceRef parseSource(
    const Json& row,
    const RegistryValidationOptions& options,
    const std::string& label) {
    exactFields(row, {"kind", "path", "sha256"}, label);
    EffectSourceRef result{
        .kind = requiredString(row, "kind", label),
        .path = requiredString(row, "path", label),
        .sha256 = requiredString(row, "sha256", label),
        .representedSourceHash = {},
    };
    require(result.kind == "file" || result.kind == "sha256-manifest",
            label + ".kind unsupported");
    require(isLowercaseSha256(result.sha256), label + ".sha256 invalid");
    require(isSafeRelativeAssetPath(result.path),
            label + ".path must be a safe relative path");

    if (options.validateReferencedFiles) {
        const auto path = validatedReferencePath(
            options.repositoryRoot, result.path, label);
        const std::string bytes = readFileBytes(path, label);
        if (sha256Bytes(bytes) != result.sha256) {
            hashMismatch(label + ".sha256 mismatch: " + path.string());
        }
        if (result.kind == "file") {
            result.representedSourceHash = result.sha256;
        } else {
            result.representedSourceHash = trimAsciiWhitespace(bytes);
            require(isLowercaseSha256(result.representedSourceHash),
                    label + ".manifest payload invalid: " + path.string());
        }
    }
    return result;
}

EffectCandidateKey parseKey(const Json& row, const std::string& label) {
    exactFields(
        row,
        {"shaderSourceHash", "comboPropertyClass", "inputFormat",
         "outputFormat", "extentBucket", "gpuFamily", "osCompilerClass"},
        label);
    EffectCandidateKey key{
        .shaderSourceHash = requiredString(row, "shaderSourceHash", label),
        .comboPropertyClass = requiredString(row, "comboPropertyClass", label),
        .inputFormat = requiredString(row, "inputFormat", label),
        .outputFormat = requiredString(row, "outputFormat", label),
        .extentBucket = requiredString(row, "extentBucket", label),
        .gpuFamily = requiredString(row, "gpuFamily", label),
        .osCompilerClass = requiredString(row, "osCompilerClass", label),
    };
    require(isLowercaseSha256(key.shaderSourceHash),
            label + ".shaderSourceHash invalid");
    return key;
}

EffectCandidateValue parseCandidateValue(
    const Json& row,
    const RegistryValidationOptions& options,
    const EffectCandidateKey& key,
    const std::string& label) {
    exactFields(
        row,
        {"variant", "promotionStatus", "enabledByDefault",
         "qualityGateVersion", "rollbackId", "activation", "evidence",
         "sourcePaths"},
        label);

    const std::string variantText = requiredString(row, "variant", label);
    const auto variant = parseEffectVariant(variantText);
    require(variant.has_value() && *variant != EffectVariant::Baseline,
            label + ".variant invalid");
    const std::string promotionText =
        requiredString(row, "promotionStatus", label);
    const auto promotion = parsePromotionStatus(promotionText);
    require(promotion.has_value(), label + ".promotionStatus invalid");
    require(row.at("enabledByDefault").is_boolean(),
            label + ".enabledByDefault must be bool");

    EffectCandidateValue result;
    result.variant = *variant;
    result.promotionStatus = *promotion;
    result.enabledByDefault = row.at("enabledByDefault").get<bool>();
    require(result.enabledByDefault ==
                (result.promotionStatus == PromotionStatus::Default),
            label +
                ": enabledByDefault must be true exactly for default status");
    result.qualityGateVersion =
        requiredString(row, "qualityGateVersion", label);
    result.rollbackId = requiredString(row, "rollbackId", label);

    const auto& activation = row.at("activation");
    exactFields(activation, {"environment", "value"}, label + ".activation");
    result.activation = {
        .environment = requiredString(
            activation, "environment", label + ".activation"),
        .value = requiredString(activation, "value", label + ".activation"),
    };

    const auto& evidence = row.at("evidence");
    require(evidence.is_array() && !evidence.empty(),
            label + ".evidence must be a non-empty array");
    for (size_t index = 0; index < evidence.size(); ++index) {
        result.evidence.push_back(parseEvidence(
            evidence.at(index), options,
            label + ".evidence[" + std::to_string(index) + "]"));
    }

    const auto& sources = row.at("sourcePaths");
    require(sources.is_array() && !sources.empty(),
            label + ".sourcePaths must be a non-empty array");
    bool keySourceRepresented = false;
    for (size_t index = 0; index < sources.size(); ++index) {
        auto source = parseSource(
            sources.at(index), options,
            label + ".sourcePaths[" + std::to_string(index) + "]");
        if (source.representedSourceHash == key.shaderSourceHash) {
            keySourceRepresented = true;
        }
        result.sourcePaths.push_back(std::move(source));
    }
    if (options.validateReferencedFiles) {
        require(keySourceRepresented,
                label + ": key hash must match one validated source path");
    }
    return result;
}

EffectCandidateRegistry parseRegistry(
    const Json& root,
    std::string registrySha256,
    const RegistryValidationOptions& options) {
    exactFields(
        root,
        {"schema", "version", "defaultVariant", "cacheNamespace",
         "sourceHashAlgorithm", "candidates", "rejections"},
        "registry");

    const std::string schema = requiredString(root, "schema", "registry");
    require(root.at("version").is_number_integer(),
            "registry.version must be an integer");
    const int version = root.at("version").get<int>();
    if (schema != kEffectCandidateRegistrySchema ||
        version != kEffectCandidateRegistryVersion) {
        throw RegistryValidationError(
            FallbackReason::RegistrySchemaUnknown,
            "unsupported registry schema/version");
    }
    const std::string defaultVariant =
        requiredString(root, "defaultVariant", "registry");
    require(defaultVariant == "baseline",
            "registry.defaultVariant must be baseline");
    const std::string sourceHashAlgorithm =
        requiredString(root, "sourceHashAlgorithm", "registry");
    require(sourceHashAlgorithm == kEffectSourceHashAlgorithm,
            "registry.sourceHashAlgorithm unsupported");
    require(root.at("candidates").is_array(),
            "registry.candidates must be an array");
    require(root.at("rejections").is_array(),
            "registry.rejections must be an array");

    EffectCandidateRegistry result{
        .schema = schema,
        .version = version,
        .defaultVariant = EffectVariant::Baseline,
        .cacheNamespace = requiredString(root, "cacheNamespace", "registry"),
        .sourceHashAlgorithm = sourceHashAlgorithm,
        .registrySha256 = std::move(registrySha256),
        .referencedFilesValidated = options.validateReferencedFiles,
        .candidates = {},
        .rejections = {},
    };

    std::set<std::string> ids;
    std::set<std::string> keys;
    const auto& candidates = root.at("candidates");
    for (size_t index = 0; index < candidates.size(); ++index) {
        const std::string label =
            "candidates[" + std::to_string(index) + "]";
        const auto& row = candidates.at(index);
        exactFields(row, {"id", "key", "value"}, label);
        EffectCandidate candidate;
        candidate.id = requiredString(row, "id", label);
        require(ids.insert(candidate.id).second,
                label + ".id invalid or duplicate");
        candidate.key = parseKey(row.at("key"), label + ".key");
        require(keys.insert(canonicalCandidateKeyJson(candidate.key)).second,
                label + ".key duplicate");
        candidate.value = parseCandidateValue(
            row.at("value"), options, candidate.key, label + ".value");
        result.candidates.push_back(std::move(candidate));
    }

    const auto& rejections = root.at("rejections");
    for (size_t index = 0; index < rejections.size(); ++index) {
        const std::string label =
            "rejections[" + std::to_string(index) + "]";
        const auto& row = rejections.at(index);
        exactFields(row, {"id", "reason", "evidence"}, label);
        EffectRejection rejection;
        rejection.id = requiredString(row, "id", label);
        require(ids.insert(rejection.id).second,
                label + ".id invalid or duplicate");
        rejection.reason = requiredString(row, "reason", label);
        const auto& evidence = row.at("evidence");
        require(evidence.is_array() && !evidence.empty(),
                label + ".evidence must be a non-empty array");
        for (size_t evidenceIndex = 0;
             evidenceIndex < evidence.size(); ++evidenceIndex) {
            rejection.evidence.push_back(parseEvidence(
                evidence.at(evidenceIndex), options,
                label + ".evidence[" + std::to_string(evidenceIndex) + "]"));
        }
        result.rejections.push_back(std::move(rejection));
    }
    return result;
}

bool validRequestKey(const EffectCandidateKey& key) {
    return isLowercaseSha256(key.shaderSourceHash) &&
           !key.comboPropertyClass.empty() && !key.inputFormat.empty() &&
           !key.outputFormat.empty() && !key.extentBucket.empty() &&
           !key.gpuFamily.empty() && !key.osCompilerClass.empty();
}

bool equalExceptSourceHash(
    const EffectCandidateKey& left,
    const EffectCandidateKey& right) {
    return left.comboPropertyClass == right.comboPropertyClass &&
           left.inputFormat == right.inputFormat &&
           left.outputFormat == right.outputFormat &&
           left.extentBucket == right.extentBucket &&
           left.gpuFamily == right.gpuFamily &&
           left.osCompilerClass == right.osCompilerClass;
}

FallbackReason classifyKeyMiss(
    const EffectCandidateRegistry& registry,
    const EffectCandidateKey& request) {
    for (const auto& candidate : registry.candidates) {
        if (equalExceptSourceHash(candidate.key, request)) {
            return FallbackReason::SourceHashMismatch;
        }
    }
    for (const auto& candidate : registry.candidates) {
        if (candidate.key.shaderSourceHash == request.shaderSourceHash) {
            return FallbackReason::RuntimeKeyMismatch;
        }
    }
    return FallbackReason::KeyMiss;
}

std::string buildCacheKey(
    const EffectCandidateRegistry& registry,
    const EffectCandidate& candidate) {
    const Json key = Json::parse(canonicalCandidateKeyJson(candidate.key));
    const Json material = {
        {"candidateId", candidate.id},
        {"key", key},
        {"namespace", registry.cacheNamespace},
        {"qualityGateVersion", candidate.value.qualityGateVersion},
        {"registrySha256", registry.registrySha256},
        {"variant", std::string(toString(candidate.value.variant))},
    };
    return sha256Bytes(material.dump());
}

}  // namespace

EffectCandidateRegistryLoadResult loadEffectCandidateRegistry(
    std::string_view registryBytes,
    const RegistryValidationOptions& options) {
    if (registryBytes.empty()) {
        return {
            .registry = std::nullopt,
            .reason = FallbackReason::RegistryMissing,
            .detail = "registry bytes are empty",
        };
    }
    try {
        const Json root = Json::parse(registryBytes.begin(), registryBytes.end());
        auto registry = parseRegistry(
            root, sha256Bytes(registryBytes), options);
        return {
            .registry = std::move(registry),
            .reason = FallbackReason::None,
            .detail = {},
        };
    } catch (const RegistryValidationError& error) {
        return {
            .registry = std::nullopt,
            .reason = error.reason(),
            .detail = error.what(),
        };
    } catch (const std::exception& error) {
        return {
            .registry = std::nullopt,
            .reason = FallbackReason::RegistryInvalid,
            .detail = error.what(),
        };
    }
}

EffectCandidateRegistryLoadResult loadEffectCandidateRegistryFile(
    const std::filesystem::path& registryPath,
    const RegistryValidationOptions& options) {
    std::ifstream input(registryPath, std::ios::binary);
    if (!input) {
        return {
            .registry = std::nullopt,
            .reason = FallbackReason::RegistryMissing,
            .detail = "registry open failed: " + registryPath.string(),
        };
    }
    std::ostringstream bytes;
    bytes << input.rdbuf();
    if (!input.eof() && !input) {
        return {
            .registry = std::nullopt,
            .reason = FallbackReason::RegistryInvalid,
            .detail = "registry read failed: " + registryPath.string(),
        };
    }
    return loadEffectCandidateRegistry(bytes.str(), options);
}

EffectOptimizationDecision resolveEffectCandidate(
    const EffectCandidateRegistry& registry,
    const EffectOptimizationRequest& request) {
    EffectOptimizationDecision decision;
    decision.registrySha256 = registry.registrySha256;

    if (!registry.referencedFilesValidated ||
        registry.schema != kEffectCandidateRegistrySchema ||
        registry.version != kEffectCandidateRegistryVersion ||
        registry.defaultVariant != EffectVariant::Baseline ||
        !isLowercaseSha256(registry.registrySha256) ||
        !validRequestKey(request.key)) {
        decision.reason = FallbackReason::RequestInvalid;
        return decision;
    }

    const auto candidate = std::find_if(
        registry.candidates.begin(), registry.candidates.end(),
        [&](const EffectCandidate& value) { return value.key == request.key; });
    if (candidate == registry.candidates.end()) {
        decision.reason = classifyKeyMiss(registry, request.key);
        return decision;
    }

    decision.candidateId = candidate->id;
    if (!request.compileSucceeded) {
        decision.reason = FallbackReason::CompileFailure;
        return decision;
    }
    if (!request.validationMatched) {
        decision.reason = FallbackReason::ValidationFailure;
        return decision;
    }
    if (request.allowExperimental) {
        if (!promotionStatusAllowsExplicitExecution(
                candidate->value.promotionStatus)) {
            decision.reason = FallbackReason::CandidateNotApproved;
            return decision;
        }
    } else {
        if (candidate->value.promotionStatus == PromotionStatus::Approved) {
            decision.reason = FallbackReason::CandidateDefaultOff;
            return decision;
        }
        if (candidate->value.promotionStatus != PromotionStatus::Default) {
            decision.reason = FallbackReason::CandidateNotApproved;
            return decision;
        }
        if (!candidate->value.enabledByDefault) {
            decision.reason = FallbackReason::CandidateDefaultOff;
            return decision;
        }
    }

    decision.variant = candidate->value.variant;
    decision.reason = FallbackReason::ExactKeySelected;
    decision.cacheKey = buildCacheKey(registry, *candidate);
    decision.rollbackId = candidate->value.rollbackId;
    decision.activation = candidate->value.activation;
    if (!isLowercaseSha256(decision.cacheKey)) {
        decision = {};
        decision.registrySha256 = registry.registrySha256;
        decision.reason = FallbackReason::RegistryInvalid;
    }
    return decision;
}

}  // namespace SceneRuntime::EffectOptimization
