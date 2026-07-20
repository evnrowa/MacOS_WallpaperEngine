#include "EffectSourceIdentity.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <limits>
#include <set>
#include <system_error>

#include <CommonCrypto/CommonDigest.h>
#include <nlohmann/json.hpp>

namespace SceneRuntime::EffectOptimization {
namespace {

class Sha256Accumulator {
  public:
    Sha256Accumulator() : valid_(CC_SHA256_Init(&context_) == 1) {}

    bool update(const char* data, size_t size) {
        if (!valid_) return false;
        size_t offset = 0;
        constexpr size_t kMaxChunk =
            static_cast<size_t>(std::numeric_limits<CC_LONG>::max());
        while (offset < size) {
            const size_t chunk = std::min(size - offset, kMaxChunk);
            if (CC_SHA256_Update(
                    &context_, data + offset, static_cast<CC_LONG>(chunk)) != 1) {
                valid_ = false;
                return false;
            }
            offset += chunk;
        }
        return true;
    }

    std::optional<std::string> finish() {
        if (!valid_ || finished_) return std::nullopt;
        std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
        if (CC_SHA256_Final(digest.data(), &context_) != 1) {
            valid_ = false;
            return std::nullopt;
        }
        finished_ = true;
        static constexpr char kHex[] = "0123456789abcdef";
        std::string result;
        result.resize(digest.size() * 2);
        for (size_t index = 0; index < digest.size(); ++index) {
            const unsigned char value = digest[index];
            result[index * 2] = kHex[value >> 4];
            result[index * 2 + 1] = kHex[value & 0x0f];
        }
        return result;
    }

  private:
    CC_SHA256_CTX context_{};
    bool valid_ = false;
    bool finished_ = false;
};

nlohmann::json candidateKeyJson(const EffectCandidateKey& key) {
    return {
        {"comboPropertyClass", key.comboPropertyClass},
        {"extentBucket", key.extentBucket},
        {"gpuFamily", key.gpuFamily},
        {"inputFormat", key.inputFormat},
        {"osCompilerClass", key.osCompilerClass},
        {"outputFormat", key.outputFormat},
        {"shaderSourceHash", key.shaderSourceHash},
    };
}

}  // namespace

std::string sha256Bytes(std::string_view bytes) {
    Sha256Accumulator digest;
    if (!digest.update(bytes.data(), bytes.size())) return {};
    return digest.finish().value_or(std::string{});
}

std::optional<std::string> sha256File(
    const std::filesystem::path& path,
    std::string* error) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        if (error != nullptr) *error = "open failed: " + path.string();
        return std::nullopt;
    }

    Sha256Accumulator digest;
    // GCD worker threads can have stacks smaller than 1 MiB. Keeping this
    // streaming buffer on the heap avoids a stack-guard fault in GUI loads.
    std::vector<char> buffer(1024 * 1024);
    while (input) {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize count = input.gcount();
        if (count > 0 &&
            !digest.update(buffer.data(), static_cast<size_t>(count))) {
            if (error != nullptr) *error = "sha256 update failed: " + path.string();
            return std::nullopt;
        }
    }
    if (!input.eof()) {
        if (error != nullptr) *error = "read failed: " + path.string();
        return std::nullopt;
    }
    auto result = digest.finish();
    if (!result.has_value() && error != nullptr) {
        *error = "sha256 final failed: " + path.string();
    }
    return result;
}

bool isLowercaseSha256(std::string_view value) noexcept {
    if (value.size() != 64) return false;
    return std::all_of(value.begin(), value.end(), [](char character) {
        return (character >= '0' && character <= '9') ||
               (character >= 'a' && character <= 'f');
    });
}

bool isSafeRelativeAssetPath(std::string_view value) noexcept {
    if (value.empty()) return false;
    const std::filesystem::path path{std::string(value)};
    if (path.is_absolute() || path.has_root_name() || path.has_root_directory()) {
        return false;
    }
    for (const auto& component : path) {
        if (component == ".." || component.empty()) return false;
    }
    return path.lexically_normal() != std::filesystem::path(".");
}

EffectSourceIdentityResult buildEffectSourceIdentity(
    std::string_view primarySourceBytes,
    const std::vector<EffectIncludeSource>& orderedIncludes) {
    EffectSourceIdentity result;
    result.schema = std::string(kEffectSourceClosureSchema);
    result.primarySourceHash = sha256Bytes(primarySourceBytes);
    if (!isLowercaseSha256(result.primarySourceHash)) {
        return {.identity = std::nullopt, .error = "primary source hash failed"};
    }

    std::set<std::string> paths;
    nlohmann::json closure = {
        {"schema", result.schema},
        {"primarySourceHash", result.primarySourceHash},
        {"orderedIncludes", nlohmann::json::array()},
    };
    result.orderedIncludes.reserve(orderedIncludes.size());
    for (const auto& include : orderedIncludes) {
        if (!isSafeRelativeAssetPath(include.logicalPath)) {
            return {
                .identity = std::nullopt,
                .error = "unsafe include path: " + include.logicalPath,
            };
        }
        const std::string normalized =
            std::filesystem::path(include.logicalPath).lexically_normal().generic_string();
        if (!paths.insert(normalized).second) {
            return {
                .identity = std::nullopt,
                .error = "duplicate include path: " + normalized,
            };
        }
        EffectIncludeIdentity identity{
            .logicalPath = normalized,
            .sha256 = sha256Bytes(include.bytes),
        };
        if (!isLowercaseSha256(identity.sha256)) {
            return {
                .identity = std::nullopt,
                .error = "include hash failed: " + normalized,
            };
        }
        closure["orderedIncludes"].push_back({
            {"logicalPath", identity.logicalPath},
            {"sha256", identity.sha256},
        });
        result.orderedIncludes.push_back(std::move(identity));
    }
    result.closureHash = sha256Bytes(closure.dump());
    if (!isLowercaseSha256(result.closureHash)) {
        return {.identity = std::nullopt, .error = "closure hash failed"};
    }
    return {.identity = std::move(result), .error = {}};
}

std::string canonicalCandidateKeyJson(const EffectCandidateKey& key) {
    return candidateKeyJson(key).dump();
}

std::string candidateKeyDigest(const EffectCandidateKey& key) {
    return sha256Bytes(canonicalCandidateKeyJson(key));
}

}  // namespace SceneRuntime::EffectOptimization
