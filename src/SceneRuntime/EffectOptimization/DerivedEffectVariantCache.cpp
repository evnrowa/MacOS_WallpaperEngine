#include "DerivedEffectVariantCache.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <set>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>

#include <nlohmann/json.hpp>

namespace SceneRuntime::EffectOptimization {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kManifestFile = "manifest.json";
constexpr std::string_view kCompleteFile = "COMPLETE";
constexpr std::string_view kLocksDirectory = ".locks";
constexpr std::string_view kTemporaryPrefix = ".tmp-";
constexpr std::string_view kCorruptPrefix = ".corrupt-";
constexpr uint64_t kMaximumManifestBytes = 4ULL * 1024ULL * 1024ULL;

struct Inspection {
    enum class Kind { Hit, Miss, Corrupt, IoFailure };
    Kind kind = Kind::Miss;
    std::optional<DerivedEffectVariant> variant;
    std::string detail;
};

struct PublishResult {
    bool published = false;
    bool interrupted = false;
    FallbackReason reason = FallbackReason::CacheIoFailure;
    std::string detail;
};

struct WriteBudget {
    std::optional<uint64_t> remaining;
};

class ScopedFd {
  public:
    explicit ScopedFd(int value = -1) noexcept : value_(value) {}
    ~ScopedFd() {
        if (value_ >= 0) (void)::close(value_);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    ScopedFd(ScopedFd&& other) noexcept : value_(std::exchange(other.value_, -1)) {}
    ScopedFd& operator=(ScopedFd&& other) noexcept {
        if (this != &other) {
            if (value_ >= 0) (void)::close(value_);
            value_ = std::exchange(other.value_, -1);
        }
        return *this;
    }
    [[nodiscard]] int get() const noexcept { return value_; }
    [[nodiscard]] explicit operator bool() const noexcept { return value_ >= 0; }

  private:
    int value_ = -1;
};

class ScopedFileLock {
  public:
    ScopedFileLock() = default;
    ~ScopedFileLock() {
        if (fd_) (void)::flock(fd_.get(), LOCK_UN);
    }
    ScopedFileLock(const ScopedFileLock&) = delete;
    ScopedFileLock& operator=(const ScopedFileLock&) = delete;

    [[nodiscard]] bool acquire(
        const std::filesystem::path& path,
        std::chrono::milliseconds timeout,
        std::string* error) {
        const int descriptor = ::open(
            path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (descriptor < 0) {
            if (error != nullptr) {
                *error = "open lock failed: " + std::string(std::strerror(errno));
            }
            return false;
        }
        fd_ = ScopedFd(descriptor);
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (::flock(fd_.get(), LOCK_EX | LOCK_NB) != 0) {
            if (errno != EWOULDBLOCK && errno != EAGAIN) {
                if (error != nullptr) {
                    *error = "lock failed: " + std::string(std::strerror(errno));
                }
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                if (error != nullptr) *error = "lock timeout";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return true;
    }

  private:
    ScopedFd fd_;
};

[[nodiscard]] bool isValidUtf8(std::string_view input) noexcept {
    size_t index = 0;
    while (index < input.size()) {
        const unsigned char first = static_cast<unsigned char>(input[index]);
        if (first <= 0x7fU) {
            if (first == 0U) return false;
            ++index;
            continue;
        }
        size_t continuation = 0;
        uint32_t codePoint = 0;
        if ((first & 0xe0U) == 0xc0U) {
            continuation = 1;
            codePoint = first & 0x1fU;
            if (codePoint == 0U) return false;
        } else if ((first & 0xf0U) == 0xe0U) {
            continuation = 2;
            codePoint = first & 0x0fU;
        } else if ((first & 0xf8U) == 0xf0U) {
            continuation = 3;
            codePoint = first & 0x07U;
        } else {
            return false;
        }
        if (index + continuation >= input.size()) return false;
        for (size_t offset = 1; offset <= continuation; ++offset) {
            const unsigned char next =
                static_cast<unsigned char>(input[index + offset]);
            if ((next & 0xc0U) != 0x80U) return false;
            codePoint = (codePoint << 6U) | (next & 0x3fU);
        }
        if ((continuation == 1 && codePoint < 0x80U) ||
            (continuation == 2 && codePoint < 0x800U) ||
            (continuation == 3 && codePoint < 0x10000U) ||
            codePoint > 0x10ffffU ||
            (codePoint >= 0xd800U && codePoint <= 0xdfffU)) {
            return false;
        }
        index += continuation + 1;
    }
    return true;
}

[[nodiscard]] bool isSafeNamespace(std::string_view value) noexcept {
    if (value.empty() || value.size() > 128 || value == "." || value == ".." ||
        !isValidUtf8(value)) {
        return false;
    }
    return std::all_of(value.begin(), value.end(), [](char character) {
        return (character >= 'a' && character <= 'z') ||
               (character >= 'A' && character <= 'Z') ||
               (character >= '0' && character <= '9') ||
               character == '-' || character == '_' || character == '.';
    });
}

[[nodiscard]] bool isSafePayloadPath(std::string_view value) noexcept {
    if (!isValidUtf8(value) || value.size() > 1024 ||
        value.find('\\') != std::string_view::npos ||
        !isSafeRelativeAssetPath(value)) {
        return false;
    }
    const std::filesystem::path path{std::string(value)};
    const std::string normalized = path.lexically_normal().generic_string();
    if (normalized != value || normalized == kManifestFile ||
        normalized == kCompleteFile) {
        return false;
    }
    const std::string first = (*path.begin()).string();
    return !first.starts_with(kTemporaryPrefix) &&
           !first.starts_with(kCorruptPrefix) && first != kLocksDirectory;
}

[[nodiscard]] bool isNonEmptyIdentityString(std::string_view value) noexcept {
    return !value.empty() && value.size() <= 1024 && isValidUtf8(value);
}

[[nodiscard]] Json sourceIdentityJson(const EffectSourceIdentity& source) {
    Json includes = Json::array();
    for (const auto& include : source.orderedIncludes) {
        includes.push_back({
            {"logicalPath", include.logicalPath},
            {"sha256", include.sha256},
        });
    }
    return {
        {"schema", source.schema},
        {"primarySourceHash", source.primarySourceHash},
        {"orderedIncludes", std::move(includes)},
        {"closureHash", source.closureHash},
    };
}

[[nodiscard]] Json identityJson(const DerivedEffectVariantIdentity& identity) {
    return {
        {"schema", kDerivedEffectCacheIdentitySchema},
        {"optimizerKeySchema", identity.optimizerKeySchema},
        {"cacheNamespace", identity.cacheNamespace},
        {"registrySha256", identity.registrySha256},
        {"candidateId", identity.candidateId},
        {"candidateRecipeVersion", identity.candidateRecipeVersion},
        {"sourceIdentity", sourceIdentityJson(identity.sourceIdentity)},
        {"comboPropertyClass", identity.comboPropertyClass},
        {"inputFormat", identity.inputFormat},
        {"outputFormat", identity.outputFormat},
        {"colorDomain", identity.colorDomain},
        {"alphaDomain", identity.alphaDomain},
        {"logicalExtentBucket", identity.logicalExtentBucket},
        {"physicalExtentBucket", identity.physicalExtentBucket},
        {"gpuFamily", identity.gpuFamily},
        {"osCompilerClass", identity.osCompilerClass},
        {"loweringAbi", identity.loweringAbi},
        {"shaderCompilerAbi", identity.shaderCompilerAbi},
        {"qualityGateVersion", identity.qualityGateVersion},
    };
}

[[nodiscard]] bool validateIdentity(
    const DerivedEffectVariantIdentity& identity,
    const DerivedCacheConfig& config,
    std::string* error) {
    if (identity.optimizerKeySchema != kEffectOptimizerKeySchema) {
        if (error != nullptr) *error = "unknown optimizer key schema";
        return false;
    }
    if (!isSafeNamespace(identity.cacheNamespace) ||
        identity.cacheNamespace != config.cacheNamespace) {
        if (error != nullptr) *error = "cache namespace mismatch";
        return false;
    }
    if (!isLowercaseSha256(identity.registrySha256) ||
        identity.sourceIdentity.schema != kEffectSourceClosureSchema ||
        !isLowercaseSha256(identity.sourceIdentity.primarySourceHash) ||
        !isLowercaseSha256(identity.sourceIdentity.closureHash)) {
        if (error != nullptr) *error = "invalid hash identity";
        return false;
    }
    const std::array<std::string_view, 15> strings = {
        identity.candidateId,
        identity.candidateRecipeVersion,
        identity.comboPropertyClass,
        identity.inputFormat,
        identity.outputFormat,
        identity.colorDomain,
        identity.alphaDomain,
        identity.logicalExtentBucket,
        identity.physicalExtentBucket,
        identity.gpuFamily,
        identity.osCompilerClass,
        identity.loweringAbi,
        identity.shaderCompilerAbi,
        identity.qualityGateVersion,
        identity.optimizerKeySchema,
    };
    if (!std::all_of(strings.begin(), strings.end(), isNonEmptyIdentityString)) {
        if (error != nullptr) *error = "empty or invalid identity field";
        return false;
    }
    std::set<std::string> paths;
    for (const auto& include : identity.sourceIdentity.orderedIncludes) {
        if (!isSafePayloadPath(include.logicalPath) ||
            !isLowercaseSha256(include.sha256) ||
            !paths.insert(include.logicalPath).second) {
            if (error != nullptr) *error = "invalid include identity";
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool exactFields(
    const Json& value,
    std::initializer_list<std::string_view> fields) {
    if (!value.is_object() || value.size() != fields.size()) return false;
    return std::all_of(fields.begin(), fields.end(), [&](std::string_view field) {
        return value.contains(std::string(field));
    });
}

[[nodiscard]] bool ensureDirectory(
    const std::filesystem::path& path,
    std::string* error) {
    std::error_code ec;
    const auto status = std::filesystem::symlink_status(path, ec);
    if (!ec && std::filesystem::exists(status)) {
        if (std::filesystem::is_symlink(status) ||
            !std::filesystem::is_directory(status)) {
            if (error != nullptr) *error = "cache component is not a real directory";
            return false;
        }
        return true;
    }
    ec.clear();
    if (!std::filesystem::create_directories(path, ec) && ec) {
        if (error != nullptr) *error = "create directory failed: " + ec.message();
        return false;
    }
    ec.clear();
    const auto created = std::filesystem::symlink_status(path, ec);
    if (ec || std::filesystem::is_symlink(created) ||
        !std::filesystem::is_directory(created)) {
        if (error != nullptr) *error = "created cache directory validation failed";
        return false;
    }
    return true;
}

[[nodiscard]] bool ensureCacheRoot(
    const DerivedCacheConfig& config,
    std::filesystem::path* namespacePath,
    std::string* error) {
    if (config.root.empty() || !isSafeNamespace(config.cacheNamespace) ||
        !isSafeNamespace(config.managedNamespacePrefix) ||
        config.limits.maxFiles == 0 || config.limits.maxEntries == 0 ||
        config.limits.maxEntryBytes == 0 || config.limits.maxTotalBytes == 0 ||
        config.limits.maxFileBytes == 0 || config.lockTimeout.count() <= 0 ||
        config.limits.maxFileBytes > config.limits.maxEntryBytes ||
        config.limits.maxEntryBytes > config.limits.maxTotalBytes) {
        if (error != nullptr) *error = "invalid cache configuration";
        return false;
    }
    if (!ensureDirectory(config.root, error)) return false;
    *namespacePath = config.root / config.cacheNamespace;
    if (!ensureDirectory(*namespacePath, error)) return false;
    const auto locks = *namespacePath / kLocksDirectory;
    return ensureDirectory(locks, error);
}

[[nodiscard]] bool consumeBudget(
    WriteBudget* budget,
    size_t amount,
    std::string* error) {
    if (!budget->remaining.has_value()) return true;
    const uint64_t converted = static_cast<uint64_t>(amount);
    if (converted > *budget->remaining) {
        if (error != nullptr) *error = "injected disk full";
        return false;
    }
    *budget->remaining -= converted;
    return true;
}

[[nodiscard]] bool writeDurableFile(
    const std::filesystem::path& path,
    std::string_view bytes,
    WriteBudget* budget,
    std::string* error) {
    if (!consumeBudget(budget, bytes.size(), error)) return false;
    const int descriptor = ::open(
        path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (descriptor < 0) {
        if (error != nullptr) {
            *error = "create file failed: " + std::string(std::strerror(errno));
        }
        return false;
    }
    ScopedFd fd(descriptor);
    size_t offset = 0;
    while (offset < bytes.size()) {
        const size_t remaining = bytes.size() - offset;
        const size_t chunk = std::min(
            remaining,
            static_cast<size_t>(std::numeric_limits<ssize_t>::max()));
        const ssize_t count = ::write(fd.get(), bytes.data() + offset, chunk);
        if (count < 0) {
            if (errno == EINTR) continue;
            if (error != nullptr) {
                *error = "write failed: " + std::string(std::strerror(errno));
            }
            return false;
        }
        if (count == 0) {
            if (error != nullptr) *error = "write returned zero";
            return false;
        }
        offset += static_cast<size_t>(count);
    }
    if (::fsync(fd.get()) != 0) {
        if (error != nullptr) {
            *error = "file fsync failed: " + std::string(std::strerror(errno));
        }
        return false;
    }
    return true;
}

[[nodiscard]] bool fsyncDirectory(
    const std::filesystem::path& path,
    std::string* error) {
    const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY);
    if (descriptor < 0) {
        if (error != nullptr) {
            *error = "open directory failed: " + std::string(std::strerror(errno));
        }
        return false;
    }
    ScopedFd fd(descriptor);
    if (::fsync(fd.get()) != 0) {
        if (error != nullptr) {
            *error = "directory fsync failed: " + std::string(std::strerror(errno));
        }
        return false;
    }
    return true;
}

[[nodiscard]] bool readRegularFile(
    const std::filesystem::path& path,
    uint64_t maximumBytes,
    std::string* bytes,
    std::string* error) {
    const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (descriptor < 0) {
        if (error != nullptr) {
            *error = "open file failed: " + std::string(std::strerror(errno));
        }
        return false;
    }
    ScopedFd fd(descriptor);
    struct stat metadata {};
    if (::fstat(fd.get(), &metadata) != 0 || !S_ISREG(metadata.st_mode) ||
        metadata.st_size < 0 ||
        static_cast<uint64_t>(metadata.st_size) > maximumBytes) {
        if (error != nullptr) *error = "file type or size invalid";
        return false;
    }
    const size_t size = static_cast<size_t>(metadata.st_size);
    bytes->assign(size, '\0');
    size_t offset = 0;
    while (offset < size) {
        const ssize_t count = ::read(fd.get(), bytes->data() + offset, size - offset);
        if (count < 0) {
            if (errno == EINTR) continue;
            if (error != nullptr) {
                *error = "read failed: " + std::string(std::strerror(errno));
            }
            return false;
        }
        if (count == 0) {
            if (error != nullptr) *error = "unexpected end of file";
            return false;
        }
        offset += static_cast<size_t>(count);
    }
    return true;
}

[[nodiscard]] std::string uniqueSuffix(std::string_view seed) {
    static std::atomic<uint64_t> sequence{0};
    const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
    const uint64_t serial = sequence.fetch_add(1, std::memory_order_relaxed);
    const std::string material = std::string(seed) + ":" +
        std::to_string(static_cast<long long>(::getpid())) + ":" +
        std::to_string(ticks) + ":" + std::to_string(serial);
    return sha256Bytes(material).substr(0, 20);
}

[[nodiscard]] bool createNestedPayloadDirectories(
    const std::filesystem::path& temporary,
    const std::filesystem::path& relativeParent,
    std::vector<std::filesystem::path>* created,
    std::string* error) {
    std::filesystem::path current = temporary;
    for (const auto& component : relativeParent) {
        current /= component;
        std::error_code ec;
        const auto status = std::filesystem::symlink_status(current, ec);
        if (!ec && std::filesystem::exists(status)) {
            if (std::filesystem::is_symlink(status) ||
                !std::filesystem::is_directory(status)) {
                if (error != nullptr) *error = "payload parent is not a directory";
                return false;
            }
            continue;
        }
        ec.clear();
        if (!std::filesystem::create_directory(current, ec) || ec) {
            if (error != nullptr) *error = "create payload directory failed: " + ec.message();
            return false;
        }
        created->push_back(current);
    }
    return true;
}

[[nodiscard]] Json buildManifestCore(
    const DerivedEffectVariantIdentity& identity,
    const std::vector<DerivedEffectPayload>& files,
    const Json& passPlan) {
    Json entries = Json::array();
    for (const auto& file : files) {
        entries.push_back({
            {"path", file.logicalPath},
            {"sha256", sha256Bytes(file.bytes)},
            {"bytes", file.bytes.size()},
        });
    }
    return {
        {"schema", kDerivedEffectVariantSchema},
        {"candidateId", identity.candidateId},
        {"recipeVersion", identity.candidateRecipeVersion},
        {"inputIdentity", identityJson(identity)},
        {"files", std::move(entries)},
        {"passPlan", passPlan},
    };
}

[[nodiscard]] bool validateBuildOutput(
    const DerivedEffectBuildOutput& output,
    const DerivedCacheConfig& config,
    std::vector<DerivedEffectPayload>* sortedFiles,
    Json* passPlan,
    FallbackReason* reason,
    std::string* error) {
    if (output.files.empty()) {
        if (reason != nullptr) *reason = FallbackReason::LoweringOutputInvalid;
        if (error != nullptr) *error = "payload set is empty";
        return false;
    }
    if (output.files.size() > config.limits.maxFiles) {
        if (reason != nullptr) *reason = FallbackReason::ResourceLimit;
        if (error != nullptr) *error = "payload file count outside limits";
        return false;
    }
    try {
        *passPlan = Json::parse(output.passPlanJson);
    } catch (const std::exception& exception) {
        if (reason != nullptr) *reason = FallbackReason::LoweringOutputInvalid;
        if (error != nullptr) *error = "pass plan JSON invalid: " + std::string(exception.what());
        return false;
    }
    if (!passPlan->is_object()) {
        if (reason != nullptr) *reason = FallbackReason::LoweringOutputInvalid;
        if (error != nullptr) *error = "pass plan must be an object";
        return false;
    }
    *sortedFiles = output.files;
    std::sort(sortedFiles->begin(), sortedFiles->end(), [](const auto& left, const auto& right) {
        return left.logicalPath < right.logicalPath;
    });
    uint64_t total = 0;
    std::string previous;
    for (const auto& file : *sortedFiles) {
        const uint64_t bytes = static_cast<uint64_t>(file.bytes.size());
        if (!isSafePayloadPath(file.logicalPath) ||
            (!previous.empty() && previous == file.logicalPath)) {
            if (reason != nullptr) *reason = FallbackReason::LoweringOutputInvalid;
            if (error != nullptr) *error = "invalid or duplicate payload path";
            return false;
        }
        if (bytes > config.limits.maxFileBytes ||
            total > config.limits.maxEntryBytes - bytes) {
            if (reason != nullptr) *reason = FallbackReason::ResourceLimit;
            if (error != nullptr) *error = "payload exceeds resource limits";
            return false;
        }
        total += bytes;
        previous = file.logicalPath;
    }
    return true;
}

[[nodiscard]] uint64_t treeBytes(
    const std::filesystem::path& root,
    bool* valid,
    std::string* error) {
    uint64_t total = 0;
    *valid = true;
    std::error_code ec;
    std::filesystem::recursive_directory_iterator iterator(
        root, std::filesystem::directory_options::none, ec);
    const std::filesystem::recursive_directory_iterator end;
    if (ec) {
        *valid = false;
        if (error != nullptr) *error = "entry enumeration failed: " + ec.message();
        return 0;
    }
    for (; iterator != end; iterator.increment(ec)) {
        if (ec) {
            *valid = false;
            if (error != nullptr) *error = "entry enumeration failed: " + ec.message();
            return 0;
        }
        const auto status = iterator->symlink_status(ec);
        if (ec || std::filesystem::is_symlink(status)) {
            *valid = false;
            if (error != nullptr) *error = "entry contains symlink";
            return 0;
        }
        if (std::filesystem::is_regular_file(status)) {
            const uintmax_t size = iterator->file_size(ec);
            if (ec || size > std::numeric_limits<uint64_t>::max() - total) {
                *valid = false;
                if (error != nullptr) *error = "entry size overflow";
                return 0;
            }
            total += static_cast<uint64_t>(size);
        } else if (!std::filesystem::is_directory(status)) {
            *valid = false;
            if (error != nullptr) *error = "entry contains unsupported file type";
            return 0;
        }
    }
    return total;
}

[[nodiscard]] Inspection inspectEntry(
    const DerivedCacheConfig& config,
    const std::filesystem::path& namespacePath,
    const DerivedEffectVariantIdentity& expectedIdentity,
    const std::string& key) {
    Inspection result;
    const auto entry = namespacePath / key;
    std::error_code ec;
    const auto status = std::filesystem::symlink_status(entry, ec);
    if (ec && ec != std::errc::no_such_file_or_directory) {
        result.kind = Inspection::Kind::IoFailure;
        result.detail = "entry status failed: " + ec.message();
        return result;
    }
    if (ec || !std::filesystem::exists(status)) {
        result.kind = Inspection::Kind::Miss;
        return result;
    }
    if (std::filesystem::is_symlink(status) ||
        !std::filesystem::is_directory(status)) {
        result.kind = Inspection::Kind::Corrupt;
        result.detail = "entry is not a real directory";
        return result;
    }

    std::string marker;
    std::string error;
    if (!readRegularFile(entry / kCompleteFile, 128, &marker, &error) ||
        marker.size() != 65 || marker.back() != '\n' ||
        !isLowercaseSha256(std::string_view(marker).substr(0, 64))) {
        result.kind = Inspection::Kind::Corrupt;
        result.detail = "COMPLETE marker invalid: " + error;
        return result;
    }
    std::string manifestBytes;
    if (!readRegularFile(
            entry / kManifestFile, kMaximumManifestBytes, &manifestBytes, &error)) {
        result.kind = Inspection::Kind::Corrupt;
        result.detail = "manifest unreadable: " + error;
        return result;
    }
    if (sha256Bytes(manifestBytes) != std::string_view(marker).substr(0, 64)) {
        result.kind = Inspection::Kind::Corrupt;
        result.detail = "manifest marker hash mismatch";
        return result;
    }

    Json manifest;
    try {
        manifest = Json::parse(manifestBytes);
    } catch (const std::exception& exception) {
        result.kind = Inspection::Kind::Corrupt;
        result.detail = "manifest JSON invalid: " + std::string(exception.what());
        return result;
    }
    if (!exactFields(manifest, {
            "schema", "candidateId", "recipeVersion", "inputIdentity",
            "files", "passPlan", "manifestSha256"}) ||
        !manifest["schema"].is_string() ||
        manifest["schema"].get<std::string>() != kDerivedEffectVariantSchema ||
        !manifest["candidateId"].is_string() ||
        manifest["candidateId"].get<std::string>() != expectedIdentity.candidateId ||
        !manifest["recipeVersion"].is_string() ||
        manifest["recipeVersion"].get<std::string>() !=
            expectedIdentity.candidateRecipeVersion ||
        !manifest["inputIdentity"].is_object() ||
        manifest["inputIdentity"].dump() != identityJson(expectedIdentity).dump() ||
        !manifest["files"].is_array() || !manifest["passPlan"].is_object() ||
        !manifest["manifestSha256"].is_string() ||
        !isLowercaseSha256(manifest["manifestSha256"].get<std::string>())) {
        result.kind = Inspection::Kind::Corrupt;
        result.detail = "manifest contract mismatch";
        return result;
    }
    Json core = manifest;
    const std::string declaredManifestSha = core["manifestSha256"].get<std::string>();
    core.erase("manifestSha256");
    if (sha256Bytes(core.dump()) != declaredManifestSha) {
        result.kind = Inspection::Kind::Corrupt;
        result.detail = "manifest canonical hash mismatch";
        return result;
    }
    if (manifest["files"].empty() ||
        manifest["files"].size() > config.limits.maxFiles) {
        result.kind = Inspection::Kind::Corrupt;
        result.detail = "manifest file count invalid";
        return result;
    }

    DerivedEffectVariant variant;
    variant.identity = expectedIdentity;
    variant.cacheKey = key;
    variant.manifestSha256 = declaredManifestSha;
    variant.passPlanJson = manifest["passPlan"].dump();
    variant.entryPath = entry;
    std::set<std::string> expectedFiles{
        std::string(kManifestFile), std::string(kCompleteFile)};
    std::string previous;
    uint64_t totalPayloadBytes = 0;
    for (const auto& file : manifest["files"]) {
        if (!exactFields(file, {"path", "sha256", "bytes"}) ||
            !file["path"].is_string() || !file["sha256"].is_string() ||
            !(file["bytes"].is_number_unsigned() || file["bytes"].is_number_integer())) {
            result.kind = Inspection::Kind::Corrupt;
            result.detail = "manifest payload record invalid";
            return result;
        }
        const std::string logicalPath = file["path"].get<std::string>();
        const std::string declaredSha = file["sha256"].get<std::string>();
        uint64_t declaredBytes = 0;
        try {
            declaredBytes = file["bytes"].get<uint64_t>();
        } catch (const std::exception&) {
            result.kind = Inspection::Kind::Corrupt;
            result.detail = "manifest payload byte count invalid";
            return result;
        }
        if (!isSafePayloadPath(logicalPath) || !isLowercaseSha256(declaredSha) ||
            (!previous.empty() && logicalPath <= previous) ||
            declaredBytes > config.limits.maxFileBytes ||
            totalPayloadBytes > config.limits.maxEntryBytes - std::min(
                config.limits.maxEntryBytes, declaredBytes)) {
            result.kind = Inspection::Kind::Corrupt;
            result.detail = "manifest payload constraints invalid";
            return result;
        }
        std::string payload;
        if (!readRegularFile(entry / logicalPath, declaredBytes, &payload, &error) ||
            payload.size() != declaredBytes || sha256Bytes(payload) != declaredSha) {
            result.kind = Inspection::Kind::Corrupt;
            result.detail = "payload validation failed: " + logicalPath;
            return result;
        }
        totalPayloadBytes += declaredBytes;
        previous = logicalPath;
        expectedFiles.insert(logicalPath);
        variant.files.push_back({.logicalPath = logicalPath, .bytes = std::move(payload)});
    }

    std::filesystem::recursive_directory_iterator iterator(
        entry, std::filesystem::directory_options::none, ec);
    const std::filesystem::recursive_directory_iterator end;
    if (ec) {
        result.kind = Inspection::Kind::Corrupt;
        result.detail = "entry enumeration failed";
        return result;
    }
    for (; iterator != end; iterator.increment(ec)) {
        if (ec) {
            result.kind = Inspection::Kind::Corrupt;
            result.detail = "entry enumeration failed";
            return result;
        }
        const auto itemStatus = iterator->symlink_status(ec);
        if (ec || std::filesystem::is_symlink(itemStatus)) {
            result.kind = Inspection::Kind::Corrupt;
            result.detail = "entry symlink rejected";
            return result;
        }
        if (std::filesystem::is_regular_file(itemStatus)) {
            const std::string relative =
                std::filesystem::relative(iterator->path(), entry, ec).generic_string();
            if (ec || !expectedFiles.contains(relative)) {
                result.kind = Inspection::Kind::Corrupt;
                result.detail = "unexpected entry file";
                return result;
            }
        } else if (!std::filesystem::is_directory(itemStatus)) {
            result.kind = Inspection::Kind::Corrupt;
            result.detail = "unsupported entry file type";
            return result;
        }
    }

    bool validTree = false;
    const uint64_t bytes = treeBytes(entry, &validTree, &error);
    if (!validTree || bytes > config.limits.maxEntryBytes) {
        result.kind = Inspection::Kind::Corrupt;
        result.detail = "entry size invalid: " + error;
        return result;
    }
    std::filesystem::last_write_time(
        entry, std::filesystem::file_time_type::clock::now(), ec);
    result.kind = Inspection::Kind::Hit;
    result.variant = std::move(variant);
    return result;
}

[[nodiscard]] bool quarantineCorruptEntry(
    const std::filesystem::path& namespacePath,
    const std::string& key,
    std::string* error) {
    const auto entry = namespacePath / key;
    const auto quarantine = namespacePath /
        (std::string(kCorruptPrefix) + key + "-" + uniqueSuffix(key));
    std::error_code ec;
    std::filesystem::rename(entry, quarantine, ec);
    if (ec) {
        if (error != nullptr) *error = "quarantine rename failed: " + ec.message();
        return false;
    }
    std::filesystem::remove_all(quarantine, ec);
    if (ec && error != nullptr) {
        *error = "quarantine cleanup deferred: " + ec.message();
    }
    return true;
}

[[nodiscard]] PublishResult publishEntry(
    const DerivedCacheConfig& config,
    const std::filesystem::path& namespacePath,
    const DerivedEffectVariantIdentity& identity,
    const std::string& key,
    const DerivedEffectBuildOutput& output,
    const DerivedCacheFailureInjection& injection) {
    PublishResult result;
    if (injection.denyWrites) {
        result.detail = "injected permission denied";
        return result;
    }
    std::vector<DerivedEffectPayload> files;
    Json passPlan;
    if (!validateBuildOutput(
            output, config, &files, &passPlan, &result.reason, &result.detail)) {
        return result;
    }
    const Json core = buildManifestCore(identity, files, passPlan);
    Json manifest = core;
    manifest["manifestSha256"] = sha256Bytes(core.dump());
    const std::string manifestBytes = manifest.dump(2) + "\n";
    const std::string marker = sha256Bytes(manifestBytes) + "\n";
    uint64_t estimated = static_cast<uint64_t>(manifestBytes.size() + marker.size());
    for (const auto& file : files) {
        const uint64_t bytes = static_cast<uint64_t>(file.bytes.size());
        if (estimated > config.limits.maxEntryBytes - std::min(
                config.limits.maxEntryBytes, bytes)) {
            result.reason = FallbackReason::ResourceLimit;
            result.detail = "entry exceeds size limit";
            return result;
        }
        estimated += bytes;
    }
    if (estimated > config.limits.maxEntryBytes) {
        result.reason = FallbackReason::ResourceLimit;
        result.detail = "entry exceeds size limit";
        return result;
    }
    std::error_code ec;
    const auto space = std::filesystem::space(namespacePath, ec);
    if (ec || space.available < estimated ||
        space.available - estimated < config.limits.minFreeBytes) {
        result.detail = ec ? "free space query failed: " + ec.message()
                           : "insufficient free space";
        return result;
    }

    const auto temporary = namespacePath /
        (std::string(kTemporaryPrefix) + key + "-" + uniqueSuffix(key));
    if (!std::filesystem::create_directory(temporary, ec) || ec) {
        result.detail = "temporary directory creation failed: " + ec.message();
        return result;
    }
    auto cleanup = [&]() {
        std::error_code cleanupError;
        std::filesystem::remove_all(temporary, cleanupError);
    };
    auto interrupt = [&](DerivedCacheCrashStage stage) {
        if (injection.crashStage == stage) {
            result.interrupted = true;
            result.detail = "injected interruption";
            return true;
        }
        return false;
    };
    if (interrupt(DerivedCacheCrashStage::AfterTemporaryDirectory)) return result;

    WriteBudget budget{.remaining = injection.failAfterBytes};
    std::vector<std::filesystem::path> createdDirectories;
    for (const auto& file : files) {
        const std::filesystem::path relative(file.logicalPath);
        if (!createNestedPayloadDirectories(
                temporary, relative.parent_path(), &createdDirectories, &result.detail) ||
            !writeDurableFile(temporary / relative, file.bytes, &budget, &result.detail)) {
            cleanup();
            return result;
        }
    }
    for (auto iterator = createdDirectories.rbegin();
         iterator != createdDirectories.rend(); ++iterator) {
        if (!fsyncDirectory(*iterator, &result.detail)) {
            cleanup();
            return result;
        }
    }
    if (interrupt(DerivedCacheCrashStage::AfterPayloadFiles)) return result;
    if (!writeDurableFile(
            temporary / kManifestFile, manifestBytes, &budget, &result.detail)) {
        cleanup();
        return result;
    }
    if (interrupt(DerivedCacheCrashStage::AfterManifest)) return result;
    if (!writeDurableFile(
            temporary / kCompleteFile, marker, &budget, &result.detail)) {
        cleanup();
        return result;
    }
    if (interrupt(DerivedCacheCrashStage::AfterCompleteMarker)) return result;
    if (!fsyncDirectory(temporary, &result.detail)) {
        cleanup();
        return result;
    }
    if (interrupt(DerivedCacheCrashStage::BeforeAtomicRename)) return result;
    const auto entry = namespacePath / key;
    std::filesystem::rename(temporary, entry, ec);
    if (ec) {
        cleanup();
        result.detail = "atomic publish rename failed: " + ec.message();
        return result;
    }
    if (!fsyncDirectory(namespacePath, &result.detail)) {
        // The entry is complete and hash-valid even if durability reporting failed.
        // Return fallback so the caller never relies on an unconfirmed publish.
        return result;
    }
    result.published = true;
    result.reason = FallbackReason::None;
    return result;
}

struct PruneEntry {
    std::filesystem::path path;
    std::string key;
    std::filesystem::file_time_type lastUse;
    uint64_t bytes = 0;
};

[[nodiscard]] bool pruneEntries(
    const DerivedCacheConfig& config,
    const std::filesystem::path& namespacePath,
    std::string_view protectedKey,
    std::atomic<uint64_t>* prunedEntries,
    std::atomic<uint64_t>* prunedBytes,
    std::atomic<uint64_t>* cleanupFailures,
    std::string* error) {
    std::vector<PruneEntry> entries;
    uint64_t total = 0;
    std::error_code ec;
    std::filesystem::directory_iterator iterator(namespacePath, ec);
    const std::filesystem::directory_iterator end;
    if (ec) {
        if (error != nullptr) *error = "cache enumeration failed: " + ec.message();
        return false;
    }
    for (; iterator != end; iterator.increment(ec)) {
        if (ec) {
            if (error != nullptr) *error = "cache enumeration failed: " + ec.message();
            return false;
        }
        const std::string name = iterator->path().filename().string();
        if (!isLowercaseSha256(name)) continue;
        const auto status = iterator->symlink_status(ec);
        if (ec || std::filesystem::is_symlink(status) ||
            !std::filesystem::is_directory(status)) {
            cleanupFailures->fetch_add(1, std::memory_order_relaxed);
            ec.clear();
            continue;
        }
        bool valid = false;
        std::string sizeError;
        const uint64_t bytes = treeBytes(iterator->path(), &valid, &sizeError);
        if (!valid || total > std::numeric_limits<uint64_t>::max() - bytes) {
            cleanupFailures->fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        const auto lastUse = std::filesystem::last_write_time(iterator->path(), ec);
        if (ec) {
            cleanupFailures->fetch_add(1, std::memory_order_relaxed);
            ec.clear();
            continue;
        }
        entries.push_back({
            .path = iterator->path(), .key = name, .lastUse = lastUse, .bytes = bytes});
        total += bytes;
    }
    std::sort(entries.begin(), entries.end(), [](const auto& left, const auto& right) {
        if (left.lastUse != right.lastUse) return left.lastUse < right.lastUse;
        return left.key < right.key;
    });
    size_t count = entries.size();
    for (const auto& entry : entries) {
        if (count <= config.limits.maxEntries && total <= config.limits.maxTotalBytes) {
            break;
        }
        if (entry.key == protectedKey) continue;
        std::filesystem::remove_all(entry.path, ec);
        if (ec) {
            cleanupFailures->fetch_add(1, std::memory_order_relaxed);
            if (error != nullptr && error->empty()) {
                *error = "cache prune failed: " + ec.message();
            }
            ec.clear();
            continue;
        }
        --count;
        total -= entry.bytes;
        prunedEntries->fetch_add(1, std::memory_order_relaxed);
        prunedBytes->fetch_add(entry.bytes, std::memory_order_relaxed);
    }
    return count <= config.limits.maxEntries && total <= config.limits.maxTotalBytes;
}

}  // namespace

std::string_view toString(DerivedCacheResolutionKind value) noexcept {
    switch (value) {
        case DerivedCacheResolutionKind::Hit: return "hit";
        case DerivedCacheResolutionKind::Published: return "published";
        case DerivedCacheResolutionKind::Rebuilt: return "rebuilt";
        case DerivedCacheResolutionKind::Fallback: return "fallback";
    }
    return "fallback";
}

std::string canonicalDerivedEffectIdentityJson(
    const DerivedEffectVariantIdentity& identity) {
    return identityJson(identity).dump();
}

std::string derivedEffectVariantCacheKey(
    const DerivedEffectVariantIdentity& identity) {
    return sha256Bytes(canonicalDerivedEffectIdentityJson(identity));
}

DerivedEffectVariantCache::DerivedEffectVariantCache(DerivedCacheConfig config)
    : config_(std::move(config)) {}

DerivedCacheResolution DerivedEffectVariantCache::lookup(
    const DerivedEffectVariantIdentity& identity) {
    std::lock_guard lock(operationMutex_);
    std::string detail;
    std::filesystem::path namespacePath;
    if (!validateIdentity(identity, config_, &detail)) {
        counters_.fallbacks.fetch_add(1, std::memory_order_relaxed);
        return {.reason = FallbackReason::RequestInvalid, .detail = std::move(detail)};
    }
    if (!ensureCacheRoot(config_, &namespacePath, &detail)) {
        counters_.fallbacks.fetch_add(1, std::memory_order_relaxed);
        return {.reason = FallbackReason::CacheIoFailure, .detail = std::move(detail)};
    }
    const std::string key = derivedEffectVariantCacheKey(identity);
    Inspection inspection = inspectEntry(config_, namespacePath, identity, key);
    switch (inspection.kind) {
        case Inspection::Kind::Hit:
            counters_.hits.fetch_add(1, std::memory_order_relaxed);
            return {
                .variant = std::move(inspection.variant),
                .kind = DerivedCacheResolutionKind::Hit,
                .reason = FallbackReason::None,
            };
        case Inspection::Kind::Miss:
            counters_.misses.fetch_add(1, std::memory_order_relaxed);
            return {.reason = FallbackReason::CacheMiss};
        case Inspection::Kind::Corrupt:
            counters_.corruptEntries.fetch_add(1, std::memory_order_relaxed);
            counters_.fallbacks.fetch_add(1, std::memory_order_relaxed);
            return {
                .reason = FallbackReason::CacheCorrupt,
                .detail = std::move(inspection.detail),
                .corruptEntryObserved = true,
            };
        case Inspection::Kind::IoFailure:
            counters_.fallbacks.fetch_add(1, std::memory_order_relaxed);
            return {
                .reason = FallbackReason::CacheIoFailure,
                .detail = std::move(inspection.detail),
            };
    }
    counters_.fallbacks.fetch_add(1, std::memory_order_relaxed);
    return {.reason = FallbackReason::CacheIoFailure, .detail = "invalid inspection state"};
}

DerivedCacheResolution DerivedEffectVariantCache::resolve(
    const DerivedEffectVariantIdentity& identity,
    const DerivedEffectBuilder& builder,
    const DerivedCacheFailureInjection& injection) {
    std::lock_guard lock(operationMutex_);
    DerivedCacheResolution result;
    std::string detail;
    std::filesystem::path namespacePath;
    if (!builder || !validateIdentity(identity, config_, &detail)) {
        counters_.fallbacks.fetch_add(1, std::memory_order_relaxed);
        result.reason = FallbackReason::RequestInvalid;
        result.detail = detail.empty() ? "builder missing" : std::move(detail);
        return result;
    }
    if (!ensureCacheRoot(config_, &namespacePath, &detail)) {
        counters_.fallbacks.fetch_add(1, std::memory_order_relaxed);
        result.reason = FallbackReason::CacheIoFailure;
        result.detail = std::move(detail);
        return result;
    }
    const std::string key = derivedEffectVariantCacheKey(identity);
    Inspection first = inspectEntry(config_, namespacePath, identity, key);
    if (first.kind == Inspection::Kind::Hit) {
        counters_.hits.fetch_add(1, std::memory_order_relaxed);
        result.variant = std::move(first.variant);
        result.kind = DerivedCacheResolutionKind::Hit;
        result.reason = FallbackReason::None;
        return result;
    }
    if (first.kind == Inspection::Kind::IoFailure) {
        counters_.fallbacks.fetch_add(1, std::memory_order_relaxed);
        result.reason = FallbackReason::CacheIoFailure;
        result.detail = std::move(first.detail);
        return result;
    }
    const bool initiallyCorrupt = first.kind == Inspection::Kind::Corrupt;
    result.corruptEntryObserved = initiallyCorrupt;
    if (initiallyCorrupt) {
        counters_.corruptEntries.fetch_add(1, std::memory_order_relaxed);
    } else {
        counters_.misses.fetch_add(1, std::memory_order_relaxed);
    }

    ScopedFileLock fileLock;
    const auto lockPath = namespacePath / kLocksDirectory / (key + ".lock");
    if (!fileLock.acquire(lockPath, config_.lockTimeout, &detail)) {
        counters_.fallbacks.fetch_add(1, std::memory_order_relaxed);
        if (detail == "lock timeout") {
            counters_.lockTimeouts.fetch_add(1, std::memory_order_relaxed);
        }
        result.reason = FallbackReason::CacheIoFailure;
        result.detail = std::move(detail);
        return result;
    }

    Inspection locked = inspectEntry(config_, namespacePath, identity, key);
    if (locked.kind == Inspection::Kind::Hit) {
        counters_.hits.fetch_add(1, std::memory_order_relaxed);
        result.variant = std::move(locked.variant);
        result.kind = DerivedCacheResolutionKind::Hit;
        result.reason = FallbackReason::None;
        return result;
    }
    if (locked.kind == Inspection::Kind::IoFailure) {
        counters_.fallbacks.fetch_add(1, std::memory_order_relaxed);
        result.reason = FallbackReason::CacheIoFailure;
        result.detail = std::move(locked.detail);
        return result;
    }
    const bool rebuild = locked.kind == Inspection::Kind::Corrupt;
    if (rebuild) {
        result.corruptEntryObserved = true;
        if (!initiallyCorrupt) {
            counters_.corruptEntries.fetch_add(1, std::memory_order_relaxed);
        }
        if (!quarantineCorruptEntry(namespacePath, key, &detail)) {
            counters_.fallbacks.fetch_add(1, std::memory_order_relaxed);
            result.reason = FallbackReason::CacheCorrupt;
            result.detail = std::move(detail);
            return result;
        }
        counters_.rebuilds.fetch_add(1, std::memory_order_relaxed);
    }

    result.buildAttempted = true;
    std::string buildError;
    std::optional<DerivedEffectBuildOutput> output = builder(&buildError);
    if (!output.has_value()) {
        counters_.fallbacks.fetch_add(1, std::memory_order_relaxed);
        result.reason = FallbackReason::LoweringOutputInvalid;
        result.detail = buildError.empty() ? "builder returned no output" : std::move(buildError);
        return result;
    }
    PublishResult published = publishEntry(
        config_, namespacePath, identity, key, *output, injection);
    if (!published.published) {
        counters_.fallbacks.fetch_add(1, std::memory_order_relaxed);
        result.reason = published.reason;
        result.detail = std::move(published.detail);
        return result;
    }
    Inspection verified = inspectEntry(config_, namespacePath, identity, key);
    if (verified.kind != Inspection::Kind::Hit) {
        counters_.fallbacks.fetch_add(1, std::memory_order_relaxed);
        result.reason = verified.kind == Inspection::Kind::Corrupt
            ? FallbackReason::CacheCorrupt : FallbackReason::CacheIoFailure;
        result.detail = verified.detail.empty()
            ? "published entry failed verification" : std::move(verified.detail);
        return result;
    }
    counters_.publishes.fetch_add(1, std::memory_order_relaxed);
    result.variant = std::move(verified.variant);
    result.kind = rebuild ? DerivedCacheResolutionKind::Rebuilt
                          : DerivedCacheResolutionKind::Published;
    result.reason = FallbackReason::None;

    std::string pruneError;
    if (!pruneEntries(
            config_, namespacePath, key, &counters_.prunedEntries,
            &counters_.prunedBytes, &counters_.cleanupFailures, &pruneError)) {
        counters_.cleanupFailures.fetch_add(1, std::memory_order_relaxed);
    }
    return result;
}

bool DerivedEffectVariantCache::prune(std::string* error) {
    std::lock_guard lock(operationMutex_);
    std::filesystem::path namespacePath;
    if (!ensureCacheRoot(config_, &namespacePath, error)) return false;
    return pruneEntries(
        config_, namespacePath, {}, &counters_.prunedEntries,
        &counters_.prunedBytes, &counters_.cleanupFailures, error);
}

bool DerivedEffectVariantCache::cleanupOldNamespaces(std::string* error) {
    std::lock_guard lock(operationMutex_);
    std::filesystem::path namespacePath;
    if (!ensureCacheRoot(config_, &namespacePath, error)) return false;
    bool success = true;
    std::error_code ec;
    std::filesystem::directory_iterator iterator(config_.root, ec);
    const std::filesystem::directory_iterator end;
    if (ec) {
        if (error != nullptr) *error = "namespace enumeration failed: " + ec.message();
        return false;
    }
    for (; iterator != end; iterator.increment(ec)) {
        if (ec) {
            if (error != nullptr) *error = "namespace enumeration failed: " + ec.message();
            return false;
        }
        const std::string name = iterator->path().filename().string();
        if (name == config_.cacheNamespace ||
            !name.starts_with(config_.managedNamespacePrefix)) {
            continue;
        }
        const auto status = iterator->symlink_status(ec);
        if (ec || std::filesystem::is_symlink(status) ||
            !std::filesystem::is_directory(status)) {
            success = false;
            counters_.cleanupFailures.fetch_add(1, std::memory_order_relaxed);
            ec.clear();
            continue;
        }
        std::filesystem::remove_all(iterator->path(), ec);
        if (ec) {
            success = false;
            counters_.cleanupFailures.fetch_add(1, std::memory_order_relaxed);
            if (error != nullptr && error->empty()) {
                *error = "old namespace cleanup failed: " + ec.message();
            }
            ec.clear();
        }
    }
    return success;
}

bool DerivedEffectVariantCache::cleanupStaleTemporaryEntries(
    std::chrono::seconds minimumAge,
    std::string* error) {
    std::lock_guard lock(operationMutex_);
    std::filesystem::path namespacePath;
    if (!ensureCacheRoot(config_, &namespacePath, error)) return false;
    bool success = true;
    const auto now = std::filesystem::file_time_type::clock::now();
    std::error_code ec;
    std::filesystem::directory_iterator iterator(namespacePath, ec);
    const std::filesystem::directory_iterator end;
    if (ec) {
        if (error != nullptr) *error = "temporary enumeration failed: " + ec.message();
        return false;
    }
    for (; iterator != end; iterator.increment(ec)) {
        if (ec) {
            if (error != nullptr) *error = "temporary enumeration failed: " + ec.message();
            return false;
        }
        const std::string name = iterator->path().filename().string();
        if (!name.starts_with(kTemporaryPrefix) &&
            !name.starts_with(kCorruptPrefix)) {
            continue;
        }
        const auto status = iterator->symlink_status(ec);
        if (ec || std::filesystem::is_symlink(status) ||
            !std::filesystem::is_directory(status)) {
            success = false;
            counters_.cleanupFailures.fetch_add(1, std::memory_order_relaxed);
            ec.clear();
            continue;
        }
        const auto modified = std::filesystem::last_write_time(iterator->path(), ec);
        if (ec) {
            success = false;
            counters_.cleanupFailures.fetch_add(1, std::memory_order_relaxed);
            ec.clear();
            continue;
        }
        if (now - modified < minimumAge) continue;
        std::filesystem::remove_all(iterator->path(), ec);
        if (ec) {
            success = false;
            counters_.cleanupFailures.fetch_add(1, std::memory_order_relaxed);
            if (error != nullptr && error->empty()) {
                *error = "temporary cleanup failed: " + ec.message();
            }
            ec.clear();
        }
    }
    return success;
}

DerivedCacheCounters DerivedEffectVariantCache::counters() const noexcept {
    return {
        .hits = counters_.hits.load(std::memory_order_relaxed),
        .misses = counters_.misses.load(std::memory_order_relaxed),
        .publishes = counters_.publishes.load(std::memory_order_relaxed),
        .rebuilds = counters_.rebuilds.load(std::memory_order_relaxed),
        .corruptEntries = counters_.corruptEntries.load(std::memory_order_relaxed),
        .fallbacks = counters_.fallbacks.load(std::memory_order_relaxed),
        .lockTimeouts = counters_.lockTimeouts.load(std::memory_order_relaxed),
        .prunedEntries = counters_.prunedEntries.load(std::memory_order_relaxed),
        .prunedBytes = counters_.prunedBytes.load(std::memory_order_relaxed),
        .cleanupFailures = counters_.cleanupFailures.load(std::memory_order_relaxed),
    };
}

std::string DerivedEffectVariantCache::countersJson() const {
    const DerivedCacheCounters snapshot = counters();
    return Json({
        {"schema", "scene_macos.effect-optimizer-cache-counters.v1"},
        {"hits", snapshot.hits},
        {"misses", snapshot.misses},
        {"publishes", snapshot.publishes},
        {"rebuilds", snapshot.rebuilds},
        {"corruptEntries", snapshot.corruptEntries},
        {"fallbacks", snapshot.fallbacks},
        {"lockTimeouts", snapshot.lockTimeouts},
        {"prunedEntries", snapshot.prunedEntries},
        {"prunedBytes", snapshot.prunedBytes},
        {"cleanupFailures", snapshot.cleanupFailures},
    }).dump();
}

}  // namespace SceneRuntime::EffectOptimization
