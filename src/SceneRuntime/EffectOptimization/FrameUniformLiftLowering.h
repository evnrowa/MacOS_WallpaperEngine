#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "EffectSourceIdentity.h"

namespace SceneRuntime::EffectOptimization {

inline constexpr std::string_view kFrameUniformLiftCandidateId =
    "ec1-frame-uniform-lift-gpu-v1";
inline constexpr std::string_view kFrameUniformLiftRecipeVersion =
    "frame-uniform-lift-gpu-v2";
inline constexpr std::string_view kFrameUniformLiftLoweringAbi =
    "scene-macos-frame-uniform-lift-abi-v2";
inline constexpr std::string_view kFrameUniformLiftInputShaderHash =
    "c04dee86fe4607c89de6a215feafd025c36ebc976b7f63de6af543d45f7d3f9f";
inline constexpr std::string_view kFrameUniformLiftOutputShaderHash =
    "a975e419d232783d0e6b43adde293b0a4a7f61ff53edd47cdc666a5cd56e6c01";
inline constexpr std::string_view kFrameUniformLiftInputEffectHash =
    "f334b3cdd07a394b25ca440dc568437f9688039611068fa1e216a0960724b3d6";
inline constexpr std::string_view kFrameUniformLiftCommonIncludePath = "common.h";
inline constexpr std::string_view kFrameUniformLiftCommonIncludeHash =
    "acf56edaeca256e6d40b4fc29ababe1f9742197300c418589137911bc8f82ed1";
inline constexpr std::string_view kFrameUniformLiftSourceClosureHash =
    "e995708206c4083eb39797ac09c17ac34cee74f18f8ae807cd22e6a932a733a2";
inline constexpr std::string_view kFrameUniformLiftStateTarget =
    "_rt_WEFrameLiftBlobState";
inline constexpr std::string_view kFrameUniformLiftStateFormat = "rgba32f";
inline constexpr uint32_t kFrameUniformLiftStateWidth = 80;
inline constexpr uint32_t kFrameUniformLiftStateHeight = 1;
inline constexpr uint32_t kFrameUniformLiftTextureSlot = 1;
inline constexpr uint32_t kFrameUniformLiftExactActiveSphereCount = 33;

struct FrameUniformLiftResourceLimits {
    size_t maximumPasses = 64;
    size_t maximumDependencies = 256;
    size_t maximumFramebuffers = 64;
    size_t maximumFragmentTextureBindings = 16;
    size_t maximumFragmentUniformVectors = 256;
    uint64_t maximumDerivedBytes = 32ULL * 1024ULL * 1024ULL;
};

struct FrameUniformLiftRequest {
    std::string candidateId;
    std::string recipeVersion;
    std::string comboPropertyClass;
    std::string effectLogicalPath;
    std::string effectBytes;
    std::string shaderLogicalPath;
    std::string shaderBytes;
    EffectSourceIdentity sourceIdentity;
    uint32_t activeSphereCount = 0;
    std::vector<std::string> existingAssetPaths;
    std::vector<std::string> existingRenderTargetNames;
    std::vector<uint32_t> occupiedTextureSlots;
    FrameUniformLiftResourceLimits resourceLimits;
};

struct FrameUniformLiftDerivedFile {
    std::string logicalPath;
    std::string bytes;

    bool operator==(const FrameUniformLiftDerivedFile&) const = default;
};

struct FrameUniformLiftDerivedVariant {
    std::vector<FrameUniformLiftDerivedFile> files;
    std::string passPlanJson;
    std::string loweringManifestJson;
};

struct FrameUniformLiftLoweringResult {
    std::optional<FrameUniformLiftDerivedVariant> variant;
    FallbackReason reason = FallbackReason::LoweringPreconditionFailed;
    std::string detail;

    [[nodiscard]] explicit operator bool() const noexcept {
        return variant.has_value();
    }
};

[[nodiscard]] FrameUniformLiftLoweringResult lowerFrameUniformLift(
    const FrameUniformLiftRequest& request);

}  // namespace SceneRuntime::EffectOptimization
