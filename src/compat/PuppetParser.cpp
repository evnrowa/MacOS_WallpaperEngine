#include "WallpaperEngine/Data/Parsers/PuppetParser.h"
#include "WallpaperEngine/Assets/AssetLocator.h"
#include "WallpaperEngine/Data/Model/Project.h"
#include "WallpaperEngine/Logging/Log.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <glm/gtc/constants.hpp>

using namespace WallpaperEngine::Data::Parsers;
using namespace WallpaperEngine::Data::Model;

namespace {
constexpr size_t kBinarySectionHeaderSize = 9; // "MDLx000n" + '\0'
constexpr size_t kMatrixBytes = 64;
constexpr size_t kAnimationSampleBytes = sizeof(float) * 9;

static bool readU32At(const std::string& data, size_t offset, uint32_t& out) {
    if (offset + sizeof(uint32_t) > data.size()) return false;
    std::memcpy(&out, data.data() + offset, sizeof(uint32_t));
    return true;
}

static bool readU64At(const std::string& data, size_t offset, uint64_t& out) {
    if (offset + sizeof(uint64_t) > data.size()) return false;
    std::memcpy(&out, data.data() + offset, sizeof(uint64_t));
    return true;
}

static bool readI32At(const std::string& data, size_t offset, int32_t& out) {
    if (offset + sizeof(int32_t) > data.size()) return false;
    std::memcpy(&out, data.data() + offset, sizeof(int32_t));
    return true;
}

static bool readF32At(const std::string& data, size_t offset, float& out) {
    if (offset + sizeof(float) > data.size()) return false;
    std::memcpy(&out, data.data() + offset, sizeof(float));
    return true;
}

static std::string readCStringAt(const std::string& data, size_t& cursor, size_t limit) {
    const size_t start = cursor;
    while (cursor < limit && data[cursor] != '\0') {
        ++cursor;
    }
    std::string value = data.substr(start, cursor - start);
    if (cursor < limit && data[cursor] == '\0') {
        ++cursor;
    }
    return value;
}

static float normalizeAlphaValue(float value) {
    if (value > 1.0f && value <= 100.0f) {
        value /= 100.0f;
    }
    return std::clamp(value, 0.0f, 1.0f);
}

static bool readMetadataBool(const JSON& metadata, const char* key, bool fallback) {
    const auto it = metadata.find(key);
    if (it == metadata.end()) return fallback;
    if (it->is_boolean()) return it->get<bool>();
    if (it->is_number_integer()) return it->get<int>() != 0;
    return fallback;
}

static float readMetadataFloat(const JSON& metadata, const char* key, float fallback) {
    const auto it = metadata.find(key);
    if (it == metadata.end() || !it->is_number()) return fallback;
    const float value = it->get<float>();
    return std::isfinite(value) ? value : fallback;
}

static glm::vec3 readMetadataVec3(const JSON& metadata,
                                  const char* key,
                                  const glm::vec3& fallback) {
    const auto it = metadata.find(key);
    if (it == metadata.end()) return fallback;
    if (it->is_string()) {
        glm::vec3 value = fallback;
        if (std::sscanf(it->get_ref<const std::string&>().c_str(), "%f %f %f",
                        &value.x, &value.y, &value.z) == 3 &&
            std::isfinite(value.x) && std::isfinite(value.y) &&
            std::isfinite(value.z)) {
            return value;
        }
    } else if (it->is_array() && it->size() >= 3 &&
               (*it)[0].is_number() && (*it)[1].is_number() &&
               (*it)[2].is_number()) {
        const glm::vec3 value((*it)[0].get<float>(), (*it)[1].get<float>(),
                              (*it)[2].get<float>());
        if (std::isfinite(value.x) && std::isfinite(value.y) &&
            std::isfinite(value.z)) {
            return value;
        }
    }
    return fallback;
}

static void parseBonePhysicsMetadata(const JSON& metadata, PuppetBonePhysics& physics) {
    physics.springEnabled = readMetadataBool(metadata, "se", physics.springEnabled);
    physics.rigidEnabled = readMetadataBool(metadata, "re", physics.rigidEnabled);
    physics.rotationEnabled = readMetadataBool(metadata, "r", physics.rotationEnabled);
    physics.translationEnabled = readMetadataBool(metadata, "t", physics.translationEnabled);
    physics.gravityEnabled = readMetadataBool(metadata, "ge", physics.gravityEnabled);
    physics.limitRotation = readMetadataBool(metadata, "la", physics.limitRotation);
    physics.limitTorque = readMetadataBool(metadata, "lt", physics.limitTorque);
    physics.rotationAxes = glm::bvec3(
        readMetadataBool(metadata, "rax", physics.rotationAxes.x),
        readMetadataBool(metadata, "ray", physics.rotationAxes.y),
        readMetadataBool(metadata, "raz", physics.rotationAxes.z));
    physics.translationAxes = glm::bvec3(
        readMetadataBool(metadata, "tax", physics.translationAxes.x),
        readMetadataBool(metadata, "tay", physics.translationAxes.y),
        readMetadataBool(metadata, "taz", physics.translationAxes.z));
    physics.gravityDirection = readMetadataVec3(metadata, "gd", physics.gravityDirection);
    physics.minRotation = readMetadataVec3(metadata, "lamin", physics.minRotation);
    physics.maxRotation = readMetadataVec3(metadata, "lamax", physics.maxRotation);
    physics.tipPosition = readMetadataVec3(metadata, "tp", physics.tipPosition);
    physics.rotationalStiffness = readMetadataFloat(metadata, "rs", physics.rotationalStiffness);
    physics.rotationalFriction = readMetadataFloat(metadata, "rf", physics.rotationalFriction);
    physics.rotationalInertia = readMetadataFloat(metadata, "ri", physics.rotationalInertia);
    physics.translationalStiffness = readMetadataFloat(metadata, "ts", physics.translationalStiffness);
    physics.translationalFriction = readMetadataFloat(metadata, "tf", physics.translationalFriction);
    physics.translationalInertia = readMetadataFloat(metadata, "ti", physics.translationalInertia);
    physics.maxTranslation = readMetadataFloat(metadata, "tm", physics.maxTranslation);
    physics.maxTorque = readMetadataFloat(metadata, "ltmax", physics.maxTorque);
    physics.tipMass = readMetadataFloat(metadata, "m", physics.tipMass);
    physics.tipSize = readMetadataFloat(metadata, "s", physics.tipSize);
}

static size_t findBinarySection(const std::string& content, const char tag[5]) {
    size_t cursor = 0;
    while ((cursor = content.find(tag, cursor)) != std::string::npos) {
        if (cursor + kBinarySectionHeaderSize <= content.size() &&
            content[cursor + 8] == '\0') {
            bool versionDigits = true;
            for (size_t i = 4; i < 8; ++i) {
                const unsigned char c = static_cast<unsigned char>(content[cursor + i]);
                if (!std::isdigit(c)) {
                    versionDigits = false;
                    break;
                }
            }
            if (versionDigits) return cursor;
        }
        ++cursor;
    }
    return std::string::npos;
}

static bool looksLikeBoneHeader(const std::string& content, size_t cursor, uint32_t boneCount) {
    int32_t entryType = 0;
    int32_t parent = -1;
    int32_t matrixBytes = 0;
    if (!readI32At(content, cursor, entryType) ||
        !readI32At(content, cursor + 4, parent) ||
        !readI32At(content, cursor + 8, matrixBytes)) {
        return false;
    }

    if (entryType < 0 || entryType > 8) return false;
    if (parent < -1 || parent >= static_cast<int32_t>(boneCount)) return false;
    if (matrixBytes < static_cast<int32_t>(kMatrixBytes) || matrixBytes > 0x1000) return false;
    return true;
}

// MDLS0002/MDLS0004 use two record spellings in real workshop assets:
//
//   [padding] entryType,parent,matrixBytes,matrix,metadata
//   boneName\0 entryType,parent,matrixBytes,matrix,metadata
//
// The second form may be used for every bone (lost_in_view) or start part-way
// through the section (Arona).  Treat the optional name as part of the record
// grammar instead of guessing from a wallpaper/version.  The following header
// remains the validation anchor, so arbitrary bytes cannot silently shift the
// matrix stream.
static bool consumeBoneRecordPrefix(const std::string& content,
                                    size_t& cursor,
                                    size_t sectionEnd,
                                    uint32_t boneCount,
                                    std::string& boneName) {
    boneName.clear();

    while (cursor < sectionEnd && content[cursor] == '\0' &&
           !looksLikeBoneHeader(content, cursor, boneCount)) {
        ++cursor;
    }
    if (looksLikeBoneHeader(content, cursor, boneCount)) return true;

    const size_t nameStart = cursor;
    while (cursor < sectionEnd && content[cursor] != '\0') {
        const unsigned char c = static_cast<unsigned char>(content[cursor]);
        if (c < 0x20 || cursor - nameStart >= 1024) return false;
        ++cursor;
    }
    if (cursor == nameStart || cursor >= sectionEnd) return false;

    boneName = content.substr(nameStart, cursor - nameStart);
    ++cursor;
    while (cursor < sectionEnd && content[cursor] == '\0' &&
           !looksLikeBoneHeader(content, cursor, boneCount)) {
        ++cursor;
    }
    return looksLikeBoneHeader(content, cursor, boneCount);
}

static bool looksLikeAnimationHeader(const std::string& content, size_t cursor, uint32_t maxBoneCount) {
    uint32_t animationId = 0;
    uint32_t reserved = 0;
    if (!readU32At(content, cursor, animationId) ||
        !readU32At(content, cursor + 4, reserved)) {
        return false;
    }
    if (animationId == 0 || reserved != 0) return false;

    size_t nameCursor = cursor + 8;
    std::string name = readCStringAt(content, nameCursor, content.size());
    std::string mode = readCStringAt(content, nameCursor, content.size());
    if (name.empty() || mode.empty()) return false;

    float fps = 0.0f;
    uint32_t frameCount = 0;
    uint32_t reserved0 = 0;
    uint32_t boneBlockCount = 0;
    uint32_t reserved1 = 0;
    if (!readF32At(content, nameCursor, fps) ||
        !readU32At(content, nameCursor + 4, frameCount) ||
        !readU32At(content, nameCursor + 8, reserved0) ||
        !readU32At(content, nameCursor + 12, boneBlockCount) ||
        !readU32At(content, nameCursor + 16, reserved1)) {
        return false;
    }

    if (fps <= 0.0f || fps > 240.0f) return false;
    if (frameCount == 0 || frameCount > 100000) return false;
    if (boneBlockCount > maxBoneCount + 4) return false;
    return true;
}

static bool parseBinaryMDLS(const std::string& content, PuppetData& puppet, size_t mdlsOffset, size_t mdlaOffset) {
    const size_t sectionEnd = std::min(mdlaOffset, content.size());
    if (mdlsOffset + kBinarySectionHeaderSize + 8 > sectionEnd) return false;

    uint32_t nextSectionOffset = 0;
    uint32_t boneCount = 0;
    if (!readU32At(content, mdlsOffset + kBinarySectionHeaderSize, nextSectionOffset) ||
        !readU32At(content, mdlsOffset + kBinarySectionHeaderSize + 4, boneCount)) {
        return false;
    }

    size_t cursor = mdlsOffset + kBinarySectionHeaderSize + 8;
    puppet.bones.clear();
    puppet.bones.reserve(boneCount);

    for (uint32_t boneIndex = 0; boneIndex < boneCount; ++boneIndex) {
        std::string serializedBoneName;
        if (!consumeBoneRecordPrefix(content, cursor, sectionEnd, boneCount,
                                     serializedBoneName)) {
            return false;
        }

        int32_t entryType = 0;
        int32_t parent = -1;
        int32_t matrixBytes = 0;
        if (!readI32At(content, cursor, entryType) ||
            !readI32At(content, cursor + 4, parent) ||
            !readI32At(content, cursor + 8, matrixBytes)) {
            return false;
        }
        if (matrixBytes < static_cast<int32_t>(kMatrixBytes) || cursor + 12 + static_cast<size_t>(matrixBytes) > sectionEnd) {
            return false;
        }

        const size_t matrixOffset = cursor + 12;
        float matrix[16] = {};
        for (int i = 0; i < 16; ++i) {
            if (!readF32At(content, matrixOffset + i * sizeof(float), matrix[i])) return false;
        }

        size_t nameCursor = matrixOffset + static_cast<size_t>(matrixBytes);
        const std::string metadata = readCStringAt(content, nameCursor, sectionEnd);
        while (nameCursor < sectionEnd &&
               content[nameCursor] == '\0' &&
               !looksLikeBoneHeader(content, nameCursor, boneCount)) {
            ++nameCursor;
        }

        PuppetBone bone;
        bone.id = static_cast<int>(boneIndex);
        if (!serializedBoneName.empty()) {
            bone.name = std::move(serializedBoneName);
        } else if (!metadata.empty() && metadata.front() != '{') {
            bone.name = metadata;
        } else {
            bone.name = "bone" + std::to_string(boneIndex);
        }
        bone.parent = parent;
        bone.localTransform3D = glm::mat4(1.0f);
        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                bone.localTransform3D[col][row] = matrix[col * 4 + row];
            }
        }
        bone.hasLocalTransform3D = true;
        bone.position = glm::vec2(matrix[12], matrix[13]);
        bone.positionZ = matrix[14];
        bone.rotation = std::atan2(matrix[1], matrix[0]);
        bone.scale = glm::vec2(std::sqrt(matrix[0] * matrix[0] + matrix[1] * matrix[1] + matrix[2] * matrix[2]),
                               std::sqrt(matrix[4] * matrix[4] + matrix[5] * matrix[5] + matrix[6] * matrix[6]));
        bone.scaleZ = std::sqrt(matrix[8] * matrix[8] + matrix[9] * matrix[9] + matrix[10] * matrix[10]);
        if (bone.scale.x == 0.0f) bone.scale.x = 1.0f;
        if (bone.scale.y == 0.0f) bone.scale.y = 1.0f;
        if (bone.scaleZ == 0.0f) bone.scaleZ = 1.0f;
        // MDLS uses T * Rz * Ry * Rx * S. Recover the two non-planar Euler
        // components for animation fallback/interpolation, while retaining
        // the exact matrix above as the authoritative rest/bind transform.
        const float r20 = matrix[2] / bone.scale.x;
        const float rotationY = std::asin(std::clamp(-r20, -1.0f, 1.0f));
        const float cosY = std::cos(rotationY);
        if (std::abs(cosY) > 1.0e-6f) {
            bone.rotationXY.x = std::atan2(matrix[6] / bone.scale.y,
                                           matrix[10] / bone.scaleZ);
            bone.rotationXY.y = rotationY;
        } else {
            bone.rotationXY.x = 0.0f;
            bone.rotationXY.y = rotationY;
        }
        if (!metadata.empty() && metadata.front() == '{') {
            try {
                const JSON meta = JSON::parse(metadata);
                const auto alphaIt = meta.find("a");
                if (alphaIt != meta.end() && alphaIt->is_number()) {
                    bone.alpha = normalizeAlphaValue(alphaIt->get<float>());
                }
                parseBonePhysicsMetadata(meta, bone.physics);
            } catch (...) {
                // Optional metadata; keep the default opaque alpha.
            }
        }
        puppet.bones.push_back(bone);

        cursor = nameCursor;
    }

    (void)nextSectionOffset;
    return !puppet.bones.empty();
}

static bool parseBinaryMDLA(const std::string& content, PuppetData& puppet, size_t mdlaOffset, size_t sectionEnd) {
    sectionEnd = std::min(sectionEnd, content.size());
    if (mdlaOffset + kBinarySectionHeaderSize + 8 > sectionEnd || puppet.bones.empty()) return false;

    uint32_t animationCount = 0;
    if (!readU32At(content, mdlaOffset + kBinarySectionHeaderSize + 4, animationCount) || animationCount == 0) {
        return false;
    }

    size_t cursor = mdlaOffset + kBinarySectionHeaderSize + 8;
    puppet.animations.clear();
    puppet.animationMetadata.clear();

    for (uint32_t animIndex = 0; animIndex < animationCount; ++animIndex) {
        uint32_t animationId = 0;
        uint32_t reserved = 0;
        if (cursor + 8 > sectionEnd ||
            !readU32At(content, cursor, animationId) ||
            !readU32At(content, cursor + 4, reserved)) {
            return !puppet.animations.empty();
        }
        cursor += 8;

        const std::string animationName = readCStringAt(content, cursor, sectionEnd);
        const std::string playbackMode = readCStringAt(content, cursor, sectionEnd);
        float fps = 30.0f;
        uint32_t frameCount = 0;
        uint32_t reserved0 = 0;
        uint32_t boneBlockCount = 0;
        uint32_t reserved1 = 0;
        if (cursor + 20 > sectionEnd ||
            !readF32At(content, cursor, fps) ||
            !readU32At(content, cursor + 4, frameCount) ||
            !readU32At(content, cursor + 8, reserved0) ||
            !readU32At(content, cursor + 12, boneBlockCount) ||
            !readU32At(content, cursor + 16, reserved1)) {
            return !puppet.animations.empty();
        }
        cursor += 20;

        // wallpaper64 constructs its animation-layer clock directly from the
        // MDLA header: frameDuration=1/fps and duration=frameCount/fps. Keep
        // that metadata alongside the playback mode instead of inferring a
        // duration from decoded storage. Normal clips carry frameCount+1 keys
        // so the final key can be the interpolation sentinel; truncated or
        // sparse storage must not become the owner of the playback clock.
        PuppetAnimationMeta meta;
        meta.animationId = static_cast<int>(animationId);
        meta.modeString = playbackMode;
        meta.fps = fps;
        meta.frameCount = frameCount;
        std::string lc;
        lc.reserve(playbackMode.size());
        for (char c : playbackMode) {
            lc.push_back(static_cast<char>(
                std::tolower(static_cast<unsigned char>(c))));
        }
        // Observed mode strings in WE puppets:
        //   "loop"   — sawtooth wrap (default)
        //   "mirror" — bounce/triangle wave
        //   "single" — clamp at end
        if (lc.find("mirror") != std::string::npos ||
            lc.find("ping") != std::string::npos ||
            lc.find("bounce") != std::string::npos) {
            meta.mode = PuppetPlaybackMode::PingPong;
        } else if (lc.find("once") != std::string::npos ||
                   lc.find("noloop") != std::string::npos ||
                   lc.find("clamp") != std::string::npos ||
                   lc.find("single") != std::string::npos) {
            meta.mode = PuppetPlaybackMode::Once;
        } else {
            meta.mode = PuppetPlaybackMode::Loop;
        }
        puppet.animationMetadata.push_back(std::move(meta));

        const uint32_t tracksToRead = std::min<uint32_t>(boneBlockCount, static_cast<uint32_t>(puppet.bones.size()));
        for (uint32_t boneIndex = 0; boneIndex < tracksToRead; ++boneIndex) {
            uint32_t blockBytes = 0;
            if (cursor + sizeof(uint32_t) > sectionEnd ||
                !readU32At(content, cursor, blockBytes)) {
                return !puppet.animations.empty();
            }
            while (blockBytes == 0) {
                cursor += 4;
                if (cursor + sizeof(uint32_t) > sectionEnd ||
                    !readU32At(content, cursor, blockBytes)) {
                    return !puppet.animations.empty();
                }
            }
            cursor += 4;
            if (blockBytes == 0 || (blockBytes % kAnimationSampleBytes) != 0) {
                return !puppet.animations.empty();
            }

            bool truncatedTrack = false;
            if (cursor + blockBytes > sectionEnd) {
                const size_t availableBytes = (cursor < sectionEnd) ? (sectionEnd - cursor) : 0;
                const size_t clampedBytes = availableBytes - (availableBytes % kAnimationSampleBytes);
                if (clampedBytes == 0) {
                    return !puppet.animations.empty();
                }
                sLog.error("PuppetParser: truncated MDLA track in animation '", animationName,
                           "' bone=", boneIndex, " declared=", blockBytes,
                           " available=", availableBytes, " using=", clampedBytes);
                blockBytes = static_cast<uint32_t>(clampedBytes);
                truncatedTrack = true;
            }

            BoneAnimation track;
            track.id = static_cast<int>(animationId);
            track.name = animationName.empty() ? ("animation" + std::to_string(animationId)) : animationName;
            track.boneId = static_cast<int>(boneIndex);

            const size_t sampleCount = blockBytes / kAnimationSampleBytes;
            track.keyframes.reserve(sampleCount);
            for (size_t sampleIndex = 0; sampleIndex < sampleCount; ++sampleIndex) {
                const size_t sampleOffset = cursor + sampleIndex * kAnimationSampleBytes;
                float values[9] = {};
                for (int i = 0; i < 9; ++i) {
                    if (!readF32At(content, sampleOffset + i * sizeof(float), values[i])) return false;
                }

                BoneKeyframe kf;
                kf.time = (fps > 0.0f) ? (static_cast<double>(sampleIndex) / static_cast<double>(fps)) : 0.0;
                kf.position = glm::vec2(values[0], values[1]);
                kf.positionZ = values[2];
                kf.rotationXY = glm::vec2(values[3], values[4]);
                kf.rotation = values[5];
                kf.scale = glm::vec2(values[6], values[7]);
                if (kf.scale.x == 0.0f) kf.scale.x = 1.0f;
                if (kf.scale.y == 0.0f) kf.scale.y = 1.0f;
                kf.scaleZ = (values[8] == 0.0f) ? 1.0f : values[8];
                track.keyframes.push_back(kf);
            }

            puppet.animations.push_back(std::move(track));
            cursor += blockBytes;
            if (truncatedTrack) {
                return !puppet.animations.empty();
            }
        }

        // Original .mdl animation sections can terminate each animation with one or
        // more zero dwords, followed by a single byte of padding before the next
        // animation header. Skip both forms conservatively.
        uint32_t zeroBlock = 0;
        while (cursor + sizeof(uint32_t) <= sectionEnd &&
               readU32At(content, cursor, zeroBlock) && zeroBlock == 0) {
            cursor += sizeof(uint32_t);
        }
        while ((cursor & 3u) != 0u && cursor < sectionEnd && content[cursor] == '\0') {
            ++cursor;
        }
        while (cursor < sectionEnd &&
               content[cursor] == '\0' &&
               !looksLikeAnimationHeader(content, cursor, static_cast<uint32_t>(puppet.bones.size()))) {
            ++cursor;
        }

        (void)reserved;
        (void)reserved0;
        (void)reserved1;
    }

    if (puppet.vertexWeights.empty() && !puppet.bones.empty()) {
        for (int i = 0; i < 4; ++i) {
            VertexWeight weight;
            weight.boneIndices[0] = 0;
            weight.weights[0] = 1.0f;
            puppet.vertexWeights.push_back(weight);
        }
    }

    return !puppet.animations.empty();
}

static bool parseBinaryMDAT(const std::string& content, PuppetData& puppet, size_t mdatOffset, size_t sectionEnd) {
    if (mdatOffset + kBinarySectionHeaderSize + 6 > sectionEnd) return false;

    uint32_t nextSectionOffset = 0;
    uint16_t attachmentCount = 0;
    if (!readU32At(content, mdatOffset + kBinarySectionHeaderSize, nextSectionOffset)) {
        return false;
    }
    std::memcpy(&attachmentCount, content.data() + mdatOffset + kBinarySectionHeaderSize + 4, sizeof(uint16_t));

    size_t cursor = mdatOffset + kBinarySectionHeaderSize + 6;
    puppet.attachments.clear();
    puppet.attachments.reserve(attachmentCount);

    for (uint16_t i = 0; i < attachmentCount; ++i) {
        if (cursor + sizeof(uint16_t) > sectionEnd) return false;

        uint16_t boneId = 0;
        std::memcpy(&boneId, content.data() + cursor, sizeof(uint16_t));
        cursor += sizeof(uint16_t);

        const std::string name = readCStringAt(content, cursor, sectionEnd);
        if (cursor + kMatrixBytes > sectionEnd) return false;

        float matrix[16] = {};
        for (int j = 0; j < 16; ++j) {
            if (!readF32At(content, cursor + j * sizeof(float), matrix[j])) return false;
        }
        cursor += kMatrixBytes;

        PuppetAttachment attachment;
        attachment.boneId = static_cast<int>(boneId);
        attachment.name = name;
        attachment.localTransform3D = glm::mat4(1.0f);
        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                attachment.localTransform3D[col][row] = matrix[col * 4 + row];
            }
        }
        attachment.localTransform = glm::mat3(1.0f);
        attachment.localTransform[0][0] = matrix[0];
        attachment.localTransform[0][1] = matrix[1];
        attachment.localTransform[1][0] = matrix[4];
        attachment.localTransform[1][1] = matrix[5];
        attachment.localTransform[2][0] = matrix[12];
        attachment.localTransform[2][1] = matrix[13];
        puppet.attachments.push_back(std::move(attachment));
    }

    (void)nextSectionOffset;
    return true;
}

// ── Mesh data parsing (vertex buffer + submesh indices) ──

// Attribute bit → byte size, in bitmask table order.
struct MeshAttrib { uint32_t mask; uint32_t size; };
static constexpr MeshAttrib kMeshAttribs[] = {
    {0x00000001, 12}, // 0  POSITION  float3
    {0x00010000, 16}, // 1  POSITION  float4
    {0x02000000, 12}, // 2  POSITION1 float3
    {0x00000002, 12}, // 3  NORMAL    float3
    {0x00000004, 16}, // 4  TANGENT   float4
    {0x00800000, 16}, // 5  BLENDINDICES uint4
    {0x01000000, 16}, // 6  BLENDWEIGHT  float4
    {0x00000008,  8}, // 7  TEXCOORD0 float2
    {0x00000010, 12}, // 8  TEXCOORD0 float3
    {0x00000020, 16}, // 9  TEXCOORD0 float4
    {0x00000040,  8}, // 10 TEXCOORD1 float2
    {0x00000080, 12}, // 11 TEXCOORD1 float3
    {0x00000100, 16}, // 12 TEXCOORD1 float4
    {0x00000200,  8}, // 13 TEXCOORD2 float2
    {0x00000400, 12}, // 14 TEXCOORD2 float3
    {0x00000800, 16}, // 15 TEXCOORD2 float4
    {0x00001000,  8}, // 16 TEXCOORD3 float2
    {0x00002000, 12}, // 17 TEXCOORD3 float3
    {0x00004000, 16}, // 18 TEXCOORD3 float4
    {0x04000000,  8}, // 19 TEXCOORD4 float2
    {0x08000000, 12}, // 20 TEXCOORD4 float3
    {0x10000000, 16}, // 21 TEXCOORD4 float4
    {0x20000000,  8}, // 22 TEXCOORD5 float2
    {0x40000000, 12}, // 23 TEXCOORD5 float3
    {0x80000000, 16}, // 24 TEXCOORD5 float4
    {0x00008000, 16}, // 25 COLOR     float4
};
static constexpr int kMeshAttribCount = sizeof(kMeshAttribs) / sizeof(kMeshAttribs[0]);

static bool decodeRawIndices(
    const std::string& content,
    size_t dataOffset,
    uint32_t dataSize,
    uint32_t vertexCount,
    std::vector<uint32_t>& out) {
    if (dataSize == 0 || dataOffset + dataSize > content.size()) return false;

    const auto decode = [&](size_t elementSize) -> bool {
        if ((dataSize % elementSize) != 0) return false;
        const uint32_t count = dataSize / static_cast<uint32_t>(elementSize);
        if (count < 3) return false;

        std::vector<uint32_t> decoded;
        decoded.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t index = 0;
            if (elementSize == sizeof(uint16_t)) {
                uint16_t index16 = 0;
                std::memcpy(&index16,
                            content.data() + dataOffset + i * elementSize,
                            sizeof(index16));
                index = index16;
            } else if (!readU32At(content, dataOffset + i * elementSize, index)) {
                return false;
            }
            if (index >= vertexCount) return false;
            decoded.push_back(index);
        }
        out = std::move(decoded);
        return true;
    };

    // Puppet meshes in the supported editor generations use 16-bit indices
    // whenever the vertex range permits it. Validate the whole buffer before
    // accepting that interpretation, then fall back to uint32.
    return decode(sizeof(uint16_t)) || decode(sizeof(uint32_t));
}

static bool parseBinaryMesh(const std::string& content, PuppetMesh& mesh, size_t mdlvOffset, size_t meshDataEnd) {
    // The MDLV header: null-terminated magic string, then header fields.
    size_t cursor = mdlvOffset;

    // Skip MDLV header string.
    while (cursor < content.size() && content[cursor] != '\0') ++cursor;
    if (cursor >= content.size()) return false;
    ++cursor; // skip '\0'

    // Header fields: unknown_count_1, string_count, mesh_count.
    uint32_t unknownCount1 = 0, stringCount = 0, meshCount = 0;
    if (!readU32At(content, cursor, unknownCount1)) return false; cursor += 4;
    if (!readU32At(content, cursor, stringCount)) return false;   cursor += 4;
    if (!readU32At(content, cursor, meshCount)) return false;     cursor += 4;

    if (meshCount == 0 || meshCount > 100) return false;

    // Parse only the first mesh (puppet images typically have one).
    // Skip material strings.
    for (uint32_t s = 0; s < stringCount; ++s) {
        while (cursor < meshDataEnd && content[cursor] != '\0') ++cursor;
        if (cursor >= meshDataEnd) return false;
        ++cursor;
    }

    // Mesh flags (version >= 4, we assume version 23).
    uint32_t flags = 0;
    if (!readU32At(content, cursor, flags)) return false; cursor += 4;
    if (flags & 2) cursor += 4; // extra_flags

    // Bounding box: 6 floats.
    if (cursor + 24 > meshDataEnd) return false;
    cursor += 24;

    // Format bitmask.
    uint32_t formatBitmask = 0;
    if (!readU32At(content, cursor, formatBitmask)) return false; cursor += 4;

    // Compute vertex stride and attribute offsets.
    uint32_t stride = 0;
    int posOffset = -1, normalOffset = -1, tangentOffset = -1, texCoordOffset = -1;
    int blendIdxOffset = -1, blendWtOffset = -1, colorOffset = -1;
    for (int i = 0; i < kMeshAttribCount; ++i) {
        if (!(formatBitmask & kMeshAttribs[i].mask)) continue;
        if (i == 0)  posOffset = (int)stride;       // POSITION float3
        if (i == 1)  posOffset = (int)stride;        // POSITION float4 (use xyz)
        if (i == 3)  normalOffset = (int)stride;     // NORMAL
        if (i == 4)  tangentOffset = (int)stride;    // TANGENT float4
        if (i == 5)  blendIdxOffset = (int)stride;   // BLENDINDICES
        if (i == 6)  blendWtOffset = (int)stride;    // BLENDWEIGHT
        if (i == 7)  texCoordOffset = (int)stride;   // TEXCOORD float2
        if (i == 8)  texCoordOffset = (int)stride;   // TEXCOORD float3 (use xy)
        if (i == 9)  texCoordOffset = (int)stride;   // TEXCOORD float4 (use xy)
        if (i == 25) colorOffset = (int)stride;      // COLOR float4
        stride += kMeshAttribs[i].size;
    }

    if (stride == 0 || posOffset < 0 || texCoordOffset < 0) return false;

    // Vertex data.
    uint32_t vertexDataSize = 0;
    if (!readU32At(content, cursor, vertexDataSize)) return false; cursor += 4;
    if (cursor + vertexDataSize > meshDataEnd || stride == 0) return false;

    const uint32_t vertexCount = vertexDataSize / stride;
    const size_t vertexStart = cursor;
    cursor += vertexDataSize;

    // Index data (raw buffer — may be used directly if no submeshes).
    uint32_t indexDataSize = 0;
    if (!readU32At(content, cursor, indexDataSize)) return false; cursor += 4;
    const size_t indexDataStart = cursor;
    cursor += indexDataSize;

    // MDLV carries the geometry's canonical triangle-list index stream in the
    // raw index buffer above. Consecutive triples are independent triangles;
    // adjacent pairs commonly repeat one edge in reverse order. Interpreting
    // this stream as a strip synthesizes bridge triangles between independent
    // atlas islands, which projects detached hair/halo pieces across puppet
    // faces (Arona is the clearest example).
    // The optional tail records submesh/material and
    // clipping-mask metadata; their small integer fields are not inline index
    // arrays. Treating those fields as indices reduced Amiya's eye meshes to a
    // single index even though their valid raw buffers contain 1596 and 717
    // indices respectively.
    if (!decodeRawIndices(content, indexDataStart, indexDataSize,
                          vertexCount, mesh.indices)) {
        return false;
    }
    mesh.topology = PuppetMesh::PrimitiveTopology::TriangleList;

    // Optional MDLV0023 auxiliary buffers and draw-partition palette.
    // The palette is not another index buffer: each 16-byte entry describes a
    // range in the canonical raw index array. Clipping metadata then references
    // those entries by palette index. Amiya is the canonical example:
    // right eye = 13 ranges with clip target #4 and mask sources #0/#1;
    // left eye  = 16 ranges with clip target #2 and mask sources #0/#1.
    if (cursor < meshDataEnd) {
        const uint8_t hasSecondBuffer = static_cast<uint8_t>(content[cursor++]);
        if (hasSecondBuffer) {
            uint32_t secondBufferKind = 0;
            uint32_t secondBufferSize = 0;
            if (!readU32At(content, cursor, secondBufferKind)) return false;
            cursor += 4;
            if (!readU32At(content, cursor, secondBufferSize)) return false;
            cursor += 4;
            if (cursor + secondBufferSize > meshDataEnd) return false;
            cursor += secondBufferSize;
            (void)secondBufferKind;
        }

        if (cursor >= meshDataEnd) return false;
        const uint8_t hasSubmeshPalette = static_cast<uint8_t>(content[cursor++]);
        if (hasSubmeshPalette) {
            uint32_t paletteSize = 0;
            if (!readU32At(content, cursor, paletteSize)) return false;
            cursor += 4;
            if (paletteSize == 0 || (paletteSize % 16u) != 0u ||
                cursor + paletteSize > meshDataEnd) {
                return false;
            }

            const uint32_t paletteCount = paletteSize / 16u;
            mesh.submeshes.reserve(paletteCount);
            uint32_t expectedOffset = 0;
            for (uint32_t i = 0; i < paletteCount; ++i) {
                PuppetMeshSubmesh submesh;
                if (!readU32At(content, cursor + 0, submesh.sourceId) ||
                    !readU32At(content, cursor + 4, submesh.sourceFlags) ||
                    !readU32At(content, cursor + 8, submesh.indexOffset) ||
                    !readU32At(content, cursor + 12, submesh.indexCount)) {
                    return false;
                }
                cursor += 16;
                if (submesh.indexOffset != expectedOffset ||
                    submesh.indexOffset + submesh.indexCount > mesh.indices.size()) {
                    return false;
                }
                expectedOffset += submesh.indexCount;
                mesh.submeshes.push_back(submesh);
            }
            if (expectedOffset != mesh.indices.size()) return false;
        }

        // Zero or more clipping descriptors. Each descriptor owns a mask
        // texture and one or more {target, mask-source-list} groups.
        if (cursor + 4 <= meshDataEnd) {
            uint32_t descriptorCount = 0;
            if (!readU32At(content, cursor, descriptorCount)) return false;
            cursor += 4;
            if (descriptorCount > 1024u) return false;
            for (uint32_t descriptor = 0; descriptor < descriptorCount; ++descriptor) {
                uint64_t sourceId = 0;
                if (!readU64At(content, cursor, sourceId)) return false;
                cursor += 8;
                const std::string maskTexture = readCStringAt(content, cursor, meshDataEnd);
                if (cursor > meshDataEnd || maskTexture.empty()) return false;

                uint32_t flags = 0;
                uint32_t groupCount = 0;
                if (!readU32At(content, cursor, flags) ||
                    !readU32At(content, cursor + 4, groupCount)) {
                    return false;
                }
                cursor += 8;
                if (groupCount == 0 || groupCount > 1024u) return false;

                for (uint32_t group = 0; group < groupCount; ++group) {
                    PuppetMeshClipGroup clip;
                    clip.sourceId = sourceId;
                    clip.maskTexture = maskTexture;
                    clip.flags = flags;
                    uint32_t sourceCount = 0;
                    if (!readU32At(content, cursor, clip.targetSubmeshIndex) ||
                        !readU32At(content, cursor + 4, sourceCount)) {
                        return false;
                    }
                    cursor += 8;
                    if (clip.targetSubmeshIndex >= mesh.submeshes.size() ||
                        sourceCount == 0 || sourceCount > mesh.submeshes.size() ||
                        cursor + static_cast<size_t>(sourceCount) * 4u > meshDataEnd) {
                        return false;
                    }
                    clip.maskSubmeshIndices.reserve(sourceCount);
                    for (uint32_t source = 0; source < sourceCount; ++source) {
                        uint32_t sourceSubmesh = 0;
                        if (!readU32At(content, cursor, sourceSubmesh)) return false;
                        cursor += 4;
                        if (sourceSubmesh >= mesh.submeshes.size()) return false;
                        clip.maskSubmeshIndices.push_back(sourceSubmesh);
                    }
                    mesh.clipGroups.push_back(std::move(clip));
                }
            }
        }

        // Unknown trailing bytes mean this parser no longer understands the
        // MDLV contract; fail closed instead of flattening submeshes again.
        if (cursor != meshDataEnd) return false;
    }

    if (mesh.submeshes.empty()) {
        mesh.submeshes.push_back(PuppetMeshSubmesh{
            .sourceId = 0,
            .sourceFlags = 0,
            .indexOffset = 0,
            .indexCount = static_cast<uint32_t>(mesh.indices.size()),
        });
    }

    // Read vertices.
    mesh.vertices.resize(vertexCount);
    const char* vbuf = content.data() + vertexStart;
    for (uint32_t v = 0; v < vertexCount; ++v) {
        const char* vptr = vbuf + v * stride;
        PuppetMeshVertex& mv = mesh.vertices[v];
        if (posOffset >= 0) {
            std::memcpy(&mv.position, vptr + posOffset, sizeof(float) * 3);
        }
        if (normalOffset >= 0) {
            std::memcpy(&mv.normal, vptr + normalOffset, sizeof(float) * 3);
        }
        if (tangentOffset >= 0) {
            std::memcpy(&mv.tangent, vptr + tangentOffset, sizeof(float) * 4);
        }
        if (texCoordOffset >= 0) {
            std::memcpy(&mv.texCoord, vptr + texCoordOffset, sizeof(float) * 2);
        }
        if (colorOffset >= 0) {
            std::memcpy(&mv.color, vptr + colorOffset, sizeof(float) * 4);
        }
        if (blendIdxOffset >= 0) {
            std::memcpy(mv.blendIndices, vptr + blendIdxOffset, sizeof(uint32_t) * 4);
        }
        if (blendWtOffset >= 0) {
            std::memcpy(mv.blendWeights, vptr + blendWtOffset, sizeof(float) * 4);
        }
    }

    mesh.valid = true;
    // Compute vertex bounds and store on the mesh for runtime use.
    {
        float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
        for (const auto& v : mesh.vertices) {
            minX = std::min(minX, v.position.x);
            minY = std::min(minY, v.position.y);
            maxX = std::max(maxX, v.position.x);
            maxY = std::max(maxY, v.position.y);
        }
        mesh.boundsMin = glm::vec2(minX, minY);
        mesh.boundsMax = glm::vec2(maxX, maxY);
        const float cx = (minX + maxX) * 0.5f;
        const float cy = (minY + maxY) * 0.5f;
        sLog.out("PuppetParser: parsed mesh with ", vertexCount, " vertices, ",
                 (int)mesh.indices.size(), " indices, stride=", stride,
                 " fmt=0x", std::hex, formatBitmask, std::dec,
                 " blendIdx=", (blendIdxOffset >= 0), " blendWt=", (blendWtOffset >= 0),
                 " bounds=(", minX, ",", minY, ")-(", maxX, ",", maxY, ")",
                 " center=(", cx, ",", cy, ")");
    }
    return true;
}

static PuppetDataUniquePtr loadBinaryPuppet(const std::string& content, const std::string& filename) {
    const size_t mdlvOffset = findBinarySection(content, "MDLV");
    const size_t mdlsOffset = findBinarySection(content, "MDLS");
    const size_t mdatOffset = findBinarySection(content, "MDAT");
    const size_t mdlaOffset = findBinarySection(content, "MDLA");
    if (mdlsOffset == std::string::npos) {
        sLog.error("PuppetParser: unsupported binary .mdl layout for ", filename);
        return nullptr;
    }
    const size_t mdlsSectionEnd =
        (mdlaOffset != std::string::npos && mdlsOffset < mdlaOffset) ? mdlaOffset : content.size();

    auto puppet = std::make_unique<PuppetData>();

    // Parse mesh vertex/index data from the MDLV section before MDLS.
    // Some packaged .mdl blobs have non-MDLV data before the model section;
    // Windows scans for the MDLV0023 section instead of assuming offset 0.
    if (mdlvOffset == std::string::npos || mdlvOffset > mdlsOffset ||
        !parseBinaryMesh(content, puppet->mesh, mdlvOffset, mdlsOffset)) {
        sLog.out("PuppetParser: mesh parsing skipped/failed for ", filename);
    }

    if (!parseBinaryMDLS(content, *puppet, mdlsOffset, mdlsSectionEnd)) {
        sLog.error("PuppetParser: failed to parse MDLS section for ", filename);
        return nullptr;
    }

    if (puppet->vertexWeights.empty() && !puppet->bones.empty()) {
        for (int i = 0; i < 4; ++i) {
            VertexWeight weight;
            weight.boneIndices[0] = 0;
            weight.weights[0] = 1.0f;
            puppet->vertexWeights.push_back(weight);
        }
    }

    if (mdatOffset != std::string::npos) {
        const size_t mdatSectionEnd =
            (mdlaOffset != std::string::npos && mdatOffset < mdlaOffset) ? mdlaOffset : content.size();
        if (!parseBinaryMDAT(content, *puppet, mdatOffset, mdatSectionEnd)) {
            sLog.error("PuppetParser: failed to parse MDAT section for ", filename);
            return nullptr;
        }
    }

    if (mdlaOffset != std::string::npos && mdlsOffset < mdlaOffset &&
        !parseBinaryMDLA(content, *puppet, mdlaOffset, content.size())) {
        sLog.error("PuppetParser: failed to parse MDLA section for ", filename);
        return nullptr;
    }

    puppet->sourceFilename = filename;
    sLog.out("Loaded binary puppet: ", filename,
             " (", puppet->bones.size(), " bones, ",
             puppet->animations.size(), " animation tracks, ",
             puppet->attachments.size(), " attachments)");
    // SCENE_PUPPET_ANIM_MODE_LOG=1 — dump per-animation playback mode.
    static const bool kAnimModeLog = []() {
        const char* s = ::getenv("SCENE_PUPPET_ANIM_MODE_LOG");
        return (s && s[0] == '1' && s[1] == '\0');
    }();
    if (kAnimModeLog) {
        for (const auto& meta : puppet->animationMetadata) {
            sLog.out("  animationId=", meta.animationId,
                     " mode='", meta.modeString, "'",
                     " resolved=", static_cast<int>(meta.mode));
        }
        for (const auto& anim : puppet->animations) {
            if (anim.keyframes.empty()) continue;
            // Per-track sample stats: duration + how the dominant channel moves
            // over time (first/mid/last position.y) to diagnose slow-motion vs
            // authored-slow tracks.
            const size_t n = anim.keyframes.size();
            const auto& f = anim.keyframes.front();
            const auto& m = anim.keyframes[n / 2];
            const auto& l = anim.keyframes.back();
            float minX = f.position.x, maxX = f.position.x;
            float minY = f.position.y, maxY = f.position.y;
            float minR = f.rotation, maxR = f.rotation;
            float minYAt = f.time;
            float minRAt = f.time, maxRAt = f.time;
            for (const auto& kf : anim.keyframes) {
                minX = std::min(minX, kf.position.x); maxX = std::max(maxX, kf.position.x);
                if (kf.position.y < minY) { minY = kf.position.y; minYAt = kf.time; }
                maxY = std::max(maxY, kf.position.y);
                if (kf.rotation < minR) { minR = kf.rotation; minRAt = kf.time; }
                if (kf.rotation > maxR) { maxR = kf.rotation; maxRAt = kf.time; }
            }
            sLog.out("  track anim=", anim.id, " bone=", anim.boneId,
                     " samples=", n,
                     " duration=", l.time,
                     " posY[f/m/l]=", f.position.y, "/", m.position.y, "/", l.position.y,
                     " posX[min/max]=", minX, "/", maxX,
                     " posY[min/max]=", minY, "/", maxY,
                     " minYAt=", minYAt,
                     " rot[f/m/l]=", f.rotation, "/", m.rotation, "/", l.rotation,
                     " rot[min@t/max@t]=", minR, "@", minRAt,
                     "/", maxR, "@", maxRAt);
        }
    }
    return puppet;
}
} // namespace

static PuppetDataUniquePtr loadPuppetFromAssetLocator(
    WallpaperEngine::Assets::AssetLocator& assets,
    const std::string& filename,
    const std::function<PuppetBone(const JSON&)>& parseBoneFn,
    const std::function<PuppetAttachment(const JSON&)>& parseAttachmentFn,
    const std::function<VertexWeight(const JSON&)>& parseVertexWeightFn,
    const std::function<BoneAnimation(const JSON&)>& parseAnimationFn) {
    try {
        std::string content = assets.readString(filename);
        if (findBinarySection(content, "MDLV") != std::string::npos &&
            findBinarySection(content, "MDLS") != std::string::npos) {
            return loadBinaryPuppet(content, filename);
        }
        JSON json = JSON::parse(content);
        if (!json.is_object()) {
            sLog.error("PuppetParser: expected object root for ", filename);
            return nullptr;
        }
        
        auto puppet = std::make_unique<PuppetData>();
        
        // 解析骨骼
        const auto bonesIt = json.find("bones");
        if (bonesIt != json.end() && bonesIt->is_array()) {
            for (const auto& boneJson : *bonesIt) {
                puppet->bones.push_back(parseBoneFn(boneJson));
            }
        }
        
        // 解析顶点权重
        const auto weightsIt = json.find("vertexWeights");
        if (weightsIt != json.end() && weightsIt->is_array()) {
            for (const auto& weightJson : *weightsIt) {
                puppet->vertexWeights.push_back(parseVertexWeightFn(weightJson));
            }
        }

        const auto attachmentsIt = json.find("attachments");
        if (attachmentsIt != json.end() && attachmentsIt->is_array()) {
            for (const auto& attachmentJson : *attachmentsIt) {
                puppet->attachments.push_back(parseAttachmentFn(attachmentJson));
            }
        }
        
        // 如果没有权重，创建默认权重（全部绑定到根骨骼）
        if (puppet->vertexWeights.empty() && !puppet->bones.empty()) {
            for (int i = 0; i < 4; i++) {
                VertexWeight weight;
                weight.boneIndices[0] = 0;  // 根骨骼
                weight.weights[0] = 1.0f;
                puppet->vertexWeights.push_back(weight);
            }
        }
        
        // 解析动画
        const auto animsIt = json.find("animations");
        if (animsIt != json.end() && animsIt->is_array()) {
            for (const auto& animJson : *animsIt) {
                puppet->animations.push_back(parseAnimationFn(animJson));
            }
        }
        
        sLog.out("Loaded puppet: ", filename, 
                 " (", puppet->bones.size(), " bones, ",
                 puppet->animations.size(), " animations, ",
                 puppet->attachments.size(), " attachments)");
        
        return puppet;
        
    } catch (const std::exception& e) {
        sLog.error("Failed to load puppet '", filename, "': ", e.what());
        return nullptr;
    }
}

PuppetDataUniquePtr PuppetParser::load(const Project& project, const std::string& filename) {
    return loadPuppetFromAssetLocator(
        *project.assetLocator,
        filename,
        [](const JSON& json) { return PuppetParser::parseBone(json); },
        [](const JSON& json) { return PuppetParser::parseAttachment(json); },
        [](const JSON& json) { return PuppetParser::parseVertexWeight(json); },
        [](const JSON& json) { return PuppetParser::parseAnimation(json); });
}

PuppetDataUniquePtr PuppetParser::load(WallpaperEngine::Assets::AssetLocator& assets, const std::string& filename) {
    return loadPuppetFromAssetLocator(
        assets,
        filename,
        [](const JSON& json) { return PuppetParser::parseBone(json); },
        [](const JSON& json) { return PuppetParser::parseAttachment(json); },
        [](const JSON& json) { return PuppetParser::parseVertexWeight(json); },
        [](const JSON& json) { return PuppetParser::parseAnimation(json); });
}

PuppetBone PuppetParser::parseBone(const JSON& json) {
    PuppetBone bone;
    if (!json.is_object()) return bone;
    
    bone.id = json.value("id", 0);
    bone.name = json.value("name", "bone");
    bone.parent = json.value("parent", -1);
    if (const auto rotScalarIt = json.find("rotation");
        rotScalarIt != json.end() && rotScalarIt->is_number()) {
        bone.rotation = rotScalarIt->get<float>();
    }
    if (const auto alphaIt = json.find("alpha"); alphaIt != json.end() && alphaIt->is_number()) {
        bone.alpha = normalizeAlphaValue(alphaIt->get<float>());
    } else if (const auto shortAlphaIt = json.find("a"); shortAlphaIt != json.end() && shortAlphaIt->is_number()) {
        bone.alpha = normalizeAlphaValue(shortAlphaIt->get<float>());
    }
    
    // 解析位置
    const auto posIt = json.find("position");
    if (posIt != json.end() && posIt->is_array() && posIt->size() >= 2) {
        bone.position.x = (*posIt)[0].get<float>();
        bone.position.y = (*posIt)[1].get<float>();
        if (posIt->size() >= 3) bone.positionZ = (*posIt)[2].get<float>();
    } else {
        bone.position = glm::vec2(0.0f);
    }

    if (const auto rotIt = json.find("rotation"); rotIt != json.end() && rotIt->is_array()) {
        if (rotIt->size() >= 1) bone.rotationXY.x = (*rotIt)[0].get<float>();
        if (rotIt->size() >= 2) bone.rotationXY.y = (*rotIt)[1].get<float>();
        if (rotIt->size() >= 3) bone.rotation = (*rotIt)[2].get<float>();
    }
    
    // 解析缩放
    const auto scaleIt = json.find("scale");
    if (scaleIt != json.end() && scaleIt->is_array() && scaleIt->size() >= 2) {
        bone.scale.x = (*scaleIt)[0].get<float>();
        bone.scale.y = (*scaleIt)[1].get<float>();
        if (scaleIt->size() >= 3) bone.scaleZ = (*scaleIt)[2].get<float>();
    } else {
        bone.scale = glm::vec2(1.0f);
    }
    
    return bone;
}

PuppetAttachment PuppetParser::parseAttachment(const JSON& json) {
    PuppetAttachment attachment;
    if (!json.is_object()) return attachment;

    attachment.boneId = json.value("bone", -1);
    attachment.name = json.value("name", std::string(""));

    glm::vec2 translation(0.0f);
    const auto posIt = json.find("position");
    if (posIt != json.end() && posIt->is_array() && posIt->size() >= 2) {
        translation.x = (*posIt)[0].get<float>();
        translation.y = (*posIt)[1].get<float>();
    }

    float rotation = json.value("rotation", 0.0f);
    glm::vec2 scale(1.0f);
    const auto scaleIt = json.find("scale");
    if (scaleIt != json.end() && scaleIt->is_array() && scaleIt->size() >= 2) {
        scale.x = (*scaleIt)[0].get<float>();
        scale.y = (*scaleIt)[1].get<float>();
    }

    const float c = std::cos(rotation);
    const float s = std::sin(rotation);
    attachment.localTransform = glm::mat3(1.0f);
    attachment.localTransform[0][0] = scale.x * c;
    attachment.localTransform[0][1] = scale.x * s;
    attachment.localTransform[1][0] = -scale.y * s;
    attachment.localTransform[1][1] = scale.y * c;
    attachment.localTransform[2][0] = translation.x;
    attachment.localTransform[2][1] = translation.y;
    attachment.localTransform3D = glm::mat4(1.0f);
    attachment.localTransform3D[0][0] = attachment.localTransform[0][0];
    attachment.localTransform3D[0][1] = attachment.localTransform[0][1];
    attachment.localTransform3D[1][0] = attachment.localTransform[1][0];
    attachment.localTransform3D[1][1] = attachment.localTransform[1][1];
    attachment.localTransform3D[3][0] = attachment.localTransform[2][0];
    attachment.localTransform3D[3][1] = attachment.localTransform[2][1];
    return attachment;
}

VertexWeight PuppetParser::parseVertexWeight(const JSON& json) {
    VertexWeight weight;
    if (!json.is_object()) return weight;
    
    // 解析骨骼索引
    const auto indicesIt = json.find("indices");
    if (indicesIt != json.end() && indicesIt->is_array()) {
        int count = std::min(4, static_cast<int>(indicesIt->size()));
        for (int i = 0; i < count; i++) {
            weight.boneIndices[i] = (*indicesIt)[i].get<int>();
        }
    }
    
    // 解析权重
    const auto weightsIt = json.find("weights");
    if (weightsIt != json.end() && weightsIt->is_array()) {
        int count = std::min(4, static_cast<int>(weightsIt->size()));
        float sum = 0.0f;
        for (int i = 0; i < count; i++) {
            weight.weights[i] = (*weightsIt)[i].get<float>();
            sum += weight.weights[i];
        }
        
        // 归一化权重
        if (sum > 0.0001f) {
            for (int i = 0; i < 4; i++) {
                weight.weights[i] /= sum;
            }
        }
    }
    
    return weight;
}

BoneAnimation PuppetParser::parseAnimation(const JSON& json) {
    BoneAnimation anim;
    if (!json.is_object()) return anim;
    
    anim.id = json.value("id", -1);
    anim.name = json.value("name", std::string(""));
    anim.boneId = json.value("boneId", 0);
    
    const auto keyframesIt = json.find("keyframes");
    if (keyframesIt != json.end() && keyframesIt->is_array()) {
        for (const auto& kfJson : *keyframesIt) {
            anim.keyframes.push_back(parseKeyframe(kfJson));
        }
    }
    
    return anim;
}

BoneKeyframe PuppetParser::parseKeyframe(const JSON& json) {
    BoneKeyframe kf;
    if (!json.is_object()) return kf;
    
    kf.time = json.value("time", 0.0);
    if (const auto rotScalarIt = json.find("rotation");
        rotScalarIt != json.end() && rotScalarIt->is_number()) {
        kf.rotation = rotScalarIt->get<float>();
    }
    if (const auto alphaIt = json.find("alpha"); alphaIt != json.end() && alphaIt->is_number()) {
        kf.alpha = normalizeAlphaValue(alphaIt->get<float>());
    } else if (const auto shortAlphaIt = json.find("a"); shortAlphaIt != json.end() && shortAlphaIt->is_number()) {
        kf.alpha = normalizeAlphaValue(shortAlphaIt->get<float>());
    }
    
    // 解析位置
    const auto posIt = json.find("position");
    if (posIt != json.end() && posIt->is_array() && posIt->size() >= 2) {
        kf.position.x = (*posIt)[0].get<float>();
        kf.position.y = (*posIt)[1].get<float>();
        if (posIt->size() >= 3) kf.positionZ = (*posIt)[2].get<float>();
    } else {
        kf.position = glm::vec2(0.0f);
    }

    if (const auto rotIt = json.find("rotation"); rotIt != json.end() && rotIt->is_array()) {
        if (rotIt->size() >= 1) kf.rotationXY.x = (*rotIt)[0].get<float>();
        if (rotIt->size() >= 2) kf.rotationXY.y = (*rotIt)[1].get<float>();
        if (rotIt->size() >= 3) kf.rotation = (*rotIt)[2].get<float>();
    }
    
    // 解析缩放
    const auto scaleIt = json.find("scale");
    if (scaleIt != json.end() && scaleIt->is_array() && scaleIt->size() >= 2) {
        kf.scale.x = (*scaleIt)[0].get<float>();
        kf.scale.y = (*scaleIt)[1].get<float>();
        if (scaleIt->size() >= 3) kf.scaleZ = (*scaleIt)[2].get<float>();
    } else {
        kf.scale = glm::vec2(1.0f);
    }
    
    return kf;
}
