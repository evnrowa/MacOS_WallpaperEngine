#pragma once

// Pack uniform-buffer members: raw writeUniform + typed default-value/vec4-array/vec3-std140/
// vec4-array writers keyed off Metal::WEUniformMember layout. Pulled out of SceneRendererHelpers.h.

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

#include <glm/glm.hpp>

#include "Metal/WEEffectPipelineCache.h"  // Metal::WEUniformMember

namespace SceneRuntime {

inline void writeUniform(std::vector<uint8_t>& buf, const Metal::WEUniformMember& m, const void* data, size_t len) {
    if (m.offset + len > buf.size()) return;
    ::memcpy(buf.data() + m.offset, data, len);
}

inline void writeUniformDefaultValues(std::vector<uint8_t>& buf, const Metal::WEUniformMember& m) {
    if (!m.hasDefaultValues || m.defaultValues.empty()) return;
    const auto& vals = m.defaultValues;
    switch (m.kind) {
        case Metal::WEUniformMember::Kind::Float: {
            const float v = vals[0];
            writeUniform(buf, m, &v, sizeof(float));
        } break;
        case Metal::WEUniformMember::Kind::Int:
        case Metal::WEUniformMember::Kind::Bool: {
            const int v = (int)vals[0];
            writeUniform(buf, m, &v, sizeof(int));
        } break;
        case Metal::WEUniformMember::Kind::Vec2: {
            const float v[2] = {vals[0], vals.size() > 1 ? vals[1] : 0.0f};
            writeUniform(buf, m, v, sizeof(float) * 2);
        } break;
        case Metal::WEUniformMember::Kind::Vec3: {
            const float v[3] = {
                vals[0],
                vals.size() > 1 ? vals[1] : 0.0f,
                vals.size() > 2 ? vals[2] : 0.0f};
            writeUniform(buf, m, v, sizeof(float) * 3);
        } break;
        case Metal::WEUniformMember::Kind::Vec4: {
            const float v[4] = {
                vals[0],
                vals.size() > 1 ? vals[1] : 0.0f,
                vals.size() > 2 ? vals[2] : 0.0f,
                vals.size() > 3 ? vals[3] : 0.0f};
            writeUniform(buf, m, v, sizeof(float) * 4);
        } break;
        default:
            break;
    }
}

inline void writeUniformVec4Array(std::vector<uint8_t>& buf,
                                  const Metal::WEUniformMember& m,
                                  const std::vector<glm::vec4>& values) {
    if (values.empty()) return;
    const size_t maxBytes = std::min<size_t>(m.size, values.size() * sizeof(glm::vec4));
    if (m.offset + maxBytes > buf.size()) return;
    ::memcpy(buf.data() + m.offset, values.data(), maxBytes);
}

inline void writeUniformMat4Array(std::vector<uint8_t>& buf,
                                  const Metal::WEUniformMember& m,
                                  const std::vector<glm::mat4>& values) {
    if (values.empty()) return;
    const size_t maxBytes = std::min<size_t>(m.size, values.size() * sizeof(glm::mat4));
    if (m.offset + maxBytes > buf.size()) return;
    ::memcpy(buf.data() + m.offset, values.data(), maxBytes);
}

template <size_t N>
inline void writeUniformVec3ArrayStd140(std::vector<uint8_t>& buf,
                                        const Metal::WEUniformMember& m,
                                        const std::array<glm::vec3, N>& values,
                                        size_t count) {
    count = std::min(count, N);
    if (count == 0) return;
    const size_t stride = (count > 0) ? std::max<size_t>(16, m.size / count) : 16;
    for (size_t i = 0; i < count; ++i) {
        const size_t dstOffset = m.offset + i * stride;
        if (dstOffset + sizeof(glm::vec3) > buf.size()) break;
        ::memcpy(buf.data() + dstOffset, &values[i], sizeof(glm::vec3));
    }
}

template <size_t N>
inline void writeUniformArray(std::vector<uint8_t>& buf,
                              const Metal::WEUniformMember& m,
                              const std::array<glm::vec4, N>& values,
                              size_t count) {
    count = std::min(count, N);
    if (count == 0) return;
    const size_t maxBytes = std::min<size_t>(m.size, count * sizeof(glm::vec4));
    if (m.offset + maxBytes > buf.size()) return;
    ::memcpy(buf.data() + m.offset, values.data(), maxBytes);
}

}  // namespace SceneRuntime
