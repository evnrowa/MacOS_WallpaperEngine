#pragma once

#include <array>
#include <cstdint>
#include <memory>

#include <glm/glm.hpp>

namespace SceneRuntime {

class SceneParticleRandom {
public:
    SceneParticleRandom() {
        reset(0x12345678u, false);
    }

    explicit SceneParticleRandom(uint32_t seed, bool useWEMT = false) {
        reset(seed, useWEMT);
    }

    SceneParticleRandom(const SceneParticleRandom& other) {
        copyFrom(other);
    }

    SceneParticleRandom& operator=(const SceneParticleRandom& other) {
        if (this != &other) copyFrom(other);
        return *this;
    }

    SceneParticleRandom(SceneParticleRandom&&) noexcept = default;
    SceneParticleRandom& operator=(SceneParticleRandom&&) noexcept = default;

    void reset(uint32_t seed, bool useWEMT) {
        m_scalar = seed;
        m_useWEMT = useWEMT;
        if (m_useWEMT) {
            if (!m_mt) m_mt = std::make_unique<MtState>();
            seedMt(seed);
        } else {
            m_mt.reset();
            m_mtIndex = kMtN;
        }
    }

    void mixSeed(uint32_t salt) {
        reset(m_scalar ^ salt, m_useWEMT);
    }

    uint32_t seedWord() const {
        return m_scalar;
    }

    bool usingWEMT() const {
        return m_useWEMT;
    }

    uint32_t nextU32() {
        return m_useWEMT ? nextMtU32() : nextXorShiftU32();
    }

private:
    static constexpr uint32_t kMtN = 624;
    static constexpr uint32_t kMtM = 397;
    static constexpr uint32_t kMtCacheN = kMtN * 2;
    using MtState = std::array<uint32_t, kMtCacheN>;

    void copyFrom(const SceneParticleRandom& other) {
        m_scalar = other.m_scalar;
        m_useWEMT = other.m_useWEMT;
        m_mtIndex = other.m_mtIndex;
        if (other.m_mt) {
            m_mt = std::make_unique<MtState>(*other.m_mt);
        } else {
            m_mt.reset();
        }
    }

    uint32_t nextXorShiftU32() {
        if (m_scalar == 0) m_scalar = 0x6d2b79f5u;
        m_scalar ^= m_scalar << 13;
        m_scalar ^= m_scalar >> 17;
        m_scalar ^= m_scalar << 5;
        return m_scalar;
    }

    void seedMt(uint32_t seed) {
        (*m_mt)[0] = seed;
        for (uint32_t i = 1; i < kMtN; ++i) {
            const uint32_t prev = (*m_mt)[i - 1];
            (*m_mt)[i] = 1812433253u * (prev ^ (prev >> 30)) + i;
        }
        m_mtIndex = kMtN;
    }

    static uint32_t twistWord(uint32_t a, uint32_t b, uint32_t c) {
        const uint32_t y = ((a ^ b) & 0x7fffffffu) ^ a;
        uint32_t next = c ^ (y >> 1);
        if ((y & 1u) != 0u) next ^= 0x9908B0DFu;
        return next;
    }

    void twistSecondCache() {
        for (uint32_t i = 0; i < kMtN; ++i) {
            (*m_mt)[kMtN + i] = twistWord((*m_mt)[i],
                                          (*m_mt)[i + 1],
                                          (*m_mt)[i + kMtM]);
        }
        m_mtIndex = kMtN;
    }

    void twistFirstCache() {
        constexpr uint32_t kWrapSplit = kMtN - kMtM;
        for (uint32_t i = 0; i < kWrapSplit; ++i) {
            (*m_mt)[i] = twistWord((*m_mt)[kMtN + i],
                                   (*m_mt)[kMtN + i + 1],
                                   (*m_mt)[kMtN + i + kMtM]);
        }
        for (uint32_t i = kWrapSplit; i < kMtN - 1; ++i) {
            (*m_mt)[i] = twistWord((*m_mt)[kMtN + i],
                                   (*m_mt)[kMtN + i + 1],
                                   (*m_mt)[i - kWrapSplit]);
        }
        (*m_mt)[kMtN - 1] = twistWord((*m_mt)[kMtCacheN - 1],
                                      (*m_mt)[0],
                                      (*m_mt)[kMtM - 1]);
        m_mtIndex = 0;
    }

    uint32_t nextMtU32() {
        if (!m_mt) {
            m_mt = std::make_unique<MtState>();
            seedMt(m_scalar);
        }
        if (m_mtIndex == kMtN) {
            twistSecondCache();
        } else if (m_mtIndex >= kMtCacheN) {
            twistFirstCache();
        }
        uint32_t y = (*m_mt)[m_mtIndex++];
        y ^= y >> 11;
        y ^= (y & 0xFF3A58ADu) << 7;
        y ^= (y & 0xFFFFDF8Cu) << 15;
        y ^= y >> 18;
        m_scalar = y;
        return y;
    }

    uint32_t m_scalar = 0x12345678u;
    bool m_useWEMT = false;
    uint32_t m_mtIndex = kMtN;
    std::unique_ptr<MtState> m_mt;
};

inline float rand01(SceneParticleRandom& s) {
    const uint32_t raw = s.nextU32();
    const uint32_t v = s.usingWEMT() ? (raw >> 8) : (raw & 0x00ffffffu);
    return static_cast<float>(v) / static_cast<float>(0x01000000u);
}

inline float randRange(SceneParticleRandom& s, float a, float b) {
    return a + (b - a) * rand01(s);
}

inline glm::vec3 randRange3(SceneParticleRandom& s, const glm::vec3& a, const glm::vec3& b) {
    return glm::vec3(randRange(s, a.x, b.x),
                     randRange(s, a.y, b.y),
                     randRange(s, a.z, b.z));
}

} // namespace SceneRuntime
