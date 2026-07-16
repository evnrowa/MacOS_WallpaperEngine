// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace SceneRuntime {

enum class MainPingSide : std::uint8_t {
    A = 0,
    B = 1,
};

enum class MainPingEnsure : std::uint8_t {
    A = 1,
    B = 2,
    Both = 3,
};

enum class MainPingCachePlacement : std::uint8_t {
    StableExternal,
    SideA,
    SideB,
};

struct MainPingWritePlan {
    MainPingSide destination = MainPingSide::A;
    MainPingEnsure ensure = MainPingEnsure::A;
};

[[nodiscard]] constexpr MainPingSide oppositeMainPingSide(MainPingSide side) noexcept {
    return side == MainPingSide::A ? MainPingSide::B : MainPingSide::A;
}

[[nodiscard]] constexpr MainPingEnsure mainPingEnsureForSide(MainPingSide side) noexcept {
    return side == MainPingSide::A ? MainPingEnsure::A : MainPingEnsure::B;
}

// The logical cursor is deliberately independent from Objective-C texture
// handles. A nil B texture can mean "not requested yet" without making Swap,
// cache restoration, or allocation failure silently select the wrong side.
class MainPingCursorPolicy {
public:
    [[nodiscard]] constexpr MainPingSide nextSide() const noexcept {
        return m_nextSide;
    }

    // Preparing a destination is side-effect free. The caller may fail to
    // allocate or encode and retry the exact same plan without advancing.
    [[nodiscard]] constexpr MainPingWritePlan prepareImplicitWrite(
        bool lazySideMaterialization) const noexcept {
        return MainPingWritePlan{
            .destination = m_nextSide,
            .ensure = lazySideMaterialization
                ? mainPingEnsureForSide(m_nextSide)
                : MainPingEnsure::Both,
        };
    }

    // Advance only after a real write to the planned main-ping destination.
    // Returning false makes destination-mismatched/double commits observable
    // in production and unit tests without relying on debug-only assertions.
    constexpr bool commitImplicitWrite(const MainPingWritePlan& plan) noexcept {
        if (plan.destination != m_nextSide) return false;
        m_nextSide = oppositeMainPingSide(m_nextSide);
        return true;
    }

    // Authored Swap is a logical operation and never requests physical storage.
    constexpr void applySwap() noexcept {
        m_nextSide = oppositeMainPingSide(m_nextSide);
    }

    constexpr void restoreCacheHit(MainPingCachePlacement placement) noexcept {
        switch (placement) {
            case MainPingCachePlacement::SideA:
                m_nextSide = MainPingSide::B;
                break;
            case MainPingCachePlacement::SideB:
                m_nextSide = MainPingSide::A;
                break;
            case MainPingCachePlacement::StableExternal:
            default:
                m_nextSide = MainPingSide::A;
                break;
        }
    }

private:
    MainPingSide m_nextSide = MainPingSide::A;
};

[[nodiscard]] constexpr bool lazyMainPingSideMaterializationEnabled(
    bool lazyPairMaterializationEnabled,
    bool lazySideGateEnabled) noexcept {
    return lazyPairMaterializationEnabled && lazySideGateEnabled;
}

} // namespace SceneRuntime
