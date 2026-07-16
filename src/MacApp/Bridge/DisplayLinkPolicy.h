// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace SceneMacOS {

// CVDisplayLink is only needed for work that is actually paced by the Metal
// render loop. AVPlayerLayer and WKWebView own their own presentation clocks.
// Keep this policy free of AppKit/CoreVideo types so every backend transition
// can be exhaustively tested without constructing a window or display link.
struct DisplayLinkPolicyState {
    bool shuttingDown = false;
    // Preserve the pre-PERF-12 lifetime for Scene/Web/no-backend states once a
    // Metal host layer has requested pacing. The first optimization is scoped
    // to a stable top-level AVPlayerLayer video; other schedulers can be
    // tightened independently after their own compatibility regressions.
    bool displayLinkLifetimeRequested = false;
    bool wallpaperSurfaceSuspended = true;
    bool previewSurfaceSuspended = true;
    bool mainSceneRendererActive = false;
    bool previewSceneRendererActive = false;
    bool mainTopLevelVideoActive = false;
    bool mainTopLevelVideoTransitionActive = false;
};

enum DisplayLinkWork : std::uint8_t {
    DisplayLinkWorkNone = 0,
    DisplayLinkWorkMainScene = 1u << 0u,
    DisplayLinkWorkPreviewScene = 1u << 1u,
    DisplayLinkWorkTopLevelVideoTransition = 1u << 2u,
};

[[nodiscard]] constexpr std::uint8_t requiredDisplayLinkWork(
    const DisplayLinkPolicyState& state) noexcept {
    if (state.shuttingDown) {
        return DisplayLinkWorkNone;
    }

    std::uint8_t work = DisplayLinkWorkNone;
    if (state.mainSceneRendererActive && !state.wallpaperSurfaceSuspended) {
        work |= DisplayLinkWorkMainScene;
    }
    if (state.previewSceneRendererActive && !state.previewSurfaceSuspended) {
        work |= DisplayLinkWorkPreviewScene;
    }
    if (state.mainTopLevelVideoActive &&
        state.mainTopLevelVideoTransitionActive &&
        !state.wallpaperSurfaceSuspended) {
        work |= DisplayLinkWorkTopLevelVideoTransition;
    }
    return work;
}

[[nodiscard]] constexpr bool shouldRunDisplayLink(
    const DisplayLinkPolicyState& state) noexcept {
    if (state.shuttingDown || !state.displayLinkLifetimeRequested) {
        return false;
    }
    const bool hasPacedWork =
        requiredDisplayLinkWork(state) != DisplayLinkWorkNone;
    if (state.mainTopLevelVideoActive) {
        return hasPacedWork;
    }
    return hasPacedWork || state.displayLinkLifetimeRequested;
}

} // namespace SceneMacOS
