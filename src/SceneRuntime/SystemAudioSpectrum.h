#pragma once

#include <array>

namespace SceneRuntime {

// Returns the current 64-band mono spectrum from the shared system-audio tap.
// The provider is shared by scene and web wallpapers so selecting a web project
// never creates a second Core Audio process tap.
bool liveSystemAudioSpectrum(std::array<float, 64>& destination);

// Returns the left and right 64-band spectra from the same shared system-audio
// tap. Mono capture sources are duplicated into both channels. Web wallpapers
// use this to implement Wallpaper Engine's 128-value audio-listener contract
// without starting a second capture session.
bool liveSystemAudioSpectrumStereo(std::array<float, 64>& left,
                                   std::array<float, 64>& right);

} // namespace SceneRuntime
