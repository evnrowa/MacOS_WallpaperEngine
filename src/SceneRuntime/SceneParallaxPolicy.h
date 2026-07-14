#pragma once

namespace SceneRuntime {

// autosize controls how an image is fitted to its authored canvas; it is not a
// camera-parallax eligibility bit.  Wallpaper Engine's image constructor keeps
// autosize as an image flag, while renderObjects (IDA sub_140163260) applies the
// top-ancestor parallax formula independently of that flag.
inline bool imageRootAcceptsCameraParallax(bool fullscreen,
                                            [[maybe_unused]] bool autosize) {
    return !fullscreen;
}

} // namespace SceneRuntime
