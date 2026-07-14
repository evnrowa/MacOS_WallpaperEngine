#pragma once

// Pure shader-name / RT-target-name predicates used by renderImageObjectImpl's effect-pass
// scissoring + viewport logic, hoisted out of the method. These were capture-free `[]` lambdas, so
// behavior is unchanged — only the declaration form changed from a local lambda to a named function.

#include <string>

namespace SceneRuntime {

inline bool isFlowMaskedRtScaleShader(const std::string& shaderName) {
    return shaderName == "effects/shake" ||
           shaderName == "effects/waterflow";
}

// This is deliberately a semantic allow-list, not a name-based guess about
// every shader that happens to expose a MASK sampler.  Each admitted family
// must have been checked to apply a same-UV opacity mask only as its final
// base/effect mix.  That property lets a reduced-resolution effect chain run
// with MASK=0 and restore the original full-resolution boundary once, after
// the last pass.  UV-warped masks (shake), feedback/simulation masks, and
// masks used inside a neighborhood kernel are not equivalent and stay out.
inline bool supportsFullResolutionMaskBoundaryReconstruction(const std::string& shaderName) {
    return shaderName == "effects/blur_radial_gaussian";
}

inline bool isViewportScaledEffectTargetName(const std::string& name) {
    return name == "_rt_FullFrameBuffer" ||
           name == "_rt_FullFrameBuffer_Copy" ||
           name == "_rt_4FrameBuffer" ||
           name == "_rt_8FrameBuffer" ||
           name == "_rt_Bloom" ||
           name.find("CompoBuffer") != std::string::npos;
}

inline bool viewportScissorSafeForEffectShader(const std::string& shaderName) {
    // Radial/godray-style passes can pull pixels from far outside the
    // final crop back into the visible area. A simple viewport scissor is
    // safe for local kernels, but these need shader-specific dependency
    // bounds before they can be cropped by default.
    return shaderName.find("shine") == std::string::npos &&
           shaderName.find("godray") == std::string::npos &&
           shaderName.find("godrays") == std::string::npos &&
           shaderName.find("ray") == std::string::npos &&
           shaderName.find("radial") == std::string::npos;
}

inline bool isShineViewportScissorShader(const std::string& shaderName) {
    return shaderName == "effects/shine_downsample2" ||
           shaderName == "effects/shine_cast" ||
           shaderName == "effects/shine_gaussian";
}

inline bool isShineLocalRtTargetName(const std::string& name) {
    return name == "_rt_HalfCompoBuffer1" ||
           name == "_rt_HalfCompoBuffer2";
}

}  // namespace SceneRuntime
