#pragma once

// Entry points for shader motion-output injection (see ShaderMotionInjection.cpp).

#include <cstdint>
#include <map>
#include <string>

namespace Metal {

// Inject motion-vector (and optional coverage) output into a supported effect shader's
// vs/fs source. Returns true if motion output was written. Sets *previousMotionTextureBinding
// to the chosen previous-frame texture slot (or -1).
bool injectShaderMotionOutput(std::string& vs,
                              std::string& fs,
                              const std::string& shaderBase,
                              const std::map<std::string, int>& combos,
                              int8_t* previousMotionTextureBinding,
                              bool includeCoverageOutput);

// Whether the shader's motion output should be guided by a reactive mask rather than advected.
bool shaderMotionOutputPrefersReactiveMask(const std::string& shaderBase);

}  // namespace Metal
