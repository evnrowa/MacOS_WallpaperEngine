#pragma once

#include <string>

namespace Metal {

// Keeps object-local image material output and the following pulse effect in
// the same alpha domain when the renderer runs with premultiplied blending.
void applyEffectAlphaDomainRewrites(std::string& src);

}  // namespace Metal
