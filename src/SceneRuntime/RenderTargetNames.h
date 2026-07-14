#pragma once

#include <string>

namespace SceneRuntime {

// A binding name refers to an explicit runtime render target / FBO alias only when
// it starts with "_rt_" or "_alias_". Everything else (including masks/*, which in
// exported workshop content often maps to a real materials/masks/* texture asset)
// is a real texture and must NOT be auto-registered as an RT — doing so creates a
// blank RT that masks the real texture.
//
// Kept header-only and dependency-light (string only) so loaders and renderers can
// share one definition without pulling in the rest of SceneRendererHelpers.h.
inline bool isRtName(const std::string& s) {
    return s.rfind("_rt_", 0) == 0 || s.rfind("_alias_", 0) == 0;
}

// The binding names that sample the current scene framebuffer (the "previous"
// alias + the full-frame ping/pong pair) rather than a real texture asset.
inline bool isSceneTextureName(const std::string& s) {
    return s == "previous" ||
           s == "_rt_FullFrameBuffer" ||
           s == "_rt_FullFrameBuffer_Copy";
}

}  // namespace SceneRuntime
