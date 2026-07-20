// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>

namespace SceneRuntime {

// Strong, current-real-frame reference to the exact alpha source sampled by
// the post-scene object-motion pass. Geometry/history remain Metal-neutral in
// SceneObjectMotionGeometry; only the render host retains this Objective-C
// resource table. The source index stored in each emitted quad is validated
// against objectId before encoding.
struct SceneObjectMotionCoverageSource {
    int objectId = -1;
    id<MTLTexture> texture = nil;
};

} // namespace SceneRuntime
#endif
