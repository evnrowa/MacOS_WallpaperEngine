#pragma once

#import <Metal/Metal.h>

#include <cstdint>
#include <string>

namespace SceneRuntime {

struct MaterialPrepassCachePlan {
    bool candidate = false;
    bool hit = false;
    uint64_t hash = 0;
    id<MTLTexture> dst = nil;
    std::string dstName;
    bool useStableDst = false;
};

} // namespace SceneRuntime
