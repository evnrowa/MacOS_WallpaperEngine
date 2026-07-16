#pragma once

#ifdef __OBJC__
#import <Metal/Metal.h>

namespace Metal {
class RenderTargetPool;
}

namespace SceneRuntime {

struct EncoderBoundaryStats;

bool updateMipMappedFrameBuffer(id<MTLCommandBuffer> cmd,
                                Metal::RenderTargetPool& rts,
                                id<MTLTexture> source);

bool clearMipMappedFrameBuffer(id<MTLCommandBuffer> cmd,
                               Metal::RenderTargetPool& rts,
                               MTLClearColor clearColor,
                               EncoderBoundaryStats* boundaryStats);

} // namespace SceneRuntime
#endif
