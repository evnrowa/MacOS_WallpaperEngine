#import "SceneReflectionCapture.h"

#import <Metal/Metal.h>

#include "Metal/RenderTargetPool.h"
#include "SceneRendererFrameContext.h"

namespace SceneRuntime {

bool updateMipMappedFrameBuffer(id<MTLCommandBuffer> cmd,
                                Metal::RenderTargetPool& rts,
                                id<MTLTexture> source) {
    if (!cmd || !source || source.sampleCount > 1) return false;

    id<MTLTexture> dst = rts.getTexture("_rt_MipMappedFrameBuffer");
    if (!dst || dst == source || dst.sampleCount > 1) return false;
    if (dst.pixelFormat != source.pixelFormat) return false;
    if (dst.width != source.width || dst.height != source.height) return false;
    if (dst.width == 0 || dst.height == 0) return false;

    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    if (!blit) return false;
    blit.label = @"SceneReflectionCapture";
    [blit copyFromTexture:source
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(dst.width, dst.height, 1)
                toTexture:dst
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    if (dst.mipmapLevelCount > 1) {
        [blit generateMipmapsForTexture:dst];
    }
    [blit endEncoding];
    return true;
}

bool clearMipMappedFrameBuffer(id<MTLCommandBuffer> cmd,
                               Metal::RenderTargetPool& rts,
                               MTLClearColor clearColor,
                               EncoderBoundaryStats* boundaryStats) {
    if (!cmd) return false;
    id<MTLTexture> dst = rts.getTexture("_rt_MipMappedFrameBuffer");
    if (!dst || dst.sampleCount > 1 || dst.width == 0 || dst.height == 0) return false;

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = dst;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].clearColor = clearColor;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
    if (!enc) return false;
    if (boundaryStats) {
        boundaryStats->noteStandaloneOpen(
            StandaloneEncoderSource::Reflection);
    }
    enc.label = @"SceneReflectionClear";
    [enc endEncoding];
    if (boundaryStats) {
        boundaryStats->noteStandaloneClose(
            StandaloneEncoderSource::Reflection);
    }

    if (dst.mipmapLevelCount > 1) {
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        if (!blit) return false;
        blit.label = @"SceneReflectionClearMipmaps";
        [blit generateMipmapsForTexture:dst];
        [blit endEncoding];
    }
    return true;
}

} // namespace SceneRuntime
