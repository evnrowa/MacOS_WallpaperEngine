#pragma once

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif
#include <cstddef>
#include <cstdint>

namespace Metal {

// Triple-buffered MTLBuffer divided into N equal slots, rotated each frame.
// Replaces per-draw `newBufferWithBytes:` for large UBO / vertex data that
// exceeds setBytes's 4KB inline limit.  CPU advances slot per beginFrame();
// GPU completion of frame N retires slot N for reuse on frame N+slotCount.
//
// Synchronization is the caller's responsibility — pair with a
// `dispatch_semaphore` initialized to slotCount, wait before beginFrame()
// and signal in the command buffer's addCompletedHandler.
class UniformRing {
public:
#ifdef __OBJC__
    // slotBytes = bytes per slot.  slotCount = ring depth (typical 2 or 3).
    UniformRing(id<MTLDevice> device, size_t slotBytes, int slotCount);

    // Rotate to the next slot and reset its bump pointer.  Must be called
    // exactly once per frame, after the semaphore wait that guarantees the
    // outgoing slot is no longer in flight.
    void beginFrame();

    struct Allocation {
        id<MTLBuffer> buffer = nil;
        size_t offset = 0;
        void* ptr = nullptr;
        bool valid() const { return buffer != nil; }
    };

    // Bump-allocate `size` bytes from the current slot.  Caller memcpys
    // into `ptr` then binds via `setVertexBuffer:offset:`.  Returns an
    // invalid Allocation if the slot is exhausted or size exceeds slotBytes;
    // callers should fall back to `newBufferWithBytes:` in that case.
    Allocation allocate(size_t size);

    NSUInteger alignment() const { return m_alignment; }
    size_t slotBytes() const { return m_slotBytes; }

private:
    id<MTLBuffer> m_buffer = nil;
    size_t m_slotBytes = 0;
    int m_slotCount = 1;
    int m_slotIndex = -1;
    size_t m_cursor = 0;
    NSUInteger m_alignment = 256;
#endif
};

} // namespace Metal
