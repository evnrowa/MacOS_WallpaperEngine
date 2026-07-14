#import "UniformRing.h"

#include <algorithm>

namespace Metal {

UniformRing::UniformRing(id<MTLDevice> device, size_t slotBytes, int slotCount)
    : m_slotBytes(slotBytes), m_slotCount(std::max(1, slotCount)) {
    // 256 is the conservative ceiling across Apple GPU families and Intel
    // discrete Macs (constant buffer offset alignment).  Vertex buffers
    // tolerate 16, but we use a single alignment for all consumers.
    m_alignment = 256;

    const MTLResourceOptions options =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    m_buffer = [device newBufferWithLength:m_slotBytes * (size_t)m_slotCount options:options];
    [m_buffer setLabel:@"SceneRenderer.UniformRing"];
}

void UniformRing::beginFrame() {
    m_slotIndex = (m_slotIndex + 1) % m_slotCount;
    m_cursor = 0;
}

UniformRing::Allocation UniformRing::allocate(size_t size) {
    if (!m_buffer || size == 0 || size > m_slotBytes || m_slotIndex < 0) {
        return {};
    }
    const size_t mask = (size_t)m_alignment - 1;
    const size_t aligned = (m_cursor + mask) & ~mask;
    if (aligned + size > m_slotBytes) {
        return {};
    }
    const size_t off = (size_t)m_slotIndex * m_slotBytes + aligned;
    m_cursor = aligned + size;
    return {m_buffer, off, (uint8_t*)m_buffer.contents + off};
}

} // namespace Metal
