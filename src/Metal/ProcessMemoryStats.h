#pragma once

#include <cstdint>

#include <mach/mach.h>

namespace Metal {

struct ProcessMemoryStats {
    uint64_t physicalFootprintBytes = 0;
    uint64_t residentBytes = 0;
    bool valid = false;
};

// TASK_VM_INFO.phys_footprint is the same process-level physical-footprint
// metric used by Apple's memory tools. It includes far more than textures
// (buffers, heaps, driver allocations, JSC, frameworks), so callers should
// report it alongside — never as a replacement for — descriptor estimates.
inline ProcessMemoryStats currentProcessMemoryStats() {
    ProcessMemoryStats out;
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    const kern_return_t result = task_info(mach_task_self(),
                                           TASK_VM_INFO,
                                           reinterpret_cast<task_info_t>(&info),
                                           &count);
    if (result != KERN_SUCCESS) return out;
    out.physicalFootprintBytes = info.phys_footprint;
    out.residentBytes = info.resident_size;
    out.valid = true;
    return out;
}

} // namespace Metal
