#pragma once

#include <string>

namespace Metal {

// v0.1：内置 MSL 源码（少量 shader + 显式映射）。
// 强制约束：不做 GLSL->MSL 自动转换。
struct MetalShaderLibrary {
    // fullscreen triangle + uv
    static const char* fullscreenTriangleMSL();

    // fragment: 采样 texture0
    static const char* imageSampleMSL();

    // fragment: commands/copy（当前等价于 image_sample）
    static const char* copyMSL();

    // fragment: scene-level bloom passes used by Wallpaper Engine camera bloom.
    static const char* bloomMSL();

    // fragment: restore a full-resolution opacity boundary around a
    // reduced-resolution effect interior.
    static const char* maskedEffectReconstructMSL();

    // vertex+fragment: copy a local RG motion texture into the temporal
    // motion target through the same scene quad used by the color composite.
    static const char* motionCopyMSL();

    // fragment: minimal animated shaders for workshop validation
    static const char* waterWavesMSL();
    static const char* foliageSwayMSL();

    // vertex+fragment: instanced sprite particles
    static const char* particlesMSL();

    // 拼接成一份可编译的 MSL 源码
    static std::string combinedSource();
};

} // namespace Metal
