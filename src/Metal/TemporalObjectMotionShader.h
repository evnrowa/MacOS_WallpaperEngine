// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace Metal {

// Kept in a header so the production pipeline and the Metal runtime contract
// test compile the exact same shader source. The CPU-side vertex layout is
// guarded separately by TemporalObjectMotionVertex's static_assert.
inline constexpr char kTemporalObjectMotionShaderSource[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct ObjectMotionVertex {
    float2 currentClip;
    float2 previousClip;
    float2 coverageUv;
};

struct ObjectMotionVaryings {
    float4 position [[position]];
    float2 motionPixels [[user(motionPixels)]];
    float2 coverageUv [[user(coverageUv)]];
};

inline float object_coverage(
    ObjectMotionVaryings in,
    texture2d<float> coverageTexture,
    float4 coverageParams) {
    // coverageParams.w: 0 = alpha, 1 = red, 2 = exact opaque quad.
    if (coverageParams.w > 1.5) return 1.0;
    constexpr sampler coverageSampler(
        coord::normalized,
        address::clamp_to_edge,
        filter::linear);
    const float4 sampled =
        coverageTexture.sample(coverageSampler, in.coverageUv);
    const float channel = coverageParams.w > 0.5
        ? sampled.r
        : sampled.a;
    return clamp(channel * max(coverageParams.x, 0.0), 0.0, 1.0);
}

vertex ObjectMotionVaryings vs_object_motion(
    const device ObjectMotionVertex* vertices [[buffer(0)]],
    constant float2& targetExtent [[buffer(1)]],
    constant float2& jitterPixels [[buffer(2)]],
    uint vertexId [[vertex_id]]) {
    const ObjectMotionVertex inputVertex = vertices[vertexId];
    const float2 safeExtent = max(targetExtent, float2(1.0));
    const float2 currentPixel = float2(
        (inputVertex.currentClip.x + 1.0) * 0.5 * safeExtent.x,
        (1.0 - inputVertex.currentClip.y) * 0.5 * safeExtent.y);
    const float2 previousPixel = float2(
        (inputVertex.previousClip.x + 1.0) * 0.5 * safeExtent.x,
        (1.0 - inputVertex.previousClip.y) * 0.5 * safeExtent.y);

    ObjectMotionVaryings result;
    // Coverage must follow the jittered color raster, but the endpoint
    // subtraction above deliberately stays in unjittered reference space.
    // This keeps camera jitter out of object motion vectors, which is the
    // default MetalFX Temporal contract.
    const float2 jitterClip = float2(
        2.0 * jitterPixels.x / safeExtent.x,
        -2.0 * jitterPixels.y / safeExtent.y);
    result.position = float4(inputVertex.currentClip + jitterClip, 0.0, 1.0);
    // MetalFX expects a current pixel to point to its previous location.
    result.motionPixels = previousPixel - currentPixel;
    result.coverageUv = inputVertex.coverageUv;
    return result;
}

fragment float4 fs_object_motion(
    ObjectMotionVaryings in [[stage_in]],
    texture2d<float> coverageTexture [[texture(0)]],
    constant float4& coverageParams [[buffer(0)]]) {
    const float coverage =
        object_coverage(in, coverageTexture, coverageParams);
    // A discarded foreground fragment leaves the already-rasterized
    // background object's vector intact. This is the essential ordering
    // contract for sprites with transparent holes.
    if (!(coverage > coverageParams.y)) {
        discard_fragment();
    }
    return float4(in.motionPixels, 0.0, 0.0);
}

struct ObjectMotionDepthOutput {
    float4 motion [[color(0)]];
    float depth [[color(1)]];
};

fragment ObjectMotionDepthOutput fs_object_motion_depth(
    ObjectMotionVaryings in [[stage_in]],
    texture2d<float> coverageTexture [[texture(0)]],
    constant float4& coverageParams [[buffer(0)]]) {
    const float coverage =
        object_coverage(in, coverageTexture, coverageParams);
    if (!(coverage > coverageParams.y)) {
        discard_fragment();
    }

    ObjectMotionDepthOutput result;
    result.motion = float4(in.motionPixels, 0.0, 0.0);
    // coverageParams.z is painter-rank depth in the non-reversed 0..1
    // convention consumed by both MetalFX Temporal and FI.
    result.depth = clamp(coverageParams.z, 0.0, 1.0);
    return result;
}

fragment float fs_object_depth(
    ObjectMotionVaryings in [[stage_in]],
    texture2d<float> coverageTexture [[texture(0)]],
    constant float4& coverageParams [[buffer(0)]]) {
    const float coverage =
        object_coverage(in, coverageTexture, coverageParams);
    if (!(coverage > coverageParams.y)) {
        discard_fragment();
    }
    return clamp(coverageParams.z, 0.0, 1.0);
}

struct ReactiveDepthVaryings {
    float4 position [[position]];
    float2 uv;
};

vertex ReactiveDepthVaryings vs_reactive_depth_far(uint vertexId [[vertex_id]]) {
    float2 position;
    if (vertexId == 0) position = float2(-1.0, -1.0);
    else if (vertexId == 1) position = float2(3.0, -1.0);
    else position = float2(-1.0, 3.0);
    ReactiveDepthVaryings result;
    result.position = float4(position, 0.0, 1.0);
    result.uv = float2((position.x + 1.0) * 0.5,
                       (1.0 - position.y) * 0.5);
    return result;
}

fragment float fs_reactive_depth_far(
    ReactiveDepthVaryings in [[stage_in]],
    texture2d<float> reactiveMask [[texture(0)]],
    constant float& threshold [[buffer(0)]]) {
    constexpr sampler maskSampler(
        coord::normalized,
        address::clamp_to_edge,
        filter::linear);
    if (!(reactiveMask.sample(maskSampler, in.uv).r > threshold)) {
        discard_fragment();
    }
    // Translucent/unpredictable particles intentionally do not claim opaque
    // layer depth. Clearing underlying ownership in their swept reactive
    // footprint is the conservative disocclusion contract.
    return 1.0;
}
)MSL";

} // namespace Metal
