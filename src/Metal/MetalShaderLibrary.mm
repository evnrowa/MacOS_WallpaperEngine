#import "MetalShaderLibrary.h"

namespace Metal {

const char* MetalShaderLibrary::fullscreenTriangleMSL() {
    return R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float time;
    float2 resolution;
    float maskFlipY; // 1: flip mask Y, 0: no flip
    float2 uvScale;
    float2 uvOffset;
    float2 posScale;
    float2 posOffset;
    float2 posRotCS; // (cos, sin) of in-plane rotation around posOffset
    float4 bloomParams0; // x=strength, y=threshold, z=tint.r, w=tint.g
    float4 bloomParams1; // x=tint.b
    float4 posAffineBasis; // xy=local +X half-basis, zw=local +Y half-basis
};

struct VSOut {
    float4 position [[position]];
    float2 uv;
};

vertex VSOut vs_fullscreen_triangle(uint vertexID [[vertex_id]],
                                    constant Uniforms& u [[buffer(0)]]) {
    // fullscreen triangle
    float2 pos;
    if (vertexID == 0) pos = float2(-1.0, -1.0);
    else if (vertexID == 1) pos = float2( 3.0, -1.0);
    else pos = float2(-1.0,  3.0);
    pos = pos * u.posScale + u.posOffset;

    // map pos to uv (0..1), flip Y to match OpenGL-style texture coordinates
    float2 uv = pos * 0.5 + 0.5;
    uv.y = 1.0 - uv.y;
    // Apply optional UV scale/offset for aspect-correct presentation (zoom fill).
    uv = uv * u.uvScale + u.uvOffset;

    VSOut out;
    out.position = float4(pos, 0.0, 1.0);
    out.uv = uv;
    return out;
}

// vs_xform_quad — 6-vertex quad (2 triangles) in clip space.  Used by the
// compose-layer flush (Route A+ Phase X.2) to draw the compose RT as a
// rotated/scaled quad onto the scene FB.  posOffset = NDC center of quad,
// posScale = NDC half-extents (along quad-local axes BEFORE rotation),
// posRotCS = (cos, sin) of rotation around posOffset.  uvScale/uvOffset
// remap the per-vertex uv to a sub-rect of the source texture (typically
// (1,1)/(0,0) when the entire RT is sampled).
vertex VSOut vs_xform_quad(uint vertexID [[vertex_id]],
                            constant Uniforms& u [[buffer(0)]]) {
    // Triangle list: 0=BL, 1=BR, 2=TL  /  3=TL, 4=BR, 5=TR
    float2 cornerLocal;
    float2 cornerUV;
    switch (vertexID) {
        case 0: cornerLocal = float2(-1.0, -1.0); cornerUV = float2(0.0, 1.0); break;
        case 1: cornerLocal = float2( 1.0, -1.0); cornerUV = float2(1.0, 1.0); break;
        case 2: cornerLocal = float2(-1.0,  1.0); cornerUV = float2(0.0, 0.0); break;
        case 3: cornerLocal = float2(-1.0,  1.0); cornerUV = float2(0.0, 0.0); break;
        case 4: cornerLocal = float2( 1.0, -1.0); cornerUV = float2(1.0, 1.0); break;
        default: cornerLocal = float2( 1.0, 1.0); cornerUV = float2(1.0, 0.0); break;
    }
    float2 clipPos;
    if (any(u.posAffineBasis != float4(0.0))) {
        clipPos = u.posOffset +
            cornerLocal.x * u.posAffineBasis.xy +
            cornerLocal.y * u.posAffineBasis.zw;
    } else {
        float2 scaled = cornerLocal * u.posScale;
        const float c = u.posRotCS.x;
        const float s = u.posRotCS.y;
        float2 rotated = float2(c * scaled.x - s * scaled.y,
                                s * scaled.x + c * scaled.y);
        clipPos = rotated + u.posOffset;
    }
    float2 uv = cornerUV * u.uvScale + u.uvOffset;

    VSOut out;
    out.position = float4(clipPos, 0.0, 1.0);
    out.uv = uv;
    return out;
}
)MSL";
}

const char* MetalShaderLibrary::particlesMSL() {
    return R"MSL(
struct ParticleInstance {
    float2 posUV;
    float posNdcZ;
    float _pad0;
    float2 sizePx;
    float4 rotation; // xyz rotation, w padding
    float frame;
    float2 velDir;
    float4 color;
};

struct ParticleDrawUniforms {
    float2 spritesheetSize; // (cols, rows); (0,0) => disabled
    float textureFormat; // 0: none, 8: RG88, 9: R8
    float overbright;
    float2 textureSize; // in pixels (width, height)
    float cutoutEnabled;
    float cutoutStart;
    float cutoutEnd;
    float cutoutOpacity;
    float2 spritesheetFrameSize; // normalized (w,h), optional
    float spritesheetFrames;
    float spritesheetBlendEnabled;
    float spritesheetBlendNPOT;
    float trailEnabled;
    float alphaToCoverage;
    
    // NEW: Advanced features (NORMALMAP, REFRACT, LIGHTING)
    float normalmapEnabled;
    float normalmapFormat; // texture format for normal map (usually 0: RGBA/BGR)
    float refractEnabled;
    float refractStrength;
    float lightingEnabled;
    float doubleSidedLighting;
    float3 lightAmbientColor;
    float3 lightSkylightColor;
    float3 lightSunColor;
    float3 lightSunDir;
    float2 screenSize; // for refraction distortion coordinate mapping
    float fogEnabled;
    float fogStartDistance;
    float fogEndDistance;
    float3 fogColor;

    // Compose-layer parent effects (targeted): additive tint + opacity mask.
    float4 composeTint;  // rgb = tintColor*tintAlpha, w = tintEnabled (1/0)
    float4 composeMaskP; // x = maskEnabled, y = maskAlpha, z = premulFlag, w = 0
};

struct ParticleVSOut {
    float4 position [[position]];
    float4 uv01; // xy = uv0, zw = uv1
    float uvBlend;
    float4 color;
};

vertex ParticleVSOut vs_particle_sprites(uint vertexID [[vertex_id]],
                                        uint instanceID [[instance_id]],
                                        const device ParticleInstance* instances [[buffer(0)]],
                                        constant Uniforms& u [[buffer(1)]],
                                        constant ParticleDrawUniforms& pu [[buffer(2)]]) {
    const ParticleInstance p = instances[instanceID];

    // Two triangles (6 verts) forming a quad in local space.
    float2 localPos;
    float2 localUV;
    switch (vertexID) {
        // Match Linux CParticle quad texcoord convention:
        // bottom-left (0,1), top-left (0,0)
        case 0: localPos = float2(-0.5, -0.5); localUV = float2(0.0, 1.0); break;
        case 1: localPos = float2( 0.5, -0.5); localUV = float2(1.0, 1.0); break;
        case 2: localPos = float2(-0.5,  0.5); localUV = float2(0.0, 0.0); break;
        case 3: localPos = float2(-0.5,  0.5); localUV = float2(0.0, 0.0); break;
        case 4: localPos = float2( 0.5, -0.5); localUV = float2(1.0, 1.0); break;
        default: localPos = float2( 0.5,  0.5); localUV = float2(1.0, 0.0); break;
    }

    // Spritesheet frame selection.
    // Important: avoid bilinear bleeding across adjacent frames by clamping UVs to
    // the interior of the frame rectangle (half-texel inset).
    float2 uv0 = localUV;
    float2 uv1 = localUV;
    float uvBlend = 0.0;
    if (pu.spritesheetSize.x > 0.0 && pu.spritesheetSize.y > 0.0) {
        const float cols = pu.spritesheetSize.x;
        const float rows = pu.spritesheetSize.y;
        const float frameIndex = floor(p.frame);
        const float nextIndex = min(frameIndex + 1.0, max(pu.spritesheetFrames - 1.0, 0.0));
        uvBlend = (pu.spritesheetBlendEnabled > 0.5) ? fract(p.frame) : 0.0;

        float frameW = (pu.spritesheetFrameSize.x > 0.0) ? pu.spritesheetFrameSize.x : (1.0 / cols);
        float frameH = (pu.spritesheetFrameSize.y > 0.0) ? pu.spritesheetFrameSize.y : (1.0 / rows);

        const float frameX0 = fmod(frameIndex, cols);
        const float frameY0 = floor(frameIndex / cols);
        const float frameX1 = fmod(nextIndex, cols);
        const float frameY1 = floor(nextIndex / cols);

        const float2 frameMin0 = float2(frameX0 * frameW, frameY0 * frameH);
        const float2 frameMax0 = frameMin0 + float2(frameW, frameH);
        const float2 frameMin1 = float2(frameX1 * frameW, frameY1 * frameH);
        const float2 frameMax1 = frameMin1 + float2(frameW, frameH);

        float2 inset = float2(0.0);
        if (pu.textureSize.x > 0.0 && pu.textureSize.y > 0.0) {
            inset = float2(0.5 / pu.textureSize.x, 0.5 / pu.textureSize.y);
        }

        uv0 = mix(frameMin0 + inset, frameMax0 - inset, uv0);
        uv1 = mix(frameMin1 + inset, frameMax1 - inset, uv1);
    }

    // Convert size in pixels to NDC scale.
    const float2 sizeNdc = float2((2.0 * p.sizePx.x) / max(u.resolution.x, 1.0),
                                  (2.0 * p.sizePx.y) / max(u.resolution.y, 1.0));

    // Apply rotation or trail orientation.
    float2 rotated;
    if (pu.trailEnabled > 0.5) {
        float2 dir = p.velDir;
        float len = max(length(dir), 1e-4);
        dir /= len;
        float2 right = float2(-dir.y, dir.x);
        float2 up = dir;
        rotated = right * localPos.x + up * localPos.y;
    } else {
        const float3 r = p.rotation.xyz;
        const float cx = cos(r.x);
        const float sx = sin(r.x);
        const float cy = cos(r.y);
        const float sy = sin(r.y);
        const float cz = cos(r.z);
        const float sz = sin(r.z);

        float3 offset3 = float3(localPos, 0.0);
        float3 rotX = float3(offset3.x,
                             offset3.y * cx - offset3.z * sx,
                             offset3.y * sx + offset3.z * cx);
        float3 rotY = float3(rotX.x * cy + rotX.z * sy,
                             rotX.y,
                             -rotX.x * sy + rotX.z * cy);
        float3 rotZ = float3(rotY.x * cz - rotY.y * sz,
                             rotY.x * sz + rotY.y * cz,
                             rotY.z);
        rotated = rotZ.xy;
    }
    rotated *= sizeNdc;

    // Center in NDC.
    const float2 centerNdc = p.posUV * 2.0 - 1.0;

    ParticleVSOut out;
    out.position = float4(centerNdc + rotated, p.posNdcZ, 1.0);
    out.uv01 = float4(uv0, uv1);
    out.uvBlend = uvBlend;
    out.color = p.color;
    return out;
}

fragment float4 fs_particle_sprites(ParticleVSOut in [[stage_in]],
                                   constant ParticleDrawUniforms& pu [[buffer(0)]],
                                   texture2d<float> tex0 [[texture(0)]],
                                   texture2d<float> tex1 [[texture(1)]],
                                   texture2d<float> tex2 [[texture(2)]],
                                   texture2d<float> tex3 [[texture(3)]],
                                   sampler samp [[sampler(0)]]) {
    const float2 uv0 = clamp(float2(in.uv01.x, 1.0 - in.uv01.y), float2(0.0), float2(1.0));
    const float2 uv1 = clamp(float2(in.uv01.z, 1.0 - in.uv01.w), float2(0.0), float2(1.0));
    const float4 t0 = tex0.sample(samp, uv0);
    const float4 t1 = tex0.sample(samp, uv1);

    float4 outColor = (pu.spritesheetBlendEnabled > 0.5) ? mix(t0, t1, in.uvBlend) : t0;
    // Align with common_fragment.h ConvertTexture0Format for particle-like shaders.
    // Note: because we upload everything as BGRA8, use .a for the second component.
    if (pu.textureFormat > 8.5 && pu.textureFormat < 9.5) {
        // R8: alpha = R, RGB = 1
        outColor = float4(1.0, 1.0, 1.0, outColor.r);
    } else if (pu.textureFormat > 7.5 && pu.textureFormat < 8.5) {
        // RG88: RGB = R, alpha = G
        outColor = float4(outColor.r, outColor.r, outColor.r, outColor.g);
    }

    // Sample normal map if enabled
    float3 normal = float3(0.0, 0.0, 1.0);
    if (pu.normalmapEnabled > 0.5) {
        const float4 normalSample = tex1.sample(samp, uv0);
        // Unpack normal from texture (stored as BGR in our case)
        // Convert from [0,1] range to [-1,1] range
        normal = normalize(normalSample.rgb * 2.0 - 1.0);
    }

    // Apply lighting if enabled
    if (pu.lightingEnabled > 0.5) {
        // Compute Phong lighting with ambient, skylight, and sun
        float3 sunDir = normalize(pu.lightSunDir);
        float NdotL = max(dot(normal, sunDir), 0.0);
        if (pu.doubleSidedLighting > 0.5) {
            NdotL = max(abs(dot(normal, sunDir)), 0.0);
        }
        
        // Blend ambient + skylight based on sun dot product
        float3 ambientLight = mix(pu.lightAmbientColor, pu.lightSkylightColor, 0.5);
        float3 sunLight = pu.lightSunColor * NdotL;
        float3 finalLighting = ambientLight + sunLight;
        outColor.rgb *= finalLighting;
    }

    outColor.rgb *= max(pu.overbright, 0.0);

    // Apply refraction if enabled (screen-space distortion)
    // REFRACT combo samples from a fullscreen buffer (typically previous frame or screen-space copy)
    if (pu.refractEnabled > 0.5 && pu.screenSize.x > 0.0 && pu.screenSize.y > 0.0) {
        // Create distortion offset based on normal map
        // Normal.xy gives the distortion direction (range [-1,1] after unpacking)
        float3 distortion = (normal - float3(0.5, 0.5, 0.0)) * pu.refractStrength;
        
        // Map particle screen position + distortion to refraction texture coordinates
        // in.position is in screen space (pixel coords)
        float2 screenCoord = in.position.xy / pu.screenSize;
        screenCoord += distortion.xy * (pu.refractStrength * 0.1);
        screenCoord = clamp(screenCoord, float2(0.0), float2(1.0));
        // Sample refracted background (tex2 should be previous frame buffer)
        float4 refracted = tex2.sample(samp, screenCoord);
        // Blend with particle color based on alpha
        outColor = mix(refracted, outColor, outColor.a);
    }

    // Apply fog if enabled (simple distance fog)
    if (pu.fogEnabled > 0.5) {
        float fogFactor = clamp((pu.fogEndDistance - 0.0) / (pu.fogEndDistance - pu.fogStartDistance), 0.0, 1.0);
        outColor.rgb = mix(pu.fogColor, outColor.rgb, fogFactor);
    }

    if (pu.cutoutEnabled > 0.5) {
        const float a = smoothstep(pu.cutoutStart, pu.cutoutEnd, outColor.a) * pu.cutoutOpacity;
        outColor.a = a;
    }
    if (pu.alphaToCoverage > 0.5) {
        if (outColor.a < 0.5) discard_fragment();
    }

    float4 result = outColor * in.color;

    // Compose-layer parent effects (m3 matrix under composite 1322): additive
    // tint (BLENDMODE 31 = A + B*opacity) then a screen-space opacity mask.
    // Replicated here because particles bypass the image-only compose-FBO path.
    const bool composePremul = pu.composeMaskP.z > 0.5;
    if (pu.composeTint.w > 0.5) {
        // Premultiplied output → gate the additive tint by coverage so fully
        // transparent texels stay clean; straight-alpha → the additive blend's
        // *srcAlpha factor already gates it, so add un-gated.
        const float gate = composePremul ? result.a : 1.0;
        result.rgb += pu.composeTint.rgb * gate;
    }
    if (pu.composeMaskP.x > 0.5 && pu.screenSize.x > 0.0 && pu.screenSize.y > 0.0) {
        const float2 muv = in.position.xy / pu.screenSize;
        const float m = tex3.sample(samp, muv).r * pu.composeMaskP.y;
        if (composePremul) result.rgb *= m; // premul contribution scales with alpha
        result.a *= m;
    }
    return result;
}
)MSL";
}

const char* MetalShaderLibrary::imageSampleMSL() {
    return R"MSL(
fragment float4 fs_image_sample(VSOut in [[stage_in]],
                               texture2d<float> tex0 [[texture(0)]],
                               sampler samp [[sampler(0)]]) {
    // Clamp because some scenes assume clamp.
    const float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    return tex0.sample(samp, uv);
}
)MSL";
}

const char* MetalShaderLibrary::copyMSL() {
    // v0.1：copy 就是采样 source 并输出。
    return R"MSL(
fragment float4 fs_copy(VSOut in [[stage_in]],
                        texture2d<float> tex0 [[texture(0)]],
                        sampler samp [[sampler(0)]]) {
    const float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    return tex0.sample(samp, uv);
}

fragment float4 fs_copy_rgb_alpha_zero(VSOut in [[stage_in]],
                                       texture2d<float> tex0 [[texture(0)]],
                                       sampler samp [[sampler(0)]]) {
    const float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    const float4 c = tex0.sample(samp, uv);
    return float4(c.rgb, 0.0);
}
)MSL";
}

const char* MetalShaderLibrary::maskedEffectReconstructMSL() {
    return R"MSL(
fragment float4 fs_masked_effect_reconstruct(VSOut in [[stage_in]],
                                             texture2d<float> baseTex [[texture(0)]],
                                             texture2d<float> effectTex [[texture(1)]],
                                             texture2d<float> maskTex [[texture(2)]],
                                             sampler samp [[sampler(0)]],
                                             constant Uniforms& u [[buffer(0)]]) {
    const float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    const float4 base = baseTex.sample(samp, uv);
    const float4 effect = effectTex.sample(samp, uv);
    // z/w carry the source mask's real-content / padded-texture UV range.
    // They default to (1,1), preserving the original path for already-aligned
    // masks while matching WE's g_TextureNResolution math for raw .tex masks.
    const float2 maskUV = clamp(uv * u.bloomParams0.zw,
                                float2(0.0), float2(1.0));
    const float coverage = saturate(maskTex.sample(samp, maskUV).r);
    return mix(base, effect, coverage);
}
)MSL";
}

const char* MetalShaderLibrary::bloomMSL() {
    return R"MSL(
static inline float3 bloom_blur_sample(texture2d<float> tex,
                                       sampler samp,
                                       float2 uv,
                                       float2 dir,
                                       float texel) {
    float3 albedo =
        tex.sample(samp, clamp(uv + dir * texel * -6.0, float2(0.0), float2(1.0))).rgb * 0.006299 +
        tex.sample(samp, clamp(uv + dir * texel * -5.0, float2(0.0), float2(1.0))).rgb * 0.017298 +
        tex.sample(samp, clamp(uv + dir * texel * -4.0, float2(0.0), float2(1.0))).rgb * 0.039533 +
        tex.sample(samp, clamp(uv + dir * texel * -3.0, float2(0.0), float2(1.0))).rgb * 0.075189 +
        tex.sample(samp, clamp(uv + dir * texel * -2.0, float2(0.0), float2(1.0))).rgb * 0.119007 +
        tex.sample(samp, clamp(uv + dir * texel * -1.0, float2(0.0), float2(1.0))).rgb * 0.156756 +
        tex.sample(samp, clamp(uv,                         float2(0.0), float2(1.0))).rgb * 0.171834 +
        tex.sample(samp, clamp(uv + dir * texel *  1.0, float2(0.0), float2(1.0))).rgb * 0.156756 +
        tex.sample(samp, clamp(uv + dir * texel *  2.0, float2(0.0), float2(1.0))).rgb * 0.119007 +
        tex.sample(samp, clamp(uv + dir * texel *  3.0, float2(0.0), float2(1.0))).rgb * 0.075189 +
        tex.sample(samp, clamp(uv + dir * texel *  4.0, float2(0.0), float2(1.0))).rgb * 0.039533 +
        tex.sample(samp, clamp(uv + dir * texel *  5.0, float2(0.0), float2(1.0))).rgb * 0.017298 +
        tex.sample(samp, clamp(uv + dir * texel *  6.0, float2(0.0), float2(1.0))).rgb * 0.006299;
    return albedo;
}

fragment float4 fs_bloom_downsample(VSOut in [[stage_in]],
                                    constant Uniforms& u [[buffer(0)]],
                                    texture2d<float> tex0 [[texture(0)]],
                                    sampler samp [[sampler(0)]]) {
    const float2 texel = 1.0 / max(u.resolution, float2(1.0));
    const float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    float3 albedo =
        tex0.sample(samp, clamp(uv - texel, float2(0.0), float2(1.0))).rgb +
        tex0.sample(samp, clamp(uv + texel, float2(0.0), float2(1.0))).rgb +
        tex0.sample(samp, clamp(uv + float2(-texel.x, texel.y), float2(0.0), float2(1.0))).rgb +
        tex0.sample(samp, clamp(uv + float2(texel.x, -texel.y), float2(0.0), float2(1.0))).rgb;
    albedo *= 0.25;

    const float threshold = u.bloomParams0.y;
    const float strength = u.bloomParams0.x;
    const float3 tint = float3(u.bloomParams0.z, u.bloomParams0.w, u.bloomParams1.x);
    const float scale = max(max(albedo.r, albedo.g), albedo.b);
    albedo *= saturate(scale - threshold);

    const float grayscale = dot(float3(0.2989, 0.5870, 0.1140), albedo);
    albedo = -grayscale + albedo * 2.0;
    return float4(max(float3(0.0), albedo * strength * tint), 1.0);
}

fragment float4 fs_bloom_blur_h(VSOut in [[stage_in]],
                                constant Uniforms& u [[buffer(0)]],
                                texture2d<float> tex0 [[texture(0)]],
                                sampler samp [[sampler(0)]]) {
    const float texel = (1.0 / max(u.resolution.x, 1.0)) * 8.0;
    const float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    return float4(bloom_blur_sample(tex0, samp, uv, float2(1.0, 0.0), texel), 1.0);
}

fragment float4 fs_bloom_blur_v(VSOut in [[stage_in]],
                                constant Uniforms& u [[buffer(0)]],
                                texture2d<float> tex0 [[texture(0)]],
                                sampler samp [[sampler(0)]]) {
    const float texel = (1.0 / max(u.resolution.y, 1.0)) * 8.0;
    const float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    return float4(bloom_blur_sample(tex0, samp, uv, float2(0.0, 1.0), texel), 1.0);
}

fragment float4 fs_bloom_composite(VSOut in [[stage_in]],
                                   texture2d<float> tex0 [[texture(0)]],
                                   texture2d<float> tex1 [[texture(1)]],
                                   sampler samp [[sampler(0)]]) {
    const float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    const float3 scene = tex0.sample(samp, uv).rgb;
    const float3 bloom = tex1.sample(samp, uv).rgb;
    return float4(scene + bloom, 1.0);
}
)MSL";
}

const char* MetalShaderLibrary::motionCopyMSL() {
    return R"MSL(
struct MotionCopyVertex {
    float px;
    float py;
    float pz;
    float u;
    float v;
};

struct MotionCopyUniforms {
    // xy = motion scale, z = coverage mode, w = zero-vector/debug policy.
    // w > 0.5 discards zero vectors. w == 0 keeps covered zero vectors,
    // which is required for visible static surfaces in a temporal velocity buffer.
    float4 params;
};

vertex VSOut vs_motion_copy_quad(uint vertexID [[vertex_id]],
                                 constant MotionCopyVertex* vertices [[buffer(0)]]) {
    MotionCopyVertex v = vertices[vertexID];
    VSOut out;
    out.position = float4(v.px, v.py, v.pz, 1.0);
    out.uv = float2(v.u, v.v);
    return out;
}

fragment float4 fs_motion_copy(VSOut in [[stage_in]],
                               constant MotionCopyUniforms& u [[buffer(0)]],
                               texture2d<float> motionTex [[texture(0)]],
                               texture2d<float> coverageTex [[texture(1)]],
                               sampler samp [[sampler(0)]]) {
    if (u.params.w < -0.5 && u.params.w > -1.5) {
        return float4(u.params.xy, 0.0, 1.0);
    }
    const float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    if (u.params.w < -1.5 && u.params.w > -2.5) {
        return float4(uv, 0.0, 1.0);
    }
    if (u.params.w < -6.5 && u.params.w > -7.5) {
        if (u.params.z > 0.5) {
            const uint2 coverageSize = uint2(coverageTex.get_width(), coverageTex.get_height());
            const uint2 coverageCoord = uint2(clamp(uv * float2(coverageSize),
                                                    float2(0.0),
                                                    float2(coverageSize - uint2(1))));
            const float4 coverageSample = coverageTex.read(coverageCoord);
            const float coverage = clamp((u.params.z > 1.5) ? coverageSample.r : coverageSample.a,
                                         0.0,
                                         1.0);
            if (coverage <= (1.0 / 255.0)) {
                discard_fragment();
            }
        }
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    const uint2 motionSize = uint2(motionTex.get_width(), motionTex.get_height());
    if (u.params.w < -3.5 && u.params.w > -4.5) {
        return float4(float2(motionSize) / max(u.params.xy, float2(1.0)), 0.0, 1.0);
    }
    const uint2 motionCoord = uint2(clamp(uv * float2(motionSize),
                                          float2(0.0),
                                          float2(motionSize - uint2(1))));
    const float2 sampledMotion = motionTex.sample(samp, uv).rg;
    const float2 readMotion = motionTex.read(motionCoord).rg;
    if (u.params.w < -2.5 && u.params.w > -3.5) {
        return float4(abs(sampledMotion) * u.params.xy, 0.0, 1.0);
    }
    if (u.params.w < -4.5 && u.params.w > -5.5) {
        const bool hasNan = any(isnan(sampledMotion));
        const bool hasInf = any(isinf(sampledMotion));
        const bool hasValue = hasNan || hasInf ||
            max(abs(sampledMotion.x), abs(sampledMotion.y)) > max(u.params.x, 1.0e-8);
        return float4(hasValue ? 1.0 : 0.0,
                      (hasNan || hasInf) ? 1.0 : 0.0,
                      0.0,
                      1.0);
    }
    if (u.params.w < -5.5 && u.params.w > -6.5) {
        return float4(abs(readMotion) * u.params.xy, 0.0, 1.0);
    }
    float2 motion = sampledMotion * u.params.xy;
    if (u.params.z > 0.5) {
        const uint2 coverageSize = uint2(coverageTex.get_width(), coverageTex.get_height());
        const uint2 coverageCoord = uint2(clamp(uv * float2(coverageSize),
                                                float2(0.0),
                                                float2(coverageSize - uint2(1))));
        const float4 coverageSample = coverageTex.read(coverageCoord);
        const float coverage = clamp((u.params.z > 1.5) ? coverageSample.r : coverageSample.a,
                                     0.0,
                                     1.0);
        if (coverage <= (1.0 / 255.0)) {
            discard_fragment();
        }
    }
    if (u.params.w > 0.5 &&
        max(abs(motion.x), abs(motion.y)) <= 1.0e-6) {
        discard_fragment();
    }
    return float4(motion, 0.0, 1.0);
}

struct MotionCopyCoverageOut {
    float4 motion [[color(0)]];
    float coverage [[color(1)]];
};

fragment MotionCopyCoverageOut fs_motion_copy_coverage(VSOut in [[stage_in]],
                                                       constant MotionCopyUniforms& u [[buffer(0)]],
                                                       texture2d<float> motionTex [[texture(0)]],
                                                       texture2d<float> coverageTex [[texture(1)]],
                                                       sampler samp [[sampler(0)]]) {
    MotionCopyCoverageOut out;
    if (u.params.w < -0.5 && u.params.w > -1.5) {
        out.motion = float4(u.params.xy, 0.0, 1.0);
        out.coverage = 1.0;
        return out;
    }
    const float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    if (u.params.w < -1.5 && u.params.w > -2.5) {
        out.motion = float4(uv, 0.0, 1.0);
        out.coverage = 1.0;
        return out;
    }
    if (u.params.w < -6.5 && u.params.w > -7.5) {
        float coverage = 1.0;
        if (u.params.z > 0.5) {
            const uint2 coverageSize = uint2(coverageTex.get_width(), coverageTex.get_height());
            const uint2 coverageCoord = uint2(clamp(uv * float2(coverageSize),
                                                    float2(0.0),
                                                    float2(coverageSize - uint2(1))));
            const float4 coverageSample = coverageTex.read(coverageCoord);
            coverage = clamp((u.params.z > 1.5) ? coverageSample.r : coverageSample.a,
                             0.0,
                             1.0);
            if (coverage <= (1.0 / 255.0)) {
                discard_fragment();
            }
        }
        out.motion = float4(0.0, 0.0, 0.0, 1.0);
        out.coverage = coverage;
        return out;
    }
    const uint2 motionSize = uint2(motionTex.get_width(), motionTex.get_height());
    if (u.params.w < -3.5 && u.params.w > -4.5) {
        out.motion = float4(float2(motionSize) / max(u.params.xy, float2(1.0)), 0.0, 1.0);
        out.coverage = 1.0;
        return out;
    }
    const uint2 motionCoord = uint2(clamp(uv * float2(motionSize),
                                          float2(0.0),
                                          float2(motionSize - uint2(1))));
    const float2 sampledMotion = motionTex.sample(samp, uv).rg;
    const float2 readMotion = motionTex.read(motionCoord).rg;
    if (u.params.w < -2.5 && u.params.w > -3.5) {
        out.motion = float4(abs(sampledMotion) * u.params.xy, 0.0, 1.0);
        out.coverage = 1.0;
        return out;
    }
    if (u.params.w < -4.5 && u.params.w > -5.5) {
        const bool hasNan = any(isnan(sampledMotion));
        const bool hasInf = any(isinf(sampledMotion));
        const bool hasValue = hasNan || hasInf ||
            max(abs(sampledMotion.x), abs(sampledMotion.y)) > max(u.params.x, 1.0e-8);
        out.motion = float4(hasValue ? 1.0 : 0.0,
                            (hasNan || hasInf) ? 1.0 : 0.0,
                            0.0,
                            1.0);
        out.coverage = hasValue ? 1.0 : 0.0;
        return out;
    }
    if (u.params.w < -5.5 && u.params.w > -6.5) {
        out.motion = float4(abs(readMotion) * u.params.xy, 0.0, 1.0);
        out.coverage = 1.0;
        return out;
    }

    float coverage = 1.0;
    if (u.params.z > 0.5) {
        const uint2 coverageSize = uint2(coverageTex.get_width(), coverageTex.get_height());
        const uint2 coverageCoord = uint2(clamp(uv * float2(coverageSize),
                                                float2(0.0),
                                                float2(coverageSize - uint2(1))));
        const float4 coverageSample = coverageTex.read(coverageCoord);
        coverage = clamp((u.params.z > 1.5) ? coverageSample.r : coverageSample.a,
                         0.0,
                         1.0);
        if (coverage <= (1.0 / 255.0)) {
            discard_fragment();
        }
    }

    float2 motion = sampledMotion * u.params.xy;
    if (u.params.w > 0.5 &&
        max(abs(motion.x), abs(motion.y)) <= 1.0e-6) {
        discard_fragment();
    }
    out.motion = float4(motion, 0.0, 1.0);
    out.coverage = coverage;
    return out;
}

	fragment float4 fs_motion_coverage(VSOut in [[stage_in]],
	                                   constant MotionCopyUniforms& u [[buffer(0)]],
	                                   texture2d<float> coverageTex [[texture(0)]],
	                                   sampler samp [[sampler(0)]]) {
	    const float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    const uint2 coverageSize = uint2(coverageTex.get_width(), coverageTex.get_height());
    const uint2 coverageCoord = uint2(clamp(uv * float2(coverageSize),
	                                            float2(0.0),
	                                            float2(coverageSize - uint2(1))));
	    const float4 coverageSample = coverageTex.read(coverageCoord);
	    float coverage = 0.0;
	    if (u.params.z > 2.5) {
	        const float threshold = max(u.params.x, 1.0e-6);
	        coverage = (max(abs(coverageSample.r), abs(coverageSample.g)) > threshold) ? 1.0 : 0.0;
	    } else {
	        coverage = clamp((u.params.z > 1.5) ? coverageSample.r : coverageSample.a,
	                         0.0,
	                         1.0);
	    }
	    if (coverage <= (1.0 / 255.0)) {
	        discard_fragment();
	    }
    return float4(coverage, 0.0, 0.0, 1.0);
}
)MSL";
}

const char* MetalShaderLibrary::waterWavesMSL() {
    // v0.2：最小动效证明 shader（非真实 WE shader），只要能在 10 秒内稳定变化即可。
    return R"MSL(
fragment float4 fs_water_waves(VSOut in [[stage_in]],
                              constant Uniforms& u [[buffer(0)]],
                              texture2d<float> tex0 [[texture(0)]],
                              texture2d<float> maskTex [[texture(1)]],
                              sampler samp [[sampler(0)]]) {
    float2 uv = in.uv;
    float2 uvMask = clamp(in.uv, float2(0.0), float2(1.0));
    if (u.maskFlipY > 0.5) uvMask.y = 1.0 - uvMask.y;
    const float mask = maskTex.sample(samp, uvMask).r;
    // 轻微的波纹扭曲，确保画面随 time 变化
    float t = u.time;
    float wave = sin((uv.y * 10.0 + t * 1.7)) * 0.006 * mask;
    float wave2 = cos((uv.x * 14.0 + t * 1.1)) * 0.004 * mask;
    uv += float2(wave, wave2);
    uv = clamp(uv, float2(0.0), float2(1.0));
    return tex0.sample(samp, uv);
}

// 有些导出的 masks/* 语义是“白=禁止/固定、黑=允许”，因此需要反转。
fragment float4 fs_water_waves_inv(VSOut in [[stage_in]],
                                  constant Uniforms& u [[buffer(0)]],
                                  texture2d<float> tex0 [[texture(0)]],
                                  texture2d<float> maskTex [[texture(1)]],
                                  sampler samp [[sampler(0)]]) {
    float2 uv = in.uv;
    float2 uvMask = clamp(in.uv, float2(0.0), float2(1.0));
    if (u.maskFlipY > 0.5) uvMask.y = 1.0 - uvMask.y;
    const float mask = 1.0 - maskTex.sample(samp, uvMask).r;
    float t = u.time;
    float wave = sin((uv.y * 10.0 + t * 1.7)) * 0.006 * mask;
    float wave2 = cos((uv.x * 14.0 + t * 1.1)) * 0.004 * mask;
    uv += float2(wave, wave2);
    uv = clamp(uv, float2(0.0), float2(1.0));
    return tex0.sample(samp, uv);
}
)MSL";
}

const char* MetalShaderLibrary::foliageSwayMSL() {
    return R"MSL(
fragment float4 fs_foliage_sway(VSOut in [[stage_in]],
                               constant Uniforms& u [[buffer(0)]],
                               texture2d<float> tex0 [[texture(0)]],
                               texture2d<float> maskTex [[texture(1)]],
                               sampler samp [[sampler(0)]]) {
    float2 uv = in.uv;
    float t = u.time;
    // 上半部分摆动更明显
    float2 uvMask = clamp(in.uv, float2(0.0), float2(1.0));
    if (u.maskFlipY > 0.5) uvMask.y = 1.0 - uvMask.y;
    const float mask = maskTex.sample(samp, uvMask).r;
    float strength = smoothstep(0.2, 1.0, uv.y) * mask;
    float sway = sin(t * 2.2 + uv.y * 8.0) * 0.005 * strength;
    uv.x += sway;
    uv = clamp(uv, float2(0.0), float2(1.0));
    return tex0.sample(samp, uv);
}

fragment float4 fs_foliage_sway_inv(VSOut in [[stage_in]],
                                   constant Uniforms& u [[buffer(0)]],
                                   texture2d<float> tex0 [[texture(0)]],
                                   texture2d<float> maskTex [[texture(1)]],
                                   sampler samp [[sampler(0)]]) {
    float2 uv = in.uv;
    float t = u.time;
    float2 uvMask = clamp(in.uv, float2(0.0), float2(1.0));
    if (u.maskFlipY > 0.5) uvMask.y = 1.0 - uvMask.y;
    const float mask = 1.0 - maskTex.sample(samp, uvMask).r;
    float strength = smoothstep(0.2, 1.0, uv.y) * mask;
    float sway = sin(t * 2.2 + uv.y * 8.0) * 0.005 * strength;
    uv.x += sway;
    uv = clamp(uv, float2(0.0), float2(1.0));
    return tex0.sample(samp, uv);
}

fragment float4 fs_mask_alpha(VSOut in [[stage_in]],
                             constant Uniforms& u [[buffer(0)]],
                             texture2d<float> tex0 [[texture(0)]],
                             sampler samp [[sampler(0)]]) {
    (void)u;
    const float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    const float a = tex0.sample(samp, uv).a;
    return float4(a, a, a, 1.0);
}

static inline float foliage_base_mask(float3 c) {
    const float g = c.g;
    const float other = max(c.r, c.b);
    return smoothstep(0.05, 0.25, g - other * 0.75);
}

fragment float4 fs_mask_foliage_near(VSOut in [[stage_in]],
                                    constant Uniforms& u [[buffer(0)]],
                                    texture2d<float> tex0 [[texture(0)]],
                                    sampler samp [[sampler(0)]]) {
    (void)u;
    const float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    const float3 c = tex0.sample(samp, uv).rgb;
    // Near layer: stronger green + mostly bottom. Make near/far bands mostly non-overlapping.
    float m = foliage_base_mask(c);
    m *= smoothstep(0.08, 0.22, c.g - max(c.r, c.b) * 0.85);
    const float bottom = smoothstep(0.0, 0.55, 1.0 - uv.y);
    const float fadeOut = 1.0 - smoothstep(0.52, 0.62, uv.y);
    m *= bottom * fadeOut;
    return float4(m, m, m, 1.0);
}

fragment float4 fs_mask_foliage_far(VSOut in [[stage_in]],
                                   constant Uniforms& u [[buffer(0)]],
                                   texture2d<float> tex0 [[texture(0)]],
                                   sampler samp [[sampler(0)]]) {
    (void)u;
    const float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    const float3 c = tex0.sample(samp, uv).rgb;
    // Far layer: allow weaker green and mostly upper.
    float m = foliage_base_mask(c);
    m *= smoothstep(0.02, 0.18, c.g - max(c.r, c.b) * 0.70);
    const float top = smoothstep(0.58, 0.95, uv.y);
    m *= top;
    return float4(m, m, m, 1.0);
}

fragment float4 fs_mask_water(VSOut in [[stage_in]],
                             constant Uniforms& u [[buffer(0)]],
                             texture2d<float> tex0 [[texture(0)]],
                             sampler samp [[sampler(0)]]) {
    (void)u;
    const float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    const float3 c = tex0.sample(samp, uv).rgb;
    const float b = c.b;
    const float other = max(c.r, c.g);
    // blue-dominance heuristic
    float m = smoothstep(0.05, 0.25, b - other * 0.75);
    // Water is usually lower; reduce top contribution.
    m *= smoothstep(0.0, 0.75, 1.0 - uv.y);
    return float4(m, m, m, 1.0);
}

fragment float4 fs_debug_mask_green(VSOut in [[stage_in]],
                                    constant Uniforms& u [[buffer(0)]],
                                    texture2d<float> tex0 [[texture(0)]],
                                    texture2d<float> maskTex [[texture(1)]],
                                    sampler samp [[sampler(0)]]) {
    (void)tex0;
    float2 uvMask = clamp(in.uv, float2(0.0), float2(1.0));
    if (u.maskFlipY > 0.5) uvMask.y = 1.0 - uvMask.y;
    const float mask = saturate(maskTex.sample(samp, uvMask).r);
    return float4(0.0, 1.0, 0.0, mask);
}
)MSL";
}

std::string MetalShaderLibrary::combinedSource() {
    std::string s;
    s += fullscreenTriangleMSL();
    s += "\n";
    s += imageSampleMSL();
    s += "\n";
    s += copyMSL();
    s += "\n";
    s += maskedEffectReconstructMSL();
    s += "\n";
    s += bloomMSL();
    s += "\n";
    s += motionCopyMSL();
    s += "\n";
    s += waterWavesMSL();
    s += "\n";
    s += foliageSwayMSL();
    s += "\n";
    s += particlesMSL();
    return s;
}

} // namespace Metal
