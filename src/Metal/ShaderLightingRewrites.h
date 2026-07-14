#pragma once

#include <string>

namespace Metal {

inline void injectLightingV1Requirement(std::string& src, bool isVertex) {
    if (isVertex) return;
    const size_t requirePos = src.find("#require LightingV1");
    if (requirePos == std::string::npos) return;
    if (src.find("PerformLighting_V1(") != std::string::npos &&
        src.find("WE injected LightingV1") != std::string::npos) {
        return;
    }

    static const char kLightingV1[] = R"GLSL(
// WE injected LightingV1: basic direct-light path for model/particle shaders.
#if defined(LIGHTS_POINT) && LIGHTS_POINT > 0
uniform vec4 g_LPoint_Color[LIGHTS_POINT];
uniform vec4 g_LPoint_Origin[LIGHTS_POINT];
#endif

#if defined(LIGHTS_SPOT) && LIGHTS_SPOT > 0
uniform vec4 g_LSpot_Color[LIGHTS_SPOT];
uniform vec4 g_LSpot_Origin[LIGHTS_SPOT];
uniform vec4 g_LSpot_Direction[LIGHTS_SPOT];
#endif

#if defined(LIGHTS_TUBE) && LIGHTS_TUBE > 0
uniform vec4 g_LTube_Color[LIGHTS_TUBE];
uniform vec4 g_LTube_OriginA[LIGHTS_TUBE];
uniform vec4 g_LTube_OriginB[LIGHTS_TUBE];
#endif

#if defined(LIGHTS_DIRECTIONAL) && LIGHTS_DIRECTIONAL > 0
uniform vec4 g_LDirectional_Color[LIGHTS_DIRECTIONAL];
uniform vec4 g_LDirectional_Direction[LIGHTS_DIRECTIONAL];
#if defined(LIGHTS_SHADOW_MAPPING) && LIGHTS_SHADOW_MAPPING
uniform mat4 g_LFeature_ShadowProjection[LIGHTS_DIRECTIONAL * 3];
uniform vec4 g_LFeature_ShadowProjectionTransform[LIGHTS_DIRECTIONAL * 3];
#endif
#endif

vec3 WE_LightingV1ClosestPointOnSegment(vec3 p, vec3 a, vec3 b)
{
    vec3 ab = b - a;
    float abLen2 = max(dot(ab, ab), 0.000001);
    float t = saturate(dot(p - a, ab) / abLen2);
    return a + ab * t;
}

vec3 PerformLighting_V1(vec3 worldPos, vec3 albedo, vec3 normal, vec3 viewDir,
    vec3 specularTint, vec3 baseReflectance, float roughness, float metallic)
{
    vec3 N = normalize(normal);
    vec3 V = normalize(viewDir);
    vec3 light = CAST3(0.0);

#if defined(LIGHTS_POINT) && LIGHTS_POINT > 0
    for (int i = 0; i < LIGHTS_POINT; ++i) {
        vec4 color = g_LPoint_Color[i];
        vec4 origin = g_LPoint_Origin[i];
        float radius = max(origin.w, 0.0001);
        light += ComputePBRLightShadow(N, origin.xyz - worldPos, V, albedo,
            color.rgb * max(color.a, 0.0), radius, 2.0,
            specularTint, baseReflectance, roughness, metallic, 1.0);
    }
#endif

#if defined(LIGHTS_SPOT) && LIGHTS_SPOT > 0
    for (int i = 0; i < LIGHTS_SPOT; ++i) {
        vec4 color = g_LSpot_Color[i];
        vec4 origin = g_LSpot_Origin[i];
        vec4 direction = g_LSpot_Direction[i];
        vec3 L = origin.xyz - worldPos;
        vec3 lightToSurface = normalize(-L);
        float cone = dot(lightToSurface, normalize(direction.xyz));
        float innerCone = mix(direction.w, 1.0, 0.5);
        float coneAttenuation = smoothstep(direction.w, innerCone, cone);
        if (coneAttenuation > 0.0) {
            float radius = max(origin.w, 0.0001);
            light += ComputePBRLightShadow(N, L, V, albedo,
                color.rgb * max(color.a, 0.0) * coneAttenuation, radius, 1.0,
                specularTint, baseReflectance, roughness, metallic, 1.0);
        }
    }
#endif

#if defined(LIGHTS_TUBE) && LIGHTS_TUBE > 0
    for (int i = 0; i < LIGHTS_TUBE; ++i) {
        vec4 color = g_LTube_Color[i];
        vec3 closest = WE_LightingV1ClosestPointOnSegment(
            worldPos, g_LTube_OriginA[i].xyz, g_LTube_OriginB[i].xyz);
        float radius = max(g_LTube_OriginA[i].w, 0.0001);
        light += ComputePBRLightShadow(N, closest - worldPos, V, albedo,
            color.rgb * max(color.a, 0.0), radius, 1.0,
            specularTint, baseReflectance, roughness, metallic, 1.0);
    }
#endif

#if defined(LIGHTS_DIRECTIONAL) && LIGHTS_DIRECTIONAL > 0
    for (int i = 0; i < LIGHTS_DIRECTIONAL; ++i) {
        vec4 color = g_LDirectional_Color[i];
        vec3 L = normalize(g_LDirectional_Direction[i].xyz);
#if defined(LIGHTS_SHADOW_MAPPING) && LIGHTS_SHADOW_MAPPING
        int projection0 = i * 3;
        int projection1 = projection0 + 1;
        int projection2 = projection0 + 2;
        vec4 projected0 = CalculateProjectedCoordsCascades(
            worldPos, g_LFeature_ShadowProjection[projection0]);
        vec4 projected1 = CalculateProjectedCoordsCascades(
            worldPos, g_LFeature_ShadowProjection[projection1]);
        vec4 projected2 = CalculateProjectedCoordsCascades(
            worldPos, g_LFeature_ShadowProjection[projection2]);
        vec4 projected = mix(projected0, projected1, projected0.w);
        projected = mix(projected, projected2, projected1.w);
        vec4 atlasTransform = mix(
            g_LFeature_ShadowProjectionTransform[projection0],
            g_LFeature_ShadowProjectionTransform[projection1], projected0.w);
        atlasTransform = mix(
            atlasTransform,
            g_LFeature_ShadowProjectionTransform[projection2], projected1.w);
        float shadowFactor = max(
            projected2.w,
            PerformShadowMapping(projected.xyz, atlasTransform));
#else
        float shadowFactor = 1.0;
#endif
        light += ComputePBRLightShadowInfinite(N, L, V, albedo,
            color.rgb * max(color.a, 0.0),
            specularTint, baseReflectance, roughness, metallic, shadowFactor);
    }
#endif

    return light;
}

)GLSL";

    src.insert(requirePos, kLightingV1);
}

} // namespace Metal
