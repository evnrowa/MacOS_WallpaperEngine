// SceneRendererWEBuiltinUniforms.mm — Packed WE builtin uniform ownership extracted from SceneRendererDraw.mm.
#import "SceneRenderer.h"

#import <Foundation/Foundation.h>

#include "Assets/TextureLoader.h"
#include "Metal/RenderTargetPool.h"
#include "Metal/WEEffectPipelineCache.h"
#include "Metal/EffectDomainTransform.h"
#include "MetalTextureQuery.h"
#include "SceneClockUniforms.h"
#include "SceneRuntime.h"
#include "UniformWrite.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string_view>
#include <vector>

namespace SceneRuntime {

const glm::vec4& SceneRenderer::resolveWETextureResolutionCtx(
    int slot,
    const std::array<id<MTLTexture>, 16>& texSlots,
    const std::array<std::string, 16>* textureNames,
    std::array<glm::vec4, 16>& textureResolutionCache,
    std::array<bool, 16>& textureResolutionReady) {
        const int i = (slot >= 0 && slot < 16) ? slot : 0;
        if (!textureResolutionReady[i]) {
            glm::vec4 r = texResolution(texSlots[i]);
            if (textureNames && !(*textureNames)[i].empty()) {
                if (auto tr = m_textures.texResolution((*textureNames)[i])) {
                    r = glm::vec4(tr->texWidth, tr->texHeight, tr->realWidth, tr->realHeight);
                }
            }
            if (auto authSz = m_rts.authoredSizeFor(texSlots[i])) {
                r = glm::vec4((float)authSz->first, (float)authSz->second,
                              (float)authSz->first, (float)authSz->second);
            }
            if (m_activeEffectDomainTransform &&
                m_activeEffectDomainTransform->active &&
                m_activeEffectDomainTransform->logicalTextureResolution[i]) {
                r = *m_activeEffectDomainTransform->logicalTextureResolution[i];
            }
            textureResolutionCache[i] = r;
            textureResolutionReady[i] = true;
        }
        return textureResolutionCache[i];
}

void SceneRenderer::applyWEPackedBuiltinUniformsCtx(
    const Metal::WEUniformLayout& layout,
    std::vector<uint8_t>& ubo,
    const Metal::WEPipeline& pipeline,
    const SceneRuntime& scene,
    float shaderTimeSeconds,
    float timeSeconds,
    float motionDeltaTime,
    float objectAlpha,
    const glm::vec4& objectColor4,
    const glm::vec4& foldedObjectColor4,
    const std::optional<glm::mat4>& modelMatrix,
    const std::optional<glm::mat4>& modelViewProjMatrix,
    const glm::mat4& effectTexProjection,
    const glm::mat4& effectTexProjectionInverse,
    const glm::vec2& mousePos,
    const glm::vec2& mousePosLast,
    const glm::vec4& pointerState,
    id<MTLTexture> dst,
    const std::optional<glm::mat4>& viewProjMatrix,
    const std::optional<glm::vec4>& activeSpritesheetUv,
    const std::array<id<MTLTexture>, 16>& texSlots,
    const std::array<std::string, 16>* textureNames,
    std::array<glm::vec4, 16>& textureResolutionCache,
    std::array<bool, 16>& textureResolutionReady) {
        auto writeFloatArrayMember = [&](const Metal::WEUniformMember* m, const float* values, size_t count) {
            if (!m || values == nullptr || count == 0) return;
            if (m->size >= count * 16) {
                for (size_t i = 0; i < count; ++i) {
                    const size_t offset = (size_t)m->offset + i * 16;
                    if (offset + sizeof(float) > ubo.size()) break;
                    ::memcpy(ubo.data() + offset, values + i, sizeof(float));
                }
                return;
            }
            writeUniform(ubo, *m, values, std::min((size_t)m->size, count * sizeof(float)));
        };
        writeFloatArrayMember(layout.findBuiltin(Metal::BuiltinSlot::g_AudioSpectrum16Left),  scene.audio.spectrum16.data(), scene.audio.spectrum16.size());
        writeFloatArrayMember(layout.findBuiltin(Metal::BuiltinSlot::g_AudioSpectrum16Right), scene.audio.spectrum16.data(), scene.audio.spectrum16.size());
        writeFloatArrayMember(layout.findBuiltin(Metal::BuiltinSlot::g_AudioSpectrum32Left),  scene.audio.spectrum32.data(), scene.audio.spectrum32.size());
        writeFloatArrayMember(layout.findBuiltin(Metal::BuiltinSlot::g_AudioSpectrum32Right), scene.audio.spectrum32.data(), scene.audio.spectrum32.size());
        writeFloatArrayMember(layout.findBuiltin(Metal::BuiltinSlot::g_AudioSpectrum64Left),  scene.audio.spectrum64.data(), scene.audio.spectrum64.size());
        writeFloatArrayMember(layout.findBuiltin(Metal::BuiltinSlot::g_AudioSpectrum64Right), scene.audio.spectrum64.data(), scene.audio.spectrum64.size());

        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Time)) {
            const float v = shaderTimeSeconds;
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Frametime)) {
            const float v = std::max(0.0f, motionDeltaTime);
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Daytime)) {
            const float v = sceneDaytimeFraction(timeSeconds);
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_MotionDeltaTime)) {
            const float v = std::max(0.0f, motionDeltaTime);
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Brightness)) {
            const float v = 1.0f;
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_UserAlpha)) {
            const float v = objectAlpha;
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Alpha)) {
            const float v = objectAlpha;
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Color)) {
            const glm::vec3 v(objectColor4.x, objectColor4.y, objectColor4.z);
            writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LightAmbientColor)) {
            writeUniform(ubo, *m, &scene.lightAmbient[0], sizeof(float) * 3);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LightSkylightColor)) {
            writeUniform(ubo, *m, &scene.lightSkylight[0], sizeof(float) * 3);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LPoint_Color)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.pointColor);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LPoint_Origin)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.pointOrigin);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LSpot_Color)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.spotColor);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LSpot_Origin)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.spotOrigin);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LSpot_Direction)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.spotDirection);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LTube_Color)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.tubeColor);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LTube_OriginA)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.tubeOriginA);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LTube_OriginB)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.tubeOriginB);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LDirectional_Color)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.directionalColor);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LDirectional_Direction)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.directionalDirection);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LFeature_ShadowProjection)) {
            writeUniformMat4Array(ubo, *m, m_activeSceneLights.shadowProjection);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LFeature_ShadowProjectionTransform)) {
            writeUniformVec4Array(ubo, *m, m_activeSceneLights.shadowProjectionTransform);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Texture6Texel)) {
            if (m_activeSceneLights.directionalShadowAtlas) {
                const float width = std::max<float>(
                    1.0f, (float)m_activeSceneLights.directionalShadowAtlas.width);
                const float height = std::max<float>(
                    1.0f, (float)m_activeSceneLights.directionalShadowAtlas.height);
                const glm::vec4 texel(1.0f / width, 1.0f / height, width, height);
                writeUniform(ubo, *m, &texel[0], sizeof(texel));
            }
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LightsPosition)) {
            writeUniformVec3ArrayStd140(ubo, *m, m_activeSceneLights.legacyPositions, m_activeSceneLights.legacyCount);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LightsColorPremultiplied)) {
            writeUniformArray(ubo, *m, m_activeSceneLights.legacyColorPremultiplied, (size_t)3);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_LightsColorRadius)) {
            writeUniformArray(ubo, *m, m_activeSceneLights.legacyColorRadius, m_activeSceneLights.legacyCount);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ModelViewProjectionMatrix)) {
            const glm::mat4 v = modelViewProjMatrix.value_or(glm::mat4(1.0f));
            writeUniform(ubo, *m, &v[0][0], sizeof(float) * 16);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ModelViewProjectionMatrixInverse)) {
            const glm::mat4 v = modelViewProjMatrix.has_value() ? glm::inverse(*modelViewProjMatrix) : glm::mat4(1.0f);
            writeUniform(ubo, *m, &v[0][0], sizeof(float) * 16);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ModelMatrix)) {
            const glm::mat4 v = modelMatrix.value_or(glm::mat4(1.0f));
            writeUniform(ubo, *m, &v[0][0], sizeof(float) * 16);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ModelMatrixInverse)) {
            const glm::mat4 v = modelMatrix.has_value() ? glm::inverse(*modelMatrix) : glm::mat4(1.0f);
            writeUniform(ubo, *m, &v[0][0], sizeof(float) * 16);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_EffectTextureProjectionMatrix)) {
            writeUniform(ubo, *m, &effectTexProjection[0][0], sizeof(float) * 16);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_EffectTextureProjectionMatrixInverse)) {
            writeUniform(ubo, *m, &effectTexProjectionInverse[0][0], sizeof(float) * 16);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ParallaxPosition)) {
            // real-WE g_ParallaxPosition = 0.5 + disp (range
            // [0.5 - m/2, 0.5 + m/2]).  Previously we divided by m to
            // expand to [0, 1], which overshoots and makes the
            // depthparallax shift 1/m× bigger than the per-object
            // camera parallax translation (they're supposed to match
            // at depth=0 / horizon).
            // SCENE_DEPTHPARALLAX=0 pins to (0.5, 0.5) = disabled.
            // SCENE_DEPTHPARALLAX=raw uses raw mousePos01 (old behavior).
            static const int kDepthParallaxMode = []() {
                const char* s = std::getenv("SCENE_DEPTHPARALLAX");
                if (!s || !*s) return 1;  // default: smoothed disp (shader active)
                if (std::string_view(s) == "0") return 0;
                if (std::string_view(s) == "raw") return 2;
                return 1;
            }();
            glm::vec2 v(0.5f, 0.5f);
            if (kDepthParallaxMode == 1) {
                v = glm::vec2(
                    std::clamp(scene.parallaxDisplacement.x + 0.5f, 0.0f, 1.0f),
                    std::clamp(scene.parallaxDisplacement.y + 0.5f, 0.0f, 1.0f));
            } else if (kDepthParallaxMode == 2) {
                v = scene.mousePos01.value_or(glm::vec2(0.5f, 0.5f));
            }
            writeUniform(ubo, *m, &v[0], sizeof(float) * 2);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_PointerPosition)) {
            writeUniform(ubo, *m, &mousePos[0], sizeof(float) * 2);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_PointerPositionLast)) {
            writeUniform(ubo, *m, &mousePosLast[0], sizeof(float) * 2);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_PointerState)) {
            writeUniform(ubo, *m, &pointerState[0], sizeof(float) * 4);
        }
        if (!pipeline.hasDefaultGScale) {
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Scale)) {
                const glm::vec2 v(1.0f, 1.0f);
                writeUniform(ubo, *m, &v[0], sizeof(float) * 2);
            }
        }
        if (!pipeline.hasDefaultGSensitivity) {
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Sensitivity)) {
                const float v = 1.0f;
                writeUniform(ubo, *m, &v, sizeof(float));
            }
        }
        if (!pipeline.hasDefaultGCenter) {
            if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Center)) {
                const float v = 0.3f;
                writeUniform(ubo, *m, &v, sizeof(float));
            }
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Screen)) {
            const bool logical = m_activeEffectDomainTransform &&
                m_activeEffectDomainTransform->active &&
                m_activeEffectDomainTransform->overrideDestinationExtent;
            const float width = logical
                ? m_activeEffectDomainTransform->logicalDestinationExtent.x
                : (float)dst.width;
            const float height = logical
                ? m_activeEffectDomainTransform->logicalDestinationExtent.y
                : (float)dst.height;
            const glm::vec3 v(width, height,
                              height / std::max(1.0f, width));
            writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_ViewProjectionMatrix)) {
            const glm::mat4 v = viewProjMatrix.value_or(glm::mat4(1.0f));
            writeUniform(ubo, *m, &v[0][0], sizeof(float) * 16);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_EyePosition)) {
            const glm::vec3 v = scene.cameraEye;
            writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
        }
        if (const auto* m = layout.find("g_Texture3MipMapInfo")) {
            id<MTLTexture> tex = texSlots[3];
            const float v = (!tex || tex.mipmapLevelCount <= 1)
                ? 0.0f
                : (float)(tex.mipmapLevelCount - 1);
            writeUniform(ubo, *m, &v, sizeof(float));
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Color4)) {
            // 乘入 objectAlpha 到 alpha 通道：某些 WE shader（如 genericimage4）
            // 只有 g_Color4 承载 alpha，没有单独的 g_Alpha / g_UserAlpha 读取。
            // 不乘则动画化的 alpha（如火焰 flipbook）不会可见。
            //
            // In premul mode the whole vec4 must scale — otherwise RGB stays
            // bright while only the alpha field shrinks, breaking
            // premul invariant downstream.
            const glm::vec4& c4 = foldedObjectColor4;
            writeUniform(ubo, *m, &c4[0], sizeof(float) * 4);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_CompositeColor)) {
            const glm::vec3 v(objectColor4.x, objectColor4.y, objectColor4.z);
            writeUniform(ubo, *m, &v[0], sizeof(float) * 3);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_TexelSize)) {
            const glm::vec2 v(1.0f / std::max(1.0f, scene.orthoSize.x), 1.0f / std::max(1.0f, scene.orthoSize.y));
            writeUniform(ubo, *m, &v[0], sizeof(float) * 2);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_TexelSizeHalf)) {
            const glm::vec2 v(0.5f / std::max(1.0f, scene.orthoSize.x), 0.5f / std::max(1.0f, scene.orthoSize.y));
            writeUniform(ubo, *m, &v[0], sizeof(float) * 2);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Texture0Translation)) {
            const glm::vec2 v = activeSpritesheetUv
                ? glm::vec2(activeSpritesheetUv->x, activeSpritesheetUv->y)
                : glm::vec2(0.0f, 0.0f);
            writeUniform(ubo, *m, &v[0], sizeof(float) * 2);
        }
        if (const auto* m = layout.findBuiltin(Metal::BuiltinSlot::g_Texture0Rotation)) {
            const glm::vec4 v = activeSpritesheetUv
                ? glm::vec4(activeSpritesheetUv->z, 0.0f, 0.0f, activeSpritesheetUv->w)
                : glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            writeUniform(ubo, *m, &v[0], sizeof(float) * 4);
        }
        for (int i = 0; i < 16; ++i) {
            const auto slot = (Metal::BuiltinSlot)((int)Metal::BuiltinSlot::g_TextureResolution_0 + i);
            if (const auto* m = layout.findBuiltin(slot)) {
                const glm::vec4& r = resolveWETextureResolutionCtx(
                    i, texSlots, textureNames,
                    textureResolutionCache, textureResolutionReady);
                writeUniform(ubo, *m, &r[0], sizeof(float) * 4);
            }
        }
        // Note: g_Bones is handled as a separate buffer binding below, not via UBO.
}

} // namespace SceneRuntime
