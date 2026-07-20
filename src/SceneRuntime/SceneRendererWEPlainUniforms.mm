// SceneRendererWEPlainUniforms.mm — Plain WE uniform ownership extracted from SceneRendererDraw.mm.
#import "SceneRenderer.h"

#import <Foundation/Foundation.h>

#include "Metal/WEEffectPipelineCache.h"
#include "Metal/EffectDomainTransform.h"
#include "SceneClockUniforms.h"
#include "SceneRendererHelpers.h"
#include "UserSettingAccessors.h"
#include "WallpaperEngine/Logging/Log.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace SceneRuntime {

static void writePlainBytes(std::vector<uint8_t>& buffer, const void* data, size_t length) {
    ::memcpy(buffer.data(), data, std::min(buffer.size(), length));
}

static float plainWaveBoost(const char* name) {
    const char* value = ::getenv(name);
    if (!value || !value[0]) return 1.0f;
    try {
        return std::stof(std::string(value));
    } catch (...) {
        return 1.0f;
    }
}

static std::vector<uint8_t>& initializePlainUniform(
    const Metal::WEPlainUniform& uniform,
    std::vector<uint8_t>& scratch,
    const std::vector<float>* boneAlphas,
    const SceneRuntime& scene) {
    auto& buffer = prepareZeroedScratch(scratch, uniform.byteSize);
    if (uniform.role == Metal::WEPlainUniform::Role::BonesAlpha) {
        const size_t floatCount = buffer.size() / sizeof(float);
        float* out = reinterpret_cast<float*>(buffer.data());
        std::fill(out, out + floatCount, 1.0f);
        if (boneAlphas && !boneAlphas->empty()) {
            const size_t count = std::min(floatCount, boneAlphas->size());
            ::memcpy(out, boneAlphas->data(), count * sizeof(float));
        }
    }

    switch (uniform.builtinSlot) {
        case Metal::BuiltinSlot::g_AudioSpectrum16Left:
        case Metal::BuiltinSlot::g_AudioSpectrum16Right:
            writePlainBytes(buffer, scene.audio.spectrum16.data(),
                            scene.audio.spectrum16.size() * sizeof(float));
            break;
        case Metal::BuiltinSlot::g_AudioSpectrum32Left:
        case Metal::BuiltinSlot::g_AudioSpectrum32Right:
            writePlainBytes(buffer, scene.audio.spectrum32.data(),
                            scene.audio.spectrum32.size() * sizeof(float));
            break;
        case Metal::BuiltinSlot::g_AudioSpectrum64Left:
        case Metal::BuiltinSlot::g_AudioSpectrum64Right:
            writePlainBytes(buffer, scene.audio.spectrum64.data(),
                            scene.audio.spectrum64.size() * sizeof(float));
            break;
        default:
            break;
    }

    if (uniform.hasDefaultValues && !uniform.defaultValues.empty()) {
        const auto& values = uniform.defaultValues;
        switch (uniform.kind) {
            case Metal::WEUniformMember::Kind::Float: {
                const float value = values[0];
                writePlainBytes(buffer, &value, sizeof(value));
            } break;
            case Metal::WEUniformMember::Kind::Int:
            case Metal::WEUniformMember::Kind::Bool: {
                const int value = (int)values[0];
                writePlainBytes(buffer, &value, sizeof(value));
            } break;
            case Metal::WEUniformMember::Kind::Vec2: {
                const float value[2] = {
                    values[0], values.size() > 1 ? values[1] : 0.0f};
                writePlainBytes(buffer, value, sizeof(value));
            } break;
            case Metal::WEUniformMember::Kind::Vec3: {
                const float value[3] = {
                    values[0], values.size() > 1 ? values[1] : 0.0f,
                    values.size() > 2 ? values[2] : 0.0f};
                writePlainBytes(buffer, value, sizeof(value));
            } break;
            case Metal::WEUniformMember::Kind::Vec4: {
                const float value[4] = {
                    values[0], values.size() > 1 ? values[1] : 0.0f,
                    values.size() > 2 ? values[2] : 0.0f,
                    values.size() > 3 ? values[3] : 0.0f};
                writePlainBytes(buffer, value, sizeof(value));
            } break;
            default:
                break;
        }
    }
    return buffer;
}

static void applyPlainCoreBuiltin(
    const Metal::WEPlainUniform& uniform,
    bool isVertexStage,
    std::vector<uint8_t>& buffer,
    const SceneRuntime& scene,
    const std::string& shaderBase,
    float shaderTimeSeconds,
    float timeSeconds,
    float motionDeltaTime,
    bool overridesLightshaftsShaderTime,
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
    const std::optional<glm::vec4>& activeSpritesheetUv) {
    switch (uniform.builtinSlot) {
        case Metal::BuiltinSlot::g_Time: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Float) {
                const float value = shaderTimeSeconds;
                static const bool kLightshaftsUniformTrace =
                    envFlag("SCENE_LIGHTSHAFT_UNIFORM_TRACE", false);
                if (kLightshaftsUniformTrace &&
                    shaderBase.find("lightshafts") != std::string::npos) {
                    static int s_traceCount = 0;
                    if (s_traceCount++ < 16) {
                        sLog.out("[LightshaftsUniform] shader=", shaderBase,
                                 " stage=", isVertexStage ? "vs" : "fs",
                                 " slot=", (int)uniform.mslBufferIndex,
                                 " time=", value,
                                 " sceneTime=", timeSeconds,
                                 " override=", overridesLightshaftsShaderTime ? 1 : 0);
                    }
                }
                writePlainBytes(buffer, &value, sizeof(value));
            }
        } break;
        case Metal::BuiltinSlot::g_Frametime: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Float) {
                const float value = std::max(0.0f, motionDeltaTime);
                writePlainBytes(buffer, &value, sizeof(value));
            }
        } break;
        case Metal::BuiltinSlot::g_Daytime: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Float) {
                const float value = sceneDaytimeFraction(timeSeconds);
                writePlainBytes(buffer, &value, sizeof(value));
            }
        } break;
        case Metal::BuiltinSlot::g_MotionDeltaTime: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Float) {
                const float value = std::max(0.0f, motionDeltaTime);
                writePlainBytes(buffer, &value, sizeof(value));
            }
        } break;
        case Metal::BuiltinSlot::g_ModelViewProjectionMatrix: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Mat4) {
                const glm::mat4 value = modelViewProjMatrix.value_or(glm::mat4(1.0f));
                writePlainBytes(buffer, &value[0][0], sizeof(float) * 16);
            }
        } break;
        case Metal::BuiltinSlot::g_ModelViewProjectionMatrixInverse: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Mat4) {
                const glm::mat4 value = modelViewProjMatrix
                    ? glm::inverse(*modelViewProjMatrix)
                    : glm::mat4(1.0f);
                writePlainBytes(buffer, &value[0][0], sizeof(float) * 16);
            }
        } break;
        case Metal::BuiltinSlot::g_ModelMatrix: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Mat4) {
                const glm::mat4 value = modelMatrix.value_or(glm::mat4(1.0f));
                writePlainBytes(buffer, &value[0][0], sizeof(float) * 16);
            }
        } break;
        case Metal::BuiltinSlot::g_ModelMatrixInverse: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Mat4) {
                const glm::mat4 value = modelMatrix
                    ? glm::inverse(*modelMatrix)
                    : glm::mat4(1.0f);
                writePlainBytes(buffer, &value[0][0], sizeof(float) * 16);
            }
        } break;
        case Metal::BuiltinSlot::g_ViewProjectionMatrix: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Mat4) {
                const glm::mat4 value = viewProjMatrix.value_or(glm::mat4(1.0f));
                writePlainBytes(buffer, &value[0][0], sizeof(float) * 16);
            }
        } break;
        case Metal::BuiltinSlot::g_EyePosition: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec3) {
                writePlainBytes(buffer, &scene.cameraEye[0], sizeof(float) * 3);
            }
        } break;
        case Metal::BuiltinSlot::g_EffectTextureProjectionMatrix:
            if (uniform.kind == Metal::WEUniformMember::Kind::Mat4) {
                writePlainBytes(buffer, &effectTexProjection[0][0], sizeof(float) * 16);
            }
            break;
        case Metal::BuiltinSlot::g_EffectTextureProjectionMatrixInverse:
            if (uniform.kind == Metal::WEUniformMember::Kind::Mat4) {
                writePlainBytes(buffer, &effectTexProjectionInverse[0][0], sizeof(float) * 16);
            }
            break;
        case Metal::BuiltinSlot::g_Brightness: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Float) {
                const float value = 1.0f;
                writePlainBytes(buffer, &value, sizeof(value));
            }
        } break;
        case Metal::BuiltinSlot::g_UserAlpha:
        case Metal::BuiltinSlot::g_Alpha:
            if (uniform.kind == Metal::WEUniformMember::Kind::Float) {
                writePlainBytes(buffer, &objectAlpha, sizeof(objectAlpha));
            }
            break;
        case Metal::BuiltinSlot::g_Color: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec3) {
                const glm::vec3 value(objectColor4.x, objectColor4.y, objectColor4.z);
                writePlainBytes(buffer, &value[0], sizeof(float) * 3);
            }
        } break;
        case Metal::BuiltinSlot::g_Color4:
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec4) {
                writePlainBytes(buffer, &foldedObjectColor4[0], sizeof(float) * 4);
            }
            break;
        case Metal::BuiltinSlot::g_CompositeColor: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec3) {
                const glm::vec3 value(objectColor4.x, objectColor4.y, objectColor4.z);
                writePlainBytes(buffer, &value[0], sizeof(float) * 3);
            }
        } break;
        case Metal::BuiltinSlot::g_ParallaxPosition: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec2) {
                static const int kDepthParallaxMode = []() {
                    const char* value = std::getenv("SCENE_DEPTHPARALLAX");
                    if (!value || !*value) return 1;
                    if (std::string_view(value) == "0") return 0;
                    if (std::string_view(value) == "raw") return 2;
                    return 1;
                }();
                glm::vec2 value(0.5f, 0.5f);
                if (kDepthParallaxMode == 1) {
                    value = glm::vec2(
                        std::clamp(scene.parallaxDisplacement.x + 0.5f, 0.0f, 1.0f),
                        std::clamp(scene.parallaxDisplacement.y + 0.5f, 0.0f, 1.0f));
                } else if (kDepthParallaxMode == 2) {
                    value = scene.mousePos01.value_or(glm::vec2(0.5f, 0.5f));
                }
                writePlainBytes(buffer, &value[0], sizeof(float) * 2);
            }
        } break;
        case Metal::BuiltinSlot::g_PointerPosition:
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec2) {
                writePlainBytes(buffer, &mousePos[0], sizeof(float) * 2);
            }
            break;
        case Metal::BuiltinSlot::g_PointerPositionLast:
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec2) {
                writePlainBytes(buffer, &mousePosLast[0], sizeof(float) * 2);
            }
            break;
        case Metal::BuiltinSlot::g_PointerState:
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec4) {
                writePlainBytes(buffer, &pointerState[0], sizeof(float) * 4);
            }
            break;
        case Metal::BuiltinSlot::g_TexelSize: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec2) {
                const glm::vec2 value(
                    1.0f / std::max(1.0f, scene.orthoSize.x),
                    1.0f / std::max(1.0f, scene.orthoSize.y));
                writePlainBytes(buffer, &value[0], sizeof(float) * 2);
            }
        } break;
        case Metal::BuiltinSlot::g_TexelSizeHalf: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec2) {
                const glm::vec2 value(
                    0.5f / std::max(1.0f, scene.orthoSize.x),
                    0.5f / std::max(1.0f, scene.orthoSize.y));
                writePlainBytes(buffer, &value[0], sizeof(float) * 2);
            }
        } break;
        case Metal::BuiltinSlot::g_Texture0Translation: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec2) {
                const glm::vec2 value = activeSpritesheetUv
                    ? glm::vec2(activeSpritesheetUv->x, activeSpritesheetUv->y)
                    : glm::vec2(0.0f);
                writePlainBytes(buffer, &value[0], sizeof(float) * 2);
            }
        } break;
        case Metal::BuiltinSlot::g_Texture0Rotation: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec4) {
                const glm::vec4 value = activeSpritesheetUv
                    ? glm::vec4(activeSpritesheetUv->z, 0.0f, 0.0f,
                                activeSpritesheetUv->w)
                    : glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
                writePlainBytes(buffer, &value[0], sizeof(float) * 4);
            }
        } break;
        case Metal::BuiltinSlot::g_Screen: {
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec3) {
                const glm::vec3 value(
                    (float)dst.width, (float)dst.height,
                    (float)dst.height / std::max(1.0f, (float)dst.width));
                writePlainBytes(buffer, &value[0], sizeof(float) * 3);
            }
        } break;
        default:
            break;
    }
}

static void applyPlainLightBuiltin(
    const Metal::WEPlainUniform& uniform,
    std::vector<uint8_t>& buffer,
    const SceneRuntime& scene,
    const std::vector<glm::vec4>& pointColor,
    const std::vector<glm::vec4>& pointOrigin,
    const std::vector<glm::vec4>& spotColor,
    const std::vector<glm::vec4>& spotOrigin,
    const std::vector<glm::vec4>& spotDirection,
    const std::vector<glm::vec4>& tubeColor,
    const std::vector<glm::vec4>& tubeOriginA,
    const std::vector<glm::vec4>& tubeOriginB,
    const std::vector<glm::vec4>& directionalColor,
    const std::vector<glm::vec4>& directionalDirection,
    const std::vector<glm::mat4>& shadowProjection,
    const std::vector<glm::vec4>& shadowProjectionTransform,
    id<MTLTexture> directionalShadowAtlas) {
    const auto writeVec4Array = [&](const std::vector<glm::vec4>& values) {
        if (!values.empty()) {
            writePlainBytes(buffer, values.data(), values.size() * sizeof(glm::vec4));
        }
    };
    switch (uniform.builtinSlot) {
        case Metal::BuiltinSlot::g_LightAmbientColor:
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec3) {
                writePlainBytes(buffer, &scene.lightAmbient[0], sizeof(float) * 3);
            }
            break;
        case Metal::BuiltinSlot::g_LightSkylightColor:
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec3) {
                writePlainBytes(buffer, &scene.lightSkylight[0], sizeof(float) * 3);
            }
            break;
        case Metal::BuiltinSlot::g_LPoint_Color:
            writeVec4Array(pointColor);
            break;
        case Metal::BuiltinSlot::g_LPoint_Origin:
            writeVec4Array(pointOrigin);
            break;
        case Metal::BuiltinSlot::g_LSpot_Color:
            writeVec4Array(spotColor);
            break;
        case Metal::BuiltinSlot::g_LSpot_Origin:
            writeVec4Array(spotOrigin);
            break;
        case Metal::BuiltinSlot::g_LSpot_Direction:
            writeVec4Array(spotDirection);
            break;
        case Metal::BuiltinSlot::g_LTube_Color:
            writeVec4Array(tubeColor);
            break;
        case Metal::BuiltinSlot::g_LTube_OriginA:
            writeVec4Array(tubeOriginA);
            break;
        case Metal::BuiltinSlot::g_LTube_OriginB:
            writeVec4Array(tubeOriginB);
            break;
        case Metal::BuiltinSlot::g_LDirectional_Color:
            writeVec4Array(directionalColor);
            break;
        case Metal::BuiltinSlot::g_LDirectional_Direction:
            writeVec4Array(directionalDirection);
            break;
        case Metal::BuiltinSlot::g_LFeature_ShadowProjection:
            if (!shadowProjection.empty()) {
                writePlainBytes(buffer, shadowProjection.data(),
                                shadowProjection.size() * sizeof(glm::mat4));
            }
            break;
        case Metal::BuiltinSlot::g_LFeature_ShadowProjectionTransform:
            writeVec4Array(shadowProjectionTransform);
            break;
        case Metal::BuiltinSlot::g_Texture6Texel:
            if (uniform.kind == Metal::WEUniformMember::Kind::Vec4 &&
                directionalShadowAtlas) {
                const float width = std::max<float>(
                    1.0f, (float)directionalShadowAtlas.width);
                const float height = std::max<float>(
                    1.0f, (float)directionalShadowAtlas.height);
                const glm::vec4 texel(1.0f / width, 1.0f / height, width, height);
                writePlainBytes(buffer, &texel[0], sizeof(texel));
            }
            break;
        default:
            break;
    }
}


void SceneRenderer::writeWEPlainUniformCtx(
    id<MTLRenderCommandEncoder> enc,
    const Metal::WEPlainUniform& uniform,
    bool isVertexStage,
    const Metal::WEPipeline& pipeline,
    const std::vector<uint8_t>& vsUBO,
    const std::vector<uint8_t>& fsUBO,
    const SceneRuntime& scene,
    const std::string& shaderBase,
    float shaderTimeSeconds,
    float timeSeconds,
    float motionDeltaTime,
    bool overridesLightshaftsShaderTime,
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
    const WallpaperEngine::Data::Model::UserSettingUniquePtr* materialSetting,
    const std::optional<float>& materialFloatValue,
    const std::optional<glm::vec4>& foldedMaterialColor4,
    float waterwavesStrengthScale,
    float shakeStrengthScale,
    float lightshaftsRenderingIntensityScale,
    bool remapsAutoSwaySpace,
    const std::optional<vector_float2>& textureSpacePositionScale,
    const std::optional<vector_float2>& textureSpacePositionOffset,
    float autoSwayScalarScale,
    const std::array<id<MTLTexture>, 16>& texSlots,
    const std::array<std::string, 16>* textureNames,
    std::array<glm::vec4, 16>& textureResolutionCache,
    std::array<bool, 16>& textureResolutionReady,
    EncoderBindings* bindings) {
    const bool overlapsPackedUBO =
        (isVertexStage && !vsUBO.empty() &&
         uniform.mslBufferIndex == pipeline.vsUniforms.mslBufferIndex) ||
        (!isVertexStage && !fsUBO.empty() &&
         uniform.mslBufferIndex == pipeline.fsUniforms.mslBufferIndex);
    if (overlapsPackedUBO) return;
    const std::vector<float>* boneAlphas = m_activePuppetSkinning
        ? &m_activePuppetSkinning->boneAlphas
        : nullptr;
    auto& buffer = initializePlainUniform(
        uniform, m_plainUniformScratch, boneAlphas, scene);
    applyPlainCoreBuiltin(
        uniform, isVertexStage, buffer, scene, shaderBase, shaderTimeSeconds,
        timeSeconds, motionDeltaTime, overridesLightshaftsShaderTime, objectAlpha,
        objectColor4, foldedObjectColor4, modelMatrix, modelViewProjMatrix,
        effectTexProjection, effectTexProjectionInverse, mousePos, mousePosLast,
        pointerState, dst, viewProjMatrix, activeSpritesheetUv);
    if (uniform.builtinSlot == Metal::BuiltinSlot::g_Screen &&
        uniform.kind == Metal::WEUniformMember::Kind::Vec3 &&
        m_activeEffectDomainTransform &&
        m_activeEffectDomainTransform->active &&
        m_activeEffectDomainTransform->overrideDestinationExtent) {
        const float width =
            m_activeEffectDomainTransform->logicalDestinationExtent.x;
        const float height =
            m_activeEffectDomainTransform->logicalDestinationExtent.y;
        const glm::vec3 value(width, height,
                              height / std::max(1.0f, width));
        writePlainBytes(buffer, &value[0], sizeof(float) * 3);
    }
    applyPlainLightBuiltin(
        uniform, buffer, scene, m_activeSceneLights.pointColor,
        m_activeSceneLights.pointOrigin, m_activeSceneLights.spotColor,
        m_activeSceneLights.spotOrigin, m_activeSceneLights.spotDirection,
        m_activeSceneLights.tubeColor, m_activeSceneLights.tubeOriginA,
        m_activeSceneLights.tubeOriginB, m_activeSceneLights.directionalColor,
        m_activeSceneLights.directionalDirection,
        m_activeSceneLights.shadowProjection,
        m_activeSceneLights.shadowProjectionTransform,
        m_activeSceneLights.directionalShadowAtlas);
    if (uniform.textureResolutionSlot >= 0 &&
        uniform.kind == Metal::WEUniformMember::Kind::Vec4) {
        const glm::vec4& resolution = resolveWETextureResolutionCtx(
            (int)uniform.textureResolutionSlot, texSlots, textureNames,
            textureResolutionCache, textureResolutionReady);
        writePlainBytes(buffer, &resolution[0], sizeof(float) * 4);
    }
    if (uniform.name == "g_Texture3MipMapInfo" &&
        uniform.kind == Metal::WEUniformMember::Kind::Float) {
        id<MTLTexture> texture = texSlots[3];
        const float value = (!texture || texture.mipmapLevelCount <= 1)
            ? 0.0f
            : (float)(texture.mipmapLevelCount - 1);
        writePlainBytes(buffer, &value, sizeof(value));
    }
    if (m_activeEffectDomainTransform &&
        m_activeEffectDomainTransform->active &&
        uniform.kind == Metal::WEUniformMember::Kind::Vec4) {
        for (uint32_t slot = 0; slot < Metal::kEffectDomainTextureSlotCount;
             ++slot) {
            if (uniform.name != Metal::effectDomainTransformUniformName(slot)) {
                continue;
            }
            const glm::vec4& value =
                m_activeEffectDomainTransform->textureUvTransform[slot];
            writePlainBytes(buffer, &value[0], sizeof(float) * 4);
            break;
        }
        for (uint32_t slot = 0; slot < Metal::kEffectDomainTextureSlotCount;
             ++slot) {
            if (uniform.name != Metal::effectDomainExtentUniformName(slot) ||
                !m_activeEffectDomainTransform->logicalStorageExtent[slot]) {
                continue;
            }
            const glm::vec4& value =
                *m_activeEffectDomainTransform->logicalStorageExtent[slot];
            writePlainBytes(buffer, &value[0], sizeof(float) * 4);
            break;
        }
        if (m_activeEffectDomainTransform->batchGroupCount > 0 &&
            uniform.name == Metal::effectDomainBatchRectsUniformName()) {
            writePlainBytes(
                buffer,
                m_activeEffectDomainTransform->batchStorageRects.data(),
                sizeof(m_activeEffectDomainTransform->batchStorageRects));
        }
        if (m_activeEffectDomainTransform->batchGroupCount > 0 &&
            uniform.name == Metal::effectDomainBatchTransformsUniformName()) {
            writePlainBytes(
                buffer,
                m_activeEffectDomainTransform->batchTextureTransforms.data(),
                sizeof(m_activeEffectDomainTransform
                           ->batchTextureTransforms));
        }
    }

    if (materialSetting) {
        switch (uniform.kind) {
            case Metal::WEUniformMember::Kind::Float:
                if (materialFloatValue) {
                    writePlainBytes(buffer, &*materialFloatValue, sizeof(float));
                }
                break;
            case Metal::WEUniformMember::Kind::Vec2:
                if (auto value = vec2FromSetting(*materialSetting)) {
                    writePlainBytes(buffer, &(*value)[0], sizeof(float) * 2);
                }
                break;
            case Metal::WEUniformMember::Kind::Vec3:
                if (auto value = vec3FromSetting(*materialSetting)) {
                    writePlainBytes(buffer, &(*value)[0], sizeof(float) * 3);
                }
                break;
            case Metal::WEUniformMember::Kind::Vec4:
                if (auto value = vec4FromSetting(*materialSetting)) {
                    const glm::vec4 output = foldedMaterialColor4.value_or(*value);
                    writePlainBytes(buffer, &output[0], sizeof(float) * 4);
                }
                break;
            default:
                break;
        }
    }

    if (uniform.role == Metal::WEPlainUniform::Role::Strength &&
        uniform.kind == Metal::WEUniformMember::Kind::Float &&
        waterwavesStrengthScale != 1.0f) {
        float value = 0.0f;
        ::memcpy(&value, buffer.data(), sizeof(value));
        value *= waterwavesStrengthScale;
        ::memcpy(buffer.data(), &value, sizeof(value));
    }
    if (uniform.role == Metal::WEPlainUniform::Role::Amp &&
        uniform.kind == Metal::WEUniformMember::Kind::Float &&
        shakeStrengthScale != 1.0f) {
        float value = 0.0f;
        ::memcpy(&value, buffer.data(), sizeof(value));
        value *= shakeStrengthScale;
        ::memcpy(buffer.data(), &value, sizeof(value));
    }
    if (uniform.name == "g_Intensity" &&
        uniform.kind == Metal::WEUniformMember::Kind::Float &&
        lightshaftsRenderingIntensityScale != 1.0f) {
        float value = 0.0f;
        ::memcpy(&value, buffer.data(), sizeof(value));
        value *= lightshaftsRenderingIntensityScale;
        ::memcpy(buffer.data(), &value, sizeof(value));
    }
    if (uniform.kind == Metal::WEUniformMember::Kind::Vec2 &&
        remapsAutoSwaySpace && textureSpacePositionScale &&
        textureSpacePositionOffset &&
        uniform.role == Metal::WEPlainUniform::Role::AutoSwayPosition) {
        glm::vec2 value(0.0f);
        ::memcpy(&value[0], buffer.data(),
                 std::min(buffer.size(), sizeof(float) * 2));
        value = glm::vec2(
            value.x * textureSpacePositionScale->x + textureSpacePositionOffset->x,
            value.y * textureSpacePositionScale->y + textureSpacePositionOffset->y);
        ::memcpy(buffer.data(), &value[0],
                 std::min(buffer.size(), sizeof(float) * 2));
    }
    if (uniform.kind == Metal::WEUniformMember::Kind::Float &&
        autoSwayScalarScale != 1.0f &&
        uniform.role == Metal::WEPlainUniform::Role::AutoSwaySize) {
        float value = 0.0f;
        ::memcpy(&value, buffer.data(), std::min(buffer.size(), sizeof(value)));
        value *= autoSwayScalarScale;
        ::memcpy(buffer.data(), &value, std::min(buffer.size(), sizeof(value)));
    }

    static const float kWaveAmpBoost = plainWaveBoost("SCENE_WAVE_AMP_BOOST");
    static const float kShakeBoost = plainWaveBoost("SCENE_WAVE_SHAKE_BOOST");
    static const float kFlowBoost = plainWaveBoost("SCENE_WAVE_FLOW_BOOST");
    if (uniform.kind == Metal::WEUniformMember::Kind::Float) {
        float scale = 1.0f;
        if (uniform.role == Metal::WEPlainUniform::Role::Amp) {
            scale = kWaveAmpBoost * kShakeBoost;
        } else if (uniform.role == Metal::WEPlainUniform::Role::FlowAmp) {
            scale = kWaveAmpBoost * kFlowBoost;
        }
        if (scale != 1.0f) {
            float value = 0.0f;
            ::memcpy(&value, buffer.data(), sizeof(value));
            value *= scale;
            ::memcpy(buffer.data(), &value, sizeof(value));
        }
    }

    if (isVertexStage) {
        if (!bindings || shouldBindBytes(*bindings, true, uniform.mslBufferIndex,
                                         buffer.data(), buffer.size())) {
            [enc setVertexBytes:buffer.data() length:buffer.size()
                        atIndex:uniform.mslBufferIndex];
        }
    } else if (!bindings ||
               shouldBindBytes(*bindings, false, uniform.mslBufferIndex,
                               buffer.data(), buffer.size())) {
        [enc setFragmentBytes:buffer.data() length:buffer.size()
                      atIndex:uniform.mslBufferIndex];
    }
}

} // namespace SceneRuntime
