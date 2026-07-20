#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#import <Accelerate/Accelerate.h>
#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreAudio/CoreAudio.h>
#import <Foundation/Foundation.h>

#if __has_include(<CoreAudio/AudioHardwareTapping.h>) && __has_include(<CoreAudio/CATapDescription.h>)
#import <CoreAudio/AudioHardwareTapping.h>
#import <CoreAudio/CATapDescription.h>
#define SCENE_HAVE_COREAUDIO_TAP 1
#else
#define SCENE_HAVE_COREAUDIO_TAP 0
#endif

#include "Metal/RenderTargetPool.h"
#include "Metal/MetalPipelineCache.h"
#include "Metal/MetalRenderer.h"
#include "Metal/SignpostScope.h"
#include "Metal/WEEffectPipelineCache.h"
#include "Assets/TextureLoader.h"
#include "LayerEvaluator.h"
#include "SceneParallaxPolicy.h"
#include "SceneConstantAnimation.h"
#include "NowPlayingState.h"
#include "SceneMediaScriptIntegration.h"
#include "SystemAudioSpectrum.h"
#include "SceneScriptAnimation.h"
#include "SceneScriptRuntimeBridge.h"
#include "SceneTransformAnimation.h"
#include "SceneScriptAnimationReadback.h"
#include "SceneScriptSharedState.h"
#include "SceneTimeStage.h"
#include "SceneBillboardProjection.h"
#include "ParticleInstanceScriptBindings.h"
#include "SceneCameraMatrices.h"
#include "TemporalJitterProjection.h"
#include "SceneReflectionCapture.h"
#include "SceneScriptLayerBindings.h"
#include "SceneScriptPreparedBindings.h"
#include "SceneGraph.h"
#include "TransformResolver.h"
#include "ViewportPlacement.h"
#include "PuppetPipeline.h"
#include "PuppetAnimationController.h"
#include "Script/WEScriptRuntime.h"

#include "WallpaperEngine/Logging/Log.h"

#include <unordered_set>
#include <algorithm>
#include <atomic>
#include <array>
#include <charconv>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string_view>
#include <vector>
#include <unordered_map>
#include <chrono>
#include <glm/gtc/matrix_transform.hpp>

#include "SceneRendererHelpers.h"

namespace SceneRuntime {

class LiveSystemAudioSpectrumProvider;
}

namespace SceneRuntime {

void SceneRenderer::presentDisplayTexture(id<MTLCommandBuffer> cmd,
                                          id<MTLTexture> sourceTexture,
                                          id<MTLTexture> drawableTexture) {
    if (!cmd || !sourceTexture || !drawableTexture) return;
    if (sourceTexture.width != drawableTexture.width ||
        sourceTexture.height != drawableTexture.height) {
        sLog.error("[Present-R7] size mismatch source=", (uint64_t)sourceTexture.width, "x",
                   (uint64_t)sourceTexture.height, " drawable=",
                   (uint64_t)drawableTexture.width, "x", (uint64_t)drawableTexture.height);
        return;
    }

    std::array<id<MTLTexture>, 16> textureSlots = {
        sourceTexture, nil, nil, nil, nil, nil, nil, nil,
        nil, nil, nil, nil, nil, nil, nil, nil
    };
    // Match the normal scene presentation convention. MetalFX preserves the
    // source texture's logical orientation; the fullscreen vertex shader must
    // therefore apply its usual OpenGL-style Y flip here as well.
    const FragmentUniforms uniforms{
        0.0f,
        vector_float2{(float)drawableTexture.width, (float)drawableTexture.height},
        sceneMaskFlipYDefaultOn(),
        vector_float2{1.0f, 1.0f},
        vector_float2{0.0f, 0.0f}
    };
    drawFullscreen(cmd, drawableTexture, textureSlots,
                   Metal::ShaderKind::Copy, 0, Metal::BlendMode::Disabled,
                   uniforms, std::nullopt, false, false, std::nullopt,
                   "framebufferOnlyPresent", nullptr,
                   StandaloneEncoderSource::Present);
}

bool SceneRenderer::rescaleTemporalMotionToDisplay(
    id<MTLCommandBuffer> cmd,
    id<MTLTexture> sourceTexture,
    id<MTLTexture> destinationTexture,
    const char* label) {
    if (!cmd || !sourceTexture || !destinationTexture ||
        sourceTexture.pixelFormat != MTLPixelFormatRG16Float ||
        destinationTexture.pixelFormat != MTLPixelFormatRG16Float ||
        sourceTexture.sampleCount != 1 ||
        destinationTexture.sampleCount != 1 ||
        sourceTexture.width == 0 || sourceTexture.height == 0 ||
        destinationTexture.width == 0 || destinationTexture.height == 0) {
        return false;
    }

    if (sourceTexture.width == destinationTexture.width &&
        sourceTexture.height == destinationTexture.height) {
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        if (!blit) return false;
        blit.label = label
            ? [NSString stringWithUTF8String:label]
            : @"temporal_motion_to_fi_display_blit";
        [blit copyFromTexture:sourceTexture
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(sourceTexture.width,
                                          sourceTexture.height, 1)
                    toTexture:destinationTexture
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
        return true;
    }

    if ((sourceTexture.usage & MTLTextureUsageShaderRead) == 0 ||
        (destinationTexture.usage & MTLTextureUsageRenderTarget) == 0) {
        return false;
    }
    id<MTLRenderPipelineState> pipeline =
        m_pso.pipeline(Metal::ShaderKind::MotionCopy,
                       0,
                       Metal::BlendMode::Disabled,
                       1);
    if (!pipeline || !m_samplerClamp) return false;

    // Clip-space full-screen quad with the same top-origin UV convention used
    // by the renderer's other MotionCopy passes.
    constexpr std::array<WEQuadVertex, 6> kVertices = {{
        {-1.0f, -1.0f, 0.0f, 0.0f, 1.0f},
        { 1.0f, -1.0f, 0.0f, 1.0f, 1.0f},
        {-1.0f,  1.0f, 0.0f, 0.0f, 0.0f},
        { 1.0f, -1.0f, 0.0f, 1.0f, 1.0f},
        { 1.0f,  1.0f, 0.0f, 1.0f, 0.0f},
        {-1.0f,  1.0f, 0.0f, 0.0f, 0.0f},
    }};
    const std::array<float, 4> params = {{
        static_cast<float>(destinationTexture.width) /
            static_cast<float>(sourceTexture.width),
        static_cast<float>(destinationTexture.height) /
            static_cast<float>(sourceTexture.height),
        0.0f,
        0.0f,
    }};

    MTLRenderPassDescriptor* pass =
        [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = destinationTexture;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor =
        MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    id<MTLRenderCommandEncoder> encoder =
        [cmd renderCommandEncoderWithDescriptor:pass];
    if (!encoder) return false;
    encoder.label = label
        ? [NSString stringWithUTF8String:label]
        : @"temporal_motion_to_fi_display_scale";
    [encoder setRenderPipelineState:pipeline];
    [encoder setViewport:MTLViewport{
        0.0,
        0.0,
        static_cast<double>(destinationTexture.width),
        static_cast<double>(destinationTexture.height),
        0.0,
        1.0,
    }];
    [encoder setVertexBytes:kVertices.data()
                     length:sizeof(kVertices)
                    atIndex:0];
    [encoder setFragmentBytes:params.data()
                       length:sizeof(params)
                      atIndex:0];
    [encoder setFragmentTexture:sourceTexture atIndex:0];
    [encoder setFragmentTexture:sourceTexture atIndex:1];
    [encoder setFragmentSamplerState:m_samplerClamp atIndex:0];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle
                vertexStart:0
                vertexCount:kVertices.size()];
    [encoder endEncoding];
    return true;
}

static const char* kCopilotSceneRendererMarker = "COPILOT_SCENERENDERER_MARKER";




static constexpr int kAudioFFTSize = 1024;
static constexpr vDSP_Length kAudioFFTLog2 = 10;

static void applySceneCameraLayer(SceneRuntime& scene, TransformResolver& transformResolver) {
    if (!scene.cameraLayer || !envFlag("SCENE_CAMERA_LAYER", true)) return;
    const auto resolved = transformResolver.resolveModelSpaceNodeTransform(scene.cameraLayer->id);
    if (!resolved) return;

    glm::vec3 forward = rotatedUnitVector(glm::vec3(0.0f, 0.0f, -1.0f), resolved->anglesDeg);
    if (glm::length(forward) <= 0.00001f) forward = glm::vec3(0.0f, 0.0f, -1.0f);
    forward = glm::normalize(forward);

    glm::vec3 up = rotatedUnitVector(glm::vec3(0.0f, 1.0f, 0.0f), resolved->anglesDeg);
    if (glm::length(up) <= 0.00001f || glm::length(glm::cross(forward, up)) <= 0.00001f) {
        up = glm::vec3(0.0f, 1.0f, 0.0f);
    }
    up = glm::normalize(up);

    scene.cameraEye = resolved->origin;
    scene.cameraCenter = scene.cameraEye + forward;
    scene.cameraUp = up;

    float fov = floatFromSetting(scene.cameraLayer->fov).value_or(scene.cameraFov);
    const float zoom = floatFromSetting(scene.cameraLayer->zoom).value_or(1.0f);
    if (std::isfinite(zoom) && zoom > 0.0001f) {
        fov /= zoom;
    }
    if (std::isfinite(fov) && fov > 1.0f) {
        scene.cameraFov = std::clamp(fov, 1.0f, 179.0f);
    }
}


static std::optional<float> envFloatValue(const char* name) {
    static std::unordered_map<const char*, std::optional<float>> s_ptrCache;
    auto it = s_ptrCache.find(name);
    if (it != s_ptrCache.end()) return it->second;

    const char* s = cachedGetenv(name);
    if (!s || !*s) {
        s_ptrCache.emplace(name, std::nullopt);
        return std::nullopt;
    }
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (!end || *end != '\0' || !std::isfinite(v)) {
        s_ptrCache.emplace(name, std::nullopt);
        return std::nullopt;
    }
    s_ptrCache.emplace(name, v);
    return v;
}

static double audioProcessIntervalSeconds() {
    // Re-FFT cadence. A 1024-sample window is ~23ms at 44.1kHz, so a 30ms hop leaves a gap between
    // successive windows → decorrelated, jumpy spectra. Use ~16ms (one frame) so windows OVERLAP
    // (correlated, fresher targets); combined with the EMA smoothing in fillSpectrumMips this gives a
    // smooth waveform instead of the old twitch. Tune with SCENE_AUDIO_PROCESS_MS.
    const float ms = envFloatValue("SCENE_AUDIO_PROCESS_MS").value_or(16.0f);
    return (double)std::clamp(ms, 6.0f, 100.0f) * 0.001;
}

static float audioMagnitudeToWELevel(float mag2, int band) {
    float f1 = 0.0f;
    if (mag2 > 0.0f) {
        f1 = 0.35f * std::log10(mag2);
    }
    const float shaped = f1 * (float)(2.0 - std::exp((1.0 - band / 63.0) - 0.5));
    return std::clamp(shaped, 0.0f, 1.0f);
}

static void fillDest64FromSplitFFT(const DSPSplitComplex& split,
                                   std::array<float, 64>& dest64) {
    for (int band = 0; band < 64; ++band) {
        // WE's frequency 0 is the first bass bucket, not the FFT DC
        // component.  The old band*2 mapping made sourceFrequency=0
        // read DC, so low-band audio-reactive effects barely followed
        // actual music.  Use two real FFT bins per bucket, starting at
        // bin 1, and keep the stronger one to preserve fast bass attacks.
        const int firstBin = band * 2 + 1;
        const int secondBin = firstBin + 1;
        float mag2 = 0.0f;
        if (firstBin < kAudioFFTSize / 2) {
            const float r = split.realp[(size_t)firstBin];
            const float i = split.imagp[(size_t)firstBin];
            mag2 = std::max(mag2, r * r + i * i);
        }
        if (secondBin < kAudioFFTSize / 2) {
            const float r = split.realp[(size_t)secondBin];
            const float i = split.imagp[(size_t)secondBin];
            mag2 = std::max(mag2, r * r + i * i);
        }
        dest64[(size_t)band] = audioMagnitudeToWELevel(mag2, band);
    }
}

static void fillSpectrumMips(SceneRuntime& scene, const std::array<float, 64>& dest64, float dtSeconds) {
    // Temporal smoothing: the raw per-FFT magnitudes are noisy and the FFT only refreshes ~30-60Hz
    // while we render at 60fps, so copying them straight makes the bars twitch/convulse. Apply a
    // per-band EMA with a fast attack and a slower decay (the classic audio-viz "rise quick, settle
    // slow" feel WE uses) toward the latest spectrum. dt-based so it is frame-rate independent.
    // Disable with SCENE_AUDIO_NO_SMOOTH=1; tune with SCENE_AUDIO_ATTACK_MS / SCENE_AUDIO_DECAY_MS.
    static const bool kSmooth = !envFlag("SCENE_AUDIO_NO_SMOOTH", false);
    static const float tauAttack = std::max(0.001f, envFloatValue("SCENE_AUDIO_ATTACK_MS").value_or(50.0f) * 0.001f);
    static const float tauDecay  = std::max(0.001f, envFloatValue("SCENE_AUDIO_DECAY_MS").value_or(190.0f) * 0.001f);
    const float dt = std::clamp(dtSeconds, 0.0f, 0.1f);
    const float aAttack = kSmooth ? std::clamp(1.0f - std::exp(-dt / tauAttack), 0.0f, 1.0f) : 1.0f;
    const float aDecay  = kSmooth ? std::clamp(1.0f - std::exp(-dt / tauDecay),  0.0f, 1.0f) : 1.0f;

    std::array<float, 64> smooth64{};
    for (int i = 0; i < 64; ++i) {
        const float target = std::isfinite(dest64[(size_t)i]) ? dest64[(size_t)i] : 0.0f;
        float cur = scene.audio.spectrum64[(size_t)i];
        if (!std::isfinite(cur)) cur = 0.0f;
        cur += (target - cur) * (target > cur ? aAttack : aDecay);
        smooth64[(size_t)i] = cur;
    }

    std::array<float, 32> dest32{};
    std::array<float, 16> dest16{};
    for (int band = 0; band < 64; ++band) {
        const float f1 = smooth64[(size_t)band];
        dest32[(size_t)(band >> 1)] = std::min(1.0f, f1 * (float)(2.0 - std::exp((1.0 - band / 31.0) - 0.5)));
        dest16[(size_t)(band >> 2)] = std::min(1.0f, f1 * (float)(2.0 - std::exp((1.0 - band / 15.0) - 0.5)));
    }

    float level = 0.0f;
    for (int i = 0; i < 64; ++i) {
        scene.audio.spectrum64[(size_t)i] = smooth64[(size_t)i];
        level = std::max(level, smooth64[(size_t)i]);
        if (i < 32) {
            scene.audio.spectrum32[(size_t)i] = dest32[(size_t)i];
        }
        if (i < 16) {
            scene.audio.spectrum16[(size_t)i] = dest16[(size_t)i];
        }
    }
    scene.audio.level = level;
}

class LiveSystemAudioSpectrumProvider {
  public:
    static LiveSystemAudioSpectrumProvider& shared() {
        static LiveSystemAudioSpectrumProvider provider;
        return provider;
    }

    bool spectrum(std::array<float, 64>& dest64) {
        ensureStarted();

        std::array<float, kAudioFFTSize> samples{};
        const double now = nowSeconds();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_hasSpectrum && (now - m_lastProcessTime) < audioProcessIntervalSeconds()) {
                dest64 = m_processed64;
                return true;
            }
            if (m_sampleCount < kAudioFFTSize) {
                if (m_active) {
                    dest64.fill(0.0f);
                    m_processed64 = dest64;
                    m_hasSpectrum = true;
                    m_lastProcessTime = now;
                    return true;
                }
                return false;
            }
            const double age = now - m_lastSampleTime;
            if (age > 0.75) {
                dest64.fill(0.0f);
                m_processed64 = dest64;
                m_hasSpectrum = true;
                m_lastProcessTime = now;
                return m_active || m_hasSpectrum;
            }

            const size_t start = (m_writeIndex + m_ring.size() - kAudioFFTSize) % m_ring.size();
            for (size_t i = 0; i < kAudioFFTSize; ++i) {
                samples[i] = m_ring[(start + i) % m_ring.size()];
            }
        }

        if (!m_fftSetup) return false;

        {
            std::lock_guard<std::mutex> processLock(m_fftMutex);
            processSamples(samples, dest64);
        }
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_processed64 = dest64;
            m_hasSpectrum = true;
            m_lastProcessTime = now;
        }

        if (envFlag("SCENE_AUDIO_DEBUG", false)) {
            if (now - m_lastDebugLogTime > 1.0) {
                m_lastDebugLogTime = now;
                float maxBand = 0.0f;
                for (float v : dest64) maxBand = std::max(maxBand, v);
                sLog.out("[Audio/Live] system spectrum max=", maxBand,
                         " samples=", (int)m_sampleCount);
            }
        }
        return true;
    }

    bool stereoSpectrum(std::array<float, 64>& left64,
                        std::array<float, 64>& right64) {
        ensureStarted();

        std::array<float, kAudioFFTSize> leftSamples{};
        std::array<float, kAudioFFTSize> rightSamples{};
        const double now = nowSeconds();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_hasStereoSpectrum &&
                (now - m_lastStereoProcessTime) < audioProcessIntervalSeconds()) {
                left64 = m_processedLeft64;
                right64 = m_processedRight64;
                return true;
            }
            if (m_sampleCount < kAudioFFTSize) {
                if (m_active) {
                    left64.fill(0.0f);
                    right64.fill(0.0f);
                    m_processedLeft64 = left64;
                    m_processedRight64 = right64;
                    m_hasStereoSpectrum = true;
                    m_lastStereoProcessTime = now;
                    return true;
                }
                return false;
            }
            const double age = now - m_lastSampleTime;
            if (age > 0.75) {
                left64.fill(0.0f);
                right64.fill(0.0f);
                m_processedLeft64 = left64;
                m_processedRight64 = right64;
                m_hasStereoSpectrum = true;
                m_lastStereoProcessTime = now;
                return m_active || m_hasStereoSpectrum;
            }

            const size_t start =
                (m_writeIndex + m_ring.size() - kAudioFFTSize) % m_ring.size();
            for (size_t i = 0; i < kAudioFFTSize; ++i) {
                const size_t index = (start + i) % m_ring.size();
                leftSamples[i] = m_leftRing[index];
                rightSamples[i] = m_rightRing[index];
            }
        }

        if (!m_fftSetup) return false;
        {
            // vDSP FFT setups may be reused, but not concurrently. Scene and
            // Web previews can query the shared provider from different queues.
            std::lock_guard<std::mutex> processLock(m_fftMutex);
            processSamples(leftSamples, left64);
            processSamples(rightSamples, right64);
        }
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_processedLeft64 = left64;
            m_processedRight64 = right64;
            m_hasStereoSpectrum = true;
            m_lastStereoProcessTime = now;
        }
        return true;
    }

    void handleAudioBufferList(const AudioBufferList* audioList) {
        if (!audioList || audioList->mNumberBuffers == 0) return;

        std::unique_lock<std::mutex> lock(m_mutex, std::try_to_lock);
        if (!lock.owns_lock()) return;

        const AudioStreamBasicDescription asbd = m_tapFormat;
        if (asbd.mFormatID != kAudioFormatLinearPCM) return;

        const UInt32 bits = asbd.mBitsPerChannel ? asbd.mBitsPerChannel : 32;
        const UInt32 bytesPerSample = std::max<UInt32>(1, bits / 8);
        const UInt32 channelsPerFrame = std::max<UInt32>(1, asbd.mChannelsPerFrame);
        const bool isFloat = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0;
        const bool isSignedInteger = (asbd.mFormatFlags & kAudioFormatFlagIsSignedInteger) != 0;
        const bool isNonInterleaved = (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0;

        auto readSample = [&](const void* data, size_t index) -> float {
            if (!data) return 0.0f;
            if (isFloat && bits == 32) {
                return std::clamp(reinterpret_cast<const float*>(data)[index], -1.0f, 1.0f);
            }
            if (isFloat && bits == 64) {
                return std::clamp((float)reinterpret_cast<const double*>(data)[index], -1.0f, 1.0f);
            }
            if (isSignedInteger && bits == 16) {
                return (float)reinterpret_cast<const int16_t*>(data)[index] / 32768.0f;
            }
            if (isSignedInteger && bits == 32) {
                return (float)((double)reinterpret_cast<const int32_t*>(data)[index] / 2147483648.0);
            }
            if (!isSignedInteger && bits == 8) {
                return ((float)reinterpret_cast<const uint8_t*>(data)[index] - 128.0f) / 128.0f;
            }
            return 0.0f;
        };

        auto appendLocked = [&](float mono, float left, float right) {
            m_ring[m_writeIndex] = std::clamp(mono, -1.0f, 1.0f);
            m_leftRing[m_writeIndex] = std::clamp(left, -1.0f, 1.0f);
            m_rightRing[m_writeIndex] = std::clamp(right, -1.0f, 1.0f);
            m_writeIndex = (m_writeIndex + 1) % m_ring.size();
            m_sampleCount = std::min(m_sampleCount + 1, m_ring.size());
        };

        size_t appended = 0;
        if (isNonInterleaved) {
            size_t frames = SIZE_MAX;
            for (UInt32 b = 0; b < audioList->mNumberBuffers; ++b) {
                const AudioBuffer& buffer = audioList->mBuffers[b];
                frames = std::min(frames, (size_t)buffer.mDataByteSize / bytesPerSample);
            }
            if (frames == SIZE_MAX) frames = 0;

            for (size_t frame = 0; frame < frames; ++frame) {
                float sum = 0.0f;
                float left = 0.0f;
                float right = 0.0f;
                UInt32 count = 0;
                for (UInt32 b = 0; b < audioList->mNumberBuffers; ++b) {
                    const AudioBuffer& buffer = audioList->mBuffers[b];
                    const UInt32 channelCount = std::max<UInt32>(1, buffer.mNumberChannels);
                    for (UInt32 ch = 0; ch < channelCount; ++ch) {
                        const float sample = readSample(buffer.mData, frame * channelCount + ch);
                        if (count == 0) left = sample;
                        if (count == 1) right = sample;
                        sum += sample;
                        ++count;
                    }
                }
                if (count < 2) right = left;
                appendLocked(sum / (float)std::max<UInt32>(1, count), left, right);
                ++appended;
            }
        } else {
            const AudioBuffer& buffer = audioList->mBuffers[0];
            const UInt32 channelCount = std::max<UInt32>(1, buffer.mNumberChannels ? buffer.mNumberChannels : channelsPerFrame);
            const size_t frames = (size_t)buffer.mDataByteSize / (bytesPerSample * channelCount);
            for (size_t frame = 0; frame < frames; ++frame) {
                float sum = 0.0f;
                for (UInt32 ch = 0; ch < channelCount; ++ch) {
                    sum += readSample(buffer.mData, frame * channelCount + ch);
                }
                const float left = readSample(buffer.mData, frame * channelCount);
                const float right = channelCount > 1
                    ? readSample(buffer.mData, frame * channelCount + 1)
                    : left;
                appendLocked(sum / (float)channelCount, left, right);
                ++appended;
            }
        }

        if (appended > 0) {
            m_lastSampleTime = nowSeconds();
        }
    }

  private:
    LiveSystemAudioSpectrumProvider()
        : m_ring(48000, 0.0f),
          m_leftRing(48000, 0.0f),
          m_rightRing(48000, 0.0f) {
        m_fftSetup = vDSP_create_fftsetup(kAudioFFTLog2, kFFTRadix2);
        vDSP_hann_window(m_window.data(), kAudioFFTSize, vDSP_HANN_NORM);
    }

    ~LiveSystemAudioSpectrumProvider() {
        stopCapture();
        if (m_fftSetup) {
            vDSP_destroy_fftsetup(m_fftSetup);
            m_fftSetup = nullptr;
        }
    }

    static double nowSeconds() {
        using clock = std::chrono::steady_clock;
        return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
    }

    void processSamples(std::array<float, kAudioFFTSize>& samples,
                        std::array<float, 64>& destination) {
        float mean = 0.0f;
        vDSP_meanv(samples.data(), 1, &mean, kAudioFFTSize);
        const float negMean = -mean;
        vDSP_vsadd(samples.data(), 1, &negMean, samples.data(), 1, kAudioFFTSize);
        vDSP_vmul(samples.data(), 1, m_window.data(), 1, samples.data(), 1, kAudioFFTSize);

        std::array<float, kAudioFFTSize / 2> real{};
        std::array<float, kAudioFFTSize / 2> imag{};
        DSPSplitComplex split{real.data(), imag.data()};
        vDSP_ctoz(reinterpret_cast<const DSPComplex*>(samples.data()), 2,
                  &split, 1, kAudioFFTSize / 2);
        vDSP_fft_zrip(m_fftSetup, &split, 1, kAudioFFTLog2, FFT_FORWARD);
        fillDest64FromSplitFFT(split, destination);
    }

    void failOnce(const char* message, NSError* error = nil) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_failed = true;
        if (!m_failureLogged) {
            m_failureLogged = true;
            sLog.error("[Audio/Live] ", message,
                       error ? ": " : "",
                       error ? [[error localizedDescription] UTF8String] : "");
        }
    }

    void retryableFailStatus(const char* message, OSStatus status) {
        [[NSUserDefaults standardUserDefaults] setBool:NO
                                                forKey:@"scene_macos.systemAudioCaptureAuthorizedHint"];
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_failureLogged) {
            m_failureLogged = true;
            sLog.error("[Audio/Live] ", message, " (OSStatus=", (int)status, ")",
                       " — audio visualization needs System Audio Recording permission "
                       "(System Settings > Privacy & Security > Screen & System Audio Recording); "
                       "retrying every ", (int)kCaptureRetrySeconds, "s.");
        }
    }

#if SCENE_HAVE_COREAUDIO_TAP
    static AudioObjectPropertyAddress propertyAddress(AudioObjectPropertySelector selector,
                                                      AudioObjectPropertyScope scope = kAudioObjectPropertyScopeGlobal) {
        return AudioObjectPropertyAddress{selector, scope, kAudioObjectPropertyElementMain};
    }

    static OSStatus audioTapIOProc(AudioObjectID inDevice,
                                   const AudioTimeStamp* inNow,
                                   const AudioBufferList* inInputData,
                                   const AudioTimeStamp* inInputTime,
                                   AudioBufferList* outOutputData,
                                   const AudioTimeStamp* inOutputTime,
                                   void* inClientData) {
        (void)inDevice;
        (void)inNow;
        (void)inInputTime;
        (void)outOutputData;
        (void)inOutputTime;
        auto* provider = static_cast<LiveSystemAudioSpectrumProvider*>(inClientData);
        if (provider) {
            provider->handleAudioBufferList(inInputData);
        }
        return noErr;
    }

    bool startCoreAudioTap() {
        if (@available(macOS 14.2, *)) {
            @autoreleasepool {
                CATapDescription* tapDescription =
                    [[CATapDescription alloc] initStereoGlobalTapButExcludeProcesses:@[]];
                tapDescription.name = @"scene_macos System Audio";
                tapDescription.privateTap = YES;
                tapDescription.muteBehavior = CATapUnmuted;
                tapDescription.UUID = [NSUUID UUID];

                AudioObjectID tapID = kAudioObjectUnknown;
                OSStatus status = AudioHardwareCreateProcessTap(tapDescription, &tapID);
                if (status != noErr || tapID == kAudioObjectUnknown) {
                    retryableFailStatus("failed to create Core Audio process tap", status);
                    return false;
                }

                auto cleanupTap = [&]() {
                    if (tapID != kAudioObjectUnknown) {
                        AudioHardwareDestroyProcessTap(tapID);
                        tapID = kAudioObjectUnknown;
                    }
                };

                CFStringRef tapUID = nullptr;
                auto address = propertyAddress(kAudioTapPropertyUID);
                UInt32 propertySize = sizeof(tapUID);
                status = AudioObjectGetPropertyData(tapID, &address, 0, nullptr, &propertySize, &tapUID);
                if (status != noErr || !tapUID) {
                    retryableFailStatus("failed to read Core Audio tap UID", status);
                    cleanupTap();
                    return false;
                }

                AudioStreamBasicDescription tapFormat{};
                address = propertyAddress(kAudioTapPropertyFormat);
                propertySize = sizeof(tapFormat);
                status = AudioObjectGetPropertyData(tapID, &address, 0, nullptr, &propertySize, &tapFormat);
                if (status != noErr) {
                    retryableFailStatus("failed to read Core Audio tap format", status);
                    CFRelease(tapUID);
                    cleanupTap();
                    return false;
                }

                NSString* aggregateUID =
                    [NSString stringWithFormat:@"io.scene-macos.system-audio.%@",
                                               tapDescription.UUID.UUIDString];
                NSDictionary* tapEntry = @{
                    @(kAudioSubTapUIDKey): (__bridge NSString*)tapUID,
                };
                NSDictionary* aggregateDescription = @{
                    @(kAudioAggregateDeviceNameKey): @"scene_macos System Audio",
                    @(kAudioAggregateDeviceUIDKey): aggregateUID,
                    @(kAudioAggregateDeviceIsPrivateKey): @YES,
                    @(kAudioAggregateDeviceTapListKey): @[tapEntry],
                };

                AudioObjectID aggregateID = kAudioObjectUnknown;
                status = AudioHardwareCreateAggregateDevice((__bridge CFDictionaryRef)aggregateDescription, &aggregateID);
                CFRelease(tapUID);
                if (status != noErr || aggregateID == kAudioObjectUnknown) {
                    retryableFailStatus("failed to create Core Audio aggregate tap device", status);
                    cleanupTap();
                    return false;
                }

                auto cleanupAggregate = [&]() {
                    if (aggregateID != kAudioObjectUnknown) {
                        AudioHardwareDestroyAggregateDevice(aggregateID);
                        aggregateID = kAudioObjectUnknown;
                    }
                };

                AudioDeviceIOProcID ioProcID = nullptr;
                status = AudioDeviceCreateIOProcID(aggregateID, audioTapIOProc, this, &ioProcID);
                if (status != noErr || !ioProcID) {
                    retryableFailStatus("failed to create Core Audio tap IOProc", status);
                    cleanupAggregate();
                    cleanupTap();
                    return false;
                }

                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    m_tapFormat = tapFormat;
                }

                status = AudioDeviceStart(aggregateID, ioProcID);
                if (status != noErr) {
                    retryableFailStatus("failed to start Core Audio system-audio capture", status);
                    AudioDeviceDestroyIOProcID(aggregateID, ioProcID);
                    cleanupAggregate();
                    cleanupTap();
                    return false;
                }

                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    m_tapID = tapID;
                    m_aggregateID = aggregateID;
                    m_ioProcID = ioProcID;
                    m_active = true;
                    m_failureLogged = false;
                }

                [[NSUserDefaults standardUserDefaults] setBool:YES
                                                        forKey:@"scene_macos.systemAudioCaptureAuthorizedHint"];
                if (envFlag("SCENE_AUDIO_DEBUG", false)) {
                    sLog.out("[Audio/Live] Core Audio system-audio tap started");
                }
                return true;
            }
        }
        failOnce("Core Audio system-audio capture requires macOS 14.2+");
        return false;
    }

    void stopCapture() {
        if (@available(macOS 14.2, *)) {
            AudioObjectID tapID = kAudioObjectUnknown;
            AudioObjectID aggregateID = kAudioObjectUnknown;
            AudioDeviceIOProcID ioProcID = nullptr;
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                tapID = m_tapID;
                aggregateID = m_aggregateID;
                ioProcID = m_ioProcID;
                m_tapID = kAudioObjectUnknown;
                m_aggregateID = kAudioObjectUnknown;
                m_ioProcID = nullptr;
                m_active = false;
            }

            if (aggregateID != kAudioObjectUnknown && ioProcID) {
                AudioDeviceStop(aggregateID, ioProcID);
                AudioDeviceDestroyIOProcID(aggregateID, ioProcID);
            }
            if (aggregateID != kAudioObjectUnknown) {
                AudioHardwareDestroyAggregateDevice(aggregateID);
            }
            if (tapID != kAudioObjectUnknown) {
                AudioHardwareDestroyProcessTap(tapID);
            }
        }
    }
#else
    bool startCoreAudioTap() {
        failOnce("Core Audio system-audio capture API is not available in this SDK");
        return false;
    }

    void stopCapture() {}
#endif

    void ensureStarted() {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_failed || m_active) return;
            const double now = nowSeconds();
            if (m_startAttempted && now < m_nextRetryTime) return;
            m_startAttempted = true;
            m_nextRetryTime = now + kCaptureRetrySeconds;
        }

        (void)startCoreAudioTap();
    }

    std::mutex m_mutex;
    std::mutex m_fftMutex;
    std::vector<float> m_ring;
    std::vector<float> m_leftRing;
    std::vector<float> m_rightRing;
    size_t m_writeIndex = 0;
    size_t m_sampleCount = 0;
    double m_lastSampleTime = -1000.0;
    double m_lastProcessTime = -1000.0;
    double m_lastStereoProcessTime = -1000.0;
    double m_lastDebugLogTime = -1000.0;
    std::array<float, 64> m_processed64{};
    std::array<float, 64> m_processedLeft64{};
    std::array<float, 64> m_processedRight64{};
    std::array<float, kAudioFFTSize> m_window{};
    FFTSetup m_fftSetup = nullptr;
    static constexpr double kCaptureRetrySeconds = 8.0;
    double m_nextRetryTime = 0.0;
    bool m_startAttempted = false;
    bool m_active = false;
    bool m_hasSpectrum = false;
    bool m_hasStereoSpectrum = false;
    bool m_failed = false;
    bool m_failureLogged = false;
    AudioStreamBasicDescription m_tapFormat{};

#if SCENE_HAVE_COREAUDIO_TAP
    AudioObjectID m_tapID = kAudioObjectUnknown;
    AudioObjectID m_aggregateID = kAudioObjectUnknown;
    AudioDeviceIOProcID m_ioProcID = nullptr;
#endif
};

} // namespace SceneRuntime

namespace SceneRuntime {

bool liveSystemAudioSpectrum(std::array<float, 64>& dest64) {
    const char* mode = std::getenv("SCENE_AUDIO_SOURCE");
    if (mode && std::string_view(mode) == "file") return false;
    if (!envFlag("SCENE_AUDIO_LIVE", true)) return false;
    return LiveSystemAudioSpectrumProvider::shared().spectrum(dest64);
}

bool liveSystemAudioSpectrumStereo(std::array<float, 64>& left,
                                   std::array<float, 64>& right) {
    const char* mode = std::getenv("SCENE_AUDIO_SOURCE");
    if (mode && std::string_view(mode) == "file") return false;
    if (!envFlag("SCENE_AUDIO_LIVE", true)) return false;
    return LiveSystemAudioSpectrumProvider::shared().stereoSpectrum(left, right);
}

class VDSPSoundSpectrumAnalyzer {
  public:
    explicit VDSPSoundSpectrumAnalyzer(const std::string& physicalPath) {
        @autoreleasepool {
            NSString* path = [NSString stringWithUTF8String:physicalPath.c_str()];
            NSURL* url = [NSURL fileURLWithPath:path];
            NSError* error = nil;
            m_file = [[AVAudioFile alloc] initForReading:url error:&error];
            if (!m_file) {
                sLog.error("[Audio/vDSP] cannot open ", physicalPath, ": ",
                           error ? [[error localizedDescription] UTF8String] : "unknown error");
                return;
            }
            m_format = [m_file processingFormat];
            m_sampleRate = std::max(1.0, [m_format sampleRate]);
            m_channels = std::max<AVAudioChannelCount>(1, [m_format channelCount]);
            m_length = std::max<AVAudioFramePosition>(0, [m_file length]);
            m_fftSetup = vDSP_create_fftsetup(kAudioFFTLog2, kFFTRadix2);
            m_ok = (m_length > 0 && m_fftSetup != nullptr);
        }
    }

    ~VDSPSoundSpectrumAnalyzer() {
        if (m_fftSetup) {
            vDSP_destroy_fftsetup(m_fftSetup);
            m_fftSetup = nullptr;
        }
    }

    double durationSeconds() const {
        return m_sampleRate > 0.0 ? (double)m_length / m_sampleRate : 0.0;
    }

    bool ok() const { return m_ok; }

    bool spectrumAt(double timeSeconds, std::array<float, 64>& dest64) {
        if (!m_ok || !m_file || !m_format || m_length <= 0 || !m_fftSetup) return false;

        @autoreleasepool {
            const double duration = (double)m_length / m_sampleRate;
            const double wrappedTime = duration > 0.0 ? std::fmod(std::max(0.0, timeSeconds), duration) : 0.0;
            AVAudioFramePosition framePos = (AVAudioFramePosition)std::llround(wrappedTime * m_sampleRate);
            framePos = std::clamp<AVAudioFramePosition>(framePos, 0, std::max<AVAudioFramePosition>(0, m_length - 1));
            [m_file setFramePosition:framePos];

            AVAudioPCMBuffer* buffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:m_format
                                                                     frameCapacity:kAudioFFTSize];
            if (!buffer) return false;

            NSError* error = nil;
            const BOOL readOk = [m_file readIntoBuffer:buffer frameCount:kAudioFFTSize error:&error];
            if (!readOk || [buffer frameLength] == 0) return false;

            float* const* channels = [buffer floatChannelData];
            if (!channels) return false;

            std::array<float, kAudioFFTSize> samples{};
            const AVAudioFrameCount frameLength = std::min<AVAudioFrameCount>([buffer frameLength], kAudioFFTSize);
            const AVAudioChannelCount channelCount = std::min<AVAudioChannelCount>(m_channels, [buffer format].channelCount);
            for (AVAudioFrameCount i = 0; i < frameLength; ++i) {
                float mono = 0.0f;
                for (AVAudioChannelCount c = 0; c < channelCount; ++c) {
                    mono += channels[c][i];
                }
                samples[(size_t)i] = mono / (float)std::max<AVAudioChannelCount>(1, channelCount);
            }

            std::array<float, kAudioFFTSize / 2> real{};
            std::array<float, kAudioFFTSize / 2> imag{};
            for (int i = 0; i < kAudioFFTSize / 2; ++i) {
                real[(size_t)i] = samples[(size_t)(i * 2)];
                imag[(size_t)i] = samples[(size_t)(i * 2 + 1)];
            }

            DSPSplitComplex split{real.data(), imag.data()};
            vDSP_fft_zrip(m_fftSetup, &split, 1, kAudioFFTLog2, FFT_FORWARD);
            fillDest64FromSplitFFT(split, dest64);
            return true;
        }
    }

  private:
    __strong AVAudioFile* m_file = nil;
    __strong AVAudioFormat* m_format = nil;
    double m_sampleRate = 44100.0;
    AVAudioFramePosition m_length = 0;
    AVAudioChannelCount m_channels = 1;
    FFTSetup m_fftSetup = nullptr;
    bool m_ok = false;
};

static VDSPSoundSpectrumAnalyzer* analyzerForSound(WallpaperEngine::Assets::AssetLocator& assets,
                                                   const std::string& soundFile) {
    static std::mutex s_audioAnalyzerMutex;
    static std::unordered_map<std::string, std::unique_ptr<VDSPSoundSpectrumAnalyzer>> s_audioAnalyzers;

    std::filesystem::path physical;
    try {
        physical = assets.physicalPath(soundFile);
    } catch (...) {
        return nullptr;
    }

    const std::string key = physical.string();
    std::lock_guard<std::mutex> lock(s_audioAnalyzerMutex);
    auto it = s_audioAnalyzers.find(key);
    if (it == s_audioAnalyzers.end()) {
        auto analyzer = std::make_unique<VDSPSoundSpectrumAnalyzer>(key);
        it = s_audioAnalyzers.emplace(key, std::move(analyzer)).first;
    }
    return it->second && it->second->ok() ? it->second.get() : nullptr;
}

static void updateAudioReactiveScales(SceneRuntime& scene, float dtSeconds) {
    if (!envFlag("SCENE_AUDIO_SCALE", true)) return;
    auto eval = [&](AudioReactiveScaleConfig& cfg) -> glm::vec3 {
        const int frequency = std::clamp(cfg.frequency, 0, 15);
        const float sample = scene.audio.spectrum16[(size_t)frequency];
        const float audioDelta = sample - cfg.smoothValue;
        cfg.smoothValue += audioDelta * std::min(1.0f, dtSeconds * cfg.smoothing);
        cfg.smoothValue = std::clamp(cfg.smoothValue, 0.0f, 1.0f);
        const float factor = cfg.smoothValue * (cfg.maxValue - cfg.minValue) + cfg.minValue;
        const float scalar = cfg.baseScale.x * factor;
        return glm::vec3(scalar, scalar, scalar);
    };

    // Sample one band from whichever spectrum mip the script asked for.
    auto sampleBand = [&](const AudioReactiveAnglesZ& cfg) -> float {
        const int res = cfg.frequencyResolution;
        const int band = std::clamp(cfg.frequency, 0, res - 1);
        switch (res) {
            case 64: return scene.audio.spectrum64[(size_t)band];
            case 32: return scene.audio.spectrum32[(size_t)band];
            case 16:
            default: return scene.audio.spectrum16[(size_t)band];
        }
    };

    auto evalAnglesZ = [&](AudioReactiveAnglesZ& cfg) -> float {
        const float sample = sampleBand(cfg);
        const float audioDelta = sample - cfg.smoothValue;
        // Match mumu/WE-preset script:
        //   smoothValue += audioDelta * frametime * smoothingRate
        // (no extra std::min(1, …) clamp — the script doesn't have one and
        // it would suppress fast attacks at low frame rates).
        cfg.smoothValue += audioDelta * dtSeconds * cfg.smoothing;
        cfg.smoothValue = std::clamp(cfg.smoothValue, cfg.smoothMin, cfg.smoothMax);
        return cfg.baseAngleZ + cfg.multiplier * cfg.smoothValue;
    };

    for (auto& [id, node] : scene.nodeTransforms) {
        (void)id;
        if (node.audioScale) {
            node.scale = eval(*node.audioScale);
        }
    }
    auto evalScalar = [&](AudioReactiveScalar& cfg) -> float {
        const int res = cfg.frequencyResolution;
        const int band = std::clamp(cfg.frequency, 0, res - 1);
        float sample = 0.0f;
        switch (res) {
            case 64: sample = scene.audio.spectrum64[(size_t)band]; break;
            case 32: sample = scene.audio.spectrum32[(size_t)band]; break;
            case 16:
            default: sample = scene.audio.spectrum16[(size_t)band]; break;
        }
        const float delta = sample - cfg.smoothValue;
        cfg.smoothValue += delta * dtSeconds * cfg.smoothing;
        cfg.smoothValue = std::clamp(cfg.smoothValue, cfg.smoothMin, cfg.smoothMax);
        return cfg.multiplier * cfg.smoothValue;
    };

    for (auto& obj : scene.objects) {
        if (obj.audioScale && obj.scale && obj.scale->value) {
            obj.scale->value->update(eval(*obj.audioScale));
        }
        if (obj.audioAnglesZ && obj.angles && obj.angles->value) {
            glm::vec3 a = obj.angles->value->getVec3();
            a.z = evalAnglesZ(*obj.audioAnglesZ);
            obj.angles->value->update(a);
        }
        if (envFlag("SCENE_AUDIO_CONST", true))
        for (auto& binding : obj.audioConstantBindings) {
            if (binding.passIndex < 0 || binding.passIndex >= (int)obj.effectPasses.size()) continue;
            auto& constants = obj.effectPasses[(size_t)binding.passIndex].overrideConstants;
            auto cit = constants.find(binding.constantName);
            if (cit == constants.end()) {
                // Material-pass entries don't always carry the override; some
                // scenes set the script value on the base `constants` map.
                auto& baseConstants = obj.effectPasses[(size_t)binding.passIndex].constants;
                cit = baseConstants.find(binding.constantName);
                if (cit == baseConstants.end()) continue;
            }
            if (!cit->second || !cit->second->value) continue;
            const float scalar = evalScalar(binding.cfg);
            cit->second->value->update(scalar);
        }
    }
}

static void updateSceneAudio(SceneRuntime& scene,
                             WallpaperEngine::Assets::AssetLocator& assets,
                             float timeSeconds,
                             float dtSeconds) {
    std::array<float, 64> dest64{};

    if (!envFlag("SCENE_AUDIO_DISABLE", false)) {
        bool haveInput = false;

        if (auto fixedLevel = envFloatValue("SCENE_AUDIO_LEVEL")) {
            const float level = std::clamp(*fixedLevel, 0.0f, 1.0f);
            for (int i = 0; i < 64; ++i) {
                const float norm = (float)i / 63.0f;
                dest64[(size_t)i] = std::clamp(level * std::pow(1.0f - norm * 0.65f, 1.25f), 0.0f, 1.0f);
            }
            haveInput = true;
        }

        if (!haveInput && scene.audio.enabled && liveSystemAudioSpectrum(dest64)) {
            haveInput = true;
        }

        if (!haveInput && scene.audio.enabled) {
            // Scenes often attach multiple `sound:[]` objects: click-played
            // voice clips (silent until clicked) AND a continuously playing
            // BGM track.  This is only a fallback for headless tests or
            // systems where live capture is unavailable: real Wallpaper Engine
            // audio scripts follow the currently playing output stream, not a
            // scene-file clock guessed from renderer time.  We can't see the
            // WE editor "Start silent" /
            // "Loop" flags from scene.json reliably, but the BGM is almost
            // always far longer than the voice clips (mumu: BGM is 3.4MB /
            // ~3min, voice clips are 18-58KB / ~3-10s).  Pick the longest
            // file as the spectrum source.  Env override
            // `SCENE_AUDIO_SOURCE_HINT=<substring>` skips the duration
            // sort and picks the first file whose path contains the
            // substring (case-sensitive), to break ties or force a
            // specific clip during debugging.
            const char* hint = std::getenv("SCENE_AUDIO_SOURCE_HINT");
            VDSPSoundSpectrumAnalyzer* chosen = nullptr;
            double chosenDuration = -1.0;
            for (const auto& soundFile : scene.audio.soundFiles) {
                VDSPSoundSpectrumAnalyzer* analyzer = analyzerForSound(assets, soundFile);
                if (!analyzer) continue;
                if (hint && hint[0] && soundFile.find(hint) != std::string::npos) {
                    chosen = analyzer;
                    chosenDuration = analyzer->durationSeconds();
                    break;
                }
                const double dur = analyzer->durationSeconds();
                if (dur > chosenDuration) {
                    chosen = analyzer;
                    chosenDuration = dur;
                }
            }
            if (chosen) {
                if (const char* dbg = std::getenv("SCENE_AUDIO_DEBUG"); dbg && dbg[0] == '1') {
                    static bool sLogged = false;
                    if (!sLogged) {
                        sLog.out("[Audio/vDSP] picked source duration=", chosenDuration, "s");
                        sLogged = true;
                    }
                }
                if (chosen->spectrumAt(timeSeconds, dest64)) {
                    haveInput = true;
                }
            }
        }

        if (!haveInput && scene.audio.enabled && envFlag("SCENE_AUDIO_SYNTH", false)) {
            const float gain = envFloatValue("SCENE_AUDIO_GAIN").value_or(1.0f);
            for (int i = 0; i < 64; ++i) {
                const float norm = (float)i / 63.0f;
                const float bass = 0.5f + 0.5f * std::sin(timeSeconds * 3.4f + norm * 2.1f);
                const float treble = 0.5f + 0.5f * std::sin(timeSeconds * 9.7f + norm * 17.0f);
                const float falloff = std::pow(std::max(0.0f, 1.0f - norm), 1.35f);
                dest64[(size_t)i] = std::clamp(gain * (0.55f * bass * falloff + 0.16f * treble * (1.0f - falloff)), 0.0f, 1.0f);
            }
            haveInput = true;
        }
    }

    fillSpectrumMips(scene, dest64, dtSeconds);
    if (scene.audio.enabled) {
        updateAudioReactiveScales(scene, dtSeconds);
    }
}


static void updatePuppetControllers(SceneRuntime& scene, float dtSeconds) {
    for (auto& obj : scene.objects) {
        if (obj.puppetController != nullptr) {
            obj.puppetController->setAnimationLayers(obj.puppetAnimationLayers);
            obj.puppetController->update(dtSeconds);
        }
    }
}

static void updatePuppetPhysics(SceneRuntime& scene,
                                const EvaluatedScene& evaluatedScene,
                                float dtSeconds) {
    for (auto& obj : scene.objects) {
        if (obj.puppetController == nullptr ||
            !obj.puppetController->usesBonePhysics()) {
            continue;
        }
        const EvaluatedLayerNode* node = evaluatedScene.findNode(obj.id);
        if (!node) continue;
        glm::mat3 objectWorld = node->transform.worldMatrixYUp;
        if (!node->transform.hasWorldMatrixYUp) {
            const float angle = sceneAngleRadians(
                node->transform.worldAnglesDeg.z);
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            objectWorld = glm::mat3(1.0f);
            objectWorld[0][0] = node->transform.worldScale.x * c;
            objectWorld[0][1] = node->transform.worldScale.x * s;
            objectWorld[1][0] = -node->transform.worldScale.y * s;
            objectWorld[1][1] = node->transform.worldScale.y * c;
            objectWorld[2][0] = node->transform.worldOrigin.x;
            objectWorld[2][1] = node->transform.worldOrigin.y;
        }
        obj.puppetController->updatePhysics(
            dtSeconds, objectWorld);
    }
}


// ─── render() ────────────────────────────────────────────────────────────────

void SceneRenderer::render(SceneRuntime& scene,
                           WallpaperEngine::Assets::AssetLocator& assets,
                           id<MTLCommandBuffer> cmd,
                           id<MTLTexture> drawableTexture,
                           float timeSeconds,
                           Metal::OutputScalingMode outputScalingMode,
                           bool aggressiveOptimizationEnabled,
                           Metal::DynamicDistortionQuality dynamicDistortionQuality,
                           int msaaSampleCount,
                           bool deferredFinalRoiEnabled,
                           bool lazyImagePingRtsEnabled,
                           bool puppetEffectCompactionEnabled,
                           bool puppetSparseTemporalEffectsEnabled,
                           id<MTLTexture> temporalMotionTexture,
                           bool shaderMotionOutputEnabled,
                           bool puppetMotionProviderActive,
                           bool objectMotionGeometryOutputEnabled,
                           bool objectDepthGeometryOutputEnabled,
                           id<MTLTexture> temporalReactiveMaskTexture,
                           float playbackTimeScale,
                           float textSupersampleScale,
                           bool maskBoundaryReconstructionEnabled,
                           float maskBoundaryReconstructionScale,
                           RenderResolutionContext resolutionContext,
                           bool preserveSimulationElapsedTime,
                           std::span<const int> lateParticleOverlayIds,
                           std::span<const int> temporalParticleReactiveIds) {
    Metal::OptionalSignpostScope sp_render(
        Metal::signpostProfileEnabled(), "frame.scene_render");
    m_shaderMotionUnsupportedTemporalThisFrame = false;
    m_lastFramePuppetMotionObservation = {};
    m_lastFrameObjectMotionGeometries.clear();
    m_lastFrameObjectMotionCoverageSources.clear();
    m_lastFrameObjectMotionObservationComplete = false;
    m_lastFrameTemporalParticleReactiveObservation = {};
    m_lastFrameTemporalParticleMotionObservation = {};
    const bool objectGeometryCaptureEnabled =
        objectMotionGeometryOutputEnabled ||
        objectDepthGeometryOutputEnabled;
    if (objectGeometryCaptureEnabled &&
        m_lastFrameObjectMotionGeometries.capacity() < scene.objects.size()) {
        m_lastFrameObjectMotionGeometries.reserve(scene.objects.size());
    }
    if (objectGeometryCaptureEnabled &&
        m_lastFrameObjectMotionCoverageSources.capacity() <
            scene.objects.size()) {
        m_lastFrameObjectMotionCoverageSources.reserve(scene.objects.size());
    }
    // Stash MSAA option so downstream per-object rendering can request
    // MSAA-enabled render targets where appropriate (currently: puppet
    // albedo RTs — see SceneRendererImageObject.mm).
    m_msaaSampleCount = (msaaSampleCount > 1) ? msaaSampleCount : 1;
    // Experimental compose-layer FBO path.  When enabled, passthrough
    // objects route through renderComposeGroupCtx which allocates a
    // per-layer RT, re-evaluates children in compose-local space, and
    // flushes the layer to the scene FB as a positioned quad.
    static const bool kComposeFBOEnabled = envFlag("SCENE_COMPOSELAYER_FBO", true);
    const bool composeFBOEnabled = kComposeFBOEnabled;

    prepareFrameResources(scene, assets, playbackTimeScale);
    RenderFrameContext ctx = makeFrameTargetContext(
        scene,
        assets,
        cmd,
        drawableTexture,
        timeSeconds,
        outputScalingMode,
        aggressiveOptimizationEnabled,
        dynamicDistortionQuality,
        deferredFinalRoiEnabled,
        lazyImagePingRtsEnabled,
        puppetEffectCompactionEnabled,
        puppetSparseTemporalEffectsEnabled,
        temporalMotionTexture,
        shaderMotionOutputEnabled,
        temporalReactiveMaskTexture,
        textSupersampleScale,
        maskBoundaryReconstructionEnabled,
        maskBoundaryReconstructionScale,
        resolutionContext);
    ctx.objectMotionGeometryOutputEnabled = objectGeometryCaptureEnabled;
    ctx.objectDepthGeometryOutputEnabled =
        objectDepthGeometryOutputEnabled;
    ctx.puppetMotionProviderActive =
        puppetMotionProviderActive && shaderMotionOutputEnabled &&
        temporalMotionTexture != nil;
    ctx.puppetMotionObservationComplete =
        ctx.puppetMotionProviderActive;
    ctx.objectMotionObservationComplete =
        objectGeometryCaptureEnabled;
    ctx.objectMotionGeometries = objectGeometryCaptureEnabled
        ? &m_lastFrameObjectMotionGeometries
        : nullptr;
    ctx.objectMotionCoverageSources = objectGeometryCaptureEnabled
        ? &m_lastFrameObjectMotionCoverageSources
        : nullptr;
    ctx.lateParticleOverlayIds = lateParticleOverlayIds;
    ctx.temporalParticleReactiveIds = temporalParticleReactiveIds;
    const float dtSeconds =
        advanceFrameInputAndClock(scene, timeSeconds, playbackTimeScale,
                                  preserveSimulationElapsedTime);

    std::vector<ScriptAnimationRootEvent> scriptAnimationRoots = scriptAnimationRootEventsFromEnvironment();
    appendMediaScriptAnimationRoots(scene, scriptAnimationRoots, timeSeconds);
    const ScriptAnimationEventState scriptAnimationEvents =
        resolveScriptAnimationEvents(scene, scriptAnimationRoots, timeSeconds);
    const ScriptAnimationEventState* scriptAnimationEventState =
        scriptAnimationRoots.empty() ? nullptr : &scriptAnimationEvents;

    updateAndApplyTimeStage(scene, timeSeconds);
    updateShaderConstantAnimations(scene, timeSeconds, scriptAnimationEventState);
    // Media reveal gate. OFF: the per-object JS-timeline constant driving runs HERE (before
    // updateScriptRuntime), byte-identical to 5cc0ade. ON: the per-pass cover-reveal path runs
    // AFTER updateScriptRuntime instead (see below) so it sees this frame's freshly advanced
    // getAnimation timeline AND wins over the constant-script return readback (which would otherwise
    // write the cover Area reveal's stale init() frame-0 value and re-collapse it).
    const bool kCoverReveal = sceneJsCoverRevealActive(scene);
    if (!kCoverReveal && scene.scriptRuntime) {
        applyScriptTimelineConstantAnimationsLegacy(scene, [&scene](int objId) -> std::optional<float> {
            auto it = scene.jsRuntimeObjId.find(objId);
            if (it == scene.jsRuntimeObjId.end()) return std::nullopt;
            const ScriptObjectState& s = scene.scriptRuntime->objectState(it->second);
            if (s.animTouched && (s.animPlaying || s.animFrame > 0.01)) return (float)s.animFrame;
            return std::nullopt;
        });
    }
    maybeInjectFakeNowPlaying(timeSeconds);
    const ScriptSharedColorInputs nativeColorInputs = resolveNativeMediaArtworkColorInputs();
    const ScriptSharedState scriptSharedState = resolveScriptSharedState(scene, nativeColorInputs);
    applyScriptSharedState(scene, scriptSharedState);
    updateSceneAudio(scene, assets, timeSeconds, dtSeconds);

    updateFrameParallax(scene, dtSeconds);

    // Apply origin (position) keyframe animation before evaluation so the evaluated
    // geometry (authoredOriginScreen) and TransformResolver both see the animated
    // position (e.g. over_seas scrolling trains move from off-screen into view).
    updateOriginAnimations(scene, timeSeconds, scriptAnimationEventState);
    updateScaleAnimations(scene, timeSeconds, scriptAnimationEventState);

    // SCENE_JS_RUNTIME=1: tick the wallpaper's JavaScript (no-op when the flag is off).
    {
        Metal::OptionalSignpostScope spScriptRuntime(
            Metal::signpostProfileEnabled(), "frame.script_runtime");
        updateScriptRuntimeFrameBridge(scene, timeSeconds, dtSeconds, scriptSharedState,
                                       scriptAnimationEventState, ctx.orthoSafe);
    }

    // Bridge the engine's keyframe named-events into the JS runtime: dispatch each newly
    // active event (activation edge) to scripts' animationEvent (the author's scheduler
    // routes them). Additive — codex's C++ animation driving is untouched.
    if (scene.scriptRuntime && scriptAnimationEventState && !kCoverReveal) {
        for (const auto& name : scriptAnimationEvents.activeEvents) {
            if (!scene.prevScriptAnimEvents.count(name))
                scene.scriptRuntime->dispatchAnimationEvent(name);
        }
        scene.prevScriptAnimEvents = scriptAnimationEvents.activeEvents;
    } else if (kCoverReveal) {
        scene.prevScriptAnimEvents.clear();
    }

    // SCENE_JS_COVER_REVEAL ON: per-pass JS-timeline constant driving (the media cover's two
    // visible_area `Area` passes) from the getAnimation timelines the scheduler just advanced in
    // updateScriptRuntime. Runs AFTER updateScriptRuntime so it (a) reads this frame's timeline
    // frame and (b) WINS over the constant-script return readback. OFF: handled by the legacy
    // per-object call above (before updateScriptRuntime), byte-identical to 5cc0ade.
    if (kCoverReveal && scene.scriptRuntime) {
        applyScriptTimelineConstantAnimations(scene,
            [&scene](int objId, int eff, const std::string& cname) -> std::optional<ScriptTimelineSlot> {
                auto it = scene.jsRuntimeObjId.find(objId);
                if (it == scene.jsRuntimeObjId.end()) return std::nullopt;
                const ScriptAnimSlot sl = scene.scriptRuntime->animSlot(it->second, scriptAnimKey(eff, cname));
                if (sl.touched)
                    return ScriptTimelineSlot{(float)sl.frame, (float)sl.frameCount, sl.playing, sl.touched, sl.ended};
                return std::nullopt;  // never played → constAnim rests startpaused anims at frame 0
            },
            scriptAnimationEventState);
    }

    applyScriptPuppetAnimationLayerReadback(scene);

    // Explicit helper-pass constant dataflow. Scripts, properties, time-stage
    // constants, authored animations, audio bindings, and JS readback have all
    // updated the authored source pass for this frame. Generated helper passes
    // copy those final values now, before evaluation or any encoder observes
    // them, so lowering keeps one frame epoch without evaluating stateful JS
    // twice.
    for (auto& object : scene.objects) {
        auto& passes = object.effectPasses;
        for (auto& destination : passes) {
            if (!destination.constantSourceEffectPass.has_value()) continue;
            const size_t sourceIndex = *destination.constantSourceEffectPass;
            if (sourceIndex >= passes.size() || &destination == &passes[sourceIndex]) {
                continue;
            }
            const ScenePass& source = passes[sourceIndex];
            auto synchronize = [&](const auto& constants) {
                for (const auto& [key, sourceSetting] : constants) {
                    const auto destinationIt = destination.overrideConstants.find(key);
                    if (destinationIt == destination.overrideConstants.end() ||
                        !destinationIt->second || !destinationIt->second->value ||
                        !sourceSetting || !sourceSetting->value) {
                        continue;
                    }
                    destinationIt->second->value->update(*sourceSetting->value);
                }
            };
            synchronize(source.constants);
            synchronize(source.overrideConstants);
        }
    }

    updatePuppetControllers(scene, dtSeconds);

    std::unordered_set<int> activeNamedObjectAnimationIds;
    if (scene.scriptRuntime) {
        activeNamedObjectAnimationIds.reserve(scene.objects.size());
        for (const auto& obj : scene.objects) {
            auto it = scene.jsRuntimeObjId.find(obj.id);
            if (it == scene.jsRuntimeObjId.end()) continue;
            if (objectHasActiveNamedScriptAnimation(*scene.scriptRuntime, it->second, obj)) {
                activeNamedObjectAnimationIds.insert(obj.id);
            }
        }
    }

    // Reuse the structural scene graph across frames; evaluation still reads
    // current per-object values through the graph's stable object pointers.
    const SceneGraph& sceneGraph = [&]() -> const SceneGraph& {
        Metal::OptionalSignpostScope sp(Metal::signpostProfileEnabled(), "frame.evaluate");
        return sceneGraphForFrame(scene);
    }();
    EvaluatedScene evaluatedScene = [&]() {
        Metal::OptionalSignpostScope sp(Metal::signpostProfileEnabled(), "frame.evaluate.layers");
        return evaluateScene(scene, sceneGraph);
    }();

    // MDLS bone constraints are evaluated in scene/world space so physics-only
    // puppets react to motion of their image layer and parent hierarchy.  This
    // runs after layer evaluation (which provides the object matrix) and before
    // any render-path requests the final skin matrices.
    updatePuppetPhysics(scene, evaluatedScene, dtSeconds);

    // Object rendering uses local ping-pong RTs, then composites back into the scene
    // with the authored scene-space transform.

    TransformResolver transformResolver(scene, evaluatedScene);
    applySceneCameraLayer(scene, transformResolver);
    refreshScriptRuntimeCameraTransforms(scene, ctx.compSize);
    PreparedRenderPlanCache& preparedPlan = preparedRenderPlanForFrame(scene);
    const auto& renderOrder = preparedPlan.renderOrder;
    updateActiveSceneLights(scene, transformResolver);

    refreshLayerCompositeSourceIds(scene, transformResolver, preparedPlan);

    // DEBUG: SCENE_DUMP_OBJECTS=1 — one-time dump of the resolved draw order
    // (name / size / pass counts) to plan per-layer GPU-time A/B isolation.
    {
        static bool sDumpedObjects = false;
        const char* dumpEnv = ::getenv("SCENE_DUMP_OBJECTS");
        if (!sDumpedObjects && dumpEnv && dumpEnv[0] == '1') {
            sDumpedObjects = true;
            sLog.out("[ObjDump] === render order: ", renderOrder.size(), " image objects ===");
            for (size_t i = 0; i < renderOrder.size(); ++i) {
                const SceneObject& o = *renderOrder[i];
                sLog.out("[ObjDump] #", (int)i, " sceneIdx=", o.sceneIndex, " id=", o.id,
                         " size=", (int)o.size.x, "x", (int)o.size.y,
                         " mat=", (int)o.materialPasses.size(), " eff=", (int)o.effectPasses.size(),
                         " text=", o.textLayer ? 1 : 0, " name=\"", o.name, "\"");
                auto readsScene = [](const auto& ep) {
                    auto isScene = [](const std::string& n) {
                        return n == "previous" || n == "_rt_FullFrameBuffer" ||
                               n == "_rt_FullFrameBuffer_Copy";
                    };
                    for (const auto& tb : ep.textures) if (isScene(tb.name)) return true;
                    for (const auto& b : ep.binds) if (isScene(b.second)) return true;
                    return false;
                };
                for (size_t p = 0; p < o.effectPasses.size(); ++p) {
                    const auto& ep = o.effectPasses[p];
                    sLog.out("[ObjDump]      eff#", (int)p, " shader=", ep.shaderName,
                             " target=", ep.target.value_or("(pingpong)"),
                             " readsScene=", readsScene(ep) ? 1 : 0);
                }
            }
        }
    }

    int maxVisibleParticleSceneIndex = std::numeric_limits<int>::min();
    bool hasVisibleParticles = false;
    for (const auto& pobj : scene.particles) {
        if (std::binary_search(ctx.lateParticleOverlayIds.begin(),
                               ctx.lateParticleOverlayIds.end(),
                               pobj.id)) {
            continue;
        }
        const bool particleVisible =
            transformResolver.resolveParticleVisible(pobj);
        if (!particleVisible) continue;
        hasVisibleParticles = true;
        maxVisibleParticleSceneIndex =
            std::max(maxVisibleParticleSceneIndex, pobj.sceneIndex);
    }
    std::vector<const SceneObject*> overlayAfterParticles;
    std::unordered_set<int> overlayAfterParticleIds;
    if (hasVisibleParticles) {
        for (const auto* objPtr : renderOrder) {
            if (objPtr->sceneIndex > maxVisibleParticleSceneIndex) {
                overlayAfterParticles.push_back(objPtr);
                overlayAfterParticleIds.insert(objPtr->id);
            }
        }
    }

    refreshPreparedDynamicFacts(scene, assets, preparedPlan);

    ctx.scriptAnimationEvents = scriptAnimationEventState;
    ctx.frameIndex = m_frameCounter++;
    m_rts.beginFrame(ctx.frameIndex);
    static const bool encoderBreakStatsEnabled =
        envFlag("SCENE_ENCODER_BREAK_STATS", false);
    ctx.encoderBoundaryStats.enabled = encoderBreakStatsEnabled;
    ctx.viewProj = temporalJitteredViewProjection(
        orthographicSceneViewProjection(
            scene, ctx.orthoSafe, ctx.nearZ, ctx.farZ),
        ctx.resolution);
    ctx.dtSeconds = dtSeconds;
    ctx.evaluatedScene = &evaluatedScene;
    ctx.sceneGraph = &sceneGraph;
    ctx.transformResolver = &transformResolver;
    ctx.renderObjectIndexById = &preparedPlan.objectIndexById;
    ctx.renderOrder = std::span<const SceneObject* const>(
        preparedPlan.renderOrder.data(), preparedPlan.renderOrder.size());
    ctx.maxVisibleParticleSceneIndex = maxVisibleParticleSceneIndex;
    ctx.hasVisibleParticles = hasVisibleParticles;
    ctx.overlayAfterParticles = std::move(overlayAfterParticles);
    ctx.overlayAfterParticleIds = std::move(overlayAfterParticleIds);

    beginTemporalParticleReactiveFrame(ctx);

    renderDirectionalShadowPhase(ctx);
    renderModelPhase(ctx);

    static const bool composeFBOCacheTrace = envFlag("SCENE_COMPOSELAYER_FBO_CACHE_TRACE", false);
    static const bool composeFBOTrace = envFlag("SCENE_COMPOSELAYER_FBO_TRACE", false);
    static const bool composeFBOChildStats =
        envFlag("SCENE_COMPOSELAYER_FBO_CHILD_STATS", false);
    const bool composeFBOChildStatsEnabled =
        composeFBOChildStats || composeFBOCacheTrace || composeFBOTrace;

    dispatchCursorEventsCtx(ctx, activeNamedObjectAnimationIds);
    renderObjectParticlePhaseCtx(
        ctx, composeFBOEnabled, activeNamedObjectAnimationIds);


    flushPendingTemporalMotionCompositesCtx(ctx);
    clearTemporalMotionTextureIfNeededCtx(ctx, @"shaderMotionDeferredTemporalClear");
    finalizeTemporalParticleReactiveFrame(ctx);
    dumpFrameStageCtx(ctx, "after_temporal");
    applySceneBloomPostCtx(ctx);
    dumpFrameStageCtx(ctx, "after_scene_bloom");

    ensureFrameHasContentCtx(ctx);
    presentFrameCtx(ctx);
    closeFrameCtx(ctx, composeFBOChildStatsEnabled);
}

} // namespace SceneRuntime
