// SceneRendererEffectProfile.mm — verbatim extraction from
// SceneRendererImageObject.mm (formerly file-scope static helpers, lines ~387-552,
// excluding vectorFloat2 which stays in the god file). Behavior is byte-for-byte
// identical; only effectPassProfileEnabled() and recordEffectPassProfile() dropped
// their `static` linkage to match the external declarations in the header. The
// remaining helpers and the stats map/mutex keep internal linkage in this TU.
#import "SceneRendererEffectProfile.h"

#include "WallpaperEngine/Logging/Log.h"
#include "SceneRuntime.h"
#include "SceneShaderMetadata.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <fstream>
#include <initializer_list>
#include <mach/mach_time.h>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>

#include <nlohmann/json.hpp>
#include <unordered_map>
#include <vector>

namespace SceneRuntime {

struct EffectPassProfileStats {
    std::string shaderName;
    std::string objectName;
    std::string dstName;
    std::string sourceName;
    std::string targetName;
    int objectId = 0;
    size_t effectPassIndex = 0;
    int passType = 0;
    int blendMode = 0;
    int alphaWritingMode = 0;
    int maxWidth = 0;
    int maxHeight = 0;
    uint64_t sampleCount = 0;
    uint64_t pixelFormat = 0;
    bool explicitTarget = false;
    bool distortionTarget = false;
    bool fileMask = false;
    bool anyScissor = false;
    bool anyFbFetch = false;
    bool anyFallback = false;
    bool readsCurrent = false;
    bool readsDestination = false;
    bool sameFrameOverwrite = false;
    bool writesScene = false;
    bool implicitPingPong = false;
    uint32_t dependencyMask = 0;
    uint32_t textureSlotsMask = 0;
    std::array<std::string, 16> textureNames{};
    bool variableTextureNames = false;
    int maxConsumers = 0;
    uint64_t draws = 0;
    uint64_t dstPixels = 0;
    uint64_t effectivePixels = 0;
    uint64_t cpuNs = 0;
};

enum EffectAuditDependency : uint32_t {
    EffectAuditDependencyScript = 1u << 8,
    EffectAuditDependencyUserProperty = 1u << 9,
    EffectAuditDependencyAnimation = 1u << 10,
    EffectAuditDependencyAudioBinding = 1u << 11,
    EffectAuditDependencyDynamicTexture = 1u << 12,
    EffectAuditDependencyVideo = 1u << 13,
    EffectAuditDependencyMedia = 1u << 14,
    EffectAuditDependencyFeedback = 1u << 15,
    EffectAuditDependencyExternalTarget = 1u << 16,
};

struct EffectPassGpuStats {
    std::string shaderName;
    std::string objectName;
    std::string dstName;
    int objectId = 0;
    uint64_t samples = 0;
    uint64_t invalid = 0;
    uint64_t gpuNs = 0;
    std::string unavailableReason;
};

static std::unordered_map<std::string, EffectPassProfileStats>& effectPassProfileStatsMap() {
    static auto* stats = new std::unordered_map<std::string, EffectPassProfileStats>();
    return *stats;
}

static std::mutex& effectPassProfileMutex() {
    static auto* m = new std::mutex();
    return *m;
}

static std::unordered_map<std::string, EffectPassGpuStats>& effectPassGpuStatsMap() {
    static auto* stats = new std::unordered_map<std::string, EffectPassGpuStats>();
    return *stats;
}

static std::string effectPassGpuKey(int objectId,
                                    const std::string& shaderName,
                                    const std::string& dstName) {
    return std::to_string(objectId) + "|" + shaderName + "|" + dstName;
}

static bool containsAny(std::string_view source,
                        std::initializer_list<std::string_view> tokens) {
    for (const auto token : tokens) {
        if (source.find(token) != std::string_view::npos) return true;
    }
    return false;
}

static bool textureNameIsDynamic(const std::string& name, const SceneRuntime& scene) {
    if (name.empty()) return false;
    if (name == "previous" || name == "$mediaThumbnail" ||
        name == "$mediaPreviousThumbnail") {
        return true;
    }
    return scene.videoControls.find(name) != scene.videoControls.end();
}

static bool settingMapHasUserProperty(
    const WallpaperEngine::Data::Model::ShaderConstantMap& settings) {
    for (const auto& [_, setting] : settings) {
        if (setting && setting->property) return true;
    }
    return false;
}

static bool passReadsNamedTexture(const ScenePass& pass, const std::string& name) {
    if (name.empty()) return false;
    if (pass.source.has_value() && *pass.source == name) return true;
    for (const auto& texture : pass.textures) {
        if (texture.name == name) return true;
    }
    for (const auto& [_, boundName] : pass.binds) {
        if (boundName == name) return true;
    }
    return false;
}

static int downstreamConsumerCount(const SceneObject& obj,
                                   size_t effectPassIndex,
                                   const ScenePass& pass,
                                   const std::string& dstName) {
    // An implicit ping result has exactly one consumer: either the next
    // ordinary pass or, when it is terminal, the object composite.  The old
    // diagnostic counted both for every non-terminal implicit pass, which made
    // single-consumer fusion audits conservatively reject all ordinary chains.
    if (!pass.target.has_value()) return 1;

    int consumers = 0;
    for (size_t i = effectPassIndex + 1; i < obj.effectPasses.size(); ++i) {
        const auto& later = obj.effectPasses[i];
        if (later.type == PassType::Swap) continue;
        const bool reads = passReadsNamedTexture(later, dstName);
        if (reads) consumers++;
        // A later write to the same named target starts a new reaching
        // definition.  Reads after that point consume the newer value and must
        // not inflate this pass's consumer count.
        if (later.target.has_value() && *later.target == dstName) break;
    }
    return consumers;
}

static bool outputOverwrittenLater(const SceneObject& obj,
                                   size_t effectPassIndex,
                                   const std::string& dstName) {
    if (dstName.empty()) return false;
    for (size_t i = effectPassIndex + 1; i < obj.effectPasses.size(); ++i) {
        const auto& later = obj.effectPasses[i];
        if (later.target.has_value() && *later.target == dstName) return true;
    }
    return false;
}

static uint32_t effectPassDependencyMask(
    const SceneObject& obj,
    const ScenePass& pass,
    size_t effectPassIndex,
    const SceneRuntime& scene,
    const std::array<id<MTLTexture>, 16>& textureSlots,
    const std::array<std::string, 16>& textureNames,
    id<MTLTexture> destinationTexture,
    bool fbFetch,
    uint32_t shaderDependencyMask) {
    uint32_t mask = shaderDependencyMask;

    if (settingMapHasUserProperty(pass.constants) ||
        settingMapHasUserProperty(pass.overrideConstants) ||
        (pass.effectVisible && pass.effectVisible->property)) {
        mask |= EffectAuditDependencyUserProperty;
    }
    if (!pass.constantAnimations.empty() || !pass.timeStageConstantNames.empty()) {
        mask |= EffectAuditDependencyAnimation;
    }
    if (!pass.scriptSharedColorBindings.empty()) {
        mask |= EffectAuditDependencyScript | EffectAuditDependencyMedia;
    }
    for (const auto& binding : obj.audioConstantBindings) {
        if (binding.passIndex == (int)effectPassIndex) {
            mask |= (uint32_t)EffectAuditDependencyAudioBinding |
                    (uint32_t)ShaderRuntimeDependencyAudio |
                    (uint32_t)ShaderRuntimeDependencyFrameTime;
        }
    }

    for (const auto& script : scene.capturedScripts) {
        if (script.objId != obj.id) continue;
        if (pass.effectInstanceId.has_value() &&
            script.effectInstanceId != *pass.effectInstanceId) {
            continue;
        }
        if (!pass.effectInstanceId.has_value() && script.effectInstanceId >= 0) continue;
        mask |= EffectAuditDependencyScript;
        const std::string_view source = script.source;
        if (containsAny(source, {"registerAudioBuffers", "audioBuffer", "audioBuffers"})) {
            mask |= ShaderRuntimeDependencyAudio;
        }
        if (containsAny(source, {"engine.frametime", "engine.frameTime"})) {
            mask |= ShaderRuntimeDependencyFrameTime;
        }
        if (containsAny(source, {"input.cursor", "cursorWorldPosition", "cursorScreenPosition",
                                 "cursorPosition"})) {
            mask |= ShaderRuntimeDependencyPointer;
        }
        if (containsAny(source, {"registerMedia", "mediaThumbnail", "playbackState",
                                 "MediaPlayback", "MediaProperties"})) {
            mask |= EffectAuditDependencyMedia;
        }
    }

    for (size_t i = 0; i < textureSlots.size(); ++i) {
        if (!textureSlots[i]) continue;
        if (textureSlots[i] == destinationTexture || textureNames[i] == "previous") {
            mask |= EffectAuditDependencyFeedback;
        }
        if (textureNameIsDynamic(textureNames[i], scene)) {
            mask |= EffectAuditDependencyDynamicTexture;
            if (scene.videoControls.find(textureNames[i]) != scene.videoControls.end()) {
                mask |= EffectAuditDependencyVideo;
            }
            if (textureNames[i] == "$mediaThumbnail" ||
                textureNames[i] == "$mediaPreviousThumbnail") {
                mask |= EffectAuditDependencyMedia;
            }
        }
    }
    if (fbFetch) mask |= EffectAuditDependencyFeedback;
    if (pass.target.has_value()) mask |= EffectAuditDependencyExternalTarget;
    return mask;
}

static std::string dependencyMaskDescription(uint32_t mask) {
    struct Entry { uint32_t bit; const char* name; };
    static constexpr Entry entries[] = {
        {ShaderRuntimeDependencyTime, "time"},
        {ShaderRuntimeDependencyFrameTime, "frametime"},
        {ShaderRuntimeDependencyAudio, "audio"},
        {ShaderRuntimeDependencyPointer, "pointer"},
        {ShaderRuntimeDependencyTextureInput, "texture"},
        {EffectAuditDependencyScript, "script"},
        {EffectAuditDependencyUserProperty, "user"},
        {EffectAuditDependencyAnimation, "animation"},
        {EffectAuditDependencyAudioBinding, "audioBinding"},
        {EffectAuditDependencyDynamicTexture, "dynamicTexture"},
        {EffectAuditDependencyVideo, "video"},
        {EffectAuditDependencyMedia, "media"},
        {EffectAuditDependencyFeedback, "feedback"},
        {EffectAuditDependencyExternalTarget, "externalTarget"},
    };
    std::string out;
    for (const auto& entry : entries) {
        if ((mask & entry.bit) == 0) continue;
        if (!out.empty()) out += ",";
        out += entry.name;
    }
    return out.empty() ? "none" : out;
}

static bool conservativeHalfRateEligible(const EffectPassProfileStats& stats) {
    constexpr uint32_t hardReject =
        ShaderRuntimeDependencyFrameTime |
        ShaderRuntimeDependencyAudio |
        ShaderRuntimeDependencyPointer |
        ShaderRuntimeDependencyTextureInput |
        EffectAuditDependencyScript |
        EffectAuditDependencyAnimation |
        EffectAuditDependencyAudioBinding |
        EffectAuditDependencyDynamicTexture |
        EffectAuditDependencyVideo |
        EffectAuditDependencyMedia |
        EffectAuditDependencyFeedback |
        EffectAuditDependencyExternalTarget;
    return (stats.dependencyMask & hardReject) == 0 &&
           !stats.sameFrameOverwrite &&
           !stats.writesScene &&
           !stats.anyFallback;
}

static uint64_t effectPassProfileEffectivePixels(const MTLScissorRect* scissor,
                                                 int width,
                                                 int height) {
    if (scissor && scissor->width > 0 && scissor->height > 0) {
        return (uint64_t)scissor->width * (uint64_t)scissor->height;
    }
    return (uint64_t)std::max(0, width) * (uint64_t)std::max(0, height);
}

static void reportEffectPassProfile() {
    std::vector<EffectPassProfileStats> rows;
    std::vector<EffectPassGpuStats> gpuRows;
    {
        std::lock_guard<std::mutex> lock(effectPassProfileMutex());
        rows.reserve(effectPassProfileStatsMap().size());
        for (const auto& [_, v] : effectPassProfileStatsMap()) {
            rows.push_back(v);
        }
        gpuRows.reserve(effectPassGpuStatsMap().size());
        for (const auto& [_, v] : effectPassGpuStatsMap()) {
            gpuRows.push_back(v);
        }
    }
    if (rows.empty() && gpuRows.empty()) return;

    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
        if (a.effectivePixels != b.effectivePixels) return a.effectivePixels > b.effectivePixels;
        return a.draws > b.draws;
    });

    uint64_t totalEffectivePixels = 0;
    uint64_t totalDstPixels = 0;
    uint64_t frameEstimate = 0;
    for (const auto& r : rows) {
        totalEffectivePixels += r.effectivePixels;
        totalDstPixels += r.dstPixels;
        frameEstimate = std::max(frameEstimate, r.draws);
    }
    frameEstimate = std::max<uint64_t>(1, frameEstimate);

    int top = 24;
    if (const char* s = ::getenv("SCENE_EFFECT_PROFILE_TOP"); s && s[0]) {
        top = std::max(1, std::atoi(s));
    }
    top = std::min<int>(top, (int)rows.size());

    sLog.out("[EffectProfile] entries=", rows.size(),
             " frames~=", frameEstimate,
             " dstPixels/frame~=", (double)totalDstPixels / (double)frameEstimate / 1000000.0, "MP",
             " effectivePixels/frame~=", (double)totalEffectivePixels / (double)frameEstimate / 1000000.0, "MP",
             " top=", top);
    for (int i = 0; i < top; ++i) {
        const auto& r = rows[(size_t)i];
        const double avgDstMP = r.draws ? (double)r.dstPixels / (double)r.draws / 1000000.0 : 0.0;
        const double avgEffMP = r.draws ? (double)r.effectivePixels / (double)r.draws / 1000000.0 : 0.0;
        const double avgCpuMs = r.draws ? (double)r.cpuNs / (double)r.draws / 1000000.0 : 0.0;
        const double coverage = r.dstPixels ? (double)r.effectivePixels / (double)r.dstPixels : 0.0;
        const double retainBGRA8MiB =
            (double)r.maxWidth * (double)r.maxHeight * 4.0 / (1024.0 * 1024.0);
        sLog.out("[EffectProfile] #", (i + 1),
                 " shader=", r.shaderName.empty() ? "<copy/fallback>" : r.shaderName,
                 " obj=", r.objectId, "(", r.objectName, ")",
                 " dst=", r.dstName,
                 " max=", r.maxWidth, "x", r.maxHeight,
                 " samples=", r.sampleCount,
                 " n=", r.draws,
                 " avgDst=", avgDstMP, "MP",
                 " avgEffective=", avgEffMP, "MP",
                 " coverage=", coverage,
                 " cpu=", avgCpuMs, "ms",
                 " target=", r.explicitTarget ? 1 : 0,
                 " distort=", r.distortionTarget ? 1 : 0,
                 " mask=", r.fileMask ? 1 : 0,
                 " scissor=", r.anyScissor ? 1 : 0,
                 " fbFetch=", r.anyFbFetch ? 1 : 0,
                 " fallback=", r.anyFallback ? 1 : 0,
                 " deps=", dependencyMaskDescription(r.dependencyMask),
                 " texSlots=0x", std::hex, r.textureSlotsMask, std::dec,
                 " boundCurrent=", r.readsCurrent ? 1 : 0,
                 " selfBound=", r.readsDestination ? 1 : 0,
                 " consumers=", r.maxConsumers,
                 " overwrite=", r.sameFrameOverwrite ? 1 : 0,
                 " implicitPing=", r.implicitPingPong ? 1 : 0,
                 " retainBGRA8=", retainBGRA8MiB, "MiB",
                 " halfRateEligible=", conservativeHalfRateEligible(r) ? 1 : 0);
    }

    std::sort(gpuRows.begin(), gpuRows.end(), [](const auto& a, const auto& b) {
        const double aAvg = a.samples ? (double)a.gpuNs / (double)a.samples : 0.0;
        const double bAvg = b.samples ? (double)b.gpuNs / (double)b.samples : 0.0;
        return aAvg > bAvg;
    });
    for (const auto& r : gpuRows) {
        const double avgGpuMs = r.samples
            ? (double)r.gpuNs / (double)r.samples / 1000000.0
            : 0.0;
        sLog.out("[EffectGpuProfile] shader=", r.shaderName,
                 " obj=", r.objectId, "(", r.objectName, ")",
                 " dst=", r.dstName,
                 " samples=", r.samples,
                 " invalid=", r.invalid,
                 " avgFragment=", avgGpuMs, "ms",
                 " halfRateCeiling=", avgGpuMs * 0.5, "ms/frame",
                 " unavailable=", r.unavailableReason.empty() ? "-" : r.unavailableReason);
    }

    const char* jsonPath = ::getenv("SCENE_EFFECT_PROFILE_JSON");
    if (jsonPath && jsonPath[0]) {
        nlohmann::json report;
        report["schema"] = "scene_macos.effect-profile.v2";
        report["framesEstimate"] = frameEstimate;
        report["passes"] = nlohmann::json::array();
        report["gpuSamples"] = nlohmann::json::array();
        for (const auto& r : rows) {
            const double avgDstMP = r.draws
                ? (double)r.dstPixels / (double)r.draws / 1000000.0 : 0.0;
            const double avgEffectiveMP = r.draws
                ? (double)r.effectivePixels / (double)r.draws / 1000000.0 : 0.0;
            const double avgCpuMs = r.draws
                ? (double)r.cpuNs / (double)r.draws / 1000000.0 : 0.0;
            const double retainBGRA8MiB =
                (double)r.maxWidth * (double)r.maxHeight * 4.0 / (1024.0 * 1024.0);
            nlohmann::json textureBindings = nlohmann::json::array();
            for (size_t slot = 0; slot < r.textureNames.size(); ++slot) {
                if ((r.textureSlotsMask & (1u << slot)) == 0) continue;
                textureBindings.push_back({
                    {"slot", slot},
                    {"name", r.textureNames[slot]},
                });
            }
            report["passes"].push_back({
                {"shader", r.shaderName},
                {"objectId", r.objectId},
                {"objectName", r.objectName},
                {"passIndex", r.effectPassIndex},
                {"passType", r.passType},
                {"source", r.sourceName},
                {"target", r.targetName},
                {"destination", r.dstName},
                {"width", r.maxWidth},
                {"height", r.maxHeight},
                {"sampleCount", r.sampleCount},
                {"pixelFormat", r.pixelFormat},
                {"blendMode", r.blendMode},
                {"normalBlend", r.blendMode ==
                    (int)WallpaperEngine::Data::Model::BlendingMode_Normal},
                {"alphaWritingMode", r.alphaWritingMode},
                {"draws", r.draws},
                {"avgDestinationMP", avgDstMP},
                {"avgEffectiveMP", avgEffectiveMP},
                {"avgCpuMs", avgCpuMs},
                {"dependencyMask", r.dependencyMask},
                {"dependencies", dependencyMaskDescription(r.dependencyMask)},
                {"textureSlotsMask", r.textureSlotsMask},
                {"textureBindings", textureBindings},
                {"variableTextureBindings", r.variableTextureNames},
                {"boundCurrent", r.readsCurrent},
                {"selfBound", r.readsDestination},
                {"consumers", r.maxConsumers},
                {"sameFrameOverwrite", r.sameFrameOverwrite},
                {"writesScene", r.writesScene},
                {"implicitPingPong", r.implicitPingPong},
                {"explicitTarget", r.explicitTarget},
                {"fileMask", r.fileMask},
                {"framebufferFetch", r.anyFbFetch},
                {"fallback", r.anyFallback},
                {"retainBGRA8MiB", retainBGRA8MiB},
                {"halfRateEligible", conservativeHalfRateEligible(r)},
                {"profileKey", std::to_string(r.objectId) + "|" + r.shaderName},
                {"passKey", std::to_string(r.objectId) + "|" +
                    std::to_string(r.effectPassIndex) + "|" + r.shaderName + "|" + r.dstName},
            });
        }
        for (const auto& r : gpuRows) {
            const double avgGpuMs = r.samples
                ? (double)r.gpuNs / (double)r.samples / 1000000.0 : 0.0;
            report["gpuSamples"].push_back({
                {"shader", r.shaderName},
                {"objectId", r.objectId},
                {"objectName", r.objectName},
                {"destination", r.dstName},
                {"samples", r.samples},
                {"invalid", r.invalid},
                {"avgFragmentMs", avgGpuMs},
                {"halfRateCeilingMs", avgGpuMs * 0.5},
                {"unavailable", r.unavailableReason},
                {"profileKey", std::to_string(r.objectId) + "|" + r.shaderName},
            });
        }
        std::ofstream out(jsonPath, std::ios::binary | std::ios::trunc);
        if (out) {
            out << report.dump(2) << '\n';
            sLog.out("[EffectProfile] json=", jsonPath);
        } else {
            sLog.error("[EffectProfile] json write failed path=", jsonPath);
        }
    }
}

static void ensureEffectProfileReportRegistered() {
    static const bool registered = []() {
        std::atexit(reportEffectPassProfile);
        return true;
    }();
    (void)registered;
}

bool effectPassProfileEnabled() {
    static const bool enabled = []() {
        const char* s = ::getenv("SCENE_EFFECT_PROFILE");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    if (enabled) ensureEffectProfileReportRegistered();
    return enabled;
}

void recordEffectPassProfile(const SceneObject& obj,
                             const ScenePass& pass,
                             size_t effectPassIndex,
                             const SceneRuntime& scene,
                             const std::string& dstName,
                             int width,
                             int height,
                             const std::array<id<MTLTexture>, 16>& textureSlots,
                             const std::array<std::string, 16>& textureNames,
                             id<MTLTexture> currentTexture,
                             id<MTLTexture> destinationTexture,
                             const MTLScissorRect* scissor,
                             bool explicitTarget,
                             bool distortionTarget,
                             bool fileMask,
                             bool fbFetch,
                             bool fallback,
                             uint32_t shaderDependencyMask,
                             uint64_t cpuNs) {
    if (!effectPassProfileEnabled() || width <= 0 || height <= 0) return;
    const uint64_t dstPixels = (uint64_t)width * (uint64_t)height;
    const uint64_t effectivePixels = effectPassProfileEffectivePixels(scissor, width, height);
    uint32_t textureSlotsMask = 0;
    bool readsCurrent = false;
    bool readsDestination = false;
    for (size_t i = 0; i < textureSlots.size(); ++i) {
        if (!textureSlots[i]) continue;
        textureSlotsMask |= (1u << i);
        readsCurrent = readsCurrent || textureSlots[i] == currentTexture;
        readsDestination = readsDestination || textureSlots[i] == destinationTexture;
    }
    const uint32_t dependencyMask = effectPassDependencyMask(
        obj, pass, effectPassIndex, scene, textureSlots, textureNames,
        destinationTexture, fbFetch, shaderDependencyMask);
    const int consumers = downstreamConsumerCount(obj, effectPassIndex, pass, dstName);
    const bool overwrite = outputOverwrittenLater(obj, effectPassIndex, dstName);
    std::ostringstream key;
    key << pass.shaderName << "|obj=" << obj.id
        << "|index=" << effectPassIndex
        << "|dst=" << dstName
        << "|size=" << width << "x" << height
        << "|target=" << (explicitTarget ? 1 : 0)
        << "|distort=" << (distortionTarget ? 1 : 0)
        << "|mask=" << (fileMask ? 1 : 0)
        << "|scissor=" << (scissor ? 1 : 0)
        << "|fb=" << (fbFetch ? 1 : 0)
        << "|fallback=" << (fallback ? 1 : 0);

    std::lock_guard<std::mutex> lock(effectPassProfileMutex());
    auto& s = effectPassProfileStatsMap()[key.str()];
    if (s.draws == 0) {
        s.shaderName = pass.shaderName;
        s.objectName = obj.name;
        s.dstName = dstName;
        s.sourceName = pass.source.value_or("");
        s.targetName = pass.target.value_or("");
        s.objectId = obj.id;
        s.effectPassIndex = effectPassIndex;
        s.passType = (int)pass.type;
        s.blendMode = (int)pass.blending;
        s.alphaWritingMode = (int)pass.alphaWriting;
        s.sampleCount = destinationTexture ? (uint64_t)destinationTexture.sampleCount : 0;
        s.pixelFormat = destinationTexture ? (uint64_t)destinationTexture.pixelFormat : 0;
        s.explicitTarget = explicitTarget;
        s.distortionTarget = distortionTarget;
        s.fileMask = fileMask;
    }
    s.maxWidth = std::max(s.maxWidth, width);
    s.maxHeight = std::max(s.maxHeight, height);
    s.anyScissor = s.anyScissor || (scissor != nullptr);
    s.anyFbFetch = s.anyFbFetch || fbFetch;
    s.anyFallback = s.anyFallback || fallback;
    s.readsCurrent = s.readsCurrent || readsCurrent;
    s.readsDestination = s.readsDestination || readsDestination;
    s.sameFrameOverwrite = s.sameFrameOverwrite || overwrite;
    s.writesScene = s.writesScene || dstName == "_rt_FullFrameBuffer";
    s.implicitPingPong = s.implicitPingPong || !pass.target.has_value();
    s.dependencyMask |= dependencyMask;
    s.textureSlotsMask |= textureSlotsMask;
    for (size_t slot = 0; slot < textureNames.size(); ++slot) {
        if ((textureSlotsMask & (1u << slot)) == 0) continue;
        if (s.textureNames[slot].empty()) {
            s.textureNames[slot] = textureNames[slot];
        } else if (s.textureNames[slot] != textureNames[slot]) {
            s.textureNames[slot] = "<varies>";
            s.variableTextureNames = true;
        }
    }
    s.maxConsumers = std::max(s.maxConsumers, consumers);
    s.draws++;
    s.dstPixels += dstPixels;
    s.effectivePixels += effectivePixels;
    s.cpuNs += cpuNs;
}

bool effectPassGpuProfileMatches(const SceneObject& obj, const ScenePass& pass) {
    static const std::string filter = []() {
        const char* s = ::getenv("SCENE_EFFECT_GPU_PROFILE");
        return std::string(s ? s : "");
    }();
    if (filter.empty() || filter == "0") return false;
    ensureEffectProfileReportRegistered();
    if (filter == "1" || filter == "*") return true;
    if (filter.rfind("id:", 0) == 0) {
        return std::to_string(obj.id) == filter.substr(3);
    }
    if (filter.rfind("shader:", 0) == 0) {
        return pass.shaderName == filter.substr(7);
    }
    if (filter.rfind("object:", 0) == 0) {
        return obj.name.find(filter.substr(7)) != std::string::npos;
    }
    if (filter.rfind("key:", 0) == 0) {
        const std::string key = std::to_string(obj.id) + "|" + pass.shaderName;
        return key == filter.substr(4);
    }
    return pass.shaderName.find(filter) != std::string::npos ||
           obj.name.find(filter) != std::string::npos ||
           std::to_string(obj.id) == filter;
}

static double& gpuTimestampNanosecondsPerTick() {
    static double value = 1.0;
    return value;
}

static std::once_flag& gpuTimestampCalibrationOnce() {
    static std::once_flag once;
    return once;
}

static void calibrateGpuTimestampScale(id<MTLDevice> device) {
    std::call_once(gpuTimestampCalibrationOnce(), [device]() {
        MTLTimestamp cpu0 = 0, gpu0 = 0, cpu1 = 0, gpu1 = 0;
        const uint64_t mach0 = mach_absolute_time();
        [device sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        [device sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
        const uint64_t mach1 = mach_absolute_time();

        mach_timebase_info_data_t timebase{};
        mach_timebase_info(&timebase);
        const double machNsPerTick = timebase.denom
            ? (double)timebase.numer / (double)timebase.denom
            : 1.0;
        const uint64_t cpuDelta = cpu1 > cpu0 ? cpu1 - cpu0 : 0;
        const uint64_t gpuDelta = gpu1 > gpu0 ? gpu1 - gpu0 : 0;
        const uint64_t machDelta = mach1 > mach0 ? mach1 - mach0 : 0;

        double cpuNs = (double)machDelta * machNsPerTick;
        if (cpuDelta > 0 && machDelta > 0) {
            const double cpuPerMach = (double)cpuDelta / (double)machDelta;
            if (cpuPerMach > 0.5 && cpuPerMach < 2.0) {
                cpuNs = (double)cpuDelta * machNsPerTick;
            } else if (cpuPerMach > machNsPerTick * 0.5 &&
                       cpuPerMach < machNsPerTick * 2.0) {
                cpuNs = (double)cpuDelta;
            }
        }
        if (gpuDelta > 0 && cpuNs > 0.0) {
            gpuTimestampNanosecondsPerTick() = cpuNs / (double)gpuDelta;
        }
        sLog.out("[EffectGpuProfile] timestampScale=",
                 gpuTimestampNanosecondsPerTick(), "ns/tick");
    });
}

id<MTLCounterSampleBuffer> makeEffectPassGpuSampleBuffer(
    id<MTLDevice> device,
    const SceneObject& obj,
    const ScenePass& pass) {
    if (!device || !effectPassGpuProfileMatches(obj, pass)) return nil;
    if (![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
        recordEffectPassGpuProfileUnavailable(obj, pass, "stage_boundary_unsupported");
        return nil;
    }

    id<MTLCounterSet> timestampSet = nil;
    for (id<MTLCounterSet> set in device.counterSets) {
        if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) {
            timestampSet = set;
            break;
        }
    }
    if (!timestampSet) {
        recordEffectPassGpuProfileUnavailable(obj, pass, "timestamp_counter_missing");
        return nil;
    }

    calibrateGpuTimestampScale(device);
    MTLCounterSampleBufferDescriptor* descriptor = [MTLCounterSampleBufferDescriptor new];
    descriptor.counterSet = timestampSet;
    descriptor.storageMode = MTLStorageModeShared;
    descriptor.sampleCount = 2;
    descriptor.label = [NSString stringWithFormat:@"R8 %@ obj=%d",
                        [NSString stringWithUTF8String:pass.shaderName.c_str()], obj.id];
    NSError* error = nil;
    id<MTLCounterSampleBuffer> sampleBuffer =
        [device newCounterSampleBufferWithDescriptor:descriptor error:&error];
    if (!sampleBuffer) {
        const std::string reason = error
            ? std::string(error.localizedDescription.UTF8String ?: "counter_create_failed")
            : std::string("counter_create_failed");
        recordEffectPassGpuProfileUnavailable(obj, pass, reason);
    }
    return sampleBuffer;
}

void attachEffectPassGpuSamples(MTLRenderPassDescriptor* descriptor,
                                id<MTLCounterSampleBuffer> sampleBuffer) {
    if (!descriptor || !sampleBuffer) return;
    auto* attachment = descriptor.sampleBufferAttachments[0];
    attachment.sampleBuffer = sampleBuffer;
    attachment.startOfVertexSampleIndex = MTLCounterDontSample;
    attachment.endOfVertexSampleIndex = MTLCounterDontSample;
    attachment.startOfFragmentSampleIndex = 0;
    attachment.endOfFragmentSampleIndex = 1;
}

void scheduleEffectPassGpuProfile(id<MTLCommandBuffer> commandBuffer,
                                  id<MTLCounterSampleBuffer> sampleBuffer,
                                  const SceneObject& obj,
                                  const ScenePass& pass,
                                  const std::string& dstName) {
    if (!commandBuffer || !sampleBuffer) return;
    const int objectId = obj.id;
    const std::string objectName = obj.name;
    const std::string shaderName = pass.shaderName;
    const std::string destinationName = dstName;
    [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer>) {
        NSData* data = [sampleBuffer resolveCounterRange:NSMakeRange(0, 2)];
        uint64_t deltaNs = 0;
        bool valid = data.length >= sizeof(MTLCounterResultTimestamp) * 2;
        if (valid) {
            const auto* timestamps =
                static_cast<const MTLCounterResultTimestamp*>(data.bytes);
            const uint64_t begin = timestamps[0].timestamp;
            const uint64_t end = timestamps[1].timestamp;
            valid = begin != 0 && end != 0 &&
                    begin != MTLCounterErrorValue && end != MTLCounterErrorValue &&
                    end > begin;
            if (valid) {
                deltaNs = (uint64_t)std::llround(
                    (double)(end - begin) * gpuTimestampNanosecondsPerTick());
            }
        }

        std::lock_guard<std::mutex> lock(effectPassProfileMutex());
        auto& stats = effectPassGpuStatsMap()[
            effectPassGpuKey(objectId, shaderName, destinationName)];
        if (stats.shaderName.empty()) {
            stats.shaderName = shaderName;
            stats.objectName = objectName;
            stats.dstName = destinationName;
            stats.objectId = objectId;
        }
        if (valid) {
            stats.samples++;
            stats.gpuNs += deltaNs;
        } else {
            stats.invalid++;
        }
    }];
}

void recordEffectPassGpuProfileUnavailable(const SceneObject& obj,
                                           const ScenePass& pass,
                                           const std::string& reason) {
    ensureEffectProfileReportRegistered();
    std::lock_guard<std::mutex> lock(effectPassProfileMutex());
    auto& stats = effectPassGpuStatsMap()[effectPassGpuKey(obj.id, pass.shaderName, "-")];
    if (stats.shaderName.empty()) {
        stats.shaderName = pass.shaderName;
        stats.objectName = obj.name;
        stats.objectId = obj.id;
        stats.dstName = "-";
    }
    if (stats.unavailableReason.empty()) stats.unavailableReason = reason;
}

} // namespace SceneRuntime
