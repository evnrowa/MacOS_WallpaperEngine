#import "WEEffectPipelineCache.h"
#import "WEEffectPremulRewrites.h"

#import <Foundation/Foundation.h>

#include "WallpaperEngine/Logging/Log.h"
#include "PremulAlphaMode.h"
#include "ShaderCacheHash.h"
#include "ShaderBaseClassify.h"
#include "ShaderStringUtils.h"
#include "ShaderSamplerDefaults.h"
#include "ShaderSourceRewrites.h"
#include "EffectDomainTransform.h"
#include "ShaderLightingRewrites.h"
#include "MslPostProcess.h"
#include "MetalEnvFlag.h"
#include "ShaderSourceScan.h"
#include "ShaderMotionInjection.h"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <set>
#include <sstream>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include <nlohmann/json.hpp>

// glslang
#include "glslang/Public/ShaderLang.h"
#include "glslang/Public/ResourceLimits.h"
#include "SPIRV/GlslangToSpv.h"

// spirv-cross (repo layout: headers are in root)
#include "spirv_msl.hpp"

namespace Metal {

// fnv1a64Bytes / fnv1a64U64 / hashComboMap now live in ShaderCacheHash.h (included above).

const char* shaderMathVariantName(ShaderMathVariant variant) {
    switch (variant) {
        case ShaderMathVariant::Strict: return "strict";
        case ShaderMathVariant::Fast: return "fast";
        case ShaderMathVariant::Baseline:
        default: return "baseline";
    }
}

struct ShaderMathConfig {
    ShaderMathVariant variant = ShaderMathVariant::Baseline;
    std::string filter;
    bool filterAll = false;
};

static const ShaderMathConfig& shaderMathConfig() {
    // Environment configuration is immutable for the lifetime of the process.
    // Cache it once so the normal baseline path does not perform getenv/string
    // parsing on every hot pipeline-cache lookup.
    static const ShaderMathConfig config = [] {
        ShaderMathConfig result;
        const char* raw = ::getenv("SCENE_SHADER_MATH_VARIANT");
        if (!raw || !raw[0] || std::strcmp(raw, "0") == 0 ||
            std::strcmp(raw, "baseline") == 0) {
            return result;
        }

        if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "strict") == 0) {
            result.variant = ShaderMathVariant::Strict;
        } else if (std::strcmp(raw, "2") == 0 || std::strcmp(raw, "fast") == 0) {
            result.variant = ShaderMathVariant::Fast;
        } else {
            return result;
        }

        const char* filter = ::getenv("SCENE_SHADER_MATH_FILTER");
        if (!filter || !filter[0] || std::strcmp(filter, "1") == 0 ||
            std::strcmp(filter, "*") == 0) {
            result.filterAll = true;
        } else {
            result.filter = filter;
        }
        return result;
    }();
    return config;
}

static ShaderMathVariant requestedShaderMathVariant(const std::string& shaderBase) {
    const ShaderMathConfig& config = shaderMathConfig();
    if (config.variant == ShaderMathVariant::Baseline) {
        return ShaderMathVariant::Baseline;
    }
    if (!config.filterAll && shaderBase.find(config.filter) == std::string::npos) {
        return ShaderMathVariant::Baseline;
    }
    return config.variant;
}

static void applyBlendMode(MTLRenderPipelineColorAttachmentDescriptor* ca, uint8_t blendMode) {
    if (!ca) return;

    // Match Linux OpenGL CPass::setupRenderFramebuffer blending.
    // 1 normal, 2 translucent, 3 additive; other values treated as disabled.
    //
    // When SCENE_PREMUL_ALPHA=1, source factors switch from SrcA to One
    // because shader output is already premultiplied (RGB *= A).
    const bool premul = WE::premulAlphaEnabled();
    switch (blendMode) {
        case 2: // translucent
            ca.blendingEnabled = YES;
            ca.rgbBlendOperation = MTLBlendOperationAdd;
            ca.alphaBlendOperation = MTLBlendOperationAdd;
            ca.sourceRGBBlendFactor = premul ? MTLBlendFactorOne : MTLBlendFactorSourceAlpha;
            ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
            ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            break;
        case 3: // additive
            ca.blendingEnabled = YES;
            ca.rgbBlendOperation = MTLBlendOperationAdd;
            ca.alphaBlendOperation = MTLBlendOperationAdd;
            ca.sourceRGBBlendFactor = premul ? MTLBlendFactorOne : MTLBlendFactorSourceAlpha;
            ca.destinationRGBBlendFactor = MTLBlendFactorOne;
            ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
            ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            break;
        case kWEBlendModeSrcAlphaAdditive:
            ca.blendingEnabled = YES;
            ca.rgbBlendOperation = MTLBlendOperationAdd;
            ca.alphaBlendOperation = MTLBlendOperationAdd;
            ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            ca.destinationRGBBlendFactor = MTLBlendFactorOne;
            ca.sourceAlphaBlendFactor = MTLBlendFactorSourceAlpha;
            ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
            break;
        case kWEBlendModeStraightTranslucent:
            ca.blendingEnabled = YES;
            ca.rgbBlendOperation = MTLBlendOperationAdd;
            ca.alphaBlendOperation = MTLBlendOperationAdd;
            ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
            ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            break;
        case 1: // normal (GL_ONE, GL_ZERO)
            ca.blendingEnabled = YES;
            ca.rgbBlendOperation = MTLBlendOperationAdd;
            ca.alphaBlendOperation = MTLBlendOperationAdd;
            ca.sourceRGBBlendFactor = MTLBlendFactorOne;
            ca.destinationRGBBlendFactor = MTLBlendFactorZero;
            ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
            ca.destinationAlphaBlendFactor = MTLBlendFactorZero;
            break;
        default:
            ca.blendingEnabled = NO;
            break;
    }
}
// replaceAll / replaceIdentifier are now inlines in ShaderStringUtils.h (included above) — no forward decls.
// rewriteVaryingWorkVarDecl declared in ShaderSourceRewrites.h (included above).
// moveIncludeBlockAfterUniforms now lives in ShaderSourceRewrites.h (included above).

// applyShaderWorkarounds now lives in ShaderSourceRewrites.h (included above).

// envFlag now lives in MetalEnvFlag.h (included above).

const WEUniformMember* WEUniformLayout::find(const std::string& name) const {
    if (const auto it = memberIndices.find(name); it != memberIndices.end()) {
        const uint32_t index = it->second;
        if (index < members.size()) return &members[index];
    }
    for (const auto& m : members) {
        if (m.name == name) return &m;
    }
    return nullptr;
}

// Order MUST match the BuiltinSlot enum in WEEffectPipelineCache.h.
const char* const kBuiltinSlotNames[(size_t)BuiltinSlot::Count] = {
    "g_Time",
    "g_Frametime",
    "g_Daytime",
    "g_Brightness",
    "g_UserAlpha",
    "g_Alpha",
    "g_Color",
    "g_Color4",
    "g_CompositeColor",
    "g_LightAmbientColor",
    "g_LightSkylightColor",
    "g_LPoint_Color",
    "g_LPoint_Origin",
    "g_LSpot_Color",
    "g_LSpot_Origin",
    "g_LSpot_Direction",
    "g_LTube_Color",
    "g_LTube_OriginA",
    "g_LTube_OriginB",
    "g_LDirectional_Color",
    "g_LDirectional_Direction",
    "g_LFeature_ShadowProjection",
    "g_LFeature_ShadowProjectionTransform",
    "g_Texture6Texel",
    "g_LightsPosition",
    "g_LightsColorPremultiplied",
    "g_LightsColorRadius",
    "g_ModelViewProjectionMatrix",
    "g_ModelViewProjectionMatrixInverse",
    "g_ModelMatrix",
    "g_ModelMatrixInverse",
    "g_EffectTextureProjectionMatrix",
    "g_EffectTextureProjectionMatrixInverse",
    "g_ParallaxPosition",
    "g_PointerPosition",
    "g_PointerPositionLast",
    "g_PointerState",
    "g_Scale",
    "g_Sensitivity",
    "g_Center",
    "g_Screen",
    "g_ViewProjectionMatrix",
    "g_TexelSize",
    "g_TexelSizeHalf",
    "g_Texture0Translation",
    "g_Texture0Rotation",
    "g_AudioSpectrum16Left",
    "g_AudioSpectrum16Right",
    "g_AudioSpectrum32Left",
    "g_AudioSpectrum32Right",
    "g_AudioSpectrum64Left",
    "g_AudioSpectrum64Right",
    "g_Texture0Resolution",
    "g_Texture1Resolution",
    "g_Texture2Resolution",
    "g_Texture3Resolution",
    "g_Texture4Resolution",
    "g_Texture5Resolution",
    "g_Texture6Resolution",
    "g_Texture7Resolution",
    "g_Texture8Resolution",
    "g_Texture9Resolution",
    "g_Texture10Resolution",
    "g_Texture11Resolution",
    "g_Texture12Resolution",
    "g_Texture13Resolution",
    "g_Texture14Resolution",
    "g_Texture15Resolution",
    "g_Overbright",
    "g_CutoutStart",
    "g_CutoutEnd",
    "g_CutoutOpacity",
    "g_OrientationUp",
    "g_OrientationRight",
    "g_OrientationForward",
    "g_ViewUp",
    "g_ViewRight",
    "g_EyePosition",
    "g_FogDistanceColor",
    "g_FogDistanceParams",
    "g_LightSunColor",
    "g_LightSunDir",
    "g_RefractAmount",
    "g_RenderVar0",
    "g_RenderVar1",
    "g_MotionDeltaTime",
};

void populateBuiltinIndices(WEUniformLayout& layout) {
    for (size_t i = 0; i < (size_t)BuiltinSlot::Count; ++i) {
        const auto it = layout.memberIndices.find(kBuiltinSlotNames[i]);
        layout.builtinIndices[i] =
            (it != layout.memberIndices.end() && it->second < layout.members.size())
                ? (int32_t)it->second
                : -1;
    }
}

static BuiltinSlot builtinSlotForName(const std::string& name) {
    for (size_t i = 0; i < (size_t)BuiltinSlot::Count; ++i) {
        if (name == kBuiltinSlotNames[i]) return (BuiltinSlot)i;
    }
    return BuiltinSlot::Count;
}

static int8_t textureResolutionSlotForBuiltin(BuiltinSlot slot) {
    const int first = (int)BuiltinSlot::g_TextureResolution_0;
    const int value = (int)slot;
    if (value < first || value >= first + 16) return -1;
    return (int8_t)(value - first);
}

static bool hasPrefixAndDigits(const std::string& value, const char* prefix) {
    const size_t prefixLen = std::strlen(prefix);
    if (value.size() <= prefixLen || value.compare(0, prefixLen, prefix) != 0) return false;
    for (size_t i = prefixLen; i < value.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(value[i]))) return false;
    }
    return true;
}

static WEPlainUniform::Role classifyPlainUniformRole(const std::string& name) {
    if (name == "g_Bones") return WEPlainUniform::Role::Bones;
    if (name == "g_PreviousBones") return WEPlainUniform::Role::PreviousBones;
    if (name == "g_BonesAlpha") return WEPlainUniform::Role::BonesAlpha;
    if (name == "g_Strength") return WEPlainUniform::Role::Strength;
    if (name == "g_Amp") return WEPlainUniform::Role::Amp;
    if (name == "g_FlowAmp") return WEPlainUniform::Role::FlowAmp;
    if (hasPrefixAndDigits(name, "g_SpinCenter") ||
        hasPrefixAndDigits(name, "g_Point")) {
        return WEPlainUniform::Role::AutoSwayPosition;
    }
    if (hasPrefixAndDigits(name, "g_Size")) return WEPlainUniform::Role::AutoSwaySize;
    return WEPlainUniform::Role::None;
}

void WEEffectPipelineCache::clearCaches() {
    const size_t pipelines = m_cache.size();
    const size_t sources = m_shaderSourceCache.size();
    const size_t fbfetch = m_fbFetchEligibility.size();
    const size_t hot = m_hotPipelineLookups.size();
    m_cache.clear();
    m_shaderSourceCache.clear();
    m_fbFetchEligibility.clear();
    m_hotPipelineLookups.clear();
    m_nextHotPipelineLookup = 0;
    if (pipelines + sources + fbfetch + hot > 0) {
        sLog.out("[WE] clearCaches: dropped ", pipelines, " pipelines, ",
                 sources, " shader sources, ", fbfetch, " fbfetch entries, ",
                 hot, " hot lookups");
    }
}

void WEEffectPipelineCache::setGodraysSamplePairingEnabled(bool enabled) {
    if (m_godraysSamplePairingEnabled == enabled) return;
    m_godraysSamplePairingEnabled = enabled;
    clearCaches();
}

void WEEffectPipelineCache::setShaderMotionInjectionEnabled(bool enabled) {
    if (m_shaderMotionInjectionEnabled == enabled) return;
    m_shaderMotionInjectionEnabled = enabled;
    clearCaches();
}

WEEffectPipelineCache::WEEffectPipelineCache(id<MTLDevice> device) : m_device(device) {
    static bool s_inited = false;
    if (!s_inited) {
        glslang::InitializeProcess();
        s_inited = true;
    }
    setupBinaryArchive();
}

WEEffectPipelineCache::~WEEffectPipelineCache() {
    serializeBinaryArchive();
    m_binaryArchive = nil;
}

void WEEffectPipelineCache::setupBinaryArchive() {
    // Opt-in.  macOS already has an OS-level Metal shader compilation
    // cache that handles the common case (repeat launches of the same
    // shader on the same device), so a per-app MTLBinaryArchive provides
    // marginal benefit on a steady-state developer machine and adds
    // ~150 ms of overhead per launch (load + addRenderPipelineFunctions
    // calls + serialize-at-exit).  Set SCENE_PSO_ARCHIVE=1 to enable —
    // useful when distributing to fresh devices or after OS cache purges.
    const char* enable = ::getenv("SCENE_PSO_ARCHIVE");
    if (!enable || enable[0] != '1') {
        return;
    }
    if (!m_device) return;

    // Cache directory: ~/Library/Caches/scene_macos/pso/
    NSArray<NSString*>* caches = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
    if (caches.count == 0) return;
    NSString* dir = [caches[0] stringByAppendingPathComponent:@"scene_macos/pso"];
    NSFileManager* fm = [NSFileManager defaultManager];
    NSError* mkErr = nil;
    if (![fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:&mkErr]) {
        sLog.out("[WE] PSO archive: mkdir failed dir=", [dir UTF8String]);
        return;
    }

    // Cache key: device registryID + OS version + build epoch.  Any of
    // these changing invalidates the archive by virtue of a different
    // filename.  __DATE__/__TIME__ refresh on every rebuild of this TU,
    // which protects against shader header changes affecting MSL output.
    NSOperatingSystemVersion ov = [[NSProcessInfo processInfo] operatingSystemVersion];
    uint64_t registryID = m_device.registryID;
    NSString* tag = [NSString stringWithFormat:@"%llx-%ld.%ld.%ld-%s-%s",
                     (unsigned long long)registryID,
                     (long)ov.majorVersion, (long)ov.minorVersion, (long)ov.patchVersion,
                     __DATE__, __TIME__];
    // __DATE__/__TIME__ contain spaces and colons; strip for filesystem safety.
    NSCharacterSet* unsafe = [NSCharacterSet characterSetWithCharactersInString:@" :/"];
    tag = [[tag componentsSeparatedByCharactersInSet:unsafe] componentsJoinedByString:@"_"];
    NSString* archivePath = [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"wepso-%@.archive", tag]];
    m_archivePath = [archivePath UTF8String];

    MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
    if ([fm fileExistsAtPath:archivePath]) {
        desc.url = [NSURL fileURLWithPath:archivePath];
    }
    NSError* archErr = nil;
    m_binaryArchive = [m_device newBinaryArchiveWithDescriptor:desc error:&archErr];
    if (!m_binaryArchive && desc.url) {
        // Archive load failed (corrupt / version skew): try empty.
        desc.url = nil;
        archErr = nil;
        m_binaryArchive = [m_device newBinaryArchiveWithDescriptor:desc error:&archErr];
    }
    if (m_binaryArchive) {
        m_archiveEnabled = true;
        fprintf(stderr, "[WE] PSO archive: %s path=%s\n",
                [fm fileExistsAtPath:archivePath] ? "loaded" : "created fresh",
                [archivePath UTF8String]);
    } else {
        fprintf(stderr, "[WE] PSO archive: newBinaryArchiveWithDescriptor failed err=%s\n",
                archErr ? [[archErr localizedDescription] UTF8String] : "(nil)");
    }
}

void WEEffectPipelineCache::flushBinaryArchive() {
    serializeBinaryArchive();
}

void WEEffectPipelineCache::serializeBinaryArchive() {
    if (!m_archiveEnabled || !m_binaryArchive || !m_archiveDirty || m_archivePath.empty()) return;
    NSString* path = [NSString stringWithUTF8String:m_archivePath.c_str()];
    NSURL* url = [NSURL fileURLWithPath:path];
    NSError* err = nil;
    if (![m_binaryArchive serializeToURL:url error:&err]) {
        fprintf(stderr, "[WE] PSO archive: serialize failed err=%s\n",
                err ? [[err localizedDescription] UTF8String] : "(nil)");
        return;
    }
    fprintf(stderr, "[WE] PSO archive: serialized %zu pipelines to %s\n",
            m_cache.size(), m_archivePath.c_str());
    m_archiveDirty = false;
}

std::string WEEffectPipelineCache::makeDefinesKey(const std::map<std::string, int>& combos) {
    std::string out;
    out.reserve(combos.size() * 16);
    char buf[16];
    for (const auto& [k, v] : combos) {
        out += k;
        out += '=';
        const auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), v);
        if (ec == std::errc()) out.append(buf, (size_t)(end - buf));
        out += ';';
    }
    return out;
}

// Expand #include "file" using AssetLocator.includeShader(file).
std::string WEEffectPipelineCache::expandIncludes(std::string src, WallpaperEngine::Assets::AssetLocator& assets) {
    // Iterative expansion (handles nested includes).
    for (int iter = 0; iter < 16; ++iter) {
        size_t pos = src.find("#include");
        if (pos == std::string::npos) break;

        // Find line bounds.
        size_t lineStart = src.rfind('\n', pos);
        if (lineStart == std::string::npos) lineStart = 0; else lineStart += 1;
        size_t lineEnd = src.find('\n', pos);
        if (lineEnd == std::string::npos) lineEnd = src.size();

        size_t q1 = src.find('"', pos);
        size_t q2 = (q1 == std::string::npos) ? std::string::npos : src.find('"', q1 + 1);
        if (q1 == std::string::npos || q2 == std::string::npos) {
            // Malformed include; comment it out.
            src.replace(lineStart, std::min(lineEnd - lineStart, (size_t)2), "//");
            continue;
        }

        std::string filename = src.substr(q1 + 1, q2 - (q1 + 1));
        std::string includeText;
        try {
            includeText = assets.includeShader(filename);
        } catch (...) {
            includeText = std::string("// include not found: ") + filename + "\n";
        }

        std::string replacement;
        replacement += "// begin include: " + filename + "\n";
        replacement += includeText;
        replacement += "\n// end include: " + filename + "\n";

        src.replace(lineStart, lineEnd - lineStart, replacement);
    }

    // If still includes, just comment them.
    size_t pos = 0;
    while ((pos = src.find("#include", pos)) != std::string::npos) {
        src.replace(pos, 8, "//include");
        pos += 2;
    }

    return src;
}

// glslSourceContainsIdentifierToken / glslSourceContainsAnyIdentifierToken now live in
// ShaderSourceScan.h (included above).

// Add layout(binding=N) for g_TextureN sampler2D declarations.
void WEEffectPipelineCache::applySamplerBindings(std::string& src) {
    // Exported WE shaders frequently use g_Texture0..g_Texture8 (and sometimes higher).
    // Keep this in sync with the renderer's bound texture slot count.
    for (int i = 0; i <= 15; ++i) {
        const std::string idx = std::to_string(i);
        const std::string needles[] = {
            "uniform sampler2D g_Texture" + idx,
            "uniform sampler2DComparison g_Texture" + idx,
        };

        for (const auto& needle : needles) {
            size_t pos = 0;
            while ((pos = src.find(needle, pos)) != std::string::npos) {
                // Ensure we don't double-apply if layout already present.
                size_t lineStart = src.rfind('\n', pos);
                if (lineStart == std::string::npos) lineStart = 0; else lineStart += 1;
                const std::string prefix = src.substr(lineStart, std::min<size_t>(pos - lineStart, 64));
                if (prefix.find("layout(") != std::string::npos) {
                    pos += needle.size();
                    continue;
                }
                const std::string layout = "layout(binding=" + idx + ") ";
                src.insert(pos, layout);
                pos += layout.size() + needle.size();
            }
        }
    }
}

static std::vector<std::string> parseMaskSamplerNames(const std::string& src) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        size_t end = src.find('\n', start);
        if (end == std::string::npos) end = src.size();
        const std::string line = src.substr(start, end - start);

        const auto uPos = line.find("uniform sampler2D ");
        const auto cPos = line.find("//");
        if (uPos != std::string::npos && cPos != std::string::npos) {
            const auto semi = line.find(';', uPos);
            if (semi != std::string::npos && semi < cPos) {
                const auto nameStart = uPos + strlen("uniform sampler2D ");
                std::string uname = line.substr(nameStart, semi - nameStart);
                std::string jsonText = line.substr(cPos + 2);
                try {
                    auto j = nlohmann::json::parse(jsonText);
                    if (j.is_object() &&
                        j.contains("combo") &&
                        j["combo"].is_string() &&
                        j["combo"].get<std::string>() == "MASK") {
                        out.push_back(std::move(uname));
                    }
                } catch (...) {
                }
            }
        }

        if (end >= src.size()) break;
        start = end + 1;
    }
    return out;
}

// Patch mask sampling Y-flip when SCENE_MASK_FLIP_Y is on.
void WEEffectPipelineCache::applyMaskFlipYPatch(std::string& src) {
    const char* flip = ::getenv("SCENE_MASK_FLIP_Y");
    if (!flip || (flip[0] == '0' && flip[1] == '\0')) return;

    const auto maskSamplers = parseMaskSamplerNames(src);
    for (const auto& samplerName : maskSamplers) {
        const std::string sample2D = "texSample2D(" + samplerName + ", ";
        const std::string sample2DMask = "WE_texSample2DMask(" + samplerName + ", ";
        replaceAll(src, sample2D, sample2DMask);

        const std::string sample2DLod = "texSample2DLod(" + samplerName + ", ";
        const std::string sample2DLodMask = "WE_texSample2DLodMask(" + samplerName + ", ";
        replaceAll(src, sample2DLod, sample2DLodMask);
    }
}

// shaderHeader (the fixed GLSL preamble: HLSL→GLSL macros + WE_PREMUL/WE_FOLD_ALPHA/WE_MIX_OVER +
// combo defines) now lives in ShaderSourceRewrites.h (included above).

// replaceFirst now lives in ShaderStringUtils.h (included above).

// endsWith + the shader-base classification predicates (isAutoSwayShaderBase, isEffectShaderBase,
// …) and comboValueOr now live in ShaderBaseClassify.h (included above).

// The shader motion-injection family (shaderMotionInjectionSupported … injectShaderMotionOutput)
// now lives in ShaderMotionInjection.{h,cpp} (header included above; entry points
// injectShaderMotionOutput + shaderMotionOutputPrefersReactiveMask).

// isIdentChar / containsIdentifier / replaceIdentifier now live in ShaderStringUtils.h (included above).

// rewriteVaryingWorkVarDecl now lives in ShaderSourceRewrites.h (included above).

// Premul-ify the `v_Color = ...;` assignment in particle vertex shaders.
// Particle frag shaders do `color = v_Color * tex` where tex is premul
// (post-resolve) and v_Color is the CPU-computed per-particle color+fade.
// With straight-alpha blend factors the result fades naturally via the
// SrcA factor.  In premul (One/1-SrcA or One/One) the src RGB contributes
// regardless of alpha, so particles render at full brightness with no
// fade — e.g. stars popping in/out, smoke trails as stacked opaque
// circles.  Fix: after `v_Color = <expr>;`, inject
//   #if WE_PREMUL
//     v_Color.rgb *= v_Color.a;
//   #endif
// so the subsequent `color = v_Color * tex_premul` is itself premul.
static void rewriteVColorPremulify(std::string& src) {
    const std::string lhs = "v_Color";
    std::string out;
    out.reserve(src.size() + 64);
    size_t pos = 0;
    auto isIdent = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '_';
    };
    while (pos < src.size()) {
        size_t hit = src.find(lhs, pos);
        if (hit == std::string::npos) { out.append(src, pos, std::string::npos); break; }
        // Must be a bare identifier boundary on both sides.
        if (hit > 0 && isIdent(src[hit - 1])) {
            out.append(src, pos, hit - pos + lhs.size());
            pos = hit + lhs.size();
            continue;
        }
        size_t afterName = hit + lhs.size();
        if (afterName >= src.size() || isIdent(src[afterName])) {
            out.append(src, pos, hit - pos + lhs.size());
            pos = hit + lhs.size();
            continue;
        }
        // Expect optional whitespace then '=' (not '==' or '+=' etc).
        size_t p = afterName;
        while (p < src.size() && (src[p] == ' ' || src[p] == '\t')) p++;
        if (p >= src.size() || src[p] != '=') {
            out.append(src, pos, hit - pos + lhs.size());
            pos = hit + lhs.size();
            continue;
        }
        if (p + 1 < src.size() && src[p + 1] == '=') {
            out.append(src, pos, hit - pos + lhs.size());
            pos = hit + lhs.size();
            continue;
        }
        // Make sure the preceding non-ws char isn't part of a larger expression
        // (e.g. `foo.v_Color = …` — not expected for a varying but be safe).
        if (hit > 0) {
            size_t ppos = hit - 1;
            while (ppos > 0 && (src[ppos] == ' ' || src[ppos] == '\t')) ppos--;
            if (src[ppos] == '.') {
                out.append(src, pos, hit - pos + lhs.size());
                pos = hit + lhs.size();
                continue;
            }
        }
        // Find terminating `;`.
        size_t semi = src.find(';', p);
        if (semi == std::string::npos) {
            out.append(src, pos, hit - pos + lhs.size());
            pos = hit + lhs.size();
            continue;
        }
        out.append(src, pos, semi - pos + 1);
        out += "\n#if WE_PREMUL\n\tv_Color.rgb *= v_Color.a;\n#endif";
        pos = semi + 1;
    }
    src.swap(out);
}

// COPYBG shaders (godrays_combine, lightshafts/combine, etc.) output the
// fully-composited "what this pixel should look like" in gl_FragColor.rgb
// and the coverage in gl_FragColor.a.  In straight-alpha blending (SrcA,
// 1-SrcA) the coverage naturally attenuates rgb at fragments outside the
// content region (α=0) so the destination scene is preserved.  In premul
// mode (One, 1-SrcA) rgb contributes regardless of α, which doubles the
// background on uncovered pixels.  Fix: multiply rgb by alpha at the
// shader's final write, converting straight-like output into premul form.
//
// Detection is conservative: we only apply this to shaders that mention
// BOTH COPYBG and g_Texture2 (the FullFrameBuffer uniform).  We inject
// `#if WE_PREMUL\n  out_FragColor.rgb *= out_FragColor.a;\n#endif\n` just
// before the closing brace of main().  Note: gl_FragColor has already
// been macroed to out_FragColor in the preamble by this point, but this
// function runs AFTER that replacement so we look for out_FragColor.
// Inject `out_FragColor.rgb *= out_FragColor.a;` (under WE_PREMUL) just before
// the closing brace of main(), converting a straight-alpha final write into
// premul form. Shared by the COPYBG rewrite and the coverage-alpha audio-bars
// rewrite below.
// injectFragEndPremul / rewriteCopyBgPremulOutput now live in WEEffectPremulRewrites.{h,cpp}
// (header already included at the top of this file).

// rewriteProceduralNoisePerspectiveY now lives in ShaderSourceRewrites.h (included above).

// Particle fragment shaders (genericparticle.frag, genericropeparticle.frag
// and any workshop variant with the same `color = v_Color * tex` pattern)
// need their final `out_FragColor` premultiplied under WE_PREMUL.
//
// Rationale:
//   * For R8/RG88 particle textures (fog, fire, debris), the shader uses
//     ConvertTexture0Format() which returns vec4(1,1,1, sample.r) — rgb
//     is synthetically 1 and the actual sprite mask lives only in .a.
//     Under premul blend (One, 1-SrcA or One, One) the rgb factor
//     dominates and the mask gets discarded, so quads render as solid
//     rectangles instead of soft blobs.
//   * For ARGB particle sprites (halo), load-time premul is skipped
//     (see isDataTextureName particle/ prefix) so the shader sees
//     straight-alpha texels; again needs end-of-frag premul to align
//     with the premul blend factors.
//
// Detection is conservative: we only inject when the shader declares
// `varying vec4 v_Color` AND `out_FragColor = color;` appears as the
// final write (post gl_FragColor→out_FragColor rename).
// rewriteParticleFragPremulOutput now lives in WEEffectPremulRewrites.{h,cpp}
// (header already included at the top of this file).

// injectForcedPremulOutput now lives in WEEffectPremulRewrites.{h,cpp}
// (header already included at the top of this file).

// Rewrite `X.rgb *= X.a;` (straight -> premul conversion inside the shader)
// into a premul-aware no-op.  In straight-alpha mode the line is a legitimate
// "premultiply me for additive compositing" idiom.  In premul mode X is often
// already premul'd, so re-multiplying by alpha squares the contribution and
// dims/darkens the result.  We emit a `#if !WE_PREMUL ... #endif` guard
// around the statement.
//
// Important exception: `X.rgb *= X.a; X.a = 1.0;` is not always output
// premultiply.  Some effects use alpha as a temporary threshold/gate and then
// intentionally discard it.  Callers decide whether that exception applies for
// the current shader; godrays_downsample2 must still be guarded in premul mode,
// while shine_downsample2 keeps the authored multiply so scene-RGB pixels with
// alpha zero do not generate text/background shine rays.
//
// Requires X to be a bare identifier and the full statement to be
// `X.rgb *= X.a;` on a single logical line.
// rewritePremultiplyIdioms now lives in WEEffectPremulRewrites.{h,cpp} (header included at top).

// Rewrite `mix(BG.rgb, FG.rgb, FG.a)` into `WE_MIX_OVER(BG.rgb, FG)` so the
// straight-alpha "composite over background" pattern in WE's COPYBG effects
// (e.g. godrays_combine, lightshafts) works correctly in premul mode where
// the foreground RGB is already multiplied by its own alpha.
//
// The match is strict: BG and FG must be bare identifiers, the third
// argument must be exactly `FG.a` (same identifier as the second arg).
// This avoids rewriting unrelated mix() calls where the third arg happens
// to reference the same name but with different semantics.
// rewriteMixOverPatterns now lives in WEEffectPremulRewrites.{h,cpp} (header included at top).

// Comment out WE-specific directives that glslang doesn't understand (e.g. #require).
// commentOutUnsupportedDirectives now lives in ShaderSourceRewrites.h (included above).

// Some WE workshop shaders write to fragment shader varyings (e.g.
// `v_TexCoord.y = 1.0 - v_TexCoord.y;` in workshop/3082978660 Simple_Audio_Bars).
// This is legal HLSL (varyings are copies) but illegal GLSL (varyings are
// read-only inputs).  Rewrite affected varying references INSIDE main()
// to a mutable local copy.  The global declaration stays unchanged so
// VS↔FS location matching still works (the varying is renamed only
// inside the main() body, not at the interface).
//
// Example:
//   varying vec2 v_TexCoord;            // unchanged
//   void main() {
//       vec2 _we_mut_v_TexCoord = v_TexCoord;   // injected
//       _we_mut_v_TexCoord.y = 1.0 - _we_mut_v_TexCoord.y;   // rewritten
//       ...
//   }
// shadowMutatedVaryingsInFS now lives in ShaderSourceRewrites.h (included above).

// Some WE workshop shaders (e.g. workshop/3082978660/effects/Simple_Audio_Bars)
// contain orphan `#endif` directives — more `#endif` than `#if`/`#ifdef`/
// `#ifndef`.  The original Wallpaper Engine uses HLSL's fxc preprocessor
// which tolerates this, but glslang enforces strict balance and fails
// with "mismatched statements" on line 0.
//
// This helper scans the preprocessor directives and comments out orphan
// `#endif`s (but keeps matched ones).  Inside nested block comments and
// string literals, directives are ignored.  Works at the line level —
// good enough for the preprocessed WE output.
// balancePreprocessorEndifs now lives in ShaderSourceRewrites.h (included above).

// Some exported shaders keep legacy/unused varyings in fragment shaders.
// glslang may allow these, but Metal requires fragment inputs to be provided by the vertex stage.
// Strip fragment varying declarations that are not referenced anywhere in the fragment source.
// stripUnusedFragmentVaryings now lives in ShaderSourceRewrites.h (included above).

static void dumpTextIfEnabled(const std::string& tag, const std::string& text) {
    if (!envFlag("SCENE_WE_DUMP_SHADERS", false)) return;
    const char* dir = ::getenv("SCENE_WE_DUMP_DIR");
    NSString* outDir = dir ? [NSString stringWithUTF8String:dir] : @"/tmp/scene_we_shaders";
    [[NSFileManager defaultManager] createDirectoryAtPath:outDir withIntermediateDirectories:YES attributes:nil error:nil];

    const std::string safeTag = [&]() {
        std::string s = tag;
        for (auto& c : s) {
            if (c == '/' || c == '\\' || c == ':' || c == ' ') c = '_';
        }
        return s;
    }();

    std::string fileTag = safeTag;
    if (fileTag.size() > 180) {
        char hashBuf[17];
        std::snprintf(hashBuf, sizeof(hashBuf), "%016llx", (unsigned long long)fnv1a64Bytes(safeTag));
        fileTag = fileTag.substr(0, 160) + "_" + hashBuf;
    }

    NSString* file = [outDir stringByAppendingPathComponent:[NSString stringWithFormat:@"%s.txt", fileTag.c_str()]];
    NSString* content = [NSString stringWithUTF8String:text.c_str()];
    [content writeToFile:file atomically:YES encoding:NSUTF8StringEncoding error:nil];
}

// isMslIdentifierChar now lives in ShaderStringUtils.h (included above).
// findMatchingParen / splitMslArguments / parseMslEntryBufferBindings /
// fixMslPlainUniformArrayAddressSpaces (MSL-text post-processing) now live in MslPostProcess.h
// (included above).

// VaryingDecl + slotsPerElementForType / collectVaryingDecls / buildStableVaryingLocationMap (the
// GLSL varying-location assignment helpers) now live in ShaderSourceRewrites.h (included above).
// (The old collectVaryingDeclNames was dead — its only user, stripUnusedFragmentVaryings, was
// rewritten when it moved to the header — so it was dropped here, not moved.)

// injectVaryingLocations now lives in ShaderSourceRewrites.h (included above).

// replaceAll now lives in ShaderStringUtils.h (included above).

// Inject compose-layer parent effects (additive tint + screen-space opacity
// mask) into the genericparticle shader source.  Done here via string injection
// rather than by editing assets/shaders/genericparticle.{vert,frag} because the
// assets/ tree is not version-controlled (would be lost on re-extraction).
// Only called when the COMPOSE_FX combo is set, i.e. for a particle whose parent
// composelayer carries tint/opacity effects (m3 matrix under composite 1322).
// The matching uniform values are written per-draw in SceneRendererParticles.mm.
// injectComposeParticleFx now lives in ShaderSourceRewrites.h (included above).

// struct ParticleAttrEntry + applyAttributeLocationsFromTable + applyParticleAttributeLocations
// now live in ShaderSourceRewrites.h (included above).

// genericropeparticle.vert (No-GS, THICKFORMAT=1) declares 7 attributes.
// Use a dedicated location table to match the ParticleRopeVertex layout
// produced on the CPU — order matches the struct field order so each
// attribute picks up the correct offset in the vertex descriptor below.
static void applyRopeParticleAttributeLocations(std::string& src) {
    static const ParticleAttrEntry kAttrs[] = {
        {"a_PositionVec4", 0},
        {"a_TexCoordVec4", 1},
        {"a_TexCoordVec4C1", 2},
        {"a_TexCoordVec4C2", 3},
        {"a_TexCoordVec4C3", 4},
        {"a_TexCoordC4", 5},
        {"a_Color", 6},
    };
    applyAttributeLocationsFromTable(src, kAttrs, sizeof(kAttrs) / sizeof(kAttrs[0]));
}

std::string WEEffectPipelineCache::preprocessGLSL(const std::string& shaderBase,
                                                 const std::string& src,
                                                 bool isVertex,
                                                 const std::map<std::string, int>& combos,
                                                 WallpaperEngine::Assets::AssetLocator& assets,
                                                 bool godraysSamplePairingEnabled) {
    std::string out = src;

    // Expand includes first (the included files may reference macros in header, but those are function-like and ok).
    out = expandIncludes(out, assets);

    // Comment out unsupported directives present in exported shaders.
    injectLightingV1Requirement(out, isVertex);
    commentOutUnsupportedDirectives(out);

    // Compose-layer parent effects for particles (m3 matrix under composite
    // 1322).  Injected here when the COMPOSE_FX combo is active so the change
    // lives in version-controlled source, not the gitignored assets/shaders.
    if (combos.count("COMPOSE_FX")) {
        injectComposeParticleFx(out, isVertex);
    }

    // Inject BLENDMODE == 0 (Normal) branch into common_blending.h's
    // ApplyBlending() — WE editor's "imageblending" combo type lists
    // option 0 as "Normal" / passthrough mix, but upstream
    // common_blending.h only writes #if branches for BLENDMODE = 1..36,
    // so BLENDMODE = 0 (e.g. long_island 光晕's pulse pass) compiled to
    // a function with no return — undefined output → pulse animation
    // silently disappeared.
    //
    // The Normal blend formula is `mix(A, B, opacity)` without clamping.
    // WE-authored effects use opacity values > 1 as an intensity multiplier
    // (lucy's Earth blend uses multiply=2.03), with render-target storage and
    // later passes handling the final clamp.
    //
    // CRLF-aware: WE-shipped common_blending.h uses Windows line
    // endings, so we anchor on the function-signature substring and
    // skip optional \r between '{' and '\n' before inserting.
    {
        static const std::string kSig =
            "vec3 ApplyBlending(const int blendMode, in vec3 A, in vec3 B, in float opacity)";
        static const std::string kInjectMarker =
            "#if BLENDMODE == 0\n\treturn mix(A, B, opacity);\n#endif\n";
        const auto sigPos = out.find(kSig);
        if (sigPos != std::string::npos && out.find(kInjectMarker) == std::string::npos) {
            const auto bracePos = out.find('{', sigPos + kSig.size());
            if (bracePos != std::string::npos) {
                size_t insertPos = bracePos + 1;
                if (insertPos < out.size() && out[insertPos] == '\r') ++insertPos;
                if (insertPos < out.size() && out[insertPos] == '\n') ++insertPos;
                out.insert(insertPos, kInjectMarker);
            }
        }
    }

    auto shaderBaseEndsWith = [](const std::string& value, const std::string& suffix) {
        return value.size() >= suffix.size() &&
               value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    const bool isShineDownsample =
        !isVertex &&
        (shaderBase == "effects/shine_downsample2" ||
         shaderBaseEndsWith(shaderBase, "/effects/shine_downsample2"));

    // Rewrite alpha-only folds to premul-aware macro.  Safe no-op in
    // straight-alpha mode.  Handles per-scene effect shaders (opacity,
    // pulse, colorkey, …) without requiring scene-package edits.
    //
    // shine_downsample2 is an internal straight-effect island: its final
    // `gl_FragColor.a *= noiseSample` intentionally gates only alpha. Folding
    // RGB too makes the ray source several times darker than D3D WE.
    if (envFlag("SCENE_PREMUL_REWRITE_ALPHA_FOLDS", true)) {
        if (!isShineDownsample) {
            applyPremulAlphaFoldRewrites(out);
        }
    }

    // Rewrite "composite-over-bg" mix() patterns used by COPYBG effects
    // (godrays_combine, lightshafts combine).  Without this, the
    // `mix(bg.rgb, fg.rgb, fg.a)` reconstructs the composite assuming fg
    // is straight-alpha, but in premul mode fg.rgb is already premul'd so
    // the alpha gets double-applied, producing a bright additive-looking
    // artifact above background.
    if (envFlag("SCENE_PREMUL_REWRITE_MIX_OVER", true)) {
        rewriteMixOverPatterns(out);
    }

    // Rewrite straight-alpha "pre-multiply me" idioms (e.g. godrays_downsample2
    // does `sample.rgb *= sample.a`) to skip in premul mode where the input
    // is already premultiplied.
    if (envFlag("SCENE_PREMUL_REWRITE_IDIOMS", true)) {
        const bool preserveDiscardedAlphaMultiply = isShineDownsample;
        rewritePremultiplyIdioms(out, preserveDiscardedAlphaMultiply);
    }

    if (envFlag("SCENE_PREMUL_REWRITE_UTILITY_OUTPUTS", true)) {
        applyPremulUtilityOutputRewrites(out, isVertex);
    }

    // For COPYBG shader variants (godrays_combine, lightshafts combine),
    // convert the straight-alpha-style final output (rgb, alpha) into premul
    // (rgb*alpha, alpha) so the premul blend factors (One, 1-SrcA) produce
    // identical composites to the straight-alpha SrcA-based original.  Gate on
    // the actual combo value, not just source text: shaders such as
    // shine_combine contain a dormant `#if COPYBG` branch, and premultiplying
    // their COPYBG=0 variants double-darkens text glow after local-RT copyback.
    if (envFlag("SCENE_PREMUL_REWRITE_COPYBG_OUTPUT", true)) {
        rewriteCopyBgPremulOutput(out, comboValueOr(combos, "COPYBG", 0) != 0);
    }

    // Coverage-alpha audio-bars shaders (Simple_Audio_Bars and its Enhanced
    // workshop variant) write straight-alpha output: rgb = bar color, alpha =
    // bar coverage (TRANSPARENCY=REPLACE). Under premul blending (One, 1-SrcA)
    // the straight rgb contributes on uncovered pixels too, turning the whole
    // quad into a solid block (486's 纯色 clock-side bars widget). Inject the
    // same frag-end premul conversion as COPYBG.
    if (envFlag("SCENE_PREMUL_REWRITE_AUDIO_BARS_OUTPUT", true) &&
        shaderBase.find("Simple_Audio_Bars") != std::string::npos &&
        out.find("u_BarColor") != std::string::npos) {
        injectFragEndPremul(out);
    }

    // Particle frag shaders need their output premultiplied at the epilog
    // (`out_FragColor.rgb *= out_FragColor.a`) when WE_PREMUL is active.
    // This correctly propagates the shader-internal alpha mask
    // (from ConvertTexture0Format on R8/RG88 formats) AND fades
    // (from v_Color.a via `color = v_Color * tex`) into the premul
    // output space.  Detect particle frag shaders by both
    // `varying vec4 v_Color` and `gl_FragColor = color` (post-macro
    // `out_FragColor = color`).
    //
    // VERTEX shaders previously had a `v_Color.rgb *= v_Color.a` injection.
    // That interferes with the frag-end premul (double-premul), so it's
    // been removed in favor of the frag-end approach.
    if (!isVertex) {
        if (envFlag("SCENE_PREMUL_REWRITE_PARTICLE_OUTPUT", true) &&
            comboValueOr(combos, "WE_PARTICLE_STRAIGHT_OUTPUT", 0) == 0) {
            rewriteParticleFragPremulOutput(out);
        }
        if (comboValueOr(combos, "WE_FORCE_PREMUL_OUTPUT", 0) != 0) {
            injectForcedPremulOutput(out);
        }
    }

    // Fix operator-precedence bug in genericropeparticle.vert:
    //   `position += right * uvs.x * 2.0 - 1.0;`
    // GLSL evaluates `*` before `-`, giving `position += (right*uvs.x*2.0) - 1.0`
    // which subtracts 1 from each XYZ component of the offset (= constant
    // bias) AND replaces the intended ±right symmetric extrude with a
    // 0..+2*right asymmetric one (uvs.x=0 puts vertex AT centerline-1
    // instead of -right; uvs.x=1 puts vertex at +2*right-1).  Result:
    // ribbon is single-sided (offset off-axis) and individual sub-quads
    // produce the discrete "rectangle on one side of chain" pattern user
    // sees in long_island vapor.  Fix: re-parenthesize so the multiplier
    // applies to (uvs.x * 2.0 - 1.0), restoring symmetric ±right extrude.
    if (isVertex && out.find("position += right * uvs.x * 2.0 - 1.0;") != std::string::npos) {
        replaceAll(out,
                   "position += right * uvs.x * 2.0 - 1.0;",
                   "position += right * (uvs.x * 2.0 - 1.0);");
    }

    // Diagnostic: SCENE_ROPE_GS_DEBUG=1 — replace rope gl_Position with a
    // unique per-sub-quad strip layout based on trailPos.  If GPU runs all
    // sub-quads, we see N stripes covering the screen; if some are dropped
    // by rasterization or culling, the corresponding stripes are missing.
    if (isVertex && envFlag("SCENE_ROPE_GS_DEBUG", false) &&
        out.find("gl_Position = mul(vec4(position, 1.0), g_ModelViewProjectionMatrix);") != std::string::npos) {
        const std::string injected =
            "// DEBUG: replace gl_Position with strip layout based on trailPos.\n"
            "\tfloat _dbgT = in_ParticleTrailPosition / max(in_ParticleTrailLength - 1.0, 1.0);\n"
            "\tfloat _dbgY = (1.0 - 2.0 * _dbgT) - uvs.y * (2.0 / max(in_ParticleTrailLength - 1.0, 1.0));\n"
            "\tfloat _dbgX = uvs.x * 1.6 - 0.8;\n"
            "\tgl_Position = vec4(_dbgX, _dbgY, 0.0, 1.0);\n";
        replaceAll(out,
                   "gl_Position = mul(vec4(position, 1.0), g_ModelViewProjectionMatrix);",
                   injected);
    }

    // Diagnostic: SCENE_ROPE_NDC_VIZ=1 — output v_Color = NDC.xy + clip.w so we
    // can see where each sub-quad lands after MVP via fragment color.
    if (isVertex && envFlag("SCENE_ROPE_NDC_VIZ", false) &&
        out.find("v_Color = color;") != std::string::npos) {
        replaceAll(out,
                   "v_Color = color;",
                   "v_Color = vec4(gl_Position.x * 0.5 + 0.5, gl_Position.y * 0.5 + 0.5, abs(gl_Position.w) * 0.5 + 0.001, 1.0);");
    }

    // Diagnostic: SCENE_ROPE_BYPASS_MVP=1 — bypass MVP, project scene XY directly.
    // If chunks still appear, the discontinuity is in CPU-emitted geometry/position.
    // If chunks disappear (continuous ribbon), the problem is in the MVP transform.
    if (isVertex && envFlag("SCENE_ROPE_BYPASS_MVP", false) &&
        out.find("gl_Position = mul(vec4(position, 1.0), g_ModelViewProjectionMatrix);") != std::string::npos) {
        const std::string injected =
            "// DEBUG: bypass MVP, project scene XY directly to NDC.\n"
            "\tgl_Position = vec4((position.x + 1078.0) / 600.0 - 1.0, (position.y + 402.0) / 1000.0, 0.0, 1.0);\n";
        replaceAll(out,
                   "gl_Position = mul(vec4(position, 1.0), g_ModelViewProjectionMatrix);",
                   injected);
    }

    // Diagnostic: SCENE_ROPE_FORCE_ALPHA1=1 — force v_Color.a = 1 in rope vert
    // so all sub-quads are fully opaque regardless of particle alphafade.
    // Helps isolate alpha-fade vs geometry as the cause of invisible sub-quads.
    if (isVertex && envFlag("SCENE_ROPE_FORCE_ALPHA1", false) &&
        out.find("v_Color = color;") != std::string::npos) {
        replaceAll(out,
                   "v_Color = color;",
                   "v_Color = vec4(color.rgb, 1.0);");
    }

    // Some WE workshop shaders (observed in 3082978660 Simple_Audio_Bars)
    // have orphan `#endif` directives that fxc tolerates but glslang
    // rejects as "mismatched statements".  Comment out any orphans.
    balancePreprocessorEndifs(out);

    // Fragment shaders that assign to varyings (input-only in GLSL) are
    // illegal in glslang but tolerated by HLSL's fxc.  Shadow mutated
    // varyings with writable local copies at the start of main().
    if (!isVertex) {
        shadowMutatedVaryingsInFS(out);
    }

    // gl_FragColor -> out_FragColor
    replaceAll(out, "gl_FragColor", "out_FragColor");

    // Bind samplers to stable slots so [[texture(n)]] matches g_TextureN.
    applySamplerBindings(out);
    // WE names comparison samplers after its cross-API abstraction. GLSL's
    // equivalent is sampler2DShadow; converting after binding injection keeps
    // the raw metadata/parser vocabulary intact while allowing glslang to
    // lower texSample2DCompare to Metal sample_compare.
    replaceAll(out, "sampler2DComparison", "sampler2DShadow");
    if (!isVertex && shaderBase == "generic4" &&
        comboValueOr(combos, "LIGHTS_SHADOW_MAPPING", 0) != 0) {
        // The original standard-quality directional atlas is three 256x256
        // tiles in one 768x256 texture. Keeping this compile-time constant
        // also avoids SPIRV-Cross lowering a standalone vec4 uniform through
        // a thread-reference helper parameter, which Metal rejects when the
        // caller value came from a constant buffer.
        replaceAll(out,
                   "#define SHADOW_ATLAS_TEXEL g_Texture6Texel",
                   "#define SHADOW_ATLAS_TEXEL vec4(1.0 / 768.0, 1.0 / 256.0, 768.0, 256.0)");
    }

    // Shader-specific compatibility workarounds.
    applyShaderWorkarounds(out, isVertex, godraysSamplePairingEnabled);
    rewriteProceduralNoisePerspectiveY(out, isVertex);
    if (shaderBase == "genericimage4" &&
        comboValueOr(combos, "CLIPPINGUVS", 0) != 0) {
        rewriteGenericImageScreenSpaceY(out, isVertex);
    }

    // Mask Y flip compatibility.
    if (!isVertex) applyMaskFlipYPatch(out);

    // Keep fragment stage interface compatible with vertex stage on Metal.
    if (!isVertex) stripUnusedFragmentVaryings(out);

    // Ensure BLENDMODE is defined for shaders that guard blocks with `#if BLENDMODE`.
    // Default to 0 so blend blocks stay disabled unless explicitly requested.
    if (out.find("BLENDMODE") != std::string::npos && combos.find("BLENDMODE") == combos.end()) {
        out = std::string("#ifndef BLENDMODE\n#define BLENDMODE 0\n#endif\n") + out;
    }

    // PUEC keeps authored logical UVs in the vertex/varying path and applies
    // storage mapping only at statically proven texture samples.  Run this
    // after includes and compatibility rewrites so every reachable sample is
    // visible, but before shaderHeader() prepends #version.
    (void)rewriteEffectDomainTextureSamples(out, isVertex, combos);

    // Final header injection.
    return shaderHeader(isVertex, combos) + out;
}

static std::map<std::string, int> sanitizeCombosForAudio(const std::string& shaderBase,
                                                         const std::map<std::string, int>& combos,
                                                         const std::string& vsRaw,
                                                         const std::string& fsRaw) {
    (void)shaderBase;
    (void)vsRaw;
    (void)fsRaw;
    // Keep authored AUDIOPROCESSING combo values. Original runtime semantics
    // expect these branches to remain active when scenes request them.
    return combos;
}

std::map<std::string, std::string> WEEffectPipelineCache::parseSamplerDefaults(const std::string& src) {
    std::map<std::string, std::string> out;
    // Very small parser: look for lines like `uniform sampler2D g_Texture2; // {"default":"util/noise"}`
    size_t start = 0;
    while (true) {
        size_t end = src.find('\n', start);
        if (end == std::string::npos) end = src.size();
        std::string line = src.substr(start, end - start);

        const auto uPos = line.find("uniform sampler2D ");
        const auto cPos = line.find("//");
        if (uPos != std::string::npos && cPos != std::string::npos) {
            const auto semi = line.find(';', uPos);
            if (semi != std::string::npos && semi < cPos) {
                const auto nameStart = uPos + strlen("uniform sampler2D ");
                std::string uname = line.substr(nameStart, semi - nameStart);

                std::string jsonText = line.substr(cPos + 2);
                try {
                    auto j = nlohmann::json::parse(jsonText);
                    if (j.is_object() && j.contains("default") && j["default"].is_string()) {
                        out[uname] = j["default"].get<std::string>();
                    }
                } catch (...) {
                }
            }
        }

        if (end >= src.size()) break;
        start = end + 1;
    }
    return out;
}

static std::optional<uint8_t> samplerDefaultSlotFromUniformName(const std::string& uname) {
    constexpr char kPrefix[] = "g_Texture";
    constexpr size_t kPrefixLen = sizeof(kPrefix) - 1;
    if (uname.size() <= kPrefixLen || uname.compare(0, kPrefixLen, kPrefix) != 0) return std::nullopt;

    int slot = 0;
    size_t i = kPrefixLen;
    while (i < uname.size() && std::isdigit(static_cast<unsigned char>(uname[i]))) {
        slot = slot * 10 + (uname[i] - '0');
        if (slot >= 16) return std::nullopt;
        ++i;
    }
    if (i == kPrefixLen) return std::nullopt;
    return static_cast<uint8_t>(slot);
}

// stripSamplerDefaultName / normalizeSamplerDefaultName / samplerDefaultIsRtName now live in
// ShaderSamplerDefaults.h (included above).

static std::vector<WESamplerDefault> buildParsedSamplerDefaults(const std::map<std::string, std::string>& defaults) {
    std::vector<WESamplerDefault> out;
    out.reserve(defaults.size());
    for (const auto& [uname, defName] : defaults) {
        if (defName.empty()) continue;
        const auto slot = samplerDefaultSlotFromUniformName(uname);
        if (!slot.has_value()) continue;

        WESamplerDefault parsed;
        parsed.slot = *slot;
        parsed.name = defName;
        parsed.resolvedName = stripSamplerDefaultName(defName);
        parsed.normalizedName = normalizeSamplerDefaultName(parsed.resolvedName);
        if (parsed.normalizedName == "util/white") {
            parsed.kind = WESamplerDefault::Kind::White;
        } else if (parsed.normalizedName == "util/black") {
            parsed.kind = WESamplerDefault::Kind::Black;
        } else if (parsed.normalizedName == "util/transparent") {
            parsed.kind = WESamplerDefault::Kind::Transparent;
        } else if (samplerDefaultIsRtName(parsed.resolvedName)) {
            parsed.kind = WESamplerDefault::Kind::RenderTarget;
        }
        out.push_back(std::move(parsed));
    }
    return out;
}

static std::optional<std::string> jsonDefaultToString(const nlohmann::json& j) {
    if (j.is_string()) {
        return j.get<std::string>();
    }
    if (j.is_boolean()) {
        return j.get<bool>() ? "1" : "0";
    }
    if (j.is_number()) {
        return std::to_string(j.get<double>());
    }
    if (j.is_array()) {
        std::ostringstream oss;
        bool first = true;
        for (const auto& item : j) {
            if (item.is_number()) {
                if (!first) oss << " ";
                oss << item.get<double>();
                first = false;
            } else if (item.is_boolean()) {
                if (!first) oss << " ";
                oss << (item.get<bool>() ? 1 : 0);
                first = false;
            } else if (item.is_string()) {
                if (!first) oss << " ";
                oss << item.get<std::string>();
                first = false;
            }
        }
        if (!first) return oss.str();
    }
    return std::nullopt;
}

std::map<std::string, std::string> WEEffectPipelineCache::parseUniformDefaults(const std::string& src) {
    std::map<std::string, std::string> out;
    size_t start = 0;
    while (true) {
        size_t end = src.find('\n', start);
        if (end == std::string::npos) end = src.size();
        std::string line = src.substr(start, end - start);

        const auto uPos = line.find("uniform ");
        const auto cPos = line.find("//");
        const auto semi = line.find(';');
        if (uPos != std::string::npos && cPos != std::string::npos && semi != std::string::npos && semi < cPos) {
            const auto lastSpace = line.find_last_of(' ', semi);
            if (lastSpace != std::string::npos) {
                const auto prevSpace = line.find_last_of(' ', lastSpace - 1);
                if (prevSpace != std::string::npos) {
                    std::string type = line.substr(prevSpace + 1, lastSpace - prevSpace - 1);
                    std::string uname = line.substr(lastSpace + 1, semi - (lastSpace + 1));
                    if (type != "sampler2D" && type != "sampler2DComparison") {
                        std::string jsonText = line.substr(cPos + 2);
                        try {
                            auto j = nlohmann::json::parse(jsonText);
                            if (j.is_object() && j.contains("default")) {
                                if (auto def = jsonDefaultToString(j["default"])) {
                                    out[uname] = *def;
                                }
                            }
                        } catch (...) {
                        }
                    }
                }
            }
        }

        if (end >= src.size()) break;
        start = end + 1;
    }
    return out;
}

static std::vector<float> parseUniformDefaultFloatValues(const std::string& s) {
    std::string tmp;
    tmp.reserve(s.size());
    for (char c : s) {
        tmp.push_back(c == ',' ? ' ' : c);
    }

    std::vector<float> out;
    std::stringstream ss(tmp);
    float v = 0.0f;
    while (ss >> v) out.push_back(v);
    return out;
}

std::map<std::string, int> WEEffectPipelineCache::parseComboDefaults(const std::string& src) {
    std::map<std::string, int> out;
    size_t start = 0;
    while (true) {
        size_t end = src.find('\n', start);
        if (end == std::string::npos) end = src.size();
        const std::string line = src.substr(start, end - start);

        const auto comboPos = line.find("// [COMBO] ");
        if (comboPos != std::string::npos) {
            const std::string jsonText = line.substr(comboPos + strlen("// [COMBO] "));
            try {
                auto j = nlohmann::json::parse(jsonText);
                if (j.is_object() && j.contains("combo") && j["combo"].is_string()) {
                    int defaultValue = 0;
                    if (j.contains("default")) {
                        const auto& def = j["default"];
                        if (def.is_number_integer()) {
                            defaultValue = def.get<int>();
                        } else if (def.is_boolean()) {
                            defaultValue = def.get<bool>() ? 1 : 0;
                        }
                    }
                    out.emplace(j["combo"].get<std::string>(), defaultValue);
                }
            } catch (...) {
            }
        }

        if (end >= src.size()) break;
        start = end + 1;
    }
    return out;
}

std::map<std::string, std::string> WEEffectPipelineCache::parseMaterialUniformMap(const std::string& src) {
    std::map<std::string, std::string> out;
    // Parse `uniform <type> <name>; // {"material":"strength" ...}`
    size_t start = 0;
    while (true) {
        size_t end = src.find('\n', start);
        if (end == std::string::npos) end = src.size();
        std::string line = src.substr(start, end - start);

        const auto uPos = line.find("uniform ");
        const auto cPos = line.find("//");
        const auto semi = line.find(';');
        if (uPos != std::string::npos && cPos != std::string::npos && semi != std::string::npos && semi < cPos) {
            // extract uniform name (last token before ';')
            const auto lastSpace = line.find_last_of(' ', semi);
            if (lastSpace != std::string::npos) {
                std::string uname = line.substr(lastSpace + 1, semi - (lastSpace + 1));
                std::string jsonText = line.substr(cPos + 2);
                try {
                    auto j = nlohmann::json::parse(jsonText);
                    if (j.is_object() && j.contains("material") && j["material"].is_string()) {
                        out[j["material"].get<std::string>()] = uname;
                    }
                } catch (...) {
                }
            }
        }

        if (end >= src.size()) break;
        start = end + 1;
    }
    return out;
}

std::map<std::string, std::string> WEEffectPipelineCache::parseMaterialUniformConversions(const std::string& src) {
    std::map<std::string, std::string> out;
    size_t start = 0;
    while (true) {
        size_t end = src.find('\n', start);
        if (end == std::string::npos) end = src.size();
        std::string line = src.substr(start, end - start);

        const auto uPos = line.find("uniform ");
        const auto cPos = line.find("//");
        const auto semi = line.find(';');
        if (uPos != std::string::npos && cPos != std::string::npos && semi != std::string::npos && semi < cPos) {
            std::string jsonText = line.substr(cPos + 2);
            try {
                auto j = nlohmann::json::parse(jsonText);
                if (j.is_object() &&
                    j.contains("material") && j["material"].is_string() &&
                    j.contains("conversion") && j["conversion"].is_string()) {
                    out[j["material"].get<std::string>()] = j["conversion"].get<std::string>();
                }
            } catch (...) {
            }
        }

        if (end >= src.size()) break;
        start = end + 1;
    }
    return out;
}

static WEUniformMember::Kind mapMemberKind(const spirv_cross::Compiler& comp, const spirv_cross::SPIRType& t) {
    using Base = spirv_cross::SPIRType::BaseType;
    if (t.basetype == Base::Float) {
        if (t.columns == 4 && t.vecsize == 4) return WEUniformMember::Kind::Mat4;
        if (t.vecsize == 1) return WEUniformMember::Kind::Float;
        if (t.vecsize == 2) return WEUniformMember::Kind::Vec2;
        if (t.vecsize == 3) return WEUniformMember::Kind::Vec3;
        if (t.vecsize == 4) return WEUniformMember::Kind::Vec4;
        return WEUniformMember::Kind::Unknown;
    }
    if (t.basetype == Base::Int) {
        if (t.vecsize == 1) return WEUniformMember::Kind::Int;
        return WEUniformMember::Kind::Unknown;
    }
    if (t.basetype == Base::Boolean) {
        if (t.vecsize == 1) return WEUniformMember::Kind::Bool;
        return WEUniformMember::Kind::Unknown;
    }
    return WEUniformMember::Kind::Unknown;
}

static uint32_t kindByteSize(WEUniformMember::Kind kind) {
    switch (kind) {
        case WEUniformMember::Kind::Float:
        case WEUniformMember::Kind::Int:
        case WEUniformMember::Kind::Bool:
            return 4;
        case WEUniformMember::Kind::Vec2:
            return 8;
        case WEUniformMember::Kind::Vec3:
            // MSL float3 has 16-byte alignment; give it 16 bytes to be safe.
            return 16;
        case WEUniformMember::Kind::Vec4:
            return 16;
        case WEUniformMember::Kind::Mat4:
            return 64;
        default:
            return 0;
    }
}

static WEUniformMember::Kind mapPlainKind(const spirv_cross::SPIRType& t) {
    using Base = spirv_cross::SPIRType::BaseType;
    if (t.basetype == Base::Float) {
        if (t.columns == 4 && t.vecsize == 4) return WEUniformMember::Kind::Mat4;
        if (t.vecsize == 1) return WEUniformMember::Kind::Float;
        if (t.vecsize == 2) return WEUniformMember::Kind::Vec2;
        if (t.vecsize == 3) return WEUniformMember::Kind::Vec3;
        if (t.vecsize == 4) return WEUniformMember::Kind::Vec4;
    }
    if (t.basetype == Base::Int) {
        if (t.vecsize == 1) return WEUniformMember::Kind::Int;
    }
    if (t.basetype == Base::Boolean) {
        if (t.vecsize == 1) return WEUniformMember::Kind::Bool;
    }
    return WEUniformMember::Kind::Unknown;
}

static WEUniformLayout reflectUniforms(spirv_cross::CompilerMSL& comp, spv::ExecutionModel stage, uint32_t mslBufferIndex) {
    WEUniformLayout layout;
    layout.mslBufferIndex = mslBufferIndex;

    auto resources = comp.get_shader_resources();

    // Prefer uniform buffers; if none, leave empty.
    if (resources.uniform_buffers.empty()) {
        layout.byteSize = 0;
        return layout;
    }

    // Prefer the global uniform block we force via glslang.
    const spirv_cross::Resource* chosen = nullptr;
    for (const auto& ub : resources.uniform_buffers) {
        if (ub.name == "WEGlobals") {
            chosen = &ub;
            break;
        }
    }
    if (!chosen) chosen = &resources.uniform_buffers.front();

    const auto& ub = *chosen;
    auto type = comp.get_type(ub.base_type_id);

    layout.byteSize = (uint32_t)comp.get_declared_struct_size(type);

    const uint32_t memberCount = (uint32_t)type.member_types.size();
    layout.members.reserve(memberCount);
    layout.memberIndices.reserve(memberCount);

    for (uint32_t i = 0; i < memberCount; ++i) {
        WEUniformMember m;
        m.name = comp.get_member_name(ub.base_type_id, i);
        m.offset = (uint32_t)comp.type_struct_member_offset(type, i);
        auto mt = comp.get_type(type.member_types[i]);
        m.kind = mapMemberKind(comp, mt);
        m.size = (uint32_t)comp.get_declared_struct_member_size(type, i);

        layout.members.push_back(std::move(m));
        layout.memberIndices.emplace(layout.members.back().name, i);
    }
    populateBuiltinIndices(layout);

    // Force this UBO to a stable buffer index in MSL.
    {
        spirv_cross::MSLResourceBinding b;
        b.stage = stage;
        b.desc_set = comp.get_decoration(ub.id, spv::DecorationDescriptorSet);
        b.binding = comp.get_decoration(ub.id, spv::DecorationBinding);
        b.msl_buffer = mslBufferIndex;
        comp.add_msl_resource_binding(b);
    }

    return layout;
}

static void attachUniformDefaultsToLayout(WEUniformLayout& layout,
                                          const std::map<std::string, std::vector<float>>& defaults) {
    if (layout.members.empty() || defaults.empty()) return;
    layout.defaultMemberIndices.clear();
    layout.defaultMemberIndices.reserve(std::min(layout.members.size(), defaults.size()));
    for (uint32_t i = 0; i < layout.members.size(); ++i) {
        auto& member = layout.members[i];
        const auto it = defaults.find(member.name);
        if (it == defaults.end()) continue;
        member.hasDefaultValues = true;
        member.defaultValues = it->second;
        layout.defaultMemberIndices.push_back(i);
    }
}

struct MaterialUniformFallback {
    const char* key;
    const char* uniformName;
};

static constexpr MaterialUniformFallback kLegacyMaterialUniformFallbacks[] = {
    {"strength", "g_Strength"},
    {"scale", "g_Scale"},
    {"speed", "g_Speed"},
    {"speeduv", "g_Speed"},
    {"direction", "g_Direction"},
    {"scrolldirection", "g_Direction"},
    {"ratio", "g_Ratio"},
    {"phase", "g_Phase"},
    {"power", "g_Power"},
    {"perspective", "g_Perspective"},
    {"animationspeed", "g_AnimationSpeed"},
    {"scrollspeed", "g_ScrollSpeed"},
    {"ripplestrength", "g_Strength"},
};

static bool isLegacyMaterialUniformKey(const std::string& key) {
    for (const auto& fallback : kLegacyMaterialUniformFallbacks) {
        if (key == fallback.key) return true;
    }
    return false;
}

static std::optional<std::string> genericMaterialKeyForUniformName(const std::string& uniformName) {
    if (uniformName.size() <= 2 || uniformName.compare(0, 2, "g_") != 0) return std::nullopt;
    return uniformName.substr(2);
}

static void attachMaterialUniformTargetsToLayout(WEUniformLayout& layout,
                                                 const std::map<std::string, std::string>& materialUniformMap) {
    layout.materialMemberIndices.clear();
    if (layout.members.empty()) return;
    layout.materialMemberIndices.reserve(layout.members.size() + materialUniformMap.size());

    for (uint32_t i = 0; i < layout.members.size(); ++i) {
        auto key = genericMaterialKeyForUniformName(layout.members[i].name);
        if (!key || key->empty()) continue;
        if (materialUniformMap.find(*key) != materialUniformMap.end()) continue;
        if (isLegacyMaterialUniformKey(*key)) continue;
        layout.materialMemberIndices.emplace(std::move(*key), i);
    }

    for (const auto& fallback : kLegacyMaterialUniformFallbacks) {
        if (materialUniformMap.find(fallback.key) != materialUniformMap.end()) continue;
        const auto it = layout.memberIndices.find(fallback.uniformName);
        if (it != layout.memberIndices.end() && it->second < layout.members.size()) {
            layout.materialMemberIndices[fallback.key] = it->second;
        }
    }

    for (const auto& [key, uniformName] : materialUniformMap) {
        const auto it = layout.memberIndices.find(uniformName);
        if (it != layout.memberIndices.end() && it->second < layout.members.size()) {
            layout.materialMemberIndices[key] = it->second;
        }
    }
}

static void attachMaterialUniformTargetsToPlainUniforms(
        const std::vector<WEPlainUniform>& uniforms,
        const std::map<std::string, std::string>& materialUniformMap,
        std::unordered_map<std::string, uint32_t>& outIndices) {
    outIndices.clear();
    if (uniforms.empty()) return;
    outIndices.reserve(uniforms.size() + materialUniformMap.size());

    std::unordered_map<std::string, uint32_t> uniformIndicesByName;
    uniformIndicesByName.reserve(uniforms.size());
    for (uint32_t i = 0; i < uniforms.size(); ++i) {
        uniformIndicesByName.emplace(uniforms[i].name, i);
    }

    for (uint32_t i = 0; i < uniforms.size(); ++i) {
        auto key = genericMaterialKeyForUniformName(uniforms[i].name);
        if (!key || key->empty()) continue;
        if (materialUniformMap.find(*key) != materialUniformMap.end()) continue;
        if (isLegacyMaterialUniformKey(*key)) continue;
        outIndices.emplace(std::move(*key), i);
    }

    for (const auto& fallback : kLegacyMaterialUniformFallbacks) {
        if (materialUniformMap.find(fallback.key) != materialUniformMap.end()) continue;
        const auto it = uniformIndicesByName.find(fallback.uniformName);
        if (it != uniformIndicesByName.end() && it->second < uniforms.size()) {
            outIndices[fallback.key] = it->second;
        }
    }

    for (const auto& [key, uniformName] : materialUniformMap) {
        const auto it = uniformIndicesByName.find(uniformName);
        if (it != uniformIndicesByName.end() && it->second < uniforms.size()) {
            outIndices[key] = it->second;
        }
    }
}

static void attachMaterialUniformTargets(WEPipeline& pipeline) {
    attachMaterialUniformTargetsToLayout(pipeline.vsUniforms, pipeline.materialUniformMap);
    attachMaterialUniformTargetsToLayout(pipeline.fsUniforms, pipeline.materialUniformMap);
    attachMaterialUniformTargetsToPlainUniforms(
        pipeline.vsPlainUniforms,
        pipeline.materialUniformMap,
        pipeline.vsMaterialPlainUniformIndices);
    attachMaterialUniformTargetsToPlainUniforms(
        pipeline.fsPlainUniforms,
        pipeline.materialUniformMap,
        pipeline.fsMaterialPlainUniformIndices);
}

static std::optional<std::vector<uint32_t>> compileToSpirv(glslang::TProgram& program,
                                                          EShLanguage stage,
                                                          std::string* outError) {
    std::vector<uint32_t> spirv;
    auto* intermediate = program.getIntermediate(stage);
    if (!intermediate) {
        if (outError) *outError = "No intermediate for stage";
        return std::nullopt;
    }

    spv::SpvBuildLogger logger;
    glslang::SpvOptions spvOptions;
    spvOptions.generateDebugInfo = false;
    spvOptions.disableOptimizer = true;
    spvOptions.optimizeSize = false;

    glslang::GlslangToSpv(*intermediate, spirv, &logger, &spvOptions);

    return spirv;
}

static bool parseAndLink(glslang::TProgram& program,
                         glslang::TShader& vs,
                         glslang::TShader& fs,
                         std::string* outError) {
    const int defaultVersion = 450;
    const EShMessages msg = (EShMessages)(EShMsgSpvRules | EShMsgDefault);

    const TBuiltInResource* resources = GetDefaultResources();
    if (!resources) {
        if (outError) *outError = "GetDefaultResources() returned null";
        return false;
    }

    if (!vs.parse(resources, defaultVersion, false, msg)) {
        if (outError) *outError = std::string("VS parse failed:\n") + vs.getInfoLog() + "\n" + vs.getInfoDebugLog();
        return false;
    }
    if (!fs.parse(resources, defaultVersion, false, msg)) {
        if (outError) *outError = std::string("FS parse failed:\n") + fs.getInfoLog() + "\n" + fs.getInfoDebugLog();
        return false;
    }

    program.addShader(&vs);
    program.addShader(&fs);

    if (!program.link(msg)) {
        if (outError) *outError = std::string("Link failed:\n") + program.getInfoLog() + "\n" + program.getInfoDebugLog();
        return false;
    }

    // Apply automatic location/binding mapping (required for stage inputs/outputs and globals).
    if (!program.mapIO()) {
        if (outError) *outError = std::string("mapIO failed:\n") + program.getInfoLog() + "\n" + program.getInfoDebugLog();
        return false;
    }

    return true;
}

static id<MTLLibrary> compileMSL(id<MTLDevice> device,
                                 const std::string& msl,
                                 ShaderMathVariant mathVariant,
                                 NSError** outError) {
    NSString* src = [NSString stringWithUTF8String:msl.c_str()];
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_0;
    if (mathVariant == ShaderMathVariant::Strict) {
        opts.fastMathEnabled = NO;
    } else if (mathVariant == ShaderMathVariant::Fast) {
        opts.fastMathEnabled = YES;
    }
    if (envFlag("SCENE_SHADER_MATH_TRACE", false)) {
        sLog.out("[ShaderMath] requested=", shaderMathVariantName(mathVariant),
                 " effectiveFastMath=", opts.fastMathEnabled ? 1 : 0);
    }
    return [device newLibraryWithSource:src options:opts error:outError];
}

WEPipeline WEEffectPipelineCache::compilePipeline(const std::string& shaderBase,
                                                const std::map<std::string, int>& combos,
                                                const std::string& vsRaw,
                                                const std::string& fsRaw,
                                                WallpaperEngine::Assets::AssetLocator& assets,
                                                MTLPixelFormat colorPixelFormat,
                                                uint8_t blendMode,
                                                MTLColorWriteMask writeMask,
                                                int8_t framebufferFetchTexSlot,
                                                uint8_t sampleCount,
                                                bool hasMotionOutput,
                                                bool hasMotionCoverageOutput,
                                                MTLPixelFormat depthPixelFormat,
                                                ShaderMathVariant mathVariant) {
    WEPipeline out;
    out.depthPixelFormat = depthPixelFormat;

    // Optional: dump raw sources for byte-for-byte comparison against on-disk GLSL.
    if (envFlag("SCENE_WE_DUMP_SHADERS", false)) {
        dumpTextIfEnabled(std::string("raw_vs_") + shaderBase + "_" + makeDefinesKey(combos), vsRaw);
        dumpTextIfEnabled(std::string("raw_fs_") + shaderBase + "_" + makeDefinesKey(combos), fsRaw);
    }

    // Parse shader metadata from raw sources (before preprocessing).
    // This enables generic binding for constants/textures across many shaders.
    std::map<std::string, int> comboDefaults;
    {
        const std::string joined = vsRaw + "\n" + fsRaw;
        out.samplerDefaults = parseSamplerDefaults(joined);
        out.parsedSamplerDefaults = buildParsedSamplerDefaults(out.samplerDefaults);
        out.materialUniformMap = parseMaterialUniformMap(joined);
        out.materialUniformConversions = parseMaterialUniformConversions(joined);
        for (const auto& [key, conversion] : out.materialUniformConversions) {
            if (conversion == "rad2deg") out.materialRad2DegKeys.emplace(key);
        }
        out.uniformDefaults = parseUniformDefaults(joined);
        out.hasDefaultGScale = out.uniformDefaults.find("g_Scale") != out.uniformDefaults.end();
        out.hasDefaultGSensitivity = out.uniformDefaults.find("g_Sensitivity") != out.uniformDefaults.end();
        out.hasDefaultGCenter = out.uniformDefaults.find("g_Center") != out.uniformDefaults.end();
        const std::string expandedVsRaw = expandIncludes(vsRaw, assets);
        const std::string expandedFsRaw = expandIncludes(fsRaw, assets);
        out.fragmentMayDiscard = glslSourceContainsIdentifierToken(expandedFsRaw, "discard");
        // Scan executable uses rather than declarations.  Scene-level shader
        // metadata already follows this contract; using the broader raw-source
        // scan here caused declaration-only uniforms (notably effects/444's
        // unused g_Time) to reseed Temporal history every frame.  That in turn
        // prevented the chained FI schedule from ever obtaining two real
        // colors even though both MetalFX encoders and all resources existed.
        out.temporalUnsafeWithoutMotion =
            glslExecutableSourceContainsAnyIdentifierToken(
            expandedVsRaw + "\n" + expandedFsRaw,
            {"g_Time",
             "g_Frametime",
             "g_Daytime",
             "g_AudioSpectrum16Left",
             "g_AudioSpectrum16Right",
             "g_AudioSpectrum32Left",
             "g_AudioSpectrum32Right",
             "g_AudioSpectrum64Left",
             "g_AudioSpectrum64Right",
             "g_PointerPosition",
             "g_PointerPositionLast",
             "g_PointerState",
             "g_ParallaxPosition"});
        for (const auto& [uname, def] : out.uniformDefaults) {
            auto vals = parseUniformDefaultFloatValues(def);
            if (!vals.empty()) {
                out.parsedUniformDefaults.emplace(uname, std::move(vals));
            }
        }
        comboDefaults = parseComboDefaults(joined);
    }

    std::map<std::string, int> combosWithDefaults = combos;
    for (const auto& [name, value] : comboDefaults) {
        combosWithDefaults.emplace(name, value);
    }
    // Process-scoped, explicit opt-in for offline effect experiments.  The
    // override is accepted only when the shader itself declares the combo in
    // [COMBO] metadata, so arbitrary macros cannot be injected and unmodified
    // shaders retain their authored/default variant.  Example:
    //   SCENE_EFFECT_EXPERIMENT_COMBO=WE_FRAME_UNIFORM_LIFT_GPU=1
    if (const char* raw = std::getenv("SCENE_EFFECT_EXPERIMENT_COMBO"); raw && raw[0]) {
        const std::string value(raw);
        const size_t equals = value.find('=');
        if (equals != std::string::npos && equals > 0 && equals + 1 < value.size()) {
            const std::string name = value.substr(0, equals);
            char* end = nullptr;
            const long parsed = std::strtol(value.c_str() + equals + 1, &end, 10);
            // An explicit caller value is authoritative. Product-derived
            // passes own this combo, including a runtime quality fallback to
            // zero; the process override remains only a legacy fixture input
            // when the caller did not provide the combo.
            if (end && *end == '\0' && comboDefaults.contains(name) &&
                !combos.contains(name)) {
                combosWithDefaults[name] = (int)parsed;
            }
        }
    }
    const auto combosEffective = sanitizeCombosForAudio(shaderBase, combosWithDefaults, vsRaw, fsRaw);

    // Preprocess GLSL.
    std::string vs = preprocessGLSL(shaderBase, vsRaw, true, combosEffective, assets, m_godraysSamplePairingEnabled);
    std::string fs = preprocessGLSL(shaderBase, fsRaw, false, combosEffective, assets, m_godraysSamplePairingEnabled);
    out.effectDomainRemappedTextureMask = effectDomainRemapMaskFromSource(fs);

    const bool shaderMotionInjectionRequested =
        hasMotionOutput &&
        (m_shaderMotionInjectionEnabled || envFlag("SCENE_SHADER_MOTION_INJECT", false));
    if (shaderMotionInjectionRequested) {
        out.writesMotionOutput = injectShaderMotionOutput(vs, fs, shaderBase, combosEffective,
                                                          &out.previousMotionTextureBinding,
                                                          hasMotionCoverageOutput);
        out.writesMotionCoverageOutput = out.writesMotionOutput && hasMotionCoverageOutput;
        out.motionOutputPrefersReactiveMask =
            out.writesMotionOutput && shaderMotionOutputPrefersReactiveMask(shaderBase);
        static std::unordered_set<std::string> s_loggedMotionInject;
        const std::string motionKey =
            shaderBase + "|" + makeDefinesKey(combosEffective) +
            "|coverage=" + (hasMotionCoverageOutput ? "1" : "0");
        if (s_loggedMotionInject.insert(motionKey).second) {
            sLog.out("[WE-Motion] shader=", shaderBase,
                     " injected=", out.writesMotionOutput ? 1 : 0,
                     " coverage=", out.writesMotionCoverageOutput ? 1 : 0,
                     " reactive=", out.motionOutputPrefersReactiveMask ? 1 : 0,
                     " prevMotionBinding=", (int)out.previousMotionTextureBinding,
                     " combos=", makeDefinesKey(combosEffective));
        }
    }

    // Ensure stable vertex attribute locations for genericparticle.
    if (shaderBase == "genericparticle") {
        applyParticleAttributeLocations(vs);
    } else if (shaderBase == "genericropeparticle") {
        applyRopeParticleAttributeLocations(vs);
    }

    // Force a stable varying location mapping to avoid Metal interface mismatches
    // when VS/FS declare varyings in different orders.
    {
        const auto locs = buildStableVaryingLocationMap(vs, fs);
        injectVaryingLocations(vs, locs);
        injectVaryingLocations(fs, locs);
    }

    if (envFlag("SCENE_WE_DUMP_SHADERS", false)) {
        dumpTextIfEnabled(std::string("glsl_vs_") + shaderBase + "_" + makeDefinesKey(combos), vs);
        dumpTextIfEnabled(std::string("glsl_fs_") + shaderBase + "_" + makeDefinesKey(combos), fs);
        if (out.writesMotionOutput) {
            dumpTextIfEnabled(std::string("glsl_vs_motion_") + shaderBase + "_" + makeDefinesKey(combos), vs);
            dumpTextIfEnabled(std::string("glsl_fs_motion_") + shaderBase + "_" + makeDefinesKey(combos), fs);
        }
    }
    // Targeted rope shader dump — combos make filename too long for the
    // generic dumpTextIfEnabled (>255 byte filename), so write with short
    // names so we can inspect actual GLSL fed to glslang.
    if (envFlag("SCENE_WE_DUMP_SHADERS", false) && shaderBase == "genericropeparticle") {
        dumpTextIfEnabled("rope_vs", vs);
        dumpTextIfEnabled("rope_fs", fs);
    }

    // Compile to SPIR-V and keep interface consistent by linking.
    glslang::TShader vsh(EShLangVertex);
    glslang::TShader fsh(EShLangFragment);

    // Exported WE shaders use many global uniforms (not wrapped in a block).
    // For SPIR-V generation, ask glslang to pack them into a global UBO and auto-assign locations/bindings.
    // Keep binding out of [0..15] because we map g_TextureN to bindings 0..15.
    constexpr unsigned kGlobalsSet = 0;
    constexpr unsigned kGlobalsBinding = 16;
    vsh.setAutoMapLocations(true);
    vsh.setAutoMapBindings(true);
    fsh.setAutoMapLocations(true);
    fsh.setAutoMapBindings(true);
    vsh.setGlobalUniformBlockName("WEGlobals");
    fsh.setGlobalUniformBlockName("WEGlobals");
    vsh.setGlobalUniformSet(kGlobalsSet);
    fsh.setGlobalUniformSet(kGlobalsSet);
    vsh.setGlobalUniformBinding(kGlobalsBinding);
    fsh.setGlobalUniformBinding(kGlobalsBinding);

    const char* vsrc = vs.c_str();
    const char* fsrc = fs.c_str();
    vsh.setStrings(&vsrc, 1);
    fsh.setStrings(&fsrc, 1);

    vsh.setEnvInput(glslang::EShSourceGlsl, EShLangVertex, glslang::EShClientOpenGL, 450);
    fsh.setEnvInput(glslang::EShSourceGlsl, EShLangFragment, glslang::EShClientOpenGL, 450);
    vsh.setEnvClient(glslang::EShClientOpenGL, glslang::EShTargetOpenGL_450);
    fsh.setEnvClient(glslang::EShClientOpenGL, glslang::EShTargetOpenGL_450);
    vsh.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_3);
    fsh.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_3);

    glslang::TProgram program;
    std::string err;
    if (!parseAndLink(program, vsh, fsh, &err)) {
        out.ok = false;
        out.error = err;
        return out;
    }

    auto vsSpv = compileToSpirv(program, EShLangVertex, &err);
    auto fsSpv = compileToSpirv(program, EShLangFragment, &err);
    if (!vsSpv || !fsSpv) {
        out.ok = false;
        out.error = err;
        return out;
    }

    // SPIRV-Cross -> MSL (compile VS/FS separately to avoid type name collisions).
    auto buildMSLForStage = [&](const std::vector<uint32_t>& spirv,
                                spv::ExecutionModel stage,
                                const char* entryName,
                                uint32_t uniformBufferIndex,
                                WEUniformLayout* outLayout,
                                std::vector<WEPlainUniform>* outPlainUniforms,
                                std::vector<uint8_t>* outTextureBindings,
                                std::vector<WEVertexInput>* outVertexInputs,
                                std::string* outMsl,
                                NSError** outNsErr) -> id<MTLLibrary> {
        spirv_cross::CompilerMSL comp(spirv);

        // Rename entry point to stable name.
        comp.rename_entry_point("main", entryName, stage);

        spirv_cross::CompilerMSL::Options opts;
        opts.platform = spirv_cross::CompilerMSL::Options::Platform::macOS;
        opts.msl_version = spirv_cross::CompilerMSL::Options::make_msl_version(3, 0);
        comp.set_msl_options(opts);

        std::unordered_map<uint32_t, uint32_t> plainUniformBufferBindings;
        std::unordered_map<std::string, uint32_t> plainUniformBufferBindingsByName;

        // Map samplers/textures by binding (we injected layout(binding=N)).
        {
            auto res = comp.get_shader_resources();
            if (outTextureBindings) {
                outTextureBindings->clear();
                for (const auto& si : res.sampled_images) {
                    const uint32_t binding = comp.get_decoration(si.id, spv::DecorationBinding);
                    const bool isPreviousMotion =
                        out.previousMotionTextureBinding >= 0 &&
                        binding == static_cast<uint32_t>(out.previousMotionTextureBinding);
                    if (binding <= 15 || isPreviousMotion || si.name == "we_PreviousMotionTexture") {
                        outTextureBindings->push_back((uint8_t)binding);
                    }
                }
                std::sort(outTextureBindings->begin(), outTextureBindings->end());
                outTextureBindings->erase(std::unique(outTextureBindings->begin(), outTextureBindings->end()), outTextureBindings->end());
            }
            if (outVertexInputs && stage == spv::ExecutionModelVertex) {
                outVertexInputs->clear();
                outVertexInputs->reserve(res.stage_inputs.size());
                for (const auto& si : res.stage_inputs) {
                    Metal::WEVertexInput vi;
                    vi.name = comp.get_name(si.id);
                    vi.location = comp.get_decoration(si.id, spv::DecorationLocation);
                    const auto& t = comp.get_type(si.type_id);
                    vi.vecSize = (uint32_t)std::max(1u, (uint32_t)t.vecsize);
                    outVertexInputs->push_back(std::move(vi));
                }
            }
            for (const auto& si : res.sampled_images) {
                const uint32_t set = comp.get_decoration(si.id, spv::DecorationDescriptorSet);
                const uint32_t binding = comp.get_decoration(si.id, spv::DecorationBinding);

                spirv_cross::MSLResourceBinding b;
                b.stage = stage;
                b.desc_set = set;
                b.binding = binding;
                b.msl_texture = binding;
                b.msl_sampler = binding;
                comp.add_msl_resource_binding(b);
            }
        }

        // Reflect uniforms and pin UBO to a buffer index.
        if (outLayout) {
            *outLayout = reflectUniforms(comp, stage, uniformBufferIndex);
            attachUniformDefaultsToLayout(*outLayout, out.parsedUniformDefaults);
        }

        // Pin gl_plain_uniforms to explicit MSL buffer indices BEFORE
        // comp.compile(), otherwise SPIRV-Cross's automatic assignment
        // treats array types as multi-slot (e.g. float[32] occupies 32
        // slots), producing [[buffer(67)]] style bindings that exceed
        // Metal's 0-30 limit.  Workshop shaders like Simple_Audio_Bars
        // declare float[32] audio spectrum arrays alongside multiple
        // scalar uniforms, which SPIRV-Cross scatters to buffer(35),
        // buffer(67), etc.
        //
        // Reserved MSL buffer indices:
        //   VS: 0 (vertex buffer), uniformBufferIndex (WEGlobals UBO),
        //       10 (g_Bones), 11 (g_PreviousBones)
        //   FS: uniformBufferIndex (WEGlobals UBO)
        //
        // Assign remaining plain uniforms consecutive indices in the
        // 0..30 range, skipping reserved ones.
        {
            auto res = comp.get_shader_resources();
            std::set<uint32_t> reserved;
            if (stage == spv::ExecutionModelVertex) {
                reserved.insert(0);              // vertex buffer
                reserved.insert(uniformBufferIndex); // WEGlobals UBO for VS
                reserved.insert(10);             // g_Bones (if present)
                reserved.insert(11);             // g_PreviousBones (if present)
            } else {
                reserved.insert(uniformBufferIndex); // WEGlobals UBO for FS
            }
            uint32_t nextIdx = (stage == spv::ExecutionModelVertex) ? 2u : 1u;
            auto nextFreeSlot = [&]() -> uint32_t {
                while (nextIdx <= 30u && reserved.count(nextIdx)) nextIdx++;
                if (nextIdx > 30u) return uint32_t(-1);
                const uint32_t v = nextIdx++;
                return v;
            };

            for (const auto& u : res.gl_plain_uniforms) {
                uint32_t mslIdx;
                if (u.name == "g_Bones" && stage == spv::ExecutionModelVertex) {
                    mslIdx = 10;
                } else if (u.name == "g_PreviousBones" && stage == spv::ExecutionModelVertex) {
                    mslIdx = 11;
                } else {
                    mslIdx = nextFreeSlot();
                    if (mslIdx == uint32_t(-1)) {
                        static std::unordered_set<std::string> s_oom;
                        if (s_oom.insert(u.name).second) {
                            sLog.error("[WE] ran out of MSL buffer slots for plain uniform ", u.name,
                                       " in shader ", shaderBase);
                        }
                        continue;
                    }
                }
                spirv_cross::MSLResourceBinding rb;
                rb.stage = stage;
                rb.desc_set = comp.get_decoration(u.id, spv::DecorationDescriptorSet);
                rb.binding = comp.get_decoration(u.id, spv::DecorationBinding);
                rb.msl_buffer = mslIdx;
                comp.add_msl_resource_binding(rb);
                plainUniformBufferBindings[u.id] = mslIdx;
                plainUniformBufferBindingsByName[u.name] = mslIdx;
            }
        }

        std::string msl = comp.compile();
        fixMslPlainUniformArrayAddressSpaces(msl, entryName);
        const auto activeMslBufferBindings = parseMslEntryBufferBindings(msl, entryName);

        // SPIRV-Cross emits calls like:
        //   spvArrayCopyFromConstantToStack(param.elements, g_AudioSpectrum16Left);
        // where g_AudioSpectrum16Left is declared as
        //   constant spvUnsafeArray<float, 16>& g_AudioSpectrum16Left
        // but the generated template helper is:
        //   template<typename T, uint N>
        //   inline void spvArrayCopyFromConstantToStack(
        //       thread T (&dst)[N], constant T (&src)[N]);
        // which expects a raw C array source, not a spvUnsafeArray wrapper.
        // The mismatch fails Metal MSL compilation.  Inject an additional
        // overload that accepts spvUnsafeArray<T, N> as the source and
        // forwards to its underlying `elements` C array.  Only inject
        // when we see both the wrapper type declaration and the helper
        // function, so normal shaders aren't affected.
        if (msl.find("spvUnsafeArray") != std::string::npos &&
            msl.find("spvArrayCopyFromConstantToStack") != std::string::npos) {
            // Insert the overload right after the existing
            // spvArrayCopyFromConstantToStack template definition.
            const std::string marker = "inline void spvArrayCopyFromConstantToStack(thread T (&dst)[N], constant T (&src)[N])\n{\n    for (uint i = 0; i < N; i++)\n    {\n        dst[i] = src[i];\n    }\n}";
            const size_t pos = msl.find(marker);
            if (pos != std::string::npos) {
                const std::string overload =
                    "\n\n"
                    "template<typename T, size_t N>\n"
                    "inline void spvArrayCopyFromConstantToStack(thread T (&dst)[N], constant spvUnsafeArray<T, N>& src)\n"
                    "{\n"
                    "    for (uint i = 0; i < N; i++)\n"
                    "    {\n"
                    "        dst[i] = src.elements[i];\n"
                    "    }\n"
                    "}";
                msl.insert(pos + marker.size(), overload);
            }
        }

        // Fix Metal MSL address space mismatches in inline functions
        // Problem: inline functions defined with "constant T&" parameters but called from "thread" context
        // Solution: Change inline function parameter types from references to values
        // This is done by replacing "T&" with "T " in inline function parameter lists
        {
            std::string search = "__attribute__((always_inline))";
            size_t pos = 0;
            
            while ((pos = msl.find(search, pos)) != std::string::npos) {
                // Find the function signature after this attribute
                size_t sig_start = msl.find_first_not_of(" \n\t", pos + search.length());
                if (sig_start == std::string::npos) break;
                
                // Find opening paren of parameter list
                size_t paren_start = msl.find('(', sig_start);
                if (paren_start == std::string::npos) break;
                
                // Find matching closing paren
                size_t paren_end = paren_start + 1;
                int paren_depth = 1;
                while (paren_end < msl.length() && paren_depth > 0) {
                    if (msl[paren_end] == '(') paren_depth++;
                    else if (msl[paren_end] == ')') paren_depth--;
                    paren_end++;
                }
                paren_end--; // Back to the closing paren
                
                // Get the parameter list
                std::string params = msl.substr(paren_start + 1, paren_end - paren_start - 1);
                std::string fixed_params = params;
                
                // Change parameters from references to values
                // Replace patterns like "constant float2& x" with "float2 x"
                // and "constant float& x" with "float x"
                std::string patterns[] = {
                    "constant float4&",
                    "constant float3&",
                    "constant float2&",
                    "constant float&",
                    "constant int&"
                };
                std::string replacements[] = {
                    "float4",
                    "float3",
                    "float2",
                    "float",
                    "int"
                };
                
                for (size_t i = 0; i < 5; ++i) {
                    size_t p = 0;
                    while ((p = fixed_params.find(patterns[i], p)) != std::string::npos) {
                        fixed_params.replace(p, patterns[i].length(), replacements[i]);
                        p += replacements[i].length();
                    }
                }
                
                // Also handle thread references
                std::string thread_patterns[] = {
                    "thread const float4&",
                    "thread const float3&",
                    "thread const float2&",
                    "thread const float&",
                    "thread const int&"
                };
                
                for (size_t i = 0; i < 5; ++i) {
                    size_t p = 0;
                    while ((p = fixed_params.find(thread_patterns[i], p)) != std::string::npos) {
                        fixed_params.replace(p, thread_patterns[i].length(), replacements[i]);
                        p += replacements[i].length();
                    }
                }
                
                // If we made changes, update the MSL
                if (fixed_params != params) {
                    msl.replace(paren_start + 1, paren_end - paren_start - 1, fixed_params);
                    // Adjust pos since we modified the string
                    pos = paren_end + 1;
                } else {
                    pos = paren_end + 1;
                }
            }
        }

        // Additional fix: certain helper functions are not marked always_inline
        // (e.g. ComputeSpriteFrame) and still use constant/thread references.
        // Patch only those helper function signatures (do NOT touch entry buffer args).
        {
            auto fixFunctionParams = [&](const char* fnName) {
                const std::string needle = std::string(fnName) + "(";
                size_t fnPos = msl.find(needle);
                if (fnPos == std::string::npos) return;

                size_t paren_start = msl.find('(', fnPos);
                if (paren_start == std::string::npos) return;
                size_t paren_end = paren_start + 1;
                int depth = 1;
                while (paren_end < msl.size() && depth > 0) {
                    if (msl[paren_end] == '(') depth++;
                    else if (msl[paren_end] == ')') depth--;
                    paren_end++;
                }
                if (depth != 0) return;
                paren_end--;

                std::string params = msl.substr(paren_start + 1, paren_end - paren_start - 1);
                std::string fixed = params;

                const std::pair<const char*, const char*> reps[] = {
                    {"constant float4&", "float4"},
                    {"constant float3&", "float3"},
                    {"constant float2&", "float2"},
                    {"constant float&", "float"},
                    {"thread const float4&", "float4"},
                    {"thread const float3&", "float3"},
                    {"thread const float2&", "float2"},
                    {"thread const float&", "float"}
                };
                for (const auto& rep : reps) {
                    size_t p = 0;
                    while ((p = fixed.find(rep.first, p)) != std::string::npos) {
                        fixed.replace(p, std::strlen(rep.first), rep.second);
                        p += std::strlen(rep.second);
                    }
                }

                if (fixed != params) {
                    msl.replace(paren_start + 1, paren_end - paren_start - 1, fixed);
                }
            };

            fixFunctionParams("ComputeSpriteFrame");
        }
        
        if (outMsl) *outMsl = msl;
        if (envFlag("SCENE_WE_DUMP_SHADERS", false)) {
            dumpTextIfEnabled(std::string("msl_") +
                                  (stage == spv::ExecutionModelVertex ? "vs_" : "fs_") +
                                  shaderBase + "_" + makeDefinesKey(combos),
                              msl);
        }

        // Reflect plain (non-block) uniforms; in MSL they become separate [[buffer(n)]] args.
        if (outPlainUniforms) {
            outPlainUniforms->clear();
            auto res = comp.get_shader_resources();
            outPlainUniforms->reserve(res.gl_plain_uniforms.size());

            for (const auto& u : res.gl_plain_uniforms) {
                Metal::WEPlainUniform pu;
                pu.name = u.name;
                const auto& t = comp.get_type(u.type_id);
                pu.kind = mapPlainKind(t);
                pu.byteSize = kindByteSize(pu.kind);
                pu.builtinSlot = builtinSlotForName(pu.name);
                pu.textureResolutionSlot = textureResolutionSlotForBuiltin(pu.builtinSlot);
                pu.role = classifyPlainUniformRole(pu.name);
                if (const auto defIt = out.parsedUniformDefaults.find(pu.name);
                    defIt != out.parsedUniformDefaults.end()) {
                    pu.hasDefaultValues = true;
                    pu.defaultValues = defIt->second;
                }

                // Account for arrays.  SPIRV-Cross emits MSL arrays
                // (spvUnsafeArray<T, N>) with TIGHT packing — i.e. the
                // array's byte length is element_count * element_size.
                // The g_Bones case is handled specially because it's a
                // mat4x3 array where each element uses std140-style
                // vec4-padded columns (64 bytes rather than 48).
                if (pu.name == "g_Bones" || pu.name == "g_PreviousBones") {
                    const uint32_t arraySize = t.array.empty() ? 1 : t.array[0];
                    // mat4x3 in Metal std140: 4 columns × vec4-padded = 64 bytes per element.
                    pu.byteSize = arraySize * 64;
                } else if (!t.array.empty()) {
                    // Generic array: element_count * element_stride.
                    // For float/vec2/vec4/mat4, kindByteSize already
                    // returns the element stride in tight layout.  For
                    // Vec3 we deliberately bump to 16 (alignment), so
                    // that's fine for array striding too.
                    uint32_t arrayTotal = 1;
                    for (uint32_t dim : t.array) {
                        if (dim > 0) arrayTotal *= dim;
                    }
                    if (arrayTotal > 0 && pu.byteSize > 0) {
                        pu.byteSize *= arrayTotal;
                    }
                }

                uint32_t idx = uint32_t(-1);
                if (!activeMslBufferBindings.empty()) {
                    const auto activeIt = activeMslBufferBindings.find(u.name);
                    if (activeIt == activeMslBufferBindings.end()) {
                        // SPIRV-Cross keeps some declared-but-optimized-out
                        // plain uniforms in get_shader_resources().  Binding
                        // those stale entries can overwrite an active MSL
                        // buffer slot with the wrong byte length, which Metal
                        // validation reports at draw time.
                        continue;
                    }
                    idx = activeIt->second;
                } else if (const auto assignedByNameIt = plainUniformBufferBindingsByName.find(u.name);
                           assignedByNameIt != plainUniformBufferBindingsByName.end()) {
                    idx = assignedByNameIt->second;
                } else {
                    const auto assignedIt = plainUniformBufferBindings.find(u.id);
                    idx = (assignedIt != plainUniformBufferBindings.end())
                              ? assignedIt->second
                              : comp.get_automatic_msl_resource_binding(u.id);
                }
                if (idx == uint32_t(-1)) continue;
                pu.mslBufferIndex = idx;

                // Record g_Bones buffer info for the renderer.
                // The auto-assigned buffer index may conflict with the vertex
                // buffer (index 0).  We remap it to index 2 via add_msl_resource_binding
                // before compile(), but for gl_plain_uniforms we must also force
                // the binding manually because get_automatic_msl_resource_binding
                // reports the pre-remap value.
                if (pu.name == "g_Bones" && stage == spv::ExecutionModelVertex) {
                    // Force g_Bones to a high buffer index to avoid conflicts.
                    const uint32_t bonesIdx = 10;
                    spirv_cross::MSLResourceBinding rb;
                    rb.stage = stage;
                    rb.desc_set = comp.get_decoration(u.id, spv::DecorationDescriptorSet);
                    rb.binding = comp.get_decoration(u.id, spv::DecorationBinding);
                    rb.msl_buffer = bonesIdx;
                    comp.add_msl_resource_binding(rb);
                    pu.mslBufferIndex = bonesIdx;
                    out.bonesBufferIndex = (int32_t)bonesIdx;
                    out.bonesBufferSize = pu.byteSize;
                } else if (pu.name == "g_PreviousBones" && stage == spv::ExecutionModelVertex) {
                    const uint32_t prevBonesIdx = 11;
                    spirv_cross::MSLResourceBinding rb;
                    rb.stage = stage;
                    rb.desc_set = comp.get_decoration(u.id, spv::DecorationDescriptorSet);
                    rb.binding = comp.get_decoration(u.id, spv::DecorationBinding);
                    rb.msl_buffer = prevBonesIdx;
                    comp.add_msl_resource_binding(rb);
                    pu.mslBufferIndex = prevBonesIdx;
                    out.previousBonesBufferIndex = (int32_t)prevBonesIdx;
                    out.previousBonesBufferSize = pu.byteSize;
                }

                // If we couldn't infer size, still bind 4 bytes to satisfy validation.
                if (pu.byteSize == 0) pu.byteSize = 4;
                outPlainUniforms->push_back(std::move(pu));
            }
        }
        return compileMSL(m_device, msl, mathVariant, outNsErr);
    };

    NSError* vsErr = nil;
    NSError* fsErr = nil;

    std::string vsMsl;
    std::string fsMsl;

    // Reserve buffer index 0 for vertex buffer; put VS uniforms at 1, FS uniforms at 0.
    out.vsLib = buildMSLForStage(*vsSpv, spv::ExecutionModelVertex, "we_vs", 1, &out.vsUniforms, &out.vsPlainUniforms, nullptr, &out.vertexInputs, &vsMsl, &vsErr);
    out.fsLib = buildMSLForStage(*fsSpv, spv::ExecutionModelFragment, "we_fs", 0, &out.fsUniforms, &out.fsPlainUniforms, &out.fsTextureBindings, nullptr, &fsMsl, &fsErr);

    // Framebuffer fetch: post-process FSL MSL to replace texture 0 sampling with [[color(0)]].
    if (framebufferFetchTexSlot >= 0 && out.fsLib && !fsMsl.empty()) {
        std::string patchedMsl = applyFramebufferFetchPatch(fsMsl, framebufferFetchTexSlot);
        if (patchedMsl != fsMsl) {
            fsMsl = std::move(patchedMsl);
            NSError* recompErr = nil;
            out.fsLib = compileMSL(m_device, fsMsl, mathVariant, &recompErr);
            if (!out.fsLib) {
                out.ok = false;
                out.error = std::string("FB-fetch MSL recompile failed: ") + (recompErr ? [[recompErr localizedDescription] UTF8String] : "(nil)");
                dumpTextIfEnabled(std::string("msl_fs_fbfetch_fail_") + shaderBase + "_" + makeDefinesKey(combos), fsMsl);
                return out;
            }
            fsErr = nil;
            // Remove the FB-fetched texture from binding list; it's now read via [[color(0)]].
            out.fsTextureBindings.erase(
                std::remove(out.fsTextureBindings.begin(), out.fsTextureBindings.end(), (uint8_t)framebufferFetchTexSlot),
                out.fsTextureBindings.end());
            sLog.out("[WE] FB-fetch patched shader=", shaderBase, " texSlot=", (int)framebufferFetchTexSlot);
        } else {
            sLog.out("[WE] FB-fetch patch failed (no match) shader=", shaderBase, " texSlot=", (int)framebufferFetchTexSlot);
        }
    }

    if (!out.vsLib) {
        out.ok = false;
        out.error = std::string("Metal compile VS failed: ") + (vsErr ? [[vsErr localizedDescription] UTF8String] : "(nil)");
        dumpTextIfEnabled(std::string("msl_vs_fail_") + shaderBase + "_" + makeDefinesKey(combos), vsMsl);
        return out;
    }
    if (!out.fsLib) {
        out.ok = false;
        out.error = std::string("Metal compile FS failed: ") + (fsErr ? [[fsErr localizedDescription] UTF8String] : "(nil)");
        dumpTextIfEnabled(std::string("msl_fs_fail_") + shaderBase + "_" + makeDefinesKey(combos), fsMsl);
        return out;
    }

    // Sampler metadata describes the source shader before specialization,
    // while fsTextureBindings comes from the compiled fragment stage after
    // combo folding and dead-code elimination. Defaults for slots absent from
    // that reflected interface can never be sampled or bound, so retaining
    // them only materializes dead file/RT resources (generic4's disabled
    // _alias_lightCookie otherwise creates a full-resolution shadow RT).
    // Keep the conservative legacy list if reflection returned no bindings.
    if (envFlag("SCENE_WE_SKIP_UNUSED_SAMPLER_DEFAULTS", true) &&
        !out.fsTextureBindings.empty()) {
        std::erase_if(out.parsedSamplerDefaults, [&](const WESamplerDefault& def) {
            return std::find(out.fsTextureBindings.begin(),
                             out.fsTextureBindings.end(),
                             def.slot) == out.fsTextureBindings.end();
        });
    }
    attachMaterialUniformTargets(out);

    id<MTLFunction> vsFn = [out.vsLib newFunctionWithName:@"we_vs"];
    id<MTLFunction> fsFn = [out.fsLib newFunctionWithName:@"we_fs"];

    if (!vsFn || !fsFn) {
        out.ok = false;
        out.error = "Failed to get MTLFunction we_vs/we_fs";
        return out;
    }

    // Choose a vertex buffer index that won't collide with shader uniform [[buffer(n)]].
    {
        std::vector<bool> used(32, false);
        if (out.vsUniforms.byteSize > 0 && out.vsUniforms.mslBufferIndex < used.size()) {
            used[out.vsUniforms.mslBufferIndex] = true;
        }
        for (const auto& pu : out.vsPlainUniforms) {
            if (pu.mslBufferIndex < used.size()) used[pu.mslBufferIndex] = true;
        }

        // Use any remaining legal Metal buffer slot. Some workshop shaders
        // expand into enough plain uniforms that 0..19 are fully occupied.
        // We still avoid collisions with all reflected uniform buffers above.
        int chosen = -1;
        for (int idx = 30; idx >= 0; --idx) {
            if (!used[(size_t)idx]) {
                chosen = idx;
                break;
            }
        }
        if (chosen < 0) {
            out.ok = false;
            out.error = "No free vertex buffer index available";
            return out;
        }
        out.vertexBufferIndex = (uint32_t)chosen;
        used[(size_t)chosen] = true;

        const bool needsParticleMotionStream =
            shaderBase == "genericparticle" &&
            std::any_of(out.vertexInputs.begin(), out.vertexInputs.end(),
                        [](const WEVertexInput& input) {
                            return input.name == "a_TemporalMotionPixels";
                        });
        if (needsParticleMotionStream) {
            int motionChosen = -1;
            for (int idx = 30; idx >= 0; --idx) {
                if (!used[(size_t)idx]) {
                    motionChosen = idx;
                    break;
                }
            }
            if (motionChosen < 0) {
                out.ok = false;
                out.error = "No free particle motion vertex buffer index available";
                return out;
            }
            out.particleMotionVertexBufferIndex =
                static_cast<uint32_t>(motionChosen);
        }
    }

    MTLVertexDescriptor* vd = [[MTLVertexDescriptor alloc] init];
    if (shaderBase == "genericropeparticle") {
        // Rope-particle layout: startPos+size(4) + endPos+trailLen(4)
        //   + CP0+trailPos(4) + CP1+sizeEnd(4) + colorEnd(4) + uvs(2) + colorStart(4)
        //   = 26 floats.  Must match ParticleRopeVertex exactly.
        const uint32_t strideFloats = 26;
        auto offsetForName = [](const std::string& name) -> std::optional<uint32_t> {
            if (name == "a_PositionVec4") return 0u;
            if (name == "a_TexCoordVec4") return 4u;
            if (name == "a_TexCoordVec4C1") return 8u;
            if (name == "a_TexCoordVec4C2") return 12u;
            if (name == "a_TexCoordVec4C3") return 16u;
            if (name == "a_TexCoordC4") return 20u;
            if (name == "a_Color") return 22u;
            return std::nullopt;
        };
        auto defaultLocationForName = [](const std::string& name) -> std::optional<uint32_t> {
            if (name == "a_PositionVec4") return 0u;
            if (name == "a_TexCoordVec4") return 1u;
            if (name == "a_TexCoordVec4C1") return 2u;
            if (name == "a_TexCoordVec4C2") return 3u;
            if (name == "a_TexCoordVec4C3") return 4u;
            if (name == "a_TexCoordC4") return 5u;
            if (name == "a_Color") return 6u;
            return std::nullopt;
        };

        std::unordered_map<std::string, uint32_t> reflected;
        for (const auto& vi : out.vertexInputs) {
            reflected[vi.name] = vi.location;
        }

        const std::string names[] = {
            "a_PositionVec4",
            "a_TexCoordVec4",
            "a_TexCoordVec4C1",
            "a_TexCoordVec4C2",
            "a_TexCoordVec4C3",
            "a_TexCoordC4",
            "a_Color",
        };
        for (const auto& name : names) {
            const auto off = offsetForName(name);
            if (!off.has_value()) continue;
            uint32_t loc = 0;
            if (auto it = reflected.find(name); it != reflected.end()) {
                loc = it->second;
            } else if (auto def = defaultLocationForName(name); def.has_value()) {
                loc = *def;
            } else {
                continue;
            }

            MTLVertexFormat fmt = MTLVertexFormatFloat;
            if (name == "a_TexCoordC4") fmt = MTLVertexFormatFloat2;
            else fmt = MTLVertexFormatFloat4;

            vd.attributes[loc].format = fmt;
            vd.attributes[loc].offset = sizeof(float) * (*off);
            vd.attributes[loc].bufferIndex = out.vertexBufferIndex;
        }

        vd.layouts[out.vertexBufferIndex].stride = sizeof(float) * strideFloats;
        vd.layouts[out.vertexBufferIndex].stepFunction = MTLVertexStepFunctionPerVertex;
        vd.layouts[out.vertexBufferIndex].stepRate = 1;
    } else if (shaderBase == "genericparticle") {
        // Particle vertex layout: pos(3) + tex0(4) + color(4) + vel/life(4) + rotXY(2) = 17 floats.
        const uint32_t strideFloats = 17;
        auto offsetForName = [](const std::string& name) -> std::optional<uint32_t> {
            if (name == "a_Position") return 0u;
            if (name == "a_TexCoordVec4") return 3u;
            if (name == "a_Color") return 7u;
            if (name == "a_TexCoordVec4C1") return 11u;
            if (name == "a_TexCoordC2") return 15u;
            return std::nullopt;
        };
        auto defaultLocationForName = [](const std::string& name) -> std::optional<uint32_t> {
            if (name == "a_Position") return 0u;
            if (name == "a_TexCoordVec4") return 1u;
            if (name == "a_Color") return 2u;
            if (name == "a_TexCoordVec4C1") return 3u;
            if (name == "a_TexCoordC2") return 4u;
            if (name == "a_TemporalMotionPixels") return 5u;
            return std::nullopt;
        };

        std::unordered_map<std::string, uint32_t> reflected;
        for (const auto& vi : out.vertexInputs) {
            reflected[vi.name] = vi.location;
        }

        const std::string names[] = {
            "a_Position",
            "a_TexCoordVec4",
            "a_Color",
            "a_TexCoordVec4C1",
            "a_TexCoordC2",
            "a_TemporalMotionPixels",
        };
        for (const auto& name : names) {
            const auto off = offsetForName(name);
            const bool separateMotionAttribute =
                name == "a_TemporalMotionPixels";
            if (!off.has_value() && !separateMotionAttribute) continue;
            if (separateMotionAttribute &&
                out.particleMotionVertexBufferIndex == UINT32_MAX) {
                continue;
            }
            uint32_t loc = 0;
            if (auto it = reflected.find(name); it != reflected.end()) {
                loc = it->second;
            } else if (auto def = defaultLocationForName(name); def.has_value()) {
                loc = *def;
            } else {
                continue;
            }

            MTLVertexFormat fmt = MTLVertexFormatFloat;
            if (name == "a_Position") fmt = MTLVertexFormatFloat3;
            else if (name == "a_TexCoordC2") fmt = MTLVertexFormatFloat2;
            else fmt = MTLVertexFormatFloat4;

            vd.attributes[loc].format = fmt;
            if (name == "a_TemporalMotionPixels") {
                vd.attributes[loc].format = MTLVertexFormatFloat2;
                vd.attributes[loc].offset = 0;
                vd.attributes[loc].bufferIndex =
                    out.particleMotionVertexBufferIndex;
            } else {
                vd.attributes[loc].offset = sizeof(float) * (*off);
                vd.attributes[loc].bufferIndex = out.vertexBufferIndex;
            }
        }

        vd.layouts[out.vertexBufferIndex].stride = sizeof(float) * strideFloats;
        vd.layouts[out.vertexBufferIndex].stepFunction = MTLVertexStepFunctionPerVertex;
        vd.layouts[out.vertexBufferIndex].stepRate = 1;
        if (out.particleMotionVertexBufferIndex != UINT32_MAX) {
            vd.layouts[out.particleMotionVertexBufferIndex].stride =
                sizeof(float) * 2;
            vd.layouts[out.particleMotionVertexBufferIndex].stepFunction =
                MTLVertexStepFunctionPerVertex;
            vd.layouts[out.particleMotionVertexBufferIndex].stepRate = 1;
        }
    } else {
        // Default vertex layout: float3 position + float2 texcoord in one buffer.
        // When SKINNING is enabled, also includes uvec4 blend indices + vec4 blend weights.
        auto findLocation = [&](const std::string& name, uint32_t fallback) -> uint32_t {
            for (const auto& vi : out.vertexInputs) {
                if (vi.name == name) return vi.location;
            }
            return fallback;
        };
        auto hasVertexInput = [&](const std::string& name) -> bool {
            for (const auto& vi : out.vertexInputs) {
                if (vi.name == name) return true;
            }
            return false;
        };
        const uint32_t posLoc = findLocation("a_Position", 0);
        const uint32_t uvLoc = findLocation("a_TexCoord", 1);

        const bool hasSkinning = (combos.count("SKINNING") && combos.at("SKINNING") != 0);
        const bool hasDirectModelLayout =
            (combos.count(kWEDirectModelVertexLayoutCombo) &&
             combos.at(kWEDirectModelVertexLayoutCombo) != 0);
        const bool hasModelNormals = !hasSkinning && hasVertexInput("a_Normal");

        vd.attributes[posLoc].format = MTLVertexFormatFloat3;
        vd.attributes[posLoc].offset = 0;
        vd.attributes[posLoc].bufferIndex = out.vertexBufferIndex;

        if (hasSkinning) {
            vd.attributes[uvLoc].format = MTLVertexFormatFloat2;
            vd.attributes[uvLoc].offset = sizeof(float) * 3;
            vd.attributes[uvLoc].bufferIndex = out.vertexBufferIndex;
            // Layout: float3 pos + float2 uv + uint4 blendIndices + float4 blendWeights
            const uint32_t blendIdxLoc = findLocation("a_BlendIndices", 2);
            const uint32_t blendWtLoc  = findLocation("a_BlendWeights", 3);
            vd.attributes[blendIdxLoc].format = MTLVertexFormatUInt4;
            vd.attributes[blendIdxLoc].offset = sizeof(float) * 5;
            vd.attributes[blendIdxLoc].bufferIndex = out.vertexBufferIndex;
            vd.attributes[blendWtLoc].format = MTLVertexFormatFloat4;
            vd.attributes[blendWtLoc].offset = sizeof(float) * 5 + sizeof(uint32_t) * 4;
            vd.attributes[blendWtLoc].bufferIndex = out.vertexBufferIndex;
            // float3 + float2 + uint4 + float4 = 5*4 + 4*4 + 4*4 = 52 bytes
            vd.layouts[out.vertexBufferIndex].stride = sizeof(float) * 5 + sizeof(uint32_t) * 4 + sizeof(float) * 4;
        } else if (hasDirectModelLayout) {
            if (hasVertexInput("a_Normal")) {
                const uint32_t normalLoc = findLocation("a_Normal", 2);
                vd.attributes[normalLoc].format = MTLVertexFormatFloat3;
                vd.attributes[normalLoc].offset = sizeof(float) * 3;
                vd.attributes[normalLoc].bufferIndex = out.vertexBufferIndex;
            }
            if (hasVertexInput("a_Tangent4")) {
                const uint32_t tangentLoc = findLocation("a_Tangent4", 3);
                vd.attributes[tangentLoc].format = MTLVertexFormatFloat4;
                vd.attributes[tangentLoc].offset = sizeof(float) * 6;
                vd.attributes[tangentLoc].bufferIndex = out.vertexBufferIndex;
            }
            if (hasVertexInput("a_TexCoord")) {
                vd.attributes[uvLoc].format = MTLVertexFormatFloat2;
                vd.attributes[uvLoc].offset = sizeof(float) * 10;
                vd.attributes[uvLoc].bufferIndex = out.vertexBufferIndex;
            }
            // SceneModelVertex: float3 position + float3 normal + float4 tangent + float2 uv.
            vd.layouts[out.vertexBufferIndex].stride = sizeof(float) * 12;
        } else if (hasModelNormals) {
            const uint32_t normalLoc = findLocation("a_Normal", 2);
            vd.attributes[normalLoc].format = MTLVertexFormatFloat3;
            vd.attributes[normalLoc].offset = sizeof(float) * 3;
            vd.attributes[normalLoc].bufferIndex = out.vertexBufferIndex;
            vd.attributes[uvLoc].format = MTLVertexFormatFloat2;
            vd.attributes[uvLoc].offset = sizeof(float) * 6;
            vd.attributes[uvLoc].bufferIndex = out.vertexBufferIndex;
            vd.layouts[out.vertexBufferIndex].stride = sizeof(float) * 8;
        } else {
            vd.attributes[uvLoc].format = MTLVertexFormatFloat2;
            vd.attributes[uvLoc].offset = sizeof(float) * 3;
            vd.attributes[uvLoc].bufferIndex = out.vertexBufferIndex;
            vd.layouts[out.vertexBufferIndex].stride = sizeof(float) * 5;
        }
        vd.layouts[out.vertexBufferIndex].stepFunction = MTLVertexStepFunctionPerVertex;
        vd.layouts[out.vertexBufferIndex].stepRate = 1;
    }

    MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
    desc.vertexFunction = vsFn;
    desc.fragmentFunction = fsFn;
    desc.vertexDescriptor = vd;
    desc.colorAttachments[0].pixelFormat = colorPixelFormat;
    desc.depthAttachmentPixelFormat = depthPixelFormat;
    applyBlendMode(desc.colorAttachments[0], blendMode);
    desc.colorAttachments[0].writeMask = writeMask;
    if (sampleCount > 1) {
        desc.rasterSampleCount = sampleCount;
    }
    if (hasMotionOutput) {
        // MRT variant — attachment 1 carries RG16Float motion vector
        // for MetalFX temporal/FI experiments. Runtime-injected shader
        // variants explicitly write [[color(1)]]. Unsupported shaders keep
        // writeMask=None so the PSO remains a harmless diagnostic variant.
        desc.colorAttachments[1].pixelFormat = MTLPixelFormatRG16Float;
        desc.colorAttachments[1].writeMask =
            out.writesMotionOutput ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
        desc.colorAttachments[1].blendingEnabled = NO;
    }
    if (hasMotionCoverageOutput) {
        desc.colorAttachments[2].pixelFormat = MTLPixelFormatR8Unorm;
        desc.colorAttachments[2].writeMask =
            out.writesMotionCoverageOutput ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
        desc.colorAttachments[2].blendingEnabled = NO;
    }

    if (m_archiveEnabled && m_binaryArchive) {
        desc.binaryArchives = @[m_binaryArchive];
    }

    NSError* psoErr = nil;
    out.pso = [m_device newRenderPipelineStateWithDescriptor:desc error:&psoErr];
    if (!out.pso) {
        out.ok = false;
        out.error = std::string("Failed to create WE pipeline: ") + (psoErr ? [[psoErr localizedDescription] UTF8String] : "(nil)");
        dumpTextIfEnabled(std::string("msl_vs_psofail_") + shaderBase + "_" + makeDefinesKey(combos), vsMsl);
        dumpTextIfEnabled(std::string("msl_fs_psofail_") + shaderBase + "_" + makeDefinesKey(combos), fsMsl);
        return out;
    }

    if (m_archiveEnabled && m_binaryArchive) {
        // Archive is opt-in (SCENE_PSO_ARCHIVE=1); when on, always record
        // every PSO so the archive is comprehensive for the next launch.
        NSError* addErr = nil;
        if ([m_binaryArchive addRenderPipelineFunctionsWithDescriptor:desc error:&addErr]) {
            m_archiveDirty = true;
        }
    }

    out.ok = true;
    return out;
}

const WEPipeline* WEEffectPipelineCache::get(const std::string& shaderBase,
                                            const std::map<std::string, int>& combos,
                                            WallpaperEngine::Assets::AssetLocator& assets,
                                            MTLPixelFormat colorPixelFormat,
                                            uint8_t blendMode,
                                            std::optional<MTLColorWriteMask> writeMask,
                                            int8_t framebufferFetchTexSlot,
                                            uint8_t sampleCount,
                                            bool hasMotionOutput,
                                            bool hasMotionCoverageOutput,
                                            const void* stableCombosKey,
                                            MTLPixelFormat depthPixelFormat) {
    // Cache shader sources + hash to avoid per-frame file I/O and hashing.
    auto srcIt = m_shaderSourceCache.find(shaderBase);
    if (srcIt == m_shaderSourceCache.end()) {
        ShaderSourceEntry entry;
        try {
            entry.vsRaw = assets.vertexShader(shaderBase);
            entry.fsRaw = assets.fragmentShader(shaderBase);
        } catch (const std::exception& e) {
            static std::unordered_set<std::string> s_loggedLoadFailures;
            if (s_loggedLoadFailures.insert(shaderBase).second) {
                sLog.error("[WE] shader source load failed base=", shaderBase,
                           " err=", e.what());
            }
            static WEPipeline s_failedLoadPipeline = [] {
                WEPipeline p;
                p.ok = false;
                p.error = "Failed to load shader sources via AssetLocator";
                return p;
            }();
            return &s_failedLoadPipeline;
        } catch (...) {
            static std::unordered_set<std::string> s_loggedLoadFailures2;
            if (s_loggedLoadFailures2.insert(shaderBase).second) {
                sLog.error("[WE] shader source load failed base=", shaderBase,
                           " err=(unknown)");
            }
            static WEPipeline s_failedLoadPipeline = [] {
                WEPipeline p;
                p.ok = false;
                p.error = "Failed to load shader sources via AssetLocator";
                return p;
            }();
            return &s_failedLoadPipeline;
        }
        entry.sourceHash = fnv1a64Bytes(entry.vsRaw);
        entry.sourceHash = fnv1a64Bytes(entry.fsRaw, entry.sourceHash);
        srcIt = m_shaderSourceCache.emplace(shaderBase, std::move(entry)).first;
    }
    const ShaderSourceEntry& src = srcIt->second;

    // The experiment combo must participate in every cache layer.  Applying
    // it only inside compilePipeline would let the normal hot/disk key return a
    // baseline PSO before compilation sees the override.
    struct ExperimentComboOverride {
        std::string name;
        int value = 0;
        bool valid = false;
    };
    static const ExperimentComboOverride experimentCombo = [] {
        ExperimentComboOverride result;
        const char* raw = std::getenv("SCENE_EFFECT_EXPERIMENT_COMBO");
        if (!raw || !raw[0]) return result;
        const std::string text(raw);
        const size_t equals = text.find('=');
        if (equals == std::string::npos || equals == 0 || equals + 1 >= text.size()) {
            return result;
        }
        char* end = nullptr;
        const long parsed = std::strtol(text.c_str() + equals + 1, &end, 10);
        if (!end || *end != '\0') return result;
        result.name = text.substr(0, equals);
        result.value = (int)parsed;
        result.valid = true;
        return result;
    }();
    std::optional<std::map<std::string, int>> experimentCombos;
    const std::map<std::string, int>* effectiveCombos = &combos;
    const void* effectiveStableCombosKey = stableCombosKey;
    if (experimentCombo.valid && !combos.contains(experimentCombo.name)) {
        const auto declared = parseComboDefaults(src.vsRaw + "\n" + src.fsRaw);
        if (declared.contains(experimentCombo.name)) {
            experimentCombos = combos;
            (*experimentCombos)[experimentCombo.name] = experimentCombo.value;
            effectiveCombos = &*experimentCombos;
            // The caller's pointer identifies its authored map, not the
            // process-level override variant.
            effectiveStableCombosKey = nullptr;
        }
    }
    const auto& cacheCombos = *effectiveCombos;

    const uint8_t effectiveWriteMask = (uint8_t)writeMask.value_or(0xF);
    const uint32_t effectivePixelFormat = (uint32_t)colorPixelFormat;
    const uint32_t effectiveDepthPixelFormat = (uint32_t)depthPixelFormat;
    const ShaderMathVariant mathVariant = requestedShaderMathVariant(shaderBase);
    if (effectiveStableCombosKey) {
        for (const auto& hot : m_hotPipelineLookups) {
            if (hot.pipeline &&
                hot.stableCombosKey == effectiveStableCombosKey &&
                hot.sourceHash == src.sourceHash &&
                hot.colorPixelFormat == effectivePixelFormat &&
                hot.blendMode == blendMode &&
                hot.writeMask == effectiveWriteMask &&
                hot.framebufferFetchTexSlot == framebufferFetchTexSlot &&
                hot.sampleCount == sampleCount &&
                hot.hasMotionOutput == hasMotionOutput &&
                hot.hasMotionCoverageOutput == hasMotionCoverageOutput &&
                hot.depthPixelFormat == effectiveDepthPixelFormat &&
                hot.mathVariant == mathVariant &&
                hot.shaderBase == shaderBase) {
                return hot.pipeline;
            }
        }
    }
    const uint64_t combosHash = hashComboMap(cacheCombos);
    for (const auto& hot : m_hotPipelineLookups) {
        if (hot.pipeline &&
            hot.sourceHash == src.sourceHash &&
            hot.colorPixelFormat == effectivePixelFormat &&
            hot.blendMode == blendMode &&
            hot.writeMask == effectiveWriteMask &&
            hot.framebufferFetchTexSlot == framebufferFetchTexSlot &&
            hot.sampleCount == sampleCount &&
            hot.hasMotionOutput == hasMotionOutput &&
            hot.hasMotionCoverageOutput == hasMotionCoverageOutput &&
            hot.depthPixelFormat == effectiveDepthPixelFormat &&
            hot.mathVariant == mathVariant &&
            hot.combosHash == combosHash &&
            hot.shaderBase == shaderBase &&
            hot.combos == cacheCombos) {
            return hot.pipeline;
        }
    }

    auto rememberHotLookup = [&](const WEPipeline* pipeline) {
        if (!pipeline) return;
        HotPipelineLookup hot;
        hot.shaderBase = shaderBase;
        hot.combos = cacheCombos;
        hot.combosHash = combosHash;
        hot.sourceHash = src.sourceHash;
        hot.colorPixelFormat = effectivePixelFormat;
        hot.blendMode = blendMode;
        hot.writeMask = effectiveWriteMask;
        hot.framebufferFetchTexSlot = framebufferFetchTexSlot;
        hot.sampleCount = sampleCount;
        hot.hasMotionOutput = hasMotionOutput;
        hot.hasMotionCoverageOutput = hasMotionCoverageOutput;
        hot.depthPixelFormat = effectiveDepthPixelFormat;
        hot.mathVariant = mathVariant;
        hot.stableCombosKey = effectiveStableCombosKey;
        hot.pipeline = pipeline;
        static constexpr size_t kMaxHotLookups = 96;
        if (m_hotPipelineLookups.size() < kMaxHotLookups) {
            m_hotPipelineLookups.emplace_back(std::move(hot));
        } else {
            m_hotPipelineLookups[m_nextHotPipelineLookup] = std::move(hot);
            m_nextHotPipelineLookup = (m_nextHotPipelineLookup + 1) % kMaxHotLookups;
        }
    };

    Key key{shaderBase, makeDefinesKey(cacheCombos), src.sourceHash, effectivePixelFormat,
            blendMode, effectiveWriteMask, framebufferFetchTexSlot, sampleCount,
            hasMotionOutput, hasMotionCoverageOutput, effectiveDepthPixelFormat,
            mathVariant};
    auto it = m_cache.find(key);
    if (it != m_cache.end()) {
        rememberHotLookup(&it->second);
        return &it->second;
    }

    WEPipeline p;
    try {
        p = compilePipeline(shaderBase, cacheCombos, src.vsRaw, src.fsRaw, assets,
                            colorPixelFormat, blendMode, (MTLColorWriteMask)key.writeMask,
                            framebufferFetchTexSlot, sampleCount, hasMotionOutput,
                            hasMotionCoverageOutput, depthPixelFormat, mathVariant);
    } catch (const std::exception& e) {
        sLog.error("[WE] compilePipeline threw base=", shaderBase, " err=", e.what());
        p.ok = false;
        p.error = std::string("compilePipeline exception: ") + e.what();
    } catch (...) {
        sLog.error("[WE] compilePipeline threw base=", shaderBase, " err=(unknown)");
        p.ok = false;
        p.error = "compilePipeline exception: unknown";
    }
    auto [insIt, _] = m_cache.emplace(std::move(key), std::move(p));
    if (!insIt->second.ok) {
        sLog.error("[WE] shader compile failed base=", shaderBase, " combos=", insIt->first.definesKey, " err=", insIt->second.error);
    } else {
        sLog.out("[WE] shader compiled base=", shaderBase,
                 " math=", shaderMathVariantName(mathVariant),
                 " combos=", insIt->first.definesKey,
                 framebufferFetchTexSlot >= 0 ? " [FB-fetch]" : "");
    }
    rememberHotLookup(&insIt->second);
    return &insIt->second;
}

// ---------------------------------------------------------------------------
// Framebuffer fetch eligibility analysis
// ---------------------------------------------------------------------------

bool WEEffectPipelineCache::analyzeFramebufferFetchEligibility(
        const std::string& fsSource,
        WallpaperEngine::Assets::AssetLocator& assets) {
    // Expand includes so we see the full source.
    std::string src = expandIncludes(fsSource, assets);

    // Strip the uniform declaration — we only care about sampling usage.
    {
        const std::string decl = "uniform sampler2D g_Texture0";
        size_t pos = src.find(decl);
        if (pos != std::string::npos) {
            size_t eol = src.find('\n', pos);
            if (eol != std::string::npos) {
                src.erase(pos, eol - pos + 1);
            }
        }
    }

    // Check if g_Texture0 appears at all.
    if (src.find("g_Texture0") == std::string::npos) {
        // Shader doesn't use texture 0 — not useful for FB-fetch (nothing to replace).
        return false;
    }

    // Find all occurrences of g_Texture0.  Each must be part of
    // texSample2D(g_Texture0, v_TexCoord.xy) — exactly pass-through UV.
    const std::string needle = "g_Texture0";
    size_t pos = 0;
    int totalRefs = 0;
    int eligibleRefs = 0;
    while ((pos = src.find(needle, pos)) != std::string::npos) {
        // Skip if it's part of a longer name (e.g., g_Texture0Resolution, g_Texture0Smplr).
        if (pos + needle.size() < src.size()) {
            char next = src[pos + needle.size()];
            if (std::isalnum(next) || next == '_') {
                pos += needle.size();
                continue;
            }
        }
        totalRefs++;

        // Check backward for "texSample2D(" pattern.
        // Look for the opening function call before g_Texture0.
        // Pattern: texSample2D(g_Texture0, v_TexCoord.xy)
        bool isEligible = false;
        size_t scanBack = pos;
        // Skip whitespace backward
        while (scanBack > 0 && (src[scanBack - 1] == ' ' || src[scanBack - 1] == '\t')) scanBack--;
        // Should be '('
        if (scanBack > 0 && src[scanBack - 1] == '(') {
            scanBack--;
            // Skip whitespace
            while (scanBack > 0 && (src[scanBack - 1] == ' ' || src[scanBack - 1] == '\t')) scanBack--;
            // Check for "texSample2D" or "WE_texSample2D"
            const char* patterns[] = {"texSample2D", "WE_texSample2D"};
            for (const char* pat : patterns) {
                size_t plen = std::strlen(pat);
                if (scanBack >= plen && src.substr(scanBack - plen, plen) == pat) {
                    // Now check the UV argument: after g_Texture0 + comma + whitespace,
                    // it should be "v_TexCoord.xy)"
                    size_t after = pos + needle.size();
                    // Skip whitespace
                    while (after < src.size() && (src[after] == ' ' || src[after] == '\t')) after++;
                    // Expect ','
                    if (after < src.size() && src[after] == ',') {
                        after++;
                        while (after < src.size() && (src[after] == ' ' || src[after] == '\t')) after++;
                        const std::string uvPattern = "v_TexCoord.xy";
                        if (after + uvPattern.size() <= src.size() &&
                            src.substr(after, uvPattern.size()) == uvPattern) {
                            size_t afterUV = after + uvPattern.size();
                            while (afterUV < src.size() && (src[afterUV] == ' ' || src[afterUV] == '\t')) afterUV++;
                            if (afterUV < src.size() && src[afterUV] == ')') {
                                isEligible = true;
                            }
                        }
                    }
                    break;
                }
            }
        }

        if (isEligible) eligibleRefs++;
        pos += needle.size();
    }

    // All references must be eligible, and there must be at least one.
    return totalRefs > 0 && eligibleRefs == totalRefs;
}

bool WEEffectPipelineCache::isFramebufferFetchEligible(
        const std::string& shaderBase,
        WallpaperEngine::Assets::AssetLocator& assets) {
    auto it = m_fbFetchEligibility.find(shaderBase);
    if (it != m_fbFetchEligibility.end()) return it->second;

    bool eligible = false;
    try {
        const std::string fsRaw = assets.fragmentShader(shaderBase);
        eligible = analyzeFramebufferFetchEligibility(fsRaw, assets);
    } catch (...) {
        eligible = false;
    }

    m_fbFetchEligibility[shaderBase] = eligible;
    if (eligible) {
        sLog.out("[WE] FB-fetch eligible: ", shaderBase);
    }
    return eligible;
}

// ---------------------------------------------------------------------------
// MSL post-processing for framebuffer fetch
// ---------------------------------------------------------------------------

std::string WEEffectPipelineCache::applyFramebufferFetchPatch(const std::string& msl, int texIndex) {
    std::string out = msl;

    const std::string texMarker = "[[texture(" + std::to_string(texIndex) + ")]]";
    const std::string smpMarker = "[[sampler(" + std::to_string(texIndex) + ")]]";

    // Step 1: Find the texture variable name from [[texture(N)]].
    // Pattern: "texture2d<float> VARNAME [[texture(N)]]"
    std::string texVar;
    {
        size_t mpos = out.find(texMarker);
        if (mpos == std::string::npos) return msl; // no match — bail
        // Scan backward from marker to find the variable name.
        size_t nameEnd = mpos;
        while (nameEnd > 0 && (out[nameEnd - 1] == ' ' || out[nameEnd - 1] == '\t')) nameEnd--;
        size_t nameStart = nameEnd;
        while (nameStart > 0 && (std::isalnum(out[nameStart - 1]) || out[nameStart - 1] == '_')) nameStart--;
        if (nameStart >= nameEnd) return msl;
        texVar = out.substr(nameStart, nameEnd - nameStart);
    }

    // Step 2: Find sampler variable — should be texVar + "Smplr"
    const std::string smpVar = texVar + "Smplr";

    // Step 3: Remove the texture2d + sampler function parameters from the fragment signature.
    auto removeParam = [&](const std::string& attrMarker) {
        size_t attrPos = out.find(attrMarker);
        if (attrPos == std::string::npos) return;
        size_t paramEnd = attrPos + attrMarker.size();
        size_t paramStart = attrPos;
        while (paramStart > 0 && out[paramStart - 1] != ',' && out[paramStart - 1] != '(') paramStart--;
        if (paramStart > 0 && out[paramStart - 1] == ',') {
            size_t eraseStart = paramStart - 1;
            out.erase(eraseStart, paramEnd - eraseStart);
        } else {
            size_t afterParam = paramEnd;
            while (afterParam < out.size() && (out[afterParam] == ' ' || out[afterParam] == '\t' || out[afterParam] == '\n')) afterParam++;
            if (afterParam < out.size() && out[afterParam] == ',') {
                afterParam++;
                while (afterParam < out.size() && (out[afterParam] == ' ' || out[afterParam] == '\t' || out[afterParam] == '\n')) afterParam++;
            }
            out.erase(paramStart, afterParam - paramStart);
        }
    };

    // Remove sampler first, then texture (order avoids position-shift issues)
    removeParam(smpMarker);
    removeParam(texMarker);

    // Step 4: Insert [[color(0)]] parameter right after [[stage_in]].
    {
        const std::string stageIn = "[[stage_in]]";
        size_t siPos = out.find(stageIn);
        if (siPos == std::string::npos) return msl;
        size_t insertPos = siPos + stageIn.size();
        out.insert(insertPos, ", float4 _fb_color [[color(0)]]");
    }

    // Step 5: Replace all WE_texSample2D(texVar, smpVar, ...) calls with _fb_color.
    {
        const std::string callPrefix = "WE_texSample2D(" + texVar + ", " + smpVar + ", ";
        size_t pos = 0;
        while ((pos = out.find(callPrefix, pos)) != std::string::npos) {
            size_t start = pos;
            size_t argsStart = pos + callPrefix.size();
            int depth = 1;
            size_t end = argsStart;
            while (end < out.size() && depth > 0) {
                if (out[end] == '(') depth++;
                else if (out[end] == ')') depth--;
                end++;
            }
            out.replace(start, end - start, "_fb_color");
            pos = start + 9; // strlen("_fb_color")
        }
    }

    return out;
}

} // namespace Metal
