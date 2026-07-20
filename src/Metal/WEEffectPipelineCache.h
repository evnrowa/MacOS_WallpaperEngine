#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

#include "WallpaperEngine/Assets/AssetLocator.h"

namespace Metal {

// Internal Metal-only blend override used when WE/D3D keeps straight-alpha
// additive factors for a pass even while the port runs most effects in premul
// mode. Numeric values 1..3 are WallpaperEngine::Data::Model::BlendingMode.
static constexpr uint8_t kWEBlendModeSrcAlphaAdditive = 4;
// Straight-alpha source composited into the renderer's premultiplied target.
// Used by block-compressed atlases that remain in their authored alpha domain.
static constexpr uint8_t kWEBlendModeStraightTranslucent = 5;

// Internal combo used only to select the Metal vertex descriptor for direct
// scene `.mdl` draws. It is not an authored Wallpaper Engine material combo.
static constexpr const char* kWEDirectModelVertexLayoutCombo = "WE_DIRECT_MODEL_VERTEX_LAYOUT";

// R9 profiling variants. Baseline preserves the current MTLCompileOptions
// behavior; Strict/Fast set fastMathEnabled explicitly. Selection is
// process-scoped and default-off via SCENE_SHADER_MATH_VARIANT.
enum class ShaderMathVariant : uint8_t {
    Baseline = 0,
    Strict = 1,
    Fast = 2,
};

const char* shaderMathVariantName(ShaderMathVariant variant);

struct WEUniformMember {
    enum class Kind : uint8_t {
        Float,
        Int,
        Bool,
        Vec2,
        Vec3,
        Vec4,
        Mat4,
        Unknown,
    };

    std::string name;
    Kind kind = Kind::Unknown;
    uint32_t offset = 0;
    uint32_t size = 0;
    // Parsed from uniform default comments at pipeline compile time.  Packed
    // UBO defaults are applied per draw, so caching them on reflected members
    // avoids repeated string-map lookups in the draw path.
    bool hasDefaultValues = false;
    std::vector<float> defaultValues;
};

// Enumerated index for hot-path builtin uniforms.  Each name is resolved
// against `memberIndices` exactly once during PSO load (see
// populateBuiltinIndices()) and cached into WEUniformLayout::builtinIndices,
// turning the per-draw `layout.find("g_Time")` style lookup into a single
// array access.  Order must match `kBuiltinSlotNames`.
enum class BuiltinSlot : uint8_t {
    g_Time,
    g_Frametime,
    g_Daytime,
    g_Brightness,
    g_UserAlpha,
    g_Alpha,
    g_Color,
    g_Color4,
    g_CompositeColor,
    g_LightAmbientColor,
    g_LightSkylightColor,
    g_LPoint_Color,
    g_LPoint_Origin,
    g_LSpot_Color,
    g_LSpot_Origin,
    g_LSpot_Direction,
    g_LTube_Color,
    g_LTube_OriginA,
    g_LTube_OriginB,
    g_LDirectional_Color,
    g_LDirectional_Direction,
    g_LFeature_ShadowProjection,
    g_LFeature_ShadowProjectionTransform,
    g_Texture6Texel,
    g_LightsPosition,
    g_LightsColorPremultiplied,
    g_LightsColorRadius,
    g_ModelViewProjectionMatrix,
    g_ModelViewProjectionMatrixInverse,
    g_ModelMatrix,
    g_ModelMatrixInverse,
    g_EffectTextureProjectionMatrix,
    g_EffectTextureProjectionMatrixInverse,
    g_ParallaxPosition,
    g_PointerPosition,
    g_PointerPositionLast,
    g_PointerState,
    g_Scale,
    g_Sensitivity,
    g_Center,
    g_Screen,
    g_ViewProjectionMatrix,
    g_TexelSize,
    g_TexelSizeHalf,
    g_Texture0Translation,
    g_Texture0Rotation,
    g_AudioSpectrum16Left,
    g_AudioSpectrum16Right,
    g_AudioSpectrum32Left,
    g_AudioSpectrum32Right,
    g_AudioSpectrum64Left,
    g_AudioSpectrum64Right,
    g_TextureResolution_0,
    g_TextureResolution_1,
    g_TextureResolution_2,
    g_TextureResolution_3,
    g_TextureResolution_4,
    g_TextureResolution_5,
    g_TextureResolution_6,
    g_TextureResolution_7,
    g_TextureResolution_8,
    g_TextureResolution_9,
    g_TextureResolution_10,
    g_TextureResolution_11,
    g_TextureResolution_12,
    g_TextureResolution_13,
    g_TextureResolution_14,
    g_TextureResolution_15,
    // Particle-specific builtins
    g_Overbright,
    g_CutoutStart,
    g_CutoutEnd,
    g_CutoutOpacity,
    g_OrientationUp,
    g_OrientationRight,
    g_OrientationForward,
    g_ViewUp,
    g_ViewRight,
    g_EyePosition,
    g_FogDistanceColor,
    g_FogDistanceParams,
    g_LightSunColor,
    g_LightSunDir,
    g_RefractAmount,
    g_RenderVar0,
    g_RenderVar1,
    g_MotionDeltaTime,
    Count,
};

extern const char* const kBuiltinSlotNames[(size_t)BuiltinSlot::Count];

struct WEUniformLayout {
    uint32_t mslBufferIndex = 0;
    uint32_t byteSize = 0;
    std::vector<WEUniformMember> members;
    std::unordered_map<std::string, uint32_t> memberIndices;
    std::vector<uint32_t> defaultMemberIndices;
    std::unordered_map<std::string, uint32_t> materialMemberIndices;
    // -1 = builtin not declared in this shader's layout.  Populated by
    // populateBuiltinIndices() after `members` and `memberIndices` are
    // finalized.  Default-init to all -1 (NOT 0) so a layout that never went
    // through populateBuiltinIndices() reports "no builtins" instead of
    // aliasing member 0 — matches the sentinel documented above.
    std::array<int32_t, (size_t)BuiltinSlot::Count> builtinIndices = []() {
        std::array<int32_t, (size_t)BuiltinSlot::Count> a{};
        a.fill(-1);
        return a;
    }();

    const WEUniformMember* find(const std::string& name) const;
    const WEUniformMember* findMaterial(const std::string& key) const {
        const auto it = materialMemberIndices.find(key);
        if (it == materialMemberIndices.end() || it->second >= members.size()) return nullptr;
        return &members[it->second];
    }
    const WEUniformMember* findBuiltin(BuiltinSlot slot) const {
        const int32_t idx = builtinIndices[(size_t)slot];
        // Guard BOTH ends like find() does.  builtinIndices default-inits to
        // 0 (not -1), so a layout that never went through
        // populateBuiltinIndices() (e.g. a program stage that was never
        // reflected — empty `members`) would otherwise return &members[0] and
        // index an empty vector -> libc++ hardened "vector[] index out of
        // bounds" abort on the render thread.  The upper-bound check makes
        // findBuiltin as safe as find() regardless of populate state.
        if (idx < 0 || (size_t)idx >= members.size()) return nullptr;
        return &members[(size_t)idx];
    }
};

// Walks kBuiltinSlotNames, populating layout.builtinIndices.  Idempotent.
void populateBuiltinIndices(WEUniformLayout& layout);

struct WEPlainUniform {
    enum class Role : uint8_t {
        None,
        Bones,
        PreviousBones,
        BonesAlpha,
        Strength,
        Amp,
        FlowAmp,
        AutoSwayPosition,
        AutoSwaySize,
    };

    std::string name;
    WEUniformMember::Kind kind = WEUniformMember::Kind::Unknown;
    uint32_t mslBufferIndex = 0;
    uint32_t byteSize = 0;
    BuiltinSlot builtinSlot = BuiltinSlot::Count;
    int8_t textureResolutionSlot = -1;
    Role role = Role::None;
    // Parsed from uniform default comments at pipeline compile time.  Plain
    // uniforms are written per draw, so keeping this on the reflected slot
    // avoids hot-path string map lookups and default-value parsing.
    bool hasDefaultValues = false;
    std::vector<float> defaultValues;
};

struct WEVertexInput {
    std::string name;
    uint32_t location = 0;
    uint32_t vecSize = 0;
};

struct WESamplerDefault {
    enum class Kind : uint8_t {
        Texture,
        White,
        Black,
        Transparent,
        RenderTarget,
    };

    uint8_t slot = 0;
    Kind kind = Kind::Texture;
    std::string name;
    std::string resolvedName;
    std::string normalizedName;
};

struct WEPipeline {
#ifdef __OBJC__
    id<MTLRenderPipelineState> pso = nil;
    id<MTLLibrary> vsLib = nil;
    id<MTLLibrary> fsLib = nil;
    MTLPixelFormat depthPixelFormat = MTLPixelFormatInvalid;
#endif
    WEUniformLayout vsUniforms;
    WEUniformLayout fsUniforms;
    std::vector<WEPlainUniform> vsPlainUniforms;
    std::vector<WEPlainUniform> fsPlainUniforms;

    // From shader comments: `uniform sampler2D g_TextureN; // {"default":"util/noise"}`
    // Key is uniform name (e.g. "g_Texture2"), value is texture name/path.
    std::map<std::string, std::string> samplerDefaults;
    // Draw-ready sampler defaults.  Slot parsing, util-texture classification,
    // render-target detection, and normalized debug names are fixed at PSO load.
    std::vector<WESamplerDefault> parsedSamplerDefaults;

    // From shader comments: `uniform float g_Speed; // {"material":"speed"}`
    // Key is material key (e.g. "speed"), value is uniform name (e.g. "g_Speed").
    std::map<std::string, std::string> materialUniformMap;
    std::unordered_map<std::string, uint32_t> vsMaterialPlainUniformIndices;
    std::unordered_map<std::string, uint32_t> fsMaterialPlainUniformIndices;

    // From shader comments: `{"material":"direction","conversion":"rad2deg"}`.
    // Key is material key, value is conversion name.
    std::map<std::string, std::string> materialUniformConversions;
    std::unordered_set<std::string> materialRad2DegKeys;

    // From shader comments: `uniform vec2 g_Scale; // {"default":"1 1"}`
    // Key is uniform name (e.g. "g_Scale"), value is default string.
    std::map<std::string, std::string> uniformDefaults;

    // Parsed numeric form of uniformDefaults.  This keeps draw-time UBO and
    // plain-uniform default writes from reparsing the same strings every frame.
    std::map<std::string, std::vector<float>> parsedUniformDefaults;
    bool hasDefaultGScale = false;
    bool hasDefaultGSensitivity = false;
    bool hasDefaultGCenter = false;

    // Vertex buffer index used for the fullscreen quad.
    uint32_t vertexBufferIndex = 0;
    // Optional second per-vertex stream used by the experimental sparse
    // particle motion provider. UINT32_MAX means the shader has no such
    // attribute and the ordinary one-buffer vertex layout is unchanged.
    uint32_t particleMotionVertexBufferIndex = UINT32_MAX;
    // Vertex inputs reflected from the vertex shader (for custom vertex layouts).
    std::vector<WEVertexInput> vertexInputs;
    // Fragment-stage texture bindings actually used by the shader (0..15).
    std::vector<uint8_t> fsTextureBindings;
    int8_t previousMotionTextureBinding = -1;
    // MSL buffer index for g_Bones uniform buffer (puppet skinning). -1 if not present.
    int32_t bonesBufferIndex = -1;
    uint32_t bonesBufferSize = 0;
    int32_t previousBonesBufferIndex = -1;
    uint32_t previousBonesBufferSize = 0;
    bool fragmentMayDiscard = false;
    bool temporalUnsafeWithoutMotion = false;
    bool writesMotionOutput = false;
    bool writesMotionCoverageOutput = false;
    bool motionOutputPrefersReactiveMask = false;
    // Statically named fragment texture slots whose sample coordinates were
    // rewritten by the PUEC logical/storage transform.  Runtime admission
    // checks this before publishing a compact result.
    uint16_t effectDomainRemappedTextureMask = 0;
    bool ok = false;
    std::string error;
};

class WEEffectPipelineCache {
  public:
#ifdef __OBJC__
    explicit WEEffectPipelineCache(id<MTLDevice> device);
    ~WEEffectPipelineCache();

    // shaderBase: e.g. "effects/waterwaves"
    const WEPipeline* get(const std::string& shaderBase,
                          const std::map<std::string, int>& combos,
                                                    WallpaperEngine::Assets::AssetLocator& assets,
                                                    MTLPixelFormat colorPixelFormat,
                                                    uint8_t blendMode,
                                                    std::optional<MTLColorWriteMask> writeMask = std::nullopt,
                                                    int8_t framebufferFetchTexSlot = -1,
                                                    uint8_t sampleCount = 1,
                                                    // Phase 2 MRT infrastructure — see
                                                    // MetalPipelineCache::PipelineKey::hasMotionOutput
                                                    // for details.  Existing call sites
                                                    // default to false (no MRT variant).
                                                    bool hasMotionOutput = false,
                                                    bool hasMotionCoverageOutput = false,
                                                    // Optional identity for combo maps whose
                                                    // address and contents are stable across
                                                    // frames; hot lookups can skip hashing and
                                                    // deep map comparison when it matches.
                                                    const void* stableCombosKey = nullptr,
                                                    MTLPixelFormat depthPixelFormat = MTLPixelFormatInvalid);

    /// Returns true if the fragment shader only reads g_Texture0 at the
    /// pass-through UV (v_TexCoord.xy), making it eligible for Metal
    /// [[color(0)]] framebuffer fetch (programmable blending).
    bool isFramebufferFetchEligible(const std::string& shaderBase,
                                    WallpaperEngine::Assets::AssetLocator& assets);

    size_t pipelineCount() const { return m_cache.size(); }

    void setGodraysSamplePairingEnabled(bool enabled);
    bool godraysSamplePairingEnabled() const { return m_godraysSamplePairingEnabled; }
    void setShaderMotionInjectionEnabled(bool enabled);
    bool shaderMotionInjectionEnabled() const { return m_shaderMotionInjectionEnabled; }

    /// Drop all cached pipelines, shader sources, and eligibility data.
    /// Called when switching wallpapers to free GPU resources from the old scene.
    void clearCaches();

    /// Flush the MTLBinaryArchive to disk if dirty.  Idempotent — safe to
    /// call multiple times.  Callers that exit via exit() / NSApp terminate
    /// (which bypasses C++ stack destructors) must invoke this explicitly
    /// before exit, since otherwise the dtor's serialize never runs and the
    /// archive contents are lost.
    void flushBinaryArchive();

  private:
    id<MTLDevice> m_device;

    // MTLBinaryArchive cache (macOS 11+).  The first run compiles PSOs as
    // before and records them into the archive; on subsequent runs the
    // driver pulls compiled binaries out of the archive instead of
    // re-running the MSL compiler.  Cache key (device.registryID, OS
    // version, build epoch) is baked into the file name so any of those
    // changing forces a fresh archive.
    id<MTLBinaryArchive> m_binaryArchive = nil;
    std::string m_archivePath;
    bool m_archiveDirty = false;
    bool m_archiveEnabled = false;
    bool m_godraysSamplePairingEnabled = false;
    bool m_shaderMotionInjectionEnabled = false;

    void setupBinaryArchive();
    void serializeBinaryArchive();

    struct Key {
        std::string shaderBase;
        std::string definesKey;
        uint64_t sourceHash = 0;
        uint32_t colorPixelFormat = 0;
        uint8_t blendMode = 0;
        uint8_t writeMask = 0xF;
        int8_t framebufferFetchTexSlot = -1;
        uint8_t sampleCount = 1;
        bool hasMotionOutput = false;
        bool hasMotionCoverageOutput = false;
        uint32_t depthPixelFormat = 0;
        ShaderMathVariant mathVariant = ShaderMathVariant::Baseline;

        bool operator==(const Key& o) const {
            return shaderBase == o.shaderBase &&
                   definesKey == o.definesKey &&
                   sourceHash == o.sourceHash &&
                   colorPixelFormat == o.colorPixelFormat &&
                   blendMode == o.blendMode &&
                   writeMask == o.writeMask &&
                   framebufferFetchTexSlot == o.framebufferFetchTexSlot &&
                   sampleCount == o.sampleCount &&
                   hasMotionOutput == o.hasMotionOutput &&
                   hasMotionCoverageOutput == o.hasMotionCoverageOutput &&
                   depthPixelFormat == o.depthPixelFormat &&
                   mathVariant == o.mathVariant;
        }
    };

    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            const size_t h1 = std::hash<std::string>{}(k.shaderBase);
            const size_t h2 = std::hash<std::string>{}(k.definesKey);
            const size_t h3 = std::hash<uint64_t>{}(k.sourceHash);
            const size_t h4 = std::hash<uint32_t>{}(k.colorPixelFormat);
            const size_t h5 = std::hash<uint8_t>{}(k.blendMode);
            const size_t h6 = std::hash<uint8_t>{}(k.writeMask);
            const size_t h7 = std::hash<int8_t>{}(k.framebufferFetchTexSlot);
            const size_t h8 = std::hash<uint8_t>{}(k.sampleCount);
            const size_t h9 = std::hash<uint8_t>{}((uint8_t)k.hasMotionOutput);
            const size_t h10 = std::hash<uint8_t>{}((uint8_t)k.hasMotionCoverageOutput);
            const size_t h11 = std::hash<uint32_t>{}(k.depthPixelFormat);
            const size_t h12 = std::hash<uint8_t>{}((uint8_t)k.mathVariant);
            return h1 ^ (h2 << 1) ^ (h3 << 2) ^ (h4 << 3) ^ (h5 << 4) ^ (h6 << 5) ^ (h7 << 6) ^ (h8 << 7) ^ (h9 << 8) ^ (h10 << 9) ^ (h11 << 10) ^ (h12 << 11);
        }
    };

    std::unordered_map<Key, WEPipeline, KeyHash> m_cache;
    std::unordered_map<std::string, bool> m_fbFetchEligibility;

    // Shader source cache: avoids reloading shader files + recomputing hashes
    // on every get() call (~100+/frame).
    struct ShaderSourceEntry {
        std::string vsRaw;
        std::string fsRaw;
        uint64_t sourceHash = 0;
    };
    std::unordered_map<std::string, ShaderSourceEntry> m_shaderSourceCache;

    struct HotPipelineLookup {
        std::string shaderBase;
        std::map<std::string, int> combos;
        uint64_t combosHash = 0;
        uint64_t sourceHash = 0;
        uint32_t colorPixelFormat = 0;
        uint8_t blendMode = 0;
        uint8_t writeMask = 0xF;
        int8_t framebufferFetchTexSlot = -1;
        uint8_t sampleCount = 1;
        bool hasMotionOutput = false;
        bool hasMotionCoverageOutput = false;
        uint32_t depthPixelFormat = 0;
        ShaderMathVariant mathVariant = ShaderMathVariant::Baseline;
        const void* stableCombosKey = nullptr;
        const WEPipeline* pipeline = nullptr;
    };
    std::vector<HotPipelineLookup> m_hotPipelineLookups;
    size_t m_nextHotPipelineLookup = 0;

    static std::string makeDefinesKey(const std::map<std::string, int>& combos);

    static std::string preprocessGLSL(const std::string& shaderBase,
                                      const std::string& src,
                                      bool isVertex,
                                      const std::map<std::string, int>& combos,
                                      WallpaperEngine::Assets::AssetLocator& assets,
                                      bool godraysSamplePairingEnabled);

    static std::string expandIncludes(std::string src, WallpaperEngine::Assets::AssetLocator& assets);

    static void applySamplerBindings(std::string& src);
    static void applyMaskFlipYPatch(std::string& src);

    static std::map<std::string, std::string> parseSamplerDefaults(const std::string& src);

    static std::map<std::string, std::string> parseMaterialUniformMap(const std::string& src);

    static std::map<std::string, std::string> parseMaterialUniformConversions(const std::string& src);

    static std::map<std::string, std::string> parseUniformDefaults(const std::string& src);

    static std::map<std::string, int> parseComboDefaults(const std::string& src);

    WEPipeline compilePipeline(const std::string& shaderBase,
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
                              ShaderMathVariant mathVariant);

    static bool analyzeFramebufferFetchEligibility(const std::string& fsSource,
                                                    WallpaperEngine::Assets::AssetLocator& assets);

    static std::string applyFramebufferFetchPatch(const std::string& msl, int texIndex = 0);
#endif
};

} // namespace Metal
