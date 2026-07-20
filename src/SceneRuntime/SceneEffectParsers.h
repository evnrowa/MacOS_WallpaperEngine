#pragma once

// Parse Wallpaper Engine effect files: pass list (material/binds/command/source/target), FBO
// declarations (with the WE divisor->multiplicative scale normalization), and the loadEffect
// facade that reads + parses an effect JSON. Pure load-time parsers; pulled out of SceneLoader.cpp
// as part of the SceneLoading parser split. NB: the project JSON type is
// WallpaperEngine::Data::JSON::JSON (aliased to JSON below since this header is in namespace
// SceneRuntime and lacks SceneLoader.cpp's using directives).
// 来源：src/WallpaperEngine/Data/Parsers/EffectParser.cpp

#include <cstdlib>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "WallpaperEngine/Assets/AssetLocator.h"
#include "WallpaperEngine/Data/JSON.h"
#include "RenderTargetRegistry.h"
#include "ScenePass.h"  // PassType

namespace SceneRuntime {

using JSON = WallpaperEngine::Data::JSON::JSON;

// ---- helpers: effect parsing ----
// 来源：src/WallpaperEngine/Data/Parsers/EffectParser.cpp
struct EffectFboDecl {
    std::string name;
    float scale = 1.0f;
    bool unique = false;
    RenderTargetPixelFormat pixelFormat = RenderTargetPixelFormat::BGRA8Unorm;
    uint32_t fixedWidth = 0;
    uint32_t fixedHeight = 0;
};

inline RenderTargetPixelFormat parseEffectFboPixelFormat(const std::string& format) {
    if (format == "rgba16f" || format == "rgba16float") {
        return RenderTargetPixelFormat::RGBA16Float;
    }
    if (format == "rgba32f" || format == "rgba32float") {
        return RenderTargetPixelFormat::RGBA32Float;
    }
    if (format == "r11g11b10f" || format == "rg11b10float") {
        return RenderTargetPixelFormat::R11G11B10Float;
    }
    if (format == "r16f" || format == "r16float") {
        return RenderTargetPixelFormat::R16Float;
    }
    if (format == "rg16f" || format == "rg16float") {
        return RenderTargetPixelFormat::RG16Float;
    }
    if (format == "r32f" || format == "r32float") {
        return RenderTargetPixelFormat::R32Float;
    }
    if (format == "r8" || format == "r8unorm") {
        return RenderTargetPixelFormat::R8Unorm;
    }
    if (format == "rg8" || format == "rg8unorm") {
        return RenderTargetPixelFormat::RG8Unorm;
    }
    return RenderTargetPixelFormat::BGRA8Unorm;
}

struct EffectPassDecl {
    std::optional<std::string> material;
    std::map<int, std::string> binds;
    std::optional<std::string> command; // "copy" or "swap" (其他值按 swap 处理)
    std::optional<std::string> source;
    std::optional<std::string> target;
    // Experimental, explicit dataflow contract for offline-generated effect
    // variants.  A helper pass can opt out of consuming the next authored
    // scene override and mirror the already-evaluated constants of another
    // pass in the same effect.  Defaults preserve exported WE semantics.
    bool consumesOverride = true;
    bool auxiliary = false;
    std::optional<uint32_t> constantSourcePass;
};

inline std::map<int, std::string> parseEffectBinds(const JSON& it) {
    std::map<int, std::string> out;
    if (!it.is_array()) return out;

    for (const auto& cur : it) {
        const int index = cur.require<int>("index", "Texture binds must have an index");
        const std::string name = cur.require<std::string>("name", "Texture bind must name the FBO that should be used");
        out.emplace(index, name);
    }

    return out;
}

inline std::vector<EffectFboDecl> parseEffectFbos(const JSON& it) {
    std::vector<EffectFboDecl> out;
    if (!it.is_array()) return out;

    static const bool normalizeEffectFboScale = []() {
        const char* s = ::getenv("SCENE_EFFECT_FBO_SCALE");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();

    for (const auto& cur : it) {
        EffectFboDecl fbo;
        fbo.name = cur.require<std::string>("name", "FBO must have a name");
        const float rawScale = cur.optional("scale", 1.0f);
        if (!normalizeEffectFboScale) {
            fbo.scale = 1.0f;
        } else if (rawScale > 1.0f) {
            // Wallpaper Engine effect FBO scale values are divisors in exported
            // effects: scale=2 means half-resolution, scale=4 means quarter.
            // RenderTargetPool stores multiplicative scale, so normalize here.
            fbo.scale = 1.0f / rawScale;
        } else if (rawScale > 0.0f) {
            fbo.scale = rawScale;
        } else {
            fbo.scale = 1.0f;
        }
        fbo.unique = cur.optional("unique", false);
        fbo.pixelFormat = parseEffectFboPixelFormat(
            cur.optional<std::string>("format", "rgba8888"));
        const int width = cur.optional("width", 0);
        const int height = cur.optional("height", 0);
        if (width > 0 && height > 0) {
            fbo.fixedWidth = (uint32_t)width;
            fbo.fixedHeight = (uint32_t)height;
        }
        out.push_back(std::move(fbo));
    }

    return out;
}

inline std::vector<EffectPassDecl> parseEffectPasses(const JSON& it) {
    std::vector<EffectPassDecl> out;
    if (!it.is_array()) return out;

    for (const auto& cur : it) {
        const auto binds = cur.optional("bind");
        const auto command = cur.optional<std::string>("command");
        const auto material = cur.optional<std::string>("material");

        EffectPassDecl pass;
        pass.material = material;
        pass.binds = binds.has_value() ? parseEffectBinds(*binds) : std::map<int, std::string>{};
        pass.command = command;
        pass.consumesOverride = cur.optional("weconsumeoverride", true);
        pass.auxiliary = cur.optional("weauxiliary", false);
        const int constantSourcePass = cur.optional("weconstantssourcepass", -1);
        if (constantSourcePass >= 0) {
            pass.constantSourcePass = (uint32_t)constantSourcePass;
        }

        if (command.has_value()) {
            pass.source = cur.require<std::string>("source", "Effect command must have a source");
            pass.target = cur.require<std::string>("target", "Effect command must have a target");
        } else {
            pass.source = cur.optional<std::string>("source");
            pass.target = cur.optional<std::string>("target");
        }

        out.push_back(std::move(pass));
    }

    return out;
}

struct EffectDecl {
    std::vector<EffectPassDecl> passes;
    std::vector<EffectFboDecl> fbos;
};

inline EffectDecl loadEffect(const std::string& filename, WallpaperEngine::Assets::AssetLocator& assets) {
    const auto effectJson = JSON::parse(assets.readString(filename));
    const auto passes = parseEffectPasses(effectJson.require("passes", "Effect file must have passes"));
    const auto fbosJson = effectJson.optional("fbos");
    const auto fbos = fbosJson.has_value() ? parseEffectFbos(*fbosJson) : std::vector<EffectFboDecl>{};

    return EffectDecl{.passes = passes, .fbos = fbos};
}

// ---- helpers: material parsing ----
// 来源：src/WallpaperEngine/Data/Parsers/MaterialParser.cpp
inline PassType parseEffectCommandToType(const std::optional<std::string>& command) {
    if (!command.has_value()) return PassType::Material;
    if (*command == "copy") return PassType::Copy;
    return PassType::Swap;
}

}  // namespace SceneRuntime
