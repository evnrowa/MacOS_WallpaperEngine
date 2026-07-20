#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace SceneRuntime {

// Engine-neutral render-target metadata.  Keep Metal types out of the scene
// model so the loader/tests can reason about target intent without importing
// a platform graphics API.  RenderTargetPool is the sole translation point.
enum class RenderTargetPixelFormat : uint8_t {
    BGRA8Unorm,
    R8Unorm,
    RG8Unorm,
    R16Float,
    RG16Float,
    R32Float,
    RGBA16Float,
    RGBA32Float,
    R11G11B10Float,
};

enum class RenderTargetStorageMode : uint8_t {
    Private,
    Shared,
};

enum RenderTargetUsage : uint32_t {
    RenderTargetUsageNone = 0,
    RenderTargetUsageShaderRead = 1u << 0,
    RenderTargetUsageShaderWrite = 1u << 1,
    RenderTargetUsageRenderTarget = 1u << 2,
    RenderTargetUsagePixelFormatView = 1u << 3,
};

enum class RenderTargetLifetimeClass : uint8_t {
    Scene,
    Frame,
    Pass,
    History,
};

enum class RenderTargetClearSemantics : uint8_t {
    Preserve,
    ClearTransparent,
    ClearOpaqueBlack,
    DontCare,
};

// RenderTargetRegistry：只记录“命名 RT”与 alias 关系，不创建 GPU 资源。
// 来源对齐：src/WallpaperEngine/Render/FBOProvider.cpp::create/alias/find
class RenderTargetRegistry {
  public:
    struct RenderTargetSpec {
        // Keep these first three members in their historical order: several
        // call sites use C++20 designated initializers.
        float scale = 1.0f;
        bool unique = false;
        bool mipmapped = false;
        RenderTargetPixelFormat pixelFormat = RenderTargetPixelFormat::BGRA8Unorm;
        uint32_t usage = RenderTargetUsageShaderRead | RenderTargetUsageRenderTarget;
        RenderTargetStorageMode storageMode = RenderTargetStorageMode::Private;
        uint8_t sampleCount = 1;
        RenderTargetLifetimeClass lifetimeClass = RenderTargetLifetimeClass::Scene;
        RenderTargetClearSemantics clearSemantics = RenderTargetClearSemantics::Preserve;
        // Zero keeps the historical drawable-relative scale behavior.  Both
        // dimensions must be non-zero to request an absolute-size target.
        uint32_t fixedWidth = 0;
        uint32_t fixedHeight = 0;
    };

    // 来源：FBOProvider::create(name, ...) 注册一个可被 find 的名字
    void create(std::string name) {
        if (name.empty()) return;
        m_created.insert(name);
        if (!m_specs.contains(name)) {
            m_specs.emplace(std::move(name), RenderTargetSpec{});
        }
    }

    void create(std::string name, RenderTargetSpec spec) {
        if (name.empty()) return;
        m_created.insert(name);
        m_specs.insert_or_assign(name, spec);
    }

    // 来源：FBOProvider::alias(newName, original)
    // 这里的语义是：dst 作为 src 的别名存在。
    void alias(std::string dst, std::string src) {
        if (dst.empty() || src.empty()) return;
        // 为了让 exists/allNames 完整，确保 src 也被记录
        create(src);
        m_aliases.emplace(std::move(dst), std::move(src));
    }

    void setSpec(const std::string& name, RenderTargetSpec spec) {
        if (name.empty()) return;
        m_specs.insert_or_assign(name, spec);
    }

    std::optional<RenderTargetSpec> getSpec(const std::string& name) const {
        if (auto it = m_specs.find(name); it != m_specs.end()) return it->second;
        return std::nullopt;
    }

    bool exists(const std::string& name) const {
        if (m_created.contains(name)) return true;
        return m_aliases.contains(name);
    }

    // 返回所有已知名字（包含 alias 名字）
    std::vector<std::string> allNames() const {
        std::set<std::string> out;
        out.insert(m_created.begin(), m_created.end());
        for (const auto& [dst, src] : m_aliases) {
            (void)src;
            out.insert(dst);
        }
        return {out.begin(), out.end()};
    }

    // 解析 alias 链（如果没有 alias 则返回自身）
    // NOTE：这是“数据层便利函数”，不等价于渲染侧共享指针同一性，但能满足 Step-2 的名字解析。
    std::string resolve(const std::string& name) const {
        auto aliasIt = m_aliases.find(name);
        if (aliasIt == m_aliases.end()) return name;

        std::unordered_set<std::string> seen;
        seen.insert(name);
        std::string cur = aliasIt->second;
        while (true) {
            if (seen.contains(cur)) break;
            seen.insert(cur);
            aliasIt = m_aliases.find(cur);
            if (aliasIt == m_aliases.end()) break;
            cur = aliasIt->second;
        }
        return cur;
    }

  private:
    // 真实创建的 RT 名字集合
    std::unordered_set<std::string> m_created;
    // dst -> src
    std::unordered_map<std::string, std::string> m_aliases;
    std::unordered_map<std::string, RenderTargetSpec> m_specs;
};

} // namespace SceneRuntime
