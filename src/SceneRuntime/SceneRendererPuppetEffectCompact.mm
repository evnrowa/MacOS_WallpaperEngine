#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"
#import "SceneRendererPuppetEffectCompact.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_set>
#include <utility>
#include <vector>

#include "Assets/TextureLoader.h"
#include "Metal/EffectDomainTransform.h"
#include "Metal/PuppetEffectCompactAtlas.h"
#include "Metal/RenderTargetPool.h"
#include "Metal/WEEffectPipelineCache.h"
#include "PuppetEffectCandidateRegistry.h"
#include "PuppetEffectRuntimePlan.h"
#include "EffectIdentityBypass.h"
#include "ImageObjectEffectPredicates.h"
#include "RuntimeEnvOptions.h"
#include "TextureBindingResolver.h"
#include "UserTextureBindings.h"
#include "WEQuadGeometry.h"

#include "WallpaperEngine/Logging/Log.h"

namespace SceneRuntime {
namespace {

constexpr uint32_t kAuxiliaryBorder = 2;

enum class CompactBindingKind : uint8_t {
    Identity = 0,
    Main,
    Auxiliary,
};

struct AuxiliaryLayout {
    std::string name;
    uint32_t fullWidth = 0;
    uint32_t fullHeight = 0;
    uint32_t cropX = 0;
    uint32_t cropY = 0;
    uint32_t cropWidth = 0;
    uint32_t cropHeight = 0;
    uint32_t border = kAuxiliaryBorder;

    [[nodiscard]] uint32_t allocationWidth() const noexcept {
        return cropWidth + border * 2u;
    }
    [[nodiscard]] uint32_t allocationHeight() const noexcept {
        return cropHeight + border * 2u;
    }
};

struct PreparedSourcePass {
    const ScenePass* pass = nullptr;
    std::array<id<MTLTexture>, 16> textures = {};
    std::array<std::string, 16> textureNames = {};
    std::map<std::string, int> combos;
    std::array<id<MTLSamplerState>, 16> samplers = {};
    std::optional<MTLColorWriteMask> writeMask;
    const Metal::WEPipeline* pipeline = nullptr;
};

struct PreparedPass {
    size_t index = 0;
    const ScenePass* pass = nullptr;
    const PuppetEffectPassDomain* domain = nullptr;
    std::array<id<MTLTexture>, 16> baseTextures = {};
    std::array<std::string, 16> textureNames = {};
    std::array<CompactBindingKind, 16> bindingKinds = {};
    std::array<const AuxiliaryLayout*, 16> auxiliaryBindings = {};
    std::map<std::string, int> combos;
    std::optional<uint8_t> blendOverride;
    std::optional<MTLColorWriteMask> writeMask;
    const Metal::WEPipeline* pipeline = nullptr;
};

struct ResolvedCompactBinding {
    bool ok = false;
    id<MTLTexture> texture = nil;
    CompactBindingKind kind = CompactBindingKind::Identity;
    const AuxiliaryLayout* auxiliary = nullptr;
};

uint32_t scaledExtent(uint32_t logical, double scale) {
    if (logical == 0 || !std::isfinite(scale) || scale <= 0.0) return 0;
    return std::max<uint32_t>(
        1u, static_cast<uint32_t>(std::floor(static_cast<double>(logical) * scale)));
}

std::optional<AuxiliaryLayout> makeAuxiliaryLayout(
    const std::string& name,
    const PuppetEffectPassDomain& domain,
    uint32_t logicalWidth,
    uint32_t logicalHeight) {
    if (name.empty() || domain.logicalRect.empty()) return std::nullopt;
    AuxiliaryLayout result;
    result.name = name;
    result.fullWidth = scaledExtent(logicalWidth, domain.targetScaleX);
    result.fullHeight = scaledExtent(logicalHeight, domain.targetScaleY);
    if (result.fullWidth == 0 || result.fullHeight == 0) return std::nullopt;

    const auto mapFloor = [](int32_t value, uint32_t dst, uint32_t logical) {
        const long double mapped = static_cast<long double>(value) * dst /
                                   std::max<uint32_t>(logical, 1u);
        return static_cast<int64_t>(std::floor(mapped));
    };
    const auto mapCeil = [](int32_t value, uint32_t dst, uint32_t logical) {
        const long double mapped = static_cast<long double>(value) * dst /
                                   std::max<uint32_t>(logical, 1u);
        return static_cast<int64_t>(std::ceil(mapped));
    };
    const int64_t x0 = std::clamp<int64_t>(
        mapFloor(domain.logicalRect.minX, result.fullWidth, logicalWidth),
        0, result.fullWidth);
    const int64_t y0 = std::clamp<int64_t>(
        mapFloor(domain.logicalRect.minY, result.fullHeight, logicalHeight),
        0, result.fullHeight);
    const int64_t x1 = std::clamp<int64_t>(
        mapCeil(domain.logicalRect.maxX, result.fullWidth, logicalWidth),
        x0, result.fullWidth);
    const int64_t y1 = std::clamp<int64_t>(
        mapCeil(domain.logicalRect.maxY, result.fullHeight, logicalHeight),
        y0, result.fullHeight);
    result.cropX = static_cast<uint32_t>(x0);
    result.cropY = static_cast<uint32_t>(y0);
    result.cropWidth = static_cast<uint32_t>(x1 - x0);
    result.cropHeight = static_cast<uint32_t>(y1 - y0);
    if (result.cropWidth == 0 || result.cropHeight == 0) return std::nullopt;
    return result;
}

bool sameAuxiliaryLayout(const AuxiliaryLayout& lhs,
                         const AuxiliaryLayout& rhs) {
    return lhs.name == rhs.name && lhs.fullWidth == rhs.fullWidth &&
           lhs.fullHeight == rhs.fullHeight && lhs.cropX == rhs.cropX &&
           lhs.cropY == rhs.cropY && lhs.cropWidth == rhs.cropWidth &&
           lhs.cropHeight == rhs.cropHeight && lhs.border == rhs.border;
}

glm::vec4 textureResolution(uint32_t width, uint32_t height) {
    const float w = static_cast<float>(std::max(width, 1u));
    const float h = static_cast<float>(std::max(height, 1u));
    // WE's Resolution vec4 is {textureWidth, textureHeight,
    // real/authoredWidth, real/authoredHeight}; it is not a texel-size pair.
    // RenderTargetPool authored sizes make all four components equal for the
    // baseline image/shine intermediates, so preserve that exact contract.
    return glm::vec4(w, h, w, h);
}

glm::vec4 mainStorageTransform(const PuppetEffectRuntimePlan& plan,
                               const PuppetEffectGroup& group) {
    const float packedW = static_cast<float>(std::max(plan.compact.packedWidth, 1u));
    const float packedH = static_cast<float>(std::max(plan.compact.packedHeight, 1u));
    return glm::vec4(
        static_cast<float>(plan.logicalWidth) / packedW,
        static_cast<float>(plan.logicalHeight) / packedH,
        static_cast<float>(group.storageRect.minX - group.sourceFootprint.minX) /
            packedW,
        static_cast<float>(group.storageRect.minY - group.sourceFootprint.minY) /
            packedH);
}

glm::vec4 auxiliaryStorageTransform(const AuxiliaryLayout& layout) {
    const float storageW = static_cast<float>(layout.allocationWidth());
    const float storageH = static_cast<float>(layout.allocationHeight());
    return glm::vec4(
        static_cast<float>(layout.fullWidth) / storageW,
        static_cast<float>(layout.fullHeight) / storageH,
        (static_cast<float>(layout.border) - static_cast<float>(layout.cropX)) /
            storageW,
        (static_cast<float>(layout.border) - static_cast<float>(layout.cropY)) /
            storageH);
}

std::array<WEQuadVertex, 6> rectVertices(
    uint32_t destinationWidth,
    uint32_t destinationHeight,
    const PuppetEffectPixelRect& destinationRect,
    float logicalU0,
    float logicalV0,
    float logicalU1,
    float logicalV1) {
    const float dstW = static_cast<float>(std::max(destinationWidth, 1u));
    const float dstH = static_cast<float>(std::max(destinationHeight, 1u));
    const float left = -1.0f + 2.0f * destinationRect.minX / dstW;
    const float right = -1.0f + 2.0f * destinationRect.maxX / dstW;
    const float top = 1.0f - 2.0f * destinationRect.minY / dstH;
    const float bottom = 1.0f - 2.0f * destinationRect.maxY / dstH;
    return {{
        makeWEQuadVertex(glm::vec3(left, bottom, 0.0f), logicalU0, logicalV1),
        makeWEQuadVertex(glm::vec3(right, bottom, 0.0f), logicalU1, logicalV1),
        makeWEQuadVertex(glm::vec3(left, top, 0.0f), logicalU0, logicalV0),
        makeWEQuadVertex(glm::vec3(right, bottom, 0.0f), logicalU1, logicalV1),
        makeWEQuadVertex(glm::vec3(right, top, 0.0f), logicalU1, logicalV0),
        makeWEQuadVertex(glm::vec3(left, top, 0.0f), logicalU0, logicalV0),
    }};
}

std::array<WEQuadVertex, 6> mainGroupVertices(
    const PuppetEffectRuntimePlan& plan,
    const PuppetEffectGroup& group) {
    return rectVertices(
        plan.compact.packedWidth, plan.compact.packedHeight,
        group.storageRect,
        static_cast<float>(group.sourceFootprint.minX) / plan.logicalWidth,
        static_cast<float>(group.sourceFootprint.minY) / plan.logicalHeight,
        static_cast<float>(group.sourceFootprint.maxX) / plan.logicalWidth,
        static_cast<float>(group.sourceFootprint.maxY) / plan.logicalHeight);
}

std::array<WEQuadVertex, 6> auxiliaryVertices(
    const AuxiliaryLayout& layout) {
    const PuppetEffectPixelRect destination{
        static_cast<int32_t>(layout.border),
        static_cast<int32_t>(layout.border),
        static_cast<int32_t>(layout.border + layout.cropWidth),
        static_cast<int32_t>(layout.border + layout.cropHeight),
    };
    return rectVertices(
        layout.allocationWidth(), layout.allocationHeight(), destination,
        static_cast<float>(layout.cropX) / layout.fullWidth,
        static_cast<float>(layout.cropY) / layout.fullHeight,
        static_cast<float>(layout.cropX + layout.cropWidth) / layout.fullWidth,
        static_cast<float>(layout.cropY + layout.cropHeight) / layout.fullHeight);
}

std::optional<std::array<WEQuadVertex, 6>> auxiliaryGroupVertices(
    const AuxiliaryLayout& layout,
    const PuppetEffectRuntimePlan& plan,
    const PuppetEffectGroup& group) {
    const int32_t logicalMinX = std::max<int32_t>(
        group.sourceFootprint.minX,
        static_cast<int32_t>(std::floor(
            static_cast<double>(layout.cropX) * plan.logicalWidth /
            std::max(layout.fullWidth, 1u))));
    const int32_t logicalMinY = std::max<int32_t>(
        group.sourceFootprint.minY,
        static_cast<int32_t>(std::floor(
            static_cast<double>(layout.cropY) * plan.logicalHeight /
            std::max(layout.fullHeight, 1u))));
    const int32_t logicalMaxX = std::min<int32_t>(
        group.sourceFootprint.maxX,
        static_cast<int32_t>(std::ceil(
            static_cast<double>(layout.cropX + layout.cropWidth) *
            plan.logicalWidth / std::max(layout.fullWidth, 1u))));
    const int32_t logicalMaxY = std::min<int32_t>(
        group.sourceFootprint.maxY,
        static_cast<int32_t>(std::ceil(
            static_cast<double>(layout.cropY + layout.cropHeight) *
            plan.logicalHeight / std::max(layout.fullHeight, 1u))));
    if (logicalMaxX <= logicalMinX || logicalMaxY <= logicalMinY) {
        return std::nullopt;
    }

    const auto targetFloor = [](int32_t value, uint32_t full, uint32_t logical) {
        return static_cast<int32_t>(std::floor(
            static_cast<long double>(value) * full /
            std::max(logical, 1u)));
    };
    const auto targetCeil = [](int32_t value, uint32_t full, uint32_t logical) {
        return static_cast<int32_t>(std::ceil(
            static_cast<long double>(value) * full /
            std::max(logical, 1u)));
    };
    const int32_t targetX0 = std::clamp<int32_t>(
        targetFloor(logicalMinX, layout.fullWidth, plan.logicalWidth),
        static_cast<int32_t>(layout.cropX),
        static_cast<int32_t>(layout.cropX + layout.cropWidth));
    const int32_t targetY0 = std::clamp<int32_t>(
        targetFloor(logicalMinY, layout.fullHeight, plan.logicalHeight),
        static_cast<int32_t>(layout.cropY),
        static_cast<int32_t>(layout.cropY + layout.cropHeight));
    const int32_t targetX1 = std::clamp<int32_t>(
        targetCeil(logicalMaxX, layout.fullWidth, plan.logicalWidth),
        targetX0,
        static_cast<int32_t>(layout.cropX + layout.cropWidth));
    const int32_t targetY1 = std::clamp<int32_t>(
        targetCeil(logicalMaxY, layout.fullHeight, plan.logicalHeight),
        targetY0,
        static_cast<int32_t>(layout.cropY + layout.cropHeight));
    if (targetX1 <= targetX0 || targetY1 <= targetY0) return std::nullopt;

    const PuppetEffectPixelRect destination{
        static_cast<int32_t>(layout.border) + targetX0 -
            static_cast<int32_t>(layout.cropX),
        static_cast<int32_t>(layout.border) + targetY0 -
            static_cast<int32_t>(layout.cropY),
        static_cast<int32_t>(layout.border) + targetX1 -
            static_cast<int32_t>(layout.cropX),
        static_cast<int32_t>(layout.border) + targetY1 -
            static_cast<int32_t>(layout.cropY),
    };
    return rectVertices(
        layout.allocationWidth(), layout.allocationHeight(), destination,
        static_cast<float>(targetX0) / layout.fullWidth,
        static_cast<float>(targetY0) / layout.fullHeight,
        static_cast<float>(targetX1) / layout.fullWidth,
        static_cast<float>(targetY1) / layout.fullHeight);
}

const PuppetEffectGroup* groupByIndex(const PuppetEffectRuntimePlan& plan,
                                      uint32_t groupIndex) {
    const auto found = std::find_if(
        plan.compact.groups.begin(), plan.compact.groups.end(),
        [&](const auto& group) { return group.groupIndex == groupIndex; });
    return found == plan.compact.groups.end() ? nullptr : &*found;
}

const AuxiliaryLayout* auxiliaryByName(
    const std::vector<AuxiliaryLayout>& layouts,
    const std::string& name) {
    const auto found = std::find_if(
        layouts.begin(), layouts.end(),
        [&](const auto& layout) { return layout.name == name; });
    return found == layouts.end() ? nullptr : &*found;
}

bool pipelineHasSamplerDefault(const Metal::WEPipeline& pipeline,
                               uint8_t slot) {
    return std::any_of(
        pipeline.parsedSamplerDefaults.begin(),
        pipeline.parsedSamplerDefaults.end(),
        [&](const auto& value) { return value.slot == slot; });
}

bool transformIsIdentity(const glm::vec4& value) {
    constexpr float epsilon = 1.0e-6f;
    return std::abs(value.x - 1.0f) <= epsilon &&
           std::abs(value.y - 1.0f) <= epsilon &&
           std::abs(value.z) <= epsilon &&
           std::abs(value.w) <= epsilon;
}

}  // namespace

PuppetEffectCompactExecutionResult SceneRenderer::executePuppetEffectCompact(
    RenderFrameContext& ctx,
    const SceneObject& obj,
    ImageObjectRenderCursor& cur,
    const PuppetEffectCompactExecutionRequest& request) {
    PuppetEffectCompactExecutionResult result;
    auto fail = [&](std::string reason) {
        result.reason = std::move(reason);
        if (result.attempted) {
            ++ctx.frameStats.puppetEffectCompactFallbacks;
            if (envFlag("SCENE_PUPPET_EFFECT_DOMAIN_TRACE", false)) {
                static std::unordered_set<std::string> loggedFallbacks;
                const std::string planKey = request.plan
                    ? request.plan->planIdentitySha256
                    : std::string("no-plan");
                const std::string key = planKey + ":" + result.reason;
                if (loggedFallbacks.insert(key).second) {
                    sLog.out("[PUEC] fallback obj=", obj.id,
                             " name=", obj.name,
                             " plan=", planKey,
                             " reason=", result.reason);
                }
            }
        }
        m_activeEffectDomainTransform = nullptr;
        m_activeEffectDomainBatchVertices = nullptr;
        return result;
    };

    if (!request.routeEnabled) return fail("disabled");
    result.attempted = true;
    ++ctx.frameStats.puppetEffectCompactAttempts;
    if (envFlag("SCENE_PUPPET_UV_ISLAND_COMPACTION_KILL", false)) {
        return fail("global_kill");
    }
    if (!request.plan) return fail("plan_unavailable");
    const PuppetEffectRuntimePlan& plan = *request.plan;
    result.fullPixelPasses = plan.fullPixelPasses;
    result.compactPixelPasses = plan.compactPixelPasses;
    if (!plan.admitted) {
        return fail(std::string("plan_") +
                    puppetEffectRuntimePlanReasonName(plan.reason));
    }
    if (!m_we || !m_puppetEffectCompactAtlas || !ctx.cmd || !ctx.assets ||
        !ctx.scene || !request.source) {
        return fail("runtime_resource_unavailable");
    }
    if (request.hasClipPasses) return fail("clip_dependency_unknown");
    if (request.hasDeferredFinalPass) return fail("deferred_final_dependency");
    if (request.hasMotionOutput) return fail("motion_output_unmodeled");
    if (request.usesSubrectCanvas) return fail("subrect_canvas_unmodeled");
    const bool directSourceEmission =
        request.directSourceEmission && request.sourceMaterialPass != nullptr;
    const MTLPixelFormat destinationPixelFormat = directSourceEmission
        ? request.destinationPixelFormat
        : request.source.pixelFormat;
    if (request.source.sampleCount != 1 ||
        request.source.width != plan.logicalWidth ||
        request.source.height != plan.logicalHeight ||
        request.source.pixelFormat == MTLPixelFormatInvalid ||
        destinationPixelFormat == MTLPixelFormatInvalid) {
        return fail("source_extent_or_format_mismatch");
    }
    if (directSourceEmission) {
        const ScenePass& sourcePass = *request.sourceMaterialPass;
        const bool primaryTextureOnly = std::all_of(
            sourcePass.textures.begin(), sourcePass.textures.end(),
            [](const auto& binding) { return binding.index == 0; });
        if (sourcePass.type != PassType::Material ||
            sourcePass.shaderName != "genericimage4" ||
            sourcePass.source.has_value() || sourcePass.target.has_value() ||
            !sourcePass.binds.empty() || !primaryTextureOnly) {
            return fail("direct_source_material_unmodeled");
        }
    }
    if (!plan.compact.valid || plan.compact.groups.empty() ||
        plan.compact.packedWidth == 0 || plan.compact.packedHeight == 0 ||
        plan.passDomains.size() != obj.effectPasses.size()) {
        return fail("packing_failed");
    }
    const auto validation = validatePuppetEffectRuntimePlan(plan, obj);
    if (!validation.allowed) {
        return fail(std::string("runtime_") +
                    puppetEffectRuntimePlanReasonName(validation.reason));
    }
    const auto candidate = findPuppetEffectCandidate(plan.planIdentitySha256);
    if (!candidate) return fail("candidate_unregistered");
    if (candidate->runtimePlanAbi != plan.abiVersion) {
        return fail("candidate_abi_mismatch");
    }
    if (candidate->quality == PuppetEffectCandidateQuality::BoundedQuality &&
        candidate->promotion == PuppetEffectCandidatePromotion::Default) {
        return fail("bounded_candidate_default_forbidden");
    }
    if (!puppetEffectCandidateEnabledByDefault(*candidate) &&
        !request.allowExperimentalCandidate) {
        const char* exactPlan = cachedGetenv(
            "SCENE_PUPPET_UV_ISLAND_COMPACTION_PLAN");
        if (!exactPlan || !exactPlan[0] || std::string(exactPlan) == "*") {
            return fail("capability_key_required");
        }
        if (std::string(exactPlan) != plan.planIdentitySha256) {
            return fail("capability_key_mismatch");
        }
    }

    std::vector<AuxiliaryLayout> auxiliaryLayouts;
    for (size_t passIndex = 0; passIndex < obj.effectPasses.size(); ++passIndex) {
        const auto& domain = plan.passDomains[passIndex];
        const auto& pass = obj.effectPasses[passIndex];
        if (domain.kind != PuppetEffectPassDomainKind::AuxiliaryBranch) continue;
        if (!pass.target || pass.type != PassType::Material ||
            domain.groupIndices.empty()) {
            return fail("named_target_dependency");
        }
        auto layout = makeAuxiliaryLayout(
            *pass.target, domain, plan.logicalWidth, plan.logicalHeight);
        if (!layout) return fail("invalid_auxiliary_layout");
        if (envFlag("SCENE_PUEC_DIAGNOSTIC_OVERRIDES", false) &&
            envFlag("SCENE_PUEC_AUX_FULL", false)) {
            layout->cropX = 0;
            layout->cropY = 0;
            layout->cropWidth = layout->fullWidth;
            layout->cropHeight = layout->fullHeight;
            layout->border = 0;
        }
        if (const auto* previous = auxiliaryByName(auxiliaryLayouts, layout->name)) {
            if (!sameAuxiliaryLayout(*previous, *layout)) {
                return fail("auxiliary_layout_alias");
            }
        } else {
            auxiliaryLayouts.push_back(*layout);
        }
    }

    Metal::PuppetEffectCompactAtlasRequest atlasRequest;
    atlasRequest.objectId = obj.id;
    atlasRequest.planIdentitySha256 = plan.planIdentitySha256;
    atlasRequest.width = plan.compact.packedWidth;
    atlasRequest.height = plan.compact.packedHeight;
    atlasRequest.pixelFormat = destinationPixelFormat;
    for (const auto& layout : auxiliaryLayouts) {
        atlasRequest.auxiliary.push_back({
            layout.name, layout.allocationWidth(), layout.allocationHeight()});
    }
    std::string allocationFailure;
    const Metal::PuppetEffectCompactAtlasResources* atlas =
        m_puppetEffectCompactAtlas->acquire(atlasRequest, &allocationFailure);
    if (!atlas || !atlas->ping || !atlas->pong) {
        return fail(allocationFailure.empty() ? "allocation_failed"
                                              : "allocation_failed:" + allocationFailure);
    }

    auto resolveBinding = [&](const std::string& name,
                              const std::string& fallback,
                              id<MTLTexture> mainTexture) -> ResolvedCompactBinding {
        ResolvedCompactBinding resolved;
        if (name.empty()) {
            resolved.ok = true;
            return resolved;
        }
        if (name == "previous") {
            resolved.texture = mainTexture;
            resolved.kind = CompactBindingKind::Main;
            resolved.ok = true;
            return resolved;
        }
        if (const auto* layout = auxiliaryByName(auxiliaryLayouts, name)) {
            resolved.texture = atlas->auxiliaryTexture(name);
            resolved.auxiliary = layout;
            resolved.kind = CompactBindingKind::Auxiliary;
            resolved.ok = resolved.texture != nil;
            return resolved;
        }
        if (isRtName(name)) return resolved;
        resolved.texture = name.rfind("masks/", 0) == 0
            ? m_textures.tryLoadTexture(name, *ctx.assets)
            : resolveTextureBinding(m_rts, m_textures, *ctx.assets, name,
                                    ctx.timeSeconds, fallback);
        resolved.kind = CompactBindingKind::Identity;
        resolved.ok = resolved.texture != nil;
        return resolved;
    };

    std::optional<PreparedSourcePass> preparedSource;
    if (directSourceEmission) {
        PreparedSourcePass item;
        item.pass = request.sourceMaterialPass;
        item.textures[0] = request.source;
        item.textureNames[0] = request.sourceName;
        item.combos = item.pass->combos;
        for (const auto& [key, value] : item.pass->overrideCombos) {
            item.combos[key] = value;
        }
        applySamplerComboDefaultsCtx(
            ctx, item.pass->shaderName, item.textureNames, item.combos);
        if (!item.combos.contains("MASK")) {
            const int maskSlot = samplerComboSlotCtx(
                ctx, item.pass->shaderName, "MASK", 1);
            item.combos["MASK"] =
                maskSlot >= 0 && maskSlot < 16 && item.textures[maskSlot]
                    ? 1
                    : 0;
        }
        applyForceOpaqueAlphaComboCtx(
            *item.pass, item.textureNames, item.combos, request.objectAlpha);
        if (request.sourceIsStraightEffectSource) {
            item.combos["WE_STRAIGHT_EFFECT_SOURCE"] = 1;
        }
        item.combos["WE_FORCE_STRAIGHT_ALPHA_DOMAIN"] = 1;
        item.combos["WE_SOURCE_TEXTURE_PREMUL"] =
            request.sourceTexturePreservesStraightAlpha ? 0 : 1;
        item.samplers = buildSamplerSlotsCtx(item.textureNames);
        item.writeMask = effectiveWriteMaskCtx(ctx, *item.pass);
        item.pipeline = m_we->get(
            item.pass->shaderName, item.combos, *ctx.assets,
            destinationPixelFormat,
            static_cast<uint8_t>(
                WallpaperEngine::Data::Model::BlendingMode_Normal),
            item.writeMask, -1, 1, false, false);
        if (!item.pipeline || !item.pipeline->ok || !item.pipeline->pso) {
            return fail("direct_source_pipeline_failed");
        }
        preparedSource = std::move(item);
    }

    std::vector<PreparedPass> prepared;
    prepared.reserve(plan.activeDrawPassCount);
    size_t logicalDrawPassIndex =
        cur.drawPassIndex + (directSourceEmission ? 1u : 0u);
    size_t drawCursorAdvance = directSourceEmission ? 1u : 0u;
    const size_t totalDrawPasses = [&]() {
        size_t count = logicalDrawPassIndex;
        for (size_t i = 0; i < obj.effectPasses.size(); ++i) {
            const auto& pass = obj.effectPasses[i];
            if (!scenePassEffectVisible(pass) || pass.type == PassType::Swap ||
                canBypassNeutralOpacityEffect(obj, i) || pass.auxiliary) {
                continue;
            }
            ++count;
        }
        return count;
    }();

    for (size_t passIndex = 0; passIndex < obj.effectPasses.size(); ++passIndex) {
        const ScenePass& pass = obj.effectPasses[passIndex];
        const PuppetEffectPassDomain& domain = plan.passDomains[passIndex];
        if (!scenePassEffectVisible(pass) ||
            canBypassNeutralOpacityEffect(obj, passIndex)) {
            continue;
        }
        if (pass.type == PassType::Swap ||
            domain.kind == PuppetEffectPassDomainKind::Swap) {
            return fail("swap_command_unmodeled");
        }
        if (pass.type != PassType::Material || pass.shaderName.empty() ||
            domain.kind == PuppetEffectPassDomainKind::Inactive) {
            return fail("unsupported_command");
        }
        if (domain.kind == PuppetEffectPassDomainKind::MainGroups &&
            pass.target.has_value()) {
            return fail("named_target_dependency");
        }

        PreparedPass item;
        item.index = passIndex;
        item.pass = &pass;
        item.domain = &domain;
        item.baseTextures[0] = atlas->ping;
        item.textureNames[0] = request.sourceName;
        item.bindingKinds[0] = CompactBindingKind::Main;

        if (pass.source) {
            const auto binding = resolveBinding(
                *pass.source, std::string(), atlas->ping);
            if (!binding.ok) {
                return fail("secondary_binding_unmapped");
            }
            item.baseTextures[0] = binding.texture;
            item.bindingKinds[0] = binding.kind;
            item.auxiliaryBindings[0] = binding.auxiliary;
            item.textureNames[0] = *pass.source;
        }
        for (const auto& binding : pass.textures) {
            if (binding.index < 0 || binding.index >= 16 || binding.index == 0) {
                continue;
            }
            const std::string name = effectiveTextureBindingName(
                binding, &ctx.scene->properties);
            const std::string fallbackName = effectiveTextureBindingFallbackName(
                binding, &ctx.scene->properties);
            const auto resolved = resolveBinding(name, fallbackName, atlas->ping);
            if (!resolved.ok) {
                return fail("secondary_binding_unmapped");
            }
            item.baseTextures[binding.index] = resolved.texture;
            item.bindingKinds[binding.index] = resolved.kind;
            item.auxiliaryBindings[binding.index] = resolved.auxiliary;
            item.textureNames[binding.index] = name;
        }
        for (const auto& [slot, name] : pass.binds) {
            if (slot < 0 || slot >= 16) continue;
            const auto resolved = resolveBinding(
                name, std::string(), atlas->ping);
            if (!resolved.ok) {
                return fail("secondary_binding_unmapped");
            }
            item.baseTextures[slot] = resolved.texture;
            item.bindingKinds[slot] = resolved.kind;
            item.auxiliaryBindings[slot] = resolved.auxiliary;
            item.textureNames[slot] = name;
        }
        applyLegacyMaskRemapCtx(
            ctx, pass.shaderName, item.baseTextures, item.textureNames);

        // Legacy remapping can move a compact source between sampler slots.
        for (size_t slot = 0; slot < item.baseTextures.size(); ++slot) {
            if (item.baseTextures[slot] == atlas->ping ||
                item.baseTextures[slot] == atlas->pong) {
                item.bindingKinds[slot] = CompactBindingKind::Main;
                item.auxiliaryBindings[slot] = nullptr;
                continue;
            }
            for (const auto& layout : auxiliaryLayouts) {
                if (item.baseTextures[slot] == atlas->auxiliaryTexture(layout.name)) {
                    item.bindingKinds[slot] = CompactBindingKind::Auxiliary;
                    item.auxiliaryBindings[slot] = &layout;
                    break;
                }
            }
        }

        item.combos = pass.combos;
        for (const auto& [key, value] : pass.overrideCombos) {
            item.combos[key] = value;
        }
        applySamplerComboDefaultsCtx(
            ctx, pass.shaderName, item.textureNames, item.combos);
        if (!item.combos.contains("MASK")) {
            const int maskSlot = samplerComboSlotCtx(
                ctx, pass.shaderName, "MASK", 1);
            item.combos["MASK"] =
                maskSlot >= 0 && maskSlot < 16 && item.baseTextures[maskSlot]
                    ? 1
                    : 0;
        }
        if (pass.shaderName == "effects/foliagesway" &&
            !item.combos.contains("MODE")) {
            item.combos["MODE"] = 0;
        }
        if (pass.shaderName == "effects/foliagesway" &&
            item.combos["MODE"] != 0) {
            return fail("vertex_displacement_unmodeled");
        }
        if (pass.shaderName == "effects/waterwaves" &&
            !item.combos.contains("TIMEOFFSET")) {
            item.combos["TIMEOFFSET"] = item.baseTextures[2] ? 1 : 0;
        }
        if (pass.shaderName == "effects/waterwaves" &&
            !item.combos.contains("PERSPECTIVE")) {
            item.combos["PERSPECTIVE"] = obj.perspective ? 1 : 0;
        }
        applyForceOpaqueAlphaComboCtx(
            pass, item.textureNames, item.combos, request.objectAlpha);
        item.combos[Metal::kEffectDomainCombo] = 1;
        const bool diagnosticOverrides =
            envFlag("SCENE_PUEC_DIAGNOSTIC_OVERRIDES", false);
        const int configuredBatchSize = std::clamp(
            diagnosticOverrides
                ? envInt("SCENE_PUEC_BATCH_SIZE")
                      .value_or(static_cast<int>(candidate->batchSize))
                : static_cast<int>(candidate->batchSize),
            1,
            static_cast<int>(Metal::kEffectDomainBatchGroupCount));
        if (domain.kind == PuppetEffectPassDomainKind::MainGroups &&
            domain.groupIndices.size() > 1 &&
            configuredBatchSize > 1 &&
            !(diagnosticOverrides &&
              envFlag("SCENE_PUEC_BATCH_DISABLE", false))) {
            uint16_t mainTextureMask = 0;
            for (uint32_t slot = 0; slot < item.bindingKinds.size(); ++slot) {
                if (item.bindingKinds[slot] == CompactBindingKind::Main) {
                    mainTextureMask |= static_cast<uint16_t>(1u << slot);
                }
            }
            if (mainTextureMask != 0) {
                item.combos["PUEC_BATCH_GROUPS"] =
                    std::min<int>(configuredBatchSize,
                                  domain.groupIndices.size());
                item.combos["PUEC_BATCH_TEXTURE_MASK"] = mainTextureMask;
            }
        }
        if (const int coordinateQuantization = diagnosticOverrides
                ? envInt("SCENE_PUEC_COORD_QUANTIZATION")
                      .value_or(candidate->coordinateQuantization)
                : candidate->coordinateQuantization;
            coordinateQuantization != 0) {
            item.combos["PUEC_COORD_QUANTIZATION"] =
                coordinateQuantization;
        }
        item.combos["WE_FORCE_STRAIGHT_ALPHA_DOMAIN"] = 1;

        const bool firstDraw = logicalDrawPassIndex == 0 && totalDrawPasses > 1;
        if (firstDraw &&
            pass.blending == WallpaperEngine::Data::Model::BlendingMode_Normal) {
            item.blendOverride = static_cast<uint8_t>(
                WallpaperEngine::Data::Model::BlendingMode_Normal);
        }
        if (pass.blending ==
            WallpaperEngine::Data::Model::BlendingMode_Translucent) {
            item.blendOverride = Metal::kWEBlendModeStraightTranslucent;
        }
        item.writeMask = effectiveWriteMaskCtx(ctx, pass);
        const uint8_t blendMode = item.blendOverride.value_or(
            static_cast<uint8_t>(pass.blending));
        item.pipeline = m_we->get(
            pass.shaderName, item.combos, *ctx.assets,
            destinationPixelFormat, blendMode, item.writeMask, -1, 1,
            false, false);
        if (!item.pipeline || !item.pipeline->ok || !item.pipeline->pso) {
            return fail("pipeline_failed");
        }

        uint16_t requiredRemapMask = 0;
        for (const uint8_t slot : item.pipeline->fsTextureBindings) {
            if (slot >= 16) continue;
            if (item.bindingKinds[slot] != CompactBindingKind::Identity) {
                requiredRemapMask |= static_cast<uint16_t>(1u << slot);
            } else if (!item.baseTextures[slot] &&
                       !pipelineHasSamplerDefault(*item.pipeline, slot)) {
                return fail("required_texture_unavailable");
            }
        }
        if ((item.pipeline->effectDomainRemappedTextureMask & requiredRemapMask) !=
            requiredRemapMask) {
            return fail("pipeline_sample_remap_incomplete");
        }
        prepared.push_back(std::move(item));
        if (!pass.auxiliary) {
            ++logicalDrawPassIndex;
            ++drawCursorAdvance;
        }
    }
    if (prepared.size() != plan.activeDrawPassCount) {
        return fail("runtime_active_pass_mismatch");
    }

    // Close reusable encoders before the standalone blit/render sequence.  No
    // caller-visible cursor has changed yet, so any later failure can encode
    // the untouched full-atlas baseline safely.
    if (cur.effectEnc) {
        [cur.effectEnc endEncoding];
        ctx.encoderBoundaryStats.noteClose(
            TrackedEncoderKind::Effect, EncoderBreakReason::SubsystemBoundary);
        cur.effectEnc = nil;
        cur.effectEncDst = nil;
        cur.effectEncMotionDst = nil;
        cur.effectEncMotionCoverageDst = nil;
        cur.effectBindings.reset();
    }
    endSceneEncoderCtx(ctx, EncoderBreakReason::SubsystemBoundary);

    if (directSourceEmission) {
        if (!preparedSource) return fail("direct_source_not_prepared");
        std::vector<WEQuadVertex> sourceVertices;
        sourceVertices.reserve(plan.compact.groups.size() * 6u);
        for (const auto& group : plan.compact.groups) {
            if (group.sourceFootprint.empty() || group.storageRect.empty() ||
                group.sourceFootprint.width() != group.storageRect.width() ||
                group.sourceFootprint.height() != group.storageRect.height()) {
                return fail("direct_source_geometry_invalid");
            }
            const auto vertices = mainGroupVertices(plan, group);
            sourceVertices.insert(
                sourceVertices.end(), vertices.begin(), vertices.end());
        }
        if (sourceVertices.empty()) return fail("direct_source_geometry_empty");

        MTLRenderPassDescriptor* descriptor =
            [MTLRenderPassDescriptor renderPassDescriptor];
        descriptor.colorAttachments[0].texture = atlas->ping;
        descriptor.colorAttachments[0].loadAction = MTLLoadActionClear;
        descriptor.colorAttachments[0].storeAction = MTLStoreActionStore;
        descriptor.colorAttachments[0].clearColor =
            MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
        id<MTLRenderCommandEncoder> encoder =
            [ctx.cmd renderCommandEncoderWithDescriptor:descriptor];
        if (!encoder) return fail("direct_source_encoder_failed");
        encoder.label = [NSString stringWithFormat:@"puec/%d/source-direct",
                                                   obj.id];
        ctx.encoderBoundaryStats.noteStandaloneOpen(
            StandaloneEncoderSource::Puppet);
        SceneRenderer::EncoderBindings bindings;
        bindings.reset();
        Metal::EffectDomainDrawTransform transform;
        transform.active = true;
        transform.overrideDestinationExtent = true;
        transform.logicalDestinationExtent = glm::vec2(
            plan.logicalWidth, plan.logicalHeight);
        m_activeEffectDomainTransform = &transform;
        m_activeEffectDomainBatchVertices = &sourceVertices;
        const bool drew = drawWEFullscreenIntoEncoder(
            encoder, *ctx.assets, *ctx.scene, *preparedSource->pass, atlas->ping,
            preparedSource->textures, &preparedSource->textureNames,
            preparedSource->samplers, preparedSource->combos,
            std::optional<uint8_t>(static_cast<uint8_t>(
                WallpaperEngine::Data::Model::BlendingMode_Normal)),
            request.objectAlpha, request.objectColor,
            std::nullopt, std::nullopt, std::nullopt, std::nullopt,
            std::nullopt, std::nullopt, WEQuadSpace::Copy, std::nullopt,
            ctx.timeSeconds, &bindings, preparedSource->writeMask, -1, 1.0f,
            std::nullopt, std::nullopt, 1.0f, preparedSource->pipeline);
        m_activeEffectDomainBatchVertices = nullptr;
        m_activeEffectDomainTransform = nullptr;
        [encoder endEncoding];
        ctx.encoderBoundaryStats.noteStandaloneClose(
            StandaloneEncoderSource::Puppet);
        ++ctx.frameStats.renderEncoders;
        ++ctx.frameStats.materialEncoders;
        ctx.encoderBoundaryStats.noteLegacyStandalone(
            StandaloneEncoderSource::Puppet);
        if (!drew) return fail("direct_source_draw_failed");
        ++ctx.frameStats.puppetEffectCompactDirectSourceEmissions;
        ++ctx.frameStats.puppetEffectCompactDirectSourceDraws;
        result.directSourceEmitted = true;
        result.sourceDraws = 1;
    } else {
        id<MTLBlitCommandEncoder> blit = [ctx.cmd blitCommandEncoder];
        if (!blit) return fail("source_copy_encoder_failed");
        blit.label = @"puec/source-pack";
        size_t sourceCopies = 0;
        for (const auto& group : plan.compact.groups) {
            if (group.sourceFootprint.empty() || group.storageRect.empty() ||
                group.sourceFootprint.width() != group.storageRect.width() ||
                group.sourceFootprint.height() != group.storageRect.height()) {
                [blit endEncoding];
                return fail("source_copy_geometry_invalid");
            }
            [blit copyFromTexture:request.source
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(
                                      static_cast<NSUInteger>(group.sourceFootprint.minX),
                                      static_cast<NSUInteger>(group.sourceFootprint.minY), 0)
                       sourceSize:MTLSizeMake(group.sourceFootprint.width(),
                                              group.sourceFootprint.height(), 1)
                        toTexture:atlas->ping
                 destinationSlice:0
                 destinationLevel:0
                destinationOrigin:MTLOriginMake(
                                      static_cast<NSUInteger>(group.storageRect.minX),
                                      static_cast<NSUInteger>(group.storageRect.minY), 0)];
            ++sourceCopies;
        }
        [blit endEncoding];
        ++ctx.frameStats.blitEncoders;
        ctx.frameStats.puppetEffectCompactSourceCopies +=
            static_cast<int>(sourceCopies);
        result.sourceCopies = sourceCopies;
    }

    id<MTLTexture> mainCurrent = atlas->ping;
    id<MTLTexture> mainNext = atlas->pong;
    std::string mainCurrentName = "puec/" + std::to_string(obj.id) + "/ping";
    std::string mainNextName = "puec/" + std::to_string(obj.id) + "/pong";

    for (const PreparedPass& item : prepared) {
        const ScenePass& pass = *item.pass;
        const PuppetEffectPassDomain& domain = *item.domain;
        id<MTLTexture> destination = nil;
        const AuxiliaryLayout* destinationAuxiliary = nullptr;
        if (domain.kind == PuppetEffectPassDomainKind::MainGroups) {
            destination = mainNext;
        } else if (domain.kind == PuppetEffectPassDomainKind::AuxiliaryBranch &&
                   pass.target) {
            destinationAuxiliary = auxiliaryByName(auxiliaryLayouts, *pass.target);
            destination = destinationAuxiliary
                ? atlas->auxiliaryTexture(destinationAuxiliary->name)
                : nil;
        }
        if (!destination) return fail("destination_unavailable");

        std::array<id<MTLTexture>, 16> textures = item.baseTextures;
        for (size_t slot = 0; slot < textures.size(); ++slot) {
            if (item.bindingKinds[slot] == CompactBindingKind::Main) {
                textures[slot] = mainCurrent;
            }
        }
        std::array<std::string, 16> textureNames = item.textureNames;
        for (size_t slot = 0; slot < textureNames.size(); ++slot) {
            if (item.bindingKinds[slot] == CompactBindingKind::Main) {
                textureNames[slot] = mainCurrentName;
            }
        }
        const auto samplers = buildSamplerSlotsCtx(textureNames);

        MTLRenderPassDescriptor* descriptor =
            [MTLRenderPassDescriptor renderPassDescriptor];
        descriptor.colorAttachments[0].texture = destination;
        descriptor.colorAttachments[0].loadAction = MTLLoadActionClear;
        descriptor.colorAttachments[0].storeAction = MTLStoreActionStore;
        descriptor.colorAttachments[0].clearColor =
            MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
        id<MTLRenderCommandEncoder> encoder =
            [ctx.cmd renderCommandEncoderWithDescriptor:descriptor];
        if (!encoder) return fail("effect_encoder_failed");
        encoder.label = [NSString stringWithFormat:@"puec/%d/%zu/%s",
                                                   obj.id, item.index,
                                                   pass.shaderName.c_str()];
        ctx.encoderBoundaryStats.noteStandaloneOpen(StandaloneEncoderSource::Other);
        SceneRenderer::EncoderBindings bindings;
        bindings.reset();
        bool allDraws = true;
        size_t passDraws = 0;

        const auto encodeRect = [&](const PuppetEffectGroup& group,
                                    const std::array<WEQuadVertex, 6>& vertices,
                                    glm::vec2 logicalDestinationExtent) {
            Metal::EffectDomainDrawTransform transform;
            transform.active = true;
            transform.overrideDestinationExtent = true;
            transform.logicalDestinationExtent = logicalDestinationExtent;
            for (size_t slot = 0; slot < textures.size(); ++slot) {
                switch (item.bindingKinds[slot]) {
                    case CompactBindingKind::Main:
                        transform.textureUvTransform[slot] =
                            mainStorageTransform(plan, group);
                        transform.logicalTextureResolution[slot] =
                            textureResolution(plan.logicalWidth, plan.logicalHeight);
                        transform.logicalStorageExtent[slot] = glm::vec4(
                            static_cast<float>(plan.logicalWidth),
                            static_cast<float>(plan.logicalHeight),
                            static_cast<float>(plan.compact.packedWidth),
                            static_cast<float>(plan.compact.packedHeight));
                        break;
                    case CompactBindingKind::Auxiliary:
                        if (!item.auxiliaryBindings[slot]) {
                            allDraws = false;
                            return;
                        }
                        transform.textureUvTransform[slot] =
                            auxiliaryStorageTransform(*item.auxiliaryBindings[slot]);
                        transform.logicalTextureResolution[slot] = textureResolution(
                            item.auxiliaryBindings[slot]->fullWidth,
                            item.auxiliaryBindings[slot]->fullHeight);
                        transform.logicalStorageExtent[slot] = glm::vec4(
                            static_cast<float>(
                                item.auxiliaryBindings[slot]->fullWidth),
                            static_cast<float>(
                                item.auxiliaryBindings[slot]->fullHeight),
                            static_cast<float>(
                                item.auxiliaryBindings[slot]->allocationWidth()),
                            static_cast<float>(
                                item.auxiliaryBindings[slot]->allocationHeight()));
                        break;
                    case CompactBindingKind::Identity:
                        break;
                }
            }
            m_activeEffectDomainTransform = &transform;
            const bool drew = drawWEFullscreenIntoEncoder(
                encoder, *ctx.assets, *ctx.scene, pass, destination,
                textures, &textureNames, samplers, item.combos,
                item.blendOverride, request.objectAlpha, request.objectColor,
                std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                std::nullopt, std::nullopt, WEQuadSpace::Copy, vertices,
                ctx.timeSeconds, &bindings, item.writeMask, -1, 1.0f,
                std::nullopt, std::nullopt, 1.0f, item.pipeline);
            m_activeEffectDomainTransform = nullptr;
            allDraws = allDraws && drew;
            if (drew) ++passDraws;
        };

        const auto encodeMainBatch = [&](size_t groupOffset,
                                         size_t groupCount) {
            const size_t compiledBatchSize = static_cast<size_t>(
                item.combos.at("PUEC_BATCH_GROUPS"));
            if (groupCount == 0 || groupCount > compiledBatchSize ||
                groupOffset + groupCount > domain.groupIndices.size() ||
                compiledBatchSize > Metal::kEffectDomainBatchGroupCount) {
                allDraws = false;
                return;
            }
            std::vector<WEQuadVertex> vertices;
            vertices.reserve(groupCount * 6u);
            Metal::EffectDomainDrawTransform transform;
            transform.active = true;
            transform.overrideDestinationExtent = true;
            transform.logicalDestinationExtent = glm::vec2(
                plan.logicalWidth, plan.logicalHeight);
            transform.batchGroupCount =
                static_cast<uint32_t>(compiledBatchSize);
            const auto maskIt = item.combos.find("PUEC_BATCH_TEXTURE_MASK");
            transform.batchTextureMask = maskIt == item.combos.end()
                ? 0u
                : static_cast<uint16_t>(maskIt->second & 0xffff);

            const PuppetEffectGroup* firstGroup = nullptr;
            for (size_t batchIndex = 0; batchIndex < groupCount;
                 ++batchIndex) {
                const PuppetEffectGroup* group =
                    groupByIndex(
                        plan,
                        domain.groupIndices[groupOffset + batchIndex]);
                if (!group) {
                    allDraws = false;
                    return;
                }
                if (!firstGroup) firstGroup = group;
                const auto groupVertices = mainGroupVertices(plan, *group);
                vertices.insert(
                    vertices.end(), groupVertices.begin(), groupVertices.end());
                transform.batchStorageRects[batchIndex] = glm::vec4(
                    static_cast<float>(group->storageRect.minX),
                    static_cast<float>(group->storageRect.minY),
                    static_cast<float>(group->storageRect.maxX),
                    static_cast<float>(group->storageRect.maxY));
                transform.batchTextureTransforms[batchIndex] =
                    mainStorageTransform(plan, *group);
            }
            if (!firstGroup || transform.batchTextureMask == 0) {
                allDraws = false;
                return;
            }
            for (size_t slot = 0; slot < textures.size(); ++slot) {
                switch (item.bindingKinds[slot]) {
                    case CompactBindingKind::Main:
                        transform.textureUvTransform[slot] =
                            mainStorageTransform(plan, *firstGroup);
                        transform.logicalTextureResolution[slot] =
                            textureResolution(
                                plan.logicalWidth, plan.logicalHeight);
                        transform.logicalStorageExtent[slot] = glm::vec4(
                            static_cast<float>(plan.logicalWidth),
                            static_cast<float>(plan.logicalHeight),
                            static_cast<float>(plan.compact.packedWidth),
                            static_cast<float>(plan.compact.packedHeight));
                        break;
                    case CompactBindingKind::Auxiliary:
                        if (!item.auxiliaryBindings[slot]) {
                            allDraws = false;
                            return;
                        }
                        transform.textureUvTransform[slot] =
                            auxiliaryStorageTransform(
                                *item.auxiliaryBindings[slot]);
                        transform.logicalTextureResolution[slot] =
                            textureResolution(
                                item.auxiliaryBindings[slot]->fullWidth,
                                item.auxiliaryBindings[slot]->fullHeight);
                        transform.logicalStorageExtent[slot] = glm::vec4(
                            static_cast<float>(
                                item.auxiliaryBindings[slot]->fullWidth),
                            static_cast<float>(
                                item.auxiliaryBindings[slot]->fullHeight),
                            static_cast<float>(item.auxiliaryBindings[slot]
                                                   ->allocationWidth()),
                            static_cast<float>(item.auxiliaryBindings[slot]
                                                   ->allocationHeight()));
                        break;
                    case CompactBindingKind::Identity:
                        break;
                }
            }

            m_activeEffectDomainTransform = &transform;
            m_activeEffectDomainBatchVertices = &vertices;
            const bool drew = drawWEFullscreenIntoEncoder(
                encoder, *ctx.assets, *ctx.scene, pass, destination,
                textures, &textureNames, samplers, item.combos,
                item.blendOverride, request.objectAlpha, request.objectColor,
                std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                std::nullopt, std::nullopt, WEQuadSpace::Copy, std::nullopt,
                ctx.timeSeconds, &bindings, item.writeMask, -1, 1.0f,
                std::nullopt, std::nullopt, 1.0f, item.pipeline);
            m_activeEffectDomainBatchVertices = nullptr;
            m_activeEffectDomainTransform = nullptr;
            allDraws = allDraws && drew;
            if (drew) ++passDraws;
        };

        if (domain.kind == PuppetEffectPassDomainKind::MainGroups) {
            if (item.combos.contains("PUEC_BATCH_GROUPS")) {
                const size_t batchSize = static_cast<size_t>(
                    item.combos.at("PUEC_BATCH_GROUPS"));
                for (size_t groupOffset = 0;
                     groupOffset < domain.groupIndices.size() && allDraws;
                     groupOffset += batchSize) {
                    encodeMainBatch(
                        groupOffset,
                        std::min(batchSize,
                                 domain.groupIndices.size() - groupOffset));
                }
            } else {
                for (const uint32_t groupIndex : domain.groupIndices) {
                    const PuppetEffectGroup* group =
                        groupByIndex(plan, groupIndex);
                    if (!group) {
                        allDraws = false;
                        break;
                    }
                    encodeRect(
                        *group, mainGroupVertices(plan, *group),
                        glm::vec2(plan.logicalWidth, plan.logicalHeight));
                    if (!allDraws) break;
                }
            }
        } else if (destinationAuxiliary && !domain.groupIndices.empty()) {
            const bool samplesMain = std::any_of(
                item.bindingKinds.begin(), item.bindingKinds.end(),
                [](CompactBindingKind kind) {
                    return kind == CompactBindingKind::Main;
                });
            if (samplesMain) {
                for (const uint32_t groupIndex : domain.groupIndices) {
                    const PuppetEffectGroup* group =
                        groupByIndex(plan, groupIndex);
                    const auto vertices = group
                        ? auxiliaryGroupVertices(
                              *destinationAuxiliary, plan, *group)
                        : std::nullopt;
                    if (!group) {
                        allDraws = false;
                        break;
                    }
                    if (!vertices) continue;
                    encodeRect(
                        *group, *vertices,
                        glm::vec2(destinationAuxiliary->fullWidth,
                                  destinationAuxiliary->fullHeight));
                    if (!allDraws) break;
                }
            } else {
                const PuppetEffectGroup* group =
                    groupByIndex(plan, domain.groupIndices.front());
                if (!group) {
                    allDraws = false;
                } else {
                    encodeRect(
                        *group, auxiliaryVertices(*destinationAuxiliary),
                        glm::vec2(destinationAuxiliary->fullWidth,
                                  destinationAuxiliary->fullHeight));
                }
            }
        } else {
            allDraws = false;
        }

        [encoder endEncoding];
        ctx.encoderBoundaryStats.noteStandaloneClose(StandaloneEncoderSource::Other);
        ++ctx.frameStats.renderEncoders;
        ++ctx.frameStats.effectEncoders;
        ctx.encoderBoundaryStats.noteLegacyStandalone(StandaloneEncoderSource::Other);
        ++result.effectEncoders;
        result.groupDraws += passDraws;
        if (!allDraws) return fail("draw_failed");

        if (domain.kind == PuppetEffectPassDomainKind::MainGroups) {
            mainCurrent = destination;
            std::swap(mainCurrentName, mainNextName);
            mainNext = mainCurrent == atlas->ping ? atlas->pong : atlas->ping;
        }
    }

    m_activeEffectDomainTransform = nullptr;
    m_activeEffectDomainBatchVertices = nullptr;
    result.committed = true;
    result.current = mainCurrent;
    result.currentName = mainCurrentName;
    result.reason = "committed";
    result.activeDrawPasses = prepared.size();
    result.drawCursorAdvance = drawCursorAdvance;
    ++ctx.frameStats.puppetEffectCompactCommits;
    ctx.frameStats.puppetEffectCompactGroupDraws +=
        static_cast<int>(result.groupDraws);
    ctx.frameStats.puppetEffectCompactFullPixelPasses += result.fullPixelPasses;
    ctx.frameStats.puppetEffectCompactPixelPasses += result.compactPixelPasses;

    if (envFlag("SCENE_PUPPET_EFFECT_DOMAIN_TRACE", false)) {
        static std::unordered_set<std::string> logged;
        const std::string key = plan.planIdentitySha256 + ":commit";
        if (logged.insert(key).second) {
            const auto ledger = m_puppetEffectCompactAtlas->ledger();
            sLog.out("[PUEC] commit obj=", obj.id,
                     " name=", obj.name,
                     " plan=", plan.planIdentitySha256,
                     " logical=", plan.logicalWidth, "x", plan.logicalHeight,
                     " packed=", plan.compact.packedWidth, "x",
                     plan.compact.packedHeight,
                     " groups=", plan.compact.groups.size(),
                     " passes=", result.activeDrawPasses,
                     " encoders=", result.effectEncoders,
                     " draws=", result.groupDraws,
                     " sourceCopies=", result.sourceCopies,
                     " sourceDirect=", result.directSourceEmitted ? 1 : 0,
                     " sourceDraws=", result.sourceDraws,
                     " ppFull=", result.fullPixelPasses,
                     " ppCompact=", result.compactPixelPasses,
                     " atlasBytes=", ledger.totalBytes,
                     " epoch=", ledger.epoch);
        }
    }
    return result;
}

}  // namespace SceneRuntime
