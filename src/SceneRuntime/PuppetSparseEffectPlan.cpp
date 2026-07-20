#include "PuppetSparseEffectPlan.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string_view>
#include <tuple>
#include <unordered_map>

#include "EffectOptimization/EffectSourceIdentity.h"
#include "RenderTargetNames.h"
#include "SceneObject.h"
#include "SceneShaderMetadata.h"

namespace SceneRuntime {
namespace {

uint64_t scaledArea(uint64_t area, double scaleX, double scaleY) {
    const long double value = static_cast<long double>(area) *
                              std::max(0.0, scaleX) *
                              std::max(0.0, scaleY);
    if (!std::isfinite(static_cast<double>(value)) ||
        value >= static_cast<long double>(
                     std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(std::ceil(value));
}

bool specialName(std::string_view value, std::string_view needle) {
    return !value.empty() && value.find(needle) != std::string_view::npos;
}

// "previous" is the current intra-frame image-chain input in WE, not temporal
// history. Only explicit feedback/history names and the reach proof's
// HistoryFeedback reason carry the cross-frame dependency bit.
bool historyName(std::string_view value) {
    return specialName(value, "history") ||
           specialName(value, "History") ||
           specialName(value, "feedback") ||
           specialName(value, "Feedback") ||
           specialName(value, "previousFrame") ||
           specialName(value, "PreviousFrame");
}

bool mediaName(std::string_view value) {
    return specialName(value, "$media") || specialName(value, "media/") ||
           specialName(value, "video/");
}

bool namedTargetName(std::string_view value) {
    return value != "previous" && !value.empty() &&
           isRtName(std::string(value));
}

uint32_t temporalDependenciesForPass(
    const SceneObject& object,
    const ScenePass& pass,
    size_t passIndex,
    const EffectPassSampleReach& reach,
    uint32_t shaderMask) {
    uint32_t result = PuppetEffectTemporalDependencyNone;
    if ((shaderMask & ShaderRuntimeDependencyTime) != 0) {
        result |= PuppetEffectTemporalDependencyTime;
    }
    if ((shaderMask & ShaderRuntimeDependencyFrameTime) != 0) {
        result |= PuppetEffectTemporalDependencyFrameTime;
    }
    if ((shaderMask & ShaderRuntimeDependencyAudio) != 0) {
        result |= PuppetEffectTemporalDependencyAudio;
    }
    if ((shaderMask & ShaderRuntimeDependencyPointer) != 0) {
        result |= PuppetEffectTemporalDependencyPointer;
    }
    if ((shaderMask & ShaderRuntimeDependencyTextureInput) != 0 ||
        !pass.textures.empty() || !pass.binds.empty() || pass.source) {
        result |= PuppetEffectTemporalDependencySource;
    }

    if (!pass.constants.empty() || !pass.overrideConstants.empty() ||
        !pass.constantAnimations.empty() ||
        !pass.timeStageConstantNames.empty() ||
        !pass.scriptSharedColorBindings.empty()) {
        result |= PuppetEffectTemporalDependencyProperty;
    }
    if (!pass.constantAnimations.empty() ||
        !pass.timeStageConstantNames.empty()) {
        result |= PuppetEffectTemporalDependencyTime;
    }
    if (pass.effectVisible) {
        result |= PuppetEffectTemporalDependencyVisibility |
                  PuppetEffectTemporalDependencyProperty;
    }
    for (const auto& binding : object.audioConstantBindings) {
        if (binding.passIndex == static_cast<int>(passIndex)) {
            result |= PuppetEffectTemporalDependencyAudio |
                      PuppetEffectTemporalDependencyProperty;
        }
    }

    const auto noteName = [&](const std::string& name) {
        if (historyName(name)) {
            result |= PuppetEffectTemporalDependencyHistory;
        }
        if (mediaName(name)) {
            result |= PuppetEffectTemporalDependencyMedia;
        }
        if (namedTargetName(name)) {
            result |= PuppetEffectTemporalDependencyNamedTarget;
        }
    };
    for (const auto& binding : pass.textures) {
        noteName(binding.name);
        noteName(binding.fallbackName);
        if (!binding.userTexturePropertyName.empty()) {
            result |= PuppetEffectTemporalDependencyProperty |
                      PuppetEffectTemporalDependencySource;
        }
    }
    for (const auto& [slot, name] : pass.binds) {
        (void)slot;
        noteName(name);
    }
    if (pass.source) noteName(*pass.source);
    if (pass.target) {
        noteName(*pass.target);
        result |= PuppetEffectTemporalDependencyNamedTarget;
    }
    if (reach.usesNamedTarget) {
        result |= PuppetEffectTemporalDependencyNamedTarget;
    }
    if (reach.reason == EffectSampleReachReason::HistoryFeedback) {
        result |= PuppetEffectTemporalDependencyHistory;
    }
    if (reach.reachClass == EffectSampleReachClass::Global) {
        result |= PuppetEffectTemporalDependencyGlobal;
    }
    if (!reach.supported || reach.reachClass == EffectSampleReachClass::Unknown) {
        result |= PuppetEffectTemporalDependencyUnknown;
    }
    return result;
}

bool rectsOverlap(const PuppetEffectPixelRect& lhs,
                  const PuppetEffectPixelRect& rhs) {
    return !lhs.empty() && !rhs.empty() && lhs.minX < rhs.maxX &&
           rhs.minX < lhs.maxX && lhs.minY < rhs.maxY &&
           rhs.minY < lhs.maxY;
}

PuppetEffectPixelRect boundingRect(
    const std::vector<PuppetEffectPixelRect>& rects) {
    PuppetEffectPixelRect result;
    bool initialized = false;
    for (const auto& rect : rects) {
        if (rect.empty()) continue;
        if (!initialized) {
            result = rect;
            initialized = true;
            continue;
        }
        result.minX = std::min(result.minX, rect.minX);
        result.minY = std::min(result.minY, rect.minY);
        result.maxX = std::max(result.maxX, rect.maxX);
        result.maxY = std::max(result.maxY, rect.maxY);
    }
    return initialized ? result : PuppetEffectPixelRect{};
}

// Deterministic non-overlapping rectangle decomposition of an axis-aligned
// union. It creates horizontal runs per Y band and extends identical runs
// vertically, keeping batch geometry small without ever filling bbox gaps.
std::vector<PuppetEffectPixelRect> decomposeRectUnion(
    const std::vector<PuppetEffectPixelRect>& input) {
    std::vector<PuppetEffectPixelRect> rects;
    std::vector<int32_t> xs;
    std::vector<int32_t> ys;
    for (const auto& rect : input) {
        if (rect.empty()) continue;
        rects.push_back(rect);
        xs.push_back(rect.minX);
        xs.push_back(rect.maxX);
        ys.push_back(rect.minY);
        ys.push_back(rect.maxY);
    }
    if (rects.empty()) return {};
    std::sort(xs.begin(), xs.end());
    xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
    std::sort(ys.begin(), ys.end());
    ys.erase(std::unique(ys.begin(), ys.end()), ys.end());

    std::vector<PuppetEffectPixelRect> output;
    std::map<std::pair<int32_t, int32_t>, size_t> openRuns;
    for (size_t yi = 0; yi + 1 < ys.size(); ++yi) {
        const int32_t y0 = ys[yi];
        const int32_t y1 = ys[yi + 1];
        if (y1 <= y0) continue;
        std::vector<std::pair<int32_t, int32_t>> runs;
        bool inRun = false;
        int32_t runStart = 0;
        for (size_t xi = 0; xi + 1 < xs.size(); ++xi) {
            const int32_t x0 = xs[xi];
            const int32_t x1 = xs[xi + 1];
            const bool covered = std::any_of(
                rects.begin(), rects.end(), [&](const auto& rect) {
                    return rect.minX <= x0 && rect.maxX >= x1 &&
                           rect.minY <= y0 && rect.maxY >= y1;
                });
            if (covered && !inRun) {
                runStart = x0;
                inRun = true;
            }
            if (inRun && (!covered || xi + 2 == xs.size())) {
                const int32_t runEnd = covered && xi + 2 == xs.size()
                    ? x1
                    : x0;
                if (runEnd > runStart) runs.emplace_back(runStart, runEnd);
                inRun = false;
            }
        }

        std::map<std::pair<int32_t, int32_t>, size_t> nextOpen;
        for (const auto& run : runs) {
            const auto found = openRuns.find(run);
            if (found != openRuns.end() &&
                output[found->second].maxY == y0) {
                output[found->second].maxY = y1;
                nextOpen.emplace(run, found->second);
            } else {
                output.push_back({run.first, y0, run.second, y1});
                nextOpen.emplace(run, output.size() - 1);
            }
        }
        openRuns = std::move(nextOpen);
    }
    std::sort(output.begin(), output.end(), [](const auto& lhs,
                                               const auto& rhs) {
        return std::tie(lhs.minY, lhs.minX, lhs.maxY, lhs.maxX) <
               std::tie(rhs.minY, rhs.minX, rhs.maxY, rhs.maxX);
    });
    return output;
}

uint64_t rectAreaSum(const std::vector<PuppetEffectPixelRect>& rects) {
    uint64_t result = 0;
    for (const auto& rect : rects) {
        const uint64_t area = rect.area();
        if (result > std::numeric_limits<uint64_t>::max() - area) {
            return std::numeric_limits<uint64_t>::max();
        }
        result += area;
    }
    return result;
}

std::optional<uint32_t> originalGroupForIsland(
    const PuppetEffectDomainPlan& domain,
    uint32_t islandIndex) {
    for (const auto& group : domain.groups) {
        if (std::find(group.islandIndices.begin(), group.islandIndices.end(),
                      islandIndex) != group.islandIndices.end()) {
            return group.groupIndex;
        }
    }
    return std::nullopt;
}

std::string logicalV1FallbackReason(
    const ScenePass& pass,
    const EffectPassSampleReach& reach,
    uint32_t temporalDependencies) {
    if (!reach.supported ||
        (temporalDependencies & PuppetEffectTemporalDependencyUnknown) != 0) {
        return "sample_reach_unbounded";
    }
    if (reach.reachClass == EffectSampleReachClass::Global ||
        (temporalDependencies & PuppetEffectTemporalDependencyGlobal) != 0) {
        return "global_dependency";
    }
    if ((temporalDependencies & PuppetEffectTemporalDependencyHistory) != 0) {
        return "history_unmodeled";
    }
    if ((temporalDependencies & PuppetEffectTemporalDependencyMedia) != 0) {
        return "media_generation_unknown";
    }
    if ((temporalDependencies & PuppetEffectTemporalDependencyNamedTarget) != 0 ||
        pass.target.has_value() ||
        (pass.source.has_value() && *pass.source != "previous")) {
        return "named_target_unmodeled";
    }
    if (pass.auxiliary) return "auxiliary_pass_unmodeled";
    if (pass.type != PassType::Material || pass.shaderName.empty()) {
        return "unsupported_command";
    }
    if (pass.blending !=
        WallpaperEngine::Data::Model::BlendingMode_Normal) {
        return "unsupported_blend";
    }
    if (reach.usesMip || reach.usesDerivative || reach.usesRepeatOrMirror) {
        return "sampler_semantics_unmodeled";
    }
    return {};
}

PuppetSparseEffectPassSupportClass supportClassFor(
    const PuppetSparseEffectPassPlan& pass,
    const EffectPassSampleReach& reach) {
    if (!pass.active || !pass.draw) {
        return PuppetSparseEffectPassSupportClass::Identity;
    }
    if (!reach.supported || reach.reachClass == EffectSampleReachClass::Unknown) {
        return PuppetSparseEffectPassSupportClass::Unsupported;
    }
    if (reach.reachClass == EffectSampleReachClass::Global) {
        return PuppetSparseEffectPassSupportClass::GlobalActive;
    }
    if (pass.identityOutsideSupportProven) {
        return PuppetSparseEffectPassSupportClass::LocalActive;
    }
    if (reach.reachClass == EffectSampleReachClass::Pointwise) {
        return pass.usesAllGroups
            ? PuppetSparseEffectPassSupportClass::CrossGroupActive
            : PuppetSparseEffectPassSupportClass::PointwiseActive;
    }
    return PuppetSparseEffectPassSupportClass::CrossGroupActive;
}

void appendAuthoredPassIdentity(std::ostringstream& out,
                                const ScenePass& pass) {
    out << "authored:" << pass.shaderName << ':'
        << static_cast<int>(pass.type) << ':'
        << static_cast<int>(pass.blending) << ':'
        << static_cast<int>(pass.cullmode) << ':'
        << static_cast<int>(pass.depthtest) << ':'
        << static_cast<int>(pass.depthwrite) << ':'
        << static_cast<int>(pass.alphaWriting) << ':'
        << pass.auxiliary << ':'
        << static_cast<int>(pass.certifiedIdentityClass) << ':';
    if (pass.effectInstanceId) out << *pass.effectInstanceId;
    out << ':';
    if (pass.effectName) out << *pass.effectName;
    out << ':';
    if (pass.source) out << *pass.source;
    out << ':';
    if (pass.target) out << *pass.target;
    out << '\n';
    const auto appendIntMap = [&](const char* name, const auto& values) {
        out << name << ':' << values.size() << ':';
        for (const auto& [key, value] : values) {
            out << key << '=' << value << ';';
        }
        out << '\n';
    };
    appendIntMap("combos", pass.combos);
    appendIntMap("combo-defaults", pass.comboDefaults);
    appendIntMap("override-combos", pass.overrideCombos);
    out << "textures:" << pass.textures.size() << ':';
    for (const auto& binding : pass.textures) {
        out << binding.index << ',' << binding.name << ','
            << binding.fallbackName << ','
            << binding.userTexturePropertyName << ';';
    }
    out << "\nbinds:" << pass.binds.size() << ':';
    for (const auto& [slot, name] : pass.binds) {
        out << slot << ',' << name << ';';
    }
    out << "\nconstant-shape:" << pass.constants.size() << ':';
    for (const auto& [key, _] : pass.constants) out << key << ';';
    out << ":override:" << pass.overrideConstants.size() << ':';
    for (const auto& [key, _] : pass.overrideConstants) out << key << ';';
    out << ":animations:" << pass.constantAnimations.size()
        << ":time-stage:";
    for (const auto& name : pass.timeStageConstantNames) out << name << ';';
    out << ":script-colors:" << pass.scriptSharedColorBindings.size()
        << ":visible-setting:" << (pass.effectVisible ? 1 : 0) << '\n';
}

std::string identityFor(const PuppetSparseEffectPlan& plan,
                        const EffectChainSampleReach* reach,
                        const SceneObject* object) {
    std::ostringstream out;
    out << "scene_macos.puppet-sparse-effect-plan.v3-authored-closure\n"
        << plan.abiVersion << '\n'
        << static_cast<int>(plan.reason) << '\n'
        << plan.passes.size() << ':' << plan.groups.size() << ':'
        << plan.wholeResultCacheEligible << ':'
        << plan.logicalSparseProofAvailable << ':'
        << plan.logicalSparsePrefixProofAvailable << ':'
        << plan.logicalSparseEligible << ':'
        << plan.logicalSparsePartialPrefix << ':'
        << plan.logicalSparsePrefixEndPassIndex << ':'
        << plan.logicalSparseBoundaryReason << ':'
        << plan.prefixFullPixelPasses << ':'
        << plan.prefixLocalPixelPasses << '\n';
    for (const auto& pass : plan.passes) {
        out << pass.passIndex << ':' << pass.active << ':' << pass.draw << ':'
            << pass.identityOutsideSupportProven << ':' << pass.usesAllGroups
            << ':' << pass.logicalV1Supported << ':'
            << static_cast<int>(pass.supportClass) << ':'
            << pass.logicalV1FallbackReason << ':'
            << pass.ownFrameDynamic << ':'
            << pass.outputFrameDynamic << ':'
            << pass.temporalDependencies << ':'
            << pass.targetScaleX << ':' << pass.targetScaleY << ':';
        if (pass.dependencyStageIndex) out << *pass.dependencyStageIndex;
        out << ':' << pass.fullPixels << ':' << pass.localPixels << ':';
        for (const uint32_t group : pass.groupIndices) out << group << ',';
        if (reach && pass.passIndex < reach->passes.size()) {
            const auto& passReach = reach->passes[pass.passIndex];
            out << ':' << passReach.vertexSourceSha256
                << ':' << passReach.fragmentSourceSha256
                << ':' << passReach.sourceClosureSha256
                << ':' << static_cast<int>(passReach.reachClass)
                << ':' << static_cast<int>(passReach.reason)
                << ':' << passReach.targetScaleX
                << ':' << passReach.targetScaleY
                << ':' << passReach.logicalReachX
                << ':' << passReach.logicalReachY
                << ':' << passReach.samplerGuardX
                << ':' << passReach.samplerGuardY
                << ':' << passReach.usesMask
                << ':' << passReach.usesNamedTarget
                << ':' << passReach.usesLogicalFragmentCoordinate
                << ':' << passReach.usesLogicalResolution
                << ':' << passReach.usesMip
                << ':' << passReach.usesDerivative
                << ':' << passReach.usesRepeatOrMirror;
        }
        out << '\n';
        if (object && pass.passIndex < object->effectPasses.size()) {
            appendAuthoredPassIdentity(
                out, object->effectPasses[pass.passIndex]);
        }
    }
    for (const auto& group : plan.groups) {
        out << 'g' << group.groupIndex << ':'
            << group.logicalCore.minX << ',' << group.logicalCore.minY << ','
            << group.logicalCore.maxX << ',' << group.logicalCore.maxY << ':'
            << group.sourceFootprint.minX << ','
            << group.sourceFootprint.minY << ','
            << group.sourceFootprint.maxX << ','
            << group.sourceFootprint.maxY << ':'
            << group.logicalCorePixels << ':'
            << group.sourceFootprintPixels << ':';
        for (const uint32_t member : group.memberGroupIndices) out << member << ',';
        out << ':';
        for (const auto& rect : group.logicalCoreRects) {
            out << rect.minX << ',' << rect.minY << ',' << rect.maxX << ','
                << rect.maxY << ';';
        }
        out << ':';
        for (const auto& rect : group.sourceFootprintRects) {
            out << rect.minX << ',' << rect.minY << ',' << rect.maxX << ','
                << rect.maxY << ';';
        }
        out << ':';
        for (const uint32_t island : group.islandIndices) out << island << ',';
        out << ':';
        for (const uint32_t bone : group.boneIndices) out << bone << ',';
        out << ':';
        for (const size_t pass : group.passIndices) out << pass << ',';
        out << '\n';
    }
    return EffectOptimization::sha256Bytes(out.str());
}

}  // namespace

const char* puppetEffectTemporalDependencyName(uint32_t singleBit) noexcept {
    switch (singleBit) {
        case PuppetEffectTemporalDependencyProperty: return "property";
        case PuppetEffectTemporalDependencySource: return "source";
        case PuppetEffectTemporalDependencyTime: return "time";
        case PuppetEffectTemporalDependencyFrameTime: return "frame-time";
        case PuppetEffectTemporalDependencyAudio: return "audio";
        case PuppetEffectTemporalDependencyPointer: return "pointer";
        case PuppetEffectTemporalDependencyHistory: return "history";
        case PuppetEffectTemporalDependencyNamedTarget: return "named-target";
        case PuppetEffectTemporalDependencyMedia: return "media";
        case PuppetEffectTemporalDependencyVisibility: return "visibility";
        case PuppetEffectTemporalDependencyGlobal: return "global";
        case PuppetEffectTemporalDependencyUnknown: return "unknown";
        default: return "none";
    }
}

std::vector<std::string> puppetEffectTemporalDependencyNames(uint32_t mask) {
    std::vector<std::string> result;
    for (uint32_t bit = 1u;
         bit <= PuppetEffectTemporalDependencyUnknown;
         bit <<= 1u) {
        if ((mask & bit) != 0) {
            result.emplace_back(puppetEffectTemporalDependencyName(bit));
        }
    }
    if (result.empty()) result.emplace_back("none");
    return result;
}

const char* puppetSparseEffectPlanReasonName(
    PuppetSparseEffectPlanReason reason) noexcept {
    switch (reason) {
        case PuppetSparseEffectPlanReason::None: return "none";
        case PuppetSparseEffectPlanReason::MissingObject: return "missing-object";
        case PuppetSparseEffectPlanReason::InvalidDomainPlan: return "invalid-domain-plan";
        case PuppetSparseEffectPlanReason::DependencyUnsupported: return "dependency-unsupported";
        case PuppetSparseEffectPlanReason::ReachMismatch: return "reach-mismatch";
        case PuppetSparseEffectPlanReason::TemporalMaskMismatch: return "temporal-mask-mismatch";
        case PuppetSparseEffectPlanReason::DependencyShapeMismatch: return "dependency-shape-mismatch";
        case PuppetSparseEffectPlanReason::GroupMappingInvalid: return "group-mapping-invalid";
    }
    return "unknown";
}

const char* puppetSparseEffectPassSupportClassName(
    PuppetSparseEffectPassSupportClass value) noexcept {
    switch (value) {
        case PuppetSparseEffectPassSupportClass::Identity: return "identity";
        case PuppetSparseEffectPassSupportClass::PointwiseActive: return "pointwise-active";
        case PuppetSparseEffectPassSupportClass::LocalActive: return "local-active";
        case PuppetSparseEffectPassSupportClass::CrossGroupActive: return "cross-group-active";
        case PuppetSparseEffectPassSupportClass::GlobalActive: return "global-active";
        case PuppetSparseEffectPassSupportClass::Unsupported: return "unsupported";
    }
    return "unsupported";
}

PuppetSparseEffectPlan buildPuppetSparseEffectPlan(
    const PuppetSparseEffectPlanInputs& inputs) {
    PuppetSparseEffectPlan plan;
    const auto reject = [&](PuppetSparseEffectPlanReason reason,
                            std::string detail) {
        plan.analyzed = true;
        plan.supported = false;
        plan.reason = reason;
        plan.detail = std::move(detail);
        plan.identitySha256 = identityFor(
            plan, inputs.reach, inputs.object);
        return plan;
    };

    if (!inputs.object) {
        return reject(PuppetSparseEffectPlanReason::MissingObject,
                      "SceneObject is required");
    }
    if (!inputs.domain || !inputs.domain->valid ||
        inputs.domain->groups.empty() || inputs.domain->islands.empty()) {
        return reject(PuppetSparseEffectPlanReason::InvalidDomainPlan,
                      "valid dependency-domain groups are required");
    }
    if (!inputs.dependency || !inputs.dependency->supported) {
        return reject(PuppetSparseEffectPlanReason::DependencyUnsupported,
                      inputs.dependency ? inputs.dependency->detail
                                        : "dependency plan is required");
    }
    const auto& object = *inputs.object;
    if (!inputs.reach ||
        inputs.reach->passes.size() != object.effectPasses.size()) {
        return reject(PuppetSparseEffectPlanReason::ReachMismatch,
                      "sample-reach pass count does not match object");
    }
    if (inputs.shaderRuntimeDependencyMasks.size() !=
        object.effectPasses.size()) {
        return reject(PuppetSparseEffectPlanReason::TemporalMaskMismatch,
                      "one shader dependency mask is required per pass");
    }
    if (inputs.dependency->islands.size() != inputs.domain->islands.size()) {
        return reject(PuppetSparseEffectPlanReason::DependencyShapeMismatch,
                      "dependency island count does not match domain");
    }

    // Build connected components of overlapping dependency-domain footprints.
    // The exact rect union is retained for execution rather than expanding to
    // a component bbox, which would erase the sparse-domain win.
    const size_t sourceGroupCount = inputs.domain->groups.size();
    std::vector<size_t> parent(sourceGroupCount);
    std::iota(parent.begin(), parent.end(), 0);
    const auto findRoot = [&](size_t value, const auto& self) -> size_t {
        if (parent[value] == value) return value;
        parent[value] = self(parent[value], self);
        return parent[value];
    };
    const auto unite = [&](size_t lhs, size_t rhs) {
        const size_t lhsRoot = findRoot(lhs, findRoot);
        const size_t rhsRoot = findRoot(rhs, findRoot);
        if (lhsRoot == rhsRoot) return;
        parent[std::max(lhsRoot, rhsRoot)] = std::min(lhsRoot, rhsRoot);
    };
    for (size_t lhs = 0; lhs < sourceGroupCount; ++lhs) {
        for (size_t rhs = lhs + 1; rhs < sourceGroupCount; ++rhs) {
            if (rectsOverlap(inputs.domain->groups[lhs].sourceFootprint,
                             inputs.domain->groups[rhs].sourceFootprint)) {
                unite(lhs, rhs);
            }
        }
    }
    std::map<size_t, std::vector<size_t>> components;
    for (size_t index = 0; index < sourceGroupCount; ++index) {
        components[findRoot(index, findRoot)].push_back(index);
    }
    std::unordered_map<uint32_t, uint32_t> sourceGroupToExecution;
    plan.groups.reserve(components.size());
    for (const auto& [root, members] : components) {
        (void)root;
        PuppetSparseEffectGroupProgram group;
        group.groupIndex = static_cast<uint32_t>(plan.groups.size());
        std::vector<PuppetEffectPixelRect> coreRects;
        std::vector<PuppetEffectPixelRect> footprintRects;
        std::set<uint32_t> islands;
        std::set<uint32_t> bones;
        for (const size_t memberPosition : members) {
            const auto& sourceGroup = inputs.domain->groups[memberPosition];
            sourceGroupToExecution[sourceGroup.groupIndex] = group.groupIndex;
            group.memberGroupIndices.push_back(sourceGroup.groupIndex);
            coreRects.push_back(sourceGroup.logicalCore);
            footprintRects.push_back(sourceGroup.sourceFootprint);
            islands.insert(sourceGroup.islandIndices.begin(),
                           sourceGroup.islandIndices.end());
            for (const uint32_t islandIndex : sourceGroup.islandIndices) {
                const auto island = std::find_if(
                    inputs.domain->islands.begin(), inputs.domain->islands.end(),
                    [&](const PuppetEffectIsland& value) {
                        return value.islandIndex == islandIndex;
                    });
                if (island == inputs.domain->islands.end()) {
                    return reject(
                        PuppetSparseEffectPlanReason::GroupMappingInvalid,
                        "group references missing island");
                }
                bones.insert(island->boneIndices.begin(),
                             island->boneIndices.end());
            }
        }
        std::sort(group.memberGroupIndices.begin(),
                  group.memberGroupIndices.end());
        group.logicalCoreRects = decomposeRectUnion(coreRects);
        group.sourceFootprintRects = decomposeRectUnion(footprintRects);
        group.logicalCore = boundingRect(group.logicalCoreRects);
        group.sourceFootprint = boundingRect(group.sourceFootprintRects);
        group.logicalCorePixels = rectAreaSum(group.logicalCoreRects);
        group.sourceFootprintPixels = rectAreaSum(group.sourceFootprintRects);
        group.islandIndices.assign(islands.begin(), islands.end());
        group.boneIndices.assign(bones.begin(), bones.end());
        plan.groups.push_back(std::move(group));
    }

    std::vector<std::optional<uint32_t>> passToStage(
        object.effectPasses.size());
    for (uint32_t stageIndex = 0;
         stageIndex < inputs.dependency->stages.size(); ++stageIndex) {
        for (const size_t passIndex :
             inputs.dependency->stages[stageIndex].passIndices) {
            if (passIndex >= passToStage.size() || passToStage[passIndex]) {
                return reject(
                    PuppetSparseEffectPlanReason::DependencyShapeMismatch,
                    "dependency stage pass mapping is invalid or duplicated");
            }
            passToStage[passIndex] = stageIndex;
        }
    }

    std::vector<uint32_t> allGroups;
    allGroups.reserve(plan.groups.size());
    for (const auto& group : plan.groups) {
        allGroups.push_back(group.groupIndex);
    }

    plan.passes.reserve(object.effectPasses.size());
    bool hasAlwaysFrameDynamic = false;
    bool hasUnknownOrGlobal = false;
    bool prefixOpen = true;
    plan.logicalSparsePrefixEndPassIndex = object.effectPasses.size();
    for (size_t passIndex = 0; passIndex < object.effectPasses.size();
         ++passIndex) {
        const ScenePass& pass = object.effectPasses[passIndex];
        const EffectPassSampleReach& reach = inputs.reach->passes[passIndex];
        PuppetSparseEffectPassPlan passPlan;
        passPlan.passIndex = passIndex;
        passPlan.active = scenePassEffectVisible(pass) && reach.active;
        passPlan.draw = passPlan.active && pass.type != PassType::Swap;
        passPlan.dependencyStageIndex = passToStage[passIndex];
        passPlan.temporalDependencies = temporalDependenciesForPass(
            object, pass, passIndex, reach,
            inputs.shaderRuntimeDependencyMasks[passIndex]);
        passPlan.targetScaleX = reach.targetScaleX;
        passPlan.targetScaleY = reach.targetScaleY;
        passPlan.ownFrameDynamic =
            (passPlan.temporalDependencies &
             kPuppetEffectAlwaysFrameDynamicMask) != 0;
        hasAlwaysFrameDynamic = hasAlwaysFrameDynamic ||
                                (passPlan.draw && passPlan.ownFrameDynamic);
        hasUnknownOrGlobal = hasUnknownOrGlobal ||
            (passPlan.draw &&
             (passPlan.temporalDependencies &
              (PuppetEffectTemporalDependencyUnknown |
               PuppetEffectTemporalDependencyGlobal)) != 0);

        if (passPlan.draw) {
            ++plan.activeDrawPassCount;
            passPlan.fullPixels = scaledArea(
                inputs.domain->fullArea,
                reach.targetScaleX, reach.targetScaleY);
            if (passPlan.dependencyStageIndex) {
                const auto& stage = inputs.dependency->stages[
                    *passPlan.dependencyStageIndex];
                if (stage.localizedByMask) {
                    passPlan.identityOutsideSupportProven = true;
                    passPlan.usesAllGroups = false;
                    if (!stage.emptyMaskSupport) {
                        std::set<uint32_t> supportedGroups;
                        for (const auto& island : inputs.dependency->islands) {
                            if (std::find(
                                    island.intersectedStageIndices.begin(),
                                    island.intersectedStageIndices.end(),
                                    *passPlan.dependencyStageIndex) ==
                                island.intersectedStageIndices.end()) {
                                continue;
                            }
                            const auto originalGroup = originalGroupForIsland(
                                *inputs.domain, island.islandIndex);
                            if (!originalGroup) {
                                return reject(
                                    PuppetSparseEffectPlanReason::GroupMappingInvalid,
                                    "dependency island has no domain group");
                            }
                            const auto executionGroup =
                                sourceGroupToExecution.find(*originalGroup);
                            if (executionGroup == sourceGroupToExecution.end()) {
                                return reject(
                                    PuppetSparseEffectPlanReason::GroupMappingInvalid,
                                    "domain group has no logical execution group");
                            }
                            supportedGroups.insert(executionGroup->second);
                        }
                        passPlan.groupIndices.assign(
                            supportedGroups.begin(), supportedGroups.end());
                    }
                } else {
                    passPlan.groupIndices = allGroups;
                }
            } else {
                // A draw not represented by the dependency stages has no
                // identity proof. Keep every group and fail closed on locality.
                passPlan.groupIndices = allGroups;
            }
            passPlan.usesAllGroups =
                passPlan.groupIndices.size() == allGroups.size();
            if (!passPlan.usesAllGroups) ++plan.localizedDrawPassCount;

            for (const uint32_t groupIndex : passPlan.groupIndices) {
                if (groupIndex >= plan.groups.size()) {
                    return reject(PuppetSparseEffectPlanReason::GroupMappingInvalid,
                                  "pass references missing group");
                }
                auto& group = plan.groups[groupIndex];
                group.passIndices.push_back(passIndex);
                passPlan.localPixels += scaledArea(
                    group.sourceFootprintPixels,
                    reach.targetScaleX, reach.targetScaleY);
            }
            plan.fullPixelPasses += passPlan.fullPixels;
            plan.localPixelPasses += passPlan.localPixels;
        }

        passPlan.supportClass = supportClassFor(passPlan, reach);
        passPlan.logicalV1FallbackReason = passPlan.draw
            ? logicalV1FallbackReason(
                  pass, reach, passPlan.temporalDependencies)
            : std::string();
        passPlan.logicalV1Supported =
            !passPlan.draw || passPlan.logicalV1FallbackReason.empty();

        if (prefixOpen && passPlan.draw && !passPlan.logicalV1Supported) {
            prefixOpen = false;
            plan.logicalSparsePrefixEndPassIndex = passIndex;
            plan.logicalSparseBoundaryReason =
                passPlan.logicalV1FallbackReason;
        }
        if (prefixOpen && passPlan.draw) {
            ++plan.logicalSparsePrefixActiveDrawCount;
            if (!passPlan.usesAllGroups) {
                ++plan.logicalSparsePrefixLocalizedDrawCount;
            }
            plan.prefixFullPixelPasses += passPlan.fullPixels;
            plan.prefixLocalPixelPasses += passPlan.localPixels;
        }
        plan.passes.push_back(std::move(passPlan));
    }

    // A dynamic result remains dynamic through every later local pass that
    // consumes/preserves that group's image chain. This is deliberately
    // conservative for auxiliary branches: a false miss costs performance,
    // while failing to propagate would permit a stale temporal cache hit.
    std::set<uint32_t> frameDynamicGroups;
    for (auto& group : plan.groups) {
        bool upstreamDynamic = false;
        for (const size_t passIndex : group.passIndices) {
            if (passIndex >= plan.passes.size() ||
                passIndex >= inputs.reach->passes.size()) {
                return reject(
                    PuppetSparseEffectPlanReason::DependencyShapeMismatch,
                    "group local program references an invalid pass");
            }
            auto& pass = plan.passes[passIndex];
            upstreamDynamic = upstreamDynamic || pass.ownFrameDynamic;
            if (!upstreamDynamic) continue;
            pass.outputFrameDynamic = true;
            group.frameDynamicPassIndices.push_back(passIndex);
            plan.frameDynamicLocalPixelPasses += scaledArea(
                group.sourceFootprintPixels,
                inputs.reach->passes[passIndex].targetScaleX,
                inputs.reach->passes[passIndex].targetScaleY);
        }
        if (!group.frameDynamicPassIndices.empty()) {
            frameDynamicGroups.insert(group.groupIndex);
        }
    }

    plan.savedPixelPasses =
        plan.fullPixelPasses > plan.localPixelPasses
            ? plan.fullPixelPasses - plan.localPixelPasses
            : 0;
    plan.prefixSavedPixelPasses =
        plan.prefixFullPixelPasses > plan.prefixLocalPixelPasses
            ? plan.prefixFullPixelPasses - plan.prefixLocalPixelPasses
            : 0;
    plan.frameDynamicGroupCount = frameDynamicGroups.size();
    plan.wholeResultCacheEligible =
        plan.activeDrawPassCount > 0 && !hasAlwaysFrameDynamic &&
        !hasUnknownOrGlobal &&
        plan.logicalSparsePrefixEndPassIndex == object.effectPasses.size();
    plan.logicalSparseProofAvailable =
        plan.localizedDrawPassCount > 0 && plan.savedPixelPasses > 0 &&
        !hasUnknownOrGlobal;
    plan.logicalSparsePrefixProofAvailable =
        plan.logicalSparsePrefixLocalizedDrawCount > 0 &&
        plan.prefixSavedPixelPasses > 0;
    const long double localRatio = plan.prefixFullPixelPasses == 0
        ? 1.0L
        : static_cast<long double>(plan.prefixLocalPixelPasses) /
              static_cast<long double>(plan.prefixFullPixelPasses);
    const bool roiAdmitted = localRatio <= 0.70L ||
                             plan.prefixSavedPixelPasses >= 20'000'000;
    plan.logicalSparseEligible =
        plan.logicalSparsePrefixProofAvailable &&
        plan.groups.size() >= 2 &&
        inputs.domain->fullArea >= 1'000'000 &&
        plan.logicalSparsePrefixActiveDrawCount >= 4 && roiAdmitted;
    plan.logicalSparsePartialPrefix =
        plan.logicalSparseEligible &&
        plan.logicalSparsePrefixEndPassIndex < object.effectPasses.size();
    if (plan.logicalSparseBoundaryReason.empty() &&
        plan.logicalSparsePrefixEndPassIndex == object.effectPasses.size()) {
        plan.logicalSparseBoundaryReason = "end-of-chain";
    }
    plan.analyzed = true;
    plan.supported = true;
    plan.reason = PuppetSparseEffectPlanReason::None;
    plan.detail =
        "global pass list projected onto overlapping-footprint logical execution groups";
    plan.identitySha256 = identityFor(plan, inputs.reach, inputs.object);
    return plan;
}

}  // namespace SceneRuntime
