#include "PuppetEffectDomainAudit.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "EffectSampleReach.h"
#include "EffectOptimization/EffectSourceIdentity.h"
#include "PuppetEffectDependencyPlan.h"
#include "PuppetEffectDomainPlan.h"
#include "PuppetSparseEffectPlan.h"
#include "SceneRuntime.h"
#include "SceneShaderMetadata.h"
#include "WallpaperEngine/Assets/AssetLocator.h"

namespace SceneRuntime {
namespace {

using Json = nlohmann::json;

Json rectJson(const PuppetEffectPixelRect& rect) {
    return {
        {"min", {rect.minX, rect.minY}},
        {"max", {rect.maxX, rect.maxY}},
        {"extent", {rect.width(), rect.height()}},
        {"area", rect.area()},
    };
}

template <typename Vector>
Json vectorJson(const Vector& values) {
    Json result = Json::array();
    for (const auto& value : values) result.push_back(value);
    return result;
}

double ratio(uint64_t numerator, uint64_t denominator) {
    return denominator == 0
               ? 0.0
               : static_cast<double>(numerator) /
                     static_cast<double>(denominator);
}

Json planJson(const PuppetEffectDomainPlan& plan, bool includeIslands) {
    Json result = {
        {"valid", plan.valid},
        {"reason", puppetEffectDomainPlanReasonName(plan.reason)},
        {"detail", plan.detail},
        {"logicalExtent", {plan.logicalWidth, plan.logicalHeight}},
        {"guard", {plan.guardX, plan.guardY}},
        {"uvOutsideUnit", plan.uvOutsideUnit},
        {"degenerateTriangleCount", plan.degenerateTriangleCount},
        {"islandCount", plan.islands.size()},
        {"groupCount", plan.groups.size()},
        {"orderedRunCount", plan.orderedRuns.size()},
        {"packedExtent", {plan.packedWidth, plan.packedHeight}},
        {"areas",
         {
             {"full", plan.fullArea},
             {"summedCore", plan.summedCoreArea},
             {"summedFootprint", plan.summedFootprintArea},
             {"groupedFootprint", plan.groupedFootprintArea},
             {"packed", plan.packedArea},
             {"summedCoreOverFull", ratio(plan.summedCoreArea, plan.fullArea)},
             {"summedFootprintOverFull",
              ratio(plan.summedFootprintArea, plan.fullArea)},
             {"groupedFootprintOverFull",
              ratio(plan.groupedFootprintArea, plan.fullArea)},
             {"packedOverFull", ratio(plan.packedArea, plan.fullArea)},
         }},
    };

    Json runs = Json::array();
    for (const auto& run : plan.orderedRuns) {
        runs.push_back({
            {"island", run.islandIndex},
            {"submesh",
             run.submeshIndex == kNoPuppetSubmesh
                 ? Json(nullptr)
                 : Json(run.submeshIndex)},
            {"indexOffset", run.indexOffset},
            {"indexCount", run.indexCount},
        });
    }
    result["orderedRuns"] = std::move(runs);

    Json groups = Json::array();
    for (const auto& group : plan.groups) {
        groups.push_back({
            {"id", group.groupIndex},
            {"islands", vectorJson(group.islandIndices)},
            {"orderedRuns", vectorJson(group.orderedRunIndices)},
            {"logicalCore", rectJson(group.logicalCore)},
            {"sourceFootprint", rectJson(group.sourceFootprint)},
            {"storageRect", rectJson(group.storageRect)},
        });
    }
    result["groups"] = std::move(groups);

    if (includeIslands) {
        Json islands = Json::array();
        for (const auto& island : plan.islands) {
            islands.push_back({
                {"id", island.islandIndex},
                {"firstTriangle", island.firstTriangle},
                {"uvMin", {island.uvMin.x, island.uvMin.y}},
                {"uvMax", {island.uvMax.x, island.uvMax.y}},
                {"objectMin",
                 {island.objectMin.x, island.objectMin.y, island.objectMin.z}},
                {"objectMax",
                 {island.objectMax.x, island.objectMax.y, island.objectMax.z}},
                {"logicalCore", rectJson(island.logicalCore)},
                {"sourceFootprint", rectJson(island.sourceFootprint)},
                {"triangles", vectorJson(island.triangleIndices)},
                {"vertices", vectorJson(island.vertexIndices)},
                {"bones", vectorJson(island.boneIndices)},
                {"submeshes", vectorJson(island.submeshIndices)},
                {"clipGroups", vectorJson(island.clipGroupIndices)},
                {"orderedRuns", vectorJson(island.orderedRunIndices)},
            });
        }
        result["islands"] = std::move(islands);
    }
    result["planSha256"] =
        EffectOptimization::sha256Bytes(result.dump());
    return result;
}

Json constantBoundJson(const EffectConstantBound& bound) {
    return {
        {"key", bound.key},
        {"found", bound.found},
        {"proven", bound.proven},
        {"dynamic", bound.dynamic},
        {"provenance", bound.provenance},
        {"current", bound.current},
        {"minimum", bound.minimum},
        {"maximum", bound.maximum},
    };
}

Json reachJson(const EffectPassSampleReach& reach) {
    Json bounds = Json::array();
    for (const auto& bound : reach.constantBounds) {
        bounds.push_back(constantBoundJson(bound));
    }
    return {
        {"supported", reach.supported},
        {"class", effectSampleReachClassName(reach.reachClass)},
        {"reason", effectSampleReachReasonName(reach.reason)},
        {"detail", reach.detail},
        {"sourceIdentity",
         {
             {"vertexSha256", reach.vertexSourceSha256},
             {"fragmentSha256", reach.fragmentSourceSha256},
             {"closureSha256", reach.sourceClosureSha256},
         }},
        {"targetScale", {reach.targetScaleX, reach.targetScaleY}},
        {"normalizedReach", {reach.normalizedReachX, reach.normalizedReachY}},
        {"logicalReach", {reach.logicalReachX, reach.logicalReachY}},
        {"samplerGuard", {reach.samplerGuardX, reach.samplerGuardY}},
        {"usesMask", reach.usesMask},
        {"usesNamedTarget", reach.usesNamedTarget},
        {"usesLogicalFragmentCoordinate", reach.usesLogicalFragmentCoordinate},
        {"usesLogicalResolution", reach.usesLogicalResolution},
        {"usesMip", reach.usesMip},
        {"usesDerivative", reach.usesDerivative},
        {"usesRepeatOrMirror", reach.usesRepeatOrMirror},
        {"sampledBindings", reach.sampledBindings},
        {"proofAnchors", reach.proofAnchors},
        {"constantBounds", std::move(bounds)},
    };
}

Json chainJson(const EffectChainSampleReach& chain) {
    return {
        {"supported", chain.supported},
        {"reason", effectSampleReachReasonName(chain.reason)},
        {"detail", chain.detail},
        {"logicalExtent", {chain.logicalWidth, chain.logicalHeight}},
        {"cumulativeLogicalReach",
         {chain.cumulativeLogicalReachX, chain.cumulativeLogicalReachY}},
        {"cumulativeGuard", {chain.cumulativeGuardX, chain.cumulativeGuardY}},
        {"accumulation",
         "conservative serial sum over active draws; branch/mask-aware tightening is not assumed"},
    };
}

Json maskProofJson(const StaticMaskSupport& proof) {
    return {
        {"valid", proof.valid},
        {"empty", proof.empty},
        {"reason", staticMaskSupportReasonName(proof.reason)},
        {"detail", proof.detail},
        {"logicalName", proof.logicalName},
        {"resolvedLogicalPath", proof.resolvedLogicalPath},
        {"sourceSha256", proof.sourceSha256},
        {"textureExtent", {proof.textureWidth, proof.textureHeight}},
        {"contentExtent", {proof.contentWidth, proof.contentHeight}},
        {"support", {proof.minX, proof.minY, proof.maxX, proof.maxY}},
    };
}

Json dependencyJson(const PuppetEffectDependencyPlan& dependency) {
    Json stages = Json::array();
    for (size_t stageIndex = 0; stageIndex < dependency.stages.size(); ++stageIndex) {
        const auto& stage = dependency.stages[stageIndex];
        Json proofs = Json::array();
        for (const auto& proof : stage.maskProofs) {
            proofs.push_back(maskProofJson(proof));
        }
        stages.push_back({
            {"index", stageIndex},
            {"effectInstanceId", stage.effectInstanceId},
            {"effectName", stage.effectName},
            {"passIndices", stage.passIndices},
            {"localizedByMask", stage.localizedByMask},
            {"emptyMaskSupport", stage.emptyMaskSupport},
            {"branchExpandsSupport", stage.branchExpandsSupport},
            {"logicalMaskSupport", rectJson(stage.logicalMaskSupport)},
            {"logicalInfluenceSupport", rectJson(stage.logicalInfluenceSupport)},
            {"primaryReach", {stage.primaryReachX, stage.primaryReachY}},
            {"serialSamplerGuard",
             {stage.serialSamplerGuardX, stage.serialSamplerGuardY}},
            {"maskProofs", std::move(proofs)},
        });
    }
    Json islands = Json::array();
    for (const auto& island : dependency.islands) {
        islands.push_back({
            {"id", island.islandIndex},
            {"logicalCore", rectJson(island.logicalCore)},
            {"sourceFootprint", rectJson(island.sourceFootprint)},
            {"intersectedStages", island.intersectedStageIndices},
        });
    }
    return {
        {"supported", dependency.supported},
        {"reason", puppetEffectDependencyReasonName(dependency.reason)},
        {"detail", dependency.detail},
        {"logicalExtent", {dependency.logicalWidth, dependency.logicalHeight}},
        {"stages", std::move(stages)},
        {"islands", std::move(islands)},
    };
}

Json sparsePlanJson(const PuppetSparseEffectPlan& plan) {
    Json passes = Json::array();
    for (const auto& pass : plan.passes) {
        passes.push_back({
            {"index", pass.passIndex},
            {"active", pass.active},
            {"draw", pass.draw},
            {"supportClass",
             puppetSparseEffectPassSupportClassName(pass.supportClass)},
            {"logicalV1Supported", pass.logicalV1Supported},
            {"logicalV1FallbackReason", pass.logicalV1FallbackReason},
            {"identityOutsideSupportProven",
             pass.identityOutsideSupportProven},
            {"usesAllGroups", pass.usesAllGroups},
            {"ownFrameDynamic", pass.ownFrameDynamic},
            {"outputFrameDynamic", pass.outputFrameDynamic},
            {"temporalDependencyMask", pass.temporalDependencies},
            {"temporalDependencies",
             puppetEffectTemporalDependencyNames(
                 pass.temporalDependencies)},
            {"dependencyStage",
             pass.dependencyStageIndex
                 ? Json(*pass.dependencyStageIndex)
                 : Json(nullptr)},
            {"groups", pass.groupIndices},
            {"fullPixels", pass.fullPixels},
            {"localPixels", pass.localPixels},
            {"savedPixels",
             pass.fullPixels > pass.localPixels
                 ? pass.fullPixels - pass.localPixels
                 : 0},
        });
    }

    const auto rectsJson = [](const auto& rects) {
        Json result = Json::array();
        for (const auto& rect : rects) result.push_back(rectJson(rect));
        return result;
    };
    Json groups = Json::array();
    for (const auto& group : plan.groups) {
        groups.push_back({
            {"id", group.groupIndex},
            {"memberGroups", group.memberGroupIndices},
            {"islands", group.islandIndices},
            {"bones", group.boneIndices},
            {"logicalCore", rectJson(group.logicalCore)},
            {"logicalCoreRects", rectsJson(group.logicalCoreRects)},
            {"logicalCorePixels", group.logicalCorePixels},
            {"sourceFootprint", rectJson(group.sourceFootprint)},
            {"sourceFootprintRects",
             rectsJson(group.sourceFootprintRects)},
            {"sourceFootprintPixels", group.sourceFootprintPixels},
            {"localPassSequence", group.passIndices},
            {"frameDynamicPasses", group.frameDynamicPassIndices},
            {"localPassCount", group.passIndices.size()},
            {"frameDynamicPassCount",
             group.frameDynamicPassIndices.size()},
        });
    }

    return {
        {"analyzed", plan.analyzed},
        {"supported", plan.supported},
        {"reason", puppetSparseEffectPlanReasonName(plan.reason)},
        {"detail", plan.detail},
        {"abi", plan.abiVersion},
        {"identitySha256", plan.identitySha256},
        {"eligibility",
         {
             {"wholeResultCache", plan.wholeResultCacheEligible},
             {"logicalSparseProof", plan.logicalSparseProofAvailable},
             {"logicalSparsePrefixProof",
              plan.logicalSparsePrefixProofAvailable},
             {"logicalSparse", plan.logicalSparseEligible},
             {"logicalSparsePartialPrefix",
              plan.logicalSparsePartialPrefix},
         }},
        {"logicalSparsePrefix",
         {
             {"endPassExclusive", plan.logicalSparsePrefixEndPassIndex},
             {"activeDrawPasses",
              plan.logicalSparsePrefixActiveDrawCount},
             {"localizedDrawPasses",
              plan.logicalSparsePrefixLocalizedDrawCount},
             {"boundaryReason", plan.logicalSparseBoundaryReason},
         }},
        {"statistics",
         {
             {"activeDrawPasses", plan.activeDrawPassCount},
             {"localizedDrawPasses", plan.localizedDrawPassCount},
             {"frameDynamicGroups", plan.frameDynamicGroupCount},
             {"fullPixelPasses", plan.fullPixelPasses},
             {"localPixelPasses", plan.localPixelPasses},
             {"savedPixelPasses", plan.savedPixelPasses},
             {"savedFraction",
              ratio(plan.savedPixelPasses, plan.fullPixelPasses)},
             {"prefixFullPixelPasses",
              plan.prefixFullPixelPasses},
             {"prefixLocalPixelPasses",
              plan.prefixLocalPixelPasses},
             {"prefixSavedPixelPasses",
              plan.prefixSavedPixelPasses},
             {"prefixSavedFraction",
              ratio(plan.prefixSavedPixelPasses,
                    plan.prefixFullPixelPasses)},
             {"frameDynamicLocalPixelPasses",
              plan.frameDynamicLocalPixelPasses},
         }},
        {"passes", std::move(passes)},
        {"groups", std::move(groups)},
    };
}

uint64_t scaledArea(uint64_t area, double scaleX, double scaleY) {
    const long double scaled = static_cast<long double>(area) *
                               std::max(0.0, scaleX) *
                               std::max(0.0, scaleY);
    if (!std::isfinite(static_cast<double>(scaled)) ||
        scaled >= 1.8e19L) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(std::ceil(scaled));
}

struct PassCompactDomain {
    uint64_t logicalArea = 0;
    const char* kind = "main-group-footprints";
    std::optional<uint32_t> stageIndex;
};

PassCompactDomain compactDomainForPass(
    size_t passIndex,
    const PuppetEffectDomainPlan& plan,
    const PuppetEffectDependencyPlan& dependency) {
    PassCompactDomain result{.logicalArea = plan.groupedFootprintArea};
    for (uint32_t stageIndex = 0; stageIndex < dependency.stages.size();
         ++stageIndex) {
        const auto& stage = dependency.stages[stageIndex];
        const auto found = std::find(
            stage.passIndices.begin(), stage.passIndices.end(), passIndex);
        if (found == stage.passIndices.end()) continue;
        result.stageIndex = stageIndex;
        if (stage.branchExpandsSupport && stage.passIndices.size() > 1 &&
            passIndex != stage.passIndices.back()) {
            result.logicalArea = stage.logicalInfluenceSupport.empty()
                                     ? stage.logicalMaskSupport.area()
                                     : stage.logicalInfluenceSupport.area();
            result.kind = "auxiliary-branch-influence";
        }
        return result;
    }
    return result;
}

}  // namespace

std::string dumpPuppetEffectDomainAuditJson(
    const SceneRuntime& scene,
    WallpaperEngine::Assets::AssetLocator& assets,
    const PuppetEffectDomainAuditOptions& options) {
    Json root = {
        {"schema", "scene_macos.puppet-effect-domain-audit.v4"},
        {"mode", "topology-reach-and-sparse-temporal-projection"},
        {"objects", Json::array()},
    };

    uint64_t fullPixelPasses = 0;
    uint64_t packedPixelPasses = 0;
    uint64_t savedPixelPasses = 0;
    size_t validPuppets = 0;
    size_t topologyCandidates = 0;
    size_t dependencyCandidates = 0;
    size_t sparsePlans = 0;
    size_t wholeResultCacheCandidates = 0;
    size_t logicalSparseCandidates = 0;
    uint64_t sparseLocalPixelPasses = 0;
    uint64_t sparseSavedPixelPasses = 0;

    for (const auto& object : scene.objects) {
        if (!object.puppetController || !object.puppetController->isValid()) {
            continue;
        }
        ++validPuppets;
        const uint32_t width = object.size.x > 0.0f && std::isfinite(object.size.x)
                                   ? static_cast<uint32_t>(std::lround(object.size.x))
                                   : 0u;
        const uint32_t height = object.size.y > 0.0f && std::isfinite(object.size.y)
                                    ? static_cast<uint32_t>(std::lround(object.size.y))
                                    : 0u;
        const auto& mesh = object.puppetController->getPuppetMesh();
        const auto topologyPlan = buildPuppetEffectDomainPlan(mesh, width, height);
        const auto chain = analyzeEffectChainSampleReach(
            object, scene, assets, width, height);
        const auto dependency = buildPuppetEffectDependencyPlan(
            object, topologyPlan, chain, assets);
        PuppetEffectDomainPlan plan;
        if (options.guardX > 0 || options.guardY > 0) {
            plan = buildPuppetEffectDomainPlan(
                mesh, width, height, options.guardX, options.guardY);
        } else if (dependency.supported) {
            std::vector<PuppetEffectPixelRect> footprints;
            footprints.reserve(dependency.islands.size());
            for (const auto& island : dependency.islands) {
                footprints.push_back(island.sourceFootprint);
            }
            plan = repackPuppetEffectDomainPlan(topologyPlan, footprints);
        } else {
            plan = buildPuppetEffectDomainPlan(
                mesh, width, height,
                chain.cumulativeGuardX, chain.cumulativeGuardY);
        }

        std::vector<uint32_t> shaderDependencyMasks;
        shaderDependencyMasks.reserve(object.effectPasses.size());
        for (const auto& pass : object.effectPasses) {
            shaderDependencyMasks.push_back(loadShaderRuntimeDependencyMask(
                pass.shaderName, assets));
        }
        const auto sparsePlan = buildPuppetSparseEffectPlan({
            .object = &object,
            .domain = &plan,
            .dependency = &dependency,
            .reach = &chain,
            .shaderRuntimeDependencyMasks =
                std::move(shaderDependencyMasks),
        });
        if (sparsePlan.supported) {
            ++sparsePlans;
            sparseLocalPixelPasses += sparsePlan.localPixelPasses;
            sparseSavedPixelPasses += sparsePlan.savedPixelPasses;
        }
        if (sparsePlan.wholeResultCacheEligible) {
            ++wholeResultCacheCandidates;
        }
        if (sparsePlan.logicalSparseEligible) {
            ++logicalSparseCandidates;
        }

        size_t activePassCount = 0;
        uint64_t objectFullPixelPasses = 0;
        uint64_t objectPackedPixelPasses = 0;
        Json passes = Json::array();
        for (size_t passIndex = 0; passIndex < object.effectPasses.size();
             ++passIndex) {
            const auto& pass = object.effectPasses[passIndex];
            const bool active = scenePassEffectVisible(pass);
            const auto& reach = chain.passes.at(passIndex);
            const auto compactDomain = compactDomainForPass(
                passIndex, plan, dependency);
            const uint64_t passFullPixels = scaledArea(
                topologyPlan.fullArea, reach.targetScaleX, reach.targetScaleY);
            const uint64_t passCompactPixels = scaledArea(
                compactDomain.logicalArea,
                reach.targetScaleX,
                reach.targetScaleY);
            if (active && pass.type != PassType::Swap) {
                ++activePassCount;
                objectFullPixelPasses += passFullPixels;
                objectPackedPixelPasses += passCompactPixels;
            }
            passes.push_back({
                {"index", passIndex},
                {"active", active},
                {"type", static_cast<int>(pass.type)},
                {"shader", pass.shaderName},
                {"source", pass.source ? Json(*pass.source) : Json(nullptr)},
                {"target", pass.target ? Json(*pass.target) : Json(nullptr)},
                {"bindCount", pass.binds.size()},
                {"textureCount", pass.textures.size()},
                {"pixelPassModel",
                 {
                     {"fullPixels", passFullPixels},
                     {"compactPixels", passCompactPixels},
                     {"savedPixels",
                      passFullPixels > passCompactPixels
                          ? passFullPixels - passCompactPixels
                          : 0},
                     {"compactDomainKind", compactDomain.kind},
                     {"dependencyStage",
                      compactDomain.stageIndex
                          ? Json(*compactDomain.stageIndex)
                          : Json(nullptr)},
                     {"physicalPackedArea", plan.packedArea},
                 }},
                {"reach", reachJson(reach)},
            });
        }

        const uint64_t objectSavedPixelPasses =
            objectFullPixelPasses > objectPackedPixelPasses
                ? objectFullPixelPasses - objectPackedPixelPasses
                : 0;
        const bool topologyAdmitted =
            topologyPlan.valid && topologyPlan.fullArea >= 1'000'000 &&
            activePassCount >= 4 && topologyPlan.islands.size() >= 2 &&
            ratio(topologyPlan.packedArea, topologyPlan.fullArea) <= 0.65;
        const bool dependencyAdmitted =
            topologyAdmitted && chain.supported && dependency.supported &&
            plan.valid &&
            ratio(plan.packedArea, plan.fullArea) <= 0.65 &&
            objectSavedPixelPasses >= 20'000'000;
        if (topologyAdmitted) ++topologyCandidates;
        if (dependencyAdmitted) ++dependencyCandidates;
        fullPixelPasses += objectFullPixelPasses;
        packedPixelPasses += objectPackedPixelPasses;
        savedPixelPasses += objectSavedPixelPasses;

        Json objectJson = {
            {"id", object.id},
            {"name", object.name},
            {"puppetFile", object.puppetFile},
            {"objectExtent", {width, height}},
            {"mesh",
             {
                 {"vertices", mesh.vertices.size()},
                 {"indices", mesh.indices.size()},
                 {"triangles", mesh.indices.size() / 3},
                 {"submeshes", mesh.submeshes.size()},
                 {"clipGroups", mesh.clipGroups.size()},
             }},
            {"effectPasses",
             {
                 {"parsed", object.effectPasses.size()},
                 {"activeDraw", activePassCount},
                 {"passes", std::move(passes)},
             }},
            {"sampleReach", chainJson(chain)},
            {"dependencyPlan", dependencyJson(dependency)},
            {"sparseTemporalPlan", sparsePlanJson(sparsePlan)},
            {"topologyAdmission",
             {
                 {"admitted", topologyAdmitted},
                 {"packedOverFull",
                  ratio(topologyPlan.packedArea, topologyPlan.fullArea)},
                 {"scope", "zero-halo topology candidate only"},
             }},
            {"dependencyAdmission",
             {
                 {"admitted", dependencyAdmitted},
                 {"reason",
                  !topologyAdmitted
                      ? "topology-roi-gate"
                      : (!chain.supported
                             ? effectSampleReachReasonName(chain.reason)
                             : (!dependency.supported
                                    ? puppetEffectDependencyReasonName(dependency.reason)
                                    : (ratio(plan.packedArea, plan.fullArea) > 0.65
                                    ? "guarded-packed-ratio"
                                    : (objectSavedPixelPasses < 20'000'000
                                           ? "pixel-pass-savings"
                                           : "none"))))},
                 {"fullPixelPasses", objectFullPixelPasses},
                 {"packedPixelPasses", objectPackedPixelPasses},
                 {"savedPixelPasses", objectSavedPixelPasses},
                 {"savedFraction",
                  ratio(objectSavedPixelPasses, objectFullPixelPasses)},
             }},
            {"topologyPlan", planJson(topologyPlan, options.includeIslands)},
            {"plan", planJson(plan, options.includeIslands)},
        };
        root["objects"].push_back(std::move(objectJson));
    }

    root["summary"] = {
        {"validPuppetObjects", validPuppets},
        {"topologyCandidates", topologyCandidates},
        {"dependencyCandidates", dependencyCandidates},
        {"sparsePlans", sparsePlans},
        {"wholeResultCacheCandidates", wholeResultCacheCandidates},
        {"logicalSparseCandidates", logicalSparseCandidates},
        {"fullPixelPasses", fullPixelPasses},
        {"packedPixelPasses", packedPixelPasses},
        {"savedPixelPasses", savedPixelPasses},
        {"savedFraction", ratio(savedPixelPasses, fullPixelPasses)},
        {"sparseLocalPixelPasses", sparseLocalPixelPasses},
        {"sparseSavedPixelPasses", sparseSavedPixelPasses},
        {"sparseSavedFraction",
         ratio(sparseSavedPixelPasses, fullPixelPasses)},
    };
    return root.dump(2);
}

}  // namespace SceneRuntime
