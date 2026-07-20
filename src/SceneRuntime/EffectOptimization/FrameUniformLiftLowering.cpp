#include "FrameUniformLiftLowering.h"

#include <algorithm>
#include <array>
#include <limits>
#include <set>
#include <utility>

#include <nlohmann/json.hpp>

namespace SceneRuntime::EffectOptimization {
namespace {

using Json = nlohmann::json;
using OrderedJson = nlohmann::ordered_json;

constexpr std::string_view kEffectPath = "effects/333/effect.json";
constexpr std::string_view kShaderPath = "shaders/effects/333.frag";
constexpr std::string_view kHelperMaterialPath =
    "materials/effects/333_blob_state.json";
constexpr std::string_view kHelperVertexPath =
    "shaders/effects/333_blob_state.vert";
constexpr std::string_view kHelperFragmentPath =
    "shaders/effects/333_blob_state.frag";
constexpr std::string_view kLoweringMetadataPath =
    "effect-optimizer/frame-uniform-lift.json";
constexpr std::string_view kOriginalMaterialPath = "materials/effects/333.json";
constexpr std::string_view kComboPropertyClass =
    "WE_FRAME_UNIFORM_LIFT_GPU=1;activeBlobCount=33;fusion=[0,2]";

// The packaged EC1 shader is CRLF encoded.  These byte anchors deliberately
// include the carriage return that the historical fixture transformation
// replaced.  Keeping this byte-level contract makes the C++ lowerer reproduce
// the already-qualified oracle payload exactly instead of normalizing line
// endings or modifying the immutable package source.
constexpr std::string_view kSourceComboAnchor =
    "// [COMBO] {\"material\":\"ui_editor_properties_blend_mode\","
    "\"combo\":\"BLENDMODE\",\"type\":\"imageblending\",\"default\":1}\r";
constexpr std::string_view kLoweredComboBlock =
    "// [COMBO] {\"material\":\"ui_editor_properties_blend_mode\","
    "\"combo\":\"BLENDMODE\",\"type\":\"imageblending\",\"default\":1}\n"
    "// [COMBO] {\"combo\":\"WE_FRAME_UNIFORM_LIFT_GPU\","
    "\"type\":\"options\",\"default\":0}";
constexpr std::string_view kSourceUniformAnchor =
    "uniform vec2 g_TexelSize;\r\nuniform float g_Time;\r";
constexpr std::string_view kLoweredUniformBlock =
    "uniform vec2 g_TexelSize;\n"
    "uniform float g_Time;\n"
    "#if WE_FRAME_UNIFORM_LIFT_GPU\n"
    "uniform sampler2D g_Texture1;\n"
    "uniform vec4 g_Texture1Resolution;\n"
    "#endif";
constexpr std::string_view kSourceSampleAnchor =
    "        vec4 blob = GetBlob(i, g_Time);\r";
constexpr std::string_view kLoweredSampleBlock =
    "#if WE_FRAME_UNIFORM_LIFT_GPU\n"
    "        vec2 blobUv = vec2((float(i) + 0.5) / "
    "g_Texture1Resolution.x, 0.5);\n"
    "        vec4 blob = texSample2D(g_Texture1, blobUv);\n"
    "#else\n"
    "        vec4 blob = GetBlob(i, g_Time);\n"
    "#endif";

constexpr std::string_view kExpectedEffectOutputHash =
    "d9d93162cba3ee045d5fa0526c5f5bb8380cbdaae7544d29becc6f71f492392c";
constexpr std::string_view kExpectedHelperMaterialHash =
    "4514385d9a705015fd57031affe754ba7924c638e0709374ec856ff9abacf7fb";
constexpr std::string_view kExpectedHelperVertexHash =
    "45af086b1143895e1853578a56de200ce0a581c6e26dcf703b66feb4c69595b5";
constexpr std::string_view kExpectedHelperFragmentHash =
    "8039b4a2b01ec55bee237852e887f2ad3e1e4b89411af0dce3cb302137e5c725";

constexpr std::string_view kStateVertex = R"STATE(uniform mat4 g_ModelViewProjectionMatrix;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec2 v_TexCoord;
void main() {
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
    v_TexCoord = a_TexCoord;
}
)STATE";

constexpr std::string_view kStateFragment = R"STATE(#define PI 3.1415927
#define fract frac

uniform float u_MinBlobSize; // {"material":"球体最小尺寸限制","default":0.02}
uniform float u_AnimationSpeed; // {"material":"动画速度","default":1.0}
uniform float u_LiquidSize; // {"material":"液体大小","default":1.0}
uniform float u_MotionRange; // {"material":"运动范围","default":1.0}
uniform float g_Time;

varying vec2 v_TexCoord;

vec4 hash41(float src) {
    vec4 p4 = fract(vec4(src, src, src, src) * vec4(0.1031, 0.1136, 0.1375, 0.1543));
    p4 += dot(p4, p4.wzxy + 33.33);
    return fract((p4.xxyz + p4.yzzw) * p4.zywx);
}

vec4 GetBlob(int i, float time) {
    vec4 rand1 = hash41(float(i));
    vec4 rand2 = hash41(float(i) * 1.3145);
    vec3 freq = mix(vec3(0.4), vec3(2.8), rand1.xyz) * u_AnimationSpeed;
    vec3 phase = mix(vec3(0.0), vec3(2.0 * PI), rand2.xyz);
    float moveRad = mix(0.2, 1.0, pow(rand2.w, 1.0));
    float rad = mix(0.15, 0.5, pow(rand1.w, 2.0)) * exp(-moveRad * 1.75);
    rad = max(rad, u_MinBlobSize) * u_LiquidSize;
    moveRad *= u_MotionRange;
    vec3 bp = vec3(
        sin(time * freq.x + phase.x),
        cos(time * freq.y + phase.y),
        sin(time * freq.z + phase.z)) * moveRad;
    return vec4(bp, rad);
}

void main() {
    int index = int(floor(gl_FragCoord.x));
    gl_FragColor = GetBlob(clamp(index, 0, 79), g_Time);
}
)STATE";

struct Preconditions {
    std::vector<std::pair<std::string, size_t>> anchorCounts;
    size_t baselinePassCount = 0;
    size_t baselineDependencyCount = 0;
    size_t baselineFramebufferCount = 0;
};

[[nodiscard]] size_t countOccurrences(
    std::string_view input,
    std::string_view needle) noexcept {
    if (needle.empty()) return 0;
    size_t count = 0;
    size_t position = 0;
    while ((position = input.find(needle, position)) != std::string_view::npos) {
        ++count;
        position += needle.size();
    }
    return count;
}

[[nodiscard]] bool validateSourceIdentity(
    const FrameUniformLiftRequest& request,
    std::string* detail,
    FallbackReason* reason) {
    if (request.sourceIdentity.schema != kEffectSourceClosureSchema ||
        request.sourceIdentity.primarySourceHash != kFrameUniformLiftInputShaderHash ||
        sha256Bytes(request.shaderBytes) != kFrameUniformLiftInputShaderHash) {
        *detail = "shader bytes do not match the checked-in EC1 source manifest";
        *reason = FallbackReason::SourceHashMismatch;
        return false;
    }
    if (request.sourceIdentity.orderedIncludes.size() != 1 ||
        request.sourceIdentity.orderedIncludes[0].logicalPath !=
            kFrameUniformLiftCommonIncludePath ||
        request.sourceIdentity.orderedIncludes[0].sha256 !=
            kFrameUniformLiftCommonIncludeHash ||
        request.sourceIdentity.closureHash != kFrameUniformLiftSourceClosureHash) {
        *detail = "exact EC1 recipe requires the frozen common.h include closure";
        *reason = FallbackReason::IncludeClosureMismatch;
        return false;
    }
    return true;
}

[[nodiscard]] bool collectAndTransformShader(
    std::string_view shader,
    Preconditions* preconditions,
    std::string* derivedShader,
    std::string* detail,
    FallbackReason* reason) {
    static constexpr std::array<std::string_view, 3> kGpuContractMarkers = {
        "// [COMBO] {\"combo\":\"WE_FRAME_UNIFORM_LIFT_GPU\","
        "\"type\":\"options\",\"default\":0}",
        "uniform sampler2D g_Texture1;",
        "vec4 blob = texSample2D(g_Texture1, blobUv);",
    };
    size_t presentGpuMarkers = 0;
    for (const std::string_view marker : kGpuContractMarkers) {
        presentGpuMarkers += countOccurrences(shader, marker) != 0 ? 1 : 0;
    }
    if (presentGpuMarkers != 0) {
        *detail = presentGpuMarkers == kGpuContractMarkers.size()
            ? "source shader is already lowered; immutable original bytes required"
            : "source shader carries a partial GPU-lift contract";
        *reason = FallbackReason::LoweringPreconditionFailed;
        return false;
    }

    static constexpr std::array<std::pair<std::string_view, std::string_view>, 8>
        kAnchors = {{
            {"source-combo", kSourceComboAnchor},
            {"source-uniform-block", kSourceUniformAnchor},
            {"source-sample", kSourceSampleAnchor},
            {"table-size", "#define numBlobs 80"},
            {"source-function", "vec4 GetBlob(int i, float time) {"},
            {"blob-loop", "for (int i = 0; i < blobCount; i++)"},
            {"blob-limit", "if (i >= numBlobs) break;"},
            {"blob-hash-math", "pow(rand1.w, 2.0)"},
        }};
    preconditions->anchorCounts.clear();
    preconditions->anchorCounts.reserve(kAnchors.size());
    for (const auto& [name, anchor] : kAnchors) {
        const size_t count = countOccurrences(shader, anchor);
        preconditions->anchorCounts.emplace_back(std::string(name), count);
        if (count != 1) {
            *detail = "shader anchor count must be exactly one: " + std::string(name);
            *reason = FallbackReason::LoweringPreconditionFailed;
            return false;
        }
    }

    *derivedShader = std::string(shader);
    for (const auto& [anchor, replacement] : {
             std::pair{kSourceComboAnchor, kLoweredComboBlock},
             std::pair{kSourceUniformAnchor, kLoweredUniformBlock},
             std::pair{kSourceSampleAnchor, kLoweredSampleBlock},
         }) {
        const size_t position = derivedShader->find(anchor);
        if (position == std::string::npos) {
            *detail = "validated shader transform anchor disappeared";
            *reason = FallbackReason::LoweringOutputInvalid;
            return false;
        }
        derivedShader->replace(position, anchor.size(), replacement);
    }
    if (countOccurrences(*derivedShader, "#if WE_FRAME_UNIFORM_LIFT_GPU") != 2 ||
        countOccurrences(*derivedShader, kGpuContractMarkers[0]) != 1 ||
        countOccurrences(*derivedShader, kGpuContractMarkers[1]) != 1 ||
        countOccurrences(*derivedShader, kGpuContractMarkers[2]) != 1 ||
        sha256Bytes(*derivedShader) != kFrameUniformLiftOutputShaderHash) {
        *detail = "derived shader bytes differ from the frozen Python oracle";
        *reason = FallbackReason::LoweringOutputInvalid;
        return false;
    }
    return true;
}

[[nodiscard]] bool validateResourceRequest(
    const FrameUniformLiftRequest& request,
    size_t baselinePassCount,
    size_t dependencyCount,
    size_t framebufferCount,
    std::string* detail,
    FallbackReason* reason) {
    const auto& limits = request.resourceLimits;
    if (limits.maximumPasses < baselinePassCount + 1 ||
        limits.maximumDependencies < dependencyCount + 3 ||
        limits.maximumFramebuffers < framebufferCount + 1 ||
        limits.maximumFragmentTextureBindings <= kFrameUniformLiftTextureSlot ||
        limits.maximumFragmentUniformVectors < 6 ||
        limits.maximumDerivedBytes == 0) {
        *detail = "EC1 helper exceeds declared resource limits";
        *reason = FallbackReason::ResourceLimit;
        return false;
    }
    std::set<uint32_t> slots;
    for (uint32_t slot : request.occupiedTextureSlots) {
        if (slot >= limits.maximumFragmentTextureBindings ||
            !slots.insert(slot).second) {
            *detail = "occupied texture slot contract is invalid";
            *reason = FallbackReason::RequestInvalid;
            return false;
        }
    }
    if (slots.contains(kFrameUniformLiftTextureSlot)) {
        *detail = "EC1 helper texture slot collides with an existing binding";
        *reason = FallbackReason::ResourceLimit;
        return false;
    }
    return true;
}

[[nodiscard]] OrderedJson helperMaterialJson() {
    OrderedJson pass = OrderedJson::object();
    pass["blending"] = "normal";
    pass["cullmode"] = "nocull";
    pass["depthtest"] = "disabled";
    pass["depthwrite"] = "disabled";
    pass["shader"] = "effects/333_blob_state";
    OrderedJson material = OrderedJson::object();
    material["passes"] = OrderedJson::array({std::move(pass)});
    return material;
}

[[nodiscard]] bool validateCollisionInputs(
    const FrameUniformLiftRequest& request,
    std::string* detail,
    FallbackReason* reason) {
    static constexpr std::array<std::string_view, 4> kNewAssets = {
        kHelperMaterialPath,
        kHelperVertexPath,
        kHelperFragmentPath,
        kLoweringMetadataPath,
    };
    std::set<std::string> assets;
    for (const auto& asset : request.existingAssetPaths) {
        if (!isSafeRelativeAssetPath(asset) || !assets.insert(asset).second) {
            *detail = "existing asset path set is invalid";
            *reason = FallbackReason::RequestInvalid;
            return false;
        }
    }
    for (std::string_view asset : kNewAssets) {
        if (assets.contains(std::string(asset))) {
            *detail = "derived asset path collides with an existing asset";
            *reason = FallbackReason::LoweringPreconditionFailed;
            return false;
        }
    }
    std::set<std::string> targets;
    for (const auto& target : request.existingRenderTargetNames) {
        if (target.empty() || !targets.insert(target).second) {
            *detail = "existing render-target set is invalid";
            *reason = FallbackReason::RequestInvalid;
            return false;
        }
    }
    if (targets.contains(std::string(kFrameUniformLiftStateTarget))) {
        *detail = "derived render target collides with an existing target";
        *reason = FallbackReason::LoweringPreconditionFailed;
        return false;
    }
    return true;
}

[[nodiscard]] bool parseAndTransformEffect(
    const FrameUniformLiftRequest& request,
    OrderedJson* effect,
    OrderedJson* beforePasses,
    OrderedJson* afterPasses,
    Preconditions* preconditions,
    std::string* effectBytes,
    std::string* detail,
    FallbackReason* reason) {
    if (sha256Bytes(request.effectBytes) != kFrameUniformLiftInputEffectHash) {
        *detail = "effect bytes do not match the checked-in EC1 recipe";
        *reason = FallbackReason::LoweringPreconditionFailed;
        return false;
    }
    try {
        *effect = OrderedJson::parse(request.effectBytes);
    } catch (const std::exception& exception) {
        *detail = "effect JSON invalid: " + std::string(exception.what());
        *reason = FallbackReason::LoweringPreconditionFailed;
        return false;
    }
    if (!effect->is_object() || !effect->contains("passes") ||
        !(*effect)["passes"].is_array() || (*effect)["passes"].size() != 1 ||
        !(*effect)["passes"][0].is_object() ||
        !(*effect)["passes"][0].contains("material") ||
        !(*effect)["passes"][0]["material"].is_string() ||
        (*effect)["passes"][0]["material"].get<std::string>() !=
            kOriginalMaterialPath) {
        *detail = "effect must contain exactly the expected original pass";
        *reason = FallbackReason::LoweringPreconditionFailed;
        return false;
    }
    *beforePasses = (*effect)["passes"];
    preconditions->baselinePassCount = beforePasses->size();

    OrderedJson original = (*effect)["passes"][0];
    OrderedJson bindings = OrderedJson::array();
    if (original.contains("bind")) {
        if (!original["bind"].is_array()) {
            *detail = "original pass bind field is not an array";
            *reason = FallbackReason::LoweringPreconditionFailed;
            return false;
        }
        bindings = original["bind"];
    }
    for (const auto& binding : bindings) {
        if (!binding.is_object() || !binding.contains("index") ||
            !binding["index"].is_number_integer()) {
            *detail = "original pass binding is invalid";
            *reason = FallbackReason::LoweringPreconditionFailed;
            return false;
        }
        if (binding["index"].get<int64_t>() ==
            static_cast<int64_t>(kFrameUniformLiftTextureSlot)) {
            *detail = "original effect already binds the EC1 texture slot";
            *reason = FallbackReason::ResourceLimit;
            return false;
        }
    }
    OrderedJson newBinding = OrderedJson::object();
    newBinding["name"] = kFrameUniformLiftStateTarget;
    newBinding["index"] = kFrameUniformLiftTextureSlot;
    bindings.push_back(std::move(newBinding));
    original["bind"] = std::move(bindings);

    OrderedJson helperPass = OrderedJson::object();
    helperPass["material"] = kHelperMaterialPath;
    helperPass["target"] = kFrameUniformLiftStateTarget;
    helperPass["weconsumeoverride"] = false;
    helperPass["weconstantssourcepass"] = 1;
    helperPass["weauxiliary"] = true;
    *afterPasses = OrderedJson::array({std::move(helperPass), std::move(original)});
    (*effect)["passes"] = *afterPasses;

    size_t framebufferCount = 0;
    OrderedJson framebuffers = OrderedJson::array();
    if (effect->contains("fbos")) {
        if (!(*effect)["fbos"].is_array()) {
            *detail = "effect fbos field is not an array";
            *reason = FallbackReason::LoweringPreconditionFailed;
            return false;
        }
        framebuffers = (*effect)["fbos"];
        framebufferCount = framebuffers.size();
    }
    for (const auto& framebuffer : framebuffers) {
        if (framebuffer.is_object() && framebuffer.contains("name") &&
            framebuffer["name"].is_string() &&
            framebuffer["name"].get<std::string>() == kFrameUniformLiftStateTarget) {
            *detail = "effect already owns the EC1 render target";
            *reason = FallbackReason::LoweringPreconditionFailed;
            return false;
        }
    }
    OrderedJson framebuffer = OrderedJson::object();
    framebuffer["name"] = kFrameUniformLiftStateTarget;
    framebuffer["width"] = kFrameUniformLiftStateWidth;
    framebuffer["height"] = kFrameUniformLiftStateHeight;
    framebuffer["format"] = kFrameUniformLiftStateFormat;
    framebuffer["unique"] = true;
    framebuffers.push_back(std::move(framebuffer));
    (*effect)["fbos"] = std::move(framebuffers);
    preconditions->baselineFramebufferCount = framebufferCount;

    if (!effect->contains("dependencies") ||
        !(*effect)["dependencies"].is_array()) {
        *detail = "effect dependencies field is invalid";
        *reason = FallbackReason::LoweringPreconditionFailed;
        return false;
    }
    std::set<std::string> dependencies;
    for (const auto& dependency : (*effect)["dependencies"]) {
        if (!dependency.is_string() ||
            !isSafeRelativeAssetPath(dependency.get<std::string>())) {
            *detail = "effect dependency is invalid";
            *reason = FallbackReason::LoweringPreconditionFailed;
            return false;
        }
        dependencies.insert(dependency.get<std::string>());
    }
    preconditions->baselineDependencyCount = dependencies.size();
    for (std::string_view dependency : {
            kHelperMaterialPath, kHelperFragmentPath, kHelperVertexPath}) {
        if (dependencies.contains(std::string(dependency))) {
            *detail = "effect already references an EC1 helper asset";
            *reason = FallbackReason::LoweringPreconditionFailed;
            return false;
        }
        dependencies.insert(std::string(dependency));
    }
    OrderedJson dependencyArray = OrderedJson::array();
    for (const auto& dependency : dependencies) dependencyArray.push_back(dependency);
    (*effect)["dependencies"] = std::move(dependencyArray);

    if (!validateResourceRequest(
            request, preconditions->baselinePassCount,
            preconditions->baselineDependencyCount,
            preconditions->baselineFramebufferCount, detail, reason)) {
        return false;
    }
    *effectBytes = effect->dump(2) + "\n";
    if (sha256Bytes(*effectBytes) != kExpectedEffectOutputHash) {
        *detail = "derived effect bytes differ from the frozen Python oracle";
        *reason = FallbackReason::LoweringOutputInvalid;
        return false;
    }
    return true;
}

[[nodiscard]] Json anchorsJson(const Preconditions& preconditions) {
    Json anchors = Json::object();
    for (const auto& [name, count] : preconditions.anchorCounts) {
        anchors[name] = count;
    }
    return anchors;
}

[[nodiscard]] Json filesJson(
    const std::vector<FrameUniformLiftDerivedFile>& files) {
    Json output = Json::array();
    for (const auto& file : files) {
        output.push_back({
            {"path", file.logicalPath},
            {"bytes", file.bytes.size()},
            {"sha256", sha256Bytes(file.bytes)},
        });
    }
    return output;
}

}  // namespace

FrameUniformLiftLoweringResult lowerFrameUniformLift(
    const FrameUniformLiftRequest& request) {
    FrameUniformLiftLoweringResult result;
    if (request.candidateId != kFrameUniformLiftCandidateId ||
        request.recipeVersion != kFrameUniformLiftRecipeVersion ||
        request.comboPropertyClass != kComboPropertyClass ||
        request.effectLogicalPath != kEffectPath ||
        request.shaderLogicalPath != kShaderPath ||
        request.activeSphereCount != kFrameUniformLiftExactActiveSphereCount ||
        !isSafeRelativeAssetPath(request.effectLogicalPath) ||
        !isSafeRelativeAssetPath(request.shaderLogicalPath)) {
        result.reason = FallbackReason::RequestInvalid;
        result.detail = "request does not match the exact EC1 recipe";
        return result;
    }
    if (!validateSourceIdentity(request, &result.detail, &result.reason)) {
        return result;
    }
    Preconditions preconditions;
    std::string derivedShaderBytes;
    if (!collectAndTransformShader(
            request.shaderBytes, &preconditions, &derivedShaderBytes,
            &result.detail, &result.reason)) {
        return result;
    }
    if (!validateCollisionInputs(request, &result.detail, &result.reason)) {
        return result;
    }

    OrderedJson effect;
    OrderedJson beforePasses;
    OrderedJson afterPasses;
    std::string derivedEffectBytes;
    if (!parseAndTransformEffect(
            request, &effect, &beforePasses, &afterPasses, &preconditions,
            &derivedEffectBytes, &result.detail, &result.reason)) {
        return result;
    }

    const std::string helperMaterialBytes = helperMaterialJson().dump(2) + "\n";
    const std::string helperVertexBytes(kStateVertex);
    const std::string helperFragmentBytes(kStateFragment);
    if (sha256Bytes(helperMaterialBytes) != kExpectedHelperMaterialHash ||
        sha256Bytes(helperVertexBytes) != kExpectedHelperVertexHash ||
        sha256Bytes(helperFragmentBytes) != kExpectedHelperFragmentHash) {
        result.reason = FallbackReason::LoweringOutputInvalid;
        result.detail = "embedded helper payload differs from the frozen Python oracle";
        return result;
    }

    std::vector<FrameUniformLiftDerivedFile> payloads = {
        {.logicalPath = std::string(kEffectPath), .bytes = std::move(derivedEffectBytes)},
        {.logicalPath = std::string(kHelperMaterialPath), .bytes = helperMaterialBytes},
        {.logicalPath = std::string(kShaderPath), .bytes = derivedShaderBytes},
        {.logicalPath = std::string(kHelperFragmentPath), .bytes = helperFragmentBytes},
        {.logicalPath = std::string(kHelperVertexPath), .bytes = helperVertexBytes},
    };
    std::sort(payloads.begin(), payloads.end(), [](const auto& left, const auto& right) {
        return left.logicalPath < right.logicalPath;
    });

    Json resourceContract = {
        {"stateTarget", kFrameUniformLiftStateTarget},
        {"extent", {kFrameUniformLiftStateWidth, kFrameUniformLiftStateHeight}},
        {"format", kFrameUniformLiftStateFormat},
        {"unique", true},
        {"tableEntries", kFrameUniformLiftStateWidth},
        {"activeSphereCount", request.activeSphereCount},
        {"textureSlot", kFrameUniformLiftTextureSlot},
        {"sampler", "linear-clamp-to-edge"},
        {"sampleCoordinate", "((float(i)+0.5)/80.0,0.5)"},
        {"addressing", "texel-center; clamp-to-edge"},
        {"helperMath", "GPU shader sin/cos/exp/pow; no CPU transcendental path"},
    };
    Json sameFrameContract = {
        {"constantSourceEffectPass", 1},
        {"consumeOverride", false},
        {"evaluateScriptsAgain", false},
        {"copyAfter", Json::array({
            "script/property update", "time-stage update", "audio update",
            "animation update", "JS readback"})},
    };
    Json passPlan = {
        {"schema", "scene_macos.effect-optimization-pass-plan.v1"},
        {"candidateId", kFrameUniformLiftCandidateId},
        {"recipeVersion", kFrameUniformLiftRecipeVersion},
        {"rollbackId", "unset:SCENE_EFFECT_EXPERIMENT_COMBO"},
        {"beforePasses", beforePasses},
        {"afterPasses", afterPasses},
        {"resourceContract", resourceContract},
        {"sameFrameConstants", sameFrameContract},
    };

    Json loweringManifest = {
        {"schema", "scene_macos.frame-uniform-lift-lowering.v1"},
        {"candidateId", kFrameUniformLiftCandidateId},
        {"recipeVersion", kFrameUniformLiftRecipeVersion},
        {"loweringAbi", kFrameUniformLiftLoweringAbi},
        {"input", {
            {"effect", {{"path", request.effectLogicalPath},
                        {"sha256", sha256Bytes(request.effectBytes)},
                        {"bytes", request.effectBytes.size()}}},
            {"shader", {{"path", request.shaderLogicalPath},
                        {"sha256", sha256Bytes(request.shaderBytes)},
                        {"bytes", request.shaderBytes.size()}}},
            {"sourceClosure", {
                {"schema", request.sourceIdentity.schema},
                {"primarySourceHash", request.sourceIdentity.primarySourceHash},
                {"closureHash", request.sourceIdentity.closureHash},
                {"orderedIncludes", Json::array({{
                    {"logicalPath", request.sourceIdentity.orderedIncludes[0].logicalPath},
                    {"sha256", request.sourceIdentity.orderedIncludes[0].sha256},
                }})},
            }},
            {"comboPropertyClass", request.comboPropertyClass},
        }},
        {"preconditions", {
            {"anchorCounts", anchorsJson(preconditions)},
            {"baselinePassCount", preconditions.baselinePassCount},
            {"baselineDependencyCount", preconditions.baselineDependencyCount},
            {"baselineFramebufferCount", preconditions.baselineFramebufferCount},
            {"sourceHashExact", true},
            {"effectHashExact", true},
        }},
        {"sourceTransform", {
            {"beforeSha256", sha256Bytes(request.shaderBytes)},
            {"afterSha256", sha256Bytes(derivedShaderBytes)},
            {"changed", true},
            {"reason", "exact original source lowered into dormant default-off GPU-lift combo"},
        }},
        {"passListDiff", {
            {"before", beforePasses},
            {"after", afterPasses},
            {"insertedAt", 0},
            {"insertedCount", 1},
        }},
        {"resourceContract", resourceContract},
        {"sameFrameConstants", sameFrameContract},
        {"derivedFiles", filesJson(payloads)},
        {"oracle", {
            {"name", "tools/build_333_gpu_lift_fixture.py"},
            {"assetPayloadParity", "byte-for-byte"},
            {"metadataDifference", "C++ adds this product-only lowering manifest"},
        }},
    };
    const std::string loweringManifestBytes = loweringManifest.dump(2) + "\n";
    payloads.push_back({
        .logicalPath = std::string(kLoweringMetadataPath),
        .bytes = loweringManifestBytes,
    });
    std::sort(payloads.begin(), payloads.end(), [](const auto& left, const auto& right) {
        return left.logicalPath < right.logicalPath;
    });

    uint64_t totalBytes = 0;
    for (const auto& file : payloads) {
        const uint64_t bytes = static_cast<uint64_t>(file.bytes.size());
        if (bytes > request.resourceLimits.maximumDerivedBytes ||
            totalBytes > request.resourceLimits.maximumDerivedBytes - bytes) {
            result.reason = FallbackReason::ResourceLimit;
            result.detail = "derived payload exceeds the declared byte limit";
            return result;
        }
        totalBytes += bytes;
    }

    result.variant = FrameUniformLiftDerivedVariant{
        .files = std::move(payloads),
        .passPlanJson = passPlan.dump(),
        .loweringManifestJson = loweringManifestBytes,
    };
    result.reason = FallbackReason::None;
    return result;
}

}  // namespace SceneRuntime::EffectOptimization
