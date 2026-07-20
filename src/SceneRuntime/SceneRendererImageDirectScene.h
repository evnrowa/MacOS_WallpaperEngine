#pragma once

#import "SceneRenderer.h"

#include "PuppetRenderPlan.h"

namespace SceneRuntime {

struct ImageDirectSceneInputs {
    std::array<WEQuadVertex, 6> clipQuadVertices;
    std::optional<MTLScissorRect> fullCompositeScissor;
    bool restoreAutosizeCanvas = false;
    glm::vec2 logicalSize{0.0f};
    glm::vec2 visibleOffsetInLogical{0.0f};
    glm::vec2 croppedSize{0.0f};
    vector_float2 baseTextureUvMax{1.0f, 1.0f};
    bool deferComposeSceneComposites = false;
    float objectAlpha = 1.0f;
    glm::vec4 objectColor4{1.0f};
    bool useBaseTexturePlacement = false;
    bool puppetHasClipPasses = false;
    const WallpaperEngine::Data::Model::PuppetMesh* puppetMesh = nullptr;
    const PuppetRenderPlan* puppetRenderPlan = nullptr;
    glm::mat4 puppetModel{1.0f};
    glm::mat4 puppetMvp{1.0f};
    vector_float2 objectPositionScale{1.0f, 1.0f};
    vector_float2 objectPositionOffset{0.0f, 0.0f};
    bool hasCachedPuppetMesh = false;
    bool dumpObjectRt = false;
    int* dumpObjectRtIndex = nullptr;
    bool mediaDebugEnabled = false;
    std::optional<std::size_t> objectMotionGeometryIndex;
    std::string baseTextureName;
};

} // namespace SceneRuntime
