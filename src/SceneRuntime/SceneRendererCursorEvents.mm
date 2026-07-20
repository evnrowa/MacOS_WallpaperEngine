#import "SceneRenderer.h"
#import "SceneRendererFrameContext.h"

#include "RuntimeEnvOptions.h"
#include "SceneBillboardProjection.h"
#include "SceneSpaceUtils.h"
#include "TransformResolver.h"
#include "Script/WEScriptRuntime.h"

#include "WallpaperEngine/Logging/Log.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <unordered_set>

namespace SceneRuntime {

bool SceneRenderer::evaluatedObjectViewportBoundsCtx(
    const RenderFrameContext& ctx,
    const SceneObject& obj,
    glm::vec2& outLo,
    glm::vec2& outHi) const {
    const EvaluatedLayerNode* node = ctx.evaluatedScene->findNode(obj.id);
    if (!node) return false;
    const auto& geometry = node->geometry;
    if (geometry.objSize.x <= 0.0f || geometry.objSize.y <= 0.0f) return false;

    const auto& scene = *ctx.scene;
    if (objectHasModelSpaceAncestor(scene, obj) &&
        envFlag("SCENE_SOLID_IMAGE_BILLBOARD", true)) {
        const ResolvedTransform modelSpaceResolved =
            ctx.transformResolver->resolveObjectModelTransform(obj);
        const float targetW = ctx.full
            ? (float)ctx.full.width
            : std::max(ctx.orthoSafe.x, 1.0f);
        const float targetH = ctx.full
            ? (float)ctx.full.height
            : std::max(ctx.orthoSafe.y, 1.0f);
        const SceneBillboardProjection projected =
            projectBillboardToClip(scene, modelSpaceResolved.origin,
                                   modelSpaceResolved.scale, geometry.objSize,
                                   targetW, targetH);

        bool any = false;
        glm::vec2 lo(std::numeric_limits<float>::max());
        glm::vec2 hi(-std::numeric_limits<float>::max());
        for (const WEQuadVertex& vertex : projected.clipQuad) {
            if (!std::isfinite(vertex.px) || !std::isfinite(vertex.py)) continue;
            const glm::vec2 point(
                (vertex.px * 0.5f + 0.5f) * ctx.orthoSafe.x,
                (0.5f - vertex.py * 0.5f) * ctx.orthoSafe.y);
            lo.x = std::min(lo.x, point.x);
            lo.y = std::min(lo.y, point.y);
            hi.x = std::max(hi.x, point.x);
            hi.y = std::max(hi.y, point.y);
            any = true;
        }
        if (any && hi.x > lo.x && hi.y > lo.y) {
            outLo = lo;
            outHi = hi;
            return true;
        }
    }

    glm::vec2 topLeft, bottomRight;
    if (!evaluatedObjectBoundsCtx(ctx, obj.id, topLeft, bottomRight)) return false;
    const glm::vec2 a = scenePointToVisibleViewport(
        topLeft, ctx.orthoSize, ctx.orthoSafe);
    const glm::vec2 b = scenePointToVisibleViewport(
        bottomRight, ctx.orthoSize, ctx.orthoSafe);
    outLo = glm::vec2(std::min(a.x, b.x), std::min(a.y, b.y));
    outHi = glm::vec2(std::max(a.x, b.x), std::max(a.y, b.y));
    return true;
}

void SceneRenderer::dispatchCursorEventsCtx(
    RenderFrameContext& ctx,
    const std::unordered_set<int>& activeNamedObjectAnimationIds) {
    auto& scene = *ctx.scene;
    if (scene.scriptRuntime) {
        const bool cursorDebug = envFlag("SCENE_CURSOR_DEBUG", false);
        auto cursorWorldForEvent = [&](glm::vec2 pos01) {
            const glm::vec2 world = cursorWorldPositionFromViewport01(
                pos01, ctx.orthoSize, ctx.orthoSafe);
            return ScriptVec3{world.x, world.y, 0.0};
        };
        auto dispatchCursorEvent = [&](int runtimeObjectId,
                                       const char* type,
                                       glm::vec2 pos01) {
            return scene.scriptRuntime->dispatchCursorEvent(
                runtimeObjectId, type, pos01.x, pos01.y,
                cursorWorldForEvent(pos01));
        };

        // One-shot synthetic injection for headless verification.
        static bool s_forcedClickDone = false;
        if (!s_forcedClickDone) {
            if (const char* forcedClick = ::getenv("SCENE_FORCE_CLICK");
                forcedClick && *forcedClick) {
                float x = 0.5f, y = 0.5f;
                if (std::sscanf(forcedClick, "%f,%f", &x, &y) == 2) {
                    scene.pendingClick01 = glm::vec2(x, y);
                }
                s_forcedClickDone = true;
            }
            if (const char* forcedObject = ::getenv("SCENE_FORCE_CLICK_OBJECT");
                forcedObject && *forcedObject) {
                for (const auto& obj : scene.objects) {
                    const bool match =
                        std::to_string(obj.id) == forcedObject ||
                        (!obj.name.empty() &&
                         obj.name.find(forcedObject) != std::string::npos);
                    if (!match) continue;
                    auto it = scene.jsRuntimeObjId.find(obj.id);
                    if (it == scene.jsRuntimeObjId.end()) continue;
                    if (dispatchCursorEvent(
                            it->second, "cursorClick", glm::vec2(0.5f))) {
                        sLog.out("[Cursor] forced cursorClick -> ", obj.name,
                                 " (id ", obj.id, ")");
                    }
                }
                s_forcedClickDone = true;
            }
        }

        auto runtimeObjectHandlesAny = [&](
            int runtimeObjectId,
            std::initializer_list<const char*> types) {
            for (const char* type : types) {
                if (scene.scriptRuntime->objectHandlesCursor(
                        runtimeObjectId, type)) {
                    return true;
                }
            }
            return false;
        };

        auto findTopmostCursorObject = [&](
            const glm::vec2& pos01,
            std::initializer_list<const char*> handlers,
            const char* debugKind) {
            const glm::vec2 posVp = pos01 * ctx.orthoSafe;
            int bestObjId = -1;
            int bestRenderIdx = -1;
            int bestPriority = -1;
            for (size_t i = 0; i < scene.objects.size(); ++i) {
                const SceneObject& obj = scene.objects[i];
                auto it = scene.jsRuntimeObjId.find(obj.id);
                if (it == scene.jsRuntimeObjId.end()) continue;
                if (!runtimeObjectHandlesAny(it->second, handlers)) continue;
                if (objectHasOutlineBillboardMaterial(obj)) continue;
                const bool visibleForCursor =
                    ctx.transformResolver->resolveObjectVisible(obj) ||
                    activeNamedObjectAnimationIds.contains(obj.id);
                const bool allowHiddenHoverHitbox =
                    debugKind && std::strcmp(debugKind, "hover") == 0 &&
                    runtimeObjectHandlesAny(
                        it->second, {"cursorEnter", "cursorLeave"});
                if (!visibleForCursor && !allowHiddenHoverHitbox) continue;
                glm::vec2 lo, hi;
                if (!evaluatedObjectViewportBoundsCtx(ctx, obj, lo, hi)) continue;
                if (cursorDebug && debugKind &&
                    std::string(debugKind) != "hover") {
                    sLog.out("[Cursor] ", debugKind, " id ", obj.id, " '",
                             obj.name, "' vp=[", lo.x, ",", lo.y, " .. ", hi.x,
                             ",", hi.y, "] pos=", posVp.x, ",", posVp.y);
                }
                if (posVp.x < lo.x || posVp.x > hi.x ||
                    posVp.y < lo.y || posVp.y > hi.y) {
                    continue;
                }
                if (cursorDebug && debugKind &&
                    std::string(debugKind) == "hover") {
                    sLog.out("[Cursor] hover hit candidate id ", obj.id, " '",
                             obj.name, "' vp=[", lo.x, ",", lo.y, " .. ", hi.x,
                             ",", hi.y, "] mouse=", posVp.x, ",", posVp.y);
                }
                const int priority =
                    allowHiddenHoverHitbox && !visibleForCursor ? 1 : 0;
                if (priority > bestPriority ||
                    (priority == bestPriority && (int)i >= bestRenderIdx)) {
                    bestPriority = priority;
                    bestRenderIdx = (int)i;
                    bestObjId = obj.id;
                }
            }
            return bestObjId;
        };

        if (scene.mouseInputActive && scene.mousePos01.has_value()) {
            const glm::vec2 hover = *scene.mousePos01;
            const int hoverObjId = findTopmostCursorObject(
                hover, {"cursorEnter", "cursorLeave"}, "hover");
            if (hoverObjId != scene.cursorHoverObjectId) {
                const int oldObjId = scene.cursorHoverObjectId;
                if (oldObjId >= 0) {
                    auto oldIt = scene.jsRuntimeObjId.find(oldObjId);
                    if (oldIt != scene.jsRuntimeObjId.end() &&
                        scene.scriptRuntime->objectHandlesCursor(
                            oldIt->second, "cursorLeave")) {
                        dispatchCursorEvent(oldIt->second, "cursorLeave", hover);
                        if (cursorDebug) {
                            sLog.out("[Cursor] dispatched cursorLeave -> id ", oldObjId);
                        }
                    }
                }
                if (hoverObjId >= 0) {
                    auto newIt = scene.jsRuntimeObjId.find(hoverObjId);
                    if (newIt != scene.jsRuntimeObjId.end() &&
                        scene.scriptRuntime->objectHandlesCursor(
                            newIt->second, "cursorEnter")) {
                        dispatchCursorEvent(newIt->second, "cursorEnter", hover);
                        if (cursorDebug) {
                            sLog.out("[Cursor] dispatched cursorEnter -> id ", hoverObjId);
                        }
                    }
                }
                scene.cursorHoverObjectId = hoverObjId;
            }

            int moveObjId = scene.cursorActiveObjectId;
            auto moveIt = scene.jsRuntimeObjId.find(moveObjId);
            if (moveObjId < 0 || moveIt == scene.jsRuntimeObjId.end() ||
                !scene.scriptRuntime->objectHandlesCursor(
                    moveIt->second, "cursorMove")) {
                moveObjId = findTopmostCursorObject(
                    hover, {"cursorMove"}, "move");
                moveIt = scene.jsRuntimeObjId.find(moveObjId);
            }
            if (moveObjId >= 0 && moveIt != scene.jsRuntimeObjId.end() &&
                scene.scriptRuntime->objectHandlesCursor(
                    moveIt->second, "cursorMove")) {
                dispatchCursorEvent(moveIt->second, "cursorMove", hover);
                if (cursorDebug) {
                    sLog.out("[Cursor] dispatched cursorMove -> id ", moveObjId);
                }
            }
        }

        if (scene.pendingCursorDown01.has_value()) {
            const glm::vec2 down = *scene.pendingCursorDown01;
            scene.pendingCursorDown01.reset();
            const int bestObjId = findTopmostCursorObject(
                down, {"cursorDown", "cursorMove", "cursorUp"}, "down");
            scene.cursorActiveObjectId = bestObjId;
            if (bestObjId >= 0) {
                auto it = scene.jsRuntimeObjId.find(bestObjId);
                if (it != scene.jsRuntimeObjId.end() &&
                    scene.scriptRuntime->objectHandlesCursor(
                        it->second, "cursorDown")) {
                    dispatchCursorEvent(it->second, "cursorDown", down);
                    if (cursorDebug) {
                        sLog.out("[Cursor] dispatched cursorDown -> id ", bestObjId);
                    }
                }
            }
        }

        if (scene.pendingCursorUp01.has_value()) {
            const glm::vec2 up = *scene.pendingCursorUp01;
            scene.pendingCursorUp01.reset();
            int bestObjId = scene.cursorActiveObjectId;
            auto it = scene.jsRuntimeObjId.find(bestObjId);
            if (bestObjId < 0 || it == scene.jsRuntimeObjId.end()) {
                bestObjId = findTopmostCursorObject(up, {"cursorUp"}, "up");
                it = scene.jsRuntimeObjId.find(bestObjId);
            }
            if (bestObjId >= 0 && it != scene.jsRuntimeObjId.end() &&
                scene.scriptRuntime->objectHandlesCursor(
                    it->second, "cursorUp")) {
                dispatchCursorEvent(it->second, "cursorUp", up);
                if (cursorDebug) {
                    sLog.out("[Cursor] dispatched cursorUp -> id ", bestObjId);
                }
            }
            scene.cursorActiveObjectId = -1;
        }

        const bool pointerClickThisFrame = scene.pendingClick01.has_value();
        scene.pointerClickPulse = pointerClickThisFrame ? 1.0f : 0.0f;
        if (scene.pendingClick01.has_value()) {
            const glm::vec2 click = *scene.pendingClick01;
            scene.pendingClick01.reset();
            const glm::vec2 clickVp = click * ctx.orthoSafe;
            const int bestObjId = findTopmostCursorObject(
                click, {"cursorClick"}, "click");
            if (bestObjId >= 0) {
                auto it = scene.jsRuntimeObjId.find(bestObjId);
                dispatchCursorEvent(it->second, "cursorClick", click);
                if (cursorDebug) {
                    sLog.out("[Cursor] dispatched cursorClick -> id ", bestObjId);
                }
            } else if (cursorDebug) {
                sLog.out("[Cursor] click ", clickVp.x, ",", clickVp.y,
                         " hit no clickable object");
            }
        }
    } else if (scene.pendingClick01.has_value()) {
        scene.pointerClickPulse = 1.0f;
        scene.pendingClick01.reset();
    }
}

} // namespace SceneRuntime
