// WEScriptRuntime implementation — see WEScriptRuntime.h.
// The only TU that includes <JavaScriptCore>. Host objects thisObject/thisLayer are
// JS Proxies whose get/set route through native blocks (__hostGet/__hostSet) into the
// C++ ScriptObjectState. shared / createScriptProperties / Vec2-4 / console /
// localStorage / engine live in the JS prelude (the wallpaper's own JS populates
// `shared`; we only provide the container).
#import <Foundation/Foundation.h>
#import <JavaScriptCore/JavaScriptCore.h>

#include "WEScriptRuntime.h"
#include "WEScriptHostTransform.h"
#include "WEScriptPrelude.h"
#include "../SceneFakeClock.h"
#include "../PuppetAnimationClockPolicy.h"
#include <set>

#include <cmath>
#include <chrono>
#include <algorithm>
#include <vector>
#include <map>
#include <limits>
#include <cstdlib>
#include <cstdio>

using SceneRuntime::ScriptObjectState;
using SceneRuntime::ScriptDynamicLayerState;
using SceneRuntime::ScriptValue;
using SceneRuntime::ScriptVec3;

// ---- small Obj-C holder so all JSValue/JSContext refs are ARC-retained ----
@interface WEScriptBridge : NSObject
@property(nonatomic, strong) JSContext* ctx;
@property(nonatomic, strong) NSMutableArray<NSString*>* exceptions;
@property(nonatomic, strong) NSMutableArray* objProxies;    // JSValue per objId
@property(nonatomic, strong) NSMutableArray* layerProxies;  // JSValue per objId
@property(nonatomic, strong) NSMutableArray* lifecycles;    // JSValue per script
@property(nonatomic, strong) NSMutableArray* cachedInitFunctions; // JSValue per script
@property(nonatomic, strong) NSMutableArray* updateFunctions; // cached JSValue per script
@property(nonatomic, strong) NSMutableArray<NSString*>* boundPropertyNames;
@end
@implementation WEScriptBridge
@end

namespace SceneRuntime {

namespace {

NSString* preprocess(const std::string& srcUtf8) {
    NSMutableString* m = [[NSMutableString alloc] initWithUTF8String:srcUtf8.c_str()];
    if (!m) m = [NSMutableString string];
    [m replaceOccurrencesOfString:@"'use strict';" withString:@"" options:0 range:NSMakeRange(0, m.length)];
    [m replaceOccurrencesOfString:@"\"use strict\";" withString:@"" options:0 range:NSMakeRange(0, m.length)];
    NSRegularExpression* exportRe =
        [NSRegularExpression regularExpressionWithPattern:@"\\bexport[\\s\\p{Zs}]+(?=(?:(?:async[\\s\\p{Zs}]+)?function\\b)|const\\b|let\\b|var\\b|class\\b)"
                                                  options:0 error:nil];
    [exportRe replaceMatchesInString:m options:0 range:NSMakeRange(0, m.length) withTemplate:@""];
    NSRegularExpression* re = [NSRegularExpression regularExpressionWithPattern:@"(?m)^\\s*import\\b.*$"
                                                                       options:0 error:nil];
    [re replaceMatchesInString:m options:0 range:NSMakeRange(0, m.length) withTemplate:@"/*import*/"];
    // WE's JS tolerates `obj.123(...)` — a numeric property after a dot (an obfuscation
    // artifact, e.g. mumu's `thisLayer.111("LogoShake")`); standard JSC rejects it as a
    // SyntaxError, which fails the whole module. Rewrite `<expr>.<digits>` to bracket
    // notation so the module parses (the unknown numeric member no-ops at runtime). The
    // leading char class excludes digits, so real decimals like `5.111` are left alone.
    NSRegularExpression* numProp =
        [NSRegularExpression regularExpressionWithPattern:@"([A-Za-z_$\\)\\]])\\.([0-9]+)"
                                                  options:0 error:nil];
    [numProp replaceMatchesInString:m options:0 range:NSMakeRange(0, m.length)
                       withTemplate:@"$1[\"$2\"]"];
    return m;
}

ScriptVec3 jsToVec(JSValue* v) {
    // WE convention: assigning a scalar to a vector property broadcasts to all axes
    // (e.g. the media cover's `thisObject.scale = scriptProperties.scale / m_size` is a NUMBER →
    // uniform scale). Without this, a scalar read `.x/.y/.z` → undefined → NaN → the readback's
    // finite guard drops it → the cover stays collapsed at its authored 0 scale (invisible).
    if (v && [v isNumber]) { const double n = [v toDouble]; return ScriptVec3(n, n, n); }
    const double invalid = std::numeric_limits<double>::quiet_NaN();
    auto component = [&](NSString* key, double missing) {
        if (!v || [v isUndefined] || [v isNull]) return missing;
        JSValue* member = v[key];
        if (!member || [member isUndefined] || [member isNull]) return missing;
        if (![member isNumber]) return invalid;
        const double value = [member toDouble];
        return std::isfinite(value) ? value : invalid;
    };
    // X/Y are required. Keep a missing Z compatible with Vec2 returns, but
    // preserve invalid X/Y as NaN so the existing finite readback gate rejects
    // the entire vector instead of silently collapsing it to (0,0,0).
    return ScriptVec3(component(@"x", invalid),
                      component(@"y", invalid),
                      component(@"z", 0.0));
}

std::string jsToStdString(JSValue* v, const std::string& fallback = std::string()) {
    if (!v || [v isUndefined] || [v isNull]) return fallback;
    NSString* s = [v toString];
    return s ? (s.UTF8String ?: fallback) : fallback;
}

double jsToDoubleDefault(JSValue* v, double fallback) {
    if (!v || [v isUndefined] || [v isNull]) return fallback;
    const double out = [v toDouble];
    return std::isfinite(out) ? out : fallback;
}

bool jsToBoolDefault(JSValue* v, bool fallback) {
    if (!v || [v isUndefined] || [v isNull]) return fallback;
    return [v toBool];
}

std::string basenameWithoutExtension(std::string path) {
    const size_t slash = path.find_last_of("/\\");
    if (slash != std::string::npos) path = path.substr(slash + 1);
    const size_t dot = path.find_last_of('.');
    if (dot != std::string::npos) path.resize(dot);
    return path;
}
bool jsLooksVec(JSValue* v) {
    if (!v || ![v isObject]) return false;
    JSValue* ctor = v[@"constructor"];
    NSString* ctorName = (ctor && ![ctor isUndefined]) ? [ctor[@"name"] toString] : nil;
    if ([ctorName isEqualToString:@"Vec2"] ||
        [ctorName isEqualToString:@"Vec3"] ||
        [ctorName isEqualToString:@"Vec4"]) {
        return true;
    }
    JSValue* x = v[@"x"];
    return x && ![x isUndefined];
}

// The bound property name is the last path segment ("object/visible" -> "visible",
// "object/effects[1]/.../Inner Color" -> "Inner Color"). init(value)/update(value)
// receive that property's current value.
std::string boundPropName(const std::string& path) {
    auto pos = path.rfind('/');
    return pos == std::string::npos ? path : path.substr(pos + 1);
}

std::string svKey(int objId, int effectInstanceId, const std::string& prop) {
    return std::to_string(objId) + "|" + std::to_string(effectInstanceId) + "|" + prop;
}

bool envTruthy(const char* name) {
    const char* v = ::getenv(name);
    if (!v || !*v) return false;
    return v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y';
}

ScriptValue jsToScriptValue(JSValue* val) {
    ScriptValue sv;
    if (jsLooksVec(val)) { sv.kind = ScriptValue::Kind::Vec3; sv.vec = jsToVec(val); }
    else if ([val isBoolean]) { sv.kind = ScriptValue::Kind::Bool; sv.boolean = [val toBool]; }
    else if ([val isString]) { sv.kind = ScriptValue::Kind::String; sv.str = [val toString].UTF8String ?: ""; }
    else { sv.kind = ScriptValue::Kind::Number; sv.number = [val toDouble]; }
    return sv;
}

JSValue* scriptValueToJs(JSContext* ctx, const ScriptValue& v) {
    switch (v.kind) {
        case ScriptValue::Kind::Number: return [JSValue valueWithDouble:v.number inContext:ctx];
        case ScriptValue::Kind::Bool:   return [JSValue valueWithBool:v.boolean inContext:ctx];
        case ScriptValue::Kind::String: return [JSValue valueWithObject:[NSString stringWithUTF8String:v.str.c_str()] inContext:ctx];
        case ScriptValue::Kind::Vec3:   return [ctx[@"Vec3"] constructWithArguments:@[@(v.vec.x), @(v.vec.y), @(v.vec.z)]];
    }
    return [JSValue valueWithUndefinedInContext:ctx];
}

NSArray* scriptMat4ToArray(const ScriptMat4& m) {
    NSMutableArray* values = [NSMutableArray arrayWithCapacity:16];
    for (double v : m) [values addObject:@(v)];
    return values;
}

JSValue* scriptCameraTransformsToJs(JSContext* ctx, const ScriptCameraTransforms& transforms) {
    return [JSValue valueWithObject:@{
        @"view": scriptMat4ToArray(transforms.view),
        @"projection": scriptMat4ToArray(transforms.projection),
        @"viewProjection": scriptMat4ToArray(transforms.viewProjection),
    } inContext:ctx];
}

bool jsToScriptMat4(JSValue* value, ScriptMat4& out) {
    if (!value || [value isUndefined] || [value isNull]) return false;
    JSValue* source = value;
    if ([value isObject]) {
        JSValue* member = value[@"m"];
        if (member && ![member isUndefined] && ![member isNull]) source = member;
    }
    NSArray* arr = [source toArray];
    if (!arr || arr.count < 16) return false;
    ScriptMat4 parsed{};
    for (NSUInteger i = 0; i < 16; ++i) {
        id raw = arr[i];
        const double v = [raw respondsToSelector:@selector(doubleValue)] ? [raw doubleValue] : 0.0;
        if (!std::isfinite(v)) return false;
        parsed[i] = v;
    }
    out = parsed;
    return true;
}

ScriptMat4 multiplyScriptMat4(const ScriptMat4& a, const ScriptMat4& b) {
    ScriptMat4 out{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            double v = 0.0;
            for (int k = 0; k < 4; ++k) {
                v += a[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = v;
        }
    }
    return out;
}

bool jsDirtyBridgeEnabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("SCENE_JS_DIRTY_BRIDGE");
        return !(value && value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}

bool jsPreparedReadbackEnabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("SCENE_JS_PREPARED_READBACK");
        return !(value && value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}

struct BuiltinReturnInfo {
    size_t index = 0;
    uint32_t field = 0;
};

std::optional<BuiltinReturnInfo> builtinReturnInfo(const std::string& property) {
    if (property == "visible")
        return BuiltinReturnInfo{0, ScriptObjectState::kVisible};
    if (property == "alpha")
        return BuiltinReturnInfo{1, ScriptObjectState::kAlpha};
    if (property == "brightness")
        return BuiltinReturnInfo{2, ScriptObjectState::kBrightness};
    if (property == "origin")
        return BuiltinReturnInfo{3, ScriptObjectState::kOrigin};
    if (property == "scale")
        return BuiltinReturnInfo{4, ScriptObjectState::kScale};
    if (property == "angles")
        return BuiltinReturnInfo{5, ScriptObjectState::kAngles};
    if (property == "parallaxDepth")
        return BuiltinReturnInfo{6, ScriptObjectState::kParallax};
    if (property == "text")
        return BuiltinReturnInfo{7, ScriptObjectState::kText};
    return std::nullopt;
}

} // namespace

struct ScriptMeta {
    int objId;
    std::string prop;
    std::string boundProp;
    int eff = -1;
    bool deadTextReturn = false;
    std::string valueKey;
};
struct DynamicLayerMeta {
    int objId = -1;
    std::string image;
    bool destroyed = false;
    bool hasSortOrder = false;
    double sortOrder = 0.0;
    uint64_t creationOrder = 0;
};
struct ScriptObjectReturnCache {
    uint32_t mask = 0;
    std::array<ScriptValue, 8> values;
};

struct WEScriptRuntime::Impl {
    WEScriptBridge* bridge = nil;
    std::vector<ScriptObjectState> objects;
    std::vector<DynamicLayerMeta> dynamicLayers;
    std::vector<ScriptMeta> scripts;     // parallel to bridge.lifecycles
    std::vector<size_t> updateScriptIndices;
    std::vector<ScriptObjectReturnCache> objectReturns; // parallel to objects
    std::vector<std::string> errs;
    std::map<std::string, int> hostHits; // thisObject/thisLayer access counts
    std::map<std::string, ScriptValue> boundValues; // pushed inputs for init/update(value)
    std::map<std::string, ScriptValue> returns;     // captured init/update return values
    std::map<std::pair<int, std::string>, double> animFrameCount; // (objId, animKey) -> getAnimation() frame span
    std::map<std::pair<int, std::string>, ScriptAnimSlot> animSlots; // (objId, animKey) -> live timeline slot
    std::map<int, std::pair<double, double>> textureAnimationInfo; // objId -> (frames, duration seconds)
    int curObj = -1;                                 // object whose script is currently running (init/update)
    std::string curProp;                             // its bound property — getAnimation() picks the right track length
    int curEff = -1;                                 // its effect instance id (-1 = object-level) — disambiguates same-named constants
    // coverReveal off => getAnimation() timelines key by bound property alone (legacy per-object
    // behavior == 5cc0ade). On => key per effect pass (eff:prop) so the media cover's two
    // visible_area Area passes don't conflate.
    bool coverReveal = false;
    bool fireAnimationEvents = false;
    ScriptCameraTransforms cameraTransforms;
    ScriptCameraTransforms cameraOverride;
    bool cameraOverridden = false;
    bool audioBuffersKnownPresent = false;
    bool cursorInputInitialized = false;
    ScriptVec3 lastCursorWorld;
    double lastCursorNormalizedX = 0.5;
    double lastCursorNormalizedY = 0.5;
    bool lastPointerButtonDown = false;
    int parseErrors = 0;
    int runErrors = 0;

    JSContext* ctx() { return bridge.ctx; }
    bool dynamicLayerDestroyed(int objId) const {
        for (const auto& layer : dynamicLayers) {
            if (layer.objId == objId) return layer.destroyed;
        }
        return false;
    }
    bool isDynamicLayer(int objId) const {
        for (const auto& layer : dynamicLayers) {
            if (layer.objId == objId) return true;
        }
        return false;
    }
    DynamicLayerMeta* dynamicLayer(int objId) {
        for (auto& layer : dynamicLayers) {
            if (layer.objId == objId) return &layer;
        }
        return nullptr;
    }
    const DynamicLayerMeta* dynamicLayer(int objId) const {
        for (const auto& layer : dynamicLayers) {
            if (layer.objId == objId) return &layer;
        }
        return nullptr;
    }
    bool isLiveObjectId(int objId) const {
        return objId >= 0 && objId < (int)objects.size() && !dynamicLayerDestroyed(objId);
    }
    double dynamicLayerOrderValue(const DynamicLayerMeta& layer) const {
        return layer.hasSortOrder ? layer.sortOrder : static_cast<double>(layer.creationOrder);
    }
    std::vector<size_t> liveDynamicLayerIndicesSorted() const {
        std::vector<size_t> indices;
        indices.reserve(dynamicLayers.size());
        for (size_t i = 0; i < dynamicLayers.size(); ++i) {
            if (dynamicLayers[i].destroyed) continue;
            if (!isLiveObjectId(dynamicLayers[i].objId)) continue;
            indices.push_back(i);
        }
        std::stable_sort(indices.begin(), indices.end(), [&](size_t lhs, size_t rhs) {
            const double lo = dynamicLayerOrderValue(dynamicLayers[lhs]);
            const double ro = dynamicLayerOrderValue(dynamicLayers[rhs]);
            if (lo != ro) return lo < ro;
            return dynamicLayers[lhs].creationOrder < dynamicLayers[rhs].creationOrder;
        });
        return indices;
    }
    std::vector<int> liveLayerIds() const {
        std::vector<int> ids;
        ids.reserve(objects.size());
        for (size_t i = 0; i < objects.size(); ++i) {
            const int objId = (int)i;
            if (!isLiveObjectId(objId) || isDynamicLayer(objId)) continue;
            ids.push_back(objId);
        }
        for (size_t idx : liveDynamicLayerIndicesSorted()) {
            ids.push_back(dynamicLayers[idx].objId);
        }
        return ids;
    }
    int resolveLayerId(JSValue* value) const {
        if (!value || [value isUndefined] || [value isNull]) return -1;
        if ([value isNumber]) return (int)[value toInt32];
        if ([value isObject]) {
            JSValue* idValue = value[@"__objId"];
            if (idValue && ![idValue isUndefined] && ![idValue isNull]) {
                return (int)[idValue toInt32];
            }
        }
        const std::string name = jsToStdString(value);
        if (!name.empty()) {
            for (int id : liveLayerIds()) {
                if (id >= 0 && id < (int)objects.size() && objects[id].name == name) return id;
            }
        }
        return -1;
    }
    void assignDynamicLayerOrder(const std::vector<size_t>& sortedIndices) {
        for (size_t i = 0; i < sortedIndices.size(); ++i) {
            DynamicLayerMeta& layer = dynamicLayers[sortedIndices[i]];
            layer.hasSortOrder = true;
            layer.sortOrder = static_cast<double>(i);
        }
    }
    int sortDynamicLayer(JSValue* target, JSValue* anchor, JSValue* mode) {
        const int targetId = resolveLayerId(target);
        DynamicLayerMeta* targetLayer = dynamicLayer(targetId);
        if (!targetLayer || targetLayer->destroyed) return 0;

        std::vector<size_t> ordered = liveDynamicLayerIndicesSorted();
        ordered.erase(std::remove_if(ordered.begin(), ordered.end(), [&](size_t idx) {
            return dynamicLayers[idx].objId == targetId;
        }), ordered.end());

        size_t insertIndex = ordered.size();
        if (anchor && ![anchor isUndefined] && ![anchor isNull]) {
            if ([anchor isNumber]) {
                const int raw = (int)[anchor toInt32];
                insertIndex = (size_t)std::clamp(raw, 0, (int)ordered.size());
            } else {
                const int anchorId = resolveLayerId(anchor);
                auto it = std::find_if(ordered.begin(), ordered.end(), [&](size_t idx) {
                    return dynamicLayers[idx].objId == anchorId;
                });
                if (it == ordered.end()) return 0;
                const std::string modeText = jsToStdString(mode);
                const bool before = modeText.find("before") != std::string::npos ||
                                    modeText.find("front") != std::string::npos ||
                                    modeText.find("above") != std::string::npos;
                insertIndex = (size_t)std::distance(ordered.begin(), it) + (before ? 0u : 1u);
            }
        }

        const size_t targetIndex = (size_t)std::distance(dynamicLayers.data(), targetLayer);
        insertIndex = std::min(insertIndex, ordered.size());
        ordered.insert(ordered.begin() + (ptrdiff_t)insertIndex, targetIndex);
        assignDynamicLayerOrder(ordered);
        return 1;
    }
    int appendObjectProxy(const std::string& name) {
        const int objId = (int)objects.size();
        ScriptObjectState st;
        st.name = name;
        objects.push_back(st);
        objectReturns.emplace_back();
        JSValue* o = [ctx()[@"__makeHost"] callWithArguments:@[@"thisObject", @(objId)]];
        JSValue* l = [ctx()[@"__makeHost"] callWithArguments:@[@"thisLayer", @(objId)]];
        [bridge.objProxies addObject:o ?: [JSValue valueWithUndefinedInContext:ctx()]];
        [bridge.layerProxies addObject:l ?: [JSValue valueWithUndefinedInContext:ctx()]];
        return objId;
    }
    void storeReturn(const ScriptMeta& meta, ScriptValue value) {
        returns[meta.valueKey] = value;
        if (meta.eff != -1 || meta.objId < 0 ||
            meta.objId >= static_cast<int>(objectReturns.size())) {
            return;
        }
        const auto info = builtinReturnInfo(meta.boundProp);
        if (!info) return;
        auto finiteComponent = [](double v) { return std::isfinite(v); };
        bool feedsNextUpdate = false;
        switch (info->field) {
            case ScriptObjectState::kVisible:
                feedsNextUpdate = value.kind == ScriptValue::Kind::Bool ||
                    (value.kind == ScriptValue::Kind::Number && finiteComponent(value.number));
                break;
            case ScriptObjectState::kAlpha:
            case ScriptObjectState::kBrightness:
                feedsNextUpdate = value.kind == ScriptValue::Kind::Number && finiteComponent(value.number);
                break;
            case ScriptObjectState::kOrigin:
            case ScriptObjectState::kScale:
            case ScriptObjectState::kAngles:
            case ScriptObjectState::kParallax:
                feedsNextUpdate = value.kind == ScriptValue::Kind::Vec3 &&
                    finiteComponent(value.vec.x) && finiteComponent(value.vec.y) &&
                    finiteComponent(value.vec.z);
                break;
            case ScriptObjectState::kText:
                feedsNextUpdate = value.kind == ScriptValue::Kind::String;
                break;
            default:
                break;
        }
        if (feedsNextUpdate) {
            // WE property scripts are stateful: update(value) receives the
            // value returned by the preceding init/update call. Feeding the
            // authored seed every frame makes accumulators and typewriters
            // restart continuously (Arona's Welcome oscillated between empty
            // and one character). Invalid transform returns deliberately do
            // not replace the last valid value.
            boundValues[meta.valueKey] = value;
        }
        ScriptObjectReturnCache& cache = objectReturns[meta.objId];
        cache.values[info->index] = std::move(value);
        cache.mask |= info->field;
    }
    bool tookException(const char* phase, const std::string& who) {
        if (bridge.exceptions.count == 0) return false;
        std::string e = [bridge.exceptions.firstObject UTF8String] ?: "?";
        if (errs.size() < 400) errs.push_back(std::string("[") + phase + "] " + who + ": " + e);
        [bridge.exceptions removeAllObjects];
        return true;
    }
};

// ---- native host get/set: route JS thisObject/thisLayer access to C++ state ----
namespace {

bool writeMatchingBoundConstants(WEScriptRuntime::Impl* impl,
                                 int objId,
                                 const std::string& key,
                                 const ScriptValue& value) {
    const std::string prefix = std::to_string(objId) + "|";
    const std::string suffix = "|" + key;
    bool matched = false;
    for (auto& [boundKey, boundValue] : impl->boundValues) {
        if (boundKey.rfind(prefix, 0) != 0) continue;
        if (boundKey.size() < suffix.size() ||
            boundKey.compare(boundKey.size() - suffix.size(), suffix.size(), suffix) != 0) {
            continue;
        }
        boundValue = value;
        impl->returns[boundKey] = value;
        matched = true;
    }
    return matched;
}

JSValue* hostGet(WEScriptRuntime::Impl* impl, NSString* label, int objId, NSString* keyNS) {
    JSContext* ctx = impl->ctx();
    std::string key = keyNS.UTF8String ?: "";
    // hostHits is a diagnostic (apiHitReport) — gate it: the string concat + map op ran on
    // EVERY thisObject/thisLayer access. SCENE_JS_API_HITS=1 to re-enable.
    static const bool kApiHits = []{ const char* s = ::getenv("SCENE_JS_API_HITS"); return s && s[0] == '1' && s[1] == '\0'; }();
    if (kApiHits) impl->hostHits[std::string(label.UTF8String ?: "?") + "." + key]++;

    auto vec3 = [&](const ScriptVec3& v) -> JSValue* {
        return [ctx[@"Vec3"] constructWithArguments:@[@(v.x), @(v.y), @(v.z)]];
    };

    if (objId < 0 || objId >= (int)impl->objects.size()) {
        if (key == "name") return [JSValue valueWithObject:@"" inContext:ctx];
        if (key == "origin" || key == "angles" || key == "size" || key == "parallaxDepth")
            return vec3(ScriptVec3(0, 0, 0));
        if (key == "scale" || key == "color")
            return vec3(ScriptVec3(1, 1, 1));
        if (key == "visible") return [JSValue valueWithBool:false inContext:ctx];
        if (key == "alpha" || key == "brightness" || key == "stage" || key == "animationspeed")
            return [JSValue valueWithDouble:1.0 inContext:ctx];
        if (key == "ripplestrength") return [JSValue valueWithDouble:0.0 inContext:ctx];
        if (key == "text") return [JSValue valueWithObject:@"" inContext:ctx];
        return [JSValue valueWithUndefinedInContext:ctx];
    }
    ScriptObjectState& s = impl->objects[objId];

    // A renderer-pushed bound value (e.g. the current effect-pass constant) wins, so
    // a constant-bound update(value) sees the live constant value. Skip the svKey string
    // build entirely when no bound values exist (the common case) — pure per-access savings.
    if (!impl->boundValues.empty()) {
        auto bv = impl->boundValues.find(svKey(objId, impl->curEff, key));
        if (bv == impl->boundValues.end() && impl->curEff != -1)
            bv = impl->boundValues.find(svKey(objId, -1, key));
        if (bv != impl->boundValues.end())
            return scriptValueToJs(ctx, bv->second);
    }

    if (key == "name") return [JSValue valueWithObject:[NSString stringWithUTF8String:s.name.c_str()] inContext:ctx];
    if (key == "origin") return vec3(s.origin);
    if (key == "scale") return vec3(s.scale);
    if (key == "angles") return vec3(s.angles);
    if (key == "size") return vec3(s.size);
    if (key == "color") return vec3(s.color);
    if (key == "parallaxDepth") return vec3(s.parallaxDepth);
    if (key == "stage") return [JSValue valueWithDouble:s.stage inContext:ctx];
    if (key == "alpha") return [JSValue valueWithDouble:s.alpha inContext:ctx];
    if (key == "brightness") return [JSValue valueWithDouble:s.brightness inContext:ctx];
    if (key == "animationspeed") return [JSValue valueWithDouble:s.animationspeed inContext:ctx];
    if (key == "ripplestrength") return [JSValue valueWithDouble:s.ripplestrength inContext:ctx];
    if (key == "visible") return [JSValue valueWithBool:s.visible inContext:ctx];
    if (key == "playing") return [JSValue valueWithBool:s.playing inContext:ctx];
    if (key == "text") return [JSValue valueWithObject:[NSString stringWithUTF8String:s.text.c_str()] inContext:ctx];
    if (key == "getAnimation") return ctx[@"__makeAnimation"]; // stub handle factory (Phase 1)
    auto it = s.extra.find(key);
    if (it != s.extra.end()) {
        const ScriptValue& v = it->second;
        switch (v.kind) {
            case ScriptValue::Kind::Number: return [JSValue valueWithDouble:v.number inContext:ctx];
            case ScriptValue::Kind::Bool:   return [JSValue valueWithBool:v.boolean inContext:ctx];
            case ScriptValue::Kind::String: return [JSValue valueWithObject:[NSString stringWithUTF8String:v.str.c_str()] inContext:ctx];
            case ScriptValue::Kind::Vec3:   return vec3(v.vec);
        }
    }
    return [JSValue valueWithUndefinedInContext:ctx];
}

void markScriptObjectWrite(ScriptObjectState& state, uint32_t fields) {
    state.writeMask |= fields;
    state.frameWriteMask |= fields;
}

void hostSet(WEScriptRuntime::Impl* impl, NSString* label, int objId, NSString* keyNS, JSValue* val) {
    if (objId < 0 || objId >= (int)impl->objects.size()) return;
    ScriptObjectState& s = impl->objects[objId];
    std::string key = keyNS.UTF8String ?: "";
    static const bool kApiHitsSet = []{ const char* s = ::getenv("SCENE_JS_API_HITS"); return s && s[0] == '1' && s[1] == '\0'; }();
    if (kApiHitsSet) impl->hostHits[std::string("SET ") + (label.UTF8String ?: "?") + "." + key]++;

    if (impl->curEff >= 0 && key == impl->curProp) {
        // Effect/material constant scripts expose the bound constant through the
        // same property name as object fields such as "scale" or "visible".
        // Treat writes to that bound property as pass read-back, not as object
        // transform mutation, otherwise effect-local scripts can accidentally
        // reshape the whole layer. This includes `visible`: WE's standard
        // media-cover template (blend show + blendgradient crossfade with a
        // 1s setTimeout self-hide; media/mumu, attached to both fullscreen
        // backdrops AND small cover/avatar layers) only works if the write
        // toggles the EFFECT pass, never the object — an object-level write
        // hides the whole cover ~1s after the first mediaThumbnailChanged
        // and it stays blank until the next track change.
        const ScriptValue sv = jsToScriptValue(val);
        const std::string k = svKey(objId, impl->curEff, key);
        impl->returns[k] = sv;
        impl->boundValues[k] = sv;
        return;
    }

    if (key == "origin")        { s.origin = jsToVec(val); markScriptObjectWrite(s, ScriptObjectState::kOrigin); return; }
    if (key == "scale")         { s.scale = jsToVec(val); markScriptObjectWrite(s, ScriptObjectState::kScale); return; }
    if (key == "angles")        { s.angles = jsToVec(val); markScriptObjectWrite(s, ScriptObjectState::kAngles); return; }
    if (key == "size")          { s.size = jsToVec(val); markScriptObjectWrite(s, ScriptObjectState::kSize); return; }
    if (key == "color")         { s.color = jsToVec(val); markScriptObjectWrite(s, ScriptObjectState::kColor); return; }
    if (key == "parallaxDepth") { s.parallaxDepth = jsToVec(val); markScriptObjectWrite(s, ScriptObjectState::kParallax); return; }
    if (key == "stage")         { s.stage = [val toDouble]; markScriptObjectWrite(s, ScriptObjectState::kStage); return; }
    if (key == "alpha")         { s.alpha = [val toDouble]; markScriptObjectWrite(s, ScriptObjectState::kAlpha); return; }
    if (key == "brightness")    { s.brightness = [val toDouble]; markScriptObjectWrite(s, ScriptObjectState::kBrightness); return; }
    if (key == "animationspeed"){ s.animationspeed = [val toDouble]; markScriptObjectWrite(s, ScriptObjectState::kAnimSpeed); return; }
    if (key == "ripplestrength"){ s.ripplestrength = [val toDouble]; markScriptObjectWrite(s, ScriptObjectState::kRipple); return; }
    if (key == "visible")       { s.visible = [val toBool]; markScriptObjectWrite(s, ScriptObjectState::kVisible); return; }
    if (key == "playing") {
        const bool playing = val ? [val toBool] : false;
        if (s.playing != playing) {
            s.playing = playing;
            markScriptObjectWrite(s, ScriptObjectState::kPlaying);
        }
        return;
    }
    if (key == "text") {
        s.text = [val toString].UTF8String ?: "";
        markScriptObjectWrite(s, ScriptObjectState::kText);
        ScriptValue textValue;
        textValue.kind = ScriptValue::Kind::String;
        textValue.str = s.text;
        // Keep both return paths coherent with the direct host assignment. The map is
        // the state fed into a later update(value); objectReturns is the prepared
        // renderer readback cache. Leaving either at init()'s placeholder makes sparse
        // listener/timer writes appear to revert between callbacks.
        writeMatchingBoundConstants(impl, objId, key, textValue);
        if (objId < static_cast<int>(impl->objectReturns.size())) {
            const auto info = builtinReturnInfo(key);
            if (info) {
                ScriptObjectReturnCache& cache = impl->objectReturns[objId];
                cache.values[info->index] = textValue;
                cache.mask |= info->field;
            }
        }
        if (std::getenv("SCENE_JS_TEXT_DEBUG")) {
            fprintf(stderr,
                    "[JsTextWrite] target=%d '%s' context=%d prop='%s' value='%s'\n",
                    objId, s.name.c_str(), impl->curObj, impl->curProp.c_str(), s.text.c_str());
        }
        return;
    }
    if (key == "name")          { s.name = [val toString].UTF8String ?: ""; return; }
    const ScriptValue sv = jsToScriptValue(val);
    // WE listener callbacks can write through a proxy captured by another script, e.g.
    // listener.thisObject['Inner Color'] from xy's shared event dispatcher. In that callback the
    // native curEff/curProp still belongs to the dispatching script, so route the assignment by
    // target object + bound constant name when a matching pass constant already exists.
    if (writeMatchingBoundConstants(impl, objId, key, sv)) return;
    s.extra[key] = sv;
    markScriptObjectWrite(s, ScriptObjectState::kExtra);
}

} // namespace

// ============================ public API ============================

WEScriptRuntime::WEScriptRuntime(bool coverReveal, bool fireAnimationEvents) : m_(std::make_unique<Impl>()) {
    @autoreleasepool {
        WEScriptBridge* b = [WEScriptBridge new];
        b.ctx = [JSContext new];
        b.exceptions = [NSMutableArray array];
        b.objProxies = [NSMutableArray array];
        b.layerProxies = [NSMutableArray array];
        b.lifecycles = [NSMutableArray array];
        b.cachedInitFunctions = [NSMutableArray array];
        b.updateFunctions = [NSMutableArray array];
        b.boundPropertyNames = [NSMutableArray array];
        m_->bridge = b;
        m_->coverReveal = coverReveal || envTruthy("SCENE_JS_COVER_REVEAL");
        m_->fireAnimationEvents = fireAnimationEvents ||
                                  envTruthy("SCENE_JS_ANIM_EVENTS") ||
                                  m_->coverReveal;

        __block NSMutableArray* exc = b.exceptions;
        b.ctx.exceptionHandler = ^(JSContext*, JSValue* e) {
            [exc addObject:[NSString stringWithFormat:@"%@", e]];
        };

        Impl* impl = m_.get();
        b.ctx[@"__audioBufferRegistered"] = ^{
            impl->audioBuffersKnownPresent = true;
        };
        // native host get/set bridges (captured by the JS proxies)
        b.ctx[@"__hostGet"] = ^JSValue*(NSString* label, JSValue* objId, NSString* key) {
            return hostGet(impl, label, (int)[objId toInt32], key);
        };
        b.ctx[@"__hostSet"] = ^(NSString* label, JSValue* objId, NSString* key, JSValue* v) {
            hostSet(impl, label, (int)[objId toInt32], key, v);
        };
        b.ctx[@"__hostParentId"] = ^int(JSValue* objId) {
            const int oid = objId ? (int)[objId toInt32] : -1;
            if (oid < 0 || oid >= (int)impl->objects.size()) return -1;
            const int parent = impl->objects[oid].parentObjId;
            return (parent >= 0 && parent < (int)impl->objects.size() && parent != oid) ? parent : -1;
        };
        b.ctx[@"__hostTransformMatrix"] = ^JSValue*(JSValue* objId) {
            const int oid = objId ? (int)[objId toInt32] : -1;
            const ScriptMat4 m = scriptObjectWorldMatrix(impl->objects, oid);
            NSMutableArray* values = [NSMutableArray arrayWithCapacity:16];
            for (double v : m) [values addObject:@(v)];
            return [JSValue valueWithObject:@{@"m": values} inContext:impl->ctx()];
        };
        b.ctx[@"__sceneGetCameraTransforms"] = ^JSValue*() {
            const ScriptCameraTransforms& transforms =
                impl->cameraOverridden ? impl->cameraOverride : impl->cameraTransforms;
            return scriptCameraTransformsToJs(impl->ctx(), transforms);
        };
        b.ctx[@"__sceneSetCameraTransforms"] = ^int(JSValue* transforms) {
            if (!transforms || [transforms isUndefined] || [transforms isNull]) return 0;
            ScriptCameraTransforms parsed = impl->cameraTransforms;
            const bool hasView = jsToScriptMat4(transforms[@"view"], parsed.view);
            const bool hasProjection = jsToScriptMat4(transforms[@"projection"], parsed.projection);
            const bool hasViewProjection =
                jsToScriptMat4(transforms[@"viewProjection"], parsed.viewProjection);
            if (!hasView && !hasProjection && !hasViewProjection) return 0;
            if (!hasViewProjection && (hasView || hasProjection)) {
                parsed.viewProjection = multiplyScriptMat4(parsed.projection, parsed.view);
            }
            impl->cameraOverride = parsed;
            impl->cameraOverridden = true;
            return 1;
        };
        // thisScene.getLayer(name): resolve a layer name -> runtime objId so getLayer(name).visible
        // routes through __hostSet 'visible' (same path as thisObject.visible) and the renderer's
        // per-objId readback (SceneRenderer.mm:4307) applies it. Enables cross-object visibility
        // toggles (e.g. a button hiding another layer). First exact-name match wins; -1 if none.
        b.ctx[@"__resolveLayerId"] = ^int(NSString* name) {
            if (!name) return -1;
            const std::string n = name.UTF8String ?: "";
            for (int id : impl->liveLayerIds()) {
                if (id >= 0 && id < (int)impl->objects.size() && impl->objects[id].name == n) return id;
            }
            return -1;
        };
        b.ctx[@"__layerCount"] = ^int() {
            return (int)impl->liveLayerIds().size();
        };
        b.ctx[@"__layerIds"] = ^NSArray*() {
            NSMutableArray* ids = [NSMutableArray arrayWithCapacity:impl->objects.size()];
            for (int id : impl->liveLayerIds()) {
                [ids addObject:@(id)];
            }
            return ids;
        };
        b.ctx[@"__createLayer"] = ^JSValue*(JSValue* spec) {
            JSContext* ctx = impl->ctx();
            const bool hasSpec = spec && ![spec isUndefined] && ![spec isNull] && [spec isObject];
            const std::string image = hasSpec ? jsToStdString(spec[@"image"]) : std::string();
            std::string name = hasSpec ? jsToStdString(spec[@"name"]) : std::string();
            if (name.empty()) name = image.empty() ? std::string("dynamic_layer") : basenameWithoutExtension(image);

            const int objId = impl->appendObjectProxy(name);
            ScriptObjectState& st = impl->objects[objId];
            st.name = name;
            if (hasSpec) {
                if (JSValue* v = spec[@"origin"]; v && ![v isUndefined]) {
                    st.origin = jsToVec(v);
                    markScriptObjectWrite(st, ScriptObjectState::kOrigin);
                }
                if (JSValue* v = spec[@"scale"]; v && ![v isUndefined]) {
                    st.scale = jsToVec(v);
                    markScriptObjectWrite(st, ScriptObjectState::kScale);
                }
                if (JSValue* v = spec[@"size"]; v && ![v isUndefined]) {
                    st.size = jsToVec(v);
                    markScriptObjectWrite(st, ScriptObjectState::kSize);
                }
                if (JSValue* v = spec[@"color"]; v && ![v isUndefined]) {
                    st.color = jsToVec(v);
                    markScriptObjectWrite(st, ScriptObjectState::kColor);
                }
                st.alpha = jsToDoubleDefault(spec[@"alpha"], st.alpha);
                st.visible = jsToBoolDefault(spec[@"visible"], st.visible);
                markScriptObjectWrite(st, ScriptObjectState::kAlpha | ScriptObjectState::kVisible);
            }
            impl->dynamicLayers.push_back(DynamicLayerMeta{objId, image, false, false, 0.0,
                                                           (uint64_t)impl->dynamicLayers.size()});
            if (envTruthy("SCENE_JS_DYNAMIC_LAYER_TRACE")) {
                std::fprintf(stderr, "[JsDynamicLayer] create obj=%d name='%s' image='%s'\n",
                             objId, st.name.c_str(), image.c_str());
            }
            return [ctx[@"__makeHost"] callWithArguments:@[@"thisLayer", @(objId)]];
        };
        b.ctx[@"__sortLayer"] = ^int(JSValue* target, JSValue* anchor, JSValue* mode) {
            return impl->sortDynamicLayer(target, anchor, mode);
        };
        b.ctx[@"__destroyLayer"] = ^int(JSValue* target) {
            int objId = -1;
            if (target && [target isNumber]) {
                objId = (int)[target toInt32];
            } else if (target && [target isString]) {
                const std::string name = [[target toString] UTF8String] ?: "";
                for (const DynamicLayerMeta& meta : impl->dynamicLayers) {
                    if (meta.destroyed || meta.objId < 0 || meta.objId >= (int)impl->objects.size()) continue;
                    if (impl->objects[meta.objId].name == name) {
                        objId = meta.objId;
                        break;
                    }
                }
            } else if (target && [target isObject]) {
                JSValue* idValue = target[@"__objId"];
                if (idValue && ![idValue isUndefined] && ![idValue isNull]) objId = (int)[idValue toInt32];
            }

            for (DynamicLayerMeta& meta : impl->dynamicLayers) {
                if (meta.objId != objId || meta.destroyed) continue;
                meta.destroyed = true;
                if (objId >= 0 && objId < (int)impl->objects.size()) {
                    ScriptObjectState& st = impl->objects[objId];
                    st.visible = false;
                    markScriptObjectWrite(st, ScriptObjectState::kVisible);
                }
                if (envTruthy("SCENE_JS_DYNAMIC_LAYER_TRACE")) {
                    std::fprintf(stderr, "[JsDynamicLayer] destroy obj=%d\n", objId);
                }
                return 1;
            }
            return 0;
        };
        b.ctx[@"__animLayerCount"] = ^int(JSValue* objId) {
            const int oid = objId ? (int)[objId toInt32] : -1;
            if (oid < 0 || oid >= (int)impl->objects.size()) return 0;
            return (int)impl->objects[oid].puppetLayers.size();
        };
        b.ctx[@"__animLayerIndex"] = ^int(JSValue* objId, JSValue* key) {
            const int oid = objId ? (int)[objId toInt32] : -1;
            if (oid < 0 || oid >= (int)impl->objects.size()) return -1;
            const auto& layers = impl->objects[oid].puppetLayers;
            if (layers.empty()) return -1;
            if (!key || [key isUndefined] || [key isNull]) return 0;
            if ([key isNumber]) {
                const int idx = (int)[key toInt32];
                return (idx >= 0 && idx < (int)layers.size()) ? idx : -1;
            }
            const std::string name = [[key toString] UTF8String] ?: "";
            for (size_t i = 0; i < layers.size(); ++i) {
                if (layers[i].name == name || std::to_string(layers[i].id) == name) return (int)i;
            }
            return -1;
        };
        b.ctx[@"__animLayerGet"] = ^JSValue*(JSValue* objId, JSValue* index, NSString* prop) {
            JSContext* ctx = impl->ctx();
            const int oid = objId ? (int)[objId toInt32] : -1;
            const int idx = index ? (int)[index toInt32] : -1;
            if (oid < 0 || oid >= (int)impl->objects.size()) return [JSValue valueWithUndefinedInContext:ctx];
            const auto& layers = impl->objects[oid].puppetLayers;
            if (idx < 0 || idx >= (int)layers.size()) return [JSValue valueWithUndefinedInContext:ctx];
            const auto& layer = layers[(size_t)idx];
            const std::string key = prop ? (prop.UTF8String ?: "") : "";
            if (key == "id") return [JSValue valueWithInt32:layer.id inContext:ctx];
            if (key == "name") return [JSValue valueWithObject:[NSString stringWithUTF8String:layer.name.c_str()] inContext:ctx];
            if (key == "frame") return [JSValue valueWithDouble:layer.frame inContext:ctx];
            if (key == "frameCount") return [JSValue valueWithDouble:layer.frameCount inContext:ctx];
            if (key == "fps") return [JSValue valueWithDouble:layer.fps inContext:ctx];
            if (key == "duration") return [JSValue valueWithDouble:layer.duration inContext:ctx];
            if (key == "rate") return [JSValue valueWithDouble:layer.rate inContext:ctx];
            if (key == "blend") return [JSValue valueWithDouble:layer.blend inContext:ctx];
            if (key == "visible") return [JSValue valueWithBool:layer.visible inContext:ctx];
            if (key == "playing") return [JSValue valueWithBool:layer.playing inContext:ctx];
            if (key == "ended") return [JSValue valueWithBool:layer.ended inContext:ctx];
            return [JSValue valueWithUndefinedInContext:ctx];
        };
        b.ctx[@"__animLayerSet"] = ^(JSValue* objId, JSValue* index, NSString* prop, JSValue* value) {
            const int oid = objId ? (int)[objId toInt32] : -1;
            const int idx = index ? (int)[index toInt32] : -1;
            if (oid < 0 || oid >= (int)impl->objects.size()) return;
            auto& layers = impl->objects[oid].puppetLayers;
            if (idx < 0 || idx >= (int)layers.size()) return;
            auto& layer = layers[(size_t)idx];
            const std::string key = prop ? (prop.UTF8String ?: "") : "";
            if (key == "command") {
                const std::string command = value ? ([[value toString] UTF8String] ?: "") : "";
                if (command == "play") {
                    if (layer.ended) {
                        layer.frame = 0.0;
                        layer.frameDirty = true;
                        layer.writeMask |= ScriptPuppetAnimationLayerState::kWriteFrame;
                    }
                    layer.playing = true;
                    layer.ended = false;
                    layer.writeMask |= ScriptPuppetAnimationLayerState::kWritePlayback;
                } else if (command == "pause") {
                    layer.playing = false;
                    layer.writeMask |= ScriptPuppetAnimationLayerState::kWritePlayback;
                } else if (command == "stop") {
                    layer.playing = false;
                    layer.ended = false;
                    layer.reversed = false;
                    layer.frame = 0.0;
                    layer.frameDirty = true;
                    layer.writeMask |=
                        ScriptPuppetAnimationLayerState::kWritePlayback |
                        ScriptPuppetAnimationLayerState::kWriteFrame;
                }
                layer.touched = true;
                return;
            }
            if (key == "frame") {
                layer.frame = value ? [value toDouble] : 0.0;
                layer.touched = true;
                layer.frameDirty = true;
                layer.writeMask |= ScriptPuppetAnimationLayerState::kWriteFrame;
                return;
            }
            if (key == "rate") { layer.rate = value ? [value toDouble] : 0.0; layer.touched = true; layer.writeMask |= ScriptPuppetAnimationLayerState::kWriteRate; return; }
            if (key == "blend") { layer.blend = value ? [value toDouble] : 0.0; layer.touched = true; layer.writeMask |= ScriptPuppetAnimationLayerState::kWriteBlend; return; }
            if (key == "visible") { layer.visible = value ? [value toBool] : false; layer.touched = true; layer.writeMask |= ScriptPuppetAnimationLayerState::kWriteVisible; return; }
            if (key == "playing") {
                layer.playing = value ? [value toBool] : false;
                layer.ended = !layer.playing;
                layer.touched = true;
                layer.writeMask |= ScriptPuppetAnimationLayerState::kWritePlayback;
                return;
            }
            if (key == "ended") { layer.ended = value ? [value toBool] : true; layer.touched = true; layer.writeMask |= ScriptPuppetAnimationLayerState::kWritePlayback; return; }
        };
        b.ctx[@"__currentScriptContext"] = ^NSDictionary*() {
            return @{
                @"obj": @(impl->curObj),
                @"prop": [NSString stringWithUTF8String:impl->curProp.c_str()],
                @"eff": @(impl->curEff),
            };
        };
        b.ctx[@"__runWithScriptContext"] = ^(JSValue* objId, NSString* prop, JSValue* eff, JSValue* cb) {
            if (!cb || ![cb isObject]) return;
            const int savedObj = impl->curObj;
            const std::string savedProp = impl->curProp;
            const int savedEff = impl->curEff;
            impl->curObj = objId ? (int)[objId toInt32] : -1;
            impl->curProp = prop ? (prop.UTF8String ?: "") : "";
            impl->curEff = eff ? (int)[eff toInt32] : -1;
            [cb callWithArguments:@[]];
            impl->curObj = savedObj;
            impl->curProp = savedProp;
            impl->curEff = savedEff;
        };
        b.ctx[@"__reportTimerError"] = ^(NSString* message) {
            if (!std::getenv("SCENE_JS_TIMER_DEBUG")) return;
            fprintf(stderr, "[JsTimer] %s\n", message ? message.UTF8String : "unknown error");
        };
        // A self-driving getAnimation timeline fires named events back into the owning
        // object's animationEvent(event) export (the author routes these to its scheduler).
        b.ctx[@"__fireAnimationEvent"] = ^(JSValue* objId, NSString* name) {
            const int oid = (int)[objId toInt32];
            if (oid < 0 || oid >= (int)impl->objects.size()) return;
            if (std::getenv("SCENE_JS_ANIM_DEBUG"))
                fprintf(stderr, "[animEvent] obj=%d '%s' -> '%s'\n", oid,
                        impl->objects[oid].name.c_str(), name ? [name UTF8String] : "");
            JSValue* begin = impl->ctx()[@"__beginAnimationEvent"];
            if (begin && [begin isObject]) [begin callWithArguments:@[name ?: @""]];
            JSValue* ev = [JSValue valueWithObject:@{@"name": name ?: @"", @"data": name ?: @""}
                                         inContext:impl->ctx()];
            for (NSUInteger i = 0; i < impl->bridge.lifecycles.count; i++) {
                if (impl->scripts[i].objId != oid) continue;
                JSValue* fn = impl->bridge.lifecycles[i][@"animationEvent"];
                if (!fn || [fn isNull] || [fn isUndefined]) continue;
                const ScriptMeta& meta = impl->scripts[i];
                impl->curObj = meta.objId; impl->curProp = meta.boundProp; impl->curEff = meta.eff;
                [impl->bridge.exceptions removeAllObjects];
                JSValue* ret = [fn callWithArguments:@[ev]];
                if (!impl->tookException("animationEvent", impl->objects[oid].name) &&
                    ret && ![ret isUndefined]) {
                    impl->storeReturn(meta, jsToScriptValue(ret));
                }
            }
            JSValue* end = impl->ctx()[@"__endAnimationEvent"];
            if (end && [end isObject]) [end callWithArguments:@[name ?: @""]];
        };
        // getAnimation() keyframe-value bridge: JS reads the C++ track length so the timeline
        // has a real frameCount (else CAniClass thinks it instantly ended); JS pushes the
        // timeline frame/playing/touched back so the renderer can sample the keyframe track.
        // Key of the currently-running script's animation (effectInstanceId:boundProp), so a
        // getAnimation() created in init/update is bound to the right per-pass timeline.
        b.ctx[@"__curAnimKey"] = ^NSString*() {
            const std::string k = impl->coverReveal ? scriptAnimKey(impl->curEff, impl->curProp) : impl->curProp;
            return [NSString stringWithUTF8String:k.c_str()];
        };
        b.ctx[@"__animFrameCount"] = ^double(JSValue* objId, JSValue* key) {
            const int oid = (int)[objId toInt32];
            const std::string k = (key && ![key isUndefined] && ![key isNull])
                ? std::string([[key toString] UTF8String] ?: "") : std::string();
            if (!k.empty()) {
                auto it = impl->animFrameCount.find({oid, k});
                if (it != impl->animFrameCount.end()) return it->second;
            }
            // fallback: any animation registered on this object (keeps a lone timeline working)
            for (const auto& kv : impl->animFrameCount)
                if (kv.first.first == oid) return kv.second;
            return 0.0;
        };
        b.ctx[@"__pushAnimState"] = ^(JSValue* objId, JSValue* key, JSValue* frame, JSValue* frameCount, JSValue* playing, JSValue* touched, JSValue* ended) {
            const int oid = (int)[objId toInt32];
            const std::string k = (key && ![key isUndefined] && ![key isNull])
                ? std::string([[key toString] UTF8String] ?: "") : std::string();
            ScriptAnimSlot& slot = impl->animSlots[{oid, k}];
            slot.frame = [frame toDouble];
            slot.frameCount = [frameCount toDouble];
            slot.playing = [playing toBool];
            slot.ended = [ended toBool];
            const bool tb = [touched toBool];
            if (tb) slot.touched = true;
            if (std::getenv("SCENE_JS_ANIM_DEBUG") && (tb || slot.playing) && oid >= 0 && oid < (int)impl->objects.size()) {
                static std::set<std::string> seen;
                std::string sig = std::to_string(oid) + "|" + k;
                if (seen.insert(sig).second)
                    fprintf(stderr, "[pushAnim] obj=%d '%s' key='%s' (touched/playing)\n",
                            oid, impl->objects[oid].name.c_str(), k.c_str());
            }
            // legacy per-object aggregate (debug/dump only; last-writer + sticky-touched)
            if (oid >= 0 && oid < (int)impl->objects.size()) {
                ScriptObjectState& s = impl->objects[oid];
                s.animFrame = slot.frame;
                s.animFrameCount = slot.frameCount;
                s.animPlaying = slot.playing;
                if (slot.touched) s.animTouched = true;
            }
        };
        b.ctx[@"__textureAnimationInfo"] = ^double(JSValue* objId, NSString* property) {
            const int oid = objId ? (int)[objId toInt32] : -1;
            const auto it = impl->textureAnimationInfo.find(oid);
            if (it == impl->textureAnimationInfo.end()) return 0.0;
            const std::string prop = property ? (property.UTF8String ?: "") : "";
            return prop == "duration" ? it->second.second : it->second.first;
        };

        // ---- JS prelude: Vec types, console, localStorage, shared, createScriptProperties,
        //      engine, animation stub, host-proxy + module-wrapper helpers ----
        NSString* prelude =
            @"        globalThis.__hits={}; globalThis.__rechit=function(p){__hits[p]=(__hits[p]||0)+1;};"
            @"        function __vecNumString(v){v=Number(v);if(!isFinite(v)||Object.is(v,-0))v=0;return ''+v;}"
            @"        function __vecString(v,keys){var r=[];for(var i=0;i<keys.length;i++)r.push(__vecNumString(v[keys[i]]));return r.join(' ');}"
            @"        class Vec2{constructor(x,y){if(y===undefined&&x&&typeof x==='object'){if(Array.isArray(x)){y=x.length>1?x[1]:x[0];x=x[0];}else if('x'in x){y=('y'in x)?x.y:x.x;x=x.x;}}if(y===undefined)y=x;this.x=(x===undefined?0:x);this.y=(y===undefined?0:y);} add(o){return (typeof o==='number')?new Vec2(this.x+o,this.y+o):new Vec2(this.x+o.x,this.y+o.y);} subtract(o){return (typeof o==='number')?new Vec2(this.x-o,this.y-o):new Vec2(this.x-o.x,this.y-o.y);} multiply(o){return (typeof o==='number')?new Vec2(this.x*o,this.y*o):new Vec2(this.x*o.x,this.y*o.y);} divide(o){return (typeof o==='number')?new Vec2(this.x/o,this.y/o):new Vec2(this.x/o.x,this.y/o.y);} length(){return Math.sqrt(this.x*this.x+this.y*this.y);} normalize(){var l=this.length();return l>0?this.divide(l):new Vec2(0,0);} copy(){return new Vec2(this.x,this.y);} toString(){return __vecString(this,['x','y']);} valueOf(){return this.toString();} [Symbol.toPrimitive](){return this.toString();}}"
            @"        class Vec3{constructor(x,y,z){if(y===undefined&&z===undefined&&x&&typeof x==='object'){if(Array.isArray(x)){y=x.length>1?x[1]:x[0];z=x.length>2?x[2]:x[0];x=x[0];}else if('x'in x){y=('y'in x)?x.y:x.x;z=('z'in x)?x.z:x.x;x=x.x;}}if(y===undefined)y=x;if(z===undefined)z=x;this.x=(x===undefined?0:x);this.y=(y===undefined?0:y);this.z=(z===undefined?0:z);} add(o){return (typeof o==='number')?new Vec3(this.x+o,this.y+o,this.z+o):new Vec3(this.x+o.x,this.y+o.y,this.z+o.z);} subtract(o){return (typeof o==='number')?new Vec3(this.x-o,this.y-o,this.z-o):new Vec3(this.x-o.x,this.y-o.y,this.z-o.z);} multiply(o){return (typeof o==='number')?new Vec3(this.x*o,this.y*o,this.z*o):new Vec3(this.x*o.x,this.y*o.y,this.z*o.z);} divide(o){return (typeof o==='number')?new Vec3(this.x/o,this.y/o,this.z/o):new Vec3(this.x/o.x,this.y/o.y,this.z/o.z);} length(){return Math.sqrt(this.x*this.x+this.y*this.y+this.z*this.z);} normalize(){var l=this.length();return l>0?this.divide(l):new Vec3(0,0,0);} copy(){return new Vec3(this.x,this.y,this.z);} toString(){return __vecString(this,['x','y','z']);} valueOf(){return this.toString();} [Symbol.toPrimitive](){return this.toString();}}"
            @"        class Vec4{constructor(x,y,z,w){if(y===undefined&&z===undefined&&w===undefined&&x&&typeof x==='object'){if(Array.isArray(x)){y=x.length>1?x[1]:x[0];z=x.length>2?x[2]:x[0];w=x.length>3?x[3]:x[0];x=x[0];}else if('x'in x){y=('y'in x)?x.y:x.x;z=('z'in x)?x.z:x.x;w=('w'in x)?x.w:x.x;x=x.x;}}this.x=x||0;this.y=y||0;this.z=z||0;this.w=w||0;} toString(){return __vecString(this,['x','y','z','w']);} valueOf(){return this.toString();} [Symbol.toPrimitive](){return this.toString();}}"
            @"        globalThis.Vec2=Vec2; globalThis.Vec3=Vec3; globalThis.Vec4=Vec4;"
            @"        globalThis.WEColor={rgb2hsv:function(c){var r=c.x,g=c.y,b=c.z;var mx=Math.max(r,g,b),mn=Math.min(r,g,b),d=mx-mn,h=0,s=mx===0?0:d/mx;if(d!==0){if(mx===r)h=((g-b)/d)%6;else if(mx===g)h=(b-r)/d+2;else h=(r-g)/d+4;h/=6;if(h<0)h+=1;}return new Vec3(h,s,mx);},hsv2rgb:function(c){var h=((c.x%1)+1)%1,s=c.y,v=c.z;var i=Math.floor(h*6),f=h*6-i,p=v*(1-s),q=v*(1-f*s),t=v*(1-(1-f)*s);switch(i%6){case 0:return new Vec3(v,t,p);case 1:return new Vec3(q,v,p);case 2:return new Vec3(p,v,t);case 3:return new Vec3(p,q,v);case 4:return new Vec3(t,p,v);default:return new Vec3(v,p,q);}}};"
            @"        globalThis.WEMath={mix:function(a,b,t){return a+(b-a)*t;},lerp:function(a,b,t){return a+(b-a)*t;},clamp:function(v,lo,hi){return Math.min(hi,Math.max(lo,v));},saturate:function(v){return Math.min(1,Math.max(0,v));},smoothStep:function(e0,e1,x){var d=(e1-e0);var t=d===0?0:Math.min(1,Math.max(0,(x-e0)/d));return t*t*(3-2*t);},deg2rad:function(d){return d*Math.PI/180;},rad2deg:function(r){return r*180/Math.PI;}};"
            @"        globalThis.WEVector={angleVector2:function(a){return new Vec2(Math.cos(a),Math.sin(a));},vectorAngle2:function(v){return Math.atan2(v.y,v.x);}};"
            @"        globalThis.console={log:function(){},warn:function(){},error:function(){},info:function(){}};"
            @"        globalThis.localStorage={__s:{},LOCATION_SCREEN:0,LOCATION_MACHINE:1,LOCATION_GLOBAL:2,"
            @"          getItem:function(k){return this.__s[k]!==undefined?this.__s[k]:null;},setItem:function(k,v){this.__s[k]=String(v);},"
            @"          get:function(k){return this.__s[k]!==undefined?this.__s[k]:null;},set:function(k,v){this.__s[k]=String(v);},"
            @"          removeItem:function(k){delete this.__s[k];},remove:function(k){delete this.__s[k];},clear:function(){this.__s={};}};"
            @"        /* timer/scheduler: setTimeout/setInterval pumped each frame by scene time so the"
            @"           wallpaper's event scheduler (basescript) + time-stage/clock controllers tick. */"
            @"        globalThis.__timers=[]; globalThis.__timerId=1; globalThis.__now=0;"
            @"        /* WE returns a CALLABLE cancel handle from engine.setTimeout/setInterval — the official"
            @"           media-cover template does `lastHideEvent = engine.setTimeout(...)` then `lastHideEvent()`"
            @"           to cancel the pending hide on the next track change; returning a bare id makes that call"
            @"           throw and the cover never re-shows. The handle carries __timerId so clearTimeout(handle)"
            @"           and legacy clearTimeout(id) both work. */"
            @"        globalThis.__setTimer=function(cb,ms,repeat){var id=__timerId++; if(typeof cb==='function'){var ctx=(typeof __currentScriptContext==='function')?__currentScriptContext():{obj:-1,prop:'',eff:-1};__timers.push({id:id,cb:cb,ctx:ctx,due:__now+(ms||0),interval:repeat?Math.max(1,ms||0):0});} var h=function(){__clearTimer(id);}; h.__timerId=id; return h;};"
            @"        globalThis.__clearTimer=function(h){var id=(h&&typeof h==='function'&&h.__timerId!==undefined)?h.__timerId:h;__timers=__timers.filter(function(t){return t.id!==id;});};"
            @"        globalThis.__pumpTimers=function(nowMs){__now=nowMs; var guard=0;"
            @"          while(guard++<2000){ var next=null; for(var i=0;i<__timers.length;i++){ if(__timers[i].due<=__now && (!next||__timers[i].due<next.due)) next=__timers[i]; }"
            @"            if(!next)break; try{if(typeof __runWithScriptContext==='function')__runWithScriptContext(next.ctx&&next.ctx.obj,next.ctx&&next.ctx.prop,next.ctx&&next.ctx.eff,next.cb);else next.cb();}catch(e){if(typeof __reportTimerError==='function')__reportTimerError(e&&e.stack?e.stack:String(e));} if(next.interval>0){next.due+=next.interval;}else{__clearTimer(next.id);} }};"
            @"        /* Injectable fake clock (SCENE_FAKE_CLOCK[_EPOCH], host sets __fakeClockBaseMs): when >0,"
            @"           override Date so the clock text is DETERMINISTIC = base + scene time (__now ticks under"
            @"           STEP_DT). Default (base 0) leaves the real Date untouched → byte-identical. */"
            @"        globalThis.__fakeClockBaseMs=(typeof globalThis.__fakeClockBaseMs==='number')?globalThis.__fakeClockBaseMs:0;"
            @"        if(globalThis.__fakeClockBaseMs>0){ var __RealDate=globalThis.Date;"
            @"          var __fakeNow=function(){return globalThis.__fakeClockBaseMs+(globalThis.__now||0);};"
            @"          var FakeDate=function(){ if(arguments.length===0){return new __RealDate(__fakeNow());}"
            @"            return new (Function.prototype.bind.apply(__RealDate,[null].concat([].slice.call(arguments))))(); };"
            @"          FakeDate.now=function(){return __fakeNow();}; FakeDate.parse=__RealDate.parse; FakeDate.UTC=__RealDate.UTC;"
            @"          FakeDate.prototype=__RealDate.prototype; globalThis.Date=FakeDate; }"
            @"        globalThis.__realUserProps={};"
            @"        globalThis.__currentScriptProperties={};"
            @"        globalThis.__sharedBacking={};"
            @"        globalThis.shared=globalThis.__sharedBacking;"
            @"        globalThis.thisScene=new Proxy({"
            @"          getLayer:function(n){var id=(typeof n==='number')?n:__resolveLayerId(String(n));if(id<0)return __makeHost('thisLayer',-1);return __makeHost('thisLayer',id);},"
            @"          getLayerCount:function(){return __layerCount();},"
            @"          createLayer:function(spec){return __createLayer(spec||{});},"
            @"          destroyLayer:function(layer){return __destroyLayer(layer);},"
            @"          sortLayer:function(layer,anchor,mode){return __sortLayer(layer,anchor,mode);}"
            @"        },{get:function(t,k){ if(typeof k==='symbol')return t[k]; if(k in t)return t[k]; __rechit('thisScene.'+String(k)); return function(){return 0;}; }, set:function(t,k,v){t[k]=v;return true;}});"
            @"        globalThis.__coerceScriptPropValue=function(name,v,kind){"
            @"          if(v&&typeof v==='object'&&!Array.isArray(v)){"
            @"            /* Condition-bound form: {user:{condition:'X',name:'prop'},value:dflt} -> value is */"
            @"            /* (userProps[prop]==X). xy's pausedIsOk binds m_col_condition ('0'=closed-only, */"
            @"            /* '1'=closed-or-paused) this way; falling back to the authored default made the */"
            @"            /* script never collapse on pause and desynced its open/close state machine. */"
            @"            if(v.user!==undefined&&v.user!==null&&typeof v.user==='object'&&v.user.name!==undefined){"
            @"              var up=globalThis.__realUserProps;"
            @"              if(up&&Object.prototype.hasOwnProperty.call(up,String(v.user.name))){"
            @"                var uv=up[String(v.user.name)];"
            @"                v=(v.user.condition!==undefined)?(String(uv)===String(v.user.condition)):uv;"
            @"              } else if(v.value!==undefined)v=v.value;"
            @"            }"
            @"            else if(v.user!==undefined&&globalThis.__realUserProps&&Object.prototype.hasOwnProperty.call(globalThis.__realUserProps,String(v.user)))v=globalThis.__realUserProps[String(v.user)];"
            @"            else if(v.value!==undefined)v=v.value;"
            @"          }"
            @"          var wantsColor=String(kind||'').toLowerCase()==='color'||String(name||'').toLowerCase().indexOf('color')>=0;"
            @"          if(wantsColor){"
            @"            if(v instanceof Vec3)return v;"
            @"            if(Array.isArray(v)&&v.length>=3)return new Vec3(Number(v[0])||0,Number(v[1])||0,Number(v[2])||0);"
            @"            if(v&&typeof v==='object'&&'x'in v&&'y'in v&&'z'in v)return new Vec3(Number(v.x)||0,Number(v.y)||0,Number(v.z)||0);"
            @"            if(typeof v==='string'){var p=v.trim().split(/[\\s,]+/);if(p.length>=3)return new Vec3(Number(p[0])||0,Number(p[1])||0,Number(p[2])||0);}"
            @"          }"
            @"          return v;"
            @"        };"
            @"        globalThis.createScriptProperties=function(){var vals={};"
            @"          var add=function(kind){return function(spec){ if(spec&&spec.name!==undefined){var __dv=(spec.value!==undefined)?spec.value:((spec.options&&spec.options.length&&spec.options[0]&&spec.options[0].value!==undefined)?spec.options[0].value:0); var __locals=globalThis.__currentScriptProperties||{}; if(Object.prototype.hasOwnProperty.call(__locals,String(spec.name)))__dv=__locals[String(spec.name)]; vals[spec.name]=__coerceScriptPropValue(spec.name,__dv,kind);} return props;};};"
            @"          var props=new Proxy(vals,{get:function(t,k){ if(typeof k==='symbol')return t[k];"
            @"            if(k==='addSlider')return add('slider'); if(k==='addText'||k==='addTextInput')return add('text'); if(k==='addCheckbox')return add('checkbox'); if(k==='addColor')return add('color'); if(k==='addCombo')return add('combo');"
            @"            if(k==='finish'||k==='apply'||k==='done'||k==='register'||k==='build'||k==='create')return function(){return props;};"
            @"            /* Missing scriptProperties members follow ordinary JavaScript semantics. */"
            @"            /* Returning numeric zero here turns author typos into valid transform writes */"
            @"            /* and can collapse an entire hierarchy (Arona's posX vs ScaleX typo). */"
            @"            if(k in t)return t[k]; return undefined; }, set:function(t,k,v){t[k]=v;return true;}});"
            @"          return props;};"
            @"        globalThis.__currentAnimEvent=null; globalThis.__animEventReported=false;"
            @"        globalThis.__beginAnimationEvent=function(name){globalThis.__currentAnimEvent=String(name||'');globalThis.__animEventReported=false;};"
            @"        globalThis.__patchAnimationScheduler=function(){try{var s=globalThis.shared&&globalThis.shared.aniScheduler;if(!s||s.__codexAnimPatch)return;"
            @"          var rn=s.reportAniEventName, re=s.reportAniEvent;"
            @"          if(typeof rn==='function')s.reportAniEventName=function(name){if(String(name||'')===String(globalThis.__currentAnimEvent||''))globalThis.__animEventReported=true;return rn.apply(this,arguments);};"
            @"          if(typeof re==='function')s.reportAniEvent=function(ev){if(ev&&String(ev.name||'')===String(globalThis.__currentAnimEvent||''))globalThis.__animEventReported=true;return re.apply(this,arguments);};"
            @"          s.__codexAnimPatch=true;}catch(e){}};"
            @"        globalThis.__endAnimationEvent=function(name){try{var n=String(name||'');var s=globalThis.shared&&globalThis.shared.aniScheduler;"
            @"          if(s&&typeof s.reportAniEventName==='function'&&!globalThis.__animEventReported)s.reportAniEventName(n);}catch(e){}globalThis.__currentAnimEvent=null;};"
            @"        globalThis.__animations=[];"
            @"        globalThis.__animKeyFromArg=function(arg){"
            @"          if(arg===undefined||arg===null||typeof arg==='number')return __curAnimKey();"
            @"          return 'named:'+String(arg);};"
            @"        globalThis.__makeAnimation=function(objId,key){"
            @"          var st={frame:0,rate:1,frameCount:(Math.round(__animFrameCount(objId,key))||0),playing:false,dir:1,ended:true,loop:false,touched:false,justStarted:false,events:[],objId:objId,key:key};"
            @"          var ani={ thisObject:__makeHost('thisObject',objId), thisLayer:__makeHost('thisLayer',objId), __st:st,"
            @"            deltaFunc:function(a,b){ if(a&&typeof a==='object'&&'x'in a){return new Vec3((b.x||0)-(a.x||0),(b.y||0)-(a.y||0),(b.z||0)-(a.z||0));} return (b||0)-(a||0); },"
            @"            easingFunc:function(t){ return t; },"
            @"            play:function(){var was=st.playing;if(st.ended&&st.frameCount>0&&st.frame>=st.frameCount-1.0001)st.frame=0;st.playing=true;st.ended=false;st.touched=true;if(!was)st.justStarted=true;return this;},"
            @"            pause:function(){st.playing=false;return this;},"
            @"            stop:function(){st.playing=false;st.frame=0;st.ended=true;st.justStarted=false;return this;},"
            @"            forward:function(replayable){var was=st.playing;st.dir=1;if(!was&&st.frameCount>0&&st.frame>=st.frameCount-0.0001)st.frame=0;st.playing=true;st.ended=false;st.replayable=!!replayable;st.loop=false;st.touched=true;if(!was)st.justStarted=true;return this;},"
            @"            backward:function(replayable){var was=st.playing;st.dir=-1;if(!was&&st.frame<=0.0001&&st.frameCount>0)st.frame=st.frameCount;st.playing=true;st.ended=false;st.replayable=!!replayable;st.loop=false;st.touched=true;if(!was)st.justStarted=true;return this;},"
            @"            setFrame:function(f){st.frame=f||0;return this;},"
            @"            getFrame:function(){return st.frame;},"
            @"            getFrameCount:function(){return st.frameCount;},"
            @"            setRate:function(r){st.rate=r||0;return this;},"
            @"            getRate:function(){return st.rate;},"
            @"            transition:function(){return this;},"
            @"            registerEvent:function(frame,name){st.events.push({frame:frame,name:name});return this;},"
            @"            get ended(){return st.ended;}, set ended(v){st.ended=!!v;},"
            @"            get rate(){return st.rate;}, set rate(v){st.rate=v;},"
            @"            get frame(){return st.frame;}, set frame(v){st.frame=v;},"
            @"            get frameCount(){return st.frameCount;}, set frameCount(v){st.frameCount=v;},"
            @"            get playing(){return st.playing;}, get name(){return ''+objId;} };"
            @"          __animations.push(ani); return ani;};"
            @"        globalThis.__textureAnimations={};"
            @"        globalThis.__refreshTextureAnimation=function(ani){"
            @"          if(!ani||!ani.__st)return ani; var st=ani.__st;"
            @"          var fc=Math.max(0,Math.round(__textureAnimationInfo(st.objId,'frameCount')||0));"
            @"          var duration=Math.max(0,Number(__textureAnimationInfo(st.objId,'duration')||0));"
            @"          if(fc>0){st.frameCount=fc;ani.duration=duration;st.rate=(duration>0)?fc/(duration*60.0):1;}"
            @"          return ani;};"
            @"        globalThis.__makeTextureAnimation=function(objId){"
            @"          var key=String(objId); var ani=__textureAnimations[key];"
            @"          if(!ani){ani=__makeAnimation(objId,'__texture');ani.__st.texture=true;ani.duration=0;"
            @"            ani.__st.playing=true;ani.__st.ended=false;ani.__st.touched=true;__textureAnimations[key]=ani;}"
            @"          return __refreshTextureAnimation(ani);};"
            @"        /* Advance self-driving getAnimation timelines once per frame and fire named events. */"
            @"        globalThis.__tickAnimations=function(dtSec){"
            @"          for(var i=0;i<__animations.length;i++){ var st=__animations[i].__st;"
            @"            if(st.texture)__refreshTextureAnimation(__animations[i]);"
            @"            if(st.playing&&st.frameCount>0){"
            @"              if(st.justStarted){ st.justStarted=false;"
            @"                for(var se=0;se<st.events.length;se++){ var sev=st.events[se];"
            @"                  if(Math.abs((sev.frame||0)-st.frame)<0.0001) __fireAnimationEvent(st.objId, sev.name); } }"
            @"              var prev=st.frame; st.frame+=st.dir*st.rate*60.0*dtSec;"
            @"              for(var e=0;e<st.events.length;e++){ var ev=st.events[e];"
            @"                if((prev<ev.frame&&st.frame>=ev.frame)||(prev>ev.frame&&st.frame<=ev.frame)) __fireAnimationEvent(st.objId, ev.name); }"
            @"              var endFrame=st.texture?Math.max(0,st.frameCount-1):st.frameCount;"
            @"              if(st.frame>=endFrame){ if(st.loop){st.frame=st.frame-st.frameCount;} else {st.frame=endFrame;st.playing=false;st.ended=true;} }"
            @"              else if(st.frame<=0){ if(st.loop){st.frame=st.frame+st.frameCount;} else {st.frame=0;st.playing=false;st.ended=true;} } }"
            @"            __pushAnimState(st.objId, st.key, st.frame, st.frameCount, st.playing?1:0, st.touched?1:0, st.ended?1:0); } };"
            @"        /* Chained-animation event bridge. The wallpaper's CAniTaskList sequences animations by"
            @"           NAMED events fired when a getAnimation timeline crosses an event keyframe — in real WE"
            @"           the ENGINE fires these (the author never calls ani.registerEvent). Without them only the"
            @"           animations directly bound to the initial trigger ('mStart') run; everything CHAINED behind"
            @"           an end event (e.g. the media cover's scale, gated behind 'mBgRoundedAniS') never starts."
            @"           __wrapCAniClass wraps the author's CAniClass so each instance copies its {frame:event}"
            @"           map onto our getAnimation stub via registerEvent — then __tickAnimations fires the events"
            @"           as the timeline plays, advancing the chain. Gated by __fireAnimEvents (off => byte-identical).*/"
            @"        globalThis.__fireAnimEvents=(typeof globalThis.__fireAnimEvents!=='undefined')?globalThis.__fireAnimEvents:false;"
            @"        globalThis.__wrapCAniClass=function(Orig){"
            @"          if(typeof Orig!=='function'||!globalThis.__fireAnimEvents) return Orig;"
            @"          return new Proxy(Orig,{construct:function(target,args){"
            @"            var inst=Reflect.construct(target,args);"
            @"            try{ var ani=args[0], events=args[1];"
            @"              if(ani&&typeof ani.registerEvent==='function'&&events&&typeof events==='object'){"
            @"                for(var f in events){ var v=events[f]; var arr=Array.isArray(v)?v:[v];"
            @"                  for(var i=0;i<arr.length;i++){ if(typeof arr[i]==='string') ani.registerEvent(Number(f),arr[i]); } } }"
            @"              if(ani&&ani.__st){ ani.__st.touched=false; ani.__st.playing=false; ani.__st.ended=true; ani.__st.justStarted=false; }"
            @"            }catch(e){}"
            @"            return inst; }}); };"
            @"        /* Audio reactivity: engine.registerAudioBuffers(res) returns a PERMANENT object whose"
            @"           .average/.left/.right arrays the host refills each frame from the C++ FFT spectrum"
            @"           (scene.audio.spectrum16/32). The wallpaper's audio-viz + cover border read .average[band]. */"
            @"        globalThis.__audioBuffers=[]; globalThis.__audioSpec16=null; globalThis.__audioSpec32=null;"
            @"        globalThis.__makeAudioBuffer=function(res){ var n=(res===32)?32:16;"
            @"          var o={resolution:n, average:new Array(n).fill(0), left:new Array(n).fill(0), right:new Array(n).fill(0)};"
            @"          __audioBuffers.push(o); if(typeof globalThis.__audioBufferRegistered==='function') __audioBufferRegistered();"
            @"          return o; };"
            @"        globalThis.__pumpAudio=function(){ for(var i=0;i<__audioBuffers.length;i++){ var b=__audioBuffers[i];"
            @"          var src=(b.resolution>=32)?globalThis.__audioSpec32:globalThis.__audioSpec16; if(!src)continue;"
            @"          var n=Math.min(b.average.length, src.length);"
            @"          for(var k=0;k<n;k++){ var v=src[k]||0; b.average[k]=v; b.left[k]=v; b.right[k]=v; } } };"
            @"        /* canvasSize = the scene's authored ortho projection (scripts compute layer origins as"
            @"           slider * canvasSize, e.g. 486's 头位置/左眼白2 hand anchor and 闹钟 clock layout);"
            @"           screenResolution mirrors it until a real output-pixel feed exists. Values are injected"
            @"           by the host (__canvasW/H) right after the runtime is built. */"
            @"        globalThis.__timeOfDay=function(){var d=new Date();return (d.getHours()*3600+d.getMinutes()*60+d.getSeconds()+d.getMilliseconds()/1000)/86400;};"
            @"        globalThis.engine=new Proxy({frametime:0.016,isRunningInEditor:function(){return false;},"
            @"          get runtime(){return (globalThis.__now||0)/1000.0;},"
            @"          get canvasSize(){return new Vec2(globalThis.__canvasW||0,globalThis.__canvasH||0);},"
            @"          get screenResolution(){return new Vec2(globalThis.__screenW||globalThis.__canvasW||0,globalThis.__screenH||globalThis.__canvasH||0);},"
            @"          get timeOfDay(){return globalThis.__timeOfDay();},"
            @"          isScreensaver:function(){return false;},isWallpaper:function(){return true;},"
            @"          isPortrait:function(){return (globalThis.__canvasH||0)>(globalThis.__canvasW||0);},"
            @"          isLandscape:function(){return (globalThis.__canvasW||0)>=(globalThis.__canvasH||0);},"
            @"          isDesktopDevice:function(){return true;},isMobileDevice:function(){return false;},"
            @"          registerAsset:function(file){return String(file||'');},"
            @"          setTimeout:function(cb,ms){return __setTimer(cb,ms,false);},setInterval:function(cb,ms){return __setTimer(cb,ms,true);},"
            @"          clearTimeout:function(id){__clearTimer(id);},clearInterval:function(id){__clearTimer(id);},"
            @"          registerAudioBuffers:function(res){return __makeAudioBuffer(res);},AUDIO_RESOLUTION_16:16,AUDIO_RESOLUTION_32:32},"
            @"          {get:function(t,k){ if(typeof k==='symbol')return t[k]; if(k==='userProperties')return globalThis.__realUserProps; if(k in t)return t[k]; __rechit('MISSING engine.'+String(k)); return function(){return 0;}; }});"
            @"        globalThis.input=new Proxy({}, {get:function(t,k){"
            @"          if(typeof k==='symbol')return undefined;"
            @"          if(k==='cursorWorldPosition')return new Vec3(globalThis.__cursorWorldX||0,globalThis.__cursorWorldY||0,globalThis.__cursorWorldZ||0);"
            @"          if(k==='cursorPosition')return new Vec2(globalThis.__cursorNormX===undefined?0.5:globalThis.__cursorNormX,globalThis.__cursorNormY===undefined?0.5:globalThis.__cursorNormY);"
            @"          if(k==='cursorLeftDown'||k==='cursorPrimaryDown')return !!globalThis.__pointerButtonDown;"
            @"          if(k==='cursorRightDown'||k==='cursorMiddleDown')return false;"
            @"          __rechit('MISSING input.'+String(k)); return 0; }});"
            @"        /* WE engine builtin event classes (the engine fires these; we provide the shapes). */"
            @"        globalThis.MediaPlaybackEvent=function(){}; globalThis.MediaPlaybackEvent.PLAYBACK_STOPPED=0; globalThis.MediaPlaybackEvent.PLAYBACK_PLAYING=1; globalThis.MediaPlaybackEvent.PLAYBACK_PAUSED=2; globalThis.MediaPlaybackEvent.PLAYBACK_UNKNOWN=-1;"
            @"        globalThis.MediaThumbnailEvent=function(){}; globalThis.MediaPropertiesEvent=function(){}; globalThis.CursorEvent=function(){}; globalThis.AnimationEvent=function(){};"
            @"        /* Minimal 'video texture' stub for layers driven by WE's 'Video texture controls'"
            @"           script. Without it getVideoTexture() returns undefined and the script throws in"
            @"           init() AFTER its leading 'thisLayer.visible=false', leaving the layer stuck hidden."
            @"           This stub reports a video steadily playing at mid-duration so update() runs to the"
            @"           end and keeps the layer visible (matching the JS-off authored state). Real video"
            @"           playback lives in the engine's video subsystem, not here. */"
            @"        globalThis.__makeVideoTexture=function(objId){ return { duration:10, rate:1, volume:1, width:0, height:0, fps:30, frameCount:0,"
            @"          play:function(){return this;}, pause:function(){return this;}, stop:function(){return this;},"
            @"          setCurrentTime:function(t){return this;}, getCurrentTime:function(){return this.duration*0.5;},"
            @"          setRate:function(r){this.rate=r;return this;}, setVolume:function(v){this.volume=v;return this;},"
            @"          getCurrentFrame:function(){return 0;}, getFrameCount:function(){return this.frameCount;},"
            @"          isPlaying:function(){return true;}, isPaused:function(){return false;}, isStopped:function(){return false;} }; };"
            @"        globalThis.__makeAnimationLayer=function(objId,arg){"
            @"          var idx=__animLayerIndex(objId,arg);"
            @"          var a=function(){};"
            @"          return new Proxy(a,{get:function(t,k){"
            @"            if(typeof k==='symbol')return undefined;"
            @"            if(k==='toString')return function(){return 'AnimationLayer';};"
            @"            if(k==='valueOf')return function(){return 0;};"
            @"            if(k==='constructor')return Object;"
            @"            if(k==='play')return function(){__animLayerSet(objId,idx,'command','play');return this;};"
            @"            if(k==='pause')return function(){__animLayerSet(objId,idx,'command','pause');return this;};"
            @"            if(k==='stop')return function(){__animLayerSet(objId,idx,'command','stop');return this;};"
            @"            if(k==='setFrame')return function(f){__animLayerSet(objId,idx,'frame',f||0);return this;};"
            @"            if(k==='getFrame')return function(){return __animLayerGet(objId,idx,'frame')||0;};"
            @"            if(k==='getFrameCount')return function(){return __animLayerGet(objId,idx,'frameCount')||0;};"
            @"            if(k==='isPlaying')return function(){return !!__animLayerGet(objId,idx,'playing');};"
            @"            if(k==='setRate')return function(r){__animLayerSet(objId,idx,'rate',r||0);return this;};"
            @"            if(k==='getRate')return function(){return __animLayerGet(objId,idx,'rate')||0;};"
            @"            if(k==='transition')return function(){return this;};"
            @"            if(k==='id'||k==='name'||k==='frame'||k==='frameCount'||k==='fps'||k==='duration'||k==='rate'||k==='blend'||k==='visible'||k==='playing'||k==='ended')return __animLayerGet(objId,idx,String(k));"
            @"            __rechit('MISSING AnimationLayer.'+String(k));return 0;},"
            @"            set:function(t,k,v){if(typeof k==='symbol')return true;if(k==='frame'||k==='rate'||k==='blend'||k==='visible'||k==='playing'||k==='ended')__animLayerSet(objId,idx,String(k),v);return true;}});};"
            @"        globalThis.__hostMethodFallback=/^(get|set|register|is|has|on|add|remove|play|stop|toggle|enable|disable|reset|update|create|destroy|clear|find|count|show|hide|start|init|apply|bind|unbind)/;"
            @"        globalThis.__makeHost=function(label,objId){ return new Proxy(function(){},{"
            @"          get:function(t,k){ if(typeof k==='symbol')return undefined; if(k==='__objId')return objId; if(k==='toString')return function(){return label;}; if(k==='valueOf')return function(){return 0;}; if(k==='constructor')return Object; if(k==='destroy')return function(){return __destroyLayer(objId);}; if(k==='play')return function(){__hostSet(label,objId,'playing',true);return this;}; if(k==='pause')return function(){__hostSet(label,objId,'playing',false);return this;}; if(k==='stop')return function(){__hostSet(label,objId,'playing',false);return this;}; if(k==='isPlaying')return function(){return !!__hostGet(label,objId,'playing');}; if(k==='getAnimation')return function(name){return __makeAnimation(objId,__animKeyFromArg(name));}; if(k==='getVideoTexture')return function(){return __makeVideoTexture(objId);}; if(k==='getParent')return function(){return __makeHost(label,__hostParentId(objId));}; if(k==='getTransformMatrix')return function(){return __hostTransformMatrix(objId);}; if(k==='getTextureAnimation')return function(){return __makeTextureAnimation(objId);}; if(k==='getAnimationLayer')return function(name){return __makeAnimationLayer(objId,name);}; if(k==='getAnimationLayerCount')return function(){return __animLayerCount(objId);}; if(typeof k==='string'&&__hostMethodFallback.test(k)){__rechit('MISSING '+label+'.'+String(k));return function(){return 0;};} return __hostGet(label,objId,String(k)); },"
            @"          set:function(t,k,v){ if(typeof k!=='symbol') __hostSet(label,objId,String(k),v); return true; }});};"
            @"        ";
        // Inject the fake-clock base BEFORE the prelude runs (0 = disabled → Date left untouched).
        b.ctx[@"__fakeClockBaseMs"] = @((double)SceneRuntime::sceneFakeClockBaseMs().value_or(0));
        // Chained getAnimation event firing (SCENE_JS_ANIM_EVENTS): off by default → byte-identical;
        // auto-enabled with SCENE_JS_COVER_REVEAL since the media-cover expand is a chained sequence.
        b.ctx[@"__fireAnimEvents"] = m_->fireAnimationEvents ? @YES : @NO;
        [b.ctx evaluateScript:prelude];
        if (b.exceptions.count) {
            m_->errs.push_back(std::string("[prelude] ") + [b.exceptions.firstObject UTF8String]);
            [b.exceptions removeAllObjects];
        }
        [b.ctx evaluateScript:SceneRuntime::WEScriptCompatibilityPrelude()];
        if (b.exceptions.count) {
            m_->errs.push_back(std::string("[prelude] ") + [b.exceptions.firstObject UTF8String]);
            [b.exceptions removeAllObjects];
        }
    }
}

WEScriptRuntime::~WEScriptRuntime() {
    @autoreleasepool { m_->bridge = nil; }
}

void WEScriptRuntime::setUserProperties(const std::string& jsonObject) {
    @autoreleasepool {
        // Inject the props, then upgrade color/vec properties into a
        // real Vec3 instance so scripts can call .add/.subtract/.multiply on them.
        NSString* js = [NSString stringWithFormat:@"globalThis.__realUserProps=(%@);"
            "(function(){var u=globalThis.__realUserProps;"
            "function num(x){var n=Number(x);return isFinite(n)?n:0;}"
            "function isColorKey(k){var s=String(k||'').toLowerCase();return s.indexOf('color')>=0||s.indexOf('colour')>=0;}"
            "function asVec3(k,v){"
            "if(v instanceof Vec3)return v;"
            "if(Array.isArray(v)&&v.length>=3)return new Vec3(num(v[0]),num(v[1]),num(v[2]));"
            "if(v&&typeof v==='object'){"
            "if('x' in v&&'y' in v&&'z' in v)return new Vec3(num(v.x),num(v.y),num(v.z));"
            "if('r' in v&&'g' in v&&'b' in v)return new Vec3(num(v.r),num(v.g),num(v.b));"
            "}"
            "if(isColorKey(k)&&typeof v==='string'){var p=v.trim().split(/[\\s,]+/);"
            "if(p.length>=3){var x=Number(p[0]),y=Number(p[1]),z=Number(p[2]);"
            "if(isFinite(x)&&isFinite(y)&&isFinite(z))return new Vec3(x,y,z);}}"
            "return v;}"
            "for(var k in u){var nv=asVec3(k,u[k]);if(nv!==u[k])u[k]=nv;}})();",
                        [NSString stringWithUTF8String:jsonObject.c_str()]];
        [m_->ctx() evaluateScript:js];
        [m_->bridge.exceptions removeAllObjects];
    }
}

int WEScriptRuntime::registerObject(const std::string& name) {
    @autoreleasepool {
        return m_->appendObjectProxy(name);
    }
}

void WEScriptRuntime::setObjectParent(int objId, int parentObjId) {
    if (objId < 0 || objId >= (int)m_->objects.size()) return;
    if (parentObjId < 0 || parentObjId >= (int)m_->objects.size() || parentObjId == objId) {
        m_->objects[objId].parentObjId = -1;
        return;
    }
    m_->objects[objId].parentObjId = parentObjId;
}

bool WEScriptRuntime::loadObjectScript(int objId, const std::string& propertyPath,
                                       const std::string& boundProperty, int effectInstanceId,
                                       const std::string& source,
                                       const std::string& scriptPropertiesJson,
                                       std::string* err) {
    @autoreleasepool {
        if (objId < 0 || objId >= (int)m_->objects.size()) { if (err) *err = "bad objId"; return false; }
        NSString* body = preprocess(source);
        NSString* wrapped = [NSString stringWithFormat:@"(function(thisObject,thisLayer){\n%@\n;return {"
            "init:typeof init==='function'?init:null,"
            "update:typeof update==='function'?update:null,"
            "applyUserProperties:typeof applyUserProperties==='function'?applyUserProperties:null,"
            "animationEvent:typeof animationEvent==='function'?animationEvent:null,"
            "cursorClick:typeof cursorClick==='function'?cursorClick:null,"
            "cursorEnter:typeof cursorEnter==='function'?cursorEnter:null,"
            "cursorLeave:typeof cursorLeave==='function'?cursorLeave:null,"
            "cursorDown:typeof cursorDown==='function'?cursorDown:null,"
            "cursorUp:typeof cursorUp==='function'?cursorUp:null,"
            "cursorMove:typeof cursorMove==='function'?cursorMove:null,"
            "mediaPlaybackChanged:typeof mediaPlaybackChanged==='function'?mediaPlaybackChanged:null,"
            "mediaThumbnailChanged:typeof mediaThumbnailChanged==='function'?mediaThumbnailChanged:null,"
            "mediaPropertiesChanged:typeof mediaPropertiesChanged==='function'?mediaPropertiesChanged:null,"
            "mediaTimelineChanged:typeof mediaTimelineChanged==='function'?mediaTimelineChanged:null,"
            "mediaStatusChanged:typeof mediaStatusChanged==='function'?mediaStatusChanged:null};})", body];
        [m_->bridge.exceptions removeAllObjects];
        JSValue* factory = [m_->ctx() evaluateScript:wrapped];
        if (m_->bridge.exceptions.count || !factory || [factory isUndefined]) {
            m_->parseErrors++;
            std::string e = m_->bridge.exceptions.count ? [m_->bridge.exceptions.firstObject UTF8String] : "parse failed";
            if (err) *err = e;
            if (m_->errs.size() < 400) m_->errs.push_back("[parse] " + m_->objects[objId].name + " (" + propertyPath + "): " + e);
            [m_->bridge.exceptions removeAllObjects];
            return false;
        }
        const std::string bound = boundProperty.empty()
            ? boundPropName(propertyPath)
            : boundProperty;
        JSValue* patchSharedEventContext = m_->ctx()[@"__patchSharedEventContext"];
        if (patchSharedEventContext && [patchSharedEventContext isObject]) {
            [patchSharedEventContext callWithArguments:@[]];
        }
        JSValue* tObj = m_->bridge.objProxies[objId];
        JSValue* tLay = m_->bridge.layerProxies[objId];
        NSString* props = scriptPropertiesJson.empty()
            ? @"{}"
            : [NSString stringWithUTF8String:scriptPropertiesJson.c_str()];
        [m_->ctx() evaluateScript:[NSString stringWithFormat:@"globalThis.__currentScriptProperties=(%@);",
                                   props ?: @"{}"]];
        [m_->bridge.exceptions removeAllObjects];
        const int savedObj = m_->curObj;
        const std::string savedProp = m_->curProp;
        const int savedEff = m_->curEff;
        m_->curObj = objId;
        m_->curProp = bound;
        m_->curEff = effectInstanceId;
        JSValue* life = [factory callWithArguments:@[tObj, tLay]];
        m_->curObj = savedObj;
        m_->curProp = savedProp;
        m_->curEff = savedEff;
        [m_->ctx() evaluateScript:@"globalThis.__currentScriptProperties={};"];
        if (m_->bridge.exceptions.count) {
            m_->runErrors++;
            std::string e = [m_->bridge.exceptions.firstObject UTF8String] ?: "?";
            if (err) *err = e;
            if (m_->errs.size() < 400) m_->errs.push_back("[body] " + m_->objects[objId].name + " (" + propertyPath + "): " + e);
            [m_->bridge.exceptions removeAllObjects];
            return false;
        }
        if (patchSharedEventContext && [patchSharedEventContext isObject]) {
            [patchSharedEventContext callWithArguments:@[]];
            if (m_->tookException("shared event patch", m_->objects[objId].name)) {
                if (err) *err = "shared event context patch failed";
                return false;
            }
        }
        JSValue* undefined = [JSValue valueWithUndefinedInContext:m_->ctx()];
        JSValue* storedLife = life ?: undefined;
        JSValue* updateFunction = storedLife[@"update"] ?: undefined;
        const size_t scriptIndex = m_->scripts.size();
        [m_->bridge.lifecycles addObject:storedLife];
        [m_->bridge.cachedInitFunctions addObject:storedLife[@"init"] ?: undefined];
        [m_->bridge.updateFunctions addObject:updateFunction];
        NSString* boundName = [NSString stringWithUTF8String:bound.c_str()];
        [m_->bridge.boundPropertyNames addObject:boundName ?: @""];
        // Non-media text returns are renderer-visible and may be stateful (for example a
        // typewriter whose update(value) advances the previous return). They are therefore
        // not dormant work. Keep the legacy marker false until a script can be proven to have
        // an equivalent native resolver instead of classifying every text script as skippable.
        const bool deadTextReturn = false;
        m_->scripts.push_back({objId, propertyPath, bound, effectInstanceId,
                               deadTextReturn, svKey(objId, effectInstanceId, bound)});
        if (updateFunction && ![updateFunction isNull] && ![updateFunction isUndefined]) {
            m_->updateScriptIndices.push_back(scriptIndex);
        }
        return true;
    }
}

void WEScriptRuntime::callInit() {
    @autoreleasepool {
        JSValue* patchSharedEventContext = m_->ctx()[@"__patchSharedEventContext"];
        if (patchSharedEventContext && [patchSharedEventContext isObject]) {
            [patchSharedEventContext callWithArguments:@[]];
        }
        // After all script bodies have loaded (so shared.CAniClass is assigned) but before any
        // init() constructs animations: wrap the author's CAniClass so each instance bridges its
        // event-keyframe map onto our getAnimation stub (chained-animation event firing). No-op
        // unless __fireAnimEvents is set (SCENE_JS_ANIM_EVENTS / SCENE_JS_COVER_REVEAL).
        [m_->ctx() evaluateScript:
            @"if(globalThis.__fireAnimEvents&&typeof globalThis.__patchAnimationScheduler==='function')"
             "__patchAnimationScheduler();"
             "if(globalThis.__fireAnimEvents&&globalThis.shared&&typeof globalThis.shared.CAniClass==='function')"
             "globalThis.shared.CAniClass=__wrapCAniClass(globalThis.shared.CAniClass);"];
        [m_->bridge.exceptions removeAllObjects];
        for (NSUInteger i = 0; i < m_->bridge.lifecycles.count; i++) {
            JSValue* fn = jsDirtyBridgeEnabled()
                ? m_->bridge.cachedInitFunctions[i]
                : m_->bridge.lifecycles[i][@"init"];
            if (!fn || [fn isNull] || [fn isUndefined]) continue;
            const ScriptMeta& meta = m_->scripts[i];
            m_->curObj = meta.objId; m_->curProp = meta.boundProp; m_->curEff = meta.eff;
            JSValue* cur = hostGet(m_.get(), @"thisObject", meta.objId,
                                   jsDirtyBridgeEnabled()
                                       ? m_->bridge.boundPropertyNames[i]
                                       : [NSString stringWithUTF8String:meta.boundProp.c_str()]);
            [m_->bridge.exceptions removeAllObjects];
            JSValue* ret = [fn callWithArguments:@[cur ?: [JSValue valueWithUndefinedInContext:m_->ctx()]]];
            if (!m_->tookException("init", m_->objects[meta.objId].name) && ret && ![ret isUndefined])
                m_->storeReturn(meta, jsToScriptValue(ret));
        }
    }
}

void WEScriptRuntime::setAudioSpectrum(const float* spectrum16, int n16, const float* spectrum32, int n32) {
    @autoreleasepool {
        if (m_->bridge.objProxies.count == 0 && m_->bridge.lifecycles.count == 0) return;
        JSContext* ctx = m_->ctx();
        if (jsDirtyBridgeEnabled() && !m_->audioBuffersKnownPresent) {
            return;
        }
        auto toArr = [&](const float* s, int n) -> NSArray* {
            if (!s || n <= 0) return nil;
            NSMutableArray* a = [NSMutableArray arrayWithCapacity:(NSUInteger)n];
            for (int i = 0; i < n; ++i) [a addObject:@(s[i])];
            return a;
        };
        if (NSArray* a16 = toArr(spectrum16, n16)) ctx[@"__audioSpec16"] = a16;
        if (NSArray* a32 = toArr(spectrum32, n32)) ctx[@"__audioSpec32"] = a32;
        JSValue* pump = ctx[@"__pumpAudio"];
        if (pump && [pump isObject]) [pump callWithArguments:@[]];
        [m_->bridge.exceptions removeAllObjects];
    }
}

void WEScriptRuntime::setInputCursor(const ScriptVec3& worldPosition,
                                     double normalizedX,
                                     double normalizedY,
                                     bool pointerButtonDown) {
    @autoreleasepool {
        if (jsDirtyBridgeEnabled() && m_->cursorInputInitialized &&
            m_->lastCursorWorld.x == worldPosition.x &&
            m_->lastCursorWorld.y == worldPosition.y &&
            m_->lastCursorWorld.z == worldPosition.z &&
            m_->lastCursorNormalizedX == normalizedX &&
            m_->lastCursorNormalizedY == normalizedY &&
            m_->lastPointerButtonDown == pointerButtonDown) {
            return;
        }
        m_->cursorInputInitialized = true;
        m_->lastCursorWorld = worldPosition;
        m_->lastCursorNormalizedX = normalizedX;
        m_->lastCursorNormalizedY = normalizedY;
        m_->lastPointerButtonDown = pointerButtonDown;
        JSContext* ctx = m_->ctx();
        ctx[@"__cursorWorldX"] = @(worldPosition.x);
        ctx[@"__cursorWorldY"] = @(worldPosition.y);
        ctx[@"__cursorWorldZ"] = @(worldPosition.z);
        ctx[@"__cursorNormX"] = @(normalizedX);
        ctx[@"__cursorNormY"] = @(normalizedY);
        ctx[@"__pointerButtonDown"] = @(pointerButtonDown);
        [m_->bridge.exceptions removeAllObjects];
    }
}

void WEScriptRuntime::setCameraTransforms(const ScriptCameraTransforms& transforms) {
    m_->cameraTransforms = transforms;
}

std::optional<ScriptCameraTransforms> WEScriptRuntime::cameraTransformOverride() const {
    if (!m_->cameraOverridden) return std::nullopt;
    return m_->cameraOverride;
}

void WEScriptRuntime::setSharedColors(const ScriptVec3& bg, const ScriptVec3& border,
                                     const ScriptVec3& text, const ScriptVec3& mixed) {
    @autoreleasepool {
        JSContext* ctx = m_->ctx();
        JSValue* shared = ctx[@"shared"];
        if (!shared || ![shared isObject]) return;
        JSValue* Vec3 = ctx[@"Vec3"];
        auto v3 = [&](const ScriptVec3& c) -> JSValue* {
            return [Vec3 constructWithArguments:@[@(c.x), @(c.y), @(c.z)]];
        };
        shared[@"mBgColor"] = v3(bg);
        shared[@"mBorderColor"] = v3(border);
        shared[@"mTextColor"] = v3(text);
        shared[@"mMixedColor"] = v3(mixed);
        [m_->bridge.exceptions removeAllObjects];
    }
}

// ---- per-script update() profiler (SCENE_JS_PROFILE=1; read-only, atexit report) ----
namespace {
struct JsScriptProfileEntry {
    std::string name;
    uint64_t calls = 0, hostGetNs = 0, callNs = 0, marshalNs = 0, undefReturns = 0;
};
static std::map<std::string, JsScriptProfileEntry>& jsScriptProfileMap() {
    static auto* m = new std::map<std::string, JsScriptProfileEntry>();
    return *m;
}
static void reportJsScriptProfile() {
    auto& m = jsScriptProfileMap();
    if (m.empty()) return;
    std::vector<const JsScriptProfileEntry*> rows;
    for (auto& kv : m) rows.push_back(&kv.second);
    std::sort(rows.begin(), rows.end(), [](const JsScriptProfileEntry* a, const JsScriptProfileEntry* b) {
        return (a->callNs + a->marshalNs + a->hostGetNs) > (b->callNs + b->marshalNs + b->hostGetNs);
    });
    uint64_t tg = 0, tc = 0, tm = 0, tcalls = 0;
    for (auto* e : rows) { tg += e->hostGetNs; tc += e->callNs; tm += e->marshalNs; tcalls += e->calls; }
    // fprintf(stdout) not NSLog: headless routes NSLog to async os_log, lost on exit().
    fprintf(stderr, "[JsProfile] scripts=%lu calls=%llu TOTAL update=%.1fms (call=%.1f marshal=%.1f hostGet=%.1f) over run\n",
            (unsigned long)rows.size(), (unsigned long long)tcalls,
            (tg + tc + tm) / 1e6, tc / 1e6, tm / 1e6, tg / 1e6);
    const int top = (int)std::min<size_t>(24, rows.size());
    for (int i = 0; i < top; ++i) {
        const auto* e = rows[i];
        const double tot = (e->hostGetNs + e->callNs + e->marshalNs) / 1e6;
        fprintf(stderr, "[JsProfile] #%d %-44s calls=%llu total=%.2fms call=%.2f marshal=%.2f hostGet=%.2f avgUs=%.1f undefRet=%llu\n",
                i + 1, e->name.c_str(), (unsigned long long)e->calls, tot,
                e->callNs / 1e6, e->marshalNs / 1e6, e->hostGetNs / 1e6,
                tot * 1000.0 / (double)std::max<uint64_t>(1, e->calls), (unsigned long long)e->undefReturns);
    }
    fflush(stderr);
}
static bool jsScriptProfileEnabled() {
    static const bool en = []() { const char* s = ::getenv("SCENE_JS_PROFILE"); return s && s[0] == '1' && s[1] == '\0'; }();
    static const bool reg = []() { if (en) std::atexit(reportJsScriptProfile); return true; }();
    (void)reg;
    return en;
}
} // namespace

void WEScriptRuntime::callUpdate(double dtSeconds, double frameTimeSeconds) {
    @autoreleasepool {
        const bool kJsProf = jsScriptProfileEnabled();
        // Dormant-skip: don't run update() for scripts whose return is structurally dead
        // (non-media [text]; the renderer never applies it and renders the text natively).
        // Default off -> byte-identical; verified per scene before enabling.
        static const bool kDormantSkip = []() { const char* s = ::getenv("SCENE_JS_DORMANT_SKIP"); return s && s[0] == '1' && s[1] == '\0'; }();
        using _clk = std::chrono::steady_clock;
        auto _recG = [&](const char* key, _clk::time_point a) {
            if (!kJsProf) return;
            auto& e = jsScriptProfileMap()[key];
            if (e.name.empty()) e.name = key;
            e.calls++;
            e.callNs += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(_clk::now() - a).count();
        };
        // Expose the real per-frame delta to scripts (the author's transition interpolator
        // integrates engine.frametime), then advance self-driving getAnimation timelines.
        if (dtSeconds > 0.0) {
            const auto _a = kJsProf ? _clk::now() : _clk::time_point{};
            if (jsDirtyBridgeEnabled()) {
                JSValue* engine = m_->ctx()[@"engine"];
                if (engine && [engine isObject]) engine[@"frametime"] = @(dtSeconds);
                _recG("__GLOBAL frametime-set", _a);
            } else {
                [m_->ctx() evaluateScript:
                    [NSString stringWithFormat:@"engine.frametime=%.9f;", dtSeconds]];
                _recG("__GLOBAL frametime-eval", _a);
            }
        }
        {
            const auto _a = kJsProf ? _clk::now() : _clk::time_point{};
            JSValue* tick = m_->ctx()[@"__tickAnimations"];
            if (tick && [tick isObject]) [tick callWithArguments:@[@(dtSeconds)]];
            _recG("__GLOBAL tickAnimations", _a);
        }
        if (dtSeconds > 0.0) {
            for (auto& object : m_->objects) {
                for (auto& layer : object.puppetLayers) {
                    if (!layer.playing || layer.frameCount <= 0.0 || layer.fps <= 0.0) continue;
                    using ClockState = WallpaperEngine::SceneRuntime::PuppetAnimationClockState;
                    using PlaybackMode = WallpaperEngine::Data::Model::PuppetPlaybackMode;
                    ClockState clock{
                        .time = WallpaperEngine::SceneRuntime::puppetAnimationTime(
                            layer.frame, layer.fps),
                        .reversed = layer.reversed,
                        .ended = layer.ended,
                    };
                    PlaybackMode mode = PlaybackMode::Loop;
                    if (layer.playbackMode == ScriptPuppetAnimationLayerState::PlaybackMode::Mirror) {
                        mode = PlaybackMode::PingPong;
                    } else if (layer.playbackMode == ScriptPuppetAnimationLayerState::PlaybackMode::Single) {
                        mode = PlaybackMode::Once;
                    }
                    WallpaperEngine::SceneRuntime::advancePuppetAnimationClock(
                        clock, layer.rate * dtSeconds, layer.duration, mode);
                    layer.frame = WallpaperEngine::SceneRuntime::puppetAnimationFrame(
                        clock.time, layer.fps);
                    layer.reversed = clock.reversed;
                    layer.ended = clock.ended;
                    if (clock.ended) layer.playing = false;
                }
            }
        }
        // Pump the timer/event scheduler on scene time so setInterval/setTimeout fire.
        {
            const auto _a = kJsProf ? _clk::now() : _clk::time_point{};
            JSValue* pump = m_->ctx()[@"__pumpTimers"];
            if (pump && [pump isObject]) [pump callWithArguments:@[@(frameTimeSeconds * 1000.0)]];
            _recG("__GLOBAL pumpTimers", _a);
        }
        {
            const auto _a = kJsProf ? _clk::now() : _clk::time_point{};
            JSValue* emit = m_->ctx()[@"__emitSceneEvent"];
            if (emit && [emit isObject]) [emit callWithArguments:@[@"update"]];
            _recG("__GLOBAL scene.update", _a);
        }
        const bool dirtyBridge = jsDirtyBridgeEnabled();
        const size_t updateCount = dirtyBridge
            ? m_->updateScriptIndices.size()
            : static_cast<size_t>(m_->bridge.lifecycles.count);
        for (size_t updateIndex = 0; updateIndex < updateCount; ++updateIndex) {
            const size_t i = dirtyBridge
                ? m_->updateScriptIndices[updateIndex]
                : updateIndex;
            const ScriptMeta& meta = m_->scripts[i];
            if (kDormantSkip && meta.deadTextReturn) continue;  // dead-return text script: skip dead work
            JSValue* fn = dirtyBridge
                ? m_->bridge.updateFunctions[i]
                : m_->bridge.lifecycles[i][@"update"];
            if (!fn || [fn isNull] || [fn isUndefined]) continue;
            m_->curObj = meta.objId; m_->curProp = meta.boundProp; m_->curEff = meta.eff;
            const auto _p0 = kJsProf ? _clk::now() : _clk::time_point{};
            JSValue* cur = hostGet(m_.get(), @"thisObject", meta.objId,
                                   dirtyBridge
                                       ? m_->bridge.boundPropertyNames[i]
                                       : [NSString stringWithUTF8String:meta.boundProp.c_str()]);
            [m_->bridge.exceptions removeAllObjects];
            const auto _p1 = kJsProf ? _clk::now() : _clk::time_point{};
            JSValue* ret = [fn callWithArguments:@[cur ?: [JSValue valueWithUndefinedInContext:m_->ctx()]]];
            const auto _p2 = kJsProf ? _clk::now() : _clk::time_point{};
            const bool _undefRet = !(ret && ![ret isUndefined]);
            if (!m_->tookException("update", m_->objects[meta.objId].name) && ret && ![ret isUndefined])
                m_->storeReturn(meta, jsToScriptValue(ret));
            if (kJsProf) {
                const auto _p3 = _clk::now();
                auto& e = jsScriptProfileMap()[meta.valueKey];
                if (e.name.empty()) {
                    const std::string nm = (meta.objId >= 0 && meta.objId < (int)m_->objects.size())
                        ? m_->objects[meta.objId].name : std::string("?");
                    e.name = nm + " [" + meta.boundProp + (meta.eff >= 0 ? ("/eff" + std::to_string(meta.eff)) : "") + "]";
                }
                e.calls++;
                e.hostGetNs += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(_p1 - _p0).count();
                e.callNs    += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(_p2 - _p1).count();
                e.marshalNs += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(_p3 - _p2).count();
                if (_undefRet) e.undefReturns++;
            }
        }
        (void)dtSeconds; (void)frameTimeSeconds;
    }
}

void WEScriptRuntime::applyUserProperties(const std::string& changedJsonObject) {
    @autoreleasepool {
        JSValue* changed = [m_->ctx() evaluateScript:[NSString stringWithFormat:@"(%@)",
                            [NSString stringWithUTF8String:changedJsonObject.c_str()]]];
        [m_->bridge.exceptions removeAllObjects];
        for (NSUInteger i = 0; i < m_->bridge.lifecycles.count; i++) {
            JSValue* life = m_->bridge.lifecycles[i];
            JSValue* fn = life[@"applyUserProperties"];
            if (!fn || [fn isNull] || [fn isUndefined]) continue;
            const ScriptMeta& meta = m_->scripts[i];
            m_->curObj = meta.objId; m_->curProp = meta.boundProp; m_->curEff = meta.eff;
            [m_->bridge.exceptions removeAllObjects];
            [fn callWithArguments:@[changed ?: [JSValue valueWithUndefinedInContext:m_->ctx()]]];
            m_->tookException("applyUserProperties", m_->objects[meta.objId].name);
        }
    }
}

void WEScriptRuntime::dispatchAnimationEvent(const std::string& name) {
    @autoreleasepool {
        JSValue* ev = [JSValue valueWithObject:@{@"name": [NSString stringWithUTF8String:name.c_str()],
                                                 @"data": [NSString stringWithUTF8String:name.c_str()]}
                                     inContext:m_->ctx()];
        for (NSUInteger i = 0; i < m_->bridge.lifecycles.count; i++) {
            JSValue* fn = m_->bridge.lifecycles[i][@"animationEvent"];
            if (!fn || [fn isNull] || [fn isUndefined]) continue;
            const ScriptMeta& meta = m_->scripts[i];
            m_->curObj = meta.objId; m_->curProp = meta.boundProp; m_->curEff = meta.eff;
            [m_->bridge.exceptions removeAllObjects];
            JSValue* ret = [fn callWithArguments:@[ev]];
            if (!m_->tookException("animationEvent", m_->objects[meta.objId].name) &&
                ret && ![ret isUndefined]) {
                m_->storeReturn(meta, jsToScriptValue(ret));
            }
        }
    }
}

int WEScriptRuntime::dispatchMediaEvent(const std::string& type, const MediaEventData& data) {
    @autoreleasepool {
        int ran = 0;
        JSContext* ctx = m_->ctx();
        // Build the event object with every field any media handler reads (extra fields are
        // harmless). The author scripts use: playback .state; thumbnail .hasThumbnail;
        // properties .title/.artist/.albumTitle; plus a derived palette for auto-theming.
        NSMutableDictionary* fields = [@{
            @"state": @(data.playbackState),
            @"hasThumbnail": @(data.hasThumbnail),
            @"title": [NSString stringWithUTF8String:data.title.c_str()],
            @"artist": [NSString stringWithUTF8String:data.artist.c_str()],
            @"album": [NSString stringWithUTF8String:data.album.c_str()],
            @"albumTitle": [NSString stringWithUTF8String:data.album.c_str()],
            // We have no separate album-artist field; expose it = artist so scripts that prefer
            // albumArtist (e.g. `albumArtist=='' ? artist : albumArtist`) still show the artist.
            @"albumArtist": [NSString stringWithUTF8String:data.artist.c_str()],
            @"highContrastColor": [NSString stringWithUTF8String:data.highContrastColor.c_str()],
            @"position": @(data.timelinePosition),
            @"duration": @(data.timelineDuration),
            @"enabled": @(data.timelineEnabled),
        } mutableCopy];
        if (data.hasColors) {
            fields[@"primaryColor"] = [ctx[@"Vec3"] constructWithArguments:@[@(data.primaryColor.x), @(data.primaryColor.y), @(data.primaryColor.z)]];
            fields[@"secondaryColor"] = [ctx[@"Vec3"] constructWithArguments:@[@(data.secondaryColor.x), @(data.secondaryColor.y), @(data.secondaryColor.z)]];
            fields[@"tertiaryColor"] = [ctx[@"Vec3"] constructWithArguments:@[@(data.tertiaryColor.x), @(data.tertiaryColor.y), @(data.tertiaryColor.z)]];
            fields[@"textColor"] = [ctx[@"Vec3"] constructWithArguments:@[@(data.textColor.x), @(data.textColor.y), @(data.textColor.z)]];
        }
        JSValue* ev = [JSValue valueWithObject:fields inContext:ctx];
        NSString* key = [NSString stringWithUTF8String:type.c_str()];
        for (NSUInteger i = 0; i < m_->bridge.lifecycles.count; i++) {
            JSValue* fn = m_->bridge.lifecycles[i][key];
            if (!fn || [fn isNull] || [fn isUndefined]) continue;
            const ScriptMeta& meta = m_->scripts[i];
            m_->curObj = meta.objId; m_->curProp = meta.boundProp; m_->curEff = meta.eff;
            [m_->bridge.exceptions removeAllObjects];
            [fn callWithArguments:@[ev]];
            m_->tookException(type.c_str(), m_->objects[meta.objId].name);
            ran++;
        }
        return ran;
    }
}

bool WEScriptRuntime::objectHandlesCursor(int objId, const std::string& type) const {
    NSString* key = [NSString stringWithUTF8String:type.c_str()];
    for (NSUInteger i = 0; i < m_->bridge.lifecycles.count; i++) {
        if (m_->scripts[i].objId != objId) continue;
        JSValue* fn = m_->bridge.lifecycles[i][key];
        if (fn && ![fn isNull] && ![fn isUndefined]) return true;
    }
    return false;
}

bool WEScriptRuntime::dispatchCursorEvent(int objId, const std::string& type,
                                          double x, double y,
                                          const ScriptVec3& worldPosition) {
    @autoreleasepool {
        NSString* key = [NSString stringWithUTF8String:type.c_str()];
        JSContext* ctx = m_->ctx();
        JSValue* screen = [ctx[@"Vec2"] constructWithArguments:@[@(x), @(y)]];
        JSValue* world = [ctx[@"Vec3"] constructWithArguments:@[
            @(worldPosition.x), @(worldPosition.y), @(worldPosition.z)]];
        const bool buttonDown = (type == "cursorDown") ? true : (type == "cursorUp" ? false : [ctx[@"__pointerButtonDown"] toBool]);
        ctx[@"__pointerButtonDown"] = @(buttonDown);
        NSMutableDictionary* fields = [@{
            @"x": @(x),
            @"y": @(y),
            @"screenPosition": screen ?: [JSValue valueWithUndefinedInContext:ctx],
            @"worldPosition": world ?: [JSValue valueWithUndefinedInContext:ctx],
            @"localPosition": world ?: [JSValue valueWithUndefinedInContext:ctx],
            @"hitBox": @{},
            @"button": @0,
            @"buttons": @(buttonDown ? 1 : 0),
        } mutableCopy];
        JSValue* ev = [JSValue valueWithObject:fields inContext:ctx];
        bool ran = false;
        for (NSUInteger i = 0; i < m_->bridge.lifecycles.count; i++) {
            if (m_->scripts[i].objId != objId) continue;
            JSValue* fn = m_->bridge.lifecycles[i][key];
            if (!fn || [fn isNull] || [fn isUndefined]) continue;
            const ScriptMeta& meta = m_->scripts[i];
            m_->curObj = meta.objId; m_->curProp = meta.boundProp; m_->curEff = meta.eff;
            [m_->bridge.exceptions removeAllObjects];
            [fn callWithArguments:@[ev ?: [JSValue valueWithUndefinedInContext:m_->ctx()]]];
            m_->tookException(type.c_str(), m_->objects[meta.objId].name);
            ran = true;
        }
        return ran;
    }
}

void WEScriptRuntime::seedObjectState(int objId, const ScriptVec3& origin, const ScriptVec3& scale,
                                      const ScriptVec3& angles, const ScriptVec3& size,
                                      double alpha, bool visible,
                                      const ScriptVec3& parallaxDepth,
                                      double brightness) {
    if (objId < 0 || objId >= (int)m_->objects.size()) return;
    ScriptObjectState& s = m_->objects[objId];
    if (!(s.writeMask & ScriptObjectState::kOrigin))  s.origin = origin;
    if (!(s.writeMask & ScriptObjectState::kScale))   s.scale = scale;
    if (!(s.writeMask & ScriptObjectState::kAngles))  s.angles = angles;
    if (!(s.writeMask & ScriptObjectState::kSize))    s.size = size;
    if (!(s.writeMask & ScriptObjectState::kAlpha))   s.alpha = alpha;
    if (!(s.writeMask & ScriptObjectState::kBrightness)) s.brightness = brightness;
    if (!(s.writeMask & ScriptObjectState::kVisible)) s.visible = visible;
    if (!(s.writeMask & ScriptObjectState::kParallax)) {
        s.parallaxDepth = parallaxDepth;  // so a parallaxDepth script reading thisLayer.parallaxDepth
                                          // gets the authored per-layer depth, not 0 (else every layer
                                          // collapses to the same `0 + stationaryPoint` and parallax flattens).
    }
    // Deliberately NOT touching s.writeMask — this is the authored initial value, not a
    // script write, so it must not be read back into the renderer on its own. Fields already
    // written by JS also stay intact here: cursor handlers run after renderer read-back, so
    // their host writes must survive this seed step and be consumed on the next frame.
}

void WEScriptRuntime::setScriptAnimationFrameCount(int objId, const std::string& animKey, double frameCount) {
    if (frameCount > 0.0) {
        double& slot = m_->animFrameCount[{objId, animKey}];
        // Several tracks can report the same JS animation key; keep the longest span so
        // getAnimation() does not truncate a later wider property timeline.
        slot = std::max(slot, frameCount);
    }
}

void WEScriptRuntime::setTextureAnimationInfo(int objId,
                                              double frameCount,
                                              double durationSeconds) {
    if (objId < 0 || frameCount <= 0.0) return;
    m_->textureAnimationInfo[objId] = {
        frameCount,
        std::max(0.0, durationSeconds),
    };
}

void WEScriptRuntime::seedPuppetAnimationLayers(
    int objId,
    const std::vector<ScriptPuppetAnimationLayerState>& layers) {
    if (objId < 0 || objId >= (int)m_->objects.size()) return;
    auto& dst = m_->objects[objId].puppetLayers;
    if (!dst.empty()) return;
    dst = layers;
}

void WEScriptRuntime::synchronizePuppetAnimationLayerRate(
    int objId,
    size_t layerIndex,
    double rate,
    double elapsedSeconds) {
    if (objId < 0 || objId >= (int)m_->objects.size() || !std::isfinite(rate)) return;
    auto& layers = m_->objects[objId].puppetLayers;
    if (layerIndex >= layers.size()) return;
    auto& layer = layers[layerIndex];
    // A direct AnimationLayer API write owns this state. Otherwise nested
    // property-script readback is the authoritative rate and must also drive
    // the frame-domain clock exposed by getFrame().
    if ((layer.writeMask & ScriptPuppetAnimationLayerState::kWriteRate) != 0) return;

    const double rateCorrection = rate - layer.rate;
    if (layer.playing && std::isfinite(elapsedSeconds) && elapsedSeconds > 0.0 &&
        std::fabs(rateCorrection) > 0.0 && layer.fps > 0.0 && layer.duration > 0.0) {
        using ClockState = WallpaperEngine::SceneRuntime::PuppetAnimationClockState;
        using PlaybackMode = WallpaperEngine::Data::Model::PuppetPlaybackMode;
        ClockState clock{
            .time = WallpaperEngine::SceneRuntime::puppetAnimationTime(
                layer.frame, layer.fps),
            .reversed = layer.reversed,
            .ended = layer.ended,
        };
        PlaybackMode mode = PlaybackMode::Loop;
        if (layer.playbackMode == ScriptPuppetAnimationLayerState::PlaybackMode::Mirror) {
            mode = PlaybackMode::PingPong;
        } else if (layer.playbackMode == ScriptPuppetAnimationLayerState::PlaybackMode::Single) {
            mode = PlaybackMode::Once;
        }
        WallpaperEngine::SceneRuntime::advancePuppetAnimationClock(
            clock, rateCorrection * elapsedSeconds, layer.duration, mode);
        layer.frame = WallpaperEngine::SceneRuntime::puppetAnimationFrame(
            clock.time, layer.fps);
        layer.reversed = clock.reversed;
        layer.ended = clock.ended;
        if (clock.ended) layer.playing = false;
    }
    layer.rate = rate;
}

void WEScriptRuntime::clearPuppetAnimationLayerFrameDirty(int objId) {
    if (objId < 0 || objId >= (int)m_->objects.size()) return;
    for (auto& layer : m_->objects[objId].puppetLayers) {
        layer.frameDirty = false;
    }
}

void WEScriptRuntime::clearFrameWriteMasks() {
    for (auto& object : m_->objects) {
        object.frameWriteMask = 0;
    }
}

ScriptAnimSlot WEScriptRuntime::animSlot(int objId, const std::string& animKey) const {
    auto it = m_->animSlots.find({objId, animKey});
    return it != m_->animSlots.end() ? it->second : ScriptAnimSlot{};
}

std::string WEScriptRuntime::evalScript(const std::string& src) {
    @autoreleasepool {
        [m_->bridge.exceptions removeAllObjects];
        JSValue* r = [m_->ctx() evaluateScript:[NSString stringWithUTF8String:src.c_str()]];
        if (m_->bridge.exceptions.count) return std::string("EXC: ") + ([m_->bridge.exceptions.firstObject UTF8String] ?: "?");
        return (r && ![r isUndefined] && ![r isNull]) ? std::string([[r toString] UTF8String] ?: "") : std::string();
    }
}

void WEScriptRuntime::setBoundValue(int objId, const std::string& propName, const ScriptValue& v,
                                    int effectInstanceId) {
    m_->boundValues[svKey(objId, effectInstanceId, propName)] = v;
}

bool WEScriptRuntime::getReturnValue(int objId, const std::string& propName, ScriptValue* out,
                                     int effectInstanceId) const {
    if (jsPreparedReadbackEnabled() && effectInstanceId == -1) {
        if (const auto info = builtinReturnInfo(propName)) {
            if (objId < 0 || objId >= static_cast<int>(m_->objectReturns.size())) return false;
            const ScriptObjectReturnCache& cache = m_->objectReturns[objId];
            if (!(cache.mask & info->field)) return false;
            if (out) *out = cache.values[info->index];
            return true;
        }
    }
    auto it = m_->returns.find(svKey(objId, effectInstanceId, propName));
    if (it == m_->returns.end()) return false;
    if (out) *out = it->second;
    return true;
}

uint32_t WEScriptRuntime::objectReturnMask(int objId) const {
    if (!jsPreparedReadbackEnabled()) return ~0u;
    if (objId < 0 || objId >= static_cast<int>(m_->objectReturns.size())) return 0;
    return m_->objectReturns[objId].mask;
}

const ScriptObjectState& WEScriptRuntime::objectState(int objId) const { return m_->objects.at(objId); }
int WEScriptRuntime::objectCount() const { return (int)m_->objects.size(); }
std::vector<ScriptDynamicLayerState> WEScriptRuntime::dynamicLayerStates() const {
    std::vector<ScriptDynamicLayerState> out;
    out.reserve(m_->dynamicLayers.size());
    for (size_t metaIndex : m_->liveDynamicLayerIndicesSorted()) {
        const DynamicLayerMeta& meta = m_->dynamicLayers[metaIndex];
        if (meta.destroyed) continue;
        if (meta.objId < 0 || meta.objId >= (int)m_->objects.size()) continue;
        const ScriptObjectState& st = m_->objects[meta.objId];
        ScriptDynamicLayerState layer;
        layer.objId = meta.objId;
        layer.image = meta.image;
        layer.name = st.name;
        layer.origin = st.origin;
        layer.scale = st.scale;
        layer.size = st.size;
        layer.color = st.color;
        layer.alpha = st.alpha;
        layer.visible = st.visible;
        layer.hasSortOrder = meta.hasSortOrder;
        layer.sortOrder = meta.sortOrder;
        out.push_back(std::move(layer));
    }
    return out;
}
int WEScriptRuntime::loadedScriptCount() const { return (int)m_->scripts.size(); }
int WEScriptRuntime::parseErrorCount() const { return m_->parseErrors; }
int WEScriptRuntime::runErrorCount() const { return m_->runErrors; }
const std::vector<std::string>& WEScriptRuntime::errors() const { return m_->errs; }

std::string WEScriptRuntime::apiHitReport(int topN) const {
    @autoreleasepool {
        std::map<std::string, int> merged = m_->hostHits;
        JSValue* hits = m_->ctx()[@"__hits"];
        NSDictionary* hd = [hits toDictionary];
        for (NSString* k in hd) merged[k.UTF8String ?: "?"] += [hd[k] intValue];
        std::vector<std::pair<std::string, int>> v(merged.begin(), merged.end());
        std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second > b.second; });
        std::string out;
        int n = 0;
        for (auto& p : v) {
            if (n++ >= topN) break;
            out += "  " + std::to_string(p.second) + "  " + p.first + "\n";
        }
        return out;
    }
}

} // namespace SceneRuntime
