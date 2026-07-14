#include "SceneAnimation.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>

namespace SceneRuntime {

using WallpaperEngine::Data::JSON::JSON;

KeyframeOptions1D parseKeyframeOptions1D(const JSON& animationJson,
                                         bool inheritedStartPaused) {
    KeyframeOptions1D out;
    out.startPaused = inheritedStartPaused;

    const auto optIt = animationJson.find("options");
    if (optIt == animationJson.end() || !optIt->is_object()) {
        return out;
    }

    // Existing object animation parsing treats an explicit options object
    // without mode as non-looping. Keep that behavior while sharing the parser.
    out.loop = false;
    out.mirror = false;
    out.wraploop = true;

    if (const auto it = optIt->find("fps"); it != optIt->end() && it->is_number()) {
        out.fps = std::max(0.01f, it->get<float>());
    }
    if (const auto it = optIt->find("length"); it != optIt->end() && it->is_number()) {
        out.length = std::max(1.0f, it->get<float>());
    }
    if (const auto it = optIt->find("name"); it != optIt->end() && it->is_string()) {
        out.animationName = it->get<std::string>();
    }
    if (const auto it = optIt->find("mode"); it != optIt->end() && it->is_string()) {
        const std::string mode = it->get<std::string>();
        out.loop = (mode == "loop");
        out.mirror = (mode == "mirror");
    }
    if (const auto it = optIt->find("wraploop"); it != optIt->end() && it->is_boolean()) {
        out.wraploop = it->get<bool>();
    }
    if (const auto it = optIt->find("startpaused"); it != optIt->end() && it->is_boolean()) {
        out.startPaused = it->get<bool>();
        out.startPausedSpecified = true;
    }
    if (const auto parentIt = optIt->find("parent");
        parentIt != optIt->end() && parentIt->is_object()) {
        if (const auto keyIt = parentIt->find("key");
            keyIt != parentIt->end() && keyIt->is_string()) {
            out.parentKey = keyIt->get<std::string>();
        }
    }
    if (const auto it = optIt->find("events"); it != optIt->end() && it->is_array() && !it->empty()) {
        out.hasEvents = true;
        out.events.reserve(it->size());
        for (const auto& eventJson : *it) {
            if (!eventJson.is_object()) continue;
            const auto nameIt = eventJson.find("name");
            const auto frameIt = eventJson.find("frame");
            if (nameIt == eventJson.end() || !nameIt->is_string() ||
                frameIt == eventJson.end() || !frameIt->is_number()) {
                continue;
            }
            out.events.push_back(KeyframeEvent1D{
                .frame = frameIt->get<float>(),
                .name = nameIt->get<std::string>(),
            });
        }
        std::sort(out.events.begin(), out.events.end(),
                  [](const auto& a, const auto& b) { return a.frame < b.frame; });
    }
    return out;
}

KeyframeTrack1D parseKeyframeTrack1D(const JSON& animationJson,
                                     const char* channelName,
                                     const KeyframeOptions1D& options) {
    KeyframeTrack1D track;
    track.animationName = options.animationName;
    track.events = options.events;
    track.scriptTaskBindings = options.scriptTaskBindings;
    track.fps = options.fps;
    track.length = options.length;
    track.loop = options.loop;
    track.wraploop = options.wraploop;
    track.mirror = options.mirror;
    track.startPaused = options.startPaused;
    track.startPausedSpecified = options.startPausedSpecified;

    const auto cIt = animationJson.find(channelName);
    if (cIt == animationJson.end() || !cIt->is_array()) {
        return track;
    }

    auto parseHandle = [](const JSON& keyJson, const char* name) {
        KeyframeHandle1D handle;
        const auto hIt = keyJson.find(name);
        if (hIt == keyJson.end() || !hIt->is_object()) {
            return handle;
        }
        handle.enabled = true;
        if (const auto eIt = hIt->find("enabled");
            eIt != hIt->end() && eIt->is_boolean()) {
            handle.enabled = eIt->get<bool>();
        }
        if (!handle.enabled) {
            return handle;
        }
        if (const auto xIt = hIt->find("x"); xIt != hIt->end() && xIt->is_number()) {
            handle.x = xIt->get<float>();
        }
        if (const auto yIt = hIt->find("y"); yIt != hIt->end() && yIt->is_number()) {
            handle.y = yIt->get<float>();
        }
        return handle;
    };

    track.keys.reserve(cIt->size());
    for (const auto& keyJson : *cIt) {
        if (!keyJson.is_object()) continue;
        Keyframe1D key;
        if (const auto fIt = keyJson.find("frame"); fIt != keyJson.end() && fIt->is_number()) {
            key.frame = fIt->get<float>();
        }
        if (const auto vIt = keyJson.find("value"); vIt != keyJson.end() && vIt->is_number()) {
            key.value = vIt->get<float>();
        }
        key.back = parseHandle(keyJson, "back");
        key.front = parseHandle(keyJson, "front");
        if (const auto stepIt = keyJson.find("step");
            stepIt != keyJson.end() && stepIt->is_boolean()) {
            key.step = stepIt->get<bool>();
        }
        track.keys.push_back(key);
    }

    std::sort(track.keys.begin(), track.keys.end(),
              [](const auto& a, const auto& b) { return a.frame < b.frame; });
    return track;
}

bool parseAnimationRelative(const JSON& animationJson, bool defaultValue) {
    if (const auto relIt = animationJson.find("relative");
        relIt != animationJson.end() && relIt->is_boolean()) {
        return relIt->get<bool>();
    }
    return defaultValue;
}

namespace {

struct DispatchedScriptEvent {
    std::string name;
    bool dataTruthy = false;
    bool dataFromSource = false;
};

size_t findMatchingParen(const std::string& text, size_t openPos) {
    if (openPos >= text.size() || text[openPos] != '(') return std::string::npos;
    int depth = 0;
    bool inString = false;
    char stringQuote = '\0';
    bool escaped = false;
    for (size_t i = openPos; i < text.size(); ++i) {
        const char c = text[i];
        if (inString) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == stringQuote) {
                inString = false;
            }
            continue;
        }
        if (c == '\'' || c == '"') {
            inString = true;
            stringQuote = c;
            continue;
        }
        if (c == '(') {
            ++depth;
        } else if (c == ')') {
            --depth;
            if (depth == 0) return i;
        }
    }
    return std::string::npos;
}

size_t findMatchingBrace(const std::string& text, size_t openPos) {
    if (openPos >= text.size() || text[openPos] != '{') return std::string::npos;
    int depth = 0;
    bool inString = false;
    char stringQuote = '\0';
    bool escaped = false;
    for (size_t i = openPos; i < text.size(); ++i) {
        const char c = text[i];
        if (inString) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == stringQuote) {
                inString = false;
            }
            continue;
        }
        if (c == '\'' || c == '"') {
            inString = true;
            stringQuote = c;
            continue;
        }
        if (c == '{') {
            ++depth;
        } else if (c == '}') {
            --depth;
            if (depth == 0) return i;
        }
    }
    return std::string::npos;
}

std::vector<std::string> splitTopLevelArgs(const std::string& args) {
    std::vector<std::string> out;
    size_t start = 0;
    int bracketDepth = 0;
    int parenDepth = 0;
    bool inString = false;
    char stringQuote = '\0';
    bool escaped = false;
    for (size_t i = 0; i < args.size(); ++i) {
        const char c = args[i];
        if (inString) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == stringQuote) {
                inString = false;
            }
            continue;
        }
        if (c == '\'' || c == '"') {
            inString = true;
            stringQuote = c;
            continue;
        }
        if (c == '[') {
            ++bracketDepth;
        } else if (c == ']') {
            --bracketDepth;
        } else if (c == '(') {
            ++parenDepth;
        } else if (c == ')') {
            --parenDepth;
        } else if (c == ',' && bracketDepth == 0 && parenDepth == 0) {
            out.push_back(args.substr(start, i - start));
            start = i + 1;
        }
    }
    out.push_back(args.substr(start));
    return out;
}

std::vector<std::string> collectQuotedStrings(const std::string& text) {
    std::vector<std::string> out;
    for (size_t i = 0; i < text.size();) {
        const char quote = text[i];
        if (quote != '\'' && quote != '"') {
            ++i;
            continue;
        }
        std::string value;
        bool escaped = false;
        size_t j = i + 1;
        for (; j < text.size(); ++j) {
            const char c = text[j];
            if (escaped) {
                value.push_back(c);
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == quote) {
                break;
            } else {
                value.push_back(c);
            }
        }
        if (j < text.size() && text[j] == quote) {
            out.push_back(std::move(value));
            i = j + 1;
        } else {
            break;
        }
    }
    return out;
}

std::string compactScriptFragment(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (char c : text) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            out.push_back(c);
        }
    }
    return out;
}

bool scriptFragmentRequiresTruthyEventData(const std::string& text) {
    if (text.find("event.data") == std::string::npos) return false;
    const std::string compact = compactScriptFragment(text);
    return compact.find("if(event.data)") != std::string::npos ||
           compact.find("if(event&&event.data)") != std::string::npos ||
           compact.find("event.data&&") != std::string::npos;
}

bool scriptArgumentIsTruthyEventData(const std::string& text) {
    const std::string compact = compactScriptFragment(text);
    return compact == "true" ||
           compact == "1" ||
           compact == "updateCover" ||
           compact == "shared.updateCover";
}

bool scriptArgumentIsSourceEventData(const std::string& text) {
    return compactScriptFragment(text) == "event.data";
}

bool isJsIdentifierChar(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '$';
}

std::vector<std::string> deferredTruthyLatchNames(const std::string& compact) {
    std::vector<std::string> out;
    auto appendLatch = [&](const std::string& name) {
        if (name.empty()) return;
        const std::string token = "shared." + name;
        if (compact.find(token + "=true") == std::string::npos ||
            compact.find(token + "=false") == std::string::npos) {
            return;
        }
        if (std::find(out.begin(), out.end(), name) == out.end()) {
            out.push_back(name);
        }
    };

    auto scanAfter = [&](const std::string& needle) {
        size_t searchPos = 0;
        while (true) {
            const size_t pos = compact.find(needle, searchPos);
            if (pos == std::string::npos) break;
            size_t nameStart = pos + needle.size();
            size_t nameEnd = nameStart;
            while (nameEnd < compact.size() && isJsIdentifierChar(compact[nameEnd])) {
                ++nameEnd;
            }
            appendLatch(compact.substr(nameStart, nameEnd - nameStart));
            searchPos = nameEnd;
        }
    };
    scanAfter("event.data||shared.");

    size_t searchPos = 0;
    while (true) {
        const size_t pos = compact.find("shared.", searchPos);
        if (pos == std::string::npos) break;
        size_t nameStart = pos + 7;
        size_t nameEnd = nameStart;
        while (nameEnd < compact.size() && isJsIdentifierChar(compact[nameEnd])) {
            ++nameEnd;
        }
        if (compact.compare(nameEnd, 12, "||event.data") == 0) {
            appendLatch(compact.substr(nameStart, nameEnd - nameStart));
        }
        searchPos = nameEnd;
    }

    return out;
}

std::unordered_set<std::string> parseDeferredTruthyListenerEvents(const std::string& script) {
    std::unordered_set<std::string> out;
    size_t searchPos = 0;
    while (true) {
        const size_t listenerPos = script.find(".registerListener", searchPos);
        if (listenerPos == std::string::npos) break;
        searchPos = listenerPos + 17;

        const size_t openPos = script.find('(', listenerPos);
        if (openPos == std::string::npos) continue;
        const size_t closePos = findMatchingParen(script, openPos);
        if (closePos == std::string::npos) continue;

        const auto parts = splitTopLevelArgs(script.substr(openPos + 1, closePos - openPos - 1));
        if (parts.size() < 3) continue;
        auto sourceEvents = collectQuotedStrings(parts[0]);
        if (sourceEvents.empty()) continue;

        const std::string compact = compactScriptFragment(parts[2]);
        if (compact.find("event.interruptDispatch()") == std::string::npos ||
            compact.find("event.data=true") == std::string::npos ||
            compact.find("event.data") == std::string::npos ||
            compact.find("shared.") == std::string::npos) {
            continue;
        }
        if (deferredTruthyLatchNames(compact).empty()) continue;

        for (const auto& event : sourceEvents) {
            out.insert(event);
        }
    }
    return out;
}

std::vector<DispatchedScriptEvent> dispatchEventsInScriptFragment(const std::string& text) {
    std::vector<DispatchedScriptEvent> out;
    size_t searchPos = 0;
    while (true) {
        const size_t dispatchPos = text.find("dispatchEventToAll", searchPos);
        if (dispatchPos == std::string::npos) break;
        searchPos = dispatchPos + 18;

        const size_t eventCtorPos = text.find("new shared.Event", dispatchPos);
        if (eventCtorPos == std::string::npos) continue;
        const size_t openPos = text.find('(', eventCtorPos);
        if (openPos == std::string::npos) continue;
        const size_t closePos = findMatchingParen(text, openPos);
        if (closePos == std::string::npos) continue;
        const auto parts = splitTopLevelArgs(text.substr(openPos + 1, closePos - openPos - 1));
        if (parts.empty()) continue;
        auto events = collectQuotedStrings(parts[0]);
        if (!events.empty()) {
            out.push_back(DispatchedScriptEvent{
                .name = std::move(events.front()),
                .dataTruthy = parts.size() >= 2 && scriptArgumentIsTruthyEventData(parts[1]),
                .dataFromSource = parts.size() >= 2 && scriptArgumentIsSourceEventData(parts[1]),
            });
        }
    }
    return out;
}

std::unordered_map<std::string, std::vector<DispatchedScriptEvent>>
parseDispatchingFunctionEvents(const std::string& script) {
    std::unordered_map<std::string, std::vector<DispatchedScriptEvent>> out;
    size_t searchPos = 0;
    while (true) {
        const size_t functionPos = script.find("function", searchPos);
        if (functionPos == std::string::npos) break;
        searchPos = functionPos + 8;

        if (functionPos > 0 && isJsIdentifierChar(script[functionPos - 1])) continue;
        size_t nameStart = functionPos + 8;
        while (nameStart < script.size() &&
               std::isspace(static_cast<unsigned char>(script[nameStart]))) {
            ++nameStart;
        }
        if (nameStart >= script.size() || !isJsIdentifierChar(script[nameStart])) continue;
        size_t nameEnd = nameStart + 1;
        while (nameEnd < script.size() && isJsIdentifierChar(script[nameEnd])) {
            ++nameEnd;
        }
        std::string name = script.substr(nameStart, nameEnd - nameStart);

        size_t openParen = nameEnd;
        while (openParen < script.size() &&
               std::isspace(static_cast<unsigned char>(script[openParen]))) {
            ++openParen;
        }
        if (openParen >= script.size() || script[openParen] != '(') continue;
        const size_t closeParen = findMatchingParen(script, openParen);
        if (closeParen == std::string::npos) continue;
        size_t openBrace = closeParen + 1;
        while (openBrace < script.size() &&
               std::isspace(static_cast<unsigned char>(script[openBrace]))) {
            ++openBrace;
        }
        if (openBrace >= script.size() || script[openBrace] != '{') continue;
        const size_t closeBrace = findMatchingBrace(script, openBrace);
        if (closeBrace == std::string::npos) continue;
        searchPos = closeBrace + 1;

        auto events = dispatchEventsInScriptFragment(
            script.substr(openBrace + 1, closeBrace - openBrace - 1));
        if (!events.empty()) {
            out.emplace(std::move(name), std::move(events));
        }
    }
    return out;
}

std::optional<std::string> exportedFunctionBody(const std::string& script,
                                                const std::string& functionName) {
    const std::string needle = "export function " + functionName;
    size_t searchPos = 0;
    while (true) {
        const size_t functionPos = script.find(needle, searchPos);
        if (functionPos == std::string::npos) return std::nullopt;
        searchPos = functionPos + needle.size();
        if (searchPos < script.size() && isJsIdentifierChar(script[searchPos])) {
            continue;
        }

        const size_t openParen = script.find('(', searchPos);
        if (openParen == std::string::npos) return std::nullopt;
        const size_t closeParen = findMatchingParen(script, openParen);
        if (closeParen == std::string::npos) return std::nullopt;

        const size_t openBrace = script.find('{', closeParen);
        if (openBrace == std::string::npos) return std::nullopt;
        const size_t closeBrace = findMatchingBrace(script, openBrace);
        if (closeBrace == std::string::npos) return std::nullopt;
        return script.substr(openBrace + 1, closeBrace - openBrace - 1);
    }
}

bool callbackCallsFunction(const std::string& callback, const std::string& name) {
    size_t searchPos = 0;
    const std::string needle = name + "(";
    while (true) {
        const size_t pos = callback.find(needle, searchPos);
        if (pos == std::string::npos) return false;
        searchPos = pos + needle.size();
        if (pos > 0 && isJsIdentifierChar(callback[pos - 1])) continue;
        return true;
    }
}

void appendScriptEventForward(std::vector<ScriptEventForward>& out,
                              const std::string& sourceEvent,
                              const std::string& emittedEvent,
                              bool emittedDataTruthy,
                              bool emittedDataFromSource,
                              bool emittedDataWhenMediaActive) {
    if (sourceEvent.empty() || emittedEvent.empty()) return;
    for (auto& existing : out) {
        if (existing.sourceEvent == sourceEvent && existing.emittedEvent == emittedEvent) {
            existing.emittedDataTruthy = existing.emittedDataTruthy || emittedDataTruthy;
            existing.emittedDataFromSource = existing.emittedDataFromSource || emittedDataFromSource;
            existing.emittedDataWhenMediaActive =
                existing.emittedDataWhenMediaActive || emittedDataWhenMediaActive;
            return;
        }
    }
    out.push_back(ScriptEventForward{
        .sourceEvent = sourceEvent,
        .emittedEvent = emittedEvent,
        .emittedDataTruthy = emittedDataTruthy,
        .emittedDataFromSource = emittedDataFromSource,
        .emittedDataWhenMediaActive = emittedDataWhenMediaActive,
    });
}

void appendEmittedScriptEvents(std::unordered_map<std::string, DispatchedScriptEvent>& emitted,
                               const std::vector<DispatchedScriptEvent>& events) {
    for (const auto& event : events) {
        auto& aggregate = emitted[event.name];
        aggregate.name = event.name;
        aggregate.dataTruthy = aggregate.dataTruthy || event.dataTruthy;
        aggregate.dataFromSource = aggregate.dataFromSource || event.dataFromSource;
    }
}

void appendScriptEventForwardsFromCallback(
    std::vector<ScriptEventForward>& out,
    const std::string& sourceEvent,
    const std::string& callback,
    const std::unordered_map<std::string, std::vector<DispatchedScriptEvent>>& functionEvents,
    const std::unordered_set<std::string>& deferredTruthyEvents) {
    std::unordered_map<std::string, DispatchedScriptEvent> emitted;
    appendEmittedScriptEvents(emitted, dispatchEventsInScriptFragment(callback));
    for (const auto& [functionName, events] : functionEvents) {
        if (!callbackCallsFunction(callback, functionName)) continue;
        appendEmittedScriptEvents(emitted, events);
    }
    for (const auto& [eventName, event] : emitted) {
        appendScriptEventForward(out,
                                 sourceEvent,
                                 eventName,
                                 event.dataTruthy,
                                 event.dataFromSource,
                                 deferredTruthyEvents.find(eventName) != deferredTruthyEvents.end());
    }
}

void appendExportedMediaCallbackForwards(
    std::vector<ScriptEventForward>& out,
    const std::string& script,
    const std::unordered_map<std::string, std::vector<DispatchedScriptEvent>>& functionEvents,
    const std::unordered_set<std::string>& deferredTruthyEvents) {
    static const char* kMediaCallbacks[] = {
        "mediaThumbnailChanged",
        "mediaPropertiesChanged",
        "mediaPlaybackChanged",
        "mediaTimelineChanged",
    };

    for (const char* callbackName : kMediaCallbacks) {
        const auto body = exportedFunctionBody(script, callbackName);
        if (!body) continue;
        appendScriptEventForwardsFromCallback(out,
                                              callbackName,
                                              *body,
                                              functionEvents,
                                              deferredTruthyEvents);
    }
}

std::optional<float> parseFloatLiteral(std::string text) {
    auto isSpace = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!text.empty() && isSpace(static_cast<unsigned char>(text.front()))) {
        text.erase(text.begin());
    }
    while (!text.empty() && isSpace(static_cast<unsigned char>(text.back()))) {
        text.pop_back();
    }
    if (text.empty()) return std::nullopt;
    char* endPtr = nullptr;
    const float value = std::strtof(text.c_str(), &endPtr);
    if (endPtr == text.c_str()) return std::nullopt;
    while (endPtr && *endPtr != '\0') {
        if (!isSpace(static_cast<unsigned char>(*endPtr))) return std::nullopt;
        ++endPtr;
    }
    if (!std::isfinite(value)) return std::nullopt;
    return value;
}

std::optional<bool> parseBoolLiteral(std::string text) {
    auto isSpace = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!text.empty() && isSpace(static_cast<unsigned char>(text.front()))) {
        text.erase(text.begin());
    }
    while (!text.empty() && isSpace(static_cast<unsigned char>(text.back()))) {
        text.pop_back();
    }
    if (text == "true") return true;
    if (text == "false") return false;
    return std::nullopt;
}

std::vector<ScriptAnimationTaskBinding> parseScriptAnimationTaskBindings(const std::string& script) {
    std::vector<ScriptAnimationTaskBinding> out;
    size_t searchPos = 0;
    while (true) {
        const size_t addTaskPos = script.find(".addTask", searchPos);
        if (addTaskPos == std::string::npos) break;
        searchPos = addTaskPos + 8;

        const size_t sharedPos = script.rfind("shared.", addTaskPos);
        if (sharedPos == std::string::npos) continue;
        const size_t taskNameStart = sharedPos + 7;
        if (taskNameStart >= addTaskPos) continue;
        const std::string taskListName = script.substr(taskNameStart, addTaskPos - taskNameStart);
        if (taskListName.empty()) continue;

        const size_t openPos = script.find('(', addTaskPos);
        if (openPos == std::string::npos) continue;
        const size_t closePos = findMatchingParen(script, openPos);
        if (closePos == std::string::npos) continue;

        const std::string args = script.substr(openPos + 1, closePos - openPos - 1);
        const auto parts = splitTopLevelArgs(args);
        if (parts.size() < 2) continue;

        auto startEvents = collectQuotedStrings(parts[1]);
        if (startEvents.empty()) continue;
        float rate = 1.0f;
        if (parts.size() >= 4) {
            rate = parseFloatLiteral(parts[3]).value_or(rate);
        }
        out.push_back(ScriptAnimationTaskBinding{
            .taskListName = taskListName,
            .startEvents = std::move(startEvents),
            .rate = rate,
            .backwardTaskList = !taskListName.empty() && taskListName.back() == 'B',
            .requiresTruthyEventData = false,
        });
    }

    searchPos = 0;
    while (true) {
        const size_t listenerPos = script.find(".registerListener", searchPos);
        if (listenerPos == std::string::npos) break;
        searchPos = listenerPos + 17;

        const size_t openPos = script.find('(', listenerPos);
        if (openPos == std::string::npos) continue;
        const size_t closePos = findMatchingParen(script, openPos);
        if (closePos == std::string::npos) continue;

        const auto parts = splitTopLevelArgs(script.substr(openPos + 1, closePos - openPos - 1));
        if (parts.size() < 3) continue;

        auto startEvents = collectQuotedStrings(parts[0]);
        if (startEvents.empty()) continue;

        const std::string& callback = parts[2];
        const bool startsForward = callback.find(".forward(") != std::string::npos;
        const bool startsBackward = callback.find(".backward(") != std::string::npos;
        if (!startsForward && !startsBackward) continue;

        out.push_back(ScriptAnimationTaskBinding{
            .taskListName = "eventDispatcher",
            .startEvents = std::move(startEvents),
            .rate = 1.0f,
            .backwardTaskList = startsBackward && !startsForward,
            .requiresTruthyEventData = scriptFragmentRequiresTruthyEventData(callback),
        });
    }
    return out;
}

} // namespace

std::vector<ScriptTaskListEndEvent> parseScriptTaskListEndEvents(const std::string& script) {
    std::vector<ScriptTaskListEndEvent> out;
    size_t searchPos = 0;
    while (true) {
        const size_t classPos = script.find("new shared.CAniTaskListClass", searchPos);
        if (classPos == std::string::npos) break;
        searchPos = classPos + 28;

        const size_t sharedPos = script.rfind("shared.", classPos);
        if (sharedPos == std::string::npos) continue;
        const size_t taskNameStart = sharedPos + 7;
        const size_t eqPos = script.find('=', taskNameStart);
        if (eqPos == std::string::npos || eqPos > classPos) continue;

        std::string taskListName = script.substr(taskNameStart, eqPos - taskNameStart);
        while (!taskListName.empty() &&
               std::isspace(static_cast<unsigned char>(taskListName.back()))) {
            taskListName.pop_back();
        }
        if (taskListName.empty()) continue;

        const size_t openPos = script.find('(', classPos);
        if (openPos == std::string::npos) continue;
        const size_t closePos = findMatchingParen(script, openPos);
        if (closePos == std::string::npos) continue;

        const auto parts = splitTopLevelArgs(script.substr(openPos + 1, closePos - openPos - 1));
        if (parts.size() < 3) continue;
        auto events = collectQuotedStrings(parts[2]);
        if (events.empty()) continue;

        out.push_back(ScriptTaskListEndEvent{
            .taskListName = std::move(taskListName),
            .eventName = std::move(events.front()),
            .backwardMode = parseBoolLiteral(parts[1]).value_or(false),
        });
    }
    return out;
}

std::vector<ScriptEventForward> parseScriptEventForwards(const std::string& script) {
    std::vector<ScriptEventForward> out;
    const auto functionEvents = parseDispatchingFunctionEvents(script);
    const auto deferredTruthyEvents = parseDeferredTruthyListenerEvents(script);
    appendExportedMediaCallbackForwards(out, script, functionEvents, deferredTruthyEvents);
    size_t searchPos = 0;
    while (true) {
        const size_t listenerPos = script.find(".registerListener", searchPos);
        if (listenerPos == std::string::npos) break;
        searchPos = listenerPos + 17;

        const size_t openPos = script.find('(', listenerPos);
        if (openPos == std::string::npos) continue;
        const size_t closePos = findMatchingParen(script, openPos);
        if (closePos == std::string::npos) continue;

        const auto parts = splitTopLevelArgs(script.substr(openPos + 1, closePos - openPos - 1));
        if (parts.size() < 3) continue;
        auto sourceEvents = collectQuotedStrings(parts[0]);
        if (sourceEvents.empty()) continue;

        const std::string& callback = parts[2];
        appendScriptEventForwardsFromCallback(out,
                                              sourceEvents.front(),
                                              callback,
                                              functionEvents,
                                              deferredTruthyEvents);
    }
    return out;
}

namespace {

void mergeScriptEvent(std::vector<KeyframeEvent1D>& events, KeyframeEvent1D event) {
    if (event.name.empty()) return;
    for (const auto& existing : events) {
        if (existing.name == event.name && std::fabs(existing.frame - event.frame) < 0.0001f) {
            return;
        }
    }
    events.push_back(std::move(event));
}

std::vector<KeyframeEvent1D> parseAnimationEventMapEntries(const std::string& text) {
    std::vector<KeyframeEvent1D> out;
    size_t open = text.find('{');
    size_t close = text.rfind('}');
    if (open == std::string::npos || close == std::string::npos || close <= open) return out;

    size_t entryStart = open + 1;
    int bracketDepth = 0;
    int braceDepth = 0;
    bool inString = false;
    char quote = '\0';
    bool escaped = false;
    auto flushEntry = [&](size_t end) {
        std::string entry = text.substr(entryStart, end - entryStart);
        size_t colon = entry.find(':');
        if (colon == std::string::npos) return;

        size_t frameStart = 0;
        while (frameStart < colon &&
               std::isspace(static_cast<unsigned char>(entry[frameStart]))) {
            ++frameStart;
        }
        size_t frameEnd = frameStart;
        while (frameEnd < colon &&
               (std::isdigit(static_cast<unsigned char>(entry[frameEnd])) ||
                entry[frameEnd] == '.' || entry[frameEnd] == '-' || entry[frameEnd] == '+')) {
            ++frameEnd;
        }
        if (frameEnd == frameStart) return;

        char* endPtr = nullptr;
        const float frame = std::strtof(entry.substr(frameStart, frameEnd - frameStart).c_str(), &endPtr);
        if (endPtr == nullptr || endPtr[0] != '\0' || !std::isfinite(frame)) return;

        const std::string value = entry.substr(colon + 1);
        for (auto& name : collectQuotedStrings(value)) {
            mergeScriptEvent(out, KeyframeEvent1D{.frame = frame, .name = std::move(name)});
        }
    };

    for (size_t i = open + 1; i <= close; ++i) {
        const char c = text[i];
        if (inString) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == quote) {
                inString = false;
            }
            continue;
        }
        if (c == '\'' || c == '"') {
            inString = true;
            quote = c;
            continue;
        }
        if (c == '[') ++bracketDepth;
        else if (c == ']') --bracketDepth;
        else if (c == '{') ++braceDepth;
        else if (c == '}') --braceDepth;

        const bool atEntryEnd =
            (c == ',' && bracketDepth == 0 && braceDepth == 0) || i == close;
        if (!atEntryEnd) continue;

        flushEntry(i);
        entryStart = i + 1;
    }

    return out;
}

std::vector<KeyframeEvent1D> parseScriptAnimationEvents(const std::string& script) {
    std::vector<KeyframeEvent1D> out;
    size_t searchPos = 0;
    while (true) {
        const size_t classPos = script.find("CAniClass", searchPos);
        if (classPos == std::string::npos) break;
        searchPos = classPos + 9;

        const size_t openPos = script.find('(', classPos);
        if (openPos == std::string::npos) continue;
        const size_t closePos = findMatchingParen(script, openPos);
        if (closePos == std::string::npos) continue;

        const auto parts = splitTopLevelArgs(script.substr(openPos + 1, closePos - openPos - 1));
        if (parts.size() < 2) continue;
        for (auto& event : parseAnimationEventMapEntries(parts[1])) {
            mergeScriptEvent(out, std::move(event));
        }
    }
    std::sort(out.begin(), out.end(),
              [](const auto& a, const auto& b) {
                  if (std::fabs(a.frame - b.frame) > 0.0001f) return a.frame < b.frame;
                  return a.name < b.name;
              });
    return out;
}

bool isScriptSchedulerDrivenAnimation(const std::string& script) {
    if (script.empty()) return false;

    // WE exports script-controlled component timelines as ordinary keyframe
    // animations plus an event map.  The script then wraps that animation in a
    // ContinuousAnimation/CAniClass object and starts it from an event
    // dispatcher or AnimationTaskList.  Without that JS scheduler, sampling the
    // track by global scene time jumps straight to an arbitrary/final state.
    const bool wrapsCurrentAnimation =
        script.find("CAniClass") != std::string::npos ||
        script.find("thisObject.getAnimation()") != std::string::npos;
    const bool registersStartTrigger =
        script.find(".addTask(") != std::string::npos ||
        script.find("registerListener(") != std::string::npos ||
        script.find(".forward(") != std::string::npos ||
        script.find(".backward(") != std::string::npos;
    return wrapsCurrentAnimation && registersStartTrigger;
}

} // namespace

void applyScriptSchedulerInitialPause(KeyframeOptions1D& options,
                                      const JSON& animatedPropertyJson) {
    if (options.loop || options.mirror) {
        return;
    }
    const auto scriptIt = animatedPropertyJson.find("script");
    if (scriptIt == animatedPropertyJson.end() || !scriptIt->is_string()) {
        return;
    }
    const std::string script = scriptIt->get<std::string>();
    if (!isScriptSchedulerDrivenAnimation(script)) {
        return;
    }
    for (auto& event : parseScriptAnimationEvents(script)) {
        mergeScriptEvent(options.events, std::move(event));
    }
    if (options.events.empty()) {
        return;
    }
    options.hasEvents = true;
    std::sort(options.events.begin(), options.events.end(),
              [](const auto& a, const auto& b) {
                  if (std::fabs(a.frame - b.frame) > 0.0001f) return a.frame < b.frame;
                  return a.name < b.name;
              });
    options.scriptTaskBindings = parseScriptAnimationTaskBindings(script);
    if (options.startPausedSpecified) {
        return;
    }
    // WE's CAniClass/EventDispatcher scripts keep these single-shot tracks idle
    // until a script event starts them.  We do not execute that scheduler yet, so
    // the closest structural fallback is the hidden/initial keyframe.
    options.startPaused = true;
}

namespace {

float normalizeTrackFrame(const KeyframeTrack1D& track, float frame) {
    if (track.mirror && track.length > 0.0f) {
        const float period = 2.0f * track.length;
        float wrapped = std::fmod(frame, period);
        if (wrapped < 0.0f) wrapped += period;
        return (wrapped > track.length) ? (period - wrapped) : wrapped;
    }
    if (track.loop && track.length > 0.0f) {
        float wrapped = std::fmod(frame, track.length);
        if (wrapped < 0.0f) wrapped += track.length;
        return wrapped;
    }
    return frame;
}

float cubicBezier(float p0, float p1, float p2, float p3, float t) {
    const float u = 1.0f - t;
    return (u * u * u * p0) +
           (3.0f * u * u * t * p1) +
           (3.0f * u * t * t * p2) +
           (t * t * t * p3);
}

float sampleKeyframeSegment(const Keyframe1D& left,
                            const Keyframe1D& right,
                            float frame,
                            float rightFrame) {
    if (left.step) {
        return left.value;
    }

    const float span = rightFrame - left.frame;
    if (span <= 0.0f) {
        return right.value;
    }
    const float linearT = std::clamp((frame - left.frame) / span, 0.0f, 1.0f);
    if (!left.front.enabled && !right.back.enabled) {
        return left.value + (right.value - left.value) * linearT;
    }

    const float valueSpan = right.value - left.value;
    const float x0 = left.frame;
    const float y0 = left.value;
    const float x3 = rightFrame;
    const float y3 = right.value;
    const float rawX1 = left.front.enabled ? (left.frame + left.front.x) : (x0 + span / 3.0f);
    const float y1 = left.front.enabled ? (left.value + left.front.y) : (y0 + valueSpan / 3.0f);
    const float rawX2 = right.back.enabled ? (rightFrame + right.back.x) : (x0 + (2.0f * span) / 3.0f);
    const float y2 = right.back.enabled ? (right.value + right.back.y) : (y0 + (2.0f * valueSpan) / 3.0f);
    const float x1 = std::clamp(rawX1, x0, x3);
    const float x2 = std::clamp(rawX2, x1, x3);

    float lo = 0.0f;
    float hi = 1.0f;
    for (int i = 0; i < 18; ++i) {
        const float t = (lo + hi) * 0.5f;
        const float x = cubicBezier(x0, x1, x2, x3, t);
        if (x < frame) {
            lo = t;
        } else {
            hi = t;
        }
    }
    return cubicBezier(y0, y1, y2, y3, (lo + hi) * 0.5f);
}

} // namespace

float sampleKeyframeTrackAtFrame(const KeyframeTrack1D& track, float frame) {
    if (track.keys.empty()) return 0.0f;
    frame = normalizeTrackFrame(track, frame);

    const auto& first = track.keys.front();
    const auto& last = track.keys.back();
    if (frame <= first.frame) {
        if (!(track.loop && track.wraploop)) return first.value;
        const float segmentLength = (track.length - last.frame) + first.frame;
        if (segmentLength <= 0.0f) return first.value;
        return sampleKeyframeSegment(last, first, frame + track.length, first.frame + track.length);
    }
    if (frame >= last.frame) {
        if (!(track.loop && track.wraploop)) return last.value;
        const float segmentLength = (track.length - last.frame) + first.frame;
        if (segmentLength <= 0.0f) return last.value;
        return sampleKeyframeSegment(last, first, frame, first.frame + track.length);
    }

    for (size_t i = 1; i < track.keys.size(); ++i) {
        if (frame <= track.keys[i].frame) {
            const auto& a = track.keys[i - 1];
            const auto& b = track.keys[i];
            const float segmentLength = b.frame - a.frame;
            if (segmentLength <= 0.0f) return b.value;
            return sampleKeyframeSegment(a, b, frame, b.frame);
        }
    }

    return last.value;
}

float sampleKeyframeTrack1D(const KeyframeTrack1D& track, float timeSeconds) {
    if (track.keys.empty()) return 0.0f;
    if (track.startPaused) return track.keys.front().value;
    return sampleKeyframeTrackAtFrame(track, timeSeconds * track.fps);
}

std::optional<float> keyframeEventFrame(const KeyframeTrack1D& track,
                                        const std::string& eventName) {
    if (eventName.empty()) return std::nullopt;
    for (const auto& event : track.events) {
        if (event.name == eventName) return event.frame;
    }
    return std::nullopt;
}

} // namespace SceneRuntime
