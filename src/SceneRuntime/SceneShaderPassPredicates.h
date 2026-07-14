// SceneShaderPassPredicates.h — shader-name / pass-combo predicates extracted
// from SceneRendererImageObject.mm (mechanical split, no behavior change).
//
// These are pure data predicates over ScenePass (no Metal / Obj-C / SceneRenderer
// coupling), so they live in a plain .cpp translation unit. Originally file-scope
// `static` helpers inside SceneRendererImageObject.mm; promoted to external linkage
// here so the (single) caller TU links against them.
#pragma once

#include <string>

#include "ScenePass.h"

namespace SceneRuntime {

bool shaderNameHasSuffix(const std::string& shaderName, const char* suffix);
bool isAutoSwayShaderName(const std::string& shaderName);
bool isMotionEffectShaderName(const std::string& shaderName, const char* effectName);
bool isPreciseBlurShaderName(const std::string& shaderName);
bool passComboEnabled(const ScenePass& pass, const char* comboName);
int passComboValue(const ScenePass& pass, const char* comboName, int fallback);
bool passLikelyWritesNonReactiveShaderMotion(const ScenePass& pass, bool objectPerspective);

} // namespace SceneRuntime
