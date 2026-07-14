#pragma once

#include <string>

namespace Metal {

void applyPremulAlphaFoldRewrites(std::string& src);
void applyPremulUtilityOutputRewrites(std::string& src, bool isVertex);

// Append `out_FragColor.rgb *= out_FragColor.a` at the end of main() (WE_PREMUL guarded).
void injectFragEndPremul(std::string& src);
// COPYBG passes sampling g_Texture2 need the same epilog fold; no-op unless copyBgEnabled.
void rewriteCopyBgPremulOutput(std::string& src, bool copyBgEnabled);
// Particle frag shaders (v_Color + ConvertTexture0Format) need an epilog premul fold.
void rewriteParticleFragPremulOutput(std::string& src);
// WE_FORCE_PREMUL_OUTPUT path: fold gl_FragColor.rgb by alpha at end of main(), once.
void injectForcedPremulOutput(std::string& src);

// Rewrite shader `X.rgb *= X.a;` idioms to be premul-aware (guarded). preserveDiscardedAlpha
// Multiply keeps the authored multiply for effects that gate+discard alpha (see callers).
void rewritePremultiplyIdioms(std::string& src, bool preserveDiscardedAlphaMultiply);

// Rewrite `mix(BG.rgb, FG.rgb, FG.a)` -> `WE_MIX_OVER(BG.rgb, FG)` (premul-correct over-blend).
void rewriteMixOverPatterns(std::string& src);

} // namespace Metal
