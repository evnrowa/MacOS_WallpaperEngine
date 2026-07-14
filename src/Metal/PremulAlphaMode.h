// Premultiplied-alpha pipeline mode gate.
//
// Enabled by default.  Set SCENE_PREMUL_ALPHA=0 (or =false/no/off) to opt
// back into the legacy straight-alpha path.
//
// When active, the renderer runs end-to-end in premultiplied-alpha space:
//   * TextureLoader keeps the CGContext premul output (skips unpremultiply)
//     and applies an explicit RGB*=A premultiply for .tex raw-pixel and
//     DXT5-decoded paths that come in straight-alpha.
//   * applyBlendMode() uses premul factors:
//       translucent:  One,  1-SrcA    (instead of SrcA, 1-SrcA)
//       additive:     One,  One       (instead of SrcA, One)
//       normal:       One,  Zero      (unchanged)
//   * Shader code is compiled with -DWE_PREMUL=1 and any `color.a *= X`
//     fold becomes `color *= X` so RGB stays in the premul-invariant.
//   * C++ uniform writers that previously folded `c4.w *= objectAlpha` now
//     fold the whole vec4 by objectAlpha.
//
// The flag is read once at process startup and cached. Default is OFF to
// keep existing behavior until the migration is validated.
//
// See memory/session_20260423_colorblend_alpha_fix.md for the motivating
// dark-halo artifact this refactor eliminates.
#pragma once

namespace WE {

// Returns true unless SCENE_PREMUL_ALPHA=0 (or =false, =no, =off).
// Cached across the process lifetime.
bool premulAlphaEnabled();

} // namespace WE
