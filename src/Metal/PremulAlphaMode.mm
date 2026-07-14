#include "Metal/PremulAlphaMode.h"

#include <cstdlib>
#include <cstring>
#include <strings.h>

namespace WE {

// Three-way env parse: explicit off (0/false/no/off), explicit on
// (1/true/yes/on), or unset (returns the default).  We ship premul ON
// by default after cross-scene validation (chill_ocean/mumu/flower/
// lost_cat/girl_with_headphone/bluesky) and expose an opt-out.
static bool resolveEnabled(const char* s, bool defaultValue) {
    if (!s || !*s) return defaultValue;
    if (strcasecmp(s, "0") == 0) return false;
    if (strcasecmp(s, "false") == 0) return false;
    if (strcasecmp(s, "no") == 0) return false;
    if (strcasecmp(s, "off") == 0) return false;
    if (strcasecmp(s, "1") == 0) return true;
    if (strcasecmp(s, "true") == 0) return true;
    if (strcasecmp(s, "yes") == 0) return true;
    if (strcasecmp(s, "on") == 0) return true;
    return defaultValue;
}

bool premulAlphaEnabled() {
    // Default: ON.  Set SCENE_PREMUL_ALPHA=0 to opt out.
    static const bool kEnabled = resolveEnabled(::getenv("SCENE_PREMUL_ALPHA"), true);
    return kEnabled;
}

} // namespace WE
