#pragma once

// SCENE_PUPPET_SKIN_TRACE debug helpers: the trace target object id and the per-build bone-delta
// L1 statistics. The packed bone matrices are animated_world * inverse(rest_world) — identity at
// rest pose, so the deviation from identity discriminates rest/stale bones from an animated pose
// (a blink dip ⇒ large deviation). Pure; pulled out of SceneRendererImageObject.mm.

#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace SceneRuntime {

// SCENE_PUPPET_SKIN_TRACE=<objId> — per-frame trace of puppet bone-delta stats at skin build time
// plus the composite route taken.
inline int puppetSkinTraceObjectId() {
    static const int id = []() {
        const char* s = ::getenv("SCENE_PUPPET_SKIN_TRACE");
        if (!s || !s[0]) return -1;
        try { return std::stoi(std::string(s)); } catch (...) { return -1; }
    }();
    return id;
}

struct PuppetSkinDeltaStats {
    float identityDeviation = 0.0f;
    float maxAbsTy = 0.0f;
    int maxAbsTyBone = -1;
};

inline PuppetSkinDeltaStats puppetSkinDeltaStats(const std::vector<float>& boneMatrices,
                                                 int boneCount) {
    PuppetSkinDeltaStats st;
    for (int b = 0; b < boneCount; ++b) {
        const float* d = &boneMatrices[(size_t)b * 16u];
        for (int i = 0; i < 16; ++i) {
            const float ident = (i == 0 || i == 5 || i == 10) ? 1.0f : 0.0f;
            st.identityDeviation += std::fabs(d[i] - ident);
        }
        if (std::fabs(d[13]) > st.maxAbsTy) {
            st.maxAbsTy = std::fabs(d[13]);
            st.maxAbsTyBone = b;
        }
    }
    return st;
}

}  // namespace SceneRuntime
