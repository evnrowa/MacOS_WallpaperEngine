#include "WEScriptHostTransform.h"

#include <cmath>

namespace SceneRuntime {
namespace {

ScriptMat4 identityMat4() {
    return ScriptMat4{1, 0, 0, 0,
                      0, 1, 0, 0,
                      0, 0, 1, 0,
                      0, 0, 0, 1};
}

ScriptMat4 multiplyMat4(const ScriptMat4& a, const ScriptMat4& b) {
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

double scriptAngleRadians(double angle) {
    if (!std::isfinite(angle)) return 0.0;
    constexpr double kPi = 3.14159265358979323846;
    return angle * kPi / 180.0;
}

ScriptMat4 translationMat4(const ScriptVec3& v) {
    ScriptMat4 m = identityMat4();
    m[12] = v.x;
    m[13] = v.y;
    m[14] = v.z;
    return m;
}

ScriptMat4 scaleMat4(const ScriptVec3& v) {
    ScriptMat4 m = identityMat4();
    m[0] = v.x;
    m[5] = v.y;
    m[10] = v.z;
    return m;
}

ScriptMat4 rotateXMat4(double angle) {
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    ScriptMat4 m = identityMat4();
    m[5] = c;
    m[6] = s;
    m[9] = -s;
    m[10] = c;
    return m;
}

ScriptMat4 rotateYMat4(double angle) {
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    ScriptMat4 m = identityMat4();
    m[0] = c;
    m[2] = -s;
    m[8] = s;
    m[10] = c;
    return m;
}

ScriptMat4 rotateZMat4(double angle) {
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    ScriptMat4 m = identityMat4();
    m[0] = c;
    m[1] = s;
    m[4] = -s;
    m[5] = c;
    return m;
}

ScriptMat4 localObjectMat4(const ScriptObjectState& s) {
    ScriptMat4 m = translationMat4(s.origin);
    m = multiplyMat4(m, rotateZMat4(scriptAngleRadians(s.angles.z)));
    m = multiplyMat4(m, rotateYMat4(scriptAngleRadians(s.angles.y)));
    m = multiplyMat4(m, rotateXMat4(scriptAngleRadians(s.angles.x)));
    m = multiplyMat4(m, scaleMat4(s.scale));
    return m;
}

ScriptMat4 objectWorldMat4(const std::vector<ScriptObjectState>& objects, int objId, int depth) {
    if (objId < 0 || objId >= static_cast<int>(objects.size()) || depth > 64) {
        return identityMat4();
    }
    const ScriptObjectState& s = objects[objId];
    ScriptMat4 local = localObjectMat4(s);
    if (s.parentObjId < 0 || s.parentObjId >= static_cast<int>(objects.size()) ||
        s.parentObjId == objId) {
        return local;
    }
    return multiplyMat4(objectWorldMat4(objects, s.parentObjId, depth + 1), local);
}

} // namespace

ScriptMat4 scriptObjectWorldMatrix(const std::vector<ScriptObjectState>& objects, int objId) {
    return objectWorldMat4(objects, objId, 0);
}

} // namespace SceneRuntime
