#include "WEEffectAlphaDomainRewrites.h"

#include "ShaderStringUtils.h"

namespace Metal {
namespace {

void rewriteStraightImageEffectSource(std::string& src) {
    replaceAll(src,
               "\tvec4 color = texSample2D(g_Texture0, v_TexCoord.xy);",
               "\tvec4 weImageSource = texSample2D(g_Texture0, v_TexCoord.xy);\n"
               "\tvec4 color = weImageSource;\n"
               "#if (WE_PREMUL && WE_STRAIGHT_EFFECT_SOURCE) || WE_SOURCE_TEXTURE_PREMUL\n"
               "\tif (weImageSource.a > 0.00001) {\n"
               "\t\tcolor.rgb = weImageSource.rgb / weImageSource.a;\n"
               "\t} else {\n"
               "\t\tvec2 weTexel = 1.0 / vec2(textureSize(g_Texture0, 0));\n"
               "\t\tvec4 weBleed = texSample2D(g_Texture0, v_TexCoord.xy + vec2(weTexel.x, 0.0));\n"
               "\t\tvec4 weCandidate = texSample2D(g_Texture0, v_TexCoord.xy - vec2(weTexel.x, 0.0));\n"
               "\t\tif (weCandidate.a > weBleed.a) weBleed = weCandidate;\n"
               "\t\tweCandidate = texSample2D(g_Texture0, v_TexCoord.xy + vec2(0.0, weTexel.y));\n"
               "\t\tif (weCandidate.a > weBleed.a) weBleed = weCandidate;\n"
               "\t\tweCandidate = texSample2D(g_Texture0, v_TexCoord.xy - vec2(0.0, weTexel.y));\n"
               "\t\tif (weCandidate.a > weBleed.a) weBleed = weCandidate;\n"
               "\t\tcolor.rgb = (weBleed.a > 0.00001) ? (weBleed.rgb / weBleed.a) : vec3(0.0);\n"
               "\t}\n"
               "#endif");
    replaceAll(src,
               "\tvec4 color = texSample2D(g_Texture0, v_TexCoord.xy) * g_Color4;",
               "\tvec4 weImageSource = texSample2D(g_Texture0, v_TexCoord.xy);\n"
               "\tvec4 color = weImageSource * g_Color4;\n"
               "#if (WE_PREMUL && WE_STRAIGHT_EFFECT_SOURCE) || WE_SOURCE_TEXTURE_PREMUL\n"
               "\tif (weImageSource.a > 0.00001) {\n"
               "\t\tcolor.rgb = (weImageSource.rgb / weImageSource.a) * g_Color4.rgb;\n"
               "\t} else {\n"
               "\t\tvec2 weTexel = 1.0 / vec2(textureSize(g_Texture0, 0));\n"
               "\t\tvec4 weBleed = texSample2D(g_Texture0, v_TexCoord.xy + vec2(weTexel.x, 0.0));\n"
               "\t\tvec4 weCandidate = texSample2D(g_Texture0, v_TexCoord.xy - vec2(weTexel.x, 0.0));\n"
               "\t\tif (weCandidate.a > weBleed.a) weBleed = weCandidate;\n"
               "\t\tweCandidate = texSample2D(g_Texture0, v_TexCoord.xy + vec2(0.0, weTexel.y));\n"
               "\t\tif (weCandidate.a > weBleed.a) weBleed = weCandidate;\n"
               "\t\tweCandidate = texSample2D(g_Texture0, v_TexCoord.xy - vec2(0.0, weTexel.y));\n"
               "\t\tif (weCandidate.a > weBleed.a) weBleed = weCandidate;\n"
               "\t\tcolor.rgb = (weBleed.a > 0.00001)\n"
               "\t\t\t? (weBleed.rgb / weBleed.a) * g_Color4.rgb\n"
               "\t\t\t: vec3(0.0);\n"
               "\t}\n"
               "#endif");
}

void rewritePremulPulseColorMath(std::string& src) {
    if (src.find("uniform float g_PulseAmount") == std::string::npos ||
        src.find("uniform vec3 g_TintColor1") == std::string::npos ||
        src.find("PULSECOLOR") == std::string::npos) {
        return;
    }

    replaceAll(src,
               "\tvec4 sample = texSample2D(g_Texture0, v_TexCoord.xy);",
               "\tvec4 sample = texSample2D(g_Texture0, v_TexCoord.xy);\n"
               "#if WE_PREMUL && !WE_PULSE_SOURCE_STRAIGHT\n"
               "\tsample.rgb = (sample.a > 0.00001) ? sample.rgb / sample.a : sample.rgb;\n"
               "#endif");

    replaceAll(src,
               "\tgl_FragColor = vec4(max(CAST3(0), albedo.rgb), albedo.a);",
               "\tgl_FragColor = vec4(max(CAST3(0), albedo.rgb), albedo.a);\n"
               "#if WE_PREMUL\n"
               "\tgl_FragColor.rgb *= gl_FragColor.a;\n"
               "#endif");
}

}  // namespace

void applyEffectAlphaDomainRewrites(std::string& src) {
    rewriteStraightImageEffectSource(src);
    rewritePremulPulseColorMath(src);
}

}  // namespace Metal
