// TextLayerRenderer: implementation. Owns the font (CGFont/CTFont) + measure caches and the
// CoreText rasterization. Extracted verbatim from SceneRendererImageObject.mm (only the two public
// entry points lost their `static`; everything else is byte-identical). See TextLayerRenderer.h.

#include "TextLayerRenderer.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

#import <Foundation/Foundation.h>
#import <CoreText/CoreText.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include "WallpaperEngine/Assets/AssetLocator.h"
#include "WallpaperEngine/Logging/Log.h"
#include "HashCombine.h"
#include "RuntimeEnvOptions.h"
#include "SceneObject.h"
#include "TextLayerRasterUtils.h"

namespace SceneRuntime {

struct TextFontCacheKey {
    std::string font;
    float pointSize = 0.0f;
    bool operator==(const TextFontCacheKey&) const = default;
};

struct TextFontCacheKeyHash {
    size_t operator()(const TextFontCacheKey& k) const {
        size_t h = 0;
        hashCombineValue(h, k.font);
        hashCombineValue(h, k.pointSize);
        return h;
    }
};

struct TextMeasureCacheKey {
    std::string resolvedText;
    std::string font;
    std::string horizontalAlign;
    float pointSize = 0.0f;
    float padding = 0.0f;
    float effectPaddingX = 0.0f;
    bool limitWidth = false;
    float maxWidth = 0.0f;
    bool limitUseEllipsis = false;
    int blockAlign = 0;
    int maxRows = 0;
    bool opaqueBackground = false;
    bool operator==(const TextMeasureCacheKey&) const = default;
};

struct TextMeasureCacheKeyHash {
    size_t operator()(const TextMeasureCacheKey& k) const {
        size_t h = 0;
        hashCombineValue(h, k.resolvedText);
        hashCombineValue(h, k.font);
        hashCombineValue(h, k.horizontalAlign);
        hashCombineValue(h, k.pointSize);
        hashCombineValue(h, k.padding);
        hashCombineValue(h, k.effectPaddingX);
        hashCombineValue(h, k.limitWidth);
        hashCombineValue(h, k.maxWidth);
        hashCombineValue(h, k.limitUseEllipsis);
        hashCombineValue(h, k.blockAlign);
        hashCombineValue(h, k.maxRows);
        hashCombineValue(h, k.opaqueBackground);
        return h;
    }
};

static std::unordered_map<std::string, CGFontRef> s_textCgFontCache;
static std::unordered_map<TextFontCacheKey, CTFontRef, TextFontCacheKeyHash> s_textFontCache;
static std::unordered_map<TextMeasureCacheKey, TextLayerTextureSize, TextMeasureCacheKeyHash> s_textMeasureCache;
static constexpr size_t kMaxTextMeasureCacheEntries = 4096;

static CGFontRef cachedTextLayerCgFont(WallpaperEngine::Assets::AssetLocator& assets,
                                       const std::string& fontPath) {
    if (fontPath.empty()) return nullptr;
    auto it = s_textCgFontCache.find(fontPath);
    if (it != s_textCgFontCache.end()) return it->second;

    CGFontRef cgFont = nullptr;
    try {
        const std::string bytes = assets.readString(fontPath);
        if (!bytes.empty()) {
            CFDataRef data = CFDataCreate(kCFAllocatorDefault,
                                          reinterpret_cast<const UInt8*>(bytes.data()),
                                          (CFIndex)bytes.size());
            if (data) {
                CGDataProviderRef provider = CGDataProviderCreateWithCFData(data);
                cgFont = provider ? CGFontCreateWithDataProvider(provider) : nullptr;
                if (provider) CGDataProviderRelease(provider);
                CFRelease(data);
            }
        }
    } catch (...) {
    }

    s_textCgFontCache.emplace(fontPath, cgFont);
    return cgFont;
}

// weSystemFontAliasName now lives in TextLayerRasterUtils.h (included above).

static CTFontRef createTextLayerFont(WallpaperEngine::Assets::AssetLocator& assets,
                                     const SceneObject& obj) {
    const CGFloat pointSize = std::max<CGFloat>(1.0, obj.textPointSize);
    TextFontCacheKey key{obj.textFont, (float)pointSize};
    auto cached = s_textFontCache.find(key);
    if (cached != s_textFontCache.end() && cached->second) {
        return (CTFontRef)CFRetain(cached->second);
    }

    CTFontRef font = nullptr;
    if (!obj.textFont.empty()) {
        if (const char* systemFontName = weSystemFontAliasName(obj.textFont)) {
            CFStringRef cfName = CFStringCreateWithCString(kCFAllocatorDefault,
                                                           systemFontName,
                                                           kCFStringEncodingUTF8);
            font = cfName ? CTFontCreateWithName(cfName, pointSize, nullptr) : nullptr;
            if (cfName) CFRelease(cfName);
        }
        if (!font && (obj.textFont.rfind("systemfont_", 0) != 0)) {
            if (CGFontRef cgFont = cachedTextLayerCgFont(assets, obj.textFont)) {
                font = CTFontCreateWithGraphicsFont(cgFont, pointSize, nullptr, nullptr);
            }
        } else if (!font) {
            if (CGFontRef cgFont = cachedTextLayerCgFont(assets, obj.textFont)) {
                font = CTFontCreateWithGraphicsFont(cgFont, pointSize, nullptr, nullptr);
            }
        }
    }
    if (!font) {
        font = CTFontCreateWithName(CFSTR("Helvetica"), pointSize, nullptr);
    }
    if (!font) return nullptr;

    s_textFontCache.emplace(std::move(key), font);
    return (CTFontRef)CFRetain(font);
}

// textAlignmentFromString / textLayerRasterPadding / textLayerEffectPaddingX now live in
// TextLayerRasterUtils.h (included above).
// textLayerRasterScale now lives in TextLayerRasterScale.h (included above).

static TextLayerTextureSize measureTextLayerTextureSize(WallpaperEngine::Assets::AssetLocator& assets,
                                                        const SceneObject& obj,
                                                        const std::string& content,
                                                        CGFloat effectPaddingX) {
    TextLayerTextureSize out;
    if (content.empty()) return out;

    CTFontRef font = createTextLayerFont(assets, obj);
    CFStringRef string = cfStringFromStd(content);
    if (!font || !string) {
        if (font) CFRelease(font);
        if (string) CFRelease(string);
        return out;
    }

    CTTextAlignment alignment = textAlignmentFromString(obj.textHorizontalAlign);
    CTParagraphStyleSetting paragraphSettings[] = {
        { kCTParagraphStyleSpecifierAlignment, sizeof(alignment), &alignment },
    };
    CTParagraphStyleRef paragraph = CTParagraphStyleCreate(paragraphSettings, 1);
    CGFloat white[4] = {1.0, 1.0, 1.0, 1.0};
    CGColorSpaceRef textColorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGColorRef color = textColorSpace ? CGColorCreate(textColorSpace, white) : nullptr;
    if (textColorSpace) CGColorSpaceRelease(textColorSpace);
    const void* keys[] = { kCTFontAttributeName, kCTForegroundColorAttributeName, kCTParagraphStyleAttributeName };
    const void* vals[] = { font, color, paragraph };
    CFDictionaryRef attrs = (paragraph && color)
        ? CFDictionaryCreate(kCFAllocatorDefault, keys, vals, 3,
                             &kCFTypeDictionaryKeyCallBacks,
                             &kCFTypeDictionaryValueCallBacks)
        : nullptr;
    if (!attrs) {
        if (color) CGColorRelease(color);
        if (paragraph) CFRelease(paragraph);
        if (font) CFRelease(font);
        if (string) CFRelease(string);
        return out;
    }

    const CGFloat pad = textLayerRasterPadding(obj);
    const CGFloat padX = pad + std::max<CGFloat>(0.0, effectPaddingX);
    const CGFloat lineGap = std::max<CGFloat>(0.0, obj.textPointSize * 0.15);
    CGFloat maxWidth = 1.0;
    CGFloat totalHeight = 0.0;
    int rowCount = 0;

    auto addLineMetrics = [&](CTLineRef line) {
        if (!line) return;
        CGFloat ascent = 0.0;
        CGFloat descent = 0.0;
        CGFloat leading = 0.0;
        const CGFloat width = (CGFloat)CTLineGetTypographicBounds(line, &ascent, &descent, &leading);
        maxWidth = std::max(maxWidth, std::ceil(width));
        if (rowCount > 0) totalHeight += lineGap;
        totalHeight += std::max<CGFloat>(obj.textPointSize, ascent + descent + leading);
        ++rowCount;
    };

    if (obj.textLimitWidth && obj.textMaxWidth > 0.0f) {
        CFAttributedStringRef attrString = CFAttributedStringCreate(kCFAllocatorDefault, string, attrs);
        CTFramesetterRef framesetter = attrString ? CTFramesetterCreateWithAttributedString(attrString) : nullptr;
        if (framesetter) {
            // Cap only against the Metal texture limit, NOT an arbitrary 512px: the media title/artist
            // authored textMaxWidth is ~2562, so a 512 cap wrapped long song info and maxRows=1 dropped
            // the overflow rows → visibly missing characters ("少字"). Respect the authored max width.
            const CGFloat limitW = std::clamp<CGFloat>(obj.textMaxWidth, 1.0, 4096.0);
            CGSize suggested = CTFramesetterSuggestFrameSizeWithConstraints(framesetter,
                                                                            CFRangeMake(0, 0),
                                                                            nullptr,
                                                                            CGSizeMake(limitW, CGFLOAT_MAX),
                                                                            nullptr);
            maxWidth = std::max<CGFloat>(1.0, std::min<CGFloat>(limitW, std::ceil(suggested.width)));
            totalHeight = std::max<CGFloat>(obj.textPointSize, std::ceil(suggested.height));
            rowCount = std::max(1, 1 + (int)std::count(content.begin(), content.end(), '\n'));
            if (obj.textMaxRows > 0) {
                const CGFloat rowH = std::max<CGFloat>(obj.textPointSize, totalHeight / std::max(1, rowCount));
                totalHeight = std::min(totalHeight, rowH * obj.textMaxRows + lineGap * std::max(0, obj.textMaxRows - 1));
            }
        }
        if (framesetter) CFRelease(framesetter);
        if (attrString) CFRelease(attrString);
    } else {
        size_t start = 0;
        while (start <= content.size()) {
            const size_t end = content.find('\n', start);
            const std::string lineText = content.substr(start, end == std::string::npos ? std::string::npos : end - start);
            CFStringRef lineString = cfStringFromStd(lineText.empty() ? std::string(" ") : lineText);
            if (lineString) {
                CFAttributedStringRef lineAttr = CFAttributedStringCreate(kCFAllocatorDefault, lineString, attrs);
                if (lineAttr) {
                    CTLineRef line = CTLineCreateWithAttributedString(lineAttr);
                    addLineMetrics(line);
                    if (line) CFRelease(line);
                    CFRelease(lineAttr);
                }
                CFRelease(lineString);
            }
            if (end == std::string::npos) break;
            start = end + 1;
        }
    }

    out.width = std::max(1, (int)std::ceil(maxWidth + 2.0 * padX));
    out.height = std::max(1, (int)std::ceil(std::max<CGFloat>(1.0, totalHeight) + 2.0 * pad));

    if (envFlag("SCENE_TEXT_MEASURE_DEBUG", false)) {
        sLog.out("[TextMeasure] obj=", obj.id, " name=", obj.name,
                 " limitW=", obj.textLimitWidth ? 1 : 0, " maxW=", obj.textMaxWidth,
                 " maxRows=", obj.textMaxRows, " ellipsis=", obj.textLimitUseEllipsis ? 1 : 0,
                 " pt=", obj.textPointSize,
                 " chars=", (int)content.size(), " -> ", out.width, "x", out.height,
                 " '", content.substr(0, 24), "'");
    }

    if (attrs) CFRelease(attrs);
    if (color) CGColorRelease(color);
    if (paragraph) CFRelease(paragraph);
    if (font) CFRelease(font);
    if (string) CFRelease(string);
    return out;
}

TextLayerTextureSize measureTextLayerTextureSizeCached(WallpaperEngine::Assets::AssetLocator& assets,
                                                              const SceneObject& obj,
                                                              const std::string& content,
                                                              CGFloat effectPaddingX) {
    TextMeasureCacheKey key;
    key.resolvedText = content;
    key.font = obj.textFont;
    key.horizontalAlign = obj.textHorizontalAlign;
    key.pointSize = obj.textPointSize;
    key.padding = obj.textPadding;
    key.effectPaddingX = (float)effectPaddingX;
    key.limitWidth = obj.textLimitWidth;
    key.maxWidth = obj.textMaxWidth;
    key.limitUseEllipsis = obj.textLimitUseEllipsis;
    key.blockAlign = obj.textBlockAlign;
    key.maxRows = obj.textMaxRows;
    key.opaqueBackground = obj.textOpaqueBackground;

    auto it = s_textMeasureCache.find(key);
    if (it != s_textMeasureCache.end()) return it->second;

    TextLayerTextureSize measured = measureTextLayerTextureSize(assets, obj, content, effectPaddingX);
    if (s_textMeasureCache.size() >= kMaxTextMeasureCacheEntries) {
        s_textMeasureCache.clear();
    }
    s_textMeasureCache.emplace(std::move(key), measured);
    return measured;
}

id<MTLTexture> createTextLayerTexture(id<MTLDevice> device,
                                             WallpaperEngine::Assets::AssetLocator& assets,
                                             const SceneObject& obj,
                                             const std::string& content,
                                             int width,
                                             int height,
                                             CGFloat effectPaddingX) {
    if (!device || content.empty() || width <= 0 || height <= 0) return nil;

    const NSUInteger w = (NSUInteger)std::max(1, width);
    const NSUInteger h = (NSUInteger)std::max(1, height);
    const NSUInteger bytesPerRow = w * 4;
    NSMutableData* pixels = [NSMutableData dataWithLength:bytesPerRow * h];

    CGColorSpaceRef colorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGBitmapInfo bitmapInfo = kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaPremultipliedFirst;
    CGContextRef cg = CGBitmapContextCreate(pixels.mutableBytes, w, h, 8, bytesPerRow, colorSpace, bitmapInfo);
    CGColorSpaceRelease(colorSpace);
    if (!cg) return nil;

    CGContextClearRect(cg, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h));
    if (obj.textOpaqueBackground) {
        CGContextSetRGBFillColor(cg,
                                 std::clamp(obj.textBackgroundColor.r, 0.0f, 1.0f),
                                 std::clamp(obj.textBackgroundColor.g, 0.0f, 1.0f),
                                 std::clamp(obj.textBackgroundColor.b, 0.0f, 1.0f),
                                 1.0f);
        CGContextFillRect(cg, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h));
    }

    CTFontRef font = createTextLayerFont(assets, obj);
    if (!font) {
        if (font) CFRelease(font);
        CGContextRelease(cg);
        return nil;
    }

    CTTextAlignment alignment = textAlignmentFromString(obj.textHorizontalAlign);
    CTParagraphStyleSetting paragraphSettings[] = {
        { kCTParagraphStyleSpecifierAlignment, sizeof(alignment), &alignment },
    };
    CTParagraphStyleRef paragraph = CTParagraphStyleCreate(paragraphSettings, 1);
    CGFloat white[4] = {1.0, 1.0, 1.0, 1.0};
    CGColorSpaceRef textColorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGColorRef color = textColorSpace ? CGColorCreate(textColorSpace, white) : nullptr;
    if (textColorSpace) CGColorSpaceRelease(textColorSpace);
    if (!paragraph || !color) {
        if (paragraph) CFRelease(paragraph);
        if (color) CGColorRelease(color);
        if (font) CFRelease(font);
        CGContextRelease(cg);
        return nil;
    }
    const void* keys[] = { kCTFontAttributeName, kCTForegroundColorAttributeName, kCTParagraphStyleAttributeName };
    const void* vals[] = { font, color, paragraph };
    CFDictionaryRef attrs = CFDictionaryCreate(kCFAllocatorDefault, keys, vals, 3,
                                               &kCFTypeDictionaryKeyCallBacks,
                                               &kCFTypeDictionaryValueCallBacks);
    if (!attrs) {
        if (color) CGColorRelease(color);
        if (paragraph) CFRelease(paragraph);
        if (font) CFRelease(font);
        CGContextRelease(cg);
        return nil;
    }
    const CGFloat pad = textLayerRasterPadding(obj);
    const CGFloat padX = std::clamp<CGFloat>(pad + std::max<CGFloat>(0.0, effectPaddingX), 0.0, (CGFloat)w * 0.45);
    const CGFloat padY = std::clamp<CGFloat>(pad, 0.0, (CGFloat)h * 0.45);
    const CGFloat textW = std::max<CGFloat>(1.0, (CGFloat)w - 2.0 * padX);
    const CGFloat textH = std::max<CGFloat>(1.0, (CGFloat)h - 2.0 * padY);
    std::string valign = obj.textVerticalAlign;
    std::transform(valign.begin(), valign.end(), valign.begin(), [](unsigned char c) {
        return (char)std::tolower(c);
    });

    auto clearTextPixels = [&]() {
        CGContextClearRect(cg, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h));
        if (obj.textOpaqueBackground) {
            CGContextSetRGBFillColor(cg,
                                     std::clamp(obj.textBackgroundColor.r, 0.0f, 1.0f),
                                     std::clamp(obj.textBackgroundColor.g, 0.0f, 1.0f),
                                     std::clamp(obj.textBackgroundColor.b, 0.0f, 1.0f),
                                     1.0f);
            CGContextFillRect(cg, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h));
        }
    };

    auto drawTextLines = [&]() {
        struct LineMetrics {
            CTLineRef line = nullptr;
            CGFloat width = 0.0;
            CGFloat ascent = 0.0;
            CGFloat descent = 0.0;
            CGFloat leading = 0.0;
            CGFloat lineHeight = 0.0;
        };

        std::vector<LineMetrics> lines;
        auto appendLine = [&](CTLineRef line) {
            if (!line) return;
            LineMetrics metrics;
            metrics.line = (CTLineRef)CFRetain(line);
            metrics.width = (CGFloat)CTLineGetTypographicBounds(line,
                                                                 &metrics.ascent,
                                                                 &metrics.descent,
                                                                 &metrics.leading);
            metrics.lineHeight = std::max<CGFloat>(obj.textPointSize,
                                                   metrics.ascent + metrics.descent + metrics.leading);
            lines.push_back(metrics);
        };

        auto appendParagraph = [&](const std::string& lineText) {
            CFStringRef lineString = cfStringFromStd(lineText.empty() ? std::string(" ") : lineText);
            if (lineString) {
                CFAttributedStringRef lineAttr = CFAttributedStringCreate(kCFAllocatorDefault, lineString, attrs);
                if (lineAttr) {
                    if (obj.textLimitWidth && textW > 1.0 &&
                        obj.textLimitUseEllipsis && obj.textMaxRows == 1) {
                        // Author's single-line ellipsis (textLimitUseEllipsis + maxRows 1): truncate
                        // the full line with "…" at textW instead of wrapping and dropping the
                        // overflow rows (which silently ate the tail characters → "少字"). A line that
                        // already fits is returned unchanged, so short titles are unaffected.
                        CTLineRef full = CTLineCreateWithAttributedString(lineAttr);
                        if (full) {
                            CFAttributedStringRef ellAttr =
                                CFAttributedStringCreate(kCFAllocatorDefault, CFSTR("…"), attrs);
                            CTLineRef ellLine = ellAttr ? CTLineCreateWithAttributedString(ellAttr) : nullptr;
                            CTLineRef trunc = ellLine
                                ? CTLineCreateTruncatedLine(full, (double)textW, kCTLineTruncationEnd, ellLine)
                                : nullptr;
                            appendLine(trunc ? trunc : full);
                            if (trunc) CFRelease(trunc);
                            if (ellLine) CFRelease(ellLine);
                            if (ellAttr) CFRelease(ellAttr);
                            CFRelease(full);
                        }
                    } else if (obj.textLimitWidth && textW > 1.0) {
                        CTTypesetterRef typesetter = CTTypesetterCreateWithAttributedString(lineAttr);
                        const CFIndex len = CFAttributedStringGetLength(lineAttr);
                        CFIndex pos = 0;
                        while (typesetter && pos < len) {
                            CFIndex count = CTTypesetterSuggestLineBreak(typesetter, pos, textW);
                            if (count <= 0 || pos + count > len) count = len - pos;
                            CTLineRef line = CTTypesetterCreateLine(typesetter, CFRangeMake(pos, count));
                            appendLine(line);
                            if (line) CFRelease(line);
                            pos += count;
                            if (obj.textMaxRows > 0 && (int)lines.size() >= obj.textMaxRows) break;
                        }
                        if (typesetter) CFRelease(typesetter);
                    } else {
                        CTLineRef line = CTLineCreateWithAttributedString(lineAttr);
                        appendLine(line);
                        if (line) CFRelease(line);
                    }
                    CFRelease(lineAttr);
                }
                CFRelease(lineString);
            }
        };

        size_t start = 0;
        while (start <= content.size()) {
            if (obj.textMaxRows > 0 && (int)lines.size() >= obj.textMaxRows) break;
            const size_t end = content.find('\n', start);
            const std::string lineText = content.substr(start, end == std::string::npos ? std::string::npos : end - start);
            appendParagraph(lineText);
            if (end == std::string::npos) break;
            start = end + 1;
        }
        if (lines.empty()) return;

        const CGFloat lineGap = std::max<CGFloat>(0.0, obj.textPointSize * 0.15);
        CGFloat totalHeight = 0.0;
        for (size_t i = 0; i < lines.size(); ++i) {
            totalHeight += lines[i].lineHeight;
            if (i + 1 < lines.size()) totalHeight += lineGap;
        }

        CGFloat topY = padY;
        if (valign == "center") {
            topY = padY + std::max<CGFloat>(0.0, (textH - totalHeight) * 0.5);
        } else if (valign == "bottom") {
            topY = padY + std::max<CGFloat>(0.0, textH - totalHeight);
        }

        CGContextSaveGState(cg);
        CGContextSetTextMatrix(cg, CGAffineTransformIdentity);
        CGFloat baselineYDown = topY + lines.front().ascent;
        for (size_t i = 0; i < lines.size(); ++i) {
            const LineMetrics& metrics = lines[i];
            CGFloat x = padX;
            if (alignment == kCTTextAlignmentCenter) {
                x = padX + std::max<CGFloat>(0.0, (textW - metrics.width) * 0.5);
            } else if (alignment == kCTTextAlignmentRight) {
                x = padX + std::max<CGFloat>(0.0, textW - metrics.width);
            }
            CGContextSetTextPosition(cg, x, (CGFloat)h - baselineYDown);
            CTLineDraw(metrics.line, cg);
            baselineYDown += metrics.lineHeight + lineGap;
        }
        CGContextRestoreGState(cg);

        for (const LineMetrics& metrics : lines) {
            if (metrics.line) CFRelease(metrics.line);
        }
    };

    clearTextPixels();
    drawTextLines();

    CGContextFlush(cg);

    static const int kDumpTextObjId = []() {
        const char* s = ::getenv("SCENE_DUMP_TEXT_TEXTURE");
        if (!s || !s[0]) return -1;
        try { return std::stoi(std::string(s)); } catch (...) { return -1; }
    }();
    if (kDumpTextObjId == obj.id) {
        if (CGImageRef img = CGBitmapContextCreateImage(cg)) {
            NSString* outPath = [NSString stringWithFormat:@"/tmp/scene_text_%d.png", obj.id];
            NSURL* url = [NSURL fileURLWithPath:outPath];
            CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, NULL);
            if (dst) {
                CGImageDestinationAddImage(dst, img, NULL);
                CGImageDestinationFinalize(dst);
                CFRelease(dst);
                NSLog(@"[DumpText] wrote %@ (%dx%d)", outPath, width, height);
            }
            CGImageRelease(img);
        }
    }

    if (attrs) CFRelease(attrs);
    if (color) CGColorRelease(color);
    if (paragraph) CFRelease(paragraph);
    if (font) CFRelease(font);
    CGContextRelease(cg);

    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                    width:w
                                                                                   height:h
                                                                                mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> texture = [device newTextureWithDescriptor:desc];
    if (!texture) return nil;
    [texture replaceRegion:MTLRegionMake2D(0, 0, w, h)
               mipmapLevel:0
                 withBytes:pixels.bytes
               bytesPerRow:bytesPerRow];
    return texture;
}

void clearTextLayerCaches() {
    s_textMeasureCache.clear();
    for (auto& [_, font] : s_textFontCache) {
        if (font) CFRelease(font);
    }
    s_textFontCache.clear();
    for (auto& [_, cgFont] : s_textCgFontCache) {
        if (cgFont) CGFontRelease(cgFont);
    }
    s_textCgFontCache.clear();
}

}  // namespace SceneRuntime
