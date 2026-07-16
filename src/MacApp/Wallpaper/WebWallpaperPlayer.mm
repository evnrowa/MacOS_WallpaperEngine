#import "WebWallpaperPlayer.h"

#import <WebKit/WebKit.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <string>

#define STB_VORBIS_HEADER_ONLY
#include "third_party/stb/stb_vorbis.c"
#undef STB_VORBIS_HEADER_ONLY

#include "SceneRuntime/NowPlayingState.h"
#include "SceneRuntime/SystemAudioSpectrum.h"
#include "WallpaperEngine/Logging/Log.h"

static NSString* const kWebWallpaperErrorDomain = @"WebWallpaperPlayer";

static void WebWallpaperWriteLE16(uint8_t* destination, uint16_t value) {
    destination[0] = (uint8_t)(value & 0xffu);
    destination[1] = (uint8_t)((value >> 8u) & 0xffu);
}

static void WebWallpaperWriteLE32(uint8_t* destination, uint32_t value) {
    destination[0] = (uint8_t)(value & 0xffu);
    destination[1] = (uint8_t)((value >> 8u) & 0xffu);
    destination[2] = (uint8_t)((value >> 16u) & 0xffu);
    destination[3] = (uint8_t)((value >> 24u) & 0xffu);
}

// Safari/WebKit does not decode the Ogg Vorbis assets commonly used by
// Wallpaper Engine web projects. Decode them to an in-memory PCM WAV response
// so the page can keep using its original .ogg URLs and HTMLAudioElement API.
static NSData* WebWallpaperDecodeVorbisToWAV(NSData* oggData) {
    if (!oggData.length || oggData.length > (NSUInteger)std::numeric_limits<int>::max()) return nil;

    int error = VORBIS__no_error;
    stb_vorbis* decoder = stb_vorbis_open_memory(
        (const unsigned char*)oggData.bytes, (int)oggData.length, &error, nullptr);
    if (!decoder) return nil;

    const stb_vorbis_info info = stb_vorbis_get_info(decoder);
    const unsigned int frameCapacity = stb_vorbis_stream_length_in_samples(decoder);
    const uint64_t channels = (uint64_t)info.channels;
    const uint64_t bytesPerFrame = channels * sizeof(int16_t);
    const uint64_t pcmCapacity = (uint64_t)frameCapacity * bytesPerFrame;
    const uint64_t byteRate = (uint64_t)info.sample_rate * bytesPerFrame;
    const BOOL valid = info.channels > 0 && info.channels <= 8 && info.sample_rate > 0 &&
        frameCapacity > 0 && pcmCapacity <= (uint64_t)UINT32_MAX - 36u &&
        byteRate <= UINT32_MAX && pcmCapacity <= (uint64_t)NSUIntegerMax - 44u;
    if (!valid) {
        stb_vorbis_close(decoder);
        return nil;
    }

    NSMutableData* wav = [NSMutableData dataWithLength:(NSUInteger)(44u + pcmCapacity)];
    int16_t* pcm = (int16_t*)((uint8_t*)wav.mutableBytes + 44u);
    uint64_t writtenFrames = 0;
    const uint64_t maxFramesPerCall = (uint64_t)std::numeric_limits<int>::max() / channels;
    while (writtenFrames < frameCapacity) {
        const uint64_t requestedFrames = std::min<uint64_t>(
            (uint64_t)frameCapacity - writtenFrames, maxFramesPerCall);
        const int decodedFrames = stb_vorbis_get_samples_short_interleaved(
            decoder,
            info.channels,
            pcm + writtenFrames * channels,
            (int)(requestedFrames * channels));
        if (decodedFrames <= 0) break;
        writtenFrames += (uint64_t)decodedFrames;
    }
    stb_vorbis_close(decoder);
    if (!writtenFrames) return nil;

    const uint64_t pcmBytes = writtenFrames * bytesPerFrame;
    [wav setLength:(NSUInteger)(44u + pcmBytes)];
    uint8_t* bytes = (uint8_t*)wav.mutableBytes;
    std::memcpy(bytes + 0, "RIFF", 4);
    WebWallpaperWriteLE32(bytes + 4, (uint32_t)(36u + pcmBytes));
    std::memcpy(bytes + 8, "WAVEfmt ", 8);
    WebWallpaperWriteLE32(bytes + 16, 16u);
    WebWallpaperWriteLE16(bytes + 20, 1u);
    WebWallpaperWriteLE16(bytes + 22, (uint16_t)channels);
    WebWallpaperWriteLE32(bytes + 24, (uint32_t)info.sample_rate);
    WebWallpaperWriteLE32(bytes + 28, (uint32_t)byteRate);
    WebWallpaperWriteLE16(bytes + 32, (uint16_t)bytesPerFrame);
    WebWallpaperWriteLE16(bytes + 34, 16u);
    std::memcpy(bytes + 36, "data", 4);
    WebWallpaperWriteLE32(bytes + 40, (uint32_t)pcmBytes);
    return wav;
}

// The wallpaper window deliberately ignores native mouse events. Keeping the
// WKWebView out of AppKit hit testing lets MetalView receive preview events too;
// SceneAppController forwards them as DOM PointerEvent/MouseEvent instances.
@interface WebWallpaperPassthroughView : WKWebView
@property(nonatomic, copy) dispatch_block_t backingScaleChangedHandler;
@end

@implementation WebWallpaperPassthroughView
- (NSView*)hitTest:(NSPoint)point {
    (void)point;
    return nil;
}

- (void)viewDidMoveToWindow {
    [super viewDidMoveToWindow];
    if (_backingScaleChangedHandler) _backingScaleChangedHandler();
}

- (void)viewDidChangeBackingProperties {
    [super viewDidChangeBackingProperties];
    if (_backingScaleChangedHandler) _backingScaleChangedHandler();
}
@end

@interface WebWallpaperSchemeHandler : NSObject <WKURLSchemeHandler>
- (instancetype)initWithRootURL:(NSURL*)rootURL;
- (void)setAllowedExternalFilePaths:(NSSet<NSString*>*)filePaths
                     directoryPaths:(NSSet<NSString*>*)directoryPaths;
@end

@implementation WebWallpaperSchemeHandler {
    NSURL* _rootURL;
    NSString* _rootPath;
    NSMutableSet<NSString*>* _allowedExternalPaths;
    NSMutableSet<NSString*>* _allowedExternalDirectories;
    NSMutableSet<NSString*>* _loggedMissingPaths;
    NSCache<NSString*, NSData*>* _decodedAudioCache;
}

- (instancetype)initWithRootURL:(NSURL*)rootURL {
    self = [super init];
    if (self) {
        _rootURL = [rootURL.URLByResolvingSymlinksInPath copy];
        _rootPath = [_rootURL.path.stringByStandardizingPath copy];
        _allowedExternalPaths = [NSMutableSet set];
        _allowedExternalDirectories = [NSMutableSet set];
        _loggedMissingPaths = [NSMutableSet set];
        _decodedAudioCache = [[NSCache alloc] init];
        _decodedAudioCache.totalCostLimit = 96 * 1024 * 1024;
    }
    return self;
}

- (void)setAllowedExternalFilePaths:(NSSet<NSString*>*)filePaths
                     directoryPaths:(NSSet<NSString*>*)directoryPaths {
    NSMutableSet<NSString*>* normalizedFiles = [NSMutableSet set];
    NSMutableSet<NSString*>* normalizedDirectories = [NSMutableSet set];
    NSFileManager* fileManager = NSFileManager.defaultManager;
    for (NSString* raw in filePaths ?: [NSSet set]) {
        NSString* candidate = raw;
        if ([candidate hasPrefix:@"file:"]) candidate = [NSURL URLWithString:candidate].path ?: @"";
        if (![candidate isAbsolutePath]) continue;
        candidate = [NSURL fileURLWithPath:candidate].URLByResolvingSymlinksInPath.path.stringByStandardizingPath;
        BOOL isDirectory = NO;
        if ([fileManager fileExistsAtPath:candidate isDirectory:&isDirectory] && !isDirectory) {
            [normalizedFiles addObject:candidate];
        }
    }
    for (NSString* raw in directoryPaths ?: [NSSet set]) {
        NSString* candidate = raw;
        if ([candidate hasPrefix:@"file:"]) candidate = [NSURL URLWithString:candidate].path ?: @"";
        if (![candidate isAbsolutePath]) continue;
        candidate = [NSURL fileURLWithPath:candidate].URLByResolvingSymlinksInPath.path.stringByStandardizingPath;
        BOOL isDirectory = NO;
        if ([fileManager fileExistsAtPath:candidate isDirectory:&isDirectory] && isDirectory) {
            [normalizedDirectories addObject:candidate];
        }
    }
    @synchronized (self) {
        _allowedExternalPaths = normalizedFiles;
        _allowedExternalDirectories = normalizedDirectories;
    }
}

- (NSString*)mimeTypeForPath:(NSString*)path {
    static NSDictionary<NSString*, NSString*>* types;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        types = @{
            @"html": @"text/html", @"htm": @"text/html", @"js": @"text/javascript",
            @"mjs": @"text/javascript", @"css": @"text/css", @"json": @"application/json",
            @"png": @"image/png", @"jpg": @"image/jpeg", @"jpeg": @"image/jpeg",
            @"gif": @"image/gif", @"webp": @"image/webp", @"svg": @"image/svg+xml",
            @"woff": @"font/woff", @"woff2": @"font/woff2", @"ttf": @"font/ttf",
            @"otf": @"font/otf", @"mp3": @"audio/mpeg", @"ogg": @"audio/ogg",
            @"wav": @"audio/wav", @"mp4": @"video/mp4", @"webm": @"video/webm",
            @"ogv": @"video/ogg", @"mov": @"video/quicktime", @"m4v": @"video/x-m4v",
            @"wasm": @"application/wasm", @"xml": @"application/xml", @"txt": @"text/plain"
        };
    });
    return types[path.pathExtension.lowercaseString] ?: @"application/octet-stream";
}

- (void)webView:(WKWebView*)webView startURLSchemeTask:(id<WKURLSchemeTask>)task {
    (void)webView;
    NSURL* requestURL = task.request.URL;
    NSString* relative = requestURL.path.stringByRemovingPercentEncoding ?: requestURL.path;
    while ([relative hasPrefix:@"/"]) relative = [relative substringFromIndex:1];
    const BOOL external = [relative hasPrefix:@"__external__/"];
    NSString* candidatePath = nil;
    if (external) {
        NSString* absolute = [@"/" stringByAppendingString:
            [relative substringFromIndex:@"__external__/".length]];
        candidatePath = absolute.stringByStandardizingPath;
    } else {
        candidatePath = [[_rootPath stringByAppendingPathComponent:relative]
            stringByStandardizingPath];
    }
    NSURL* candidateURL = [[NSURL fileURLWithPath:candidatePath] URLByResolvingSymlinksInPath];
    candidatePath = candidateURL.path.stringByStandardizingPath;
    BOOL allowedExternal = NO;
    if (external) {
        @synchronized (self) {
            allowedExternal = [_allowedExternalPaths containsObject:candidatePath];
            if (!allowedExternal) {
                for (NSString* directory in _allowedExternalDirectories) {
                    if ([candidatePath isEqualToString:directory] ||
                        [candidatePath hasPrefix:[directory stringByAppendingString:@"/"]]) {
                        allowedExternal = YES;
                        break;
                    }
                }
            }
        }
    }
    const BOOL insideRoot = external ? allowedExternal :
        ([candidatePath isEqualToString:_rootPath] ||
         [candidatePath hasPrefix:[_rootPath stringByAppendingString:@"/"]]);
    BOOL isDirectory = NO;
    const BOOL exists = insideRoot && [[NSFileManager defaultManager]
        fileExistsAtPath:candidatePath isDirectory:&isDirectory] && !isDirectory;
    if (!exists) {
        BOOL shouldLog = NO;
        @synchronized (self) {
            shouldLog = ![_loggedMissingPaths containsObject:relative];
            if (shouldLog) [_loggedMissingPaths addObject:relative];
        }
        if (shouldLog) {
            sLog.error("[WebWallpaper] missing or blocked local resource: ",
                       relative.UTF8String);
        }
        NSError* error = [NSError errorWithDomain:NSURLErrorDomain
                                             code:NSURLErrorFileDoesNotExist
                                         userInfo:@{NSLocalizedDescriptionKey:
                                             [NSString stringWithFormat:@"web 资源不存在: %@", relative]}];
        [task didFailWithError:error];
        return;
    }

    NSString* mime = [self mimeTypeForPath:candidatePath];
    const BOOL isOgg = [candidatePath.pathExtension.lowercaseString isEqualToString:@"ogg"];
    NSData* data = isOgg ? [_decodedAudioCache objectForKey:candidatePath] : nil;
    if (data) {
        mime = @"audio/wav";
    } else {
        NSError* readError = nil;
        data = [NSData dataWithContentsOfURL:candidateURL
                                     options:NSDataReadingMappedIfSafe
                                       error:&readError];
        if (!data) {
            [task didFailWithError:readError ?: [NSError errorWithDomain:NSURLErrorDomain
                                                                    code:NSURLErrorCannotOpenFile
                                                                userInfo:nil]];
            return;
        }
        if (isOgg) {
            NSData* wav = WebWallpaperDecodeVorbisToWAV(data);
            if (wav) {
                data = wav;
                mime = @"audio/wav";
                [_decodedAudioCache setObject:wav forKey:candidatePath cost:wav.length];
                sLog.out("[WebWallpaper] decoded Ogg Vorbis resource to WAV: ",
                         candidatePath.UTF8String);
            } else {
                sLog.error("[WebWallpaper] unsupported Ogg resource (expected Vorbis): ",
                           candidatePath.UTF8String);
            }
        }
    }
    NSString* encoding = [mime hasPrefix:@"text/"] || [mime isEqualToString:@"application/json"]
        ? @"utf-8" : nil;
    NSURLResponse* response = [[NSURLResponse alloc] initWithURL:requestURL
                                                        MIMEType:mime
                                           expectedContentLength:(NSInteger)data.length
                                                textEncodingName:encoding];
    [task didReceiveResponse:response];
    [task didReceiveData:data];
    [task didFinish];
}

- (void)webView:(WKWebView*)webView stopURLSchemeTask:(id<WKURLSchemeTask>)task {
    (void)webView; (void)task;
}

@end

static NSString* WebWallpaperBootstrapScript(BOOL initiallyMuted) {
    NSString* script = @R"JS(
(() => {
  'use strict';
  const state = window.__sceneMacOSWallpaperBridge = {
    audio: [], mediaStatus: [], mediaProperties: [], mediaThumbnail: [], mediaPlayback: [], mediaTimeline: [],
    pendingProperties: null, pendingGeneral: null, media: new Set(), registrations: new Set(),
    pendingDirectoryChanges: [], directoryCallbacks: new Map(), nextDirectoryRequestId: 1,
    webglLocationCache: {attributeHits: 0, attributeMisses: 0, uniformHits: 0, uniformMisses: 0},
    muted: __SCENE_INITIAL_MUTED__
  };
  const report = (kind, detail) => {
    try { window.webkit.messageHandlers.sceneMacOSWebLog.postMessage({kind, detail: String(detail || '')}); }
    catch (_) {}
  };
  window.addEventListener('error', event => report('error', event.message || event.error));
  window.addEventListener('unhandledrejection', event => report('unhandledrejection', event.reason));
  // WebKit implements WebGL in a separate GPU process. Calls such as
  // getAttribLocation/getUniformLocation therefore become synchronous IPC.
  // Some commonly bundled Spine runtimes query the same names on every draw.
  // Locations are stable until linkProgram, so cache them per WebGLProgram and
  // invalidate on relink/delete without changing observable WebGL semantics.
  const installWebGLLocationCache = prototype => {
    if (!prototype) return;
    const attributeLocations = new WeakMap();
    const uniformLocations = new WeakMap();
    const replaceMethod = (name, wrapperFactory) => {
      const nativeMethod = prototype[name];
      if (typeof nativeMethod !== 'function' || nativeMethod.__sceneMacOSLocationCache) return;
      const wrapper = wrapperFactory(nativeMethod);
      try { Object.defineProperty(wrapper, '__sceneMacOSLocationCache', {value: true}); } catch (_) {}
      const descriptor = Object.getOwnPropertyDescriptor(prototype, name);
      try {
        Object.defineProperty(prototype, name, descriptor
          ? {...descriptor, value: wrapper}
          : {configurable: true, enumerable: false, writable: true, value: wrapper});
      } catch (_) {}
    };
    replaceMethod('getAttribLocation', nativeMethod => function(program, name) {
      if (!program || typeof name !== 'string') return nativeMethod.call(this, program, name);
      let locations = attributeLocations.get(program);
      if (!locations) {
        locations = new Map();
        attributeLocations.set(program, locations);
      }
      if (locations.has(name)) {
        state.webglLocationCache.attributeHits++;
        return locations.get(name);
      }
      state.webglLocationCache.attributeMisses++;
      const location = nativeMethod.call(this, program, name);
      locations.set(name, location);
      return location;
    });
    replaceMethod('getUniformLocation', nativeMethod => function(program, name) {
      if (!program || typeof name !== 'string') return nativeMethod.call(this, program, name);
      let locations = uniformLocations.get(program);
      if (!locations) {
        locations = new Map();
        uniformLocations.set(program, locations);
      }
      if (locations.has(name)) {
        state.webglLocationCache.uniformHits++;
        return locations.get(name);
      }
      state.webglLocationCache.uniformMisses++;
      const location = nativeMethod.call(this, program, name);
      locations.set(name, location);
      return location;
    });
    const invalidate = program => {
      if (!program) return;
      attributeLocations.delete(program);
      uniformLocations.delete(program);
    };
    replaceMethod('linkProgram', nativeMethod => function(program) {
      invalidate(program);
      return nativeMethod.call(this, program);
    });
    replaceMethod('deleteProgram', nativeMethod => function(program) {
      invalidate(program);
      return nativeMethod.call(this, program);
    });
  };
  const webGLPrototypes = new Set();
  for (const constructor of [window.WebGLRenderingContext, window.WebGL2RenderingContext]) {
    if (constructor && constructor.prototype && !webGLPrototypes.has(constructor.prototype)) {
      webGLPrototypes.add(constructor.prototype);
      installWebGLLocationCache(constructor.prototype);
    }
  }
  const redirectExternalFile = value => {
    if (typeof value !== 'string' || !value.startsWith('file:')) return value;
    try {
      const fileURL = new URL(value);
      return 'scene-wallpaper://local/__external__' + fileURL.pathname;
    } catch (_) { return value; }
  };
  for (const constructor of [window.HTMLImageElement, window.HTMLMediaElement, window.HTMLSourceElement]) {
    if (!constructor) continue;
    const descriptor = Object.getOwnPropertyDescriptor(constructor.prototype, 'src');
    if (!descriptor || typeof descriptor.set !== 'function' || typeof descriptor.get !== 'function') continue;
    try {
      Object.defineProperty(constructor.prototype, 'src', {
        configurable: descriptor.configurable, enumerable: descriptor.enumerable,
        get: descriptor.get,
        set(value) { descriptor.set.call(this, redirectExternalFile(value)); }
      });
    } catch (_) {}
  }
  for (const [constructor, property] of [
    [window.HTMLVideoElement, 'poster'], [window.HTMLInputElement, 'src'], [window.HTMLObjectElement, 'data']
  ]) {
    if (!constructor) continue;
    const descriptor = Object.getOwnPropertyDescriptor(constructor.prototype, property);
    if (!descriptor || typeof descriptor.set !== 'function' || typeof descriptor.get !== 'function') continue;
    try {
      Object.defineProperty(constructor.prototype, property, {
        configurable: descriptor.configurable, enumerable: descriptor.enumerable,
        get: descriptor.get,
        set(value) { descriptor.set.call(this, redirectExternalFile(value)); }
      });
    } catch (_) {}
  }
  const redirectExternalCSS = value => {
    if (typeof value !== 'string' || !value.includes('file:')) return value;
    return value.replace(/url\(\s*(['"]?)(file:\/\/\/.*?)(?:\1)\s*\)/gi,
      (_match, quote, fileURL) => `url(${quote}${redirectExternalFile(fileURL)}${quote})`);
  };
  if (window.CSSStyleDeclaration) {
    const prototype = window.CSSStyleDeclaration.prototype;
    const nativeSetProperty = prototype.setProperty;
    if (typeof nativeSetProperty === 'function') {
      try {
        Object.defineProperty(prototype, 'setProperty', {
          configurable: true, writable: true,
          value: function(name, value, priority) {
            return nativeSetProperty.call(this, name, redirectExternalCSS(value), priority);
          }
        });
      } catch (_) {}
    }
    for (const property of ['cssText', 'background', 'backgroundImage', 'borderImage',
                            'borderImageSource', 'listStyleImage', 'cursor', 'content']) {
      const descriptor = Object.getOwnPropertyDescriptor(prototype, property);
      if (!descriptor || typeof descriptor.set !== 'function' || typeof descriptor.get !== 'function') continue;
      try {
        Object.defineProperty(prototype, property, {
          configurable: descriptor.configurable, enumerable: descriptor.enumerable,
          get: descriptor.get,
          set(value) { descriptor.set.call(this, redirectExternalCSS(value)); }
        });
      } catch (_) {}
    }
  }
  if (window.CSSStyleSheet) {
    const prototype = window.CSSStyleSheet.prototype;
    for (const method of ['insertRule', 'replace', 'replaceSync']) {
      const nativeMethod = prototype[method];
      if (typeof nativeMethod !== 'function') continue;
      try {
        Object.defineProperty(prototype, method, {
          configurable: true, writable: true,
          value: function(value, ...rest) {
            return nativeMethod.call(this, redirectExternalCSS(value), ...rest);
          }
        });
      } catch (_) {}
    }
  }
  if (window.Element) {
    const nativeSetAttribute = window.Element.prototype.setAttribute;
    if (typeof nativeSetAttribute === 'function') {
      try {
        Object.defineProperty(window.Element.prototype, 'setAttribute', {
          configurable: true, writable: true,
          value: function(name, value) {
            const attribute = String(name).toLowerCase();
            if (attribute === 'style') value = redirectExternalCSS(value);
            else if (attribute === 'src' || attribute === 'poster' || attribute === 'data') {
              value = redirectExternalFile(value);
            }
            return nativeSetAttribute.call(this, name, value);
          }
        });
      } catch (_) {}
    }
  }
  if (window.HTMLMediaElement) {
    const nativePlay = window.HTMLMediaElement.prototype.play;
    try {
      Object.defineProperty(window.HTMLMediaElement.prototype, 'play', {
        configurable: true, writable: true,
        value: function(...args) {
          state.media.add(this);
          if (state.muted) this.muted = true;
          return nativePlay.apply(this, args);
        }
      });
    } catch (_) {}
  }
  window.__sceneMacOSSetMuted = value => {
    state.muted = !!value;
    for (const element of state.media) element.muted = state.muted;
    document.querySelectorAll('audio,video').forEach(element => {
      state.media.add(element);
      element.muted = state.muted;
    });
  };
  const register = key => callback => {
    if (typeof callback === 'function') {
      state[key].push(callback);
      if (!state.registrations.has(key)) {
        state.registrations.add(key);
        report('listener', key);
      }
      if (state.latest && Object.prototype.hasOwnProperty.call(state.latest, key)) {
        try { callback(state.latest[key]); } catch (error) { console.error(error); }
      }
    }
  };
  window.wallpaperRegisterAudioListener = register('audio');
  window.wallpaperRegisterMediaStatusListener = register('mediaStatus');
  window.wallpaperRegisterMediaPropertiesListener = register('mediaProperties');
  window.wallpaperRegisterMediaThumbnailListener = register('mediaThumbnail');
  window.wallpaperRegisterMediaPlaybackListener = register('mediaPlayback');
  window.wallpaperRegisterMediaTimelineListener = register('mediaTimeline');
  const playbackConstants = Object.freeze({PLAYING: 0, PAUSED: 1, STOPPED: 2});
  window.wallpaperMediaIntegration = Object.freeze({
    PLAYBACK_PLAYING: 0, PLAYBACK_PAUSED: 1, PLAYBACK_STOPPED: 2,
    playback: playbackConstants
  });
  window.wallpaperRequestRandomFileForProperty = (propertyName, callback) => {
    if (typeof propertyName !== 'string' || typeof callback !== 'function') return;
    const requestId = state.nextDirectoryRequestId++;
    state.directoryCallbacks.set(requestId, callback);
    try {
      window.webkit.messageHandlers.sceneMacOSWebLog.postMessage({
        kind: 'directory-random', detail: propertyName, requestId
      });
    } catch (_) {
      state.directoryCallbacks.delete(requestId);
      callback(propertyName, '');
    }
  };
  const deliverProperties = () => {
    const listener = window.wallpaperPropertyListener;
    if (!listener) return;
    if (state.pendingProperties && typeof listener.applyUserProperties === 'function') {
      const value = state.pendingProperties;
      state.pendingProperties = null;
      listener.applyUserProperties(value);
    }
    if (state.pendingGeneral && typeof listener.applyGeneralProperties === 'function') {
      const value = state.pendingGeneral;
      state.pendingGeneral = null;
      listener.applyGeneralProperties(value);
    }
  };
  const deliverDirectoryChanges = () => {
    const listener = window.wallpaperPropertyListener;
    if (!listener || !state.pendingDirectoryChanges.length) return;
    const pending = state.pendingDirectoryChanges.splice(0);
    for (const event of pending) {
      if (event.changed.length && typeof listener.userDirectoryFilesAddedOrChanged === 'function') {
        try { listener.userDirectoryFilesAddedOrChanged(event.name, event.changed); }
        catch (error) { console.error(error); }
      }
      if (event.removed.length && typeof listener.userDirectoryFilesRemoved === 'function') {
        try { listener.userDirectoryFilesRemoved(event.name, event.removed); }
        catch (error) { console.error(error); }
      }
    }
  };
  window.__sceneMacOSApplyUserProperties = value => {
    state.pendingProperties = Object.assign(state.pendingProperties || {}, value || {});
    deliverProperties();
    deliverDirectoryChanges();
  };
  window.__sceneMacOSApplyGeneralProperties = value => {
    state.pendingGeneral = Object.assign(state.pendingGeneral || {}, value || {});
    deliverProperties();
  };
  window.__sceneMacOSDispatchAudio = value => {
    for (const callback of state.audio.slice()) {
      try { callback(value); } catch (error) { console.error(error); }
    }
  };
  window.__sceneMacOSDispatchMedia = value => {
    const groups = [
      ['mediaStatus', value.status],
      ['mediaProperties', value.properties], ['mediaThumbnail', value.thumbnail],
      ['mediaPlayback', value.playback], ['mediaTimeline', value.timeline]
    ];
    state.latest = state.latest || {};
    for (const [key, payload] of groups) {
      if (typeof payload === 'undefined') continue;
      state.latest[key] = payload;
      for (const callback of state[key].slice()) {
        try { callback(payload); } catch (error) { console.error(error); }
      }
    }
  };
  window.__sceneMacOSDirectoryFilesChanged = (name, changed, removed) => {
    state.pendingDirectoryChanges.push({
      name: String(name || ''),
      changed: Array.isArray(changed) ? changed : [],
      removed: Array.isArray(removed) ? removed : []
    });
    deliverDirectoryChanges();
  };
  window.__sceneMacOSDirectoryRandomResponse = (requestId, propertyName, filePath) => {
    const callback = state.directoryCallbacks.get(requestId);
    if (!callback) return;
    state.directoryCallbacks.delete(requestId);
    try { callback(String(propertyName || ''), String(filePath || '')); }
    catch (error) { console.error(error); }
  };
  window.__sceneMacOSPointer = value => {
    const x = Math.max(0, Math.min(innerWidth, value.x * innerWidth));
    const y = Math.max(0, Math.min(innerHeight, value.y * innerHeight));
    const target = document.elementFromPoint(x, y) || document.body || document.documentElement;
    if (!target) return;
    const type = value.type;
    const init = {bubbles: true, cancelable: true, composed: true, clientX: x, clientY: y,
                  button: 0, buttons: value.down ? 1 : 0, pointerId: 1, pointerType: 'mouse',
                  isPrimary: true};
    try { target.dispatchEvent(new PointerEvent(type === 'mousemove' ? 'pointermove' :
      type === 'mousedown' ? 'pointerdown' : type === 'mouseup' ? 'pointerup' : 'pointerup', init)); }
    catch (_) {}
    target.dispatchEvent(new MouseEvent(type, init));
  };
  window.wallpaperReady = () => { deliverProperties(); deliverDirectoryChanges(); };
})();
)JS";
    return [script stringByReplacingOccurrencesOfString:@"__SCENE_INITIAL_MUTED__"
                                              withString:(initiallyMuted ? @"true" : @"false")];
}

static NSData* WebWallpaperJSONData(id object) {
    if (!object) return nil;
    const BOOL container = [object isKindOfClass:[NSArray class]] ||
        [object isKindOfClass:[NSDictionary class]];
    if (container && ![NSJSONSerialization isValidJSONObject:object]) return nil;
    return [NSJSONSerialization dataWithJSONObject:object
                                           options:NSJSONWritingFragmentsAllowed
                                             error:nil];
}

static NSString* WebWallpaperJSONString(id object) {
    NSData* data = WebWallpaperJSONData(object);
    if (!data) return nil;
    return [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
}

static BOOL WebWallpaperStringIsTruthy(NSString* value) {
    NSString* normalized = value.lowercaseString;
    return [normalized isEqualToString:@"1"] || [normalized isEqualToString:@"true"] ||
           [normalized isEqualToString:@"yes"] || [normalized isEqualToString:@"on"];
}

static id WebWallpaperCoerceValue(NSString* stringValue, NSString* type, id authoredValue) {
    NSString* normalizedType = type.lowercaseString;
    if ([normalizedType isEqualToString:@"bool"]) {
        return @(WebWallpaperStringIsTruthy(stringValue));
    }
    if ([normalizedType isEqualToString:@"slider"] || [authoredValue isKindOfClass:[NSNumber class]]) {
        return @(stringValue.doubleValue);
    }
    return stringValue ?: @"";
}

static NSDictionary* WebWallpaperPropertyPayload(NSDictionary* descriptor, id value) {
    NSMutableDictionary* payload = [@{ @"value": value ?: @"" } mutableCopy];
    NSString* type = [descriptor[@"type"] isKindOfClass:[NSString class]]
        ? [descriptor[@"type"] lowercaseString] : @"";
    if ([type isEqualToString:@"combo"]) {
        NSString* selected = [value isKindOfClass:[NSString class]]
            ? value : [value description];
        NSArray* options = [descriptor[@"options"] isKindOfClass:[NSArray class]]
            ? descriptor[@"options"] : @[];
        for (id rawOption in options) {
            if (![rawOption isKindOfClass:[NSDictionary class]]) continue;
            NSDictionary* option = rawOption;
            id optionValue = option[@"value"] ?: option[@"label"];
            if ([[optionValue description] isEqualToString:selected]) {
                NSString* label = [option[@"label"] isKindOfClass:[NSString class]]
                    ? option[@"label"] : [optionValue description];
                payload[@"text"] = label ?: @"";
                break;
            }
        }
    }
    return payload;
}

static BOOL WebWallpaperDirectoryUsesFetchAll(NSDictionary* descriptor) {
    id rawMode = descriptor[@"mode"] ?: descriptor[@"directorymode"];
    if ([rawMode isKindOfClass:[NSString class]]) {
        NSString* mode = [rawMode lowercaseString];
        if ([mode isEqualToString:@"fetchall"] || [mode isEqualToString:@"all"]) return YES;
        if ([mode isEqualToString:@"ondemand"] || [mode isEqualToString:@"random"]) return NO;
    }
    id rawFetchAll = descriptor[@"fetchall"];
    return [rawFetchAll respondsToSelector:@selector(boolValue)] && [rawFetchAll boolValue];
}

static NSString* WebWallpaperCanonicalLocalPath(NSString* rawPath,
                                                NSString* baseDirectory,
                                                BOOL directory) {
    if (![rawPath isKindOfClass:[NSString class]] || !rawPath.length) return nil;
    NSString* path = rawPath;
    if ([path hasPrefix:@"file:"]) path = [NSURL URLWithString:path].path ?: @"";
    if (![path isAbsolutePath]) {
        if (!baseDirectory.length) return nil;
        path = [baseDirectory stringByAppendingPathComponent:path];
    }
    path = [NSURL fileURLWithPath:path].URLByResolvingSymlinksInPath.path.stringByStandardizingPath;
    BOOL isDirectory = NO;
    if (![[NSFileManager defaultManager] fileExistsAtPath:path isDirectory:&isDirectory] ||
        isDirectory != directory) return nil;
    return path;
}

static BOOL WebWallpaperDirectoryAcceptsPath(NSDictionary* descriptor, NSString* path) {
    static NSSet<NSString*>* imageExtensions;
    static NSSet<NSString*>* videoExtensions;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        imageExtensions = [NSSet setWithArray:@[
            @"jpg", @"jpeg", @"png", @"pnga", @"bmp", @"gif", @"tga", @"webp", @"svg"
        ]];
        videoExtensions = [NSSet setWithArray:@[
            @"mp4", @"m4v", @"mov", @"webm", @"ogv", @"ogg"
        ]];
    });
    NSString* fileType = [descriptor[@"filetype"] isKindOfClass:[NSString class]]
        ? [descriptor[@"filetype"] lowercaseString] : @"";
    NSString* extension = path.pathExtension.lowercaseString;
    if ([fileType isEqualToString:@"image"] || [fileType isEqualToString:@"images"]) {
        return [imageExtensions containsObject:extension];
    }
    if ([fileType isEqualToString:@"video"] || [fileType isEqualToString:@"videos"]) {
        return [videoExtensions containsObject:extension];
    }
    return [imageExtensions containsObject:extension] || [videoExtensions containsObject:extension];
}

static NSString* WebWallpaperDataURIForPath(NSString* path) {
    if (!path.length) return @"";
    NSData* data = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil];
    if (!data.length) return @"";
    NSString* extension = path.pathExtension.lowercaseString;
    NSString* mime = @"image/png";
    if ([extension isEqualToString:@"jpg"] || [extension isEqualToString:@"jpeg"]) mime = @"image/jpeg";
    else if ([extension isEqualToString:@"gif"]) mime = @"image/gif";
    else if ([extension isEqualToString:@"webp"]) mime = @"image/webp";
    return [NSString stringWithFormat:@"data:%@;base64,%@", mime,
            [data base64EncodedStringWithOptions:0]];
}

static NSString* WebWallpaperCSSColor(const float color[3]) {
    const int r = (int)std::lround(std::clamp(color[0], 0.0f, 1.0f) * 255.0f);
    const int g = (int)std::lround(std::clamp(color[1], 0.0f, 1.0f) * 255.0f);
    const int b = (int)std::lround(std::clamp(color[2], 0.0f, 1.0f) * 255.0f);
    return [NSString stringWithFormat:@"rgb(%d, %d, %d)", r, g, b];
}

static NSString* WebWallpaperHighContrastCSSColor(const float color[3], BOOL hasColor) {
    if (!hasColor) return @"rgb(255, 255, 255)";
    auto linear = [](float component) {
        component = std::clamp(component, 0.0f, 1.0f);
        return component <= 0.04045f
            ? component / 12.92f
            : std::pow((component + 0.055f) / 1.055f, 2.4f);
    };
    const float luminance = 0.2126f * linear(color[0]) +
        0.7152f * linear(color[1]) + 0.0722f * linear(color[2]);
    return luminance > 0.179f ? @"rgb(0, 0, 0)" : @"rgb(255, 255, 255)";
}

@interface WebWallpaperPlayer () <WKNavigationDelegate, WKScriptMessageHandler> {
    WebWallpaperPassthroughView* _webView;
    WebWallpaperSchemeHandler* _schemeHandler;
    __weak NSView* _hostView;
    NSMutableDictionary<NSString*, NSDictionary*>* _properties;
    NSMutableDictionary<NSString*, NSDictionary*>* _propertyDescriptors;
    NSMutableDictionary<NSString*, NSDictionary<NSString*, NSString*>*>* _directorySnapshots;
    NSMutableDictionary<NSString*, NSArray<NSString*>*>* _directoryFileLists;
    NSMutableDictionary<NSString*, NSNumber*>* _directoryFileListTimes;
    NSMutableDictionary<NSString*, NSString*>* _directoryFileListRoots;
    NSMutableArray<NSDictionary*>* _pendingDirectoryRequests;
    dispatch_source_t _updateTimer;
    BOOL _loaded;
    BOOL _muted;
    BOOL _supportsAudioProcessing;
    BOOL _hasAudioListener;
    BOOL _hasMediaListener;
    BOOL _hasFetchAllDirectories;
    BOOL _invalidated;
    BOOL _audioEvaluationInFlight;
    BOOL _playbackEnabled;
    double _preferredFramesPerSecond;
    double _renderScale;
    double _lastDirectoryScanTime;
    std::string _lastMediaPropertiesKey;
    std::string _lastMediaThumbnailKey;
    std::string _lastMediaPlaybackKey;
    std::string _lastMediaTimelineKey;
    std::string _lastThumbnailMediaKey;
    NSString* _lastThumbnailDataURI;
    BOOL _mediaStatusSent;
}
@property(nonatomic, readwrite, copy) NSURL* projectURL;
@property(nonatomic, readwrite, copy) NSURL* contentURL;
- (void)applyRenderScale;
- (void)refreshExternalFileAccess;
- (NSArray<NSString*>*)directoryFilesForPropertyNamed:(NSString*)name forceRefresh:(BOOL)forceRefresh;
- (void)scanDirectoryPropertiesForced:(BOOL)forced;
- (void)replyToRandomDirectoryRequest:(NSNumber*)requestID propertyName:(NSString*)name;
@end

@implementation WebWallpaperPlayer

- (instancetype)initWithProjectURL:(NSURL*)projectURL
                          contentURL:(NSURL*)contentURL
                              muted:(BOOL)muted
                  propertyOverrides:(NSDictionary<NSString*, NSString*>*)overrides
                               error:(NSError**)error {
    self = [super init];
    if (!self) return nil;
    if (!projectURL.isFileURL || !contentURL.isFileURL || !projectURL.path.length || !contentURL.path.length) {
        if (error) {
            *error = [NSError errorWithDomain:kWebWallpaperErrorDomain code:1
                                     userInfo:@{NSLocalizedDescriptionKey: @"无效的本地 web 壁纸 URL"}];
        }
        return nil;
    }
    BOOL isDirectory = NO;
    if (![[NSFileManager defaultManager] fileExistsAtPath:contentURL.path isDirectory:&isDirectory] || isDirectory) {
        if (error) {
            NSString* message = [NSString stringWithFormat:@"web 入口文件不存在: %@", contentURL.path];
            *error = [NSError errorWithDomain:kWebWallpaperErrorDomain code:2
                                     userInfo:@{NSLocalizedDescriptionKey: message}];
        }
        return nil;
    }

    NSData* projectData = [NSData dataWithContentsOfURL:projectURL options:0 error:error];
    NSDictionary* project = projectData ? [NSJSONSerialization JSONObjectWithData:projectData options:0 error:error] : nil;
    if (![project isKindOfClass:[NSDictionary class]]) {
        if (error && !*error) {
            *error = [NSError errorWithDomain:kWebWallpaperErrorDomain code:3
                                     userInfo:@{NSLocalizedDescriptionKey: @"web 壁纸 project.json 解析失败"}];
        }
        return nil;
    }

    _projectURL = [projectURL copy];
    _contentURL = [contentURL copy];
    _muted = muted;
    _playbackEnabled = NO;
    _preferredFramesPerSecond = 60.0;
    _renderScale = 0.75;
    _properties = [NSMutableDictionary dictionary];
    _propertyDescriptors = [NSMutableDictionary dictionary];
    _directorySnapshots = [NSMutableDictionary dictionary];
    _directoryFileLists = [NSMutableDictionary dictionary];
    _directoryFileListTimes = [NSMutableDictionary dictionary];
    _directoryFileListRoots = [NSMutableDictionary dictionary];
    _pendingDirectoryRequests = [NSMutableArray array];
    _lastDirectoryScanTime = -1000.0;

    NSDictionary* general = [project[@"general"] isKindOfClass:[NSDictionary class]] ? project[@"general"] : nil;
    _supportsAudioProcessing = [general[@"supportsaudioprocessing"] boolValue];
    NSDictionary* descriptors = [general[@"properties"] isKindOfClass:[NSDictionary class]] ? general[@"properties"] : nil;
    [descriptors enumerateKeysAndObjectsUsingBlock:^(NSString* name, id raw, BOOL* stop) {
        (void)stop;
        if (![name isKindOfClass:[NSString class]] || ![raw isKindOfClass:[NSDictionary class]]) return;
        NSDictionary* descriptor = (NSDictionary*)raw;
        id value = descriptor[@"value"];
        if (!value || value == NSNull.null) return;
        _propertyDescriptors[name] = descriptor;
        _properties[name] = WebWallpaperPropertyPayload(descriptor, value);
        NSString* type = [descriptor[@"type"] isKindOfClass:[NSString class]]
            ? [descriptor[@"type"] lowercaseString] : @"";
        if ([type isEqualToString:@"directory"] && WebWallpaperDirectoryUsesFetchAll(descriptor)) {
            _hasFetchAllDirectories = YES;
        }
    }];
    [overrides enumerateKeysAndObjectsUsingBlock:^(NSString* name, NSString* value, BOOL* stop) {
        (void)stop;
        if (![name isKindOfClass:[NSString class]] || ![value isKindOfClass:[NSString class]]) return;
        NSDictionary* descriptor = _propertyDescriptors[name];
        NSString* type = [descriptor[@"type"] isKindOfClass:[NSString class]] ? descriptor[@"type"] : @"";
        id authored = descriptor[@"value"];
        id coerced = WebWallpaperCoerceValue(value, type, authored);
        _properties[name] = WebWallpaperPropertyPayload(descriptor, coerced);
    }];

    WKWebViewConfiguration* configuration = [[WKWebViewConfiguration alloc] init];
    configuration.websiteDataStore = WKWebsiteDataStore.nonPersistentDataStore;
    configuration.mediaTypesRequiringUserActionForPlayback = WKAudiovisualMediaTypeNone;
    configuration.allowsAirPlayForMediaPlayback = NO;
    NSURL* rootURL = _projectURL.URLByDeletingLastPathComponent;
    _schemeHandler = [[WebWallpaperSchemeHandler alloc] initWithRootURL:rootURL];
    [self refreshExternalFileAccess];
    [configuration setURLSchemeHandler:_schemeHandler forURLScheme:@"scene-wallpaper"];
    [configuration.userContentController addScriptMessageHandler:self name:@"sceneMacOSWebLog"];
    [configuration.userContentController addUserScript:[[WKUserScript alloc]
        initWithSource:WebWallpaperBootstrapScript(_muted)
        injectionTime:WKUserScriptInjectionTimeAtDocumentStart
        forMainFrameOnly:YES]];

    _webView = [[WebWallpaperPassthroughView alloc] initWithFrame:NSZeroRect configuration:configuration];
    _webView.navigationDelegate = self;
    _webView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    _webView.wantsLayer = YES;
    _webView.layer.backgroundColor = NSColor.blackColor.CGColor;
    _webView.underPageBackgroundColor = NSColor.blackColor;
    __weak WebWallpaperPlayer* weakSelf = self;
    _webView.backingScaleChangedHandler = ^{
        [weakSelf applyRenderScale];
    };
    [self applyRenderScale];
    NSString* rootPath = rootURL.URLByResolvingSymlinksInPath.path.stringByStandardizingPath;
    NSString* contentPath = _contentURL.URLByResolvingSymlinksInPath.path.stringByStandardizingPath;
    NSString* relativePath = [contentPath substringFromIndex:rootPath.length];
    while ([relativePath hasPrefix:@"/"]) relativePath = [relativePath substringFromIndex:1];
    NSURL* virtualRoot = [NSURL URLWithString:@"scene-wallpaper://local/"];
    NSURL* virtualContentURL = [virtualRoot URLByAppendingPathComponent:relativePath];
    [_webView loadRequest:[NSURLRequest requestWithURL:virtualContentURL]];
    sLog.out("[WebWallpaper] opening ", _contentURL.path.UTF8String);
    return self;
}

- (void)dealloc {
    [self invalidate];
}

- (void)attachToHostView:(NSView*)hostView {
    NSParameterAssert([NSThread isMainThread]);
    if (_invalidated || !hostView) return;
    if (_hostView != hostView || _webView.superview != hostView) {
        [_webView removeFromSuperview];
        _hostView = hostView;
        _webView.frame = hostView.bounds;
        [hostView addSubview:_webView positioned:NSWindowAbove relativeTo:nil];
    }
    _webView.frame = hostView.bounds;
    [self applyRenderScale];
}

- (void)setPreferredFramesPerSecond:(double)value {
    _preferredFramesPerSecond = std::clamp(std::isfinite(value) ? value : 60.0, 1.0, 240.0);
    if (_loaded) [self applyGeneralProperties];
    [self rebuildUpdateTimer];
}

- (double)preferredFramesPerSecond { return _preferredFramesPerSecond; }

- (void)setRenderScale:(double)value {
    _renderScale = std::clamp(std::isfinite(value) ? value : 0.75, 0.5, 1.0);
    if ([NSThread isMainThread]) {
        [self applyRenderScale];
    } else {
        __weak WebWallpaperPlayer* weakSelf = self;
        dispatch_async(dispatch_get_main_queue(), ^{
            [weakSelf applyRenderScale];
        });
    }
}

- (double)renderScale { return _renderScale; }

- (void)refreshExternalFileAccess {
    NSMutableSet<NSString*>* files = [NSMutableSet set];
    NSMutableSet<NSString*>* directories = [NSMutableSet set];
    NSString* projectRoot = _projectURL.URLByDeletingLastPathComponent.path;
    [_propertyDescriptors enumerateKeysAndObjectsUsingBlock:
        ^(NSString* name, NSDictionary* descriptor, BOOL* stop) {
        (void)stop;
        NSString* type = [descriptor[@"type"] isKindOfClass:[NSString class]]
            ? [descriptor[@"type"] lowercaseString] : @"";
        NSString* value = [_properties[name][@"value"] isKindOfClass:[NSString class]]
            ? _properties[name][@"value"] : nil;
        if ([type isEqualToString:@"file"]) {
            NSString* path = WebWallpaperCanonicalLocalPath(value, projectRoot, NO);
            if (path) [files addObject:path];
        } else if ([type isEqualToString:@"directory"]) {
            NSString* path = WebWallpaperCanonicalLocalPath(value, projectRoot, YES);
            if (path) [directories addObject:path];
        }
    }];
    [_schemeHandler setAllowedExternalFilePaths:files directoryPaths:directories];
}

- (NSArray<NSString*>*)directoryFilesForPropertyNamed:(NSString*)name forceRefresh:(BOOL)forceRefresh {
    NSDictionary* descriptor = _propertyDescriptors[name];
    NSString* type = [descriptor[@"type"] isKindOfClass:[NSString class]]
        ? [descriptor[@"type"] lowercaseString] : @"";
    if (![type isEqualToString:@"directory"]) return @[];
    NSString* value = [_properties[name][@"value"] isKindOfClass:[NSString class]]
        ? _properties[name][@"value"] : nil;
    NSString* root = WebWallpaperCanonicalLocalPath(
        value, _projectURL.URLByDeletingLastPathComponent.path, YES);
    if (!root) {
        [_directoryFileLists removeObjectForKey:name];
        [_directoryFileListTimes removeObjectForKey:name];
        [_directoryFileListRoots removeObjectForKey:name];
        return @[];
    }
    const double now = CFAbsoluteTimeGetCurrent();
    NSArray<NSString*>* cached = _directoryFileLists[name];
    NSNumber* cachedTime = _directoryFileListTimes[name];
    if (!forceRefresh && cached && [_directoryFileListRoots[name] isEqualToString:root] &&
        now - cachedTime.doubleValue < 2.0) {
        return cached;
    }

    NSURL* rootURL = [NSURL fileURLWithPath:root isDirectory:YES];
    NSDirectoryEnumerator<NSURL*>* enumerator = [NSFileManager.defaultManager
        enumeratorAtURL:rootURL
        includingPropertiesForKeys:@[NSURLIsRegularFileKey]
        options:(NSDirectoryEnumerationSkipsHiddenFiles |
                 NSDirectoryEnumerationSkipsPackageDescendants)
        errorHandler:^BOOL(NSURL* url, NSError* error) {
            sLog.error("[WebWallpaper] directory property cannot read ",
                       url.path.UTF8String, ": ", error.localizedDescription.UTF8String);
            return YES;
        }];
    NSMutableArray<NSString*>* paths = [NSMutableArray array];
    for (NSURL* url in enumerator) {
        if (paths.count >= 10000) break;
        NSNumber* regular = nil;
        if (![url getResourceValue:&regular forKey:NSURLIsRegularFileKey error:nil] || !regular.boolValue) {
            continue;
        }
        NSString* path = url.URLByResolvingSymlinksInPath.path.stringByStandardizingPath;
        if (![path isEqualToString:root] &&
            ![path hasPrefix:[root stringByAppendingString:@"/"]]) continue;
        if (WebWallpaperDirectoryAcceptsPath(descriptor, path)) [paths addObject:path];
    }
    [paths sortUsingSelector:@selector(compare:)];
    _directoryFileLists[name] = paths;
    _directoryFileListTimes[name] = @(now);
    _directoryFileListRoots[name] = root;
    return paths;
}

- (void)scanDirectoryPropertiesForced:(BOOL)forced {
    if (!_hasFetchAllDirectories || _invalidated) return;
    const double now = CFAbsoluteTimeGetCurrent();
    if (!forced && now - _lastDirectoryScanTime < 2.0) return;
    _lastDirectoryScanTime = now;

    [_propertyDescriptors enumerateKeysAndObjectsUsingBlock:
        ^(NSString* name, NSDictionary* descriptor, BOOL* stop) {
        (void)stop;
        NSString* type = [descriptor[@"type"] isKindOfClass:[NSString class]]
            ? [descriptor[@"type"] lowercaseString] : @"";
        if (![type isEqualToString:@"directory"] ||
            !WebWallpaperDirectoryUsesFetchAll(descriptor)) return;

        NSArray<NSString*>* paths = [self directoryFilesForPropertyNamed:name forceRefresh:YES];
        NSMutableDictionary<NSString*, NSString*>* current = [NSMutableDictionary dictionary];
        for (NSString* path in paths) {
            NSDictionary* attributes = [NSFileManager.defaultManager attributesOfItemAtPath:path error:nil];
            NSNumber* size = attributes[NSFileSize] ?: @0;
            NSDate* modified = attributes[NSFileModificationDate] ?: NSDate.distantPast;
            current[path] = [NSString stringWithFormat:@"%@|%.6f", size,
                             modified.timeIntervalSinceReferenceDate];
        }

        NSDictionary<NSString*, NSString*>* previous = self->_directorySnapshots[name] ?: @{};
        NSMutableArray<NSString*>* changed = [NSMutableArray array];
        NSMutableArray<NSString*>* removed = [NSMutableArray array];
        [current enumerateKeysAndObjectsUsingBlock:^(NSString* path, NSString* signature, BOOL* innerStop) {
            (void)innerStop;
            if (forced || ![previous[path] isEqualToString:signature]) [changed addObject:path];
        }];
        for (NSString* path in previous) {
            if (!current[path]) [removed addObject:path];
        }
        [changed sortUsingSelector:@selector(compare:)];
        [removed sortUsingSelector:@selector(compare:)];
        self->_directorySnapshots[name] = current;

        const char* debug = std::getenv("SCENE_WEB_DEBUG");
        if (debug && debug[0] == '1') {
            sLog.out("[WebWallpaper/Directory] ", name.UTF8String,
                     " files=", (int)current.count,
                     " changed=", (int)changed.count,
                     " removed=", (int)removed.count);
        }

        if (!self->_loaded || (!changed.count && !removed.count)) return;
        NSString* nameJSON = WebWallpaperJSONString(name);
        NSString* changedJSON = WebWallpaperJSONString(changed);
        NSString* removedJSON = WebWallpaperJSONString(removed);
        if (nameJSON.length && changedJSON.length && removedJSON.length) {
            NSString* script = [NSString stringWithFormat:
                @"window.__sceneMacOSDirectoryFilesChanged(%@,%@,%@);",
                nameJSON, changedJSON, removedJSON];
            __weak WebWallpaperPlayer* weakSelf = self;
            dispatch_async(dispatch_get_main_queue(), ^{
                WebWallpaperPlayer* strongSelf = weakSelf;
                if (!strongSelf || strongSelf->_invalidated || !strongSelf->_loaded) return;
                [strongSelf->_webView evaluateJavaScript:script completionHandler:^(id result, NSError* error) {
                    (void)result;
                    const char* debug = std::getenv("SCENE_WEB_DEBUG");
                    if (error && debug && debug[0] == '1') {
                        sLog.error("[WebWallpaper/Directory] callback failed: ",
                                   error.localizedDescription.UTF8String);
                    }
                }];
            });
        }
    }];
}

- (void)replyToRandomDirectoryRequest:(NSNumber*)requestID propertyName:(NSString*)name {
    if (![requestID isKindOfClass:[NSNumber class]] || ![name isKindOfClass:[NSString class]]) return;
    NSArray<NSString*>* paths = [self directoryFilesForPropertyNamed:name forceRefresh:NO];
    NSString* selected = @"";
    if (paths.count) selected = paths[arc4random_uniform((uint32_t)paths.count)];
    const char* debug = std::getenv("SCENE_WEB_DEBUG");
    if (debug && debug[0] == '1') {
        sLog.out("[WebWallpaper/Directory] random ", name.UTF8String,
                 " candidates=", (int)paths.count,
                 " selected=", selected.UTF8String);
    }
    NSString* nameJSON = WebWallpaperJSONString(name);
    NSString* pathJSON = WebWallpaperJSONString(selected);
    if (!nameJSON.length || !pathJSON.length || _invalidated || !_loaded) return;
    NSString* script = [NSString stringWithFormat:
        @"window.__sceneMacOSDirectoryRandomResponse(%lld,%@,%@);",
        requestID.longLongValue, nameJSON, pathJSON];
    __weak WebWallpaperPlayer* weakSelf = self;
    dispatch_async(dispatch_get_main_queue(), ^{
        WebWallpaperPlayer* strongSelf = weakSelf;
        if (!strongSelf || strongSelf->_invalidated || !strongSelf->_loaded) return;
        [strongSelf->_webView evaluateJavaScript:script completionHandler:^(id result, NSError* error) {
            (void)result;
            if (error && debug && debug[0] == '1') {
                sLog.error("[WebWallpaper/Directory] random callback failed: ",
                           error.localizedDescription.UTF8String);
            }
        }];
    });
}

- (void)applyRenderScale {
    NSParameterAssert([NSThread isMainThread]);
    if (_invalidated || !_webView) return;

    CGFloat backingScale = _webView.window.backingScaleFactor;
    if (!(backingScale > 0.0)) backingScale = _hostView.window.backingScaleFactor;
    if (!(backingScale > 0.0)) backingScale = NSScreen.mainScreen.backingScaleFactor;
    if (!(backingScale > 0.0)) backingScale = 1.0;

    // WKWebView's pageZoom is public API and, unlike rewriting canvas width
    // setters, keeps CSS, pointer and WebGL coordinates internally coherent.
    // On a 2x Retina display the three presets map to pageZoom 1.0, 2/3 and
    // 0.5, yielding 0.5x, 0.75x and 1.0x physical backing dimensions for
    // legacy canvases that otherwise render only at AppKit point resolution.
    const double pageZoom = 1.0 / ((double)backingScale * _renderScale);
    const bool changed = std::fabs(_webView.pageZoom - pageZoom) > 0.0001;
    if (changed) {
        _webView.pageZoom = pageZoom;
    }

    const char* debug = std::getenv("SCENE_WEB_DEBUG");
    if (changed && debug && debug[0] == '1') {
        sLog.out("[WebWallpaper] render scale=", _renderScale,
                 " backing scale=", (double)backingScale,
                 " page zoom=", pageZoom);
    }
}

- (void)applyPlaybackStateToPage {
    NSParameterAssert([NSThread isMainThread]);
    if (_invalidated) return;
    if (@available(macOS 12.0, *)) {
        [_webView setAllMediaPlaybackSuspended:!_playbackEnabled completionHandler:^{}];
    }
    if (!_loaded) return;
    NSString* script = [NSString stringWithFormat:
        @"(()=>{const p=%@;const l=window.wallpaperPropertyListener;"
         "if(l&&typeof l.setPaused==='function'){try{l.setPaused(p)}catch(e){console.error(e)}}"
         "window.dispatchEvent(new CustomEvent('wallpaperPlaybackStateChanged',{detail:{paused:p}}));})();",
        _playbackEnabled ? @"false" : @"true"];
    [_webView evaluateJavaScript:script completionHandler:nil];
}

- (void)setPlaybackEnabled:(BOOL)enabled {
    NSParameterAssert([NSThread isMainThread]);
    if (_playbackEnabled == enabled && _loaded) return;
    _playbackEnabled = enabled;
    [self applyPlaybackStateToPage];
    [self rebuildUpdateTimer];
}

- (BOOL)isPlaybackEnabled { return _playbackEnabled; }

- (void)rebuildUpdateTimer {
    NSParameterAssert([NSThread isMainThread]);
    if (_updateTimer) {
        dispatch_source_cancel(_updateTimer);
        _updateTimer = nil;
    }
    if (_invalidated || !_loaded || !_playbackEnabled) return;
    const BOOL wantsAudio = _supportsAudioProcessing && _hasAudioListener;
    const BOOL wantsMedia = _hasMediaListener;
    const BOOL wantsDirectories = _hasFetchAllDirectories;
    if (!wantsAudio && !wantsMedia && !wantsDirectories) return;
    _updateTimer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_main_queue());
    // Wallpaper Engine's browser audio callbacks are cadence data, not a
    // second render loop. Thirty updates per second are enough for responsive
    // FFT visuals and avoid doubling WebKit IPC work on a 60/120 Hz display.
    const double hz = wantsAudio
        ? std::clamp(_preferredFramesPerSecond, 10.0, 30.0)
        : (wantsMedia ? 4.0 : 1.0);
    const uint64_t interval = (uint64_t)std::llround((double)NSEC_PER_SEC / hz);
    dispatch_source_set_timer(_updateTimer, dispatch_time(DISPATCH_TIME_NOW, 0), interval,
                              (uint64_t)(2.0 * NSEC_PER_MSEC));
    __weak WebWallpaperPlayer* weakSelf = self;
    dispatch_source_set_event_handler(_updateTimer, ^{
        WebWallpaperPlayer* strongSelf = weakSelf;
        [strongSelf pushAudioAndMedia];
        [strongSelf scanDirectoryPropertiesForced:NO];
    });
    dispatch_resume(_updateTimer);
}

- (void)applyAllProperties {
    if (!_loaded || _invalidated) return;
    NSString* json = WebWallpaperJSONString(_properties);
    if (json.length) {
        [_webView evaluateJavaScript:[NSString stringWithFormat:@"window.__sceneMacOSApplyUserProperties(%@);", json]
                   completionHandler:nil];
    }
}

- (void)applyGeneralProperties {
    if (!_loaded || _invalidated) return;
    NSDictionary* general = @{ @"fps": @((NSInteger)std::lround(_preferredFramesPerSecond)) };
    NSString* json = WebWallpaperJSONString(general);
    if (json.length) {
        [_webView evaluateJavaScript:[NSString stringWithFormat:@"window.__sceneMacOSApplyGeneralProperties(%@);", json]
                   completionHandler:nil];
    }
}

- (void)applyUserPropertyNamed:(NSString*)name stringValue:(NSString*)value {
    if (!name.length || !value) return;
    NSDictionary* descriptor = _propertyDescriptors[name];
    NSString* type = [descriptor[@"type"] isKindOfClass:[NSString class]] ? descriptor[@"type"] : @"";
    id authored = descriptor[@"value"];
    NSDictionary* property = WebWallpaperPropertyPayload(
        descriptor, WebWallpaperCoerceValue(value, type, authored));
    _properties[name] = property;
    NSString* normalizedType = type.lowercaseString;
    if ([normalizedType isEqualToString:@"file"] ||
        [normalizedType isEqualToString:@"directory"]) {
        [self refreshExternalFileAccess];
    }
    if ([normalizedType isEqualToString:@"directory"]) {
        [_directorySnapshots removeObjectForKey:name];
        [_directoryFileLists removeObjectForKey:name];
        [_directoryFileListTimes removeObjectForKey:name];
        [_directoryFileListRoots removeObjectForKey:name];
    }
    if (!_loaded || _invalidated) return;
    NSString* json = WebWallpaperJSONString(@{ name: property });
    if (json.length) {
        [_webView evaluateJavaScript:[NSString stringWithFormat:@"window.__sceneMacOSApplyUserProperties(%@);", json]
                   completionHandler:nil];
    }
    if ([normalizedType isEqualToString:@"directory"] &&
        WebWallpaperDirectoryUsesFetchAll(descriptor)) {
        [self scanDirectoryPropertiesForced:YES];
    }
}

- (void)pushAudioAndMedia {
    if (_invalidated || !_loaded || !_playbackEnabled) return;
    std::array<float, 64> leftSpectrum{};
    std::array<float, 64> rightSpectrum{};
    const char* audioDisabled = std::getenv("SCENE_AUDIO_DISABLE");
    const bool allowAudio = _supportsAudioProcessing && _hasAudioListener &&
        !(audioDisabled && (audioDisabled[0] == '1' || audioDisabled[0] == 't' || audioDisabled[0] == 'T'));
    bool haveSpectrum = false;
    if (allowAudio) {
        if (const char* fixedLevel = std::getenv("SCENE_AUDIO_LEVEL"); fixedLevel && fixedLevel[0]) {
            const float level = std::clamp((float)std::atof(fixedLevel), 0.0f, 1.0f);
            for (size_t index = 0; index < leftSpectrum.size(); ++index) {
                const float normalized = (float)index / (float)(leftSpectrum.size() - 1);
                const float value = std::clamp(
                    level * std::pow(1.0f - normalized * 0.65f, 1.25f), 0.0f, 1.0f);
                leftSpectrum[index] = value;
                rightSpectrum[index] = value;
            }
            haveSpectrum = true;
        } else {
            haveSpectrum = SceneRuntime::liveSystemAudioSpectrumStereo(leftSpectrum, rightSpectrum);
        }
    }
    if (haveSpectrum && !_audioEvaluationInFlight) {
        NSMutableArray<NSNumber*>* values = [NSMutableArray arrayWithCapacity:128];
        for (float value : leftSpectrum) [values addObject:@(std::clamp(value, 0.0f, 1.0f))];
        for (float value : rightSpectrum) [values addObject:@(std::clamp(value, 0.0f, 1.0f))];
        NSString* json = WebWallpaperJSONString(values);
        if (json.length) {
            _audioEvaluationInFlight = YES;
            __weak WebWallpaperPlayer* weakSelf = self;
            [_webView evaluateJavaScript:[NSString stringWithFormat:@"window.__sceneMacOSDispatchAudio(%@);", json]
                       completionHandler:^(id result, NSError* evaluationError) {
                (void)result; (void)evaluationError;
                WebWallpaperPlayer* strongSelf = weakSelf;
                if (strongSelf) strongSelf->_audioEvaluationInFlight = NO;
            }];
        }
    }
    if (_hasMediaListener) [self pushMediaIfChanged];
}

- (void)pushMediaIfChanged {
    const SceneRuntime::NowPlayingSnapshot snapshot = SceneRuntime::nowPlaying().get();
    const std::string activeKey = snapshot.active ? "1|" : "0|";
    const std::string propertiesKey = activeKey + snapshot.title + "|" + snapshot.artist +
        "|" + snapshot.album;
    const std::string thumbnailKey = activeKey + snapshot.title + "|" + snapshot.artist +
        "|" + snapshot.album + "|" + snapshot.thumbnailPath + "|" +
        (snapshot.hasColors
            ? (std::to_string(snapshot.primaryColor[0]) + "|" +
               std::to_string(snapshot.primaryColor[1]) + "|" +
               std::to_string(snapshot.primaryColor[2]) + "|" +
               std::to_string(snapshot.secondaryColor[0]) + "|" +
               std::to_string(snapshot.secondaryColor[1]) + "|" +
               std::to_string(snapshot.secondaryColor[2]) + "|" +
               std::to_string(snapshot.tertiaryColor[0]) + "|" +
               std::to_string(snapshot.tertiaryColor[1]) + "|" +
               std::to_string(snapshot.tertiaryColor[2]))
            : std::string("no-colors"));
    const std::string playbackKey = activeKey + snapshot.playback;
    const std::string timelineKey = activeKey + std::to_string(snapshot.positionSeconds) + "|" +
        std::to_string(snapshot.durationSeconds);
    const BOOL propertiesChanged = propertiesKey != _lastMediaPropertiesKey;
    const BOOL thumbnailChanged = thumbnailKey != _lastMediaThumbnailKey;
    const BOOL playbackChanged = playbackKey != _lastMediaPlaybackKey;
    const BOOL timelineChanged = timelineKey != _lastMediaTimelineKey;
    if (_mediaStatusSent && !propertiesChanged && !thumbnailChanged &&
        !playbackChanged && !timelineChanged) return;

    NSString* title = [NSString stringWithUTF8String:snapshot.title.c_str()] ?: @"";
    NSString* artist = [NSString stringWithUTF8String:snapshot.artist.c_str()] ?: @"";
    NSString* album = [NSString stringWithUTF8String:snapshot.album.c_str()] ?: @"";
    NSString* playback = [NSString stringWithUTF8String:snapshot.playback.c_str()] ?: @"";
    NSInteger state = 2;
    if (snapshot.active) state = SceneRuntime::playbackStateIsPlaying(snapshot.playback) ? 0 : 1;

    NSString* thumbnailPath = [NSString stringWithUTF8String:snapshot.thumbnailPath.c_str()] ?: @"";
    NSString* thumbnail = @"";
    const std::string thumbnailMediaKey = snapshot.title + "\x1f" + snapshot.artist +
        "\x1f" + snapshot.album + "\x1f" + snapshot.thumbnailPath;
    if (thumbnailPath.length && thumbnailMediaKey != _lastThumbnailMediaKey) {
        _lastThumbnailMediaKey = thumbnailMediaKey;
        _lastThumbnailDataURI = WebWallpaperDataURIForPath(thumbnailPath);
    } else if (!thumbnailPath.length) {
        _lastThumbnailMediaKey.clear();
        _lastThumbnailDataURI = nil;
    }
    if (thumbnailPath.length) thumbnail = _lastThumbnailDataURI ?: @"";

    NSString* primary = snapshot.hasColors ? WebWallpaperCSSColor(snapshot.primaryColor) : @"";
    NSString* secondary = snapshot.hasColors ? WebWallpaperCSSColor(snapshot.secondaryColor) : @"";
    NSString* tertiary = snapshot.hasColors ? WebWallpaperCSSColor(snapshot.tertiaryColor) : @"";
    NSString* highContrast = WebWallpaperHighContrastCSSColor(
        snapshot.primaryColor, snapshot.hasColors);
    NSMutableDictionary* payload = [NSMutableDictionary dictionary];
    if (!_mediaStatusSent) {
        payload[@"status"] = @{ @"enabled": @YES };
        _mediaStatusSent = YES;
    }
    if (propertiesChanged) {
        payload[@"properties"] = @{
            @"title": title, @"artist": artist, @"albumTitle": album,
            @"albumArtist": artist, @"subTitle": album, @"genres": @"", @"contentType": @"music"
        };
        _lastMediaPropertiesKey = propertiesKey;
    }
    if (thumbnailChanged) {
        payload[@"thumbnail"] = @{
            @"thumbnail": thumbnail, @"primaryColor": primary,
            @"secondaryColor": secondary, @"tertiaryColor": tertiary,
            @"textColor": highContrast, @"highContrastColor": highContrast
        };
        _lastMediaThumbnailKey = thumbnailKey;
    }
    if (playbackChanged) {
        payload[@"playback"] = @{ @"state": @(state), @"name": playback };
        _lastMediaPlaybackKey = playbackKey;
    }
    if (timelineChanged) {
        payload[@"timeline"] = @{
            @"position": @(snapshot.positionSeconds),
            @"duration": @(snapshot.durationSeconds)
        };
        _lastMediaTimelineKey = timelineKey;
    }
    NSString* json = WebWallpaperJSONString(payload);
    if (json.length) {
        [_webView evaluateJavaScript:[NSString stringWithFormat:@"window.__sceneMacOSDispatchMedia(%@);", json]
                   completionHandler:nil];
    }
}

- (void)sendPointerEvent:(NSString*)type down:(BOOL)down x:(double)x y:(double)y {
    if (_invalidated || !_loaded) return;
    NSDictionary* payload = @{
        @"type": type, @"down": @(down),
        @"x": @(std::clamp(x, 0.0, 1.0)), @"y": @(std::clamp(y, 0.0, 1.0))
    };
    NSString* json = WebWallpaperJSONString(payload);
    if (json.length) {
        [_webView evaluateJavaScript:[NSString stringWithFormat:@"window.__sceneMacOSPointer(%@);", json]
                   completionHandler:nil];
    }
}

- (void)sendPointerMovedNormalizedX:(double)x y:(double)y {
    [self sendPointerEvent:@"mousemove" down:NO x:x y:y];
}

- (void)sendPointerButtonDown:(BOOL)down normalizedX:(double)x y:(double)y {
    [self sendPointerEvent:(down ? @"mousedown" : @"mouseup") down:down x:x y:y];
}

- (void)sendClickNormalizedX:(double)x y:(double)y {
    [self sendPointerEvent:@"click" down:NO x:x y:y];
}

- (void)webView:(WKWebView*)webView didStartProvisionalNavigation:(WKNavigation*)navigation {
    (void)webView; (void)navigation;
    _loaded = NO;
    _hasAudioListener = NO;
    _hasMediaListener = NO;
    [_pendingDirectoryRequests removeAllObjects];
    _lastMediaPropertiesKey.clear();
    _lastMediaThumbnailKey.clear();
    _lastMediaPlaybackKey.clear();
    _lastMediaTimelineKey.clear();
    _mediaStatusSent = NO;
    [self rebuildUpdateTimer];
}

- (void)webView:(WKWebView*)webView didFinishNavigation:(WKNavigation*)navigation {
    (void)webView; (void)navigation;
    if (_invalidated) return;
    _loaded = YES;
    [self applyAllProperties];
    [self applyGeneralProperties];
    [_webView evaluateJavaScript:[NSString stringWithFormat:@"window.__sceneMacOSSetMuted(%@);",
                                                           _muted ? @"true" : @"false"]
               completionHandler:nil];
    [self applyPlaybackStateToPage];
    if (_hasMediaListener) [self pushMediaIfChanged];
    [self scanDirectoryPropertiesForced:YES];
    NSArray<NSDictionary*>* pendingDirectoryRequests = [_pendingDirectoryRequests copy];
    [_pendingDirectoryRequests removeAllObjects];
    for (NSDictionary* request in pendingDirectoryRequests) {
        [self replyToRandomDirectoryRequest:request[@"requestId"]
                               propertyName:request[@"propertyName"]];
    }
    [self rebuildUpdateTimer];
    sLog.out("[WebWallpaper] ready ", _contentURL.path.UTF8String,
             " properties=", (int)_properties.count);
    const char* debug = std::getenv("SCENE_WEB_DEBUG");
    if (debug && debug[0] == '1') {
        __weak WebWallpaperPlayer* weakSelf = self;
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(2.0 * NSEC_PER_SEC)),
                       dispatch_get_main_queue(), ^{
            WebWallpaperPlayer* strongSelf = weakSelf;
            if (!strongSelf || strongSelf->_invalidated) return;
            NSString* script =
                @"JSON.stringify({title:document.title,ready:document.readyState,"
                 "bodyChildren:document.body?document.body.children.length:-1,"
                 "rootChildren:document.getElementById('root')?document.getElementById('root').children.length:-1,"
                 "devicePixelRatio:window.devicePixelRatio,"
                 "innerSize:[window.innerWidth,window.innerHeight],"
                 "canvases:Array.from(document.querySelectorAll('canvas')).map(c=>({"
                 "id:c.id,className:c.className,css:[c.clientWidth,c.clientHeight],"
                 "backing:[c.width,c.height]})),"
                 "audioListeners:window.__sceneMacOSWallpaperBridge.audio.length,"
                 "webglLocationCache:window.__sceneMacOSWallpaperBridge.webglLocationCache,"
                 "media:Array.from(window.__sceneMacOSWallpaperBridge.media||[]).map(e=>({"
                 "src:e.currentSrc||e.src,paused:e.paused,muted:e.muted,"
                 "readyState:e.readyState,error:e.error?e.error.code:0})),"
                 "propertyListener:!!window.wallpaperPropertyListener,"
                 "contractResult:window.__contractResult||null,"
                 "contractEvents:window.__contractEvents||null,"
                 "bodySize:document.body?[document.body.clientWidth,document.body.clientHeight]:[]})";
            [strongSelf->_webView evaluateJavaScript:script completionHandler:^(id result, NSError* error) {
                NSString* value = [result isKindOfClass:[NSString class]] ? result : [result description];
                sLog.out("[WebWallpaper/Debug] ",
                         error ? error.localizedDescription.UTF8String : value.UTF8String);
            }];
        });
    }
}

- (void)userContentController:(WKUserContentController*)userContentController
      didReceiveScriptMessage:(WKScriptMessage*)message {
    (void)userContentController;
    NSDictionary* body = [message.body isKindOfClass:[NSDictionary class]] ? message.body : nil;
    NSString* kind = [body[@"kind"] isKindOfClass:[NSString class]] ? body[@"kind"] : @"message";
    NSString* detail = [body[@"detail"] isKindOfClass:[NSString class]] ? body[@"detail"] : [message.body description];
    if ([kind isEqualToString:@"directory-random"]) {
        NSNumber* requestID = [body[@"requestId"] isKindOfClass:[NSNumber class]]
            ? body[@"requestId"] : nil;
        if (!_loaded && requestID && detail.length) {
            [_pendingDirectoryRequests addObject:@{
                @"requestId": requestID,
                @"propertyName": detail
            }];
            return;
        }
        [self replyToRandomDirectoryRequest:requestID propertyName:detail];
        return;
    }
    if ([kind isEqualToString:@"listener"]) {
        if ([detail isEqualToString:@"audio"]) _hasAudioListener = YES;
        else _hasMediaListener = YES;
        [self rebuildUpdateTimer];
        return;
    }
    sLog.error("[WebWallpaper/JS] ", kind.UTF8String, ": ", detail.UTF8String);
}

- (void)webView:(WKWebView*)webView didFailNavigation:(WKNavigation*)navigation withError:(NSError*)error {
    (void)webView; (void)navigation;
    sLog.error("[WebWallpaper] navigation failed: ", error.localizedDescription.UTF8String);
}

- (void)webView:(WKWebView*)webView
    decidePolicyForNavigationAction:(WKNavigationAction*)navigationAction
                    decisionHandler:(void (^)(WKNavigationActionPolicy))decisionHandler {
    (void)webView;
    NSURL* url = navigationAction.request.URL;
    const BOOL networkURL = [url.scheme isEqualToString:@"http"] || [url.scheme isEqualToString:@"https"];
    if (networkURL && (!navigationAction.targetFrame || navigationAction.targetFrame.isMainFrame)) {
        sLog.error("[WebWallpaper] blocked top-level network navigation to ",
                   url.absoluteString.UTF8String);
        decisionHandler(WKNavigationActionPolicyCancel);
        return;
    }
    if (!url || [url.scheme isEqualToString:@"about"] || [url.scheme isEqualToString:@"data"] ||
        [url.scheme isEqualToString:@"blob"] || networkURL ||
        [url.scheme isEqualToString:@"scene-wallpaper"]) {
        decisionHandler(WKNavigationActionPolicyAllow);
        return;
    }
    if (url.isFileURL) {
        NSString* root = self.projectURL.URLByDeletingLastPathComponent.URLByResolvingSymlinksInPath.path.stringByStandardizingPath;
        NSString* candidate = url.URLByResolvingSymlinksInPath.path.stringByStandardizingPath;
        if ([candidate isEqualToString:root] || [candidate hasPrefix:[root stringByAppendingString:@"/"]]) {
            decisionHandler(WKNavigationActionPolicyAllow);
            return;
        }
    }
    sLog.error("[WebWallpaper] blocked navigation to ", url.absoluteString.UTF8String);
    decisionHandler(WKNavigationActionPolicyCancel);
}

- (void)invalidate {
    NSParameterAssert([NSThread isMainThread]);
    if (_invalidated) return;
    _invalidated = YES;
    if (_updateTimer) {
        dispatch_source_cancel(_updateTimer);
        _updateTimer = nil;
    }
    _webView.navigationDelegate = nil;
    [_webView stopLoading];
    [_webView removeFromSuperview];
    [_webView.configuration.userContentController removeAllUserScripts];
    [_webView.configuration.userContentController removeScriptMessageHandlerForName:@"sceneMacOSWebLog"];
    _hostView = nil;
    _webView = nil;
    _schemeHandler = nil;
}

@end
