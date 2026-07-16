#import "SceneAppController.h"
#import "MetalView.h"
#import "MacApp/Wallpaper/VideoWallpaperPlayer.h"
#import "MacApp/Wallpaper/WebWallpaperPlayer.h"

#import <Metal/Metal.h>
#if defined(__has_include) && __has_include(<MetalFX/MetalFX.h>)
#import <MetalFX/MetalFX.h>
#endif

#import <Cocoa/Cocoa.h>
#import <CoreVideo/CoreVideo.h>
#import <malloc/malloc.h>

#include <atomic>
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

#include "Metal/MetalRenderer.h"
#include "Metal/PlaybackTransition.h"
#include "Metal/SignpostScope.h"
#include "MacApp/Wallpaper/WallpaperProjectDescriptor.h"
#include "DisplayLinkPolicy.h"
#include "DrawableCountPolicy.h"
#include "SceneRuntime/SceneLoader.h"
#include "SceneRuntime/ViewportPlacement.h"

#include "WallpaperEngine/Assets/AssetLocator.h"
#include "WallpaperEngine/FileSystem/Container.h"
#include "WallpaperEngine/Logging/Log.h"
#include "WallpaperEngine/Data/Model/DynamicValue.h"
#include "WallpaperEngine/Data/Model/UserSetting.h"
#include "WallpaperEngine/Data/Model/Types.h"
#include "WallpaperEngine/Data/Model/Property.h"

static NSString* const kSceneAppErrorDomain = @"SceneAppController";
NSNotificationName const SceneAppControllerPreviewDidCloseNotification = @"SceneAppControllerPreviewDidCloseNotification";

static glm::vec2 clampMouse01(glm::vec2 p) {
    p.x = std::max(0.0f, std::min(1.0f, p.x));
    p.y = std::max(0.0f, std::min(1.0f, p.y));
    return p;
}

static SceneRuntime::ViewportScaleMode viewportScaleModeForOutput(Metal::OutputScalingMode mode) {
    switch (mode) {
        case Metal::OutputScalingMode::Stretch:
            return SceneRuntime::ViewportScaleMode::Stretch;
        case Metal::OutputScalingMode::Contain:
            return SceneRuntime::ViewportScaleMode::Contain;
        case Metal::OutputScalingMode::Cover:
            return SceneRuntime::ViewportScaleMode::Cover;
    }
    return SceneRuntime::ViewportScaleMode::Cover;
}

static VideoWallpaperScalingMode videoScalingModeForOutput(Metal::OutputScalingMode mode) {
    switch (mode) {
        case Metal::OutputScalingMode::Stretch:
            return VideoWallpaperScalingModeStretch;
        case Metal::OutputScalingMode::Contain:
            return VideoWallpaperScalingModeContain;
        case Metal::OutputScalingMode::Cover:
            return VideoWallpaperScalingModeCover;
    }
    return VideoWallpaperScalingModeCover;
}

static bool viewportOrthoProjectionEnabledForMouseRemap() {
    static const bool enabled = [] {
        const char* s = std::getenv("SCENE_VIEWPORT_ORTHO_PROJECTION");
        return s ? (s[0] == '1' && s[1] == '\0') : true;
    }();
    return enabled;
}

static glm::vec2 remapMouseForOutputScaling(glm::vec2 input,
                                            CGSize drawableSize,
                                            glm::vec2 orthoSize,
                                            Metal::OutputScalingMode mode) {
    input = clampMouse01(input);
    if (mode == Metal::OutputScalingMode::Cover && viewportOrthoProjectionEnabledForMouseRemap()) {
        return input;
    }
    const float outW = std::max((float)drawableSize.width, 1.0f);
    const float outH = std::max((float)drawableSize.height, 1.0f);
    const glm::vec2 orthoSafe(std::max(orthoSize.x, 1.0f), std::max(orthoSize.y, 1.0f));
    const glm::vec2 outputSize(outW, outH);
    const auto scaleMode = viewportScaleModeForOutput(mode);
    const glm::vec2 sceneTargetSize =
        SceneRuntime::outputScaledSourceSize(orthoSafe, outputSize, scaleMode);
    const SceneRuntime::ViewportPlacement placement =
        SceneRuntime::computeViewportPlacement(sceneTargetSize, outputSize, scaleMode);
    return placement.destination01ToSource01(input);
}

static void applyMouseInputToRuntime(SceneRuntime::SceneRuntime& runtime,
                                     const std::optional<glm::vec2>& input,
                                     CAMetalLayer* layer,
                                     Metal::OutputScalingMode mode) {
    if (!input.has_value()) return;
    const CGSize drawableSize = layer ? layer.drawableSize : CGSizeZero;
    const glm::vec2 pos = remapMouseForOutputScaling(*input, drawableSize, runtime.orthoSize, mode);
    if (runtime.mousePos01.has_value() && !runtime.mousePos01Last.has_value()) {
        runtime.mousePos01Last = runtime.mousePos01;
    }
    runtime.mousePos01 = pos;
    runtime.mouseInputActive = true;
}

static bool cacheDebugEnabled() {
    const char* s = ::getenv("SCENE_CACHE_DEBUG");
    return s && s[0] == '1' && s[1] == '\0';
}

@interface SceneComponent ()
@property(nonatomic) NSInteger componentId;
@property(nonatomic, copy) NSString* name;
@property(nonatomic, copy) NSString* type;
@property(nonatomic, getter=isVisible) BOOL visible;
@end

@implementation SceneComponent
- (instancetype)initWithId:(NSInteger)componentId name:(NSString*)name type:(NSString*)type visible:(BOOL)visible {
    self = [super init];
    if (self) {
        _componentId = componentId;
        _name = [name copy];
        _type = [type copy];
        _visible = visible;
    }
    return self;
}
@end

@interface SceneProperty ()
@property(nonatomic, copy) NSString* name;
@property(nonatomic, copy) NSString* text;
@property(nonatomic, getter=isEnabled) BOOL enabled;
@end

@implementation SceneProperty
- (instancetype)initWithName:(NSString*)name text:(NSString*)text enabled:(BOOL)enabled {
    self = [super init];
    if (self) {
        _name = [name copy];
        _text = [text copy];
        _enabled = enabled;
    }
    return self;
}
@end

@interface SceneAppController () <NSWindowDelegate> {
    std::unique_ptr<WallpaperEngine::Assets::AssetLocator> _assets;
    SceneRuntime::SceneRuntime _scene;
    std::unique_ptr<Metal::MetalRenderer> _renderer;
    VideoWallpaperPlayer* _videoPlayer;
    std::atomic_bool _mainVideoActive;
    WebWallpaperPlayer* _webPlayer;
    std::atomic_bool _mainWebActive;
    double _webRenderScale;
    std::unique_ptr<WallpaperEngine::Assets::AssetLocator> _previewAssets;
    SceneRuntime::SceneRuntime _previewScene;
    std::filesystem::path _previewProjectJsonPath;
    std::string _previewProjectKey;
    VideoWallpaperPlayer* _previewVideoPlayer;
    std::atomic_bool _previewVideoActive;
    WebWallpaperPlayer* _previewWebPlayer;
    std::atomic_bool _previewWebActive;
    std::optional<std::filesystem::path> _assetsDirectoryOverride;
    // Per-wallpaper user-property overrides applied to a scene before shader compile
    // (see -setPersistedPropertyOverrides:).  Mutated/read only on _renderQueue.
    std::unordered_map<std::string, std::string> _propertyOverrides;
    std::unique_ptr<Metal::MetalRenderer> _previewRenderer;
    std::optional<glm::vec2> _wallpaperMouseInput01;
    std::optional<glm::vec2> _previewMouseInput01;

    CVDisplayLinkRef _displayLink;
    // The CoreVideo object is created, started, stopped and released only on
    // the main thread. Render/backend state is mirrored into atomics so a
    // render-queue transition can request a fresh main-thread policy decision
    // without dereferencing renderer pointers across queues.
    BOOL _displayLinkRunning;
    std::atomic_bool _displayLinkShutdown;
    std::atomic_bool _displayLinkPolicyUpdatePending;
    std::atomic_bool _displayLinkLifetimeRequested;
    std::atomic_bool _mainSceneRendererActive;
    std::atomic_bool _previewSceneRendererActive;
    Metal::MetalRendererOptions _options;
    dispatch_queue_t _renderQueue;
    void* _renderQueueKey;
    dispatch_source_t _memoryPressureSource;
    std::atomic_bool _renderInFlight;

    std::filesystem::path _projectJsonPath;
    std::filesystem::path _launchCwd;
    CAMetalLayer* _layer;
    CAMetalLayer* _previewLayer;
    __weak NSView* _hostView;
    __weak NSView* _previewHostView;
    NSWindow* _previewWindow;
    BOOL _isLoading;
    std::atomic_bool _paused;
    std::atomic_bool _previewPaused;
    // User-facing target (1 = running, 0 = stopped) is separate from the
    // steady-state suspension flag. A pause request keeps display-link ticks
    // alive at the target render cadence while animation/video rate ramps
    // down; only the frame that reaches the exact zero endpoint flips
    // _wallpaperPlaybackSuspended.
    std::atomic<double> _playbackScaleTarget;
    std::atomic_bool _wallpaperPlaybackSuspended;

    // Top-level video projects do not own a MetalRenderer, so the controller
    // carries the same playback ramp for their AVPlayer backend. Scene
    // projects use MetalRenderer's scale and forward it to material videos.
    std::atomic<double> _videoPlaybackScale;
    std::atomic_bool _videoPlaybackClockResetPending;
    double _videoPlaybackClockPrev;

    // Window-occlusion pause — suspends drawFrame when the target
    // NSWindow is fully occluded (covered by other apps, on a
    // hidden Space, or the display is asleep).  Both flags default
    // false (visible); updated via NSWindowDidChangeOcclusionState
    // notifications.  This is the single biggest practical power
    // win for a 24/7 wallpaper: when the user is working on a
    // full-screen app, we go to 0% GPU for this process instead of
    // continuing to render frames no one can see.
    std::atomic_bool _mainWindowOccluded;
    std::atomic_bool _previewWindowOccluded;
    id _occlusionObserver;  // NSObjectProtocol
}
- (void)applyPropertyOverridesToScene:(SceneRuntime::SceneRuntime&)scene;
- (void)markRenderersDirtyOnQueue;
- (void)markWallpaperInteractionOnQueue;
- (void)markPreviewInteractionOnQueue;
- (void)invalidateWallpaperMetalFXAutoOnQueue;
- (void)invalidatePreviewMetalFXAutoOnQueue;
- (void)handleMemoryPressureEvent:(unsigned long)data;
- (void)syncVideoPlaybackState;
- (void)syncEmbeddedVideoPlaybackStateOnQueue;
- (void)requestDisplayLinkPolicyUpdate;
- (void)applyDisplayLinkPolicyOnMainThread;
- (void)destroyDisplayLinkOnMainThread;
- (SceneMacOS::DisplayLinkPolicyState)displayLinkPolicyState;
- (BOOL)isWallpaperSurfaceSuspended;
- (BOOL)isPreviewSurfaceSuspended;
- (void)clearMainVideoPlayer;
- (void)clearPreviewVideoPlayer;
- (void)clearMainWebPlayer;
- (void)clearPreviewWebPlayer;
- (NSDictionary<NSString*, NSString*>*)persistedPropertyOverridesSnapshot;
- (BOOL)installMainVideoAtURL:(NSURL*)contentURL
                    projectURL:(NSURL*)projectURL
                         error:(NSError**)error;
- (BOOL)installPreviewVideoAtURL:(NSURL*)contentURL
                       projectURL:(NSURL*)projectURL
                             key:(NSString*)key
                           error:(NSError**)error;
- (BOOL)installMainWebAtURL:(NSURL*)contentURL
                  projectURL:(NSURL*)projectURL
                       error:(NSError**)error;
- (BOOL)installPreviewWebAtURL:(NSURL*)contentURL
                     projectURL:(NSURL*)projectURL
                            key:(NSString*)key
                          error:(NSError**)error;
@end

@implementation SceneAppController

- (void)closePreviewSessionRetainingWindow {
    _previewPaused = true;
    _previewWindowOccluded = true;
    _previewVideoActive = false;
    _previewWebActive = false;
    [self requestDisplayLinkPolicyUpdate];

    auto teardownPreview = ^{
        @autoreleasepool {
            _previewRenderer.reset();
            _previewSceneRendererActive = false;
            _previewAssets.reset();
            _previewScene = SceneRuntime::SceneRuntime();
            _previewProjectKey.clear();
            _previewProjectJsonPath.clear();
        }
        [self requestDisplayLinkPolicyUpdate];
    };
    if (dispatch_get_specific(_renderQueueKey)) {
        teardownPreview();
    } else {
        dispatch_sync(_renderQueue, teardownPreview);
    }

    auto cleanupPreviewWindow = ^{
        [self clearPreviewVideoPlayer];
        [self clearPreviewWebPlayer];
        NSWindow* window = _previewWindow;
        CAMetalLayer* layer = _previewLayer;
        NSView* contentView = window ? window.contentView : nil;
        if ([contentView isKindOfClass:[MetalView class]]) {
            MetalView* metalView = (MetalView*)contentView;
            metalView.drawableSizeChangedHandler = nil;
            metalView.mouseNormalizedHandler = nil;
        }
        if (layer) {
            layer.drawableSize = CGSizeZero;
            layer.device = nil;
        }
        if ([contentView isKindOfClass:[MetalView class]]) {
            ((MetalView*)contentView).wantsLayer = NO;
        }
        if (window) {
            window.delegate = nil;
            [window orderOut:nil];
            [window setContentView:nil];
        }
        _previewLayer = nil;
        _previewHostView = nil;
        _previewWindow = nil;
        if (window) {
            [[NSNotificationCenter defaultCenter] postNotificationName:SceneAppControllerPreviewDidCloseNotification object:self];
        }
        malloc_zone_pressure_relief(nullptr, 0);
    };
    if ([NSThread isMainThread]) {
        cleanupPreviewWindow();
    } else {
        dispatch_async(dispatch_get_main_queue(), cleanupPreviewWindow);
    }
    if (cacheDebugEnabled()) {
        sLog.out("[CacheDebug] Preview close end");
    }
}

namespace {
static std::string projectKeyFromURL(NSURL* url) {
    if (!url) return {};
    const char* fsRep = url.fileSystemRepresentation;
    if (!fsRep || !fsRep[0]) return {};
    try {
        return std::filesystem::absolute(fsRep).string();
    } catch (...) {
        return {};
    }
}

enum class WallpaperLoadKind {
    Scene,
    Video,
    Web,
};

struct WallpaperLoadResult {
    WallpaperLoadKind kind = WallpaperLoadKind::Scene;
    std::unique_ptr<WallpaperEngine::Assets::AssetLocator> assets;
    SceneRuntime::SceneRuntime scene;
    std::filesystem::path projectJsonPath;
    std::filesystem::path videoPath;
    std::filesystem::path webPath;
};

static bool isDirectoryPath(const std::filesystem::path& path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec) && std::filesystem::is_directory(path, ec);
}

static std::optional<std::filesystem::path> findAssetsDir(const std::filesystem::path& start) {
    std::filesystem::path p = start;
    for (int i = 0; i < 8; i++) {
        const auto cand = p / "assets";
        if (isDirectoryPath(cand)) return cand;
        if (!p.has_parent_path()) break;
        p = p.parent_path();
    }
    return std::nullopt;
}

static std::optional<std::filesystem::path> resolveAssetsDir(const std::filesystem::path& launchCwd,
                                                             const std::optional<std::filesystem::path>& configuredAssetsDir,
                                                             NSError** error) {
    if (configuredAssetsDir.has_value()) {
        if (isDirectoryPath(*configuredAssetsDir)) {
            return *configuredAssetsDir;
        }
        if (error) {
            NSString* msg = [NSString stringWithFormat:@"配置的全局 assets 目录不存在: %s", configuredAssetsDir->string().c_str()];
            *error = [NSError errorWithDomain:kSceneAppErrorDomain code:4 userInfo:@{NSLocalizedDescriptionKey: msg}];
        }
        return std::nullopt;
    }

    const auto fixedAssetsDir = launchCwd / "assets";
    if (isDirectoryPath(fixedAssetsDir)) {
        return fixedAssetsDir;
    }

    auto assetsDir = findAssetsDir(launchCwd);
    if (assetsDir.has_value()) {
        sLog.out("[WARN] ./assets not found at launchCwd; using fallback assets dir: ", assetsDir->string());
    }
    return assetsDir;
}

static bool buildWallpaperForURL(NSURL* url,
                                 const std::filesystem::path& launchCwd,
                                 const std::optional<std::filesystem::path>& configuredAssetsDir,
                                 WallpaperLoadResult& out,
                                 NSError** error) {
    if (!url) {
        if (error) {
            *error = [NSError errorWithDomain:kSceneAppErrorDomain code:1 userInfo:@{NSLocalizedDescriptionKey: @"无效的壁纸路径"}];
        }
        return false;
    }

    const char* fsRep = url.fileSystemRepresentation;
    if (!fsRep || !fsRep[0]) {
        if (error) {
            *error = [NSError errorWithDomain:kSceneAppErrorDomain code:2 userInfo:@{NSLocalizedDescriptionKey: @"无法解析壁纸路径"}];
        }
        return false;
    }

    std::filesystem::path projectJsonPath = std::filesystem::absolute(fsRep);
    if (!std::filesystem::exists(projectJsonPath)) {
        if (error) {
            NSString* msg = [NSString stringWithFormat:@"project.json 不存在: %s", projectJsonPath.string().c_str()];
            *error = [NSError errorWithDomain:kSceneAppErrorDomain code:3 userInfo:@{NSLocalizedDescriptionKey: msg}];
        }
        return false;
    }

    MacApp::Wallpaper::ProjectDescriptor descriptor;
    try {
        descriptor = MacApp::Wallpaper::loadProjectDescriptor(projectJsonPath);
    } catch (const std::exception& e) {
        if (error) {
            *error = [NSError errorWithDomain:kSceneAppErrorDomain
                                         code:5
                                     userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithUTF8String:e.what()]}];
        }
        return false;
    }

    projectJsonPath = descriptor.projectJsonPath;
    if (descriptor.kind == MacApp::Wallpaper::ProjectKind::Video) {
        out.kind = WallpaperLoadKind::Video;
        out.projectJsonPath = std::move(projectJsonPath);
        out.videoPath = std::move(descriptor.contentPath);
        return true;
    }
    if (descriptor.kind == MacApp::Wallpaper::ProjectKind::Web) {
        out.kind = WallpaperLoadKind::Web;
        out.projectJsonPath = std::move(projectJsonPath);
        out.webPath = std::move(descriptor.contentPath);
        return true;
    }
    if (descriptor.kind != MacApp::Wallpaper::ProjectKind::Scene) {
        if (error) {
            NSString* message = [NSString stringWithFormat:@"macOS 前端暂不支持 %s 类型壁纸",
                                                           MacApp::Wallpaper::projectKindName(descriptor.kind)];
            *error = [NSError errorWithDomain:kSceneAppErrorDomain
                                         code:8
                                     userInfo:@{NSLocalizedDescriptionKey: message}];
        }
        return false;
    }

    const std::filesystem::path rootDir = descriptor.rootDirectory;
    const std::filesystem::path extractedOutputDir = rootDir / "output";

    auto container = std::make_unique<WallpaperEngine::FileSystem::Container>();

    if (std::filesystem::exists(extractedOutputDir) && std::filesystem::is_directory(extractedOutputDir)) {
        try {
            container->mount(extractedOutputDir, "/");
        } catch (...) {
            sLog.error("[ERROR] failed to mount extracted output at / : ", extractedOutputDir.string());
        }
    }

    try {
        container->mount(rootDir, "/");
    } catch (...) {
        sLog.error("[ERROR] failed to mount scene rootDir at / : ", rootDir.string());
    }

    const auto scenePkg = rootDir / "scene.pkg";
    if (std::filesystem::exists(scenePkg)) {
        try {
            container->mount(scenePkg, "/");
        } catch (...) {
            sLog.error("[ERROR] failed to mount scene.pkg at / : ", scenePkg.string());
        }
    }

    const auto gifScenePkg = rootDir / "gifscene.pkg";
    if (std::filesystem::exists(gifScenePkg)) {
        try {
            container->mount(gifScenePkg, "/");
        } catch (...) {
            sLog.error("[ERROR] failed to mount gifscene.pkg at / : ", gifScenePkg.string());
        }
    }

    const std::optional<std::filesystem::path> assetsDir = resolveAssetsDir(launchCwd, configuredAssetsDir, error);

    if (assetsDir.has_value()) {
        try {
            container->mount(*assetsDir, "/");
        } catch (...) {
            sLog.error("[ERROR] failed to mount global assets at / : ", assetsDir->string());
        }
    } else {
        if (error) {
            *error = [NSError errorWithDomain:kSceneAppErrorDomain
                                         code:4
                                     userInfo:@{NSLocalizedDescriptionKey: @"未找到全局 assets 目录"}];
        }
        return false;
    }

    auto assets = std::make_unique<WallpaperEngine::Assets::AssetLocator>(std::move(container));

    SceneRuntime::SceneRuntime scene;
    try {
        scene = SceneRuntime::loadScene(projectJsonPath.filename().string(), *assets);
    } catch (const std::exception& e) {
        if (error) {
            *error = [NSError errorWithDomain:kSceneAppErrorDomain
                                         code:5
                                     userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithUTF8String:e.what()]}];
        }
        return false;
    }

    out.assets = std::move(assets);
    out.scene = std::move(scene);
    out.projectJsonPath = std::move(projectJsonPath);
    out.kind = WallpaperLoadKind::Scene;
    return true;
}

static void applyDrawableCountPolicy(CAMetalLayer* layer, double configuredFps) {
    if (!layer || ![layer respondsToSelector:@selector(setMaximumDrawableCount:)]) {
        return;
    }
    const NSInteger desired = SceneMacOS::requestedDrawableCount(configuredFps);
    if (layer.maximumDrawableCount == desired) {
        return;
    }
    layer.maximumDrawableCount = desired;
    const bool explicitOverride = []() {
        const char* s = ::getenv("SCENE_CAMETAL_MAX_DRAWABLES");
        return s && s[0];
    }();
    sLog.out("[Pacing] CAMetalLayer maximumDrawableCount=", (int)desired,
             " configuredFps=", configuredFps,
             " source=", explicitOverride ? "environment" : "target_fps_policy");
}

} // namespace

static double displayLinkOutputSeconds(const CVTimeStamp* outputTime) {
    if (!outputTime) return -1.0;
    if ((outputTime->flags & kCVTimeStampVideoTimeValid) != 0 &&
        outputTime->videoTimeScale > 0) {
        return (double)outputTime->videoTime / (double)outputTime->videoTimeScale;
    }
    if ((outputTime->flags & kCVTimeStampHostTimeValid) != 0 &&
        outputTime->hostTime > 0) {
        const double frequency = CVGetHostClockFrequency();
        if (frequency > 0.0) {
            return (double)outputTime->hostTime / frequency;
        }
    }
    return -1.0;
}

static CVReturn DisplayLinkCallback(CVDisplayLinkRef,
                                   const CVTimeStamp*,
                                   const CVTimeStamp* outputTime,
                                   CVOptionFlags,
                                   CVOptionFlags*,
                                   void* ctx) {
    SceneAppController* controller = (__bridge SceneAppController*)ctx;
    // Stop/start requests are serialized on the main thread, but a callback
    // already entering while CVDisplayLinkStop runs may still reach this gate.
    // Re-evaluate the same atomic policy here so that stale callbacks never
    // enqueue an empty render-queue tick.
    if (SceneMacOS::requiredDisplayLinkWork(
            [controller displayLinkPolicyState]) ==
        SceneMacOS::DisplayLinkWorkNone) {
        return kCVReturnSuccess;
    }
    const bool signpostProfile = Metal::signpostProfileEnabled();
    Metal::OptionalSignpostScope spDisplayLink(signpostProfile, "app.display_link");
    if (controller->_renderInFlight.exchange(true)) {
        Metal::OptionalSignpostScope spDropped(signpostProfile, "app.display_link_dropped");
        return kCVReturnSuccess;
    }
    const double displayTime = displayLinkOutputSeconds(outputTime);
    dispatch_async(controller->_renderQueue, ^{
        Metal::OptionalSignpostScope spRenderQueue(Metal::signpostProfileEnabled(), "app.render_queue_tick");
        [controller drawFrameAtDisplayTime:displayTime];
        controller->_renderInFlight = false;
    });
    return kCVReturnSuccess;
}

- (instancetype)init {
    self = [super init];
    if (self) {
        _displayLink = nullptr;
        _displayLinkRunning = NO;
        _displayLinkShutdown = false;
        _displayLinkPolicyUpdatePending = false;
        _displayLinkLifetimeRequested = false;
        _mainSceneRendererActive = false;
        _previewSceneRendererActive = false;
        _layer = nil;
        _isLoading = NO;
        _renderQueue = dispatch_queue_create("scene.macos.render", DISPATCH_QUEUE_SERIAL);
        _renderQueueKey = &_renderQueueKey;
        dispatch_queue_set_specific(_renderQueue, _renderQueueKey, _renderQueueKey, nullptr);
        _renderInFlight = false;
        _options.maxFps = 60.0;
        if (const char* s = ::getenv("SCENE_GUI_MAX_FPS"); s && s[0]) {
            _options.maxFps = std::max(0.0, std::atof(s));
        }
        _options.enableAdaptiveFrameRate = false;
        if (const char* s = ::getenv("SCENE_GUI_ADAPTIVE_FPS"); s && s[0]) {
            _options.enableAdaptiveFrameRate =
                s[0] == '1' && s[1] == '\0';
        }
        _options.metalfxPolicy = Metal::MetalFXRoutingPolicy::Automatic;
        _options.metalfxScale = 0.75f;
        _options.outputScalingMode = Metal::OutputScalingMode::Cover;
        // Phase 3.4b — default ON (framebuffer-dependent composite fix
        // landed).  Kept explicit to keep intent visible alongside the
        // other option defaults.
        _options.enableAggressiveOptimization = true;
        _options.dynamicDistortionQuality = Metal::DynamicDistortionQuality::Off;
        _options.maskBoundaryReconstructionQuality =
            Metal::MaskBoundaryReconstructionQuality::Off;
        _options.enableLoadActionDontCare = true;
        _options.enableGodraysSamplePairing = false;
        _options.enableDeferredFinalRoi = false;
        _options.enableLazyImagePingRts = true;
        _options.enableTextSupersampling = false;
        _launchCwd = std::filesystem::current_path();
        _paused = false;
        // No preview surface exists until presentPreviewWindowWithTitle: opens
        // one. Treat the absent preview as suspended so a hard-paused wallpaper
        // can suppress display-link queue ticks completely.
        _previewPaused = true;
        _mainVideoActive = false;
        _previewVideoActive = false;
        _mainWebActive = false;
        _previewWebActive = false;
        _webRenderScale = 0.75;
        if (const char* s = ::getenv("SCENE_WEB_RENDER_SCALE"); s && s[0]) {
            const double requested = std::atof(s);
            if (std::isfinite(requested)) {
                _webRenderScale = std::clamp(requested, 0.5, 1.0);
            }
        }
        _playbackScaleTarget.store(1.0, std::memory_order_relaxed);
        _wallpaperPlaybackSuspended = false;
        _videoPlaybackScale.store(1.0, std::memory_order_relaxed);
        _videoPlaybackClockResetPending = false;
        _videoPlaybackClockPrev = -1.0;
        _mainWindowOccluded = false;
        _previewWindowOccluded = true;

        // Memory-pressure callbacks run on the same serial queue as rendering,
        // so cache teardown cannot race command encoding. NORMAL restores the
        // regular transient-RT budget, WARN tightens it, and CRITICAL purges
        // the free list. MetalFX/FI resources are dropped only for suspended
        // surfaces and rebuilt on their next visible frame.
        _memoryPressureSource = dispatch_source_create(
            DISPATCH_SOURCE_TYPE_MEMORYPRESSURE,
            0,
            DISPATCH_MEMORYPRESSURE_NORMAL |
                DISPATCH_MEMORYPRESSURE_WARN |
                DISPATCH_MEMORYPRESSURE_CRITICAL,
            _renderQueue);
        if (_memoryPressureSource) {
            __unsafe_unretained SceneAppController* pressureController = self;
            dispatch_source_set_event_handler(_memoryPressureSource, ^{
                SceneAppController* controller = pressureController;
                if (!controller || !controller->_memoryPressureSource) return;
                const unsigned long data = dispatch_source_get_data(controller->_memoryPressureSource);
                [controller handleMemoryPressureEvent:data];
            });
            dispatch_resume(_memoryPressureSource);
        }

        // Subscribe to NSWindow occlusion changes so we can skip the
        // whole drawFrame pipeline when no one can see the output.
        // The notification fires once per window state transition so
        // the handler cost is negligible; drawFrame checks the atomic
        // flag on the hot path.
        //
        // __unsafe_unretained (not __weak) so this translation unit
        // compiles cleanly under both ARC and MRC — some build paths
        // (Xcode-generated project from CMake, cross-compile setups)
        // lose the per-file -fobjc-arc flag propagation, and __weak
        // fails hard under MRC.  Safety is preserved by always calling
        // removeObserver: in dealloc — see the dealloc impl below —
        // which guarantees the block cannot fire after self is gone.
        __unsafe_unretained SceneAppController* weakSelf = self;
        _occlusionObserver = [[NSNotificationCenter defaultCenter]
            addObserverForName:NSWindowDidChangeOcclusionStateNotification
                        object:nil
                         queue:[NSOperationQueue mainQueue]
                    usingBlock:^    (NSNotification* note) {
            SceneAppController* strongSelf = weakSelf;
            if (!strongSelf) return;
            NSWindow* w = note.object;
            if (!w) return;
            const BOOL visible = (w.occlusionState & NSWindowOcclusionStateVisible) != 0;
            const BOOL occluded = !visible;
            // Route by window identity.  Only the desktop wallpaper window
            // gates the wallpaper renderer (_renderer); only the preview
            // window gates _previewRenderer.  The SwiftUI app/settings
            // window does NOT host a renderer — previously it fell into the
            // catch-all else and wrote _mainWindowOccluded, so *closing the
            // app window* reported it occluded and froze the wallpaper.
            // Anything that is neither preview nor wallpaper is ignored.
            if (w == strongSelf->_previewWindow || [w.identifier isEqualToString:@"PreviewWindow"]) {
                strongSelf->_previewWindowOccluded = occluded;
                [strongSelf syncVideoPlaybackState];
                if (occluded) {
                    [strongSelf requestDisplayLinkPolicyUpdate];
                }
                dispatch_async(strongSelf->_renderQueue, ^{
                    if (!occluded && strongSelf->_previewRenderer) {
                        strongSelf->_previewRenderer->reanchorAfterSuspension();
                    }
                    [strongSelf syncEmbeddedVideoPlaybackStateOnQueue];
                    if (!occluded) {
                        [strongSelf markPreviewInteractionOnQueue];
                    }
                    [strongSelf requestDisplayLinkPolicyUpdate];
                });
            } else if ([w.identifier isEqualToString:@"WallpaperWindow"]) {
                if (!occluded) {
                    strongSelf->_videoPlaybackClockResetPending.store(
                        true, std::memory_order_release);
                }
                strongSelf->_mainWindowOccluded = occluded;
                [strongSelf syncVideoPlaybackState];
                if (occluded) {
                    [strongSelf requestDisplayLinkPolicyUpdate];
                }
                dispatch_async(strongSelf->_renderQueue, ^{
                    if (!occluded) {
                        if (strongSelf->_renderer) {
                            strongSelf->_renderer->reanchorAfterSuspension();
                        }
                        strongSelf->_videoPlaybackClockPrev = -1.0;
                        strongSelf->_videoPlaybackClockResetPending.store(
                            false, std::memory_order_release);
                    }
                    [strongSelf syncEmbeddedVideoPlaybackStateOnQueue];
                    if (!occluded) {
                        [strongSelf markWallpaperInteractionOnQueue];
                    }
                    [strongSelf requestDisplayLinkPolicyUpdate];
                });
            }
        }];
    }
    return self;
}

- (void)clearMainVideoPlayer {
    NSParameterAssert([NSThread isMainThread]);
    [_videoPlayer invalidate];
    _videoPlayer = nil;
    _mainVideoActive = false;
    [self requestDisplayLinkPolicyUpdate];
}

- (void)clearPreviewVideoPlayer {
    NSParameterAssert([NSThread isMainThread]);
    [_previewVideoPlayer invalidate];
    _previewVideoPlayer = nil;
    _previewVideoActive = false;
    [self requestDisplayLinkPolicyUpdate];
}

- (void)clearMainWebPlayer {
    NSParameterAssert([NSThread isMainThread]);
    [_webPlayer invalidate];
    _webPlayer = nil;
    _mainWebActive = false;
    [self requestDisplayLinkPolicyUpdate];
}

- (void)clearPreviewWebPlayer {
    NSParameterAssert([NSThread isMainThread]);
    [_previewWebPlayer invalidate];
    _previewWebPlayer = nil;
    _previewWebActive = false;
    [self requestDisplayLinkPolicyUpdate];
}

- (NSDictionary<NSString*, NSString*>*)persistedPropertyOverridesSnapshot {
    __block NSMutableDictionary<NSString*, NSString*>* result = [NSMutableDictionary dictionary];
    void (^copyValues)(void) = ^{
        for (const auto& [name, value] : _propertyOverrides) {
            NSString* key = [NSString stringWithUTF8String:name.c_str()];
            NSString* item = [NSString stringWithUTF8String:value.c_str()];
            if (key && item) result[key] = item;
        }
    };
    if (dispatch_get_specific(_renderQueueKey)) copyValues();
    else dispatch_sync(_renderQueue, copyValues);
    return [result copy];
}

- (BOOL)isWallpaperSurfaceSuspended {
    return _paused.load() ||
           _mainWindowOccluded.load() ||
           _wallpaperPlaybackSuspended.load();
}

- (BOOL)isPreviewSurfaceSuspended {
    return _previewPaused.load() || _previewWindowOccluded.load();
}

- (void)syncVideoPlaybackState {
    NSParameterAssert([NSThread isMainThread]);
    const BOOL wallpaperShouldPlay = ![self isWallpaperSurfaceSuspended];
    _videoPlayer.playbackEnabled = wallpaperShouldPlay;
    _webPlayer.playbackEnabled = wallpaperShouldPlay;

    const BOOL previewShouldPlay = ![self isPreviewSurfaceSuspended];
    _previewVideoPlayer.playbackEnabled = previewShouldPlay;
    _previewWebPlayer.playbackEnabled = previewShouldPlay;
}

- (void)syncEmbeddedVideoPlaybackStateOnQueue {
    const bool wallpaperPaused = [self isWallpaperSurfaceSuspended];
    _scene.paused = wallpaperPaused;
    if (_renderer) {
        _renderer->setSurfaceSuspended(wallpaperPaused);
    }

    const bool previewPaused = [self isPreviewSurfaceSuspended];
    _previewScene.paused = previewPaused;
    if (_previewRenderer) {
        _previewRenderer->setSurfaceSuspended(previewPaused);
    }
}

- (BOOL)installMainVideoAtURL:(NSURL*)contentURL
                    projectURL:(NSURL*)projectURL
                         error:(NSError**)error {
    NSParameterAssert([NSThread isMainThread]);
    VideoWallpaperPlayer* candidate = [[VideoWallpaperPlayer alloc] initWithContentURL:contentURL
                                                                                 muted:NO
                                                                                 error:error];
    if (!candidate) return NO;

    [self clearMainWebPlayer];
    [self clearMainVideoPlayer];
    __block double initialPlaybackScale =
        _videoPlaybackScale.load(std::memory_order_relaxed);
    dispatch_sync(_renderQueue, ^{
        @autoreleasepool {
            // Scene renderers retain references into _assets/_scene. Tear them
            // down before switching the active backend to AVFoundation.
            if (_renderer) {
                initialPlaybackScale = _renderer->playbackScale();
            }
            _videoPlaybackScale.store(
                Metal::PlaybackTransition::clampScale(initialPlaybackScale),
                std::memory_order_relaxed);
            _videoPlaybackClockPrev = -1.0;
            _videoPlaybackClockResetPending.store(false, std::memory_order_release);
            _previewRenderer.reset();
            _previewSceneRendererActive = false;
            _renderer.reset();
            _mainSceneRendererActive = false;
            _assets.reset();
            _scene = SceneRuntime::SceneRuntime();
            _projectJsonPath = std::filesystem::path(projectURL.fileSystemRepresentation);
            if (_previewLayer && !_previewVideoActive.load() && !_previewWebActive.load()) {
                [self rebuildPreviewRenderer];
            }
            [self requestDisplayLinkPolicyUpdate];
        }
    });

    _videoPlayer = candidate;
    _videoPlayer.scalingMode = videoScalingModeForOutput(_options.outputScalingMode);
    _videoPlayer.playbackRate = (float)_videoPlaybackScale.load(std::memory_order_relaxed);
    if (_layer) [_videoPlayer attachToHostLayer:_layer];
    _mainVideoActive = true;
    [self syncVideoPlaybackState];
    [self requestDisplayLinkPolicyUpdate];
    return YES;
}

- (BOOL)installPreviewVideoAtURL:(NSURL*)contentURL
                       projectURL:(NSURL*)projectURL
                             key:(NSString*)key
                           error:(NSError**)error {
    NSParameterAssert([NSThread isMainThread]);
    // A preview is intentionally muted: applying it creates an independent
    // main player, and two audible decoders must never mix the same track.
    VideoWallpaperPlayer* candidate = [[VideoWallpaperPlayer alloc] initWithContentURL:contentURL
                                                                                 muted:YES
                                                                                 error:error];
    if (!candidate) return NO;

    [self clearPreviewWebPlayer];
    [self clearPreviewVideoPlayer];
    _previewVideoActive = true;
    const std::string projectKey = key ? std::string(key.UTF8String) : std::string();
    dispatch_sync(_renderQueue, ^{
        @autoreleasepool {
            _previewRenderer.reset();
            _previewSceneRendererActive = false;
            _previewAssets.reset();
            _previewScene = SceneRuntime::SceneRuntime();
            _previewProjectJsonPath = std::filesystem::path(projectURL.fileSystemRepresentation);
            _previewProjectKey = projectKey;
            [self requestDisplayLinkPolicyUpdate];
        }
    });

    _previewVideoPlayer = candidate;
    _previewVideoPlayer.scalingMode = videoScalingModeForOutput(_options.outputScalingMode);
    if (_previewLayer) [_previewVideoPlayer attachToHostLayer:_previewLayer];
    [self syncVideoPlaybackState];
    [self requestDisplayLinkPolicyUpdate];
    return YES;
}

- (BOOL)installMainWebAtURL:(NSURL*)contentURL
                  projectURL:(NSURL*)projectURL
                       error:(NSError**)error {
    NSParameterAssert([NSThread isMainThread]);
    WebWallpaperPlayer* candidate = [[WebWallpaperPlayer alloc]
        initWithProjectURL:projectURL
                contentURL:contentURL
                     muted:NO
         propertyOverrides:[self persistedPropertyOverridesSnapshot]
                     error:error];
    if (!candidate) return NO;

    [self clearMainVideoPlayer];
    [self clearMainWebPlayer];
    dispatch_sync(_renderQueue, ^{
        @autoreleasepool {
            _previewRenderer.reset();
            _previewSceneRendererActive = false;
            _renderer.reset();
            _mainSceneRendererActive = false;
            _assets.reset();
            _scene = SceneRuntime::SceneRuntime();
            _projectJsonPath = std::filesystem::path(projectURL.fileSystemRepresentation);
            if (_previewLayer && !_previewVideoActive.load() && !_previewWebActive.load()) {
                [self rebuildPreviewRenderer];
            }
            [self requestDisplayLinkPolicyUpdate];
        }
    });

    _webPlayer = candidate;
    _webPlayer.preferredFramesPerSecond = _options.maxFps;
    _webPlayer.renderScale = _webRenderScale;
    if (_hostView) [_webPlayer attachToHostView:_hostView];
    _mainWebActive = true;
    [self syncVideoPlaybackState];
    [self requestDisplayLinkPolicyUpdate];
    return YES;
}

- (BOOL)installPreviewWebAtURL:(NSURL*)contentURL
                     projectURL:(NSURL*)projectURL
                            key:(NSString*)key
                          error:(NSError**)error {
    NSParameterAssert([NSThread isMainThread]);
    WebWallpaperPlayer* candidate = [[WebWallpaperPlayer alloc]
        initWithProjectURL:projectURL
                contentURL:contentURL
                     muted:YES
         propertyOverrides:[self persistedPropertyOverridesSnapshot]
                     error:error];
    if (!candidate) return NO;

    [self clearPreviewVideoPlayer];
    [self clearPreviewWebPlayer];
    _previewWebActive = true;
    const std::string projectKey = key ? std::string(key.UTF8String) : std::string();
    dispatch_sync(_renderQueue, ^{
        @autoreleasepool {
            _previewRenderer.reset();
            _previewSceneRendererActive = false;
            _previewAssets.reset();
            _previewScene = SceneRuntime::SceneRuntime();
            _previewProjectJsonPath = std::filesystem::path(projectURL.fileSystemRepresentation);
            _previewProjectKey = projectKey;
            [self requestDisplayLinkPolicyUpdate];
        }
    });

    _previewWebPlayer = candidate;
    _previewWebPlayer.preferredFramesPerSecond = _options.maxFps;
    _previewWebPlayer.renderScale = _webRenderScale;
    if (_previewHostView) [_previewWebPlayer attachToHostView:_previewHostView];
    [self syncVideoPlaybackState];
    [self requestDisplayLinkPolicyUpdate];
    return YES;
}

- (void)handleMemoryPressureEvent:(unsigned long)data {
    const Metal::MemoryPressureLevel level =
        (data & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0
            ? Metal::MemoryPressureLevel::Critical
            : ((data & DISPATCH_MEMORYPRESSURE_WARN) != 0
                   ? Metal::MemoryPressureLevel::Warning
                   : Metal::MemoryPressureLevel::Normal);
    if (_renderer) {
        const bool releaseDisplayResources = [self isWallpaperSurfaceSuspended];
        _renderer->handleMemoryPressure(level, releaseDisplayResources);
    }
    if (_previewRenderer) {
        const bool releaseDisplayResources = [self isPreviewSurfaceSuspended];
        _previewRenderer->handleMemoryPressure(level, releaseDisplayResources);
    }
    malloc_zone_pressure_relief(nullptr, 0);
}

- (void)dealloc {
    if (_occlusionObserver) {
        [[NSNotificationCenter defaultCenter] removeObserver:_occlusionObserver];
        _occlusionObserver = nil;
    }
    [self shutdownRendering];
}

- (void)shutdownRendering {
    _displayLinkShutdown = true;
    _paused = true;
    _previewPaused = true;
    __unsafe_unretained SceneAppController* controller = self;
    void (^clearPresentationPlayers)(void) = ^{
        [controller clearPreviewWebPlayer];
        [controller clearMainWebPlayer];
        [controller clearPreviewVideoPlayer];
        [controller clearMainVideoPlayer];
        [controller destroyDisplayLinkOnMainThread];
    };
    if ([NSThread isMainThread]) {
        clearPresentationPlayers();
    } else {
        dispatch_sync(dispatch_get_main_queue(), clearPresentationPlayers);
    }
    if (_memoryPressureSource) {
        dispatch_source_cancel(_memoryPressureSource);
    }
    // Drain the render queue to ensure no in-flight drawFrame calls access
    // the renderers after we start tearing them down.  Use direct ivar
    // pointers so ARC does not retain/release self inside teardown/dealloc.
    auto previewRenderer = &_previewRenderer;
    auto renderer = &_renderer;
    auto previewAssets = &_previewAssets;
    auto assets = &_assets;
    auto teardown = ^{
        @autoreleasepool {
            previewRenderer->reset();
            renderer->reset();
            _previewSceneRendererActive = false;
            _mainSceneRendererActive = false;
            previewAssets->reset();
            assets->reset();
        }
    };
    if (dispatch_get_specific(_renderQueueKey)) {
        teardown();
    } else {
        dispatch_sync(_renderQueue, teardown);
    }
    _memoryPressureSource = nil;
}

- (void)drawFrameAtDisplayTime:(double)displayTime {
    @autoreleasepool {
        const bool signpostProfile = Metal::signpostProfileEnabled();
        Metal::OptionalSignpostScope spDrawFrame(signpostProfile, "app.draw_frame");
        // A steady-state suspended surface never enters MetalRenderer. During
        // a user pause transition this flag deliberately stays false until the
        // zero-rate frame has actually been encoded and presented once.
        const bool wallpaperSuspended = [self isWallpaperSurfaceSuspended];
        if (_renderer && !wallpaperSuspended && _renderer->needsFrame()) {
            Metal::OptionalSignpostScope spWallpaperFrame(signpostProfile, "app.wallpaper_frame");
            _renderer->drawFrame(displayTime);
        }

        if (_mainVideoActive.load() && !wallpaperSuspended) {
            const double target = _playbackScaleTarget.load(std::memory_order_relaxed);
            const double previous = _videoPlaybackScale.load(std::memory_order_relaxed);
            double next = previous;
            const bool transitionWasActive =
                Metal::PlaybackTransition::active(previous, target);
            if (transitionWasActive) {
                if (_videoPlaybackClockResetPending.exchange(
                        false, std::memory_order_acq_rel)) {
                    _videoPlaybackClockPrev = -1.0;
                }
                const double clockNow = displayTime >= 0.0
                    ? displayTime
                    : CACurrentMediaTime();
                if (_videoPlaybackClockPrev < 0.0) {
                    _videoPlaybackClockPrev = clockNow;
                }
                const double elapsed = std::clamp(
                    clockNow - _videoPlaybackClockPrev, 0.0, 0.25);
                _videoPlaybackClockPrev = clockNow;
                next = Metal::PlaybackTransition::advance(
                    previous, target, elapsed);
                _videoPlaybackScale.store(next, std::memory_order_relaxed);

                // Keep ownership of the Objective-C player on the main queue.
                // The block reads the latest scale, naturally coalescing any
                // display ticks that arrive faster than AppKit can service.
                dispatch_async(dispatch_get_main_queue(), ^{
                    _videoPlayer.playbackRate = (float)_videoPlaybackScale.load(
                        std::memory_order_relaxed);
                });

                // Once a resume ramp reaches 1.0, AVPlayerLayer owns all future
                // presentation and the display link can go completely idle.
                // The final rate update is enqueued first on the same main
                // queue, so stopping CoreVideo cannot strand the player at an
                // intermediate rate.
                if (!Metal::PlaybackTransition::active(next, target)) {
                    [self requestDisplayLinkPolicyUpdate];
                }
            }
        }

        const double target = _playbackScaleTarget.load(std::memory_order_relaxed);
        if (!wallpaperSuspended &&
            Metal::PlaybackTransition::atEndpoint(target, 0.0)) {
            const bool sceneAtEndpoint = !_renderer ||
                Metal::PlaybackTransition::atEndpoint(_renderer->playbackScale(), 0.0);
            const bool videoAtEndpoint = !_mainVideoActive.load() ||
                Metal::PlaybackTransition::atEndpoint(
                    _videoPlaybackScale.load(std::memory_order_relaxed), 0.0);
            if (sceneAtEndpoint && videoAtEndpoint) {
                // The renderer call above has already submitted the final
                // zero-rate scene frame. Material-video rate was applied by
                // that same frame; top-level AVPlayer pauses at currentTime.
                _wallpaperPlaybackSuspended = true;
                _scene.paused = true;
                if (_renderer) {
                    _renderer->setSurfaceSuspended(true);
                }
                dispatch_async(dispatch_get_main_queue(), ^{
                    _videoPlayer.playbackRate = 0.0f;
                    [self syncVideoPlaybackState];
                });
                [self requestDisplayLinkPolicyUpdate];
            }
        }

        if (_previewRenderer && ![self isPreviewSurfaceSuspended] && _previewRenderer->needsFrame()) {
            Metal::OptionalSignpostScope spPreviewFrame(signpostProfile, "app.preview_frame");
            _previewRenderer->drawFrame(displayTime);
        }
    }
}

- (void)bindMetalLayer:(CAMetalLayer*)layer {
    NSView* inferredHost = [layer.delegate isKindOfClass:[NSView class]] ? (NSView*)layer.delegate : nil;
    [self bindMetalLayer:layer inHostView:inferredHost];
}

- (void)bindMetalLayer:(CAMetalLayer*)layer inHostView:(NSView*)hostView {
    _layer = layer;
    _hostView = hostView;
    _displayLinkLifetimeRequested = true;
    if (_videoPlayer) {
        [_videoPlayer attachToHostLayer:layer];
    }
    if (_webPlayer && hostView) {
        [_webPlayer attachToHostView:hostView];
    }
    [self requestDisplayLinkPolicyUpdate];
    CAMetalLayer* boundLayer = layer;
    dispatch_async(_renderQueue, ^{
        if (!boundLayer || _layer != boundLayer) {
            return;
        }
        applyDrawableCountPolicy(boundLayer, _options.maxFps);
        if (_renderer) {
            const CGSize sz = boundLayer.drawableSize;
            _renderer->drawableSizeChanged((int)sz.width, (int)sz.height);
        } else if (_assets) {
            [self rebuildRenderer];
        }
        applyMouseInputToRuntime(_scene, _wallpaperMouseInput01, boundLayer, _options.outputScalingMode);
    });
}

- (void)bindPreviewLayer:(CAMetalLayer*)layer inHostView:(NSView*)hostView {
    _previewLayer = layer;
    _previewHostView = hostView;
    _displayLinkLifetimeRequested = true;
    if (_previewVideoPlayer) {
        [_previewVideoPlayer attachToHostLayer:layer];
    }
    if (_previewWebPlayer && hostView) {
        [_previewWebPlayer attachToHostView:hostView];
    }
    [self requestDisplayLinkPolicyUpdate];
    CAMetalLayer* boundLayer = layer;
    dispatch_async(_renderQueue, ^{
        if (!boundLayer || _previewLayer != boundLayer) {
            return;
        }
        applyDrawableCountPolicy(boundLayer, _options.maxFps);
        if (_previewRenderer) {
            const CGSize sz = boundLayer.drawableSize;
            _previewRenderer->drawableSizeChanged((int)sz.width, (int)sz.height);
        } else if (_previewAssets) {
            [self rebuildPreviewRenderer];
        }
        applyMouseInputToRuntime(_previewScene, _previewMouseInput01, boundLayer, _options.outputScalingMode);
    });
}

- (void)drawableSizeChangedWithWidth:(NSInteger)width height:(NSInteger)height {
    dispatch_async(_renderQueue, ^{
        if (_renderer) {
            _renderer->drawableSizeChanged((int)width, (int)height);
        }
        applyMouseInputToRuntime(_scene, _wallpaperMouseInput01, _layer, _options.outputScalingMode);
    });
}

- (void)drawableSizeChangedPreviewWithWidth:(NSInteger)width height:(NSInteger)height {
    CAMetalLayer* boundLayer = _previewLayer;
    dispatch_async(_renderQueue, ^{
        if (!boundLayer || _previewLayer != boundLayer) {
            return;
        }
        if (_previewRenderer) {
            _previewRenderer->drawableSizeChanged((int)width, (int)height);
        }
        applyMouseInputToRuntime(_previewScene, _previewMouseInput01, boundLayer, _options.outputScalingMode);
    });
}

- (void)setMouseNormalizedX:(double)x y:(double)y {
    // Compatibility path for callers that do not know whether their view is
    // the wallpaper or preview layer.  Each runtime still maps through its own
    // drawable aspect ratio before the scene sees the position.
    [self setMouseNormalizedX:x y:y updateWallpaper:YES updatePreview:YES];
}

- (void)setWallpaperMouseNormalizedX:(double)x y:(double)y {
    [self setMouseNormalizedX:x y:y updateWallpaper:YES updatePreview:NO];
}

- (void)setPreviewMouseNormalizedX:(double)x y:(double)y {
    [self setMouseNormalizedX:x y:y updateWallpaper:NO updatePreview:YES];
}

- (void)setWallpaperPointerDown:(BOOL)down {
    dispatch_async(_renderQueue, ^{
        _scene.pointerButtonDown = down;
        const glm::vec2 input = _scene.mousePos01.value_or(glm::vec2(0.5f, 0.5f));
        if (down) _scene.pendingCursorDown01 = input;
        else _scene.pendingCursorUp01 = input;
        [self markWallpaperInteractionOnQueue];
    });
}

- (void)setPreviewPointerDown:(BOOL)down {
    dispatch_async(_renderQueue, ^{
        _previewScene.pointerButtonDown = down;
        const glm::vec2 input = _previewScene.mousePos01.value_or(glm::vec2(0.5f, 0.5f));
        if (down) _previewScene.pendingCursorDown01 = input;
        else _previewScene.pendingCursorUp01 = input;
        [self markPreviewInteractionOnQueue];
    });
}

- (void)setWallpaperPointerDown:(BOOL)down normalizedX:(double)x y:(double)y {
    const double cx = std::max(0.0, std::min(1.0, x));
    const double cy = std::max(0.0, std::min(1.0, y));
    dispatch_async(dispatch_get_main_queue(), ^{
        [_webPlayer sendPointerButtonDown:down normalizedX:cx y:cy];
    });
    dispatch_async(_renderQueue, ^{
        const glm::vec2 input((float)cx, (float)cy);
        applyMouseInputToRuntime(_scene, input, _layer, _options.outputScalingMode);
        _scene.pointerButtonDown = down;
        const glm::vec2 pos = _scene.mousePos01.value_or(input);
        if (down) _scene.pendingCursorDown01 = pos;
        else _scene.pendingCursorUp01 = pos;
        [self markWallpaperInteractionOnQueue];
    });
}

- (void)setPreviewPointerDown:(BOOL)down normalizedX:(double)x y:(double)y {
    const double cx = std::max(0.0, std::min(1.0, x));
    const double cy = std::max(0.0, std::min(1.0, y));
    dispatch_async(dispatch_get_main_queue(), ^{
        [_previewWebPlayer sendPointerButtonDown:down normalizedX:cx y:cy];
    });
    dispatch_async(_renderQueue, ^{
        const glm::vec2 input((float)cx, (float)cy);
        applyMouseInputToRuntime(_previewScene, input, _previewLayer, _options.outputScalingMode);
        _previewScene.pointerButtonDown = down;
        const glm::vec2 pos = _previewScene.mousePos01.value_or(input);
        if (down) _previewScene.pendingCursorDown01 = pos;
        else _previewScene.pendingCursorUp01 = pos;
        [self markPreviewInteractionOnQueue];
    });
}

- (void)setWallpaperClickNormalizedX:(double)x y:(double)y {
    const double cx = std::max(0.0, std::min(1.0, x));
    const double cy = std::max(0.0, std::min(1.0, y));
    dispatch_async(dispatch_get_main_queue(), ^{
        [_webPlayer sendClickNormalizedX:cx y:cy];
    });
    dispatch_async(_renderQueue, ^{
        const glm::vec2 input((float)cx, (float)cy);
        applyMouseInputToRuntime(_scene, input, _layer, _options.outputScalingMode);
        _scene.pendingClick01 = _scene.mousePos01.value_or(input);
        [self markWallpaperInteractionOnQueue];
    });
}

- (void)setPreviewClickNormalizedX:(double)x y:(double)y {
    const double cx = std::max(0.0, std::min(1.0, x));
    const double cy = std::max(0.0, std::min(1.0, y));
    dispatch_async(dispatch_get_main_queue(), ^{
        [_previewWebPlayer sendClickNormalizedX:cx y:cy];
    });
    dispatch_async(_renderQueue, ^{
        const glm::vec2 input((float)cx, (float)cy);
        applyMouseInputToRuntime(_previewScene, input, _previewLayer, _options.outputScalingMode);
        _previewScene.pendingClick01 = _previewScene.mousePos01.value_or(input);
        [self markPreviewInteractionOnQueue];
    });
}

- (void)setMouseNormalizedX:(double)x y:(double)y updateWallpaper:(BOOL)updateWallpaper updatePreview:(BOOL)updatePreview {
    Metal::OptionalSignpostScope spMouse(Metal::signpostProfileEnabled(), "app.mouse_input");
    // mousePos01 follows original WE convention: [0, 1] with (0, 0) at
    // top-left of viewport.  Clamp in case callers pass slightly out-of-
    // bounds values (e.g., NSTrackingArea InVisibleRect crossing frame
    // edges by a sub-pixel).
    const double cx = std::max(0.0, std::min(1.0, x));
    const double cy = std::max(0.0, std::min(1.0, y));
    dispatch_async(dispatch_get_main_queue(), ^{
        if (updateWallpaper) [_webPlayer sendPointerMovedNormalizedX:cx y:cy];
        if (updatePreview) [_previewWebPlayer sendPointerMovedNormalizedX:cx y:cy];
    });
    dispatch_async(_renderQueue, ^{
        Metal::OptionalSignpostScope spApplyMouse(Metal::signpostProfileEnabled(), "app.mouse_apply");
        const glm::vec2 input((float)cx, (float)cy);
        if (updateWallpaper) {
            _wallpaperMouseInput01 = input;
            applyMouseInputToRuntime(_scene, _wallpaperMouseInput01, _layer, _options.outputScalingMode);
            if (_renderer) _renderer->markInteraction();
        }
        if (updatePreview) {
            _previewMouseInput01 = input;
            applyMouseInputToRuntime(_previewScene, _previewMouseInput01, _previewLayer, _options.outputScalingMode);
            if (_previewRenderer) _previewRenderer->markInteraction();
        }
        [self markRenderersDirtyOnQueue];
    });
}

- (SceneMacOS::DisplayLinkPolicyState)displayLinkPolicyState {
    SceneMacOS::DisplayLinkPolicyState state;
    state.shuttingDown = _displayLinkShutdown.load(std::memory_order_acquire);
    state.displayLinkLifetimeRequested =
        _displayLinkLifetimeRequested.load(std::memory_order_acquire);
    state.wallpaperSurfaceSuspended = [self isWallpaperSurfaceSuspended];
    state.previewSurfaceSuspended = [self isPreviewSurfaceSuspended];
    state.mainSceneRendererActive =
        _mainSceneRendererActive.load(std::memory_order_acquire);
    state.previewSceneRendererActive =
        _previewSceneRendererActive.load(std::memory_order_acquire);
    state.mainTopLevelVideoActive =
        _mainVideoActive.load(std::memory_order_acquire);
    state.mainTopLevelVideoTransitionActive =
        Metal::PlaybackTransition::active(
            _videoPlaybackScale.load(std::memory_order_relaxed),
            _playbackScaleTarget.load(std::memory_order_relaxed));
    return state;
}

- (void)requestDisplayLinkPolicyUpdate {
    if ([NSThread isMainThread]) {
        [self applyDisplayLinkPolicyOnMainThread];
        return;
    }
    if (_displayLinkPolicyUpdatePending.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    dispatch_async(dispatch_get_main_queue(), ^{
        _displayLinkPolicyUpdatePending.store(false, std::memory_order_release);
        [self applyDisplayLinkPolicyOnMainThread];
    });
}

- (void)applyDisplayLinkPolicyOnMainThread {
    NSParameterAssert([NSThread isMainThread]);
    const SceneMacOS::DisplayLinkPolicyState state = [self displayLinkPolicyState];
    const std::uint8_t work = SceneMacOS::requiredDisplayLinkWork(state);
    const bool shouldRun = SceneMacOS::shouldRunDisplayLink(state);

    if (shouldRun && !_displayLink) {
        CVDisplayLinkRef created = nullptr;
        CVReturn result = CVDisplayLinkCreateWithActiveCGDisplays(&created);
        if (result == kCVReturnSuccess && created) {
            result = CVDisplayLinkSetOutputCallback(
                created, DisplayLinkCallback, (__bridge void*)self);
        }
        if (result != kCVReturnSuccess || !created) {
            if (created) CVDisplayLinkRelease(created);
            sLog.error("[Pacing] failed to create CVDisplayLink result=", (int)result);
            return;
        }
        _displayLink = created;
    }

    if (shouldRun && !_displayLinkRunning) {
        const CVReturn result = CVDisplayLinkStart(_displayLink);
        _displayLinkRunning = result == kCVReturnSuccess ||
            CVDisplayLinkIsRunning(_displayLink);
        if (_displayLinkRunning) {
            sLog.out("[Pacing] CVDisplayLink started work=", (int)work);
        } else {
            sLog.error("[Pacing] failed to start CVDisplayLink result=", (int)result);
        }
        return;
    }

    if (!shouldRun && _displayLink && _displayLinkRunning) {
        const CVReturn result = CVDisplayLinkStop(_displayLink);
        _displayLinkRunning = CVDisplayLinkIsRunning(_displayLink);
        if (!_displayLinkRunning) {
            sLog.out("[Pacing] CVDisplayLink stopped (no paced work)");
        } else {
            sLog.error("[Pacing] failed to stop CVDisplayLink result=", (int)result);
        }
    }
}

- (void)destroyDisplayLinkOnMainThread {
    NSParameterAssert([NSThread isMainThread]);
    if (!_displayLink) {
        _displayLinkRunning = NO;
        return;
    }
    if (_displayLinkRunning || CVDisplayLinkIsRunning(_displayLink)) {
        CVDisplayLinkStop(_displayLink);
    }
    _displayLinkRunning = NO;
    CVDisplayLinkRelease(_displayLink);
    _displayLink = nullptr;
}

- (void)markRenderersDirtyOnQueue {
    if (_renderer) {
        _renderer->markDirty();
    }
    if (_previewRenderer) {
        _previewRenderer->markDirty();
    }
}

- (void)markWallpaperInteractionOnQueue {
    if (_renderer) {
        _renderer->markInteraction();
    }
    // Preserve the existing shared-scene redraw behavior without waking the
    // preview renderer's independent adaptive-FPS activity state.
    [self markRenderersDirtyOnQueue];
}

- (void)markPreviewInteractionOnQueue {
    if (_previewRenderer) {
        _previewRenderer->markInteraction();
    }
    // Preview activity must not raise a background wallpaper back to its active
    // cap. It may still dirty shared scene data for correctness.
    [self markRenderersDirtyOnQueue];
}

- (void)invalidateWallpaperMetalFXAutoOnQueue {
    if (_renderer) {
        _renderer->invalidateMetalFXAutoCalibration();
    }
    // With no separately loaded preview assets, the preview renderer points
    // at the main SceneRuntime and must invalidate the same measured choice.
    if (_previewRenderer && !_previewAssets) {
        _previewRenderer->invalidateMetalFXAutoCalibration();
    }
}

- (void)invalidatePreviewMetalFXAutoOnQueue {
    if (_previewRenderer) {
        _previewRenderer->invalidateMetalFXAutoCalibration();
    }
}

- (void)rebuildRenderer {
    auto rebuildBlock = ^{
        CAMetalLayer* layer = _layer;
        if (_mainVideoActive.load() || _mainWebActive.load() || !layer || !_assets) {
            _renderer.reset();
            _mainSceneRendererActive = false;
            [self requestDisplayLinkPolicyUpdate];
            return;
        }
        const CGSize sz = layer.drawableSize;
        _renderer.reset();
        _mainSceneRendererActive = false;
        _renderer = std::make_unique<Metal::MetalRenderer>(layer, _scene, *_assets, _options);
        layer.drawableSize = sz;
        _renderer->drawableSizeChanged((int)sz.width, (int)sz.height);
        // Inherit the current play/pause state (no ramp) so switching or
        // reloading a wallpaper while paused doesn't silently resume it.
        _renderer->setPlaybackScaleImmediate(_playbackScaleTarget.load(std::memory_order_relaxed));
        [self syncEmbeddedVideoPlaybackStateOnQueue];
        _mainSceneRendererActive = true;
        [self requestDisplayLinkPolicyUpdate];
    };
    if (dispatch_get_specific(_renderQueueKey)) {
        rebuildBlock();
    } else {
        dispatch_async(_renderQueue, rebuildBlock);
    }
}

// Preview window options used to force-disable FI with the rationale
// that "the preview is small and short-lived."  In practice users
// often use the preview window as their primary viewing mode — at
// that point disabling FI there silently breaks the UI toggle
// (renderer is _previewRenderer, toggle flips _options, but preview
// branch strips FI off before update reaches the renderer).  Keep
// the helper name as a semantic anchor in case we ever want to
// re-apply preview-specific options, but pass _options through
// unchanged for now.
- (Metal::MetalRendererOptions)previewSafeOptions {
    return _options;
}

- (void)rebuildPreviewRenderer {
    auto rebuildBlock = ^{
        CAMetalLayer* layer = _previewLayer;
        if (_previewVideoActive.load() || _previewWebActive.load() || !layer) {
            _previewRenderer.reset();
            _previewSceneRendererActive = false;
            [self requestDisplayLinkPolicyUpdate];
            return;
        }
        const CGSize sz = layer.drawableSize;
        _previewRenderer.reset();
        _previewSceneRendererActive = false;
        const Metal::MetalRendererOptions previewOpts = [self previewSafeOptions];
        if (_previewAssets) {
            _previewRenderer = std::make_unique<Metal::MetalRenderer>(layer, _previewScene, *_previewAssets, previewOpts);
        } else if (_assets) {
            _previewRenderer = std::make_unique<Metal::MetalRenderer>(layer, _scene, *_assets, previewOpts);
        } else {
            _previewRenderer.reset();
            _previewSceneRendererActive = false;
            [self requestDisplayLinkPolicyUpdate];
            return;
        }
        layer.drawableSize = sz;
        _previewRenderer->drawableSizeChanged((int)sz.width, (int)sz.height);
        [self syncEmbeddedVideoPlaybackStateOnQueue];
        _previewSceneRendererActive = true;
        [self requestDisplayLinkPolicyUpdate];
    };
    if (dispatch_get_specific(_renderQueueKey)) {
        rebuildBlock();
    } else {
        dispatch_async(_renderQueue, rebuildBlock);
    }
}

- (NSURL*)defaultProjectURL {
    if (const char* s = ::getenv("SCENE_GUI_PROJECT"); s && s[0]) {
        std::filesystem::path p = std::filesystem::absolute(s);
        if (std::filesystem::exists(p)) {
            return [NSURL fileURLWithPath:[NSString stringWithUTF8String:p.string().c_str()]];
        }
        sLog.error("[GUI-Profile] SCENE_GUI_PROJECT does not exist: ", p.string());
    }

    const std::optional<std::filesystem::path> assetsDir = resolveAssetsDir(_launchCwd, _assetsDirectoryOverride, nullptr);

    if (!assetsDir.has_value()) return nil;
    const auto demo = *assetsDir / "demo_scene" / "project.json";
    if (!std::filesystem::exists(demo)) return nil;
    return [NSURL fileURLWithPath:[NSString stringWithUTF8String:demo.string().c_str()]];
}

- (NSURL*)assetsDirectoryURL {
    if (!_assetsDirectoryOverride.has_value()) return nil;
    return [NSURL fileURLWithPath:[NSString stringWithUTF8String:_assetsDirectoryOverride->string().c_str()]];
}

- (void)setAssetsDirectoryURL:(NSURL*)url {
    if (!url) {
        _assetsDirectoryOverride.reset();
        return;
    }

    const char* fsRep = url.fileSystemRepresentation;
    if (!fsRep || !fsRep[0]) {
        _assetsDirectoryOverride.reset();
        return;
    }

    try {
        _assetsDirectoryOverride = std::filesystem::absolute(fsRep);
    } catch (...) {
        _assetsDirectoryOverride = std::filesystem::path(fsRep);
    }
}

- (BOOL)loadWallpaperAtURL:(NSURL*)url error:(NSError**)error {
    if (![NSThread isMainThread]) {
        if (error) {
            *error = [NSError errorWithDomain:kSceneAppErrorDomain
                                         code:9
                                     userInfo:@{NSLocalizedDescriptionKey: @"同步壁纸加载必须在主线程调用"}];
        }
        return NO;
    }
    WallpaperLoadResult result;
    const auto assetsDirectoryOverride = _assetsDirectoryOverride;
    if (!buildWallpaperForURL(url, _launchCwd, assetsDirectoryOverride, result, error)) return NO;
    if (result.kind == WallpaperLoadKind::Video) {
        NSURL* contentURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:result.videoPath.string().c_str()]];
        return [self installMainVideoAtURL:contentURL projectURL:url error:error];
    }
    if (result.kind == WallpaperLoadKind::Web) {
        NSURL* contentURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:result.webPath.string().c_str()]];
        return [self installMainWebAtURL:contentURL projectURL:url error:error];
    }

    [self clearMainVideoPlayer];
    [self clearMainWebPlayer];
    auto resultPtr = std::make_shared<WallpaperLoadResult>(std::move(result));
    dispatch_sync(_renderQueue, ^{
        @autoreleasepool {
            // Destroy both renderers before rebuilding so shared GPU caches
            // (WEEffectPipelineCache, MetalPipelineCache) are fully released.
            _previewRenderer.reset();
            _renderer.reset();
            _projectJsonPath = std::move(resultPtr->projectJsonPath);
            _assets = std::move(resultPtr->assets);
            _scene = std::move(resultPtr->scene);
            [self applyPropertyOverridesToScene:_scene];
            applyMouseInputToRuntime(_scene, _wallpaperMouseInput01, _layer, _options.outputScalingMode);
            [self rebuildRenderer];
            if (_previewLayer) [self rebuildPreviewRenderer];
        }
    });
    return YES;
}

- (void)loadWallpaperAtURL:(NSURL*)url completion:(void (^)(NSError* _Nullable error))completion {
    const std::string key = projectKeyFromURL(url);
    if (!key.empty() && key == _previewProjectKey &&
        (_previewAssets || _previewVideoActive.load() || _previewWebActive.load())) {
        [self applyLoadedWallpaperAtURL:url completion:completion];
        return;
    }

    if (_isLoading) {
        if (completion) {
            NSError* err = [NSError errorWithDomain:kSceneAppErrorDomain
                                               code:6
                                           userInfo:@{NSLocalizedDescriptionKey: @"正在加载壁纸，请稍后"}];
            completion(err);
        }
        return;
    }

    _isLoading = YES;
    const auto assetsDirectoryOverride = _assetsDirectoryOverride;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError* localError = nil;
        auto result = std::make_shared<WallpaperLoadResult>();
        const bool ok = buildWallpaperForURL(url, _launchCwd, assetsDirectoryOverride, *result, &localError);
        dispatch_async(dispatch_get_main_queue(), ^{
            _isLoading = NO;
            if (!ok) {
                if (completion) completion(localError);
                return;
            }

            if (result->kind == WallpaperLoadKind::Video) {
                NSURL* contentURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:result->videoPath.string().c_str()]];
                NSError* installError = nil;
                const BOOL installed = [self installMainVideoAtURL:contentURL projectURL:url error:&installError];
                if (completion) completion(installed ? nil : installError);
                return;
            }
            if (result->kind == WallpaperLoadKind::Web) {
                NSURL* contentURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:result->webPath.string().c_str()]];
                NSError* installError = nil;
                const BOOL installed = [self installMainWebAtURL:contentURL projectURL:url error:&installError];
                if (completion) completion(installed ? nil : installError);
                return;
            }

            [self clearMainVideoPlayer];
            [self clearMainWebPlayer];
            dispatch_async(_renderQueue, ^{
                @autoreleasepool {
                    // Destroy both renderers before rebuilding so shared GPU caches
                    // (WEEffectPipelineCache, MetalPipelineCache) are fully released.
                    _previewRenderer.reset();
                    _renderer.reset();
                    _projectJsonPath = std::move(result->projectJsonPath);
                    _assets = std::move(result->assets);
                    _scene = std::move(result->scene);
                    [self applyPropertyOverridesToScene:_scene];
                    applyMouseInputToRuntime(_scene, _wallpaperMouseInput01, _layer, _options.outputScalingMode);
                    [self rebuildRenderer];
                    if (_previewLayer) [self rebuildPreviewRenderer];
                }
                dispatch_async(dispatch_get_main_queue(), ^{
                    if (completion) completion(nil);
                });
            });
        });
    });
}

- (void)loadWallpaperPreviewAtURL:(NSURL*)url completion:(void (^)(NSError* _Nullable error))completion {
    const std::string key = projectKeyFromURL(url);
    if (!key.empty() && key == _previewProjectKey &&
        (_previewAssets || _previewVideoActive.load() || _previewWebActive.load())) {
        if (completion) completion(nil);
        return;
    }

    const auto assetsDirectoryOverride = _assetsDirectoryOverride;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError* localError = nil;
        auto result = std::make_shared<WallpaperLoadResult>();
        const bool ok = buildWallpaperForURL(url, _launchCwd, assetsDirectoryOverride, *result, &localError);
        dispatch_async(dispatch_get_main_queue(), ^{
            if (!ok) {
                if (completion) completion(localError);
                return;
            }

            if (result->kind == WallpaperLoadKind::Video) {
                NSURL* contentURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:result->videoPath.string().c_str()]];
                NSString* keyString = [NSString stringWithUTF8String:key.c_str()];
                NSError* installError = nil;
                const BOOL installed = [self installPreviewVideoAtURL:contentURL
                                                            projectURL:url
                                                                  key:keyString
                                                                error:&installError];
                if (completion) completion(installed ? nil : installError);
                return;
            }
            if (result->kind == WallpaperLoadKind::Web) {
                NSURL* contentURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:result->webPath.string().c_str()]];
                NSString* keyString = [NSString stringWithUTF8String:key.c_str()];
                NSError* installError = nil;
                const BOOL installed = [self installPreviewWebAtURL:contentURL
                                                          projectURL:url
                                                                 key:keyString
                                                               error:&installError];
                if (completion) completion(installed ? nil : installError);
                return;
            }

            [self clearPreviewVideoPlayer];
            [self clearPreviewWebPlayer];
            // Move loaded data to a shared pointer so the render queue block
            // captures it by value, avoiding a race where the main queue
            // mutates _previewAssets/_previewScene while the old renderer
            // (which holds references to them) is still being destroyed.
            auto previewResult = std::make_shared<WallpaperLoadResult>(std::move(*result));
            const std::string capturedKey = key;
            dispatch_async(_renderQueue, ^{
                @autoreleasepool {
                    // Destroy the old preview renderer first — it holds
                    // references (&) to the old _previewAssets/_previewScene.
                    _previewRenderer.reset();

                    // Now safe to replace the data.
                    _previewProjectJsonPath = std::move(previewResult->projectJsonPath);
                    _previewProjectKey = capturedKey;
                    _previewAssets = std::move(previewResult->assets);
                    _previewScene = std::move(previewResult->scene);
                    _previewScene.paused = false;
                    [self applyPropertyOverridesToScene:_previewScene];
                    applyMouseInputToRuntime(_previewScene, _previewMouseInput01, _previewLayer, _options.outputScalingMode);

                    [self rebuildPreviewRenderer];
                }
                dispatch_async(dispatch_get_main_queue(), ^{
                    if (completion) completion(nil);
                });
            });
        });
    });
}

- (void)applyLoadedWallpaperAtURL:(NSURL*)url completion:(void (^)(NSError* _Nullable error))completion {
    const std::string key = projectKeyFromURL(url);
    if (key.empty() || key != _previewProjectKey ||
        (!_previewAssets && !_previewVideoActive.load() && !_previewWebActive.load())) {
        if (completion) {
            NSError* err = [NSError errorWithDomain:kSceneAppErrorDomain
                                               code:7
                                           userInfo:@{NSLocalizedDescriptionKey: @"未加载预览数据"}];
            completion(err);
        }
        return;
    }

    if (_previewVideoActive.load() && _previewVideoPlayer) {
        NSError* installError = nil;
        const BOOL installed = [self installMainVideoAtURL:_previewVideoPlayer.contentURL
                                                 projectURL:url
                                                      error:&installError];
        if (completion) completion(installed ? nil : installError);
        return;
    }
    if (_previewWebActive.load() && _previewWebPlayer) {
        NSError* installError = nil;
        const BOOL installed = [self installMainWebAtURL:_previewWebPlayer.contentURL
                                               projectURL:url
                                                    error:&installError];
        if (completion) completion(installed ? nil : installError);
        return;
    }

    [self clearMainVideoPlayer];
    [self clearMainWebPlayer];
    dispatch_async(_renderQueue, ^{
        @autoreleasepool {
            // Destroy both renderers before rebuilding so shared GPU caches
            // (WEEffectPipelineCache, MetalPipelineCache) are fully released.
            _previewRenderer.reset();
            _renderer.reset();
            _projectJsonPath = std::move(_previewProjectJsonPath);
            _assets = std::move(_previewAssets);
            _scene = std::move(_previewScene);
            [self applyPropertyOverridesToScene:_scene];
            applyMouseInputToRuntime(_scene, _wallpaperMouseInput01, _layer, _options.outputScalingMode);
            _previewProjectKey.clear();
            [self rebuildRenderer];
            if (_previewLayer) [self rebuildPreviewRenderer];
        }
        dispatch_async(dispatch_get_main_queue(), ^{
            if (completion) completion(nil);
        });
    });
}

- (void)presentPreviewWindowWithTitle:(NSString*)title {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (cacheDebugEnabled()) {
            sLog.out("[CacheDebug] Preview present begin hasPreviewRenderer=", (_previewRenderer ? 1 : 0),
                     " hasPreviewAssets=", (_previewAssets ? 1 : 0));
        }
        if (!_previewWindow) {
            NSRect frame = NSMakeRect(0, 0, 960, 540);
            NSWindowStyleMask style = (NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskResizable);
            _previewWindow = [[NSWindow alloc] initWithContentRect:frame
                                                         styleMask:style
                                                           backing:NSBackingStoreBuffered
                                                             defer:NO];
            _previewWindow.identifier = @"PreviewWindow";
            _previewWindow.delegate = self;

            MetalView* view = [[MetalView alloc] initWithFrame:((NSView*)_previewWindow.contentView).bounds];
            view.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
            __unsafe_unretained SceneAppController* weakSelf = self;
            view.drawableSizeChangedHandler = ^(CGSize size) {
                [weakSelf drawableSizeChangedPreviewWithWidth:(NSInteger)size.width height:(NSInteger)size.height];
            };
            view.mouseNormalizedHandler = ^(CGPoint pt) {
                [weakSelf setPreviewMouseNormalizedX:pt.x y:pt.y];
            };
            view.mouseClickHandler = ^(CGPoint pt) {
                [weakSelf setPreviewClickNormalizedX:pt.x y:pt.y];
            };
            view.mouseButtonHandler = ^(CGPoint pt, BOOL pressed) {
                [weakSelf setPreviewPointerDown:pressed normalizedX:pt.x y:pt.y];
            };
            [_previewWindow setContentView:view];
            [self bindPreviewLayer:view.metalLayer inHostView:view];
        }

        _previewPaused = false;
        _previewWindowOccluded = false;
        [self syncVideoPlaybackState];
        [self requestDisplayLinkPolicyUpdate];
        dispatch_async(_renderQueue, ^{
            [self syncEmbeddedVideoPlaybackStateOnQueue];
            if (_previewAssets || _assets) {
                [self rebuildPreviewRenderer];
            }
        });
        if (title.length > 0) {
            _previewWindow.title = [NSString stringWithFormat:@"Preview - %@", title];
        } else {
            _previewWindow.title = @"Preview";
        }
        [_previewWindow makeKeyAndOrderFront:nil];
    });
}

- (void)windowWillClose:(NSNotification*)notification {
    if (notification.object == _previewWindow) {
        [self closePreviewSessionRetainingWindow];
    }
}

- (void)windowDidClose:(NSNotification*)notification {
    NSWindow* closedWindow = (NSWindow*)notification.object;
    if ([closedWindow.identifier isEqualToString:@"PreviewWindow"]) {
        closedWindow.delegate = nil;
    }
}

- (BOOL)windowShouldClose:(NSWindow*)sender {
    if (sender == _previewWindow) {
        [self closePreviewSessionRetainingWindow];
        return NO;
    }
    return YES;
}

- (void)windowWillStartLiveResize:(NSNotification*)notification {
    if (notification.object == _previewWindow) {
        _previewPaused = true;
        [self syncVideoPlaybackState];
        [self requestDisplayLinkPolicyUpdate];
        dispatch_async(_renderQueue, ^{
            [self syncEmbeddedVideoPlaybackStateOnQueue];
        });
    }
}

- (void)windowDidEndLiveResize:(NSNotification*)notification {
    if (notification.object == _previewWindow) {
        _previewPaused = false;
        [self syncVideoPlaybackState];
        [self requestDisplayLinkPolicyUpdate];
        dispatch_async(_renderQueue, ^{
            [self syncEmbeddedVideoPlaybackStateOnQueue];
        });
    }
}

- (NSArray<SceneComponent*>*)currentComponents {
    NSMutableArray<SceneComponent*>* result = [NSMutableArray array];

    for (const auto& obj : _scene.objects) {
        const bool visible = (obj.visible && obj.visible->value) ? obj.visible->value->getBool() : true;
        std::string name = obj.name.empty() ? ("Object " + std::to_string(obj.id)) : obj.name;
        SceneComponent* component = [[SceneComponent alloc] initWithId:obj.id
                                                                  name:[NSString stringWithUTF8String:name.c_str()]
                                                                  type:@"object"
                                                               visible:visible];
        [result addObject:component];
    }

    for (const auto& pobj : _scene.particles) {
        const bool visible = (pobj.visible && pobj.visible->value) ? pobj.visible->value->getBool() : true;
        std::string name = pobj.name.empty() ? ("Particle " + std::to_string(pobj.id)) : pobj.name;
        SceneComponent* component = [[SceneComponent alloc] initWithId:pobj.id
                                                                  name:[NSString stringWithUTF8String:name.c_str()]
                                                                  type:@"particle"
                                                               visible:visible];
        [result addObject:component];
    }

    return result;
}

- (NSArray<SceneComponent*>*)currentPreviewComponents {
    NSMutableArray<SceneComponent*>* result = [NSMutableArray array];
    for (const auto& obj : _previewScene.objects) {
        const bool visible = (obj.visible && obj.visible->value) ? obj.visible->value->getBool() : true;
        std::string name = obj.name.empty() ? ("Object " + std::to_string(obj.id)) : obj.name;
        SceneComponent* component = [[SceneComponent alloc] initWithId:obj.id
                                                                  name:[NSString stringWithUTF8String:name.c_str()]
                                                                  type:@"object"
                                                               visible:visible];
        [result addObject:component];
    }

    for (const auto& pobj : _previewScene.particles) {
        const bool visible = (pobj.visible && pobj.visible->value) ? pobj.visible->value->getBool() : true;
        std::string name = pobj.name.empty() ? ("Particle " + std::to_string(pobj.id)) : pobj.name;
        SceneComponent* component = [[SceneComponent alloc] initWithId:pobj.id
                                                                  name:[NSString stringWithUTF8String:name.c_str()]
                                                                  type:@"particle"
                                                               visible:visible];
        [result addObject:component];
    }

    return result;
}

- (NSArray<SceneProperty*>*)currentBooleanProperties {
    __block NSMutableArray<SceneProperty*>* result = [NSMutableArray array];
    auto collect = ^{
        for (const auto& [key, prop] : _scene.properties) {
            auto* boolProp = dynamic_cast<WallpaperEngine::Data::Model::PropertyBoolean*>(prop.get());
            if (!boolProp) continue;
            const std::string name = key;
            const std::string text = boolProp->text;
            NSString* nsName = [NSString stringWithUTF8String:name.c_str()];
            NSString* nsText = [NSString stringWithUTF8String:text.c_str()];
            SceneProperty* item = [[SceneProperty alloc] initWithName:nsName
                                                                 text:nsText
                                                              enabled:boolProp->getBool()];
            [result addObject:item];
        }
    };
    if (dispatch_get_specific(_renderQueueKey)) {
        collect();
    } else {
        dispatch_sync(_renderQueue, collect);
    }
    return result;
}

- (NSArray<SceneProperty*>*)currentPreviewBooleanProperties {
    NSMutableArray<SceneProperty*>* result = [NSMutableArray array];
    for (const auto& [key, prop] : _previewScene.properties) {
        auto* boolProp = dynamic_cast<WallpaperEngine::Data::Model::PropertyBoolean*>(prop.get());
        if (!boolProp) continue;
        const std::string name = key;
        const std::string text = boolProp->text;
        NSString* nsName = [NSString stringWithUTF8String:name.c_str()];
        NSString* nsText = [NSString stringWithUTF8String:text.c_str()];
        SceneProperty* item = [[SceneProperty alloc] initWithName:nsName
                                                             text:nsText
                                                          enabled:boolProp->getBool()];
        [result addObject:item];
    }
    return result;
}

- (void)setComponentVisibleWithId:(NSInteger)componentId type:(NSString*)type visible:(BOOL)visible {
    // 保持 type 的强引用，避免在 block 中被释放
    NSString* typeCopy = [type copy];
    
    dispatch_async(_renderQueue, ^{
        auto updateSetting = [&](WallpaperEngine::Data::Model::UserSettingUniquePtr& setting) {
            if (!setting) {
                setting = std::make_unique<WallpaperEngine::Data::Model::UserSetting>();
            }
            if (!setting->value) {
                setting->value = std::make_unique<WallpaperEngine::Data::Model::DynamicValue>(visible);
            } else {
                setting->value->update((bool)visible);
            }
        };

        if ([typeCopy isEqualToString:@"object"]) {
            for (auto& obj : _scene.objects) {
                if (obj.id == componentId) {
                    updateSetting(obj.visible);
                    break;
                }
            }
        } else if ([typeCopy isEqualToString:@"particle"]) {
            for (auto& pobj : _scene.particles) {
                if (pobj.id == componentId) {
                    updateSetting(pobj.visible);
                    break;
                }
            }
        }
        [self invalidateWallpaperMetalFXAutoOnQueue];
        [self markWallpaperInteractionOnQueue];
    });
}

- (void)setPreviewComponentVisibleWithId:(NSInteger)componentId type:(NSString*)type visible:(BOOL)visible {
    // 保持 type 的强引用
    NSString* typeCopy = [type copy];
    
    auto updateSetting = [visible](WallpaperEngine::Data::Model::UserSettingUniquePtr& setting) {
        if (!setting) {
            setting = std::make_unique<WallpaperEngine::Data::Model::UserSetting>();
        }
        if (!setting->value) {
            setting->value = std::make_unique<WallpaperEngine::Data::Model::DynamicValue>(visible);
        } else {
            setting->value->update((bool)visible);
        }
    };

    // previewScene 在主线程访问，确保在主线程执行
    if (![NSThread isMainThread]) {
        dispatch_async(dispatch_get_main_queue(), ^{
            [self setPreviewComponentVisibleWithId:componentId type:typeCopy visible:visible];
        });
        return;
    }

    if ([typeCopy isEqualToString:@"object"]) {
        for (auto& obj : _previewScene.objects) {
            if (obj.id == componentId) {
                updateSetting(obj.visible);
                break;
            }
        }
    } else if ([typeCopy isEqualToString:@"particle"]) {
        for (auto& pobj : _previewScene.particles) {
            if (pobj.id == componentId) {
                updateSetting(pobj.visible);
                break;
            }
        }
    }
    dispatch_async(_renderQueue, ^{
        [self invalidatePreviewMetalFXAutoOnQueue];
        [self markPreviewInteractionOnQueue];
    });
}

- (void)setPropertyEnabled:(NSString*)name enabled:(BOOL)enabled {
    if (!name) return;
    NSString* value = enabled ? @"true" : @"false";
    dispatch_async(dispatch_get_main_queue(), ^{
        [_webPlayer applyUserPropertyNamed:name stringValue:value];
    });
    const std::string key = std::string([name UTF8String]);
    dispatch_async(_renderQueue, ^{
        auto it = _scene.properties.find(key);
        if (it == _scene.properties.end()) return;
        auto* boolProp = dynamic_cast<WallpaperEngine::Data::Model::PropertyBoolean*>(it->second.get());
        if (!boolProp) return;
        boolProp->update((bool)enabled);
        [self invalidateWallpaperMetalFXAutoOnQueue];
        [self markWallpaperInteractionOnQueue];
    });
}

- (void)setPreviewPropertyEnabled:(NSString*)name enabled:(BOOL)enabled {
    if (!name) return;
    
    // previewScene 在主线程访问，确保在主线程执行
    if (![NSThread isMainThread]) {
        dispatch_async(dispatch_get_main_queue(), ^{
            [self setPreviewPropertyEnabled:name enabled:enabled];
        });
        return;
    }
    [_previewWebPlayer applyUserPropertyNamed:name stringValue:(enabled ? @"true" : @"false")];
    
    const std::string key = std::string([name UTF8String]);
    auto it = _previewScene.properties.find(key);
    if (it == _previewScene.properties.end()) return;
    auto* boolProp = dynamic_cast<WallpaperEngine::Data::Model::PropertyBoolean*>(it->second.get());
    if (!boolProp) return;
    boolProp->update((bool)enabled);
    dispatch_async(_renderQueue, ^{
        [self invalidatePreviewMetalFXAutoOnQueue];
        [self markPreviewInteractionOnQueue];
    });
}

- (void)setPropertyValue:(NSString*)name value:(NSString*)value {
    if (!name || !value) return;
    dispatch_async(dispatch_get_main_queue(), ^{
        [_webPlayer applyUserPropertyNamed:name stringValue:value];
    });
    const std::string key = std::string([name UTF8String]);
    const std::string val = std::string([value UTF8String]);
    dispatch_async(_renderQueue, ^{
        auto it = _scene.properties.find(key);
        if (it == _scene.properties.end()) return;
        bool updated = false;
        if (auto* boolProp = dynamic_cast<WallpaperEngine::Data::Model::PropertyBoolean*>(it->second.get())) {
            boolProp->update(val);
            updated = true;
        } else if (auto* slider = dynamic_cast<WallpaperEngine::Data::Model::PropertySlider*>(it->second.get())) {
            slider->update(val);
            updated = true;
        } else if (auto* combo = dynamic_cast<WallpaperEngine::Data::Model::PropertyCombo*>(it->second.get())) {
            combo->update(val);
            updated = true;
        } else if (auto* color = dynamic_cast<WallpaperEngine::Data::Model::PropertyColor*>(it->second.get())) {
            color->update(val);
            updated = true;
        } else if (auto* textInput = dynamic_cast<WallpaperEngine::Data::Model::PropertyTextInput*>(it->second.get())) {
            textInput->update(val);
            updated = true;
        } else if (auto* fileProp = dynamic_cast<WallpaperEngine::Data::Model::PropertyFile*>(it->second.get())) {
            fileProp->update(val);
            updated = true;
        } else if (auto* sceneTex = dynamic_cast<WallpaperEngine::Data::Model::PropertySceneTexture*>(it->second.get())) {
            sceneTex->update(val);
            updated = true;
        }
        if (updated) {
            [self invalidateWallpaperMetalFXAutoOnQueue];
            [self markWallpaperInteractionOnQueue];
        }
    });
}

- (void)setPreviewPropertyValue:(NSString*)name value:(NSString*)value {
    if (!name || !value) return;

    if (![NSThread isMainThread]) {
        dispatch_async(dispatch_get_main_queue(), ^{
            [self setPreviewPropertyValue:name value:value];
        });
        return;
    }

    [_previewWebPlayer applyUserPropertyNamed:name stringValue:value];

    const std::string key = std::string([name UTF8String]);
    const std::string val = std::string([value UTF8String]);
    auto it = _previewScene.properties.find(key);
    if (it == _previewScene.properties.end()) return;
    bool updated = false;
    if (auto* boolProp = dynamic_cast<WallpaperEngine::Data::Model::PropertyBoolean*>(it->second.get())) {
        boolProp->update(val);
        updated = true;
    } else if (auto* slider = dynamic_cast<WallpaperEngine::Data::Model::PropertySlider*>(it->second.get())) {
        slider->update(val);
        updated = true;
    } else if (auto* combo = dynamic_cast<WallpaperEngine::Data::Model::PropertyCombo*>(it->second.get())) {
        combo->update(val);
        updated = true;
    } else if (auto* color = dynamic_cast<WallpaperEngine::Data::Model::PropertyColor*>(it->second.get())) {
        color->update(val);
        updated = true;
    } else if (auto* textInput = dynamic_cast<WallpaperEngine::Data::Model::PropertyTextInput*>(it->second.get())) {
        textInput->update(val);
        updated = true;
    } else if (auto* fileProp = dynamic_cast<WallpaperEngine::Data::Model::PropertyFile*>(it->second.get())) {
        fileProp->update(val);
        updated = true;
    } else if (auto* sceneTex = dynamic_cast<WallpaperEngine::Data::Model::PropertySceneTexture*>(it->second.get())) {
        sceneTex->update(val);
        updated = true;
    }
    if (updated) {
        dispatch_async(_renderQueue, ^{
            [self invalidatePreviewMetalFXAutoOnQueue];
            [self markPreviewInteractionOnQueue];
        });
    }
}

- (void)setPersistedPropertyOverrides:(NSDictionary<NSString*, NSString*>*)overrides {
    std::unordered_map<std::string, std::string> parsed;
    if (overrides) {
        for (NSString* key in overrides) {
            NSString* value = overrides[key];
            if (![key isKindOfClass:[NSString class]] || ![value isKindOfClass:[NSString class]]) continue;
            parsed.emplace(std::string([key UTF8String]), std::string([value UTF8String]));
        }
    }
    dispatch_async(_renderQueue, ^{
        _propertyOverrides = std::move(parsed);
    });
}

// Apply the pending per-wallpaper overrides to a freshly-loaded scene's properties.
// Must run on _renderQueue, AFTER the scene is in place but BEFORE rebuildRenderer, so
// combo #defines (and every other setting) bake from the user's values.  Mirrors the
// engine's own applyProjectPropertyEnvOverrides — Property::update parses the string per
// concrete type.
- (void)applyPropertyOverridesToScene:(SceneRuntime::SceneRuntime&)scene {
    if (_propertyOverrides.empty()) return;
    for (const auto& [name, value] : _propertyOverrides) {
        auto it = scene.properties.find(name);
        if (it == scene.properties.end() || !it->second) continue;
        try {
            it->second->update(value);
        } catch (...) {
            // Ignore malformed override values; keep the authored default.
        }
    }
}

- (void)setPaused:(BOOL)paused {
    if (!paused) {
        _videoPlaybackClockResetPending.store(true, std::memory_order_release);
    }
    _paused = paused;
    if (paused) {
        [self requestDisplayLinkPolicyUpdate];
    }
    if ([NSThread isMainThread]) {
        [self syncVideoPlaybackState];
    } else {
        dispatch_async(dispatch_get_main_queue(), ^{ [self syncVideoPlaybackState]; });
    }
    dispatch_async(_renderQueue, ^{
        if (!paused) {
            if (_renderer) {
                _renderer->reanchorAfterSuspension();
            }
            _videoPlaybackClockPrev = -1.0;
            _videoPlaybackClockResetPending.store(false, std::memory_order_release);
        }
        [self syncEmbeddedVideoPlaybackStateOnQueue];
        [self markWallpaperInteractionOnQueue];
        [self requestDisplayLinkPolicyUpdate];
    });
}

- (void)setWallpaperPlaybackPaused:(BOOL)paused {
    const double target = paused ? 0.0 : 1.0;
    _playbackScaleTarget.store(target, std::memory_order_relaxed);
    if (_mainWebActive.load()) {
        // WKWebView has no renderer-owned continuous playback-rate ramp. Move
        // directly to the requested endpoint and let WebKit retain the last
        // presented frame while its media + bridge timers are suspended.
        _wallpaperPlaybackSuspended = paused;
        [self requestDisplayLinkPolicyUpdate];
        if ([NSThread isMainThread]) [self syncVideoPlaybackState];
        else dispatch_async(dispatch_get_main_queue(), ^{ [self syncVideoPlaybackState]; });
        return;
    }
    _videoPlaybackClockResetPending.store(true, std::memory_order_release);
    // A requested transition is runnable until its zero endpoint is actually
    // presented. Clearing this before the render-queue update wakes the outer
    // display-link gate on resume without rebuilding the display link.
    _wallpaperPlaybackSuspended = false;
    if ([NSThread isMainThread]) {
        [self syncVideoPlaybackState];
    } else {
        dispatch_async(dispatch_get_main_queue(), ^{ [self syncVideoPlaybackState]; });
    }
    dispatch_async(_renderQueue, ^{
        const bool immediatelyBlocked = _paused.load() || _mainWindowOccluded.load();
        if (_renderer) {
            if (paused && immediatelyBlocked) {
                // There is no visible surface on which to show a ramp. Move to
                // the endpoint without spending GPU work behind an occluder.
                _renderer->setPlaybackScaleImmediate(0.0);
            } else {
                _renderer->setPlaybackScaleTarget(target);
            }
        }
        if (paused && immediatelyBlocked) {
            _videoPlaybackScale.store(0.0, std::memory_order_relaxed);
            _wallpaperPlaybackSuspended = true;
            [self requestDisplayLinkPolicyUpdate];
        }
        _videoPlaybackClockPrev = -1.0;
        _videoPlaybackClockResetPending.store(false, std::memory_order_release);
        [self syncEmbeddedVideoPlaybackStateOnQueue];
        [self markWallpaperInteractionOnQueue];
        // A stable top-level video has no running display link. Restart only
        // after the render queue has reset its transition clock, preventing
        // the first callback from absorbing time spent in the stopped state.
        [self requestDisplayLinkPolicyUpdate];
        if (paused && immediatelyBlocked) {
            dispatch_async(dispatch_get_main_queue(), ^{
                _videoPlayer.playbackRate = 0.0f;
                [self syncVideoPlaybackState];
            });
        }
    });
}

- (BOOL)isWallpaperPlaybackPaused {
    return _playbackScaleTarget.load(std::memory_order_relaxed) < 0.5;
}

- (void)setWebRenderScale:(double)scale {
    const double normalized = std::clamp(std::isfinite(scale) ? scale : 0.75, 0.5, 1.0);
    _webRenderScale = normalized;
    void (^applyScale)(void) = ^{
        _webPlayer.renderScale = normalized;
        _previewWebPlayer.renderScale = normalized;
    };
    if ([NSThread isMainThread]) applyScale();
    else dispatch_async(dispatch_get_main_queue(), applyScale);
}

- (double)currentWebRenderScale {
    return _webRenderScale;
}

- (BOOL)hasPreviewLoaded {
    return _previewAssets != nullptr || _previewVideoActive.load() || _previewWebActive.load();
}

- (void)updateRenderOptionsWithMaxFps:(double)maxFps adaptiveFrameRate:(BOOL)adaptiveFrameRate metalfxScale:(float)scale metalfxPolicy:(NSInteger)metalfxPolicy outputScalingMode:(NSInteger)outputScalingMode aggressiveOptimization:(BOOL)aggressiveOptimization dynamicDistortionQuality:(NSInteger)dynamicDistortionQuality maskBoundaryReconstructionQuality:(NSInteger)maskBoundaryReconstructionQuality antiAliasingSampleCount:(NSInteger)antiAliasingSampleCount frameInterpolation:(BOOL)frameInterpolation shaderMotionInjection:(BOOL)shaderMotionInjection dynamicResolution:(BOOL)dynamicResolution loadActionDontCare:(BOOL)loadActionDontCare godraysSamplePairing:(BOOL)godraysSamplePairing deferredFinalRoi:(BOOL)deferredFinalRoi lazyImagePingRts:(BOOL)lazyImagePingRts textSupersampling:(BOOL)textSupersampling {
    // Normalize sample count to a supported power-of-two.
    int normalizedSampleCount = 1;
    switch (antiAliasingSampleCount) {
        case 2:  normalizedSampleCount = 2;  break;
        case 4:  normalizedSampleCount = 4;  break;
        case 8:  normalizedSampleCount = 8;  break;
        default: normalizedSampleCount = 1;  break;
    }
    Metal::MetalFXRoutingPolicy normalizedMetalFXPolicy =
        Metal::MetalFXRoutingPolicy::Automatic;
    switch (metalfxPolicy) {
        case 1:
            normalizedMetalFXPolicy = Metal::MetalFXRoutingPolicy::Native;
            break;
        case 2:
            normalizedMetalFXPolicy = Metal::MetalFXRoutingPolicy::Spatial;
            break;
        case 3:
            normalizedMetalFXPolicy = Metal::MetalFXRoutingPolicy::Temporal;
            break;
        default:
            normalizedMetalFXPolicy = Metal::MetalFXRoutingPolicy::Automatic;
            break;
    }
    // Runtime gate: if FI is asked for but not actually available on
    // this machine (or the current scene contains a video, which
    // produces obvious ghost artifacts), silently clear the request
    // so downstream code never sees a "want FI but can't do FI" state.
    // Swift side re-reads isFrameInterpolationEnabled after this call
    // to surface the silently-cleared state back into the UI toggle.
    const BOOL effectiveFI = frameInterpolation
                          && normalizedMetalFXPolicy != Metal::MetalFXRoutingPolicy::Automatic
                          && [self isFrameInterpolationAvailable]
                          && ![self currentSceneHasVideo];
    const bool metalfxChanged = (_options.metalfxPolicy != normalizedMetalFXPolicy) ||
                                (std::fabs(_options.metalfxScale - scale) > 0.0001f);
    const bool msaaChanged = (_options.msaaSampleCount != normalizedSampleCount);
    const bool fiChanged = (_options.enableFrameInterpolation != (bool)effectiveFI);
    if (msaaChanged && normalizedSampleCount > 1) {
        NSLog(@"[SceneAppController] MSAA requested: %dx — renderer rebuild scheduled. "
              @"Note: actual MSAA rendering is not yet wired into the render pipeline; "
              @"the setting is stored in MetalRendererOptions.msaaSampleCount but the "
              @"RenderTargetPool / pipeline cache still produce single-sample targets.",
              (int)normalizedSampleCount);
    }
    _options.maxFps = std::max(0.0, maxFps);
    _options.enableAdaptiveFrameRate = (bool)adaptiveFrameRate;
    _options.metalfxScale = scale;
    _options.metalfxPolicy = normalizedMetalFXPolicy;
    _options.enableAggressiveOptimization = aggressiveOptimization;
    _options.msaaSampleCount = normalizedSampleCount;
    // FI can now be chained after MetalFX upscaling: render/Temporal/Spatial
    // produces display-resolution color, then FI consumes that stream.
    const bool manualUpscale =
        normalizedMetalFXPolicy == Metal::MetalFXRoutingPolicy::Spatial ||
        normalizedMetalFXPolicy == Metal::MetalFXRoutingPolicy::Temporal;
    if (effectiveFI && manualUpscale) {
        NSLog(@"[SceneAppController] Frame Interpolation enabled after MetalFX Upscale.");
    }
    _options.enableFrameInterpolation = (bool)effectiveFI;
    _options.enableShaderMotionInjection =
        normalizedMetalFXPolicy == Metal::MetalFXRoutingPolicy::Temporal &&
        (bool)shaderMotionInjection;
    // Dynamic resolution: independent toggle.  It owns the internal render
    // scale while active (overriding the manual metalfxScale slider) and is
    // skipped while FI is active.  Routed through updateOptions(), which
    // rebuilds the spatial scaler via drawableSizeChanged() on change.
    _options.enableDynamicResolution =
        manualUpscale && (bool)dynamicResolution;
    _options.enableLoadActionDontCare = (bool)loadActionDontCare;
    _options.enableGodraysSamplePairing = (bool)godraysSamplePairing;
    _options.enableDeferredFinalRoi = (bool)deferredFinalRoi;
    _options.enableLazyImagePingRts = (bool)lazyImagePingRts;
    _options.enableTextSupersampling = (bool)textSupersampling;
    switch (dynamicDistortionQuality) {
        case 1:
            _options.dynamicDistortionQuality = Metal::DynamicDistortionQuality::Balanced;
            break;
        case 2:
            _options.dynamicDistortionQuality = Metal::DynamicDistortionQuality::Aggressive;
            break;
        case 3:
            _options.dynamicDistortionQuality = Metal::DynamicDistortionQuality::Auto;
            break;
        default:
            _options.dynamicDistortionQuality = Metal::DynamicDistortionQuality::Off;
            break;
    }
    switch (maskBoundaryReconstructionQuality) {
        case 1:
            _options.maskBoundaryReconstructionQuality =
                Metal::MaskBoundaryReconstructionQuality::Balanced;
            break;
        case 2:
            _options.maskBoundaryReconstructionQuality =
                Metal::MaskBoundaryReconstructionQuality::Performance;
            break;
        default:
            _options.maskBoundaryReconstructionQuality =
                Metal::MaskBoundaryReconstructionQuality::Off;
            break;
    }
    switch (outputScalingMode) {
        case 0:
            _options.outputScalingMode = Metal::OutputScalingMode::Stretch;
            break;
        case 1:
            _options.outputScalingMode = Metal::OutputScalingMode::Contain;
            break;
        default:
            _options.outputScalingMode = Metal::OutputScalingMode::Cover;
            break;
    }

    const VideoWallpaperScalingMode videoScalingMode =
        videoScalingModeForOutput(_options.outputScalingMode);
    void (^applyPresentationOptions)(void) = ^{
        _videoPlayer.scalingMode = videoScalingMode;
        _previewVideoPlayer.scalingMode = videoScalingMode;
        _webPlayer.preferredFramesPerSecond = _options.maxFps;
        _previewWebPlayer.preferredFramesPerSecond = _options.maxFps;
    };
    if ([NSThread isMainThread]) applyPresentationOptions();
    else dispatch_async(dispatch_get_main_queue(), applyPresentationOptions);

    dispatch_async(_renderQueue, ^{
        applyDrawableCountPolicy(_layer, _options.maxFps);
        applyDrawableCountPolicy(_previewLayer, _options.maxFps);
        applyMouseInputToRuntime(_scene, _wallpaperMouseInput01, _layer, _options.outputScalingMode);
        applyMouseInputToRuntime(_previewScene, _previewMouseInput01, _previewLayer, _options.outputScalingMode);
        // MSAA and MetalFX both need the renderer rebuilt because they
        // change the render target textures and pipeline descriptors.
        // FI reconfigures in updateOptions() via drawableSizeChanged(),
        // so no rebuild is required.
        if (metalfxChanged || msaaChanged) {
            [self rebuildRenderer];
            if (_previewRenderer || _previewAssets) {
                [self rebuildPreviewRenderer];
            }
            return;
        }
        if (_renderer) {
            _renderer->updateOptions(_options);
        }
        if (_previewRenderer) {
            _previewRenderer->updateOptions([self previewSafeOptions]);
        }
        (void)fiChanged; // silence unused warning; FI rebuild is internal to updateOptions
    });
}

- (double)currentMaxFps {
    return _options.maxFps;
}

- (BOOL)isAdaptiveFrameRateEnabled {
    return _options.enableAdaptiveFrameRate;
}

- (float)currentMetalfxScale {
    return _options.metalfxScale;
}

- (NSInteger)currentMetalFXPolicy {
    switch (_options.metalfxPolicy) {
        case Metal::MetalFXRoutingPolicy::Native:
            return 1;
        case Metal::MetalFXRoutingPolicy::Spatial:
            return 2;
        case Metal::MetalFXRoutingPolicy::Temporal:
            return 3;
        case Metal::MetalFXRoutingPolicy::Automatic:
        default:
            return 0;
    }
}

- (NSInteger)currentOutputScalingMode {
    switch (_options.outputScalingMode) {
        case Metal::OutputScalingMode::Stretch:
            return 0;
        case Metal::OutputScalingMode::Contain:
            return 1;
        case Metal::OutputScalingMode::Cover:
        default:
            return 2;
    }
}

- (BOOL)isAggressiveOptimizationEnabled {
    return _options.enableAggressiveOptimization;
}

- (NSInteger)currentDynamicDistortionQuality {
    switch (_options.dynamicDistortionQuality) {
        case Metal::DynamicDistortionQuality::Auto:
            return 3;
        case Metal::DynamicDistortionQuality::Balanced:
            return 1;
        case Metal::DynamicDistortionQuality::Aggressive:
            return 2;
        case Metal::DynamicDistortionQuality::Off:
        default:
            return 0;
    }
}

- (NSInteger)currentMaskBoundaryReconstructionQuality {
    switch (_options.maskBoundaryReconstructionQuality) {
        case Metal::MaskBoundaryReconstructionQuality::Balanced:
            return 1;
        case Metal::MaskBoundaryReconstructionQuality::Performance:
            return 2;
        case Metal::MaskBoundaryReconstructionQuality::Off:
        default:
            return 0;
    }
}

- (NSInteger)currentAntiAliasingSampleCount {
    return (NSInteger)_options.msaaSampleCount;
}

- (BOOL)isFrameInterpolationEnabled {
    return _options.enableFrameInterpolation;
}

- (BOOL)isShaderMotionInjectionEnabled {
    return _options.enableShaderMotionInjection;
}

- (BOOL)isDynamicResolutionEnabled {
    return _options.enableDynamicResolution;
}

- (BOOL)isLoadActionDontCareEnabled {
    return _options.enableLoadActionDontCare;
}

- (BOOL)isGodraysSamplePairingEnabled {
    return _options.enableGodraysSamplePairing;
}

- (BOOL)isDeferredFinalRoiEnabled {
    return _options.enableDeferredFinalRoi;
}

- (BOOL)isLazyImagePingRtsEnabled {
    return _options.enableLazyImagePingRts;
}

- (BOOL)isTextSupersamplingEnabled {
    return _options.enableTextSupersampling;
}

- (BOOL)currentSceneHasVideo {
    return _mainVideoActive.load() || !_scene.videoControls.empty();
}

- (BOOL)isFrameInterpolationAvailable {
    // Three gates, all must pass:
    //   1. Compiled against an SDK that ships MTLFXFrameInterpolator.
    //   2. Running on macOS 26+.
    //   3. Current Metal device advertises support.
    // If any fails we return NO so the Swift UI hides the toggle.
#if defined(__has_include) && __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
    if (@available(macOS 26.0, *)) {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return NO;
        BOOL ok = [MTLFXFrameInterpolatorDescriptor supportsDevice:device];
        return ok;
    }
#endif
    return NO;
}

@end
