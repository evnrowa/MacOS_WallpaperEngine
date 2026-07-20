#import <Foundation/Foundation.h>
#import <QuartzCore/CAMetalLayer.h>

NS_ASSUME_NONNULL_BEGIN

@class NSView;

FOUNDATION_EXPORT NSNotificationName const SceneAppControllerPreviewDidCloseNotification;

@interface SceneComponent : NSObject
@property(nonatomic, readonly) NSInteger componentId;
@property(nonatomic, readonly) NSString* name;
@property(nonatomic, readonly) NSString* type;
@property(nonatomic, readonly, getter=isVisible) BOOL visible;
- (instancetype)initWithId:(NSInteger)componentId name:(NSString*)name type:(NSString*)type visible:(BOOL)visible;
@end

@interface SceneProperty : NSObject
@property(nonatomic, readonly) NSString* name;
@property(nonatomic, readonly) NSString* text;
@property(nonatomic, readonly, getter=isEnabled) BOOL enabled;
- (instancetype)initWithName:(NSString*)name text:(NSString*)text enabled:(BOOL)enabled;
@end

@interface SceneAppController : NSObject
- (instancetype)init;

- (void)bindMetalLayer:(CAMetalLayer*)layer;
- (void)bindMetalLayer:(CAMetalLayer*)layer inHostView:(NSView*)hostView;
- (void)drawableSizeChangedWithWidth:(NSInteger)width height:(NSInteger)height;

// Mouse position normalized to the view: (0, 0) = top-left,
// (1, 1) = bottom-right.  Feeds scene.mousePos01, which the parallax
// update uses to drive parallaxDisplacement.
// Accepts input from either the main window or the preview window;
// updates both scene structs so whichever renderer is active sees
// the change.
- (void)setMouseNormalizedX:(double)x y:(double)y;

// Prefer these source-specific entry points when the caller knows which
// Metal layer produced the mouse coordinate.  They remap through that layer's
// output scaling mode before updating scene.mousePos01.
- (void)setWallpaperMouseNormalizedX:(double)x y:(double)y;
- (void)setPreviewMouseNormalizedX:(double)x y:(double)y;

- (void)setWallpaperPointerDown:(BOOL)down;
- (void)setPreviewPointerDown:(BOOL)down;
- (void)setWallpaperPointerDown:(BOOL)down normalizedX:(double)x y:(double)y;
- (void)setPreviewPointerDown:(BOOL)down normalizedX:(double)x y:(double)y;

// A left-click at a normalized position (WE convention (0,0)=top-left): the renderer
// hit-tests it against clickable objects and dispatches cursorClick to the topmost one's
// script. Effective only when the JS runtime is active.
- (void)setWallpaperClickNormalizedX:(double)x y:(double)y;
- (void)setPreviewClickNormalizedX:(double)x y:(double)y;

- (BOOL)loadWallpaperAtURL:(NSURL*)url error:(NSError**)error;
- (void)loadWallpaperAtURL:(NSURL*)url completion:(void (^)(NSError* _Nullable error))completion;
- (void)loadWallpaperPreviewAtURL:(NSURL*)url completion:(void (^)(NSError* _Nullable error))completion;
- (void)applyLoadedWallpaperAtURL:(NSURL*)url completion:(void (^)(NSError* _Nullable error))completion;
- (NSArray<SceneComponent*>*)currentComponents;
- (NSArray<SceneComponent*>*)currentPreviewComponents;
- (NSArray<SceneProperty*>*)currentBooleanProperties;
- (NSArray<SceneProperty*>*)currentPreviewBooleanProperties;
- (void)setComponentVisibleWithId:(NSInteger)componentId type:(NSString*)type visible:(BOOL)visible;
- (void)setPreviewComponentVisibleWithId:(NSInteger)componentId type:(NSString*)type visible:(BOOL)visible;
- (void)setPropertyEnabled:(NSString*)name enabled:(BOOL)enabled;
- (void)setPreviewPropertyEnabled:(NSString*)name enabled:(BOOL)enabled;
- (void)setPropertyValue:(NSString*)name value:(NSString*)value;
- (void)setPreviewPropertyValue:(NSString*)name value:(NSString*)value;

// Per-wallpaper user-property overrides applied to the scene *before* shader
// compilation on the next load/reload.  This is the only path by which combo
// properties (baked into shader #defines) and other load-time settings take
// effect; slider/bool/color also flow through it so a reloaded wallpaper restores
// every persisted edit.  Set this to the about-to-load wallpaper's overrides
// right before calling a load/apply method.  Pass nil/empty to clear.
- (void)setPersistedPropertyOverrides:(nullable NSDictionary<NSString*, NSString*>*)overrides;

- (void)setPaused:(BOOL)paused;

// User-facing wallpaper pause/resume, driven by the menu-bar
// "暂停壁纸 / 恢复壁纸" items. Animation speed and video rate ramp while
// rendering remains at the configured target FPS. After one exact zero-rate
// endpoint frame is presented, rendering is fully suspended until resume;
// resume restarts target-FPS rendering at that same endpoint, then accelerates
// playback back to normal speed.
- (void)setWallpaperPlaybackPaused:(BOOL)paused;
- (BOOL)isWallpaperPlaybackPaused;

- (void)shutdownRendering;
- (void)presentPreviewWindowWithTitle:(NSString*)title;
- (BOOL)hasPreviewLoaded;

@property(nonatomic, copy, nullable) NSURL* assetsDirectoryURL;

- (void)updateRenderOptionsWithMaxFps:(double)maxFps adaptiveFrameRate:(BOOL)adaptiveFrameRate metalfxScale:(float)scale metalfxPolicy:(NSInteger)metalfxPolicy outputScalingMode:(NSInteger)outputScalingMode aggressiveOptimization:(BOOL)aggressiveOptimization dynamicDistortionQuality:(NSInteger)dynamicDistortionQuality maskBoundaryReconstructionQuality:(NSInteger)maskBoundaryReconstructionQuality antiAliasingSampleCount:(NSInteger)antiAliasingSampleCount frameInterpolation:(BOOL)frameInterpolation shaderMotionInjection:(BOOL)shaderMotionInjection dynamicResolution:(BOOL)dynamicResolution loadActionDontCare:(BOOL)loadActionDontCare godraysSamplePairing:(BOOL)godraysSamplePairing deferredFinalRoi:(BOOL)deferredFinalRoi lazyImagePingRts:(BOOL)lazyImagePingRts puppetEffectCompaction:(BOOL)puppetEffectCompaction puppetSparseTemporalEffects:(BOOL)puppetSparseTemporalEffects textSupersampling:(BOOL)textSupersampling;
- (double)currentMaxFps;
- (BOOL)isAdaptiveFrameRateEnabled;
- (float)currentMetalfxScale;
- (NSInteger)currentMetalFXPolicy;
- (NSInteger)currentOutputScalingMode;
- (BOOL)isAggressiveOptimizationEnabled;
- (NSInteger)currentDynamicDistortionQuality;
- (NSInteger)currentMaskBoundaryReconstructionQuality;
- (NSInteger)currentAntiAliasingSampleCount;
- (BOOL)isFrameInterpolationEnabled;
- (BOOL)isShaderMotionInjectionEnabled;
- (BOOL)isDynamicResolutionEnabled;
- (BOOL)isLoadActionDontCareEnabled;
- (BOOL)isGodraysSamplePairingEnabled;
- (BOOL)isDeferredFinalRoiEnabled;
- (BOOL)isLazyImagePingRtsEnabled;
- (BOOL)isPuppetEffectCompactionEnabled;
- (BOOL)isPuppetSparseTemporalEffectsEnabled;
- (BOOL)isTextSupersamplingEnabled;

// Web wallpapers use a separate WebKit presentation path. This controls the
// physical backing resolution used by legacy canvases on Retina displays and
// therefore intentionally lives outside MetalRendererOptions.
- (void)setWebRenderScale:(double)scale;
- (double)currentWebRenderScale;

// Capability query: YES only when the build target + runtime macOS +
// current Metal device all support MTLFXFrameInterpolator.  The Swift
// UI uses this to hide the experimental toggle on older machines.
- (BOOL)isFrameInterpolationAvailable;

// YES when the active project is a top-level video wallpaper or the current
// scene contains at least one video component. The Swift UI disables the FI
// toggle in either case because interpolating decoded video produces visible
// ghost artifacts. See MetalRenderer::drawFrame for the defensive scene-video
// enforcement of the same rule.
- (BOOL)currentSceneHasVideo;

- (NSURL* _Nullable)defaultProjectURL;
@end

NS_ASSUME_NONNULL_END
