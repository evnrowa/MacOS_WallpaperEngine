#import <AppKit/AppKit.h>
#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

// WKWebView presentation backend for top-level `type: web` projects. It owns
// the Wallpaper Engine browser bridge (properties, audio and media integration)
// while project dispatch and window lifetime stay in SceneAppController.
@interface WebWallpaperPlayer : NSObject

- (nullable instancetype)initWithProjectURL:(NSURL*)projectURL
                                  contentURL:(NSURL*)contentURL
                                      muted:(BOOL)muted
                          propertyOverrides:(nullable NSDictionary<NSString*, NSString*>*)overrides
                                       error:(NSError**)error NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

@property(nonatomic, readonly, copy) NSURL* projectURL;
@property(nonatomic, readonly, copy) NSURL* contentURL;
@property(nonatomic, getter=isPlaybackEnabled) BOOL playbackEnabled;
@property(nonatomic) double preferredFramesPerSecond;
// Fraction of the display's physical pixel dimensions used by legacy web
// canvases that size themselves from window.innerWidth/innerHeight. Modern
// devicePixelRatio-aware pages remain Retina-correct through WebKit.
@property(nonatomic) double renderScale;

- (void)attachToHostView:(NSView*)hostView;
- (void)applyUserPropertyNamed:(NSString*)name stringValue:(NSString*)value;
- (void)sendPointerMovedNormalizedX:(double)x y:(double)y;
- (void)sendPointerButtonDown:(BOOL)down normalizedX:(double)x y:(double)y;
- (void)sendClickNormalizedX:(double)x y:(double)y;
- (void)invalidate;

@end

NS_ASSUME_NONNULL_END
