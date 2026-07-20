#import <Cocoa/Cocoa.h>
#import <QuartzCore/CAMetalLayer.h>

NS_ASSUME_NONNULL_BEGIN

typedef void (^ScenePreviewSurfaceReadyHandler)(CAMetalLayer* layer, NSView* hostView);
typedef void (^ScenePreviewDrawableSizeChangedHandler)(CGSize size);
typedef void (^ScenePreviewMouseHandler)(CGPoint point);
typedef void (^ScenePreviewMouseButtonHandler)(CGPoint point, BOOL pressed);
typedef void (^ScenePreviewCloseRequestedHandler)(void);
typedef void (^ScenePreviewLiveResizeHandler)(BOOL active);
typedef void (^ScenePreviewOcclusionChangedHandler)(BOOL occluded);

// Owns the preview window and its AppKit-facing lifecycle. Renderer, scene,
// media-player, and render-queue state remain with SceneAppController.
@interface ScenePreviewSession : NSObject

- (instancetype)initWithSurfaceReadyHandler:(ScenePreviewSurfaceReadyHandler)surfaceReadyHandler
                 drawableSizeChangedHandler:(ScenePreviewDrawableSizeChangedHandler)drawableSizeChangedHandler
                              mouseMovedHandler:(ScenePreviewMouseHandler)mouseMovedHandler
                              mouseClickHandler:(ScenePreviewMouseHandler)mouseClickHandler
                             mouseButtonHandler:(ScenePreviewMouseButtonHandler)mouseButtonHandler
                         closeRequestedHandler:(ScenePreviewCloseRequestedHandler)closeRequestedHandler
                              liveResizeHandler:(ScenePreviewLiveResizeHandler)liveResizeHandler
                       occlusionChangedHandler:(ScenePreviewOcclusionChangedHandler)occlusionChangedHandler;

// Both methods must be called on the main thread. Splitting creation from
// presentation lets the controller bind/rebuild its renderer before the window
// becomes visible, preserving the existing presentation order.
- (void)ensureSurface;
- (void)showWithTitle:(nullable NSString*)title;

// Tears down only the AppKit surface. The caller is responsible for draining
// renderer state and clearing media players before invoking this method. The
// return value reports whether a window existed, so the controller can keep
// ownership of its public close notification.
- (BOOL)closeSurface;

// Stops forwarding AppKit events without releasing the surface. The owning
// controller uses this before draining renderer state during deallocation.
- (void)disconnectOwnerCallbacks;

// Removes callbacks/observers and releases the AppKit surface without posting
// the user-facing preview-close notification.
- (void)invalidate;

@end

NS_ASSUME_NONNULL_END
