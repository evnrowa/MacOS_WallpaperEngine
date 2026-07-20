#import "ScenePreviewSession.h"

#import "MetalView.h"

#import <malloc/malloc.h>

@interface ScenePreviewSession () <NSWindowDelegate> {
    NSWindow* _window;
    MetalView* _metalView;
    id _occlusionObserver;

    ScenePreviewSurfaceReadyHandler _surfaceReadyHandler;
    ScenePreviewDrawableSizeChangedHandler _drawableSizeChangedHandler;
    ScenePreviewMouseHandler _mouseMovedHandler;
    ScenePreviewMouseHandler _mouseClickHandler;
    ScenePreviewMouseButtonHandler _mouseButtonHandler;
    ScenePreviewCloseRequestedHandler _closeRequestedHandler;
    ScenePreviewLiveResizeHandler _liveResizeHandler;
    ScenePreviewOcclusionChangedHandler _occlusionChangedHandler;
}
- (void)detachSurfaceCallbacksAndObserver;
@end

@implementation ScenePreviewSession

- (instancetype)initWithSurfaceReadyHandler:(ScenePreviewSurfaceReadyHandler)surfaceReadyHandler
                 drawableSizeChangedHandler:(ScenePreviewDrawableSizeChangedHandler)drawableSizeChangedHandler
                              mouseMovedHandler:(ScenePreviewMouseHandler)mouseMovedHandler
                              mouseClickHandler:(ScenePreviewMouseHandler)mouseClickHandler
                             mouseButtonHandler:(ScenePreviewMouseButtonHandler)mouseButtonHandler
                         closeRequestedHandler:(ScenePreviewCloseRequestedHandler)closeRequestedHandler
                              liveResizeHandler:(ScenePreviewLiveResizeHandler)liveResizeHandler
                       occlusionChangedHandler:(ScenePreviewOcclusionChangedHandler)occlusionChangedHandler {
    self = [super init];
    if (self) {
        _surfaceReadyHandler = [surfaceReadyHandler copy];
        _drawableSizeChangedHandler = [drawableSizeChangedHandler copy];
        _mouseMovedHandler = [mouseMovedHandler copy];
        _mouseClickHandler = [mouseClickHandler copy];
        _mouseButtonHandler = [mouseButtonHandler copy];
        _closeRequestedHandler = [closeRequestedHandler copy];
        _liveResizeHandler = [liveResizeHandler copy];
        _occlusionChangedHandler = [occlusionChangedHandler copy];
    }
    return self;
}

- (void)ensureSurface {
    NSAssert([NSThread isMainThread], @"Preview surfaces must be created on the main thread");
    if (_window) return;

    const NSRect frame = NSMakeRect(0, 0, 960, 540);
    const NSWindowStyleMask style =
        NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskResizable;
    _window = [[NSWindow alloc] initWithContentRect:frame
                                          styleMask:style
                                            backing:NSBackingStoreBuffered
                                              defer:NO];
    _window.identifier = @"PreviewWindow";
    _window.delegate = self;

    _metalView = [[MetalView alloc] initWithFrame:_window.contentView.bounds];
    _metalView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

    __unsafe_unretained ScenePreviewSession* weakSelf = self;
    _metalView.drawableSizeChangedHandler = ^(CGSize size) {
        ScenePreviewSession* session = weakSelf;
        if (session && session->_drawableSizeChangedHandler) {
            session->_drawableSizeChangedHandler(size);
        }
    };
    _metalView.mouseNormalizedHandler = ^(CGPoint point) {
        ScenePreviewSession* session = weakSelf;
        if (session && session->_mouseMovedHandler) {
            session->_mouseMovedHandler(point);
        }
    };
    _metalView.mouseClickHandler = ^(CGPoint point) {
        ScenePreviewSession* session = weakSelf;
        if (session && session->_mouseClickHandler) {
            session->_mouseClickHandler(point);
        }
    };
    _metalView.mouseButtonHandler = ^(CGPoint point, BOOL pressed) {
        ScenePreviewSession* session = weakSelf;
        if (session && session->_mouseButtonHandler) {
            session->_mouseButtonHandler(point, pressed);
        }
    };

    [_window setContentView:_metalView];

    _occlusionObserver = [[NSNotificationCenter defaultCenter]
        addObserverForName:NSWindowDidChangeOcclusionStateNotification
                    object:_window
                     queue:[NSOperationQueue mainQueue]
                usingBlock:^(NSNotification* note) {
        ScenePreviewSession* session = weakSelf;
        NSWindow* window = note.object;
        if (!session || !window || window != session->_window) return;
        const BOOL visible =
            (window.occlusionState & NSWindowOcclusionStateVisible) != 0;
        if (session->_occlusionChangedHandler) {
            session->_occlusionChangedHandler(!visible);
        }
    }];

    if (_surfaceReadyHandler) {
        _surfaceReadyHandler(_metalView.metalLayer, _metalView);
    }
}

- (void)showWithTitle:(NSString*)title {
    NSAssert([NSThread isMainThread], @"Preview windows must be shown on the main thread");
    [self ensureSurface];
    _window.title = title.length > 0
        ? [NSString stringWithFormat:@"Preview - %@", title]
        : @"Preview";
    [_window makeKeyAndOrderFront:nil];
}

- (BOOL)closeSurface {
    NSAssert([NSThread isMainThread], @"Preview surfaces must be closed on the main thread");
    NSWindow* window = _window;
    MetalView* metalView = _metalView;
    CAMetalLayer* layer = metalView.metalLayer;

    [self detachSurfaceCallbacksAndObserver];
    if (layer) {
        layer.drawableSize = CGSizeZero;
        layer.device = nil;
    }
    metalView.wantsLayer = NO;
    if (window) {
        window.delegate = nil;
        [window orderOut:nil];
        [window setContentView:nil];
    }
    _metalView = nil;
    _window = nil;

    malloc_zone_pressure_relief(nullptr, 0);
    return window != nil;
}

- (void)detachSurfaceCallbacksAndObserver {
    MetalView* metalView = _metalView;
    if (_occlusionObserver) {
        [[NSNotificationCenter defaultCenter] removeObserver:_occlusionObserver];
        _occlusionObserver = nil;
    }
    metalView.drawableSizeChangedHandler = nil;
    metalView.mouseNormalizedHandler = nil;
    metalView.mouseClickHandler = nil;
    metalView.mouseButtonHandler = nil;
}

- (void)disconnectOwnerCallbacks {
    void (^disconnectOnMain)(void) = ^{
        [self detachSurfaceCallbacksAndObserver];
        _surfaceReadyHandler = nil;
        _drawableSizeChangedHandler = nil;
        _mouseMovedHandler = nil;
        _mouseClickHandler = nil;
        _mouseButtonHandler = nil;
        _closeRequestedHandler = nil;
        _liveResizeHandler = nil;
        _occlusionChangedHandler = nil;
    };
    if ([NSThread isMainThread]) {
        disconnectOnMain();
    } else {
        dispatch_sync(dispatch_get_main_queue(), disconnectOnMain);
    }
}

- (void)invalidate {
    void (^invalidateOnMain)(void) = ^{
        [self closeSurface];
        [self disconnectOwnerCallbacks];
    };
    if ([NSThread isMainThread]) {
        invalidateOnMain();
    } else {
        dispatch_sync(dispatch_get_main_queue(), invalidateOnMain);
    }
}

- (BOOL)windowShouldClose:(NSWindow*)sender {
    if (sender == _window) {
        if (_closeRequestedHandler) _closeRequestedHandler();
        return NO;
    }
    return YES;
}

- (void)windowWillClose:(NSNotification*)notification {
    if (notification.object == _window && _closeRequestedHandler) {
        _closeRequestedHandler();
    }
}

- (void)windowDidClose:(NSNotification*)notification {
    NSWindow* closedWindow = notification.object;
    if ([closedWindow.identifier isEqualToString:@"PreviewWindow"]) {
        closedWindow.delegate = nil;
    }
}

- (void)windowWillStartLiveResize:(NSNotification*)notification {
    if (notification.object == _window && _liveResizeHandler) {
        _liveResizeHandler(YES);
    }
}

- (void)windowDidEndLiveResize:(NSNotification*)notification {
    if (notification.object == _window && _liveResizeHandler) {
        _liveResizeHandler(NO);
    }
}

@end
