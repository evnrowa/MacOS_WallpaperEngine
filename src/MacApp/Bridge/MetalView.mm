#import "MetalView.h"

#include "DrawableCountPolicy.h"
#include "Metal/SignpostScope.h"

@implementation MetalView

+ (Class)layerClass {
    return [CAMetalLayer class];
}

- (CALayer*)makeBackingLayer {
    return [CAMetalLayer layer];
}

- (CAMetalLayer*)metalLayer {
    return (CAMetalLayer*)self.layer;
}

- (instancetype)initWithFrame:(NSRect)frame {
    self = [super initWithFrame:frame];
    if (self) {
        self.wantsLayer = YES;
        self.metalLayer.contentsScale = NSScreen.mainScreen.backingScaleFactor;
        if ([self.metalLayer respondsToSelector:@selector(setMaximumDrawableCount:)]) {
            // The controller reapplies this policy whenever the configured FPS
            // changes. Start at the 60 fps default here so construction also
            // preserves the double-buffer memory saving.
            self.metalLayer.maximumDrawableCount =
                SceneMacOS::requestedDrawableCount(60.0);
        }
    }
    return self;
}

- (void)layout {
    [super layout];
    const CGFloat scale = self.window.screen ? self.window.screen.backingScaleFactor : NSScreen.mainScreen.backingScaleFactor;
    self.metalLayer.contentsScale = scale;
    const CGSize size = self.bounds.size;
    self.metalLayer.drawableSize = CGSizeMake(size.width * scale, size.height * scale);
    if (self.drawableSizeChangedHandler) {
        self.drawableSizeChangedHandler(self.metalLayer.drawableSize);
    }
    [self updateTrackingAreas];
}

// Install a fresh tracking area spanning the full view bounds so we
// receive mouseMoved: events regardless of focus / first-responder
// state.  Called on every layout + on initial setup; any previous
// tracking area is removed so we don't stack duplicates.
- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    for (NSTrackingArea* area in [self.trackingAreas copy]) {
        [self removeTrackingArea:area];
    }
    NSTrackingAreaOptions options = (NSTrackingActiveAlways
                                     | NSTrackingMouseMoved
                                     | NSTrackingInVisibleRect);
    NSTrackingArea* area = [[NSTrackingArea alloc] initWithRect:NSZeroRect
                                                        options:options
                                                          owner:self
                                                       userInfo:nil];
    [self addTrackingArea:area];
}

- (void)emitMouseNormalizedFromLocalPoint:(NSPoint)local {
    Metal::OptionalSignpostScope spMouseNormalize(Metal::signpostProfileEnabled(), "app.mouse_normalize");
    if (!self.mouseNormalizedHandler) return;
    const NSRect bounds = self.bounds;
    if (bounds.size.width < 1.0 || bounds.size.height < 1.0) return;
    // Match original WE's mouse convention (see Linux-WE CScene::updateMouse
    // and CImage::updateScreenSpacePosition): normalized to **[0, 1]** with
    // (0, 0) at the top-left corner of the viewport.  The downstream
    // parallax formula is `target = mousePos01 * amount * influence` —
    // which expects mousePos to stay positive and centered around (0.5,
    // 0.5) when idle, not around (0, 0).  Using a centered [-1, +1]
    // range (our original Metal port's choice) halves the idle-center
    // displacement to zero and doubles the edge-swing amplitude, which
    // visually shows as "parallax is broken" relative to WE reference.
    //
    // AppKit's local point is Y-up (0 at view bottom).  We flip to
    // Y-down (0 at top) to match the screen-space convention used by
    // CScene::updateMouse (mouseY = (pos.y - viewport.y) / viewport.w,
    // where pos.y is Win32 top-left pixel Y).
    const CGFloat nx = MIN(1.0, MAX(0.0, (local.x - NSMinX(bounds)) / bounds.size.width));
    const CGFloat ny = MIN(1.0, MAX(0.0, 1.0 - ((local.y - NSMinY(bounds)) / bounds.size.height)));
    self.mouseNormalizedHandler(CGPointMake(nx, ny));
}

- (void)mouseMoved:(NSEvent*)event {
    Metal::OptionalSignpostScope spMouseEvent(Metal::signpostProfileEnabled(), "app.mouse_event_local");
    const NSPoint local = [self convertPoint:event.locationInWindow fromView:nil];
    [self emitMouseNormalizedFromLocalPoint:local];
}

- (void)emitClickNormalizedFromLocalPoint:(NSPoint)local {
    if (!self.mouseClickHandler) return;
    const NSRect bounds = self.bounds;
    if (bounds.size.width <= 0.0 || bounds.size.height <= 0.0) return;
    const CGFloat nx = MIN(1.0, MAX(0.0, (local.x - NSMinX(bounds)) / bounds.size.width));
    const CGFloat ny = MIN(1.0, MAX(0.0, 1.0 - ((local.y - NSMinY(bounds)) / bounds.size.height)));
    self.mouseClickHandler(CGPointMake(nx, ny));
}

- (void)emitButtonNormalizedFromLocalPoint:(NSPoint)local pressed:(BOOL)pressed {
    if (!self.mouseButtonHandler) return;
    const NSRect bounds = self.bounds;
    if (bounds.size.width <= 0.0 || bounds.size.height <= 0.0) return;
    const CGFloat nx = MIN(1.0, MAX(0.0, (local.x - NSMinX(bounds)) / bounds.size.width));
    const CGFloat ny = MIN(1.0, MAX(0.0, 1.0 - ((local.y - NSMinY(bounds)) / bounds.size.height)));
    self.mouseButtonHandler(CGPointMake(nx, ny), pressed);
}

- (void)mouseDown:(NSEvent*)event {
    const NSPoint local = [self convertPoint:event.locationInWindow fromView:nil];
    [self emitButtonNormalizedFromLocalPoint:local pressed:YES];
    [self emitClickNormalizedFromLocalPoint:local];
    [super mouseDown:event];
}

- (void)mouseUp:(NSEvent*)event {
    const NSPoint local = [self convertPoint:event.locationInWindow fromView:nil];
    [self emitButtonNormalizedFromLocalPoint:local pressed:NO];
    [super mouseUp:event];
}

- (void)rightMouseDown:(NSEvent*)event {
    const NSPoint local = [self convertPoint:event.locationInWindow fromView:nil];
    [self emitButtonNormalizedFromLocalPoint:local pressed:YES];
    [super rightMouseDown:event];
}

- (void)rightMouseUp:(NSEvent*)event {
    const NSPoint local = [self convertPoint:event.locationInWindow fromView:nil];
    [self emitButtonNormalizedFromLocalPoint:local pressed:NO];
    [super rightMouseUp:event];
}

- (void)otherMouseDown:(NSEvent*)event {
    const NSPoint local = [self convertPoint:event.locationInWindow fromView:nil];
    [self emitButtonNormalizedFromLocalPoint:local pressed:YES];
    [super otherMouseDown:event];
}

- (void)otherMouseUp:(NSEvent*)event {
    const NSPoint local = [self convertPoint:event.locationInWindow fromView:nil];
    [self emitButtonNormalizedFromLocalPoint:local pressed:NO];
    [super otherMouseUp:event];
}

- (BOOL)emitClickFromScreenPoint:(NSPoint)screenPoint {
    if (!self.window) return NO;
    const NSPoint windowPoint = [self.window convertPointFromScreen:screenPoint];
    const NSPoint local = [self convertPoint:windowPoint fromView:nil];
    if (!NSPointInRect(local, self.bounds)) return NO;
    [self emitClickNormalizedFromLocalPoint:local];
    return YES;
}

- (BOOL)emitButtonFromScreenPoint:(NSPoint)screenPoint pressed:(BOOL)pressed {
    if (!self.window) return NO;
    const NSPoint windowPoint = [self.window convertPointFromScreen:screenPoint];
    const NSPoint local = [self convertPoint:windowPoint fromView:nil];
    if (!NSPointInRect(local, self.bounds)) return NO;
    [self emitButtonNormalizedFromLocalPoint:local pressed:pressed];
    return YES;
}

- (void)updateMouseFromScreenPoint:(NSPoint)screenPoint {
    Metal::OptionalSignpostScope spWallpaperMouse(Metal::signpostProfileEnabled(), "app.wallpaper_mouse_screen");
    if (!self.window) return;
    const NSPoint windowPoint = [self.window convertPointFromScreen:screenPoint];
    const NSPoint local = [self convertPoint:windowPoint fromView:nil];
    if (!NSPointInRect(local, self.bounds)) return;
    [self emitMouseNormalizedFromLocalPoint:local];
}

// Forward the other mouse variants so tracking still fires during
// drag or hover-with-click.
- (void)mouseDragged:(NSEvent*)event { [self mouseMoved:event]; }
- (void)mouseEntered:(NSEvent*)event { [self mouseMoved:event]; }
- (void)mouseExited:(NSEvent*)event  { /* no-op: keep last value */ }

@end
