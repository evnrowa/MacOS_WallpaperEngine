#import <Cocoa/Cocoa.h>
#import <QuartzCore/CAMetalLayer.h>

NS_ASSUME_NONNULL_BEGIN

@interface MetalView : NSView
@property(nonatomic, readonly) CAMetalLayer* metalLayer;
@property(nonatomic, copy, nullable) void (^drawableSizeChangedHandler)(CGSize size);

// Fires on every mouse-move inside the view's tracking area.  The
// coordinates are normalized to the view: (0, 0) top-left,
// (1, 1) bottom-right.
@property(nonatomic, copy, nullable) void (^mouseNormalizedHandler)(CGPoint normalized);

// Fires on a left mouse-down inside the view, normalized like above. Drives the
// wallpaper's clickable scripts (cursorClick).
@property(nonatomic, copy, nullable) void (^mouseClickHandler)(CGPoint normalized);

// Fires when a mouse button is pressed/released inside the view, normalized like
// above. Drives WE pointer-state uniforms for interactive effects.
@property(nonatomic, copy, nullable) void (^mouseButtonHandler)(CGPoint normalized, BOOL pressed);

// Updates the handler from an AppKit global screen coordinate.  This is used
// by the desktop wallpaper window, which intentionally ignores mouse events so
// it does not steal desktop clicks.
- (void)updateMouseFromScreenPoint:(NSPoint)screenPoint;
// Emits a click from an AppKit global screen coordinate (desktop wallpaper path).
// Returns YES if the point was inside the view (and the handler fired).
- (BOOL)emitClickFromScreenPoint:(NSPoint)screenPoint;
// Emits a mouse button state from an AppKit global screen coordinate.
- (BOOL)emitButtonFromScreenPoint:(NSPoint)screenPoint pressed:(BOOL)pressed;
@end

NS_ASSUME_NONNULL_END
