#import <Cocoa/Cocoa.h>

#import "SceneAppController.h"

NS_ASSUME_NONNULL_BEGIN

@interface AppRootViewProvider : NSObject

- (instancetype)initWithController:(SceneAppController*)controller;
- (NSView*)makeView;
- (NSViewController*)makeController;
- (void)presentPreferences;

@end

NS_ASSUME_NONNULL_END
