#pragma once

#import <Foundation/Foundation.h>

namespace SceneRuntime {

// Incremental Wallpaper Engine JS compatibility layered on top of the legacy
// inline prelude in WEScriptRuntime.mm. New pure-JS API shims live here so the
// runtime host bridge does not keep growing into one giant file.
NSString* WEScriptCompatibilityPrelude();

} // namespace SceneRuntime
