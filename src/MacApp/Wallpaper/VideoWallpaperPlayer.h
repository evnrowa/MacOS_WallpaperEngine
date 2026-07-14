#import <Foundation/Foundation.h>
#import <QuartzCore/QuartzCore.h>

NS_ASSUME_NONNULL_BEGIN

typedef NS_ENUM(NSInteger, VideoWallpaperScalingMode) {
    VideoWallpaperScalingModeStretch = 0,
    VideoWallpaperScalingModeContain = 1,
    VideoWallpaperScalingModeCover = 2,
};

// A small AVFoundation presentation backend for top-level `type: video`
// projects. It deliberately owns playback/looping/layer policy only; project
// parsing and scene rendering remain separate modules.
@interface VideoWallpaperPlayer : NSObject

- (nullable instancetype)initWithContentURL:(NSURL*)contentURL
                                      muted:(BOOL)muted
                                      error:(NSError**)error NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;

@property(nonatomic, readonly, copy) NSURL* contentURL;
@property(nonatomic) VideoWallpaperScalingMode scalingMode;
@property(nonatomic, getter=isPlaybackEnabled) BOOL playbackEnabled;
// Continuous 0...1 playback multiplier used by the wallpaper pause ramp.
// A zero rate pauses AVPlayer at its current item time; raising it resumes
// from that exact media position rather than seeking or rebuilding the loop.
@property(nonatomic) float playbackRate;
@property(nonatomic, getter=isMuted) BOOL muted;

- (void)attachToHostLayer:(CALayer*)hostLayer;
- (void)invalidate;

@end

NS_ASSUME_NONNULL_END
