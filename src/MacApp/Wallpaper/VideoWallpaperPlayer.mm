#import "VideoWallpaperPlayer.h"

#import <AVFoundation/AVFoundation.h>
#import <AppKit/AppKit.h>

#include <cmath>
#include <atomic>

#include "WallpaperEngine/Logging/Log.h"

static NSString* const kVideoWallpaperErrorDomain = @"VideoWallpaperPlayer";

@interface VideoWallpaperPlayer () {
    AVURLAsset* _asset;
    AVQueuePlayer* _player;
    AVPlayerLooper* _looper;
    AVPlayerLayer* _playerLayer;
    __weak CALayer* _hostLayer;
    VideoWallpaperScalingMode _scalingMode;
    BOOL _playbackEnabled;
    std::atomic<float> _playbackRate;
    std::atomic_bool _rateRefreshScheduled;
    BOOL _invalidated;
}
@property(nonatomic, readwrite, copy) NSURL* contentURL;
@end

@implementation VideoWallpaperPlayer

- (instancetype)initWithContentURL:(NSURL*)contentURL
                              muted:(BOOL)muted
                              error:(NSError**)error {
    self = [super init];
    if (!self) return nil;

    if (!contentURL.isFileURL || contentURL.path.length == 0) {
        if (error) {
            *error = [NSError errorWithDomain:kVideoWallpaperErrorDomain
                                         code:1
                                     userInfo:@{NSLocalizedDescriptionKey: @"无效的本地 video 文件 URL"}];
        }
        return nil;
    }
    BOOL isDirectory = NO;
    if (![[NSFileManager defaultManager] fileExistsAtPath:contentURL.path isDirectory:&isDirectory] || isDirectory) {
        if (error) {
            NSString* message = [NSString stringWithFormat:@"video 文件不存在: %@", contentURL.path];
            *error = [NSError errorWithDomain:kVideoWallpaperErrorDomain
                                         code:2
                                     userInfo:@{NSLocalizedDescriptionKey: message}];
        }
        return nil;
    }

    _contentURL = [contentURL copy];
    _asset = [AVURLAsset URLAssetWithURL:_contentURL options:@{
        AVURLAssetPreferPreciseDurationAndTimingKey: @NO,
    }];
    AVPlayerItem* templateItem = [AVPlayerItem playerItemWithAsset:_asset];
    _player = [AVQueuePlayer queuePlayerWithItems:@[]];
    _player.actionAtItemEnd = AVPlayerActionAtItemEndNone;
    _player.automaticallyWaitsToMinimizeStalling = YES;
    _player.allowsExternalPlayback = NO;
    _player.muted = muted;
    if ([_player respondsToSelector:@selector(setPreventsDisplaySleepDuringVideoPlayback:)]) {
        _player.preventsDisplaySleepDuringVideoPlayback = NO;
    }
    _looper = [AVPlayerLooper playerLooperWithPlayer:_player templateItem:templateItem];

    _playerLayer = [AVPlayerLayer playerLayerWithPlayer:_player];
    _playerLayer.backgroundColor = NSColor.blackColor.CGColor;
    _playerLayer.autoresizingMask = kCALayerWidthSizable | kCALayerHeightSizable;
    _playerLayer.needsDisplayOnBoundsChange = YES;

    _scalingMode = VideoWallpaperScalingModeCover;
    // The controller attaches the layer and applies pause/occlusion policy
    // before enabling playback, preventing a newly-created audible player
    // from briefly overlapping the wallpaper it replaces.
    _playbackEnabled = NO;
    _playbackRate.store(1.0f, std::memory_order_relaxed);
    _rateRefreshScheduled.store(false, std::memory_order_relaxed);
    [self applyScalingMode];
    [self refreshPlaybackState];
    [self logAssetReadinessWhenAvailable];
    sLog.out("[VideoWallpaper] opened ", _contentURL.path.UTF8String);
    return self;
}

- (void)dealloc {
    [self invalidate];
}

- (void)logAssetReadinessWhenAvailable {
    NSArray<NSString*>* keys = @[@"playable", @"tracks", @"duration"];
    __weak VideoWallpaperPlayer* weakSelf = self;
    [_asset loadValuesAsynchronouslyForKeys:keys completionHandler:^{
        dispatch_async(dispatch_get_main_queue(), ^{
            VideoWallpaperPlayer* strongSelf = weakSelf;
            if (!strongSelf || strongSelf->_invalidated) return;

            NSError* loadError = nil;
            for (NSString* key in keys) {
                const AVKeyValueStatus status = [strongSelf->_asset statusOfValueForKey:key error:&loadError];
                if (status == AVKeyValueStatusFailed || status == AVKeyValueStatusCancelled) {
                    const char* reason = loadError.localizedDescription.UTF8String ?: "unknown error";
                    sLog.error("[VideoWallpaper] asset load failed: ", reason);
                    return;
                }
            }

            CGSize presentationSize = CGSizeZero;
            AVAssetTrack* videoTrack = [strongSelf->_asset tracksWithMediaType:AVMediaTypeVideo].firstObject;
            if (videoTrack) {
                const CGSize transformed = CGSizeApplyAffineTransform(videoTrack.naturalSize,
                                                                       videoTrack.preferredTransform);
                presentationSize = CGSizeMake(std::fabs(transformed.width), std::fabs(transformed.height));
            }
            const Float64 duration = CMTimeGetSeconds(strongSelf->_asset.duration);
            sLog.out("[VideoWallpaper] ready size=", (int)std::llround(presentationSize.width),
                     "x", (int)std::llround(presentationSize.height),
                     " duration=", std::isfinite(duration) ? duration : 0.0,
                     " playable=", strongSelf->_asset.playable ? 1 : 0);
        });
    }];
}

- (void)attachToHostLayer:(CALayer*)hostLayer {
    NSParameterAssert([NSThread isMainThread]);
    if (_invalidated || !hostLayer) return;
    if (_hostLayer != hostLayer || _playerLayer.superlayer != hostLayer) {
        [_playerLayer removeFromSuperlayer];
        _hostLayer = hostLayer;
        [hostLayer addSublayer:_playerLayer];
    }
    hostLayer.masksToBounds = YES;
    _playerLayer.contentsScale = hostLayer.contentsScale;
    _playerLayer.frame = hostLayer.bounds;
}

- (void)setScalingMode:(VideoWallpaperScalingMode)scalingMode {
    if (_scalingMode == scalingMode) return;
    _scalingMode = scalingMode;
    [self applyScalingMode];
}

- (void)applyScalingMode {
    switch (_scalingMode) {
        case VideoWallpaperScalingModeStretch:
            _playerLayer.videoGravity = AVLayerVideoGravityResize;
            break;
        case VideoWallpaperScalingModeContain:
            _playerLayer.videoGravity = AVLayerVideoGravityResizeAspect;
            break;
        case VideoWallpaperScalingModeCover:
        default:
            _playerLayer.videoGravity = AVLayerVideoGravityResizeAspectFill;
            break;
    }
}

- (void)setPlaybackEnabled:(BOOL)playbackEnabled {
    NSParameterAssert([NSThread isMainThread]);
    if (_playbackEnabled == playbackEnabled) return;
    _playbackEnabled = playbackEnabled;
    [self refreshPlaybackState];
}

- (void)refreshPlaybackState {
    NSParameterAssert([NSThread isMainThread]);
    const float rate = std::clamp(
        _playbackRate.load(std::memory_order_relaxed), 0.0f, 1.0f);
    if (_invalidated || !_playbackEnabled || rate <= 1e-4f) {
        [_player pause];
        return;
    }
    if (@available(macOS 10.12, *)) {
        [_player playImmediatelyAtRate:rate];
    } else {
        [_player play];
        _player.rate = rate;
    }
}

- (float)playbackRate {
    return _playbackRate.load(std::memory_order_relaxed);
}

- (void)setPlaybackRate:(float)playbackRate {
    const float rate = std::clamp(playbackRate, 0.0f, 1.0f);
    const float previous = _playbackRate.exchange(rate, std::memory_order_relaxed);
    if (std::fabs(previous - rate) <= 1e-4f) return;

    if ([NSThread isMainThread]) {
        [self refreshPlaybackState];
        return;
    }

    // Render cadence owns the ramp, while AVPlayer mutations remain on the
    // main queue. Coalesce display-link updates: the scheduled block always
    // reads the latest atomic rate, so it cannot apply an obsolete step.
    if (_rateRefreshScheduled.exchange(true, std::memory_order_acq_rel)) return;
    __weak VideoWallpaperPlayer* weakSelf = self;
    dispatch_async(dispatch_get_main_queue(), ^{
        VideoWallpaperPlayer* strongSelf = weakSelf;
        if (!strongSelf) return;
        strongSelf->_rateRefreshScheduled.store(false, std::memory_order_release);
        [strongSelf refreshPlaybackState];
    });
}

- (BOOL)isMuted {
    return _player.muted;
}

- (void)setMuted:(BOOL)muted {
    _player.muted = muted;
}

- (void)invalidate {
    NSParameterAssert([NSThread isMainThread]);
    if (_invalidated) return;
    _invalidated = YES;
    [_player pause];
    [_looper disableLooping];
    [_player removeAllItems];
    [_playerLayer removeFromSuperlayer];
    _hostLayer = nil;
    _playerLayer.player = nil;
    _looper = nil;
    _player = nil;
    _asset = nil;
}

@end
