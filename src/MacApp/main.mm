#import <Cocoa/Cocoa.h>

#include <iostream>
#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <sys/stat.h>

#include "WallpaperEngine/Logging/Log.h"
#include "Metal/SignpostScope.h"
#include "SceneRuntime/NowPlayingState.h"

#import "SceneAppController.h"
#import "MetalView.h"
#import "UI/AppRootViewProvider.h"

// ─── Now-playing AppleScript poll ─────────────────────────────────────────────
// MediaRemote is restricted for 3rd-party apps on macOS 26, so we read Apple Music / Spotify
// directly via AppleScript (each player in its own NSAppleScript so an uninstalled player's
// app-specific terms don't fail to compile). Runs on a background queue every ~2s and updates
// the shared SceneRuntime::NowPlaying state the renderer reads. The first control of a player
// triggers a one-time Automation permission prompt (Info.plist NSAppleEventsUsageDescription).
static NSString* NPRunAppleScript(NSString* src) {
    NSString* result = nil;
    @autoreleasepool {
        // Run via osascript (a subprocess), NOT NSAppleScript: NSAppleScript requires the main
        // thread (it silently fails on our background poll queue), and a subprocess also avoids
        // stalling the render thread.
        NSTask* task = [[NSTask alloc] init];
        task.executableURL = [NSURL fileURLWithPath:@"/usr/bin/osascript"];
        task.arguments = @[@"-e", src];
        NSPipe* outPipe = [NSPipe pipe];
        task.standardOutput = outPipe;
        task.standardError = [NSPipe pipe];
        NSError* err = nil;
        if (![task launchAndReturnError:&err]) return nil;
        NSData* out = [outPipe.fileHandleForReading readDataToEndOfFile];
        [task waitUntilExit];
        NSString* s = [[NSString alloc] initWithData:out encoding:NSUTF8StringEncoding];
        result = [[s stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]] copy];
    }
    return result;
}

static bool NPFilesHaveSameContents(NSString* a, NSString* b) {
    if (!a.length || !b.length) return false;
    NSFileManager* fm = [NSFileManager defaultManager];
    NSDictionary<NSFileAttributeKey, id>* aa = [fm attributesOfItemAtPath:a error:nil];
    NSDictionary<NSFileAttributeKey, id>* ba = [fm attributesOfItemAtPath:b error:nil];
    if (!aa || !ba) return false;
    if ([aa fileSize] != [ba fileSize]) return false;
    NSData* ad = [NSData dataWithContentsOfFile:a options:NSDataReadingMappedIfSafe error:nil];
    NSData* bd = [NSData dataWithContentsOfFile:b options:NSDataReadingMappedIfSafe error:nil];
    return ad && bd && [ad isEqualToData:bd];
}

static bool NPPublishArtworkIfChanged(NSString* tmpPath, NSString* artPath) {
    NSFileManager* fm = [NSFileManager defaultManager];
    if (!tmpPath.length || ![fm fileExistsAtPath:tmpPath]) {
        return artPath.length && [fm fileExistsAtPath:artPath];
    }
    if (artPath.length && [fm fileExistsAtPath:artPath] &&
        NPFilesHaveSameContents(tmpPath, artPath)) {
        [fm removeItemAtPath:tmpPath error:nil];
        return true;
    }
    if (rename(tmpPath.fileSystemRepresentation, artPath.fileSystemRepresentation) == 0) {
        return true;
    }
    return artPath.length && [fm fileExistsAtPath:artPath];
}

static bool NPExtractArtworkColors(NSString* path,
                                   float primary[3],
                                   float secondary[3],
                                   float tertiary[3]) {
    if (!path.length) return false;
    @autoreleasepool {
        NSImage* image = [[NSImage alloc] initWithContentsOfFile:path];
        if (!image) return false;
        NSRect proposed = NSMakeRect(0, 0, image.size.width, image.size.height);
        CGImageRef cg = [image CGImageForProposedRect:&proposed context:nil hints:nil];
        if (!cg) return false;

        constexpr size_t w = 32;
        constexpr size_t h = 32;
        std::vector<uint8_t> pixels(w * h * 4, 0);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        const CGBitmapInfo bitmapInfo =
            static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast) |
            static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big);
        CGContextRef ctx = CGBitmapContextCreate(pixels.data(), w, h, 8, w * 4, cs,
                                                 bitmapInfo);
        CGColorSpaceRelease(cs);
        if (!ctx) return false;
        CGContextSetBlendMode(ctx, kCGBlendModeCopy);
        CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), cg);
        CGContextRelease(ctx);

        double sumR = 0.0, sumG = 0.0, sumB = 0.0, sumW = 0.0;
        double usableSumR = 0.0, usableSumG = 0.0, usableSumB = 0.0, usableSumW = 0.0;
        double bestScore = -1.0;
        double bestR = 1.0, bestG = 1.0, bestB = 1.0;
        for (size_t i = 0; i < w * h; ++i) {
            const uint8_t* px = &pixels[i * 4];
            const double a = px[3] / 255.0;
            if (a <= 0.05) continue;
            double r = (px[0] / 255.0) / a;
            double g = (px[1] / 255.0) / a;
            double b = (px[2] / 255.0) / a;
            r = std::clamp(r, 0.0, 1.0);
            g = std::clamp(g, 0.0, 1.0);
            b = std::clamp(b, 0.0, 1.0);
            const double mx = std::max(r, std::max(g, b));
            const double mn = std::min(r, std::min(g, b));
            const double sat = mx <= 0.0001 ? 0.0 : (mx - mn) / mx;
            const double luma = r * 0.2126 + g * 0.7152 + b * 0.0722;
            const double weight = a * (0.35 + sat);
            sumR += r * weight;
            sumG += g * weight;
            sumB += b * weight;
            sumW += weight;

            const bool nearBlack = mx < 0.14 || luma < 0.10;
            if (!nearBlack) {
                usableSumR += r * weight;
                usableSumG += g * weight;
                usableSumB += b * weight;
                usableSumW += weight;
            }

            // Avoid choosing black matte/corners as the accent color. Some near-black compressed
            // pixels report high saturation, which xy's palette script then treats as a real cover
            // color for border/text updates.
            const double darkPenalty = std::clamp((luma - 0.10) / 0.25, 0.0, 1.0);
            const double score = (sat * 1.3 + (1.0 - std::abs(luma - 0.55))) * darkPenalty;
            if (!nearBlack && score > bestScore) {
                bestScore = score;
                bestR = r; bestG = g; bestB = b;
            }
        }
        if (sumW <= 0.0) return false;
        const bool useUsableAverage = usableSumW > 0.0 && usableSumW >= sumW * 0.08;
        const double avgR = useUsableAverage ? usableSumR / usableSumW : sumR / sumW;
        const double avgG = useUsableAverage ? usableSumG / usableSumW : sumG / sumW;
        const double avgB = useUsableAverage ? usableSumB / usableSumW : sumB / sumW;
        if (bestScore < 0.0) {
            bestR = avgR;
            bestG = avgG;
            bestB = avgB;
        }
        primary[0] = (float)avgR;
        primary[1] = (float)avgG;
        primary[2] = (float)avgB;
        secondary[0] = (float)bestR;
        secondary[1] = (float)bestG;
        secondary[2] = (float)bestB;
        tertiary[0] = (float)((avgR + bestR) * 0.5);
        tertiary[1] = (float)((avgG + bestG) * 0.5);
        tertiary[2] = (float)((avgB + bestB) * 0.5);
        return true;
    }
}

// The iTunes-Search-API catalog-artwork fallback is ON by default; opt out with
// SCENE_NOWPLAYING_CATALOG_ARTWORK=0 (e.g. an offline machine, or to avoid the network round-trip).
static bool NPCatalogArtworkEnabled() {
    static const bool enabled = [] {
        const char* raw = ::getenv("SCENE_NOWPLAYING_CATALOG_ARTWORK");
        if (!raw || !raw[0]) return true;  // default ON
        return !(raw[0] == '0' || raw[0] == 'f' || raw[0] == 'F' || raw[0] == 'n' || raw[0] == 'N');
    }();
    return enabled;
}

// Synchronous URL fetch with a hard timeout. Runs on the now-playing serial queue (never the main
// thread), so blocking briefly is fine; the timeout keeps a dead network from stalling the poll
// queue for NSURLSession's long default. Returns nil on any error / non-200 / timeout.
static NSData* NPFetchURLData(NSString* urlStr, NSTimeInterval timeout) {
    if (!urlStr.length) return nil;
    NSURL* url = [NSURL URLWithString:urlStr];
    if (!url) return nil;
    NSMutableURLRequest* req = [NSMutableURLRequest requestWithURL:url
        cachePolicy:NSURLRequestReloadIgnoringLocalCacheData timeoutInterval:timeout];
    __block NSData* result = nil;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    NSURLSessionDataTask* task = [[NSURLSession sharedSession] dataTaskWithRequest:req
        completionHandler:^(NSData* data, NSURLResponse* resp, NSError* err) {
            if (data && !err) {
                const NSInteger code = [resp isKindOfClass:[NSHTTPURLResponse class]]
                    ? ((NSHTTPURLResponse*)resp).statusCode : 200;
                if (code == 200) result = data;
            }
            dispatch_semaphore_signal(sem);
        }];
    [task resume];
    if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW,
            (int64_t)((timeout + 1.0) * NSEC_PER_SEC))) != 0) {
        [task cancel];  // timed out — abandon
    }
    return result;
}

// Resolve a cover-art URL for an Apple Music CATALOG/streaming track (one not added to the user's
// library, so AppleScript's `data of artwork 1 of current track` yields nothing) via Apple's public
// iTunes Search API. Returns a 600x600 artwork URL, or nil if no confident match. The album match
// matters: a song often appears on both a single and a compilation with DIFFERENT covers, and the
// now-playing album disambiguates them (e.g. "Butterflies - Single" vs "East Daygo Popstar").
static NSString* NPFetchCatalogArtworkURL(NSString* title, NSString* artist, NSString* album) {
    if (!title.length) return nil;
    NSString* term = artist.length ? [NSString stringWithFormat:@"%@ %@", artist, title] : title;
    NSURLComponents* comps = [NSURLComponents componentsWithString:@"https://itunes.apple.com/search"];
    comps.queryItems = @[
        [NSURLQueryItem queryItemWithName:@"term" value:term],
        [NSURLQueryItem queryItemWithName:@"entity" value:@"song"],
        [NSURLQueryItem queryItemWithName:@"limit" value:@"10"],
    ];
    NSURL* url = comps.URL;
    if (!url) return nil;
    NSData* d = NPFetchURLData(url.absoluteString, 5.0);
    if (!d.length) return nil;
    id json = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
    NSArray* results = [json isKindOfClass:[NSDictionary class]] ? json[@"results"] : nil;
    if (![results isKindOfClass:[NSArray class]] || results.count == 0) return nil;
    NSDictionary* best = nil;
    for (NSDictionary* r in results) {
        if (![r isKindOfClass:[NSDictionary class]]) continue;
        if (!best) best = r;  // fall back to the top (most relevant) result
        NSString* coll = r[@"collectionName"];
        if (album.length && [coll isKindOfClass:[NSString class]] &&
            [coll localizedCaseInsensitiveCompare:album] == NSOrderedSame) {
            best = r;
            break;
        }
    }
    NSString* art = best[@"artworkUrl100"];
    if (![art isKindOfClass:[NSString class]] || !art.length) return nil;
    return [art stringByReplacingOccurrencesOfString:@"100x100bb" withString:@"600x600bb"];
}

// One serial queue for ALL now-playing polls — the startup fetch, the distributed-notification
// refreshes, the optional periodic fallback, AND the track-change artwork retries below. Sharing a
// single serial queue guarantees no two NPPollOnce runs ever race on the artwork temp/published
// files. Function-local static so NPPollOnce (a free function) and startNowPlayingPoll share it.
static dispatch_queue_t NPPollQueue() {
    static dispatch_queue_t q;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ q = dispatch_queue_create("scene.nowplaying.poll", DISPATCH_QUEUE_SERIAL); });
    return q;
}

static double NPParseSeconds(NSString* raw) {
    if (![raw isKindOfClass:[NSString class]] || !raw.length) return 0.0;
    const double value = raw.doubleValue;
    return (std::isfinite(value) && value > 0.0) ? value : 0.0;
}

static void NPPollOnce() {
    @autoreleasepool {
        NSString* artPath = [NSTemporaryDirectory() stringByAppendingPathComponent:@"scene_nowplaying_art.png"];
        // osascript streams the (~1 MB) artwork into a TEMP file; we then publish it to artPath
        // with an atomic rename() so the render thread (loadExternalArtworkTexture reads artPath
        // concurrently) never observes a truncated / mid-write PNG.
        NSString* artTmpPath = [artPath stringByAppendingString:@".part"];
        NSString* out = nil;
        if ([NPRunAppleScript(@"application \"Spotify\" is running") isEqualToString:@"true"]) {
            out = NPRunAppleScript(
                @"on run\n"
                 "tell application \"Spotify\"\n"
                 "set ps to (player state as text)\n"
                 "if ps is \"playing\" or ps is \"paused\" then\n"
                 "set theDur to 0\n"
                 "set thePos to 0\n"
                 "try\n"
                 "set theDur to (duration of current track) / 1000.0\n"
                 "set thePos to player position\n"
                 "end try\n"
                 "return \"player=spotify|state=\" & ps & \"|title=\" & (name of current track) & \"|artist=\" & (artist of current track) & \"|album=\" & (album of current track) & \"|duration=\" & theDur & \"|position=\" & thePos & \"|artworkURL=\" & (artwork url of current track)\n"
                 "end if\n"
                 "end tell\n"
                 "return \"player=none\"\n"
                 "end run");
        }
        if (!out.length || [out isEqualToString:@"player=none"]) {
            if ([NPRunAppleScript(@"application \"Music\" is running") isEqualToString:@"true"]) {
                out = NPRunAppleScript([NSString stringWithFormat:
                    @"on run\n"
                     "tell application \"Music\"\n"
                     "set ps to (player state as text)\n"
                     "if ps is \"playing\" or ps is \"paused\" then\n"
                     "set theDur to 0\n"
                     "set thePos to 0\n"
                     "try\n"
                     "set theDur to duration of current track\n"
                     "set thePos to player position\n"
                     "end try\n"
                     "set ok to \"\"\n"
                     "try\n"
                     "if (count of artworks of current track) > 0 then\n"
                     "set raw to data of artwork 1 of current track\n"
                     "set fr to (open for access (POSIX file \"%@\") with write permission)\n"
                     "set eof fr to 0\n"
                     "write raw to fr\n"
                     "close access fr\n"
                     "set ok to \"%@\"\n"
                     "end if\n"
                     "end try\n"
                     "return \"player=music|state=\" & ps & \"|title=\" & (name of current track) & \"|artist=\" & (artist of current track) & \"|album=\" & (album of current track) & \"|duration=\" & theDur & \"|position=\" & thePos & \"|artwork=\" & ok\n"
                     "end if\n"
                     "end tell\n"
                     "return \"player=none\"\n"
                     "end run", artTmpPath, artTmpPath]);
            }
        }

        SceneRuntime::NowPlayingSnapshot snap;
        if (out.length && ![out isEqualToString:@"player=none"]) {
            if (const char* dbg = ::getenv("SCENE_NOWPLAYING_DEBUG"); dbg && dbg[0] == '1')
                NSLog(@"[NowPlaying] raw='%@'", out);
            NSMutableDictionary<NSString*, NSString*>* kv = [NSMutableDictionary dictionary];
            for (NSString* pair in [out componentsSeparatedByString:@"|"]) {
                NSRange eq = [pair rangeOfString:@"="];
                if (eq.location != NSNotFound)
                    kv[[pair substringToIndex:eq.location]] = [pair substringFromIndex:eq.location + 1];
            }
            snap.active = true;
            snap.playback = kv[@"state"].UTF8String ?: "playing";
            snap.title = kv[@"title"].UTF8String ?: "";
            snap.artist = kv[@"artist"].UTF8String ?: "";
            snap.album = kv[@"album"].UTF8String ?: "";
            snap.durationSeconds = NPParseSeconds(kv[@"duration"]);
            snap.positionSeconds = NPParseSeconds(kv[@"position"]);
            if (snap.durationSeconds > 0.0) {
                snap.positionSeconds = std::min(snap.positionSeconds, snap.durationSeconds);
            }
            NSString* musicArt = kv[@"artwork"];   // the TEMP path osascript just streamed to
            NSString* spotifyArt = kv[@"artworkURL"];
            if (musicArt.length && ![musicArt isEqualToString:@""]) {
                // Atomically publish temp -> artPath only when the artwork bytes changed.
                // Replacing an identical image every poll advances mtime, which xy interprets as
                // a new thumbnail event and replays its diagonal cover/text transition forever.
                if (NPPublishArtworkIfChanged(musicArt, artPath)) {
                    snap.hasThumbnail = true;
                    snap.thumbnailPath = artPath.UTF8String;
                }
            } else if (spotifyArt.length) {
                // Download the Spotify artwork URL only when the track changes.
                static NSString* lastKey = nil;
                NSString* key = [NSString stringWithFormat:@"%@|%@", kv[@"title"], kv[@"artist"]];
                if (![key isEqualToString:lastKey]) {
                    NSData* d = [NSData dataWithContentsOfURL:[NSURL URLWithString:spotifyArt]];
                    if (d.length && [d writeToFile:artPath atomically:YES]) lastKey = key;
                }
                if ([[NSFileManager defaultManager] fileExistsAtPath:artPath]) {
                    snap.hasThumbnail = true;
                    snap.thumbnailPath = artPath.UTF8String;
                }
            } else if ([kv[@"player"] isEqualToString:@"music"] && kv[@"title"].length &&
                       NPCatalogArtworkEnabled()) {
                // Apple Music CATALOG/streaming track (played from a playlist/radio but NOT added to
                // the library): metadata comes through AppleScript but artwork bytes do not, so
                // musicArt above is empty and the cover would otherwise fall to the authored default
                // (user-reported: some songs never show a cover). Fetch the SAME catalog cover from
                // the iTunes Search API. One network round-trip per track change, not per poll.
                static NSString* lastCatalogKey = nil;       // last track we resolved (or gave up on)
                static NSString* publishedCatalogKey = nil;  // last track whose art is live at artPath
                NSString* key = [NSString stringWithFormat:@"%@|%@|%@",
                                 kv[@"title"], kv[@"artist"], kv[@"album"]];
                if (![key isEqualToString:lastCatalogKey]) {
                    NSString* artURL = NPFetchCatalogArtworkURL(kv[@"title"], kv[@"artist"], kv[@"album"]);
                    if (!artURL.length) {
                        lastCatalogKey = key;  // no catalog match — stop searching this track
                    } else {
                        NSData* d = NPFetchURLData(artURL, 5.0);
                        if (d.length && [d writeToFile:artTmpPath atomically:YES] &&
                            NPPublishArtworkIfChanged(artTmpPath, artPath)) {
                            lastCatalogKey = key;
                            publishedCatalogKey = key;
                        }
                        // else: transient download/publish failure — leave lastCatalogKey so a
                        // follow-up retry poll re-attempts (bounded by the per-track retry budget).
                    }
                }
                // Serve artPath only when the live file actually belongs to THIS track; a catalog
                // miss must not show the previous track's cover.
                if ([key isEqualToString:publishedCatalogKey] &&
                    [[NSFileManager defaultManager] fileExistsAtPath:artPath]) {
                    snap.hasThumbnail = true;
                    snap.thumbnailPath = artPath.UTF8String;
                }
            }
            if (snap.hasThumbnail && snap.thumbnailPath.size() > 0) {
                NSString* publishedArt = [NSString stringWithUTF8String:snap.thumbnailPath.c_str()];
                snap.hasColors = NPExtractArtworkColors(publishedArt,
                                                        snap.primaryColor,
                                                        snap.secondaryColor,
                                                        snap.tertiaryColor);
            }
        }
        SceneRuntime::nowPlaying().set(snap);
        // Track-change artwork retry. Polling is event-driven (a distributed notification per
        // playback change; no steady-state timer — that was removed to kill the CPU "loom"). But
        // Apple Music loads a new track's artwork ASYNCHRONOUSLY, so right when the track-change
        // notification fires `data of artwork 1 of current track` is frequently empty / 0-bytes.
        // We then publish nothing (or a truncated file that fails to decode) and, with no follow-up
        // poll, the miss persists until the NEXT track change — the cover sticks on the authored
        // default until you replay an already-cached track (user-reported: 切歌→默认封面). Schedule a
        // few bounded follow-up polls after a track change so the artwork is picked up once Music
        // finishes loading it. Budget resets per track; a genuinely art-less track exhausts it and
        // correctly settles on the default. All retries run on NPPollQueue (serial → no file race).
        {
            static std::string s_lastTrackKey;
            static int s_retriesLeft = 0;
            const std::string trackKey = snap.active
                ? (snap.title + "\x1f" + snap.artist + "\x1f" + snap.album) : std::string();
            if (trackKey != s_lastTrackKey) {
                s_lastTrackKey = trackKey;
                s_retriesLeft = (snap.active && !trackKey.empty()) ? 6 : 0;
            }
            // A usable thumbnail = a published file that is plausibly a real image (a 0-byte / a few
            // hundred bytes file is the truncated mid-load write and won't decode).
            bool usableThumb = false;
            if (snap.active && snap.hasThumbnail && !snap.thumbnailPath.empty()) {
                struct stat stt;
                if (::stat(snap.thumbnailPath.c_str(), &stt) == 0 && stt.st_size > 1024)
                    usableThumb = true;
            }
            if (usableThumb) {
                s_retriesLeft = 0;  // got it — stop retrying this track
            } else if (snap.active && !trackKey.empty() && s_retriesLeft > 0) {
                --s_retriesLeft;
                dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(0.7 * NSEC_PER_SEC)),
                               NPPollQueue(), ^{ NPPollOnce(); });
            }
        }
        if (const char* dbg = ::getenv("SCENE_NOWPLAYING_DEBUG"); dbg && dbg[0] == '1')
            // NSLog's %s drops non-ASCII bytes entirely (a Chinese title logs as '') — use %@.
            NSLog(@"[NowPlaying] active=%d state=%s title='%@' artist='%@' pos=%.2f dur=%.2f thumb=%s hasColors=%d primary=%.3f,%.3f,%.3f secondary=%.3f,%.3f,%.3f tertiary=%.3f,%.3f,%.3f",
                  snap.active, snap.playback.c_str(),
                  [NSString stringWithUTF8String:snap.title.c_str()] ?: @"",
                  [NSString stringWithUTF8String:snap.artist.c_str()] ?: @"",
                  snap.positionSeconds, snap.durationSeconds,
                  snap.thumbnailPath.c_str(), snap.hasColors ? 1 : 0,
                  snap.primaryColor[0], snap.primaryColor[1], snap.primaryColor[2],
                  snap.secondaryColor[0], snap.secondaryColor[1], snap.secondaryColor[2],
                  snap.tertiaryColor[0], snap.tertiaryColor[1], snap.tertiaryColor[2]);
    }
}

static BOOL WallpaperWindowLooksLikeDesktopHost(NSDictionary* window, CGRect rect);
static BOOL WallpaperRectLooksScreenSized(CGRect rect);
static BOOL WallpaperDesktopClickDebugEnabled();
static NSPoint WallpaperScreenPointFromQuartzPoint(CGPoint point, NSWindow* window);
static BOOL WallpaperCGEventTypeIsMouseButton(CGEventType type);
static BOOL WallpaperCGEventTypeIsMouseDown(CGEventType type);
static CGEventType WallpaperCGEventTypeFromNSEventType(NSEventType type);

// Desktop-click hit-test for the passive global click monitor. `point` is a Quartz-global point
// (top-left origin, Y-down - matching CGEventGetLocation and kCGWindowBounds). Returns YES only
// when the topmost on-screen window under the point is a desktop element (our wallpaper / Finder
// desktop / icon window) rather than a real application window - so a desktop click drives the
// wallpaper's cursorClick while a click on an app window is ignored. The monitor is passive and
// cannot consume the event (Finder still reacts to the desktop click); that contention is accepted.
static BOOL WallpaperClickIsOnDesktop(CGPoint point, NSInteger wallpaperWindowNumber) {
    CFArrayRef allRef = CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly, kCGNullWindowID);
    CFArrayRef nonDesktopRef = CGWindowListCopyWindowInfo(
        kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements, kCGNullWindowID);
    if (!allRef || !nonDesktopRef) {
        if (allRef) CFRelease(allRef);
        if (nonDesktopRef) CFRelease(nonDesktopRef);
        return NO;
    }
    NSArray* allWindows = (__bridge NSArray*)allRef;            // front-to-back z-order
    NSArray* nonDesktopWindows = (__bridge NSArray*)nonDesktopRef;
    NSMutableSet<NSNumber*>* nonDesktopIDs = [NSMutableSet set];
    for (NSDictionary* w in nonDesktopWindows) {
        NSNumber* num = w[(__bridge NSString*)kCGWindowNumber];
        if (num) [nonDesktopIDs addObject:num];
    }
    BOOL result = NO;
    for (NSDictionary* w in allWindows) {
        NSNumber* num = w[(__bridge NSString*)kCGWindowNumber];
        if (!num) continue;
        NSNumber* alpha = w[(__bridge NSString*)kCGWindowAlpha];
        if (alpha && alpha.doubleValue <= 0.01) continue;
        NSDictionary* boundsDict = w[(__bridge NSString*)kCGWindowBounds];
        if (!boundsDict) continue;
        CGRect rect = CGRectZero;
        if (!CGRectMakeWithDictionaryRepresentation((__bridge CFDictionaryRef)boundsDict, &rect)) continue;
        if (!CGRectContainsPoint(rect, point)) continue;
        // First (topmost) window containing the point decides.
        const BOOL isWallpaperWindow = wallpaperWindowNumber > 0 && num.integerValue == wallpaperWindowNumber;
        const BOOL isListedDesktopElement = ![nonDesktopIDs containsObject:num];
        const BOOL isDesktopHost = WallpaperWindowLooksLikeDesktopHost(w, rect);
        result = isWallpaperWindow || isListedDesktopElement || isDesktopHost;
        if (WallpaperDesktopClickDebugEnabled()) {
            NSString* owner = w[(__bridge NSString*)kCGWindowOwnerName] ?: @"";
            NSString* name = w[(__bridge NSString*)kCGWindowName] ?: @"";
            NSNumber* layer = w[(__bridge NSString*)kCGWindowLayer] ?: @(0);
            std::cout << "[DesktopClick] point=(" << point.x << "," << point.y << ") topWindow="
                      << (owner.UTF8String ?: "") << "/" << (name.UTF8String ?: "")
                      << " layer=" << layer.longLongValue
                      << " num=" << num.longLongValue
                      << " bounds=(" << rect.origin.x << "," << rect.origin.y
                      << "," << rect.size.width << "," << rect.size.height << ")"
                      << " desktop=" << (result ? 1 : 0)
                      << " wallpaper=" << (isWallpaperWindow ? 1 : 0)
                      << " listedDesktop=" << (isListedDesktopElement ? 1 : 0)
                      << " desktopHost=" << (isDesktopHost ? 1 : 0) << std::endl;
        }
        break;
    }
    CFRelease(allRef);
    CFRelease(nonDesktopRef);
    return result;
}

static BOOL WallpaperRectLooksScreenSized(CGRect rect) {
    for (NSScreen* screen in NSScreen.screens) {
        const NSRect frame = screen.frame;
        if (rect.size.width >= frame.size.width - 2.0 &&
            rect.size.height >= frame.size.height - 2.0) {
            return YES;
        }
    }
    return NO;
}

static BOOL WallpaperWindowLooksLikeDesktopHost(NSDictionary* window, CGRect rect) {
    NSString* owner = window[(__bridge NSString*)kCGWindowOwnerName];
    if (![owner isKindOfClass:[NSString class]]) {
        return NO;
    }
    NSString* name = window[(__bridge NSString*)kCGWindowName];
    const BOOL hasName = [name isKindOfClass:[NSString class]] && name.length > 0;
    const BOOL looksScreenSized = WallpaperRectLooksScreenSized(rect);
    const BOOL isFinder = [owner isEqualToString:@"Finder"];
    const BOOL isDock = [owner isEqualToString:@"Dock"] || [owner isEqualToString:@"程序坞"];

    if (isDock) {
        if (!looksScreenSized) return NO;
        if (hasName && ![name isEqualToString:@"Dock"] && ![name isEqualToString:@"Desktop"]) {
            return NO;
        }
        return YES;
    }

    if (!isFinder) return NO;
    if (hasName && ![name isEqualToString:@"Desktop"]) return NO;
    NSNumber* layerValue = window[(__bridge NSString*)kCGWindowLayer];
    if ([layerValue isKindOfClass:[NSNumber class]]) {
        const NSInteger layer = layerValue.integerValue;
        const NSInteger desktop = CGWindowLevelForKey(kCGDesktopWindowLevelKey);
        const NSInteger icons = CGWindowLevelForKey(kCGDesktopIconWindowLevelKey);
        const NSInteger lo = std::min(desktop, icons) - 1;
        const NSInteger hi = std::max(desktop, icons) + 1;
        if (layer >= lo && layer <= hi) {
            return YES;
        }
    }
    return looksScreenSized;
}

static BOOL WallpaperDesktopClickDebugEnabled() {
    const char* s = ::getenv("SCENE_DESKTOP_CLICK_DEBUG");
    return s && s[0] == '1';
}

static NSPoint WallpaperScreenPointFromQuartzPoint(CGPoint point, NSWindow* window) {
    NSScreen* screen = window.screen ?: NSScreen.mainScreen;
    if (!screen) {
        return NSMakePoint(point.x, point.y);
    }
    const NSRect frame = screen.frame;
    return NSMakePoint(point.x, frame.origin.y + frame.size.height - point.y);
}

static BOOL WallpaperCGEventTypeIsMouseButton(CGEventType type) {
    return type == kCGEventLeftMouseDown ||
           type == kCGEventRightMouseDown ||
           type == kCGEventOtherMouseDown ||
           type == kCGEventLeftMouseUp ||
           type == kCGEventRightMouseUp ||
           type == kCGEventOtherMouseUp;
}

static BOOL WallpaperCGEventTypeIsMouseDown(CGEventType type) {
    return type == kCGEventLeftMouseDown ||
           type == kCGEventRightMouseDown ||
           type == kCGEventOtherMouseDown;
}

static CGEventType WallpaperCGEventTypeFromNSEventType(NSEventType type) {
    switch (type) {
        case NSEventTypeLeftMouseDown: return kCGEventLeftMouseDown;
        case NSEventTypeRightMouseDown: return kCGEventRightMouseDown;
        case NSEventTypeOtherMouseDown: return kCGEventOtherMouseDown;
        case NSEventTypeLeftMouseUp: return kCGEventLeftMouseUp;
        case NSEventTypeRightMouseUp: return kCGEventRightMouseUp;
        case NSEventTypeOtherMouseUp: return kCGEventOtherMouseUp;
        default: return kCGEventNull;
    }
}

@interface WallpaperClickDispatcher : NSObject
@property(nonatomic, unsafe_unretained) MetalView* view;
@property(nonatomic, unsafe_unretained) NSWindow* window;
@property(nonatomic, unsafe_unretained) SceneAppController* controller;
@property(nonatomic, assign) CFTimeInterval lastDispatchWallTime;
@property(nonatomic, assign) CGEventType lastDispatchType;
@property(nonatomic, assign) CGPoint lastDispatchPoint;
@property(nonatomic, assign) BOOL acceptedButtonDown;
- (void)handleEventType:(CGEventType)type
            quartzPoint:(CGPoint)quartzPoint
            screenPoint:(NSPoint)screenPoint
                 source:(NSString*)source;
@end

@implementation WallpaperClickDispatcher
- (BOOL)isDuplicateEventType:(CGEventType)type point:(CGPoint)point now:(CFTimeInterval)now {
    if (_lastDispatchWallTime <= 0.0 || type != _lastDispatchType) {
        return NO;
    }
    if (now - _lastDispatchWallTime > 0.05) {
        return NO;
    }
    return std::abs(point.x - _lastDispatchPoint.x) <= 1.0 &&
           std::abs(point.y - _lastDispatchPoint.y) <= 1.0;
}

- (void)handleEventType:(CGEventType)type
            quartzPoint:(CGPoint)quartzPoint
            screenPoint:(NSPoint)screenPoint
                 source:(NSString*)source {
    if (!WallpaperCGEventTypeIsMouseButton(type) || !_view || !_controller || !_window) {
        return;
    }
    const BOOL pressed = WallpaperCGEventTypeIsMouseDown(type);
    if (pressed) {
        if (!WallpaperClickIsOnDesktop(quartzPoint, _window.windowNumber)) {
            return;
        }
    }

    const CFTimeInterval now = CFAbsoluteTimeGetCurrent();
    if ([self isDuplicateEventType:type point:quartzPoint now:now]) {
        if (WallpaperDesktopClickDebugEnabled()) {
            std::cout << "[DesktopClick] duplicate source=" << (source.UTF8String ?: "")
                      << " type=" << (unsigned)type
                      << " point=(" << quartzPoint.x << "," << quartzPoint.y << ")" << std::endl;
        }
        return;
    }
    if (!pressed && !_acceptedButtonDown) {
        if (WallpaperDesktopClickDebugEnabled()) {
            std::cout << "[DesktopClick] ignore-up-without-desktop-down source="
                      << (source.UTF8String ?: "")
                      << " type=" << (unsigned)type
                      << " point=(" << quartzPoint.x << "," << quartzPoint.y << ")" << std::endl;
        }
        return;
    }
    _lastDispatchWallTime = now;
    _lastDispatchType = type;
    _lastDispatchPoint = quartzPoint;
    if (pressed) {
        _acceptedButtonDown = YES;
    }

    if (WallpaperDesktopClickDebugEnabled()) {
        std::cout << "[DesktopClick] dispatch source=" << (source.UTF8String ?: "")
                  << " type=" << (unsigned)type
                  << " pressed=" << (pressed ? 1 : 0)
                  << " screen=(" << screenPoint.x << "," << screenPoint.y << ")" << std::endl;
    }
    if (pressed) {
        [_view emitButtonFromScreenPoint:screenPoint pressed:YES];
        [_view emitClickFromScreenPoint:screenPoint];
    } else {
        _acceptedButtonDown = NO;
        if (![_view emitButtonFromScreenPoint:screenPoint pressed:NO]) {
            [_controller setWallpaperPointerDown:NO];
        }
    }
}
@end

static CGEventRef WallpaperClickEventTapCallback(CGEventTapProxy proxy,
                                                 CGEventType type,
                                                 CGEventRef event,
                                                 void* refcon) {
    (void)proxy;
    if (type == kCGEventTapDisabledByTimeout || type == kCGEventTapDisabledByUserInput) {
        if (WallpaperDesktopClickDebugEnabled()) {
            std::cout << "[DesktopClick] CGEventTap disabled type=" << (unsigned)type << std::endl;
        }
        return event;
    }
    if (!event || !WallpaperCGEventTypeIsMouseButton(type)) {
        return event;
    }
    WallpaperClickDispatcher* dispatcher = (__bridge WallpaperClickDispatcher*)refcon;
    const CGPoint quartzPoint = CGEventGetLocation(event);
    [dispatcher handleEventType:type
                    quartzPoint:quartzPoint
                    screenPoint:WallpaperScreenPointFromQuartzPoint(quartzPoint, dispatcher.window)
                         source:@"CGEventTap"];
    return event;
}

@interface AppDelegate : NSObject <NSApplicationDelegate, NSWindowDelegate>
@property(nonatomic, strong) NSWindow* mainWindow;
@property(nonatomic, strong) NSWindow* wallpaperWindow;
@property(nonatomic, strong) SceneAppController* controller;
@property(nonatomic, strong) AppRootViewProvider* viewProvider;
@property(nonatomic, strong) NSStatusItem* statusItem;
@property(nonatomic, strong) NSClickGestureRecognizer* statusItemLeftClickRecognizer;
@property(nonatomic, strong) id statusItemRightClickMonitor;
@property(nonatomic, strong) id wallpaperGlobalMouseMonitor;
@property(nonatomic, strong) id wallpaperLocalMouseMonitor;
@property(nonatomic, strong) id wallpaperGlobalClickMonitor;
@property(nonatomic, strong) WallpaperClickDispatcher* wallpaperClickDispatcher;
@property(nonatomic, assign) CFMachPortRef wallpaperClickEventTap;
@property(nonatomic, assign) CFRunLoopSourceRef wallpaperClickEventTapSource;
@property(nonatomic, strong) dispatch_source_t nowPlayingTimer;
@property(nonatomic, strong) id nowPlayingMusicObserver;
@property(nonatomic, strong) id nowPlayingSpotifyObserver;
@end

@implementation AppDelegate

static bool StatusItemDebugEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("SCENE_STATUS_ITEM_DEBUG");
        return value && value[0] && !(value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}

- (void)dealloc {
    if (_statusItemRightClickMonitor) {
        [NSEvent removeMonitor:_statusItemRightClickMonitor];
    }
    if (_wallpaperGlobalMouseMonitor) {
        [NSEvent removeMonitor:_wallpaperGlobalMouseMonitor];
    }
    if (_wallpaperLocalMouseMonitor) {
        [NSEvent removeMonitor:_wallpaperLocalMouseMonitor];
    }
    if (_wallpaperGlobalClickMonitor) {
        [NSEvent removeMonitor:_wallpaperGlobalClickMonitor];
    }
    if (_wallpaperClickEventTapSource) {
        CFRunLoopRemoveSource(CFRunLoopGetMain(), _wallpaperClickEventTapSource, kCFRunLoopCommonModes);
        CFRelease(_wallpaperClickEventTapSource);
    }
    if (_wallpaperClickEventTap) {
        CGEventTapEnable(_wallpaperClickEventTap, false);
        CFMachPortInvalidate(_wallpaperClickEventTap);
        CFRelease(_wallpaperClickEventTap);
    }
    [[NSNotificationCenter defaultCenter] removeObserver:self];
    if (_nowPlayingMusicObserver)
        [[NSDistributedNotificationCenter defaultCenter] removeObserver:_nowPlayingMusicObserver];
    if (_nowPlayingSpotifyObserver)
        [[NSDistributedNotificationCenter defaultCenter] removeObserver:_nowPlayingSpotifyObserver];
}

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    [self closeExtraWindows];
    [self setupMainMenu];
    [self setupStatusBarItem];
    [self startNowPlayingPoll];
    [[NSNotificationCenter defaultCenter] addObserver:self
                                             selector:@selector(windowBecameKey:)
                                                 name:NSWindowDidBecomeKeyNotification
                                               object:nil];
}

// Poll Apple Music / Spotify for now-playing state on a background queue (~every 2s) and feed
// the shared NowPlaying state the renderer reads. Opt out with SCENE_NOWPLAYING_POLL=0.
- (void)startNowPlayingPoll {
    if (_nowPlayingMusicObserver || _nowPlayingTimer) return;  // already started
    if (const char* off = ::getenv("SCENE_NOWPLAYING_POLL"); off && off[0] == '0') return;
    dispatch_queue_t q = NPPollQueue();  // shared serial queue (also used by the track-change retries)

    // Event-driven (the normal path): Apple Music and Spotify post a distributed notification on
    // every playback change (play/pause/track). Refresh ONLY then, so in steady state (a song just
    // playing) we spawn ZERO osascript subprocesses — fixes the ~2s "loom" CPU sawtooth.
    // Coalesce bursts (a track change can fire several notifications) onto the serial queue.
    NSDistributedNotificationCenter* dnc = [NSDistributedNotificationCenter defaultCenter];
    void (^onChange)(NSNotification*) = ^(NSNotification*){ dispatch_async(q, ^{ NPPollOnce(); }); };
    _nowPlayingMusicObserver = [dnc addObserverForName:@"com.apple.Music.playerInfo"
                                                object:nil queue:nil usingBlock:onChange];
    _nowPlayingSpotifyObserver = [dnc addObserverForName:@"com.spotify.client.PlaybackStateChanged"
                                                  object:nil queue:nil usingBlock:onChange];

    // Initial state, once: notifications fire only on CHANGE, so a song already playing at our
    // launch wouldn't be seen. One fetch on startup covers that.
    dispatch_async(q, ^{ NPPollOnce(); });

    // Periodic fallback poll: DEFAULT OFF (standby). Event-driven is authoritative; this is dead
    // unless re-enabled with SCENE_NOWPLAYING_POLL_SEC=<seconds> (e.g. if a player turns out not to
    // post change notifications). Kept as backup code so it can be turned back on without a rebuild.
    if (const char* s = ::getenv("SCENE_NOWPLAYING_POLL_SEC"); s && s[0]) {
        const double v = ::atof(s);
        if (v >= 1.0) {
            _nowPlayingTimer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, q);
            dispatch_source_set_timer(_nowPlayingTimer,
                                      dispatch_time(DISPATCH_TIME_NOW, (int64_t)(v * NSEC_PER_SEC)),
                                      (uint64_t)(v * NSEC_PER_SEC), (uint64_t)(2.0 * NSEC_PER_SEC));
            dispatch_source_set_event_handler(_nowPlayingTimer, ^{ NPPollOnce(); });
            dispatch_resume(_nowPlayingTimer);
        }
    }
}

// Build a menu holding the five wallpaper actions.  Used for BOTH the
// status-bar item (right side, works even after the window/Dock are gone)
// and the application main menu (left side, always visible while a window is
// open).  A fresh instance is returned each call because an NSMenu can only
// live in one place at a time.
- (NSMenu*)buildActionsMenu {
    NSMenu* menu = [[NSMenu alloc] init];
    menu.autoenablesItems = YES;  // routes enable/disable through validateMenuItem:

    NSMenuItem* showItem = [[NSMenuItem alloc] initWithTitle:@"显示主界面"
                                                      action:@selector(showMainWindow:)
                                               keyEquivalent:@""];
    showItem.target = self;
    [menu addItem:showItem];

    NSMenuItem* prefItem = [[NSMenuItem alloc] initWithTitle:@"偏好设置…"
                                                      action:@selector(showPreferences:)
                                               keyEquivalent:@","];
    prefItem.target = self;
    [menu addItem:prefItem];

    [menu addItem:[NSMenuItem separatorItem]];

    NSMenuItem* pauseItem = [[NSMenuItem alloc] initWithTitle:@"暂停壁纸"
                                                       action:@selector(pauseWallpaper:)
                                                keyEquivalent:@""];
    pauseItem.target = self;
    [menu addItem:pauseItem];

    NSMenuItem* resumeItem = [[NSMenuItem alloc] initWithTitle:@"恢复壁纸"
                                                        action:@selector(resumeWallpaper:)
                                                 keyEquivalent:@""];
    resumeItem.target = self;
    [menu addItem:resumeItem];

    [menu addItem:[NSMenuItem separatorItem]];

    NSMenuItem* quitItem = [[NSMenuItem alloc] initWithTitle:@"退出程序"
                                                      action:@selector(quitApp:)
                                               keyEquivalent:@"q"];
    quitItem.target = self;
    [menu addItem:quitItem];

    return menu;
}

// Status-bar (system menu bar, right side) control.  Lets the app live as a
// background wallpaper host without keeping a Dock tile resident: it stays
// reachable even after the main window is closed and the app drops to
// accessory mode (where the application menu below disappears).
- (void)setupStatusBarItem {
    // Keep one stable NSStatusItem for the entire application lifetime.
    // Removing/recreating it around Regular <-> Accessory transitions makes
    // the icon visibly blink and can leave AppKit's replacement button with
    // stale menu-tracking state.
    NSStatusItem* item = self.statusItem;
    if (!item) {
        item = [[NSStatusBar systemStatusBar] statusItemWithLength:NSSquareStatusItemLength];
        self.statusItem = item;
    }
    NSImage* icon = nil;
    if (@available(macOS 11.0, *)) {
        icon = [NSImage imageWithSystemSymbolName:@"photo.on.rectangle.angled"
                        accessibilityDescription:@"Wallpaper Engine"];
    }
    if (icon) {
        [icon setTemplate:YES];  // 'template' is a C++ keyword — use the setter
        item.button.image = icon;
    } else {
        item.button.title = @"WE";
    }
    item.button.toolTip = @"Wallpaper Engine（单击显示主界面，右键打开菜单）";
    if (!self.statusItemLeftClickRecognizer) {
        self.statusItemLeftClickRecognizer =
            [[NSClickGestureRecognizer alloc] initWithTarget:self
                                                      action:@selector(handleStatusItemLeftClick:)];
        self.statusItemLeftClickRecognizer.buttonMask = 0x1;
        self.statusItemLeftClickRecognizer.numberOfClicksRequired = 1;
        [item.button addGestureRecognizer:self.statusItemLeftClickRecognizer];
    }
    if (!self.statusItemRightClickMonitor) {
        __unsafe_unretained AppDelegate* delegate = self;
        self.statusItemRightClickMonitor =
            [NSEvent addLocalMonitorForEventsMatchingMask:NSEventMaskRightMouseDown
                                                  handler:^NSEvent* (NSEvent* event) {
                NSWindow* statusWindow = delegate.statusItem.button.window;
                if (!statusWindow ||
                    !NSPointInRect(NSEvent.mouseLocation,
                                   NSInsetRect(statusWindow.frame, -2.0, -2.0))) {
                    return event;
                }
                dispatch_async(dispatch_get_main_queue(), ^{
                    [delegate handleStatusItemRightClick:nil];
                });
                return nil;
            }];
    }
    // Keep NSStatusItem out of native menu-owned mode. The left-click gesture
    // and right-click event monitor give the two buttons explicit,
    // non-overlapping roles.
    item.menu = nil;
    item.visible = YES;
    item.button.enabled = YES;
    item.button.accessibilityLabel = @"Wallpaper Engine";
    if (StatusItemDebugEnabled()) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(1.0 * NSEC_PER_SEC)),
                       dispatch_get_main_queue(), ^{
            NSWindow* window = item.button.window;
            std::cout << "[StatusItem] setup item=" << (__bridge void*)item
                      << " button=" << (__bridge void*)item.button
                      << " window=" << (__bridge void*)window
                      << " frame=" << NSStringFromRect(window.frame).UTF8String
                      << " enabled=" << item.button.enabled
                      << " visible=" << item.visible << std::endl;
        });
    }
}

- (void)showStatusItemMenu {
    NSStatusBarButton* button = self.statusItem.button;
    if (!button) return;
    NSMenu* menu = [self buildActionsMenu];
    const NSPoint anchor = NSMakePoint(NSMinX(button.bounds), NSMinY(button.bounds));
    const BOOL selected = [menu popUpMenuPositioningItem:nil atLocation:anchor inView:button];
    if (StatusItemDebugEnabled()) {
        std::cout << "[StatusItem] menu tracking selected=" << selected << std::endl;
    }
}

- (void)handleStatusItemLeftClick:(NSClickGestureRecognizer*)recognizer {
    if (StatusItemDebugEnabled()) {
        std::cout << "[StatusItem] left click" << std::endl;
    }
    [self revealMainWindow];
}

- (void)handleStatusItemRightClick:(NSClickGestureRecognizer*)recognizer {
    if (StatusItemDebugEnabled()) {
        std::cout << "[StatusItem] right click" << std::endl;
    }
    [self showStatusItemMenu];
}

// Application main menu (top-left).  Always visible and clickable while a
// window is open, so the controls are reachable even if the status-bar icon
// is hidden behind the notch / menu-bar overflow.  A dedicated "壁纸" menu
// surfaces the five actions; the leading app menu keeps a standard Quit.
- (void)setupMainMenu {
    NSMenu* mainMenu = [[NSMenu alloc] init];

    // Leading application menu (macOS shows the app name as its title).
    NSMenuItem* appMenuItem = [[NSMenuItem alloc] init];
    [mainMenu addItem:appMenuItem];
    NSMenu* appMenu = [[NSMenu alloc] init];
    NSMenuItem* appQuit = [[NSMenuItem alloc] initWithTitle:@"退出 Wallpaper Engine"
                                                     action:@selector(quitApp:)
                                              keyEquivalent:@"q"];
    appQuit.target = self;
    [appMenu addItem:appQuit];
    appMenuItem.submenu = appMenu;

    // Dedicated, clearly-labelled wallpaper controls menu.
    NSMenuItem* wallpaperMenuItem = [[NSMenuItem alloc] init];
    [mainMenu addItem:wallpaperMenuItem];
    NSMenu* wallpaperMenu = [self buildActionsMenu];
    wallpaperMenu.title = @"壁纸";
    wallpaperMenuItem.submenu = wallpaperMenu;

    NSApp.mainMenu = mainMenu;
}

// Switch the app's Dock/menu presence without replacing the status item. The
// system status bar is independent of the application's Regular/Accessory
// policy, so preserving item identity avoids both an icon blink and stale
// tracking state. Re-assert the button wiring on the next main-loop turn after
// AppKit has completed the policy transition.
- (void)setAppActivationPolicy:(NSApplicationActivationPolicy)policy {
    if (NSApp.activationPolicy == policy) {
        return;
    }
    [NSApp setActivationPolicy:policy];
    __unsafe_unretained AppDelegate* delegate = self;
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!delegate) return;
        NSStatusItem* item = delegate.statusItem;
        NSStatusBarButton* button = item.button;
        item.menu = nil;
        item.visible = YES;
        button.enabled = YES;
        if (StatusItemDebugEnabled()) {
            std::cout << "[StatusItem] activation policy=" << (NSInteger)policy
                      << " item=" << (__bridge void*)item
                      << " button=" << (__bridge void*)button << std::endl;
        }
    });
}

// Bring the Dock tile + main window back and show the window.
- (void)revealMainWindow {
    [self setAppActivationPolicy:NSApplicationActivationPolicyRegular];
    [NSApp activateIgnoringOtherApps:YES];
    if (self.mainWindow) {
        [self.mainWindow makeKeyAndOrderFront:nil];
    }
}

- (void)showMainWindow:(id)sender {
    [self revealMainWindow];
}

- (void)showPreferences:(id)sender {
    [self revealMainWindow];
    [self.viewProvider presentPreferences];
}

- (void)pauseWallpaper:(id)sender {
    [self.controller setWallpaperPlaybackPaused:YES];
}

- (void)resumeWallpaper:(id)sender {
    [self.controller setWallpaperPlaybackPaused:NO];
}

- (void)quitApp:(id)sender {
    [self.controller shutdownRendering];
    [NSApp terminate:nil];
}

// Grey out whichever of pause/resume doesn't apply to the current state.
- (BOOL)validateMenuItem:(NSMenuItem*)menuItem {
    const BOOL paused = (self.controller != nil) && [self.controller isWallpaperPlaybackPaused];
    if (menuItem.action == @selector(pauseWallpaper:)) {
        return !paused;
    }
    if (menuItem.action == @selector(resumeWallpaper:)) {
        return paused;
    }
    return YES;
}

- (void)applicationWillResignActive:(NSNotification*)notification {
    if (self.controller && self.wallpaperWindow == nil) {
        [self.controller setPaused:YES];
    }
}

- (void)applicationDidBecomeActive:(NSNotification*)notification {
    if (self.controller) {
        [self.controller setPaused:NO];
    }
}

- (void)windowBecameKey:(NSNotification*)notification {
    [self closeExtraWindows];
}

- (void)windowWillStartLiveResize:(NSNotification*)notification {
    if (notification.object == self.mainWindow && self.controller) {
        [self.controller setPaused:YES];
    }
}

- (void)windowDidEndLiveResize:(NSNotification*)notification {
    if (notification.object == self.mainWindow && self.controller) {
        [self.controller setPaused:NO];
    }
}

- (void)windowWillClose:(NSNotification*)notification {
    // The menu-bar status item now hosts the app, so closing the main
    // window shouldn't keep a Dock tile (or the app menu) around.  Drop to
    // accessory activation — the wallpaper keeps rendering, and the status
    // item can bring the window back via "显示主界面".  The window is kept
    // alive (releasedWhenClosed = NO) so it can be re-shown.  Deferred to the
    // next runloop tick to avoid mutating app state mid-teardown.
    if (notification.object == self.mainWindow) {
        dispatch_async(dispatch_get_main_queue(), ^{
            // Drop the Dock tile + app menu while retaining the same status
            // item, so the icon neither blinks nor loses its click target.
            [self setAppActivationPolicy:NSApplicationActivationPolicyAccessory];
        });
    }
}

- (void)closeExtraWindows {
    // NSStatusItem owns an internal AppKit window. It appears in NSApp.windows
    // on current macOS releases, so treating every non-content window as an
    // expendable app window closes the status button's event surface while
    // leaving its icon visible. Preserve that internal window explicitly.
    NSWindow* statusItemWindow = self.statusItem.button.window;
    for (NSWindow* other in NSApp.windows) {
        const bool isSheet = (other.sheetParent != nil) || (self.mainWindow.attachedSheet == other);
        const bool isPreviewWindow = [other.identifier isEqualToString:@"PreviewWindow"];
        const bool isWallpaperWindow = [other.identifier isEqualToString:@"WallpaperWindow"];
        const bool isStatusItemWindow = other == statusItemWindow;
        if (other != self.mainWindow && !isWallpaperWindow && !isStatusItemWindow &&
            ![other isKindOfClass:[NSPanel class]] && !isSheet && !isPreviewWindow) {
            [other close];
        }
    }
}
@end

int main(int argc, const char** argv) {
    @autoreleasepool {
        // Ensure logs are visible for CLI-based validation.
        sLog.addOutput(&std::cout);
        sLog.addError(&std::cerr);

        // Default the JS runtime ON for the desktop app so script wallpapers' own JS drives the
        // media widgets, clock/cover transitions, cursor handlers, etc. The corpus is verified
        // safe statically + under displacement/audio/time-switch (js_conformance.py +
        // js_dynamic_sweep.py). Set SCENE_JS_RUNTIME=0 to opt out if a wallpaper misbehaves.
        // (Must be set before the scene loads — the loader reads it at parse time.)
        if (!::getenv("SCENE_JS_RUNTIME")) ::setenv("SCENE_JS_RUNTIME", "1", 1);

        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        AppDelegate* delegate = [[AppDelegate alloc] init];
        [NSApp setDelegate:delegate];

        SceneAppController* controller = [[SceneAppController alloc] init];
        delegate.controller = controller;

        NSScreen* desktopScreen = NSScreen.mainScreen ?: NSScreen.screens.firstObject;
        if (desktopScreen) {
            NSRect desktopFrame = desktopScreen.frame;
            NSWindow* wallpaperWindow = [[NSWindow alloc] initWithContentRect:desktopFrame
                                                                    styleMask:NSWindowStyleMaskBorderless
                                                                      backing:NSBackingStoreBuffered
                                                                        defer:NO
                                                                       screen:desktopScreen];
            wallpaperWindow.identifier = @"WallpaperWindow";
            wallpaperWindow.title = @"Wallpaper";
            wallpaperWindow.releasedWhenClosed = NO;
            wallpaperWindow.opaque = YES;
            wallpaperWindow.backgroundColor = NSColor.blackColor;
            wallpaperWindow.hasShadow = NO;
            wallpaperWindow.hidesOnDeactivate = NO;
            wallpaperWindow.ignoresMouseEvents = YES;
            wallpaperWindow.level = CGWindowLevelForKey(kCGDesktopWindowLevelKey) + 1;
            wallpaperWindow.collectionBehavior =
                NSWindowCollectionBehaviorCanJoinAllSpaces |
                NSWindowCollectionBehaviorStationary |
                NSWindowCollectionBehaviorIgnoresCycle;

            MetalView* wallpaperView = [[MetalView alloc] initWithFrame:NSMakeRect(0.0, 0.0, desktopFrame.size.width, desktopFrame.size.height)];
            wallpaperView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
            [wallpaperWindow setContentView:wallpaperView];
            [controller bindMetalLayer:wallpaperView.metalLayer inHostView:wallpaperView];
            __unsafe_unretained SceneAppController* weakController = controller;
            wallpaperView.drawableSizeChangedHandler = ^(CGSize size) {
                [weakController drawableSizeChangedWithWidth:(NSInteger)size.width height:(NSInteger)size.height];
            };
            wallpaperView.mouseNormalizedHandler = ^(CGPoint pt) {
                [weakController setWallpaperMouseNormalizedX:pt.x y:pt.y];
            };
            wallpaperView.mouseClickHandler = ^(CGPoint pt) {
                [weakController setWallpaperClickNormalizedX:pt.x y:pt.y];
            };
            wallpaperView.mouseButtonHandler = ^(CGPoint pt, BOOL pressed) {
                [weakController setWallpaperPointerDown:pressed normalizedX:pt.x y:pt.y];
            };
            WallpaperClickDispatcher* clickDispatcher = [[WallpaperClickDispatcher alloc] init];
            clickDispatcher.view = wallpaperView;
            clickDispatcher.window = wallpaperWindow;
            clickDispatcher.controller = controller;
            delegate.wallpaperClickDispatcher = clickDispatcher;

            [wallpaperWindow orderFront:nil];
            __unsafe_unretained MetalView* weakWallpaperView = wallpaperView;
            void (^updateWallpaperMouse)(void) = ^{
                [weakWallpaperView updateMouseFromScreenPoint:[NSEvent mouseLocation]];
            };
            const NSEventMask wallpaperMouseMask =
                NSEventMaskMouseMoved |
                NSEventMaskLeftMouseDragged |
                NSEventMaskRightMouseDragged |
                NSEventMaskOtherMouseDragged;
            delegate.wallpaperGlobalMouseMonitor = [NSEvent addGlobalMonitorForEventsMatchingMask:wallpaperMouseMask
                                                                                          handler:^(NSEvent* event) {
                (void)event;
                updateWallpaperMouse();
            }];
            delegate.wallpaperLocalMouseMonitor = [NSEvent addLocalMonitorForEventsMatchingMask:wallpaperMouseMask
                                                                                        handler:^NSEvent* (NSEvent* event) {
                updateWallpaperMouse();
                return event;
            }];
            const CGEventMask wallpaperClickTapMask =
                CGEventMaskBit(kCGEventLeftMouseDown) |
                CGEventMaskBit(kCGEventRightMouseDown) |
                CGEventMaskBit(kCGEventOtherMouseDown) |
                CGEventMaskBit(kCGEventLeftMouseUp) |
                CGEventMaskBit(kCGEventRightMouseUp) |
                CGEventMaskBit(kCGEventOtherMouseUp);
            delegate.wallpaperClickEventTap = CGEventTapCreate(kCGSessionEventTap,
                                                               kCGHeadInsertEventTap,
                                                               kCGEventTapOptionListenOnly,
                                                               wallpaperClickTapMask,
                                                               WallpaperClickEventTapCallback,
                                                               (__bridge void*)clickDispatcher);
            if (delegate.wallpaperClickEventTap) {
                delegate.wallpaperClickEventTapSource =
                    CFMachPortCreateRunLoopSource(kCFAllocatorDefault, delegate.wallpaperClickEventTap, 0);
                if (delegate.wallpaperClickEventTapSource) {
                    CFRunLoopAddSource(CFRunLoopGetMain(),
                                       delegate.wallpaperClickEventTapSource,
                                       kCFRunLoopCommonModes);
                    CGEventTapEnable(delegate.wallpaperClickEventTap, true);
                    if (WallpaperDesktopClickDebugEnabled()) {
                        std::cout << "[DesktopClick] CGEventTap installed" << std::endl;
                    }
                } else if (WallpaperDesktopClickDebugEnabled()) {
                    std::cout << "[DesktopClick] CGEventTap source creation failed" << std::endl;
                }
            } else if (WallpaperDesktopClickDebugEnabled()) {
                std::cout << "[DesktopClick] CGEventTap create failed; check Accessibility/Input Monitoring permission" << std::endl;
            }
            // Desktop clicks never reach the wallpaper window because it ignores mouse events.
            // Observe them passively via a global mouse monitor and dispatch cursorClick only when
            // the topmost window at the point is the wallpaper/Finder desktop, not an app window.
            // Passive = cannot consume; Finder can still react to the desktop click (accepted).
            delegate.wallpaperGlobalClickMonitor = [NSEvent addGlobalMonitorForEventsMatchingMask:
                (NSEventMaskLeftMouseDown | NSEventMaskRightMouseDown | NSEventMaskOtherMouseDown |
                 NSEventMaskLeftMouseUp | NSEventMaskRightMouseUp | NSEventMaskOtherMouseUp)
                                                                                          handler:^(NSEvent* event) {
                const CGEventType cgType = WallpaperCGEventTypeFromNSEventType(event.type);
                CGEventRef cg = event.CGEvent;
                if (!cg || !WallpaperCGEventTypeIsMouseButton(cgType)) return;
                const CGPoint quartzPoint = CGEventGetLocation(cg);
                [clickDispatcher handleEventType:cgType
                                     quartzPoint:quartzPoint
                                     screenPoint:WallpaperScreenPointFromQuartzPoint(quartzPoint, clickDispatcher.window)
                                          source:@"NSEventGlobal"];
            }];
            updateWallpaperMouse();
            delegate.wallpaperWindow = wallpaperWindow;
        }

        NSRect frame = NSMakeRect(0, 0, 1200, 720);
        NSWindowStyleMask style = (NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskResizable);
        NSWindow* window = [[NSWindow alloc] initWithContentRect:frame
                                                       styleMask:style
                                                         backing:NSBackingStoreBuffered
                                                           defer:NO];
        [window setTitle:@"Wallpaper Engine (macOS)"];
        window.delegate = delegate;
        // Keep the window object alive after the user closes it so the
        // status-bar "显示主界面" item can re-show the same window.
        window.releasedWhenClosed = NO;

        AppRootViewProvider* provider = [[AppRootViewProvider alloc] initWithController:controller];
        NSView* rootView = [provider makeView];
        rootView.frame = ((NSView*)window.contentView).bounds;
        rootView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

        [window setContentView:rootView];
        // Publish the main window before it can become key. The key-window
        // notification is synchronous and calls closeExtraWindows; assigning
        // this afterwards lets that cleanup mistake the real main window for
        // a disposable auxiliary window on cold launch.
        delegate.mainWindow = window;
        delegate.viewProvider = provider;
        [window makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
        [delegate closeExtraWindows];

        if (const char* s = ::getenv("SCENE_GUI_PROFILE_WARMUP_SECONDS"); s && s[0]) {
            const double seconds = std::max(0.0, std::atof(s));
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(seconds * NSEC_PER_SEC)),
                           dispatch_get_main_queue(), ^{
                Metal::resetSignpostCpu();
                sLog.out("[GUI-Profile] reset signpost CPU after warmup seconds=", seconds);
            });
        }

        if (const char* s = ::getenv("SCENE_GUI_PROFILE_SECONDS"); s && s[0]) {
            const double seconds = std::max(0.1, std::atof(s));
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(seconds * NSEC_PER_SEC)),
                           dispatch_get_main_queue(), ^{
                [controller shutdownRendering];
                [NSApp terminate:nil];
            });
        }

        // run
        [NSApp run];
    }

    return 0;
}
