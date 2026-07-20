# SceneMacOS

[简体中文](README.md) | **English**

An open-source Wallpaper Engine-compatible player for macOS with Scene, Video,
and Web wallpaper support. It provides a native desktop wallpaper window,
scripting, audio response, and experimental MetalFX rendering features.

The project is written in C++20, Objective-C++, and Swift. Its interface uses
SwiftUI, the renderer uses Metal, scripts run through JavaScriptCore, audio
analysis uses Accelerate/vDSP, AVFoundation provides video playback and video
textures, and an isolated WebKit runtime hosts Web wallpapers.

> [!IMPORTANT]
> SceneMacOS is not an official Wallpaper Engine product. It is not affiliated
> with, endorsed by, or sponsored by Wallpaper Engine or its developers. This
> is an independent open-source project intended for format compatibility and
> interoperability on macOS.

## About

According to Wallpaper Engine's
[official documentation](https://help.wallpaperengine.io/en/functionality/linuxmacos.html),
the official clients currently focus on Windows and Android, with no native
macOS version. SceneMacOS attempts to load a user's existing Wallpaper Engine
projects and shared assets on Apple Silicon Macs, then parse, render, and
display them on the desktop through a native Metal pipeline.

This is not a wrapper around the Windows application. It does not bundle the
Wallpaper Engine application, Workshop wallpapers, or official resources. The
application only reads content supplied locally by the user.

Compatibility is still evolving. Different wallpapers combine different
materials, effects, scripts, particles, and Puppet data, so successfully
loading a project does not guarantee pixel-identical output compared with the
Windows client. Reproducible reports are welcome; please include the wallpaper
ID, screenshots, logs, and system information in an Issue or PR.

## System Compatibility

| Item | Current requirement |
| --- | --- |
| CPU | Apple Silicon; current releases are built for `arm64` |
| Intel Mac | Not supported and not build- or runtime-tested |
| Recommended OS | macOS 26 |
| Currently validated with | macOS 26.5, Xcode 26.4, Apple Silicon |
| Graphics API | Metal |

> [!WARNING]
> The current version only uses the primary display as its desktop wallpaper
> output. Independent multi-display wallpapers, mirroring policies, and
> per-display projects have not been implemented. Do not describe this version
> as a multi-monitor wallpaper player.

## Feature Status

| Feature | Status | Notes |
| --- | :---: | --- |
| Scene wallpapers | ✅ | Supports `project.json`, `scene.pkg`, `gifscene.pkg`, and unpacked project directories |
| Video wallpapers | ✅ | Top-level projects with `type: video` use native AVFoundation playback |
| Web wallpapers | ⚠️ | Loads local HTML and ES modules with WebKit; supports user properties, directory files, OGG Vorbis audio, stereo spectrum data, media state/information callbacks, basic mouse events, and adjustable Retina rendering; Windows RGB/iCUE plug-ins do not apply on macOS |
| Wallpaper library | ✅ | Import, search, type filtering, preview, last selection, and applied-state persistence |
| Desktop wallpaper window | ✅ | Displays behind Finder icons on the primary display and can restore the main window from the menu bar |
| Images and materials | ✅ | Textures, material combinations, blending, masks, and common texture animations |
| Multi-pass effects | ✅ | Render targets, ping-pong, compose layers, post-processing, and bloom |
| GLSL shaders | ✅ | Converted to SPIR-V at runtime, then translated to MSL and compiled into Metal pipelines |
| Particle system | ✅ | Emission, simulation, sprites, trails, and selected script-driven parameters |
| Puppet | ✅ | Models, bones, skinning, animation layers, attachments, and basic physics |
| Text layers | ✅ | Native text rasterization, dynamic content, and effect chains |
| SceneScript | ⚠️ | The JavaScriptCore runtime covers commonly used objects, properties, events, and animation APIs, but is not a complete official API implementation |
| User properties | ✅ | Boolean, slider, color, option, text, file, and scene-texture properties with persistent overrides |
| Mouse interaction | ⚠️ | Pointer movement, mouse-down, and desktop clicks; complete click handling may require Input Monitoring permission |
| Audio response | ✅ | System audio capture and vDSP spectrum analysis for audio-reactive wallpapers |
| Now Playing information | ⚠️ | Can expose Apple Music or Spotify title, progress, and artwork; availability depends on system authorization and client state |
| In-scene video textures | ✅ | Embedded video in `.tex` files and live video-texture updates |
| Independent multi-display output | ❌ | The current version creates a wallpaper window only for the primary display |

## Rendering and Performance

SceneMacOS does not simply render every element into one full-resolution
texture. Depending on the layer structure, effect dependencies, and current
settings, the renderer can choose direct drawing, intermediate render targets,
composition, caching, or reduced-resolution paths.

Regular settings include:

- stretch, fit, and crop display modes;
- off, 2×, 4×, or 8× MSAA;
- power-saving, balanced, and native Retina scales for Web wallpapers;
- maximum frame rate and adaptive idle frame-rate reduction;
- static-layer caching;
- high, medium, low, or automatic internal effect resolution;
- on-demand layer ping-pong render targets;
- first-write initialization optimization for fully covered render passes.

Experimental settings include:

| Option | Status | Notes |
| --- | :---: | --- |
| MetalFX Auto (default) | 🧪 | Runs an A-B-A startup sample and chooses only between native rendering and Spatial 0.75×; it stays native when the gain is too small, samples are unstable, or CPU encoding regresses |
| MetalFX Spatial | 🧪 | Renders at a manually selected internal scale and upscales to display resolution; the benefit varies greatly between wallpapers and can be negative |
| MetalFX Temporal | 🧪 | Uses frame history and motion information; transparent layers, particles, and unsupported shaders may produce ghosting |
| Shader motion vectors | 🧪 | Generates motion vectors for supported shader paths; unsupported paths reset temporal history |
| Frame interpolation | 🧪 | Generates intermediate frames between real rendered frames; scenes containing video components disable it automatically |
| Dynamic resolution | 🧪 | Adjusts the internal scale according to real-time load and takes control of the manual MetalFX scale while enabled |
| Fine-mask effect downsampling | 🧪 | Downsamples only effects that pass structural checks, then reconstructs mask edges at full resolution |
| Godrays sample merging | 🧪 | Reduces adjacent texture samples and may introduce slight differences in light rays |
| Final-effect ROI | 🧪 | Processes only the actually covered region; mouse-, audio-, and diffusion-driven effects still require per-wallpaper evaluation |

These switches use conservative defaults. MetalFX does not guarantee lower
power consumption for every wallpaper. If a scene is limited mainly by
particles, shader-pass count, bandwidth, or fixed overhead, upscaling can add
GPU work instead of reducing it. Change one option at a time and observe image
quality, GPU time, frame rate, and power consumption together.

## Installation

### 1. Download the Application

Download the latest Apple Silicon archive from
[GitHub Releases](../../releases/latest), extract it, and move
`scene_macos.app` into the Applications folder.

Community builds are ad-hoc signed. They do not have a Developer ID signature
and are not notarized by Apple. macOS may block the first launch after the app
is downloaded from the internet:

1. Try to open `scene_macos.app` once.
2. Open **System Settings → Privacy & Security**.
3. Find SceneMacOS in the Security section.
4. Click **Open Anyway**, then confirm with your login password.

Disabling Gatekeeper is neither recommended nor required. You do not need to
change the system-wide security policy.

### 2. Prepare Legally Obtained Runtime Resources

To render real Scene projects, you must supply:

- Wallpaper Engine's shared `assets` directory, which contains common shaders,
  effects, and materials;
- the target wallpaper's `project.json`, `scene.pkg`, textures, models, videos,
  and other resources.

You should legally own Wallpaper Engine and have the right to use the relevant
Workshop content or local project. Obtain these files through your own Steam or
Wallpaper Engine installation, backups, or another method that complies with
the applicable terms. SceneMacOS does not log in to Steam, subscribe to
Workshop items, download content, or verify ownership.

The application does not copy these resources into itself or upload wallpaper
content.

### 3. Select the Shared `assets` Directory

After opening SceneMacOS, go to:

```text
Settings → Resource Directory → assets Directory → Choose…
```

Select the `assets` folder itself, not a particular wallpaper directory. If no
directory is selected manually, the application searches the launch directory
and its parents for a folder named `assets`.

### 4. Import and Apply a Wallpaper

1. Click **Import** in the main window.
2. Select the wallpaper's `project.json`.
3. Open the details page and inspect the preview.
4. Adjust project-defined user properties if needed.
5. Click **Set as Wallpaper**.

The import list, current selection, last applied project, user properties, and
rendering settings are stored locally. The original `project.json` is not
modified.

## Common Settings

### Display Mode

| Mode | Behavior |
| --- | --- |
| Stretch | Matches the output width and height directly; fills the display but may change the original aspect ratio |
| Fit | Preserves the aspect ratio and shows the complete image; may add borders when the aspect ratios differ |
| Crop | Preserves the aspect ratio and fills the display; content outside the display is cropped |

For 16:10, ultrawide, or other displays whose aspect ratio differs from the
wallpaper design, try **Fit** or **Crop** before changing the MetalFX internal
scale.

### Audio Response

Audio-reactive wallpapers need access to system output audio. When such a
wallpaper is enabled for the first time, macOS may request **Screen & System
Audio Recording** permission. Restart the application if the permission does
not take effect immediately.

System audio capture depends on newer macOS APIs. An older system being able to
launch the application does not guarantee that audio response will work.

### Desktop Mouse Interaction

The wallpaper window does not take normal Finder desktop clicks away from the
user. A passive event monitor forwards pointer movement, mouse-down events, and
click positions to SceneScript. If a click-driven wallpaper does not respond,
check the application's **Input Monitoring** permission. Wallpapers that do not
need interaction can be used without granting it.

### Media Components

Some wallpapers display Apple Music or Spotify playback state, title, progress,
and artwork. macOS may request Automation permission. When artwork is missing
for an Apple Music streaming track, SceneMacOS can use Apple's public catalog
endpoint as a fallback. To disable that network fallback completely, set this
environment variable before launching the application:

```sh
export SCENE_NOWPLAYING_CATALOG_ARTWORK=0
```

## Known Limitations

- Intel Macs are not supported.
- Only the primary display currently receives a wallpaper window.
- The Web/HTML compatibility layer covers properties, `ondemand` / `fetchall`
  directories, 128-value stereo audio, and media callbacks. Windows-only
  RGB/iCUE plug-ins and Ogg/Theora video are outside the current compatibility
  scope.
- SceneScript is a compatibility implementation and does not cover every
  official interface or edge case.
- Some specialized shaders, complex Puppet setups, particles, projections,
  reflections, or media scenes may render differently.
- MetalFX Temporal, frame interpolation, dynamic resolution, and lossy effect
  optimizations remain experimental.
- Ad-hoc-signed, non-notarized community builds require manual approval in
  System Settings.
- The application does not provide Steam login, Workshop browsing,
  subscriptions, or automatic downloads.
- `assets`, Workshop content, golden images, and test corpora are not included
  in the repository or release packages.

## Building from Source

Requirements:

- an Apple Silicon Mac;
- full Xcode 26 or a compatible newer release;
- CMake 3.25 or newer;
- Ninja;
- Git.

The required third-party C/C++ source is pinned under `third_party/`. You do not
need to install glslang, SPIRV-Cross, LZ4, GLM, nlohmann/json, or stb separately.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target scene_macos -j 8
```

The resulting application is written to:

```text
build/output/scene_macos.app
```

Open the local build with:

```sh
open build/output/scene_macos.app
```

## Contributing

Compatibility fixes, performance improvements, tests, and documentation are
welcome. To make a report reproducible, please include:

- the macOS version and Mac model;
- the SceneMacOS version or commit hash;
- the wallpaper Workshop ID, or a minimal reproduction that contains no
  copyrighted content;
- the actual result, expected result, and complete logs;
- whether MetalFX, frame interpolation, dynamic resolution, or lossy effect
  optimizations were enabled.

Do not commit official Wallpaper Engine resources, paid or copyrighted Workshop
content, Steam credentials, reverse-engineering databases, or large binary
files to this repository.

## Source and License Boundary

Project-authored source is licensed under the
[Apache License 2.0](LICENSE). Copyright and attribution information is in
[NOTICE](NOTICE). External libraries under `third_party/` retain their original
licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the complete
inventory.

This minimal source distribution contains only the project source,
compatibility layer, third-party libraries, and license material required to
build `scene_macos.app`. It excludes old Git history, development tools, tests,
corpora, golden images, Workshop content, development documentation, audit
evidence, and build artifacts.

The Apache-2.0 license applies only to project-authored code. It does not alter
the rights governing third-party libraries, Wallpaper Engine, or user-supplied
wallpaper content.

## Disclaimer

1. SceneMacOS provides compatible local loading and rendering. It does not host,
   sell, or distribute Wallpaper Engine, Workshop wallpapers, or other
   third-party content.
2. Users are responsible for ensuring they have lawful access and appropriate
   licenses for all loaded software resources, wallpapers, models, audio,
   video, textures, fonts, and shaders, and for complying with the terms of
   Steam, Wallpaper Engine, Workshop authors, and other content providers.
3. Parsing proprietary file formats is performed for interoperability on
   macOS. This project does not claim permission to redistribute any trademark,
   content, or official resource.
4. The software is provided on an **AS IS** basis under Apache-2.0. No warranty
   is made regarding compatibility, stability, performance, power consumption,
   data integrity, or fitness for a particular purpose.
5. Wallpaper Engine and related names and marks belong to their respective
   owners. Their use in this project is solely to identify the compatibility
   target.
