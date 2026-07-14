# Third-party notices

The root Apache License 2.0 in `LICENSE` applies only to project-authored source. The components
below are external libraries and retain their own copyright and license terms.
Their complete license texts are included at the listed paths.

## LZ4 1.10.0

- Copyright: Yann Collet and contributors
- License: BSD 2-Clause
- Source: `third_party/lz4`
- Full text: `third_party/lz4/LICENSE.BSD-2-Clause`

## OpenGL Mathematics (GLM) 0.9.9.8

- Copyright: G-Truc Creation and contributors
- License choice used for this distribution: MIT
- Source: `third_party/glm`
- Full text: `third_party/glm/copying.txt`

## JSON for Modern C++ 3.11.3

- Copyright: Niels Lohmann and contributors
- License: MIT
- Source: `third_party/nlohmann_json`
- Full text: `third_party/nlohmann_json/LICENSE.MIT`

## stb

- Copyright: Sean Barrett and contributors
- Revision: `f0569113c93ad095470c54bf34a17b36646bbbb5`
- License choice used for this distribution: MIT
- Source: `third_party/stb`
- Full text: `third_party/stb/LICENSE`

## glslang

- Copyright: The Khronos Group and other contributors identified in the source
- Revision: `9fba00b655d79ef2fe6f05b459571bd3b1f119ea`
- Licenses: BSD 3-Clause and additional notices enumerated in the complete
  license file. The generated parser contains GNU Bison skeleton material under
  GPL-3.0-or-later with the Bison special exception. That exception expressly
  permits the generated parser to be distributed in a larger work under terms
  of the larger work's choice; it does not place project-authored code under GPL.
- Source: `third_party/glslang`
- Full text: `third_party/glslang/LICENSE.txt`

## SPIRV-Cross

- Copyright: Google, The Khronos Group and contributors
- Revision: `ad4d02220b01c1800e5a4e6671d6d8ca8ab07783`
- License choice available from the project: Apache-2.0 or MIT
- Source: `third_party/spirv-cross`
- Full text: `third_party/spirv-cross/LICENSE`

## Apple system frameworks

The application links to frameworks supplied by macOS and Xcode, including
Cocoa, SwiftUI, Metal, MetalKit, MetalFX, QuartzCore, CoreVideo, CoreGraphics,
CoreAudio, ImageIO, AVFoundation, CoreMedia, AudioToolbox, Foundation and
JavaScriptCore. They are not distributed as source by this repository.

## Binary-release requirement

Every binary distribution must include the project `LICENSE`, project `NOTICE`,
this notice, and the complete third-party license texts listed above. A packaging
step may copy them into an app-bundle notices directory or ship them beside the
application; it must not omit them.
