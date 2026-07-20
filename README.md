# SceneMacOS

**简体中文** | [English](README_EN.md)

一个运行在 macOS 上的开源 Wallpaper Engine 兼容播放器，支持 Scene、
Video 和 Web 壁纸，并提供原生壁纸窗口、脚本、音频响应和 MetalFX 实验性
渲染功能。

项目使用 C++20、Objective-C++ 与 Swift 编写。界面基于 SwiftUI，渲染后端
使用 Metal，脚本运行在 JavaScriptCore，音频分析使用 Accelerate/vDSP，视频
播放和视频纹理由 AVFoundation 提供，Web 壁纸由隔离的 WebKit 运行时提供。

> [!IMPORTANT]
> SceneMacOS 不是 Wallpaper Engine 官方产品，与 Wallpaper Engine
> 及其作者不存在隶属、合作或赞助关系。它是一个以格式兼容和 macOS
> 互操作为目标的独立开源项目。

## 关于项目

根据 Wallpaper Engine 的
[官方说明](https://help.wallpaperengine.io/en/functionality/linuxmacos.html)，目前官方
客户端仍以 Windows 和 Android 为主，没有原生 macOS 版本。SceneMacOS
尝试在 Apple Silicon Mac 上读取用户已有的 Wallpaper Engine 项目和
公共资源，并用原生 Metal 管线完成解析、渲染和桌面展示。

这不是 Windows 版本的封装，也不会携带 Wallpaper Engine 程序文件、
Workshop 壁纸或官方资源。应用只读取用户在本地自行提供的内容。

兼容性仍然是逐步完善的：不同壁纸会组合不同的材质、特效、脚本、粒子和
Puppet 数据，因此“项目能够载入”不等于“每个像素都与 Windows 版本完全
一致”。如果遇到可复现的问题，欢迎附上壁纸 ID、截图、日志和系统信息提交
Issue 或 PR。

## 系统兼容性

| 项目 | 当前要求 |
| --- | --- |
| CPU | Apple Silicon，当前发布物为 `arm64` |
| Intel Mac | 暂不支持，也没有经过构建或运行验证 |
| 推荐系统 | macOS 26 |
| 当前验证环境 | macOS 26.5、Xcode 26.4、Apple Silicon |
| 图形接口 | Metal |

> [!WARNING]
> 目前只把主显示器作为桌面壁纸输出目标。独立多屏壁纸、镜像策略和每屏不同
> 项目尚未实现，请不要把当前版本描述为多显示器播放器。

## 功能状态

| 功能 | 状态 | 说明 |
| --- | :---: | --- |
| Scene 壁纸 | ✅ | 支持 `project.json`、`scene.pkg`、`gifscene.pkg` 和解包后的项目目录 |
| Video 壁纸 | ✅ | 顶层 `type: video` 项目由 AVFoundation 原生播放 |
| Web 壁纸 | ⚠️ | 使用 WebKit 加载本地 HTML/ES module，支持用户属性、目录文件、OGG Vorbis 音频、立体声频谱、媒体状态/信息、基础鼠标事件和可调 Retina 清晰度；Windows RGB/iCUE 插件不适用于 macOS |
| 壁纸库 | ✅ | 导入、搜索、类型筛选、预览、记住上次选择和应用状态 |
| 桌面壁纸窗口 | ✅ | 在主显示器 Finder 桌面层展示，并可从状态栏恢复主界面 |
| 图片与材质 | ✅ | 支持纹理、材质组合、混合、遮罩及常见纹理动画 |
| 多 Pass 特效 | ✅ | 包括 render target、ping-pong、compose layer、后处理和 bloom |
| GLSL 着色器 | ✅ | 运行时转换为 SPIR-V，再生成 MSL 和 Metal pipeline |
| 粒子系统 | ✅ | 支持发射、模拟、sprite、trail 及部分脚本驱动参数 |
| Puppet | ✅ | 支持模型、骨骼、蒙皮、动画层、attachment 和基础物理 |
| 文字层 | ✅ | 原生文字栅格化、动态内容及特效链 |
| SceneScript | ⚠️ | JavaScriptCore 运行时已覆盖常用对象、属性、事件和动画接口，但不是完整官方 API |
| 用户属性 | ✅ | 支持布尔、滑块、颜色、选项、文字、文件和场景纹理等项目属性，并持久化修改 |
| 鼠标交互 | ⚠️ | 支持移动、按下和桌面点击；完整点击路径可能需要“输入监控”权限 |
| 音频响应 | ✅ | 使用系统音频捕获和 vDSP 频谱分析驱动音频型壁纸 |
| 播放媒体信息 | ⚠️ | 可向壁纸提供 Apple Music / Spotify 的标题、进度和封面；受系统授权和客户端状态影响 |
| 场景内视频纹理 | ✅ | 支持 `.tex` 中的嵌入视频和视频型纹理更新 |
| 独立多显示器 | ❌ | 当前只创建主显示器壁纸窗口 |

## 渲染与性能

SceneMacOS 不是简单地把所有内容画到一个全分辨率纹理。渲染器会根据图层
结构、特效依赖和当前设置选择直接绘制、中间 RT、compose、缓存或降分辨率
路径。

日常设置包括：

- 拉伸、适应、裁切三种画面填充方式；
- 关闭、2×、4×、8× MSAA；
- Web 壁纸省电、平衡、原生三档 Retina 清晰度；
- 最大帧率与空闲时自适应降帧；
- 静态图层缓存；
- 特效内部高、中、低或自动分辨率；
- 按需创建图层 ping-pong RT；
- 完整覆盖 render pass 的首写初始化优化。

实验性设置包括：

| 选项 | 状态 | 注意事项 |
| --- | :---: | --- |
| MetalFX 自动（默认） | 🧪 | 启动后用 A-B-A 采样在原生渲染和 Spatial 0.75× 两档间选择；收益不足、样本不稳定或 CPU 回退时保留原生渲染 |
| MetalFX Spatial | 🧪 | 以手动内部倍率渲染后放大到显示分辨率；不同壁纸收益差异很大甚至产生负收益 |
| MetalFX Temporal | 🧪 | 使用历史帧和运动信息；透明层、粒子和不支持的 shader 可能产生重影 |
| 着色器运动向量 | 🧪 | 为已支持的 shader 路径生成 motion vector，不支持的路径会重置历史 |
| 帧插值 | 🧪 | 在真实渲染帧之间生成中间帧；含视频组件的场景会自动禁用 |
| 动态分辨率 | 🧪 | 根据实时负载调整内部倍率，启用后接管手动 MetalFX 倍率 |
| 精细遮罩特效降采样 | 🧪 | 只对通过结构检查的特效降采样，并在全分辨率重建遮罩边缘 |
| Godrays 采样合并 | 🧪 | 减少相邻纹理采样，可能带来轻微光束差异 |
| 最终特效 ROI | 🧪 | 只处理实际覆盖区域；鼠标、音频和扩散型效果仍需逐壁纸观察 |

这些开关默认保持保守状态。MetalFX 并不保证降低每一张壁纸的功耗：如果
场景主要受粒子、shader pass 数量、带宽或固定开销限制，超分辨率本身可能
反而增加一次额外的 GPU 工作。建议一次只改一个选项，并同时观察画面、GPU
时间、帧率和功耗。

## 安装

### 1. 下载应用

从 [GitHub Releases](../../releases/latest) 下载最新的 Apple Silicon 压缩包，
解压后把 `scene_macos.app` 移入“应用程序”目录。

当前社区构建使用 ad-hoc 签名，没有 Developer ID，也没有经过 Apple
notarization。首次从网络下载后，macOS 会阻止普通双击启动：

1. 先尝试打开一次 `scene_macos.app`；
2. 打开“系统设置 → 隐私与安全性”；
3. 在“安全性”区域找到 SceneMacOS；
4. 点击“仍要打开”，再确认登录密码。

不建议关闭 Gatekeeper，也不需要修改整台机器的全局安全策略。

### 2. 准备合法的运行时资源

要渲染真实 Scene 项目，你需要自行提供：

- Wallpaper Engine 的全局 `assets` 目录，其中包含公共 shader、effect 和
  material；
- 目标壁纸目录中的 `project.json`、`scene.pkg` 及纹理、模型、视频等资源。

你应当合法拥有 Wallpaper Engine，并拥有相应 Workshop 内容或本地项目的
使用权。可以通过自己的 Steam / Wallpaper Engine 安装、备份或其他符合其
服务条款的方式取得文件。SceneMacOS 不负责登录 Steam、订阅 Workshop、
下载资源或验证内容所有权。

应用不会把这些文件复制进自身，也不会上传壁纸内容。

### 3. 指定公共 assets 目录

打开 SceneMacOS 后进入：

```text
设置 → 资源目录 → assets 目录 → 选择…
```

请选择 `assets` 文件夹本身，而不是某个具体壁纸目录。如果未手动选择，
程序会尝试从启动目录及其上级目录查找名为 `assets` 的文件夹。

### 4. 导入并应用壁纸

1. 在主界面点击“导入”；
2. 选择壁纸目录中的 `project.json`；
3. 打开详情页检查预览；
4. 根据需要调整项目自定义属性；
5. 点击“设为壁纸”。

导入列表、当前选择、最后应用的项目、用户属性和渲染设置都会保存在本机。
程序不会修改原始 `project.json`。

## 常用设置

### 画面填充

| 模式 | 行为 |
| --- | --- |
| 拉伸 | 直接匹配输出宽高，完整铺满，但可能改变原始宽高比 |
| 适应 | 保持宽高比并显示完整画面，比例不一致时可能留边 |
| 裁切 | 保持宽高比并填满屏幕，多出的部分会被裁掉 |

对于 16:10、超宽屏或与壁纸设计比例差异较大的显示器，通常先尝试“适应”或
“裁切”，再决定是否需要 MetalFX 内部倍率。

### 音频响应

音频型壁纸需要访问系统输出音频。首次启用相关壁纸时，macOS 可能要求
“屏幕与系统音频录制”权限。授权后如果没有立即生效，请重新启动应用。

系统音频捕获依赖较新的 macOS API；旧系统即使能启动应用，也不代表音频
响应功能可用。

### 桌面鼠标交互

壁纸窗口不会抢走 Finder 的正常桌面点击。程序通过被动事件监听把鼠标移动、
按下和点击位置传给 SceneScript。点击型壁纸如果没有反应，请检查“输入监控”
权限；不需要交互的壁纸可以不授予该权限。

### 媒体组件

部分壁纸会显示 Apple Music 或 Spotify 的播放状态、标题、进度和封面。
macOS 可能请求自动化权限。Apple Music 流媒体曲目的封面缺失时，程序默认
可以使用 Apple 的公开目录接口补全；如需完全关闭这项网络回退，可在启动前
设置：

```sh
export SCENE_NOWPLAYING_CATALOG_ARTWORK=0
```

## 已知限制

- 不支持 Intel Mac；
- 当前只有主显示器壁纸窗口；
- Web / HTML 兼容层已覆盖属性、`ondemand` / `fetchall` 目录、128 值立体声音频和媒体回调；Windows 专属 RGB/iCUE 插件及 Ogg/Theora 视频不在当前兼容范围内；
- SceneScript 是兼容实现，不保证覆盖所有官方接口和边界行为；
- 少数专用 shader、复杂 Puppet、粒子、投影、反射或媒体场景可能存在差异；
- MetalFX Temporal、帧插值、动态分辨率和有损特效优化仍属于实验功能；
- 未签名公证的社区包需要用户在系统设置中手动批准；
- 应用不提供 Steam 登录、Workshop 浏览、订阅或自动下载；
- `assets`、Workshop 内容、golden 图片和测试语料均不包含在仓库或发布包中。

## 从源码构建

需要：

- Apple Silicon Mac；
- 完整 Xcode 26 或兼容的新版 Xcode；
- CMake 3.25 或更高版本；
- Ninja；
- Git。

第三方 C/C++ 源码已经固定在 `third_party/`，不需要在系统中另外安装
glslang、SPIRV-Cross、LZ4、GLM、nlohmann/json 或 stb。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target scene_macos -j 8
```

构建产物位于：

```text
build/output/scene_macos.app
```

启动本地构建：

```sh
open build/output/scene_macos.app
```

## 参与开发

欢迎提交兼容性修复、性能优化、测试和文档。为了让问题能够被复现，建议在
Issue 中提供：

- macOS 与硬件型号；
- SceneMacOS 版本或提交哈希；
- 壁纸 Workshop ID，或不含版权内容的最小复现项目；
- 实际画面、预期画面和完整日志；
- 是否开启 MetalFX、帧插值、动态分辨率或有损特效优化。

请不要把 Wallpaper Engine 官方资源、付费或受版权保护的 Workshop 内容、
Steam 凭据、逆向工程数据库或大型文件提交到仓库。

## 源码与许可证边界

项目自有源码使用 [Apache License 2.0](LICENSE)，版权与归属声明见
[NOTICE](NOTICE)。`third_party/` 中的外部库保持各自原许可证，完整清单见
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

这个最小源码包只包含构建 `scene_macos.app` 所需的项目源码、兼容层、第三方
库和许可证；不包含旧 Git 历史、开发工具、测试、语料、golden、Workshop
内容、开发文档、审计证据或构建产物。

Apache-2.0 许可证只覆盖项目自有代码，不会改变第三方库、Wallpaper Engine
软件或用户壁纸内容原本的权利归属。

## 免责声明

1. SceneMacOS 仅提供兼容读取和本地渲染能力，不托管、不销售、不分发
   Wallpaper Engine、Workshop 壁纸或其他第三方内容。
2. 用户应自行确保对所加载的软件资源、壁纸、模型、音频、视频、纹理、字体
   和 shader 拥有合法许可，并遵守 Steam、Wallpaper Engine、Workshop 作者
   及其他内容提供方的条款。
3. 对专有文件格式的解析用于 macOS 平台上的互操作；本项目不代表获得任何
   商标、内容或官方资源的再分发授权。
4. 本软件按 Apache-2.0 许可证中的“AS IS”方式提供。兼容性、稳定性、性能、功耗、
   数据完整性及对特定用途的适用性均不作保证。
5. Wallpaper Engine 及相关名称和标识属于其各自权利人。本项目名称中的相关
   表述仅用于说明兼容目标。
