import Foundation
import AppKit
import SwiftUI
import CoreServices

// MARK: - 壁纸类型枚举
enum WallpaperType: String, CaseIterable, Identifiable {
    case video = "video"
    case scene = "scene"
    case web = "web"
    case unknown = "unknown"
    
    var id: String { rawValue }
    
    var displayName: String {
        switch self {
        case .video: return "Video"
        case .scene: return "Scene"
        case .web: return "Web"
        case .unknown: return "Unknown"
        }
    }
    
    var iconName: String {
        switch self {
        case .video: return "play.rectangle.fill"
        case .scene: return "cube.fill"
        case .web: return "globe"
        case .unknown: return "questionmark.square.fill"
        }
    }
}

enum OutputScalingMode: Int, CaseIterable, Identifiable {
    case stretch = 0
    case contain = 1
    case cover = 2

    var id: Int { rawValue }

    var displayName: String {
        switch self {
        case .stretch: return "拉伸"
        case .contain: return "适应"
        case .cover: return "裁切"
        }
    }
}

enum MetalFXPolicy: Int, CaseIterable, Identifiable {
    case automatic = 0
    case native = 1
    case spatial = 2
    case temporal = 3

    var id: Int { rawValue }

    var displayName: String {
        switch self {
        case .automatic: return "自动"
        case .native: return "原生"
        case .spatial: return "空域"
        case .temporal: return "时域"
        }
    }

    var usesManualScale: Bool {
        self == .spatial || self == .temporal
    }

    var mayUpscale: Bool {
        self != .native
    }
}

enum DynamicDistortionQuality: Int, CaseIterable, Identifiable {
    case off = 0
    case balanced = 1
    case aggressive = 2
    // Keep the existing raw values stable for persisted preferences and add
    // Auto as a new value. The picker order is intentionally independent of
    // the raw-value order.
    case auto = 3

    static let allCases: [DynamicDistortionQuality] = [.auto, .off, .balanced, .aggressive]

    var id: Int { rawValue }

    var displayName: String {
        switch self {
        case .auto: return "自动"
        case .off: return "高"
        case .balanced: return "中"
        case .aggressive: return "低"
        }
    }
}

enum MaskBoundaryReconstructionQuality: Int, CaseIterable, Identifiable {
    case off = 0
    case balanced = 1
    case performance = 2

    var id: Int { rawValue }

    var displayName: String {
        switch self {
        case .off: return "关闭"
        case .balanced: return "平衡"
        case .performance: return "性能"
        }
    }
}

// MSAA sample count for scene render targets.  Raw value == sample
// count (1 = off, 2 = 2xMSAA, 4 = 4xMSAA, 8 = 8xMSAA).
enum AntiAliasingMode: Int, CaseIterable, Identifiable {
    case off = 1
    case msaa2x = 2
    case msaa4x = 4
    case msaa8x = 8

    var id: Int { rawValue }

    var displayName: String {
        switch self {
        case .off: return "关闭"
        case .msaa2x: return "2× MSAA"
        case .msaa4x: return "4× MSAA"
        case .msaa8x: return "8× MSAA"
        }
    }

    var sampleCount: Int { rawValue }
}

// Resolution used by legacy Web canvases that assume one CSS pixel equals one
// physical display pixel. The WebKit bridge converts this to pageZoom using
// the current display's backing scale; modern DPR-aware pages remain native.
enum WebRenderScale: Double, CaseIterable, Identifiable {
    case powerSaving = 0.5
    case balanced = 0.75
    case native = 1.0

    var id: Double { rawValue }

    var displayName: String {
        switch self {
        case .powerSaving: return "省电"
        case .balanced: return "平衡"
        case .native: return "原生"
        }
    }
}

private enum AppSettingKey {
    static let assetsDirectoryPath = "scene_macos.assetsDirectoryPath"
    static let wallpaperProjectPaths = "scene_macos.wallpaperProjectPaths"
    static let lastAppliedProjectPath = "scene_macos.lastAppliedProjectPath"
    static let lastSelectedProjectPath = "scene_macos.lastSelectedProjectPath"
    static let metalfxEnabled = "scene_macos.metalfxEnabled"
    static let metalfxMode = "scene_macos.metalfxMode"
    static let metalfxPolicy = "scene_macos.metalfxPolicy.v1"
    static let metalfxScale = "scene_macos.metalfxScale"
    static let maxFps = "scene_macos.maxFps"
    static let adaptiveFrameRateEnabled = "scene_macos.adaptiveFrameRateEnabled"
    static let outputScalingMode = "scene_macos.outputScalingMode"
    static let aggressiveOptimizationEnabled = "scene_macos.aggressiveOptimizationEnabled"
    static let dynamicDistortionQuality = "scene_macos.dynamicDistortionQuality"
    static let maskBoundaryReconstructionQuality = "scene_macos.maskBoundaryReconstructionQuality"
    static let antiAliasingSampleCount = "scene_macos.antiAliasingSampleCount"
    static let webRenderScale = "scene_macos.webRenderScale"
    static let frameInterpolationEnabled = "scene_macos.frameInterpolationEnabled"
    static let shaderMotionInjectionEnabled = "scene_macos.shaderMotionInjectionEnabled"
    static let dynamicResolutionEnabled = "scene_macos.dynamicResolutionEnabled"
    static let loadActionDontCareEnabled = "scene_macos.loadActionDontCareEnabled"
    static let godraysSamplePairingEnabled = "scene_macos.godraysSamplePairingEnabled"
    static let deferredFinalRoiEnabled = "scene_macos.deferredFinalRoiEnabled"
    static let lazyImagePingRtsEnabled = "scene_macos.lazyImagePingRtsEnabled"
    static let textSupersamplingEnabled = "scene_macos.textSupersamplingEnabled"
    static let systemAudioCaptureAuthorizedHint = "scene_macos.systemAudioCaptureAuthorizedHint"
}

private enum AppSettingsStore {
    private static let defaults = UserDefaults.standard

    static func url(forKey key: String) -> URL? {
        guard let path = defaults.string(forKey: key), !path.isEmpty else { return nil }
        return URL(fileURLWithPath: path)
    }

    static func bool(forKey key: String, fallback: Bool) -> Bool {
        guard defaults.object(forKey: key) != nil else { return fallback }
        return defaults.bool(forKey: key)
    }

    static func int(forKey key: String, fallback: Int) -> Int {
        guard defaults.object(forKey: key) != nil else { return fallback }
        return defaults.integer(forKey: key)
    }

    static func double(forKey key: String, fallback: Double) -> Double {
        guard defaults.object(forKey: key) != nil else { return fallback }
        return defaults.double(forKey: key)
    }

    static func setURL(_ url: URL?, forKey key: String) {
        if let url {
            defaults.set(url.standardizedFileURL.path, forKey: key)
        } else {
            defaults.removeObject(forKey: key)
        }
    }
}

// MARK: - 权限状态

enum PrivacyPermissionID: String, Identifiable {
    case systemAudioCapture
    case mediaAutomation

    var id: String { rawValue }
}

enum PrivacyPermissionState: Equatable {
    case authorized
    case needsAuthorization
    case denied
    case unavailable

    var displayName: String {
        switch self {
        case .authorized: return "已授权"
        case .needsAuthorization: return "需授权"
        case .denied: return "已拒绝"
        case .unavailable: return "不可用"
        }
    }

    var actionTitle: String? {
        switch self {
        case .authorized, .unavailable:
            return nil
        case .needsAuthorization:
            return "去授权"
        case .denied:
            return "打开设置"
        }
    }
}

struct PrivacyPermissionItem: Identifiable, Equatable {
    let id: PrivacyPermissionID
    let title: String
    let detail: String
    let systemImage: String
    let state: PrivacyPermissionState
}

// MARK: - 壁纸项目模型
struct WallpaperItem: Identifiable, Hashable {
    let id: UUID
    let title: String           // 从 project.json 的 title 字段读取
    let name: String            // 文件夹名称（兼容旧代码）
    let type: WallpaperType     // 壁纸类型
    let projectURL: URL         // project.json 路径
    let previewURL: URL?        // 预览图路径
    let folderURL: URL          // 壁纸文件夹路径
    
    // 兼容旧代码的初始化
    init(id: UUID, name: String, projectURL: URL, previewURL: URL?) {
        self.id = id
        self.name = name
        self.title = name
        self.type = .unknown
        self.projectURL = projectURL
        self.previewURL = previewURL
        self.folderURL = projectURL.deletingLastPathComponent()
    }
    
    // 新版完整初始化
    init(id: UUID, title: String, name: String, type: WallpaperType, projectURL: URL, previewURL: URL?, folderURL: URL) {
        self.id = id
        self.title = title
        self.name = name
        self.type = type
        self.projectURL = projectURL
        self.previewURL = previewURL
        self.folderURL = folderURL
    }
}

// MARK: - 组件项目模型
struct ComponentItem: Identifiable, Hashable {
    let id: String
    let componentId: Int
    let name: String
    let type: String
    var visible: Bool
}

// MARK: - 属性项目模型
enum ProjectPropertyKind: String, Hashable {
    case bool
    case slider
    case combo
    case color
    case text
    case group
    case textinput
    case scenetexture
    case file
    case directory
    case unknown
}

struct ProjectPropertyOption: Identifiable, Hashable {
    let id: String
    let label: String
    let value: String

    init(label: String, value: String) {
        self.id = label + ":" + value
        self.label = label
        self.value = value
    }
}

struct ProjectPropertyItem: Identifiable, Hashable {
    let id: String
    let name: String
    var text: String
    var renderedText: AttributedString?
    let kind: ProjectPropertyKind
    var boolValue: Bool
    var numberValue: Double
    var stringValue: String
    let minValue: Double
    let maxValue: Double
    let stepValue: Double
    let options: [ProjectPropertyOption]
    let order: Int
    // Visibility gate authored in project.json (a JS-style boolean expression over
    // other properties, e.g. `c.value && ts_mode.value == "locked"`). nil/empty = always visible.
    let condition: String?
    // Authored value from project.json — the "default" used by reset-to-default.
    let defaultBoolValue: Bool
    let defaultNumberValue: Double
    let defaultStringValue: String

    // True when the user's current value differs from the authored default.
    var isModified: Bool {
        switch kind {
        case .bool:
            return boolValue != defaultBoolValue
        case .slider:
            return abs(numberValue - defaultNumberValue) > 1e-9
        case .color, .combo, .textinput, .scenetexture, .file, .directory:
            return stringValue != defaultStringValue
        case .text, .group, .unknown:
            return false
        }
    }
}

// MARK: - Sheet 路由
enum ActiveSheet: Identifiable, Hashable {
    case settings
    case detail(WallpaperItem)
    case wallpaperSettings(WallpaperItem)

    var id: String {
        switch self {
        case .settings:
            return "settings"
        case .detail(let item):
            return "detail-\(item.id.uuidString)"
        case .wallpaperSettings(let item):
            return "wallpaper-settings-\(item.id.uuidString)"
        }
    }
}

// MARK: - 视图模型
final class AppViewModel: ObservableObject {
    // MARK: 壁纸数据
    @Published var wallpapers: [WallpaperItem] = []
    @Published var selectedId: UUID?
    @Published var popoverId: UUID?
    @Published var appliedId: UUID?
    @Published var components: [ComponentItem] = []
    @Published var properties: [ProjectPropertyItem] = []
    
    // MARK: 加载状态
    @Published var isApplying: Bool = false
    @Published var applyingId: UUID?
    @Published var isPreviewing: Bool = false
    @Published var previewingId: UUID?
    @Published var previewId: UUID?
    
    // MARK: 搜索和过滤
    @Published var searchText: String = ""
    @Published var selectedCategory: WallpaperType? = nil
    
    // MARK: UI 状态
    @Published var activeSheet: ActiveSheet? = nil
    @Published var sidebarCollapsed: Bool = false
    @Published var debugOptionsEnabled: Bool = false
    @Published var assetsDirectoryURL: URL?
    @Published var privacyPermissions: [PrivacyPermissionItem] = []

    // MARK: 渲染设置
    @Published var metalfxPolicy: MetalFXPolicy
    @Published var metalfxScale: Double
    @Published var maxFps: Double
    @Published var adaptiveFrameRateEnabled: Bool
    @Published var outputScalingMode: OutputScalingMode
    @Published var aggressiveOptimizationEnabled: Bool
    @Published var dynamicDistortionQuality: DynamicDistortionQuality
    @Published var maskBoundaryReconstructionQuality: MaskBoundaryReconstructionQuality
    @Published var antiAliasingMode: AntiAliasingMode
    @Published var webRenderScale: WebRenderScale
    @Published var frameInterpolationEnabled: Bool
    @Published var shaderMotionInjectionEnabled: Bool
    @Published var dynamicResolutionEnabled: Bool
    @Published var loadActionDontCareEnabled: Bool
    @Published var godraysSamplePairingEnabled: Bool
    @Published var deferredFinalRoiEnabled: Bool
    @Published var lazyImagePingRtsEnabled: Bool
    @Published var textSupersamplingEnabled: Bool

    // Capability flag — only true on macOS 26+ with a supported Metal
    // device.  Resolved once at init; the Swift UI hides the whole FI
    // toggle row when this is false so the user never sees a control
    // they can't actually use.
    let frameInterpolationAvailable: Bool

    // Per-wallpaper gate: TRUE when the current scene contains a video
    // component.  Video + FI produces very visible ghost artifacts, so
    // the toggle is disabled (with tooltip) and the renderer is told
    // to bypass FI regardless of the toggle value.  Refreshed whenever
    // the active wallpaper changes.
    @Published var currentSceneHasVideo: Bool = false

    let controller: SceneAppController
    private var cachedProjectProperties: [UUID: [ProjectPropertyItem]] = [:]
    private var previewCloseObserver: NSObjectProtocol?
    private struct AutomationTarget {
        let name: String
        let bundleIdentifier: String
        let required: Bool
    }

    private enum PrivacySettingsPane {
        case systemAudioRecording
        case automation

        var anchor: String {
            switch self {
            case .systemAudioRecording: return "Privacy_ScreenCapture"
            case .automation: return "Privacy_Automation"
            }
        }
    }

    private static let mediaAutomationTargets: [AutomationTarget] = [
        AutomationTarget(name: "Apple Music", bundleIdentifier: "com.apple.Music", required: true),
        AutomationTarget(name: "Spotify", bundleIdentifier: "com.spotify.client", required: false),
    ]

    // Persisted per-wallpaper user-property overrides: wallpaperKey (folder name) ->
    // {propertyName: stringValue}.  Only values that differ from the authored default
    // are stored.  Mirrored to UserDefaults so edits survive wallpaper switches and
    // app restarts; replayed into the engine before shader compile on every load.
    private var propertyOverrides: [String: [String: String]] = [:]
    private static let propertyOverridesDefaultsKey = "wallpaperPropertyOverrides"

    init(controller: SceneAppController) {
        self.controller = controller
        let storedAssetsDirectoryURL = AppSettingsStore.url(forKey: AppSettingKey.assetsDirectoryPath)?.standardizedFileURL
        self.assetsDirectoryURL = storedAssetsDirectoryURL
        if let storedAssetsDirectoryURL {
            controller.assetsDirectoryURL = storedAssetsDirectoryURL
        }

        let defaults = UserDefaults.standard
        let hasStoredMetalFXPolicy = defaults.object(forKey: AppSettingKey.metalfxPolicy) != nil
        let hasLegacyMetalFXEnabled = defaults.object(forKey: AppSettingKey.metalfxEnabled) != nil
        let hasLegacyMetalFXMode = defaults.object(forKey: AppSettingKey.metalfxMode) != nil
        let initialMetalFXPolicy: MetalFXPolicy
        if hasStoredMetalFXPolicy {
            let raw = AppSettingsStore.int(forKey: AppSettingKey.metalfxPolicy,
                                           fallback: MetalFXPolicy.automatic.rawValue)
            initialMetalFXPolicy = MetalFXPolicy(rawValue: raw) ?? .automatic
        } else if hasLegacyMetalFXEnabled || hasLegacyMetalFXMode {
            let legacyEnabled = AppSettingsStore.bool(forKey: AppSettingKey.metalfxEnabled,
                                                      fallback: false)
            let legacyMode = AppSettingsStore.int(forKey: AppSettingKey.metalfxMode,
                                                  fallback: 0)
            // The old model forced Temporal on even if the persisted enabled
            // bit was false, so preserve that exact effective behavior.
            if legacyMode == 1 {
                initialMetalFXPolicy = .temporal
            } else {
                initialMetalFXPolicy = legacyEnabled ? .spatial : .native
            }
        } else {
            initialMetalFXPolicy = .automatic
        }
        self.metalfxPolicy = initialMetalFXPolicy
        self.metalfxScale = AppSettingsStore.double(forKey: AppSettingKey.metalfxScale,
                                                    fallback: Double(controller.currentMetalfxScale()))
        self.maxFps = AppSettingsStore.double(forKey: AppSettingKey.maxFps,
                                              fallback: controller.currentMaxFps())
        self.adaptiveFrameRateEnabled = AppSettingsStore.bool(
            forKey: AppSettingKey.adaptiveFrameRateEnabled,
            fallback: controller.isAdaptiveFrameRateEnabled())
        let outputScalingRaw = AppSettingsStore.int(forKey: AppSettingKey.outputScalingMode,
                                                    fallback: Int(controller.currentOutputScalingMode()))
        self.outputScalingMode = OutputScalingMode(rawValue: outputScalingRaw) ?? .cover
        self.aggressiveOptimizationEnabled = AppSettingsStore.bool(forKey: AppSettingKey.aggressiveOptimizationEnabled,
                                                                   fallback: controller.isAggressiveOptimizationEnabled())
        let dynamicQualityRaw = AppSettingsStore.int(forKey: AppSettingKey.dynamicDistortionQuality,
                                                     fallback: Int(controller.currentDynamicDistortionQuality()))
        self.dynamicDistortionQuality = DynamicDistortionQuality(rawValue: dynamicQualityRaw) ?? .off
        let maskBoundaryQualityRaw = AppSettingsStore.int(
            forKey: AppSettingKey.maskBoundaryReconstructionQuality,
            fallback: Int(controller.currentMaskBoundaryReconstructionQuality()))
        self.maskBoundaryReconstructionQuality =
            MaskBoundaryReconstructionQuality(rawValue: maskBoundaryQualityRaw) ?? .off
        let aaSampleCount = AppSettingsStore.int(forKey: AppSettingKey.antiAliasingSampleCount,
                                                 fallback: Int(controller.currentAntiAliasingSampleCount()))
        self.antiAliasingMode = AntiAliasingMode(rawValue: aaSampleCount) ?? .off
        let storedWebRenderScale = ProcessInfo.processInfo.environment["SCENE_WEB_RENDER_SCALE"]
            .flatMap(Double.init) ?? AppSettingsStore.double(
                forKey: AppSettingKey.webRenderScale,
                fallback: controller.currentWebRenderScale())
        self.webRenderScale = WebRenderScale.allCases.min {
            abs($0.rawValue - storedWebRenderScale) < abs($1.rawValue - storedWebRenderScale)
        } ?? .balanced
        self.frameInterpolationAvailable = controller.isFrameInterpolationAvailable()
        let storedFrameInterpolationEnabled = AppSettingsStore.bool(forKey: AppSettingKey.frameInterpolationEnabled,
                                                                    fallback: controller.isFrameInterpolationEnabled())
        self.frameInterpolationEnabled = initialMetalFXPolicy == .automatic
            ? false
            : storedFrameInterpolationEnabled
        self.shaderMotionInjectionEnabled = AppSettingsStore.bool(forKey: AppSettingKey.shaderMotionInjectionEnabled,
                                                                  fallback: initialMetalFXPolicy == .temporal || controller.isShaderMotionInjectionEnabled())
        let storedDynamicResolutionEnabled = AppSettingsStore.bool(
            forKey: AppSettingKey.dynamicResolutionEnabled,
            fallback: controller.isDynamicResolutionEnabled())
        self.dynamicResolutionEnabled = initialMetalFXPolicy.usesManualScale
            ? storedDynamicResolutionEnabled
            : false
        self.loadActionDontCareEnabled = AppSettingsStore.bool(forKey: AppSettingKey.loadActionDontCareEnabled,
                                                               fallback: controller.isLoadActionDontCareEnabled())
        self.godraysSamplePairingEnabled = AppSettingsStore.bool(forKey: AppSettingKey.godraysSamplePairingEnabled,
                                                                 fallback: controller.isGodraysSamplePairingEnabled())
        self.deferredFinalRoiEnabled = AppSettingsStore.bool(forKey: AppSettingKey.deferredFinalRoiEnabled,
                                                            fallback: controller.isDeferredFinalRoiEnabled())
        self.lazyImagePingRtsEnabled = AppSettingsStore.bool(forKey: AppSettingKey.lazyImagePingRtsEnabled,
                                                             fallback: controller.isLazyImagePingRtsEnabled())
        self.textSupersamplingEnabled = AppSettingsStore.bool(forKey: AppSettingKey.textSupersamplingEnabled,
                                                              fallback: controller.isTextSupersamplingEnabled())
        self.currentSceneHasVideo = controller.currentSceneHasVideo()
        Self.persistMetalFXPolicy(initialMetalFXPolicy)
        self.previewCloseObserver = NotificationCenter.default.addObserver(
            forName: NSNotification.Name.SceneAppControllerPreviewDidClose,
            object: controller,
            queue: .main
        ) { [weak self] _ in
            self?.clearPreviewState()
        }
        loadPropertyOverridesFromDisk()
        applyRenderOptionsToController()
        refreshPrivacyPermissions()
        restoreWallpaperLibrary()
    }

    deinit {
        if let observer = previewCloseObserver {
            NotificationCenter.default.removeObserver(observer)
        }
    }

    // MARK: - UI Actions

    func presentSettings() {
        refreshPrivacyPermissions()
        activeSheet = .settings
    }

    func presentDetail(for item: WallpaperItem) {
        selectedId = item.id
        persistWallpaperSelection()
        loadProjectProperties(for: item)
        activeSheet = .detail(item)
    }

    func presentWallpaperSettings(for item: WallpaperItem) {
        loadProjectProperties(for: item)
        activeSheet = .wallpaperSettings(item)
    }

    func dismissSheet() {
        activeSheet = nil
    }

    func toggleDebugOptions() {
        debugOptionsEnabled.toggle()
    }

    var assetsDirectoryDisplayText: String {
        assetsDirectoryURL?.path ?? "自动查找"
    }

    var assetsDirectoryIsValid: Bool {
        guard let assetsDirectoryURL else { return true }
        var isDirectory: ObjCBool = false
        return FileManager.default.fileExists(atPath: assetsDirectoryURL.path, isDirectory: &isDirectory) && isDirectory.boolValue
    }

    func chooseAssetsDirectory() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = false
        panel.title = "选择 assets 目录"
        panel.message = "选择包含 shaders、effects、demo_scene 等全局资源的 assets 目录"
        panel.directoryURL = assetsDirectoryURL
        if panel.runModal() == .OK {
            setAssetsDirectory(panel.url?.standardizedFileURL)
        }
    }

    func clearAssetsDirectory() {
        setAssetsDirectory(nil)
    }

    private func setAssetsDirectory(_ url: URL?) {
        assetsDirectoryURL = url
        AppSettingsStore.setURL(url, forKey: AppSettingKey.assetsDirectoryPath)
        controller.assetsDirectoryURL = url
        reloadActiveWallpaperAfterAssetsDirectoryChange()
    }

    private func reloadActiveWallpaperAfterAssetsDirectoryChange() {
        if let appliedId,
           let item = wallpapers.first(where: { $0.id == appliedId }) {
            apply(item)
        } else if let previewId,
                  let item = wallpapers.first(where: { $0.id == previewId }) {
            preview(item)
        }
    }

    func refreshPrivacyPermissions() {
        privacyPermissions = [
            systemAudioCapturePermissionItem(),
            mediaAutomationPermissionItem(),
        ]
    }

    func requestPrivacyPermission(_ id: PrivacyPermissionID) {
        switch id {
        case .systemAudioCapture:
            requestSystemAudioCapturePermission()
        case .mediaAutomation:
            requestMediaAutomationPermission()
        }
    }

    private func systemAudioCapturePermissionItem() -> PrivacyPermissionItem {
        if #available(macOS 14.2, *) {
            let authorizedHint = AppSettingsStore.bool(forKey: AppSettingKey.systemAudioCaptureAuthorizedHint,
                                                       fallback: false)
            return PrivacyPermissionItem(
                id: .systemAudioCapture,
                title: "系统音频录制",
                detail: authorizedHint
                    ? "音频可视化已成功启动过系统音频采集。"
                    : "音频可视化使用 Core Audio tap 采集系统输出音频，需要系统音频录制权限。",
                systemImage: "waveform",
                state: authorizedHint ? .authorized : .needsAuthorization
            )
        }

        return PrivacyPermissionItem(
            id: .systemAudioCapture,
            title: "系统音频录制",
            detail: "需要 macOS 14.2 或更高版本；当前系统不启用屏幕录制兼容模式。",
            systemImage: "waveform",
            state: .unavailable
        )
    }

    private func mediaAutomationPermissionItem() -> PrivacyPermissionItem {
        let targets = installedMediaAutomationTargets()
        guard !targets.isEmpty else {
            return PrivacyPermissionItem(
                id: .mediaAutomation,
                title: "Apple Music / 媒体控制",
                detail: "未找到可读取当前播放状态的媒体 App。",
                systemImage: "music.note",
                state: .unavailable
            )
        }

        let statuses = targets.map { target in
            (target: target, status: automationPermissionStatus(for: target.bundleIdentifier, prompt: false))
        }
        let targetNames = targets.map(\.name).joined(separator: " / ")
        if statuses.allSatisfy({ $0.status == noErr }) {
            return PrivacyPermissionItem(
                id: .mediaAutomation,
                title: "Apple Music / 媒体控制",
                detail: "可读取 \(targetNames) 的当前播放与封面。",
                systemImage: "music.note",
                state: .authorized
            )
        }

        let needsPrompt = statuses.contains { $0.status == errAEEventWouldRequireUserConsent }
        let blockedTargets = statuses
            .filter { $0.status != noErr && $0.status != errAEEventWouldRequireUserConsent }
            .map(\.target.name)
        if !blockedTargets.isEmpty && !needsPrompt {
            return PrivacyPermissionItem(
                id: .mediaAutomation,
                title: "Apple Music / 媒体控制",
                detail: "\(blockedTargets.joined(separator: " / ")) 自动化权限已被拒绝，请在系统设置中允许。",
                systemImage: "music.note",
                state: .denied
            )
        }

        return PrivacyPermissionItem(
            id: .mediaAutomation,
            title: "Apple Music / 媒体控制",
            detail: "需要允许本应用访问 \(targetNames)，用于读取当前播放曲目与封面。",
            systemImage: "music.note",
            state: .needsAuthorization
        )
    }

    private func requestSystemAudioCapturePermission() {
        openPrivacySettingsPane(.systemAudioRecording)
        refreshPrivacyPermissions()
    }

    private func requestMediaAutomationPermission() {
        let targets = installedMediaAutomationTargets()
        guard !targets.isEmpty else {
            refreshPrivacyPermissions()
            return
        }

        for target in targets {
            _ = automationPermissionStatus(for: target.bundleIdentifier, prompt: true)
        }
        refreshPrivacyPermissions()
        if !mediaAutomationIsAuthorized(targets: targets) {
            openPrivacySettingsPane(.automation)
        }
    }

    private func installedMediaAutomationTargets() -> [AutomationTarget] {
        Self.mediaAutomationTargets.filter { target in
            target.required || NSWorkspace.shared.urlForApplication(withBundleIdentifier: target.bundleIdentifier) != nil
        }
    }

    private func mediaAutomationIsAuthorized(targets: [AutomationTarget]) -> Bool {
        targets.allSatisfy { target in
            automationPermissionStatus(for: target.bundleIdentifier, prompt: false) == noErr
        }
    }

    private func automationPermissionStatus(for bundleIdentifier: String, prompt: Bool) -> OSStatus {
        var target = AEAddressDesc()
        let createStatus = bundleIdentifier.withCString { pointer in
            AECreateDesc(
                DescType(typeApplicationBundleID),
                pointer,
                bundleIdentifier.lengthOfBytes(using: .utf8),
                &target
            )
        }
        guard createStatus == noErr else { return OSStatus(createStatus) }
        defer { AEDisposeDesc(&target) }

        return AEDeterminePermissionToAutomateTarget(
            &target,
            AEEventClass(typeWildCard),
            AEEventID(typeWildCard),
            prompt
        )
    }

    private func openPrivacySettingsPane(_ pane: PrivacySettingsPane) {
        guard let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane.anchor)") else { return }
        NSWorkspace.shared.open(url)
    }
    
    // MARK: - 计算属性
    
    /// 按类型分组的壁纸数量统计
    var wallpapersByType: [WallpaperType: Int] {
        var counts: [WallpaperType: Int] = [:]
        for type in WallpaperType.allCases {
            counts[type] = wallpapers.filter { $0.type == type }.count
        }
        return counts
    }
    
    /// 总壁纸数量
    var totalWallpaperCount: Int {
        wallpapers.count
    }
    
    /// 过滤后的壁纸列表
    var filteredWallpapers: [WallpaperItem] {
        var result = wallpapers
        
        // 按类型过滤
        if let category = selectedCategory {
            result = result.filter { $0.type == category }
        }
        
        // 按搜索文本过滤
        if !searchText.isEmpty {
            let query = searchText.lowercased()
            result = result.filter { 
                $0.title.lowercased().contains(query) ||
                $0.name.lowercased().contains(query)
            }
        }
        
        return result
    }

    // MARK: - 壁纸管理

    func seedDefaultWallpaper(persist: Bool = true) {
        guard let url = controller.defaultProjectURL() else { return }
        if let item = addWallpaperItem(projectURL: url, persist: persist) {
            apply(item)
        }
    }

    func importWallpapers() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        panel.allowedContentTypes = [.json]
        panel.title = "导入壁纸"
        panel.message = "选择包含 project.json 的壁纸目录，或直接选择 project.json"
        if panel.runModal() != .OK { return }

        for url in panel.urls {
            if url.hasDirectoryPath {
                let project = url.appendingPathComponent("project.json")
                if FileManager.default.fileExists(atPath: project.path) {
                    addWallpaper(projectURL: project)
                }
            } else if url.lastPathComponent.lowercased() == "project.json" {
                addWallpaper(projectURL: url)
            }
        }
    }

    func addWallpaper(projectURL: URL) {
        _ = addWallpaperItem(projectURL: projectURL, persist: true)
    }

    @discardableResult
    private func addWallpaperItem(projectURL: URL, persist: Bool) -> WallpaperItem? {
        // 使用标准化路径比较，避免因路径格式差异导致重复导入
        let normalizedPath = normalizedProjectPath(projectURL)
        if let existing = wallpapers.first(where: { normalizedProjectPath($0.projectURL) == normalizedPath }) {
            return existing
        }
        
        if let item = parseProjectJson(at: projectURL) {
            wallpapers.append(item)
            if persist {
                persistWallpaperLibrary()
            }
            return item
        }
        return nil
    }
    
    /// 解析 project.json 文件
    private func parseProjectJson(at url: URL) -> WallpaperItem? {
        let folderURL = url.deletingLastPathComponent()
        let folderName = folderURL.lastPathComponent
        
        // 尝试读取和解析 JSON
        var json: [String: Any]? = nil
        if let data = try? Data(contentsOf: url),
           let parsed = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            json = parsed
        }
        
        // 如果解析失败，回退使用文件夹名称
        guard let jsonDict = json else {
            return WallpaperItem(
                id: UUID(),
                title: folderName,
                name: folderName,
                type: .unknown,
                projectURL: url,
                previewURL: folderURL.appendingPathComponent("preview.gif"),
                folderURL: folderURL
            )
        }
        
        // 读取 title
        let title = (jsonDict["title"] as? String) ?? folderName
        
        // 读取 type
        let typeString = (jsonDict["type"] as? String) ?? "unknown"
        let type = WallpaperType(rawValue: typeString.lowercased()) ?? .unknown
        
        // 读取 preview
        var previewURL: URL? = nil
        if let previewPath = jsonDict["preview"] as? String {
            previewURL = folderURL.appendingPathComponent(previewPath)
        } else {
            // 默认尝试 preview.gif
            let defaultPreview = folderURL.appendingPathComponent("preview.gif")
            if FileManager.default.fileExists(atPath: defaultPreview.path) {
                previewURL = defaultPreview
            }
        }
        
        return WallpaperItem(
            id: UUID(),
            title: title,
            name: folderName,
            type: type,
            projectURL: url,
            previewURL: previewURL,
            folderURL: folderURL
        )
    }
    
    /// 在 Finder 中打开壁纸文件夹
    func openInFinder(_ item: WallpaperItem) {
        NSWorkspace.shared.selectFile(nil, inFileViewerRootedAtPath: item.folderURL.path)
    }

    // MARK: - 壁纸应用和预览

    func apply(_ item: WallpaperItem) {
        isApplying = true
        applyingId = item.id
        let applyBlock = { (error: Error?) in
            DispatchQueue.main.async {
                if let error = error {
                    let alert = NSAlert(error: error)
                    alert.runModal()
                } else {
                    self.appliedId = item.id
                    self.persistWallpaperApplication()
                    self.reloadComponents(preview: false)
                    self.reloadProperties(preview: false)
                    // Refresh scene-specific gates after wallpaper swap.
                    // `currentSceneHasVideo` drives the FI toggle's
                    // disabled state — it must reflect the newly loaded
                    // scene, not the previous one.
                    self.currentSceneHasVideo = self.controller.currentSceneHasVideo()
                    self.frameInterpolationEnabled = self.controller.isFrameInterpolationEnabled()
                }
                self.isApplying = false
                self.applyingId = nil
            }
        }
        pushOverridesToController(for: item)
        if previewId == item.id {
            controller.applyLoadedWallpaper(at: item.projectURL, completion: applyBlock)
        } else {
            controller.loadWallpaper(at: item.projectURL, completion: applyBlock)
        }
    }

    func preview(_ item: WallpaperItem) {
        controller.presentPreviewWindow(withTitle: item.title)
        if previewId == item.id && !isPreviewing && controller.hasPreviewLoaded() {
            reloadComponents(preview: true)
            reloadProperties(preview: true)
            return
        }
        isPreviewing = true
        previewingId = item.id
        pushOverridesToController(for: item)
        controller.loadWallpaperPreview(at: item.projectURL) { error in
            DispatchQueue.main.async {
                if let error = error {
                    let alert = NSAlert(error: error)
                    alert.runModal()
                } else {
                    self.previewId = item.id
                    self.reloadComponents(preview: true)
                    self.reloadProperties(preview: true)
                }
                self.isPreviewing = false
                self.previewingId = nil
            }
        }
    }

    private func clearPreviewState() {
        isPreviewing = false
        previewingId = nil
        previewId = nil
        if appliedId != nil {
            reloadComponents(preview: false)
            reloadProperties(preview: false)
        } else {
            components = []
            properties = []
        }
    }

    // MARK: - 组件管理

    func reloadComponents(preview: Bool) {
        let raw = preview ? controller.currentPreviewComponents() : controller.currentComponents()
        components = raw.map { comp in
            ComponentItem(id: "\(comp.type)-\(comp.componentId)",
                          componentId: Int(comp.componentId),
                          name: comp.name,
                          type: comp.type,
                          visible: comp.isVisible)
        }
    }

    func reloadProperties(preview: Bool) {
        let raw = preview ? controller.currentPreviewBooleanProperties() : controller.currentBooleanProperties()
        guard !raw.isEmpty else { return }
        var updated = properties
        for prop in raw {
            if let idx = updated.firstIndex(where: { $0.id == prop.name }) {
                updated[idx].boolValue = prop.isEnabled
                if updated[idx].text.isEmpty && !prop.text.isEmpty {
                    updated[idx].text = prop.text
                    if prop.text.contains("<") {
                        updated[idx].renderedText = HTMLTextRenderer.shared.rendered(html: prop.text)
                    }
                }
            } else {
                updated.append(ProjectPropertyItem(id: prop.name,
                                                  name: prop.name,
                                                  text: prop.text,
                                                  renderedText: prop.text.contains("<") ? HTMLTextRenderer.shared.rendered(html: prop.text) : nil,
                                                  kind: .bool,
                                                  boolValue: prop.isEnabled,
                                                  numberValue: 0,
                                                  stringValue: prop.isEnabled ? "true" : "false",
                                                  minValue: 0,
                                                  maxValue: 0,
                                                  stepValue: 0,
                                                  options: [],
                                                  order: 0,
                                                  condition: nil,
                                                  defaultBoolValue: prop.isEnabled,
                                                  defaultNumberValue: 0,
                                                  defaultStringValue: prop.isEnabled ? "true" : "false"))
            }
        }
        properties = updated.sorted(by: { $0.order == $1.order ? $0.name < $1.name : $0.order < $1.order })
    }

    func toggleComponent(_ component: ComponentItem, visible: Bool, preview: Bool) {
        if preview {
            controller.setPreviewComponentVisibleWithId(Int(component.componentId), type: component.type, visible: visible)
        } else {
            controller.setComponentVisibleWithId(Int(component.componentId), type: component.type, visible: visible)
        }
        if let idx = components.firstIndex(where: { $0.id == component.id }) {
            components[idx].visible = visible
        }
    }

    func updateProperty(_ property: ProjectPropertyItem,
                        boolValue: Bool? = nil,
                        numberValue: Double? = nil,
                        stringValue: String? = nil,
                        preview: Bool) {
        var updated = property
        if let boolValue {
            updated.boolValue = boolValue
            updated.stringValue = boolValue ? "true" : "false"
        }
        if let numberValue {
            updated.numberValue = numberValue
            updated.stringValue = String(numberValue)
        }
        if let stringValue {
            updated.stringValue = stringValue
        }

        if let idx = properties.firstIndex(where: { $0.id == property.id }) {
            properties[idx] = updated
        }

        // Persist the edit (or drop it once it returns to default) so it survives
        // wallpaper switches and restarts.
        persistOverride(for: updated, preview: preview)

        let shouldApply = preview ? (previewId != nil) : (appliedId != nil)
        guard shouldApply else { return }

        switch updated.kind {
        case .bool, .slider, .combo, .color, .textinput, .scenetexture, .file, .directory:
            // All live-applied via the property's connect-listener: combos drive object
            // visibility / time-stage config through condition-matched user settings that
            // re-evaluate on update, so a value change takes effect immediately AND smoothly
            // (e.g. the time filter eases between stages over ~3s) — no jarring reload.  The
            // value is also persisted, so any rare shader-#define combo still bakes in on
            // the next load via applyPropertyOverridesToScene.
            if preview {
                controller.setPreviewPropertyValue(updated.name, value: updated.stringValue)
            } else {
                controller.setPropertyValue(updated.name, value: updated.stringValue)
            }
        case .text, .group, .unknown:
            break
        }
    }

    // Restore a single property to its authored default and re-apply it.
    func resetProperty(_ property: ProjectPropertyItem, preview: Bool) {
        switch property.kind {
        case .bool:
            updateProperty(property, boolValue: property.defaultBoolValue, preview: preview)
        case .slider:
            updateProperty(property, numberValue: property.defaultNumberValue, preview: preview)
        case .combo, .color, .textinput, .scenetexture, .file, .directory:
            updateProperty(property, stringValue: property.defaultStringValue, preview: preview)
        case .text, .group, .unknown:
            break
        }
    }

    // Restore every modified property to its authored default.
    func resetAllProperties(preview: Bool) {
        let modified = properties.filter { $0.isModified }
        for prop in modified {
            resetProperty(prop, preview: preview)
        }
    }

    // MARK: - 项目设置持久化

    private func loadPropertyOverridesFromDisk() {
        guard let data = UserDefaults.standard.data(forKey: Self.propertyOverridesDefaultsKey),
              let decoded = try? JSONDecoder().decode([String: [String: String]].self, from: data) else {
            return
        }
        propertyOverrides = decoded
    }

    private func savePropertyOverridesToDisk() {
        if let data = try? JSONEncoder().encode(propertyOverrides) {
            UserDefaults.standard.set(data, forKey: Self.propertyOverridesDefaultsKey)
        }
    }

    // The folder name of the wallpaper currently being edited (preview or applied).
    private func currentWallpaperKey(preview: Bool) -> String? {
        let id = preview ? previewId : appliedId
        guard let id else { return nil }
        return wallpapers.first(where: { $0.id == id })?.name
    }

    private func persistOverride(for property: ProjectPropertyItem, preview: Bool) {
        guard let key = currentWallpaperKey(preview: preview) else { return }
        var dict = propertyOverrides[key] ?? [:]
        if property.isModified {
            dict[property.name] = property.stringValue
        } else {
            dict.removeValue(forKey: property.name)
        }
        if dict.isEmpty {
            propertyOverrides.removeValue(forKey: key)
        } else {
            propertyOverrides[key] = dict
        }
        savePropertyOverridesToDisk()
    }

    // Overlay this wallpaper's persisted overrides onto freshly-parsed (default) props,
    // so the UI shows the user's values and condition evaluation sees them.
    private func applyOverrides(to parsed: [ProjectPropertyItem], key: String) -> [ProjectPropertyItem] {
        guard let overrides = propertyOverrides[key], !overrides.isEmpty else { return parsed }
        return parsed.map { prop in
            guard let raw = overrides[prop.name] else { return prop }
            var updated = prop
            switch prop.kind {
            case .bool:
                updated.boolValue = (raw as NSString).boolValue
                updated.stringValue = raw
            case .slider:
                updated.numberValue = Double(raw) ?? prop.numberValue
                updated.stringValue = raw
            case .combo, .color, .textinput, .scenetexture, .file, .directory:
                updated.stringValue = raw
            case .text, .group, .unknown:
                break
            }
            return updated
        }
    }

    // Push the about-to-load wallpaper's overrides into the engine so they replay on load
    // (restores persisted edits, and bakes any shader-#define combo before compile).
    private func pushOverridesToController(for item: WallpaperItem) {
        let dict = propertyOverrides[item.name] ?? [:]
        controller.setPersistedPropertyOverrides(dict.isEmpty ? nil : dict)
    }

    // MARK: - 渲染设置

    func updateRenderOptions() {
        if !metalfxPolicy.usesManualScale {
            dynamicResolutionEnabled = false
        }
        if metalfxPolicy == .automatic {
            frameInterpolationEnabled = false
        }
        applyRenderOptionsToController()
        persistRenderSettings()
    }

    func applyMetalFXPolicySelection() {
        if !metalfxPolicy.usesManualScale {
            dynamicResolutionEnabled = false
        }
        if metalfxPolicy == .automatic {
            frameInterpolationEnabled = false
        } else if metalfxPolicy == .temporal {
            shaderMotionInjectionEnabled = true
        }
        updateRenderOptions()
    }

    private func restoreWallpaperLibrary() {
        if let explicitProject = ProcessInfo.processInfo.environment["SCENE_GUI_PROJECT"],
           !explicitProject.isEmpty {
            seedDefaultWallpaper(persist: false)
            return
        }

        let paths = UserDefaults.standard.stringArray(forKey: AppSettingKey.wallpaperProjectPaths) ?? []
        var seen = Set<String>()
        for path in paths {
            let url = URL(fileURLWithPath: path).standardizedFileURL
            let normalizedPath = normalizedProjectPath(url)
            guard seen.insert(normalizedPath).inserted else { continue }
            guard FileManager.default.fileExists(atPath: normalizedPath) else { continue }
            _ = addWallpaperItem(projectURL: url, persist: false)
        }

        if wallpapers.isEmpty {
            seedDefaultWallpaper()
            return
        }

        if let selectedPath = UserDefaults.standard.string(forKey: AppSettingKey.lastSelectedProjectPath),
           let selected = wallpaper(forProjectPath: selectedPath) {
            selectedId = selected.id
        }

        if let appliedPath = UserDefaults.standard.string(forKey: AppSettingKey.lastAppliedProjectPath),
           let applied = wallpaper(forProjectPath: appliedPath) {
            apply(applied)
        } else if let first = wallpapers.first {
            apply(first)
        }

        persistWallpaperProjectPaths()
    }

    private func normalizedProjectPath(_ url: URL) -> String {
        url.standardizedFileURL.path
    }

    private func wallpaper(forProjectPath path: String) -> WallpaperItem? {
        let normalizedPath = URL(fileURLWithPath: path).standardizedFileURL.path
        return wallpapers.first { normalizedProjectPath($0.projectURL) == normalizedPath }
    }

    private func persistWallpaperLibrary() {
        persistWallpaperProjectPaths()
        persistWallpaperSelection()
        persistWallpaperApplication()
    }

    private func persistWallpaperProjectPaths() {
        let paths = wallpapers.map { normalizedProjectPath($0.projectURL) }
        UserDefaults.standard.set(paths, forKey: AppSettingKey.wallpaperProjectPaths)
    }

    private func persistWallpaperSelection() {
        if let selectedId,
           let selected = wallpapers.first(where: { $0.id == selectedId }) {
            UserDefaults.standard.set(normalizedProjectPath(selected.projectURL), forKey: AppSettingKey.lastSelectedProjectPath)
        } else {
            UserDefaults.standard.removeObject(forKey: AppSettingKey.lastSelectedProjectPath)
        }
    }

    private func persistWallpaperApplication() {
        if let appliedId,
           let applied = wallpapers.first(where: { $0.id == appliedId }) {
            UserDefaults.standard.set(normalizedProjectPath(applied.projectURL), forKey: AppSettingKey.lastAppliedProjectPath)
        } else {
            UserDefaults.standard.removeObject(forKey: AppSettingKey.lastAppliedProjectPath)
        }
    }

    private func applyRenderOptionsToController() {
        let effectiveMetalFXScale = metalfxPolicy == .automatic ? 0.75 : metalfxScale
        controller.updateRenderOptions(withMaxFps: maxFps,
                                       adaptiveFrameRate: adaptiveFrameRateEnabled,
                                       metalfxScale: Float(effectiveMetalFXScale),
                                       metalfxPolicy: metalfxPolicy.rawValue,
                                       outputScalingMode: outputScalingMode.rawValue,
                                       aggressiveOptimization: aggressiveOptimizationEnabled,
                                       dynamicDistortionQuality: dynamicDistortionQuality.rawValue,
                                       maskBoundaryReconstructionQuality: maskBoundaryReconstructionQuality.rawValue,
                                       antiAliasingSampleCount: antiAliasingMode.sampleCount,
                                       frameInterpolation: frameInterpolationEnabled,
                                       shaderMotionInjection: shaderMotionInjectionEnabled,
                                       dynamicResolution: dynamicResolutionEnabled,
                                       loadActionDontCare: loadActionDontCareEnabled,
                                       godraysSamplePairing: godraysSamplePairingEnabled,
                                       deferredFinalRoi: deferredFinalRoiEnabled,
                                       lazyImagePingRts: lazyImagePingRtsEnabled,
                                       textSupersampling: textSupersamplingEnabled)
        controller.setWebRenderScale(webRenderScale.rawValue)
        let effectiveMetalFXPolicy = MetalFXPolicy(
            rawValue: Int(controller.currentMetalFXPolicy())) ?? .automatic
        if effectiveMetalFXPolicy != metalfxPolicy {
            metalfxPolicy = effectiveMetalFXPolicy
        }
        // The bridge may silently clear FI if the runtime gate or the
        // scene-video gate rejects it.  Re-read the effective state
        // and write it back to the @Published property so the toggle
        // in SettingsSheet visually "snaps" to the real state.  Use a
        // small check to avoid feedback loops if nothing changed.
        let effective = controller.isFrameInterpolationEnabled()
        if effective != frameInterpolationEnabled {
            frameInterpolationEnabled = effective
        }
    }

    private func persistRenderSettings() {
        Self.persistMetalFXPolicy(metalfxPolicy)
        UserDefaults.standard.set(metalfxScale, forKey: AppSettingKey.metalfxScale)
        UserDefaults.standard.set(maxFps, forKey: AppSettingKey.maxFps)
        UserDefaults.standard.set(adaptiveFrameRateEnabled, forKey: AppSettingKey.adaptiveFrameRateEnabled)
        UserDefaults.standard.set(outputScalingMode.rawValue, forKey: AppSettingKey.outputScalingMode)
        UserDefaults.standard.set(aggressiveOptimizationEnabled, forKey: AppSettingKey.aggressiveOptimizationEnabled)
        UserDefaults.standard.set(dynamicDistortionQuality.rawValue, forKey: AppSettingKey.dynamicDistortionQuality)
        UserDefaults.standard.set(maskBoundaryReconstructionQuality.rawValue,
                                  forKey: AppSettingKey.maskBoundaryReconstructionQuality)
        UserDefaults.standard.set(antiAliasingMode.sampleCount, forKey: AppSettingKey.antiAliasingSampleCount)
        UserDefaults.standard.set(webRenderScale.rawValue, forKey: AppSettingKey.webRenderScale)
        UserDefaults.standard.set(frameInterpolationEnabled, forKey: AppSettingKey.frameInterpolationEnabled)
        UserDefaults.standard.set(shaderMotionInjectionEnabled, forKey: AppSettingKey.shaderMotionInjectionEnabled)
        UserDefaults.standard.set(dynamicResolutionEnabled, forKey: AppSettingKey.dynamicResolutionEnabled)
        UserDefaults.standard.set(loadActionDontCareEnabled, forKey: AppSettingKey.loadActionDontCareEnabled)
        UserDefaults.standard.set(godraysSamplePairingEnabled, forKey: AppSettingKey.godraysSamplePairingEnabled)
        UserDefaults.standard.set(deferredFinalRoiEnabled, forKey: AppSettingKey.deferredFinalRoiEnabled)
        UserDefaults.standard.set(lazyImagePingRtsEnabled, forKey: AppSettingKey.lazyImagePingRtsEnabled)
        UserDefaults.standard.set(textSupersamplingEnabled, forKey: AppSettingKey.textSupersamplingEnabled)
    }

    private static func persistMetalFXPolicy(_ policy: MetalFXPolicy) {
        let defaults = UserDefaults.standard
        defaults.set(policy.rawValue, forKey: AppSettingKey.metalfxPolicy)

        // Keep a downgrade-safe mirror for builds that only understand the old
        // enabled + Spatial/Temporal pair. Auto intentionally degrades to
        // Native instead of forcing 0.75x Spatial on every wallpaper.
        switch policy {
        case .automatic, .native:
            defaults.set(false, forKey: AppSettingKey.metalfxEnabled)
            defaults.set(0, forKey: AppSettingKey.metalfxMode)
        case .spatial:
            defaults.set(true, forKey: AppSettingKey.metalfxEnabled)
            defaults.set(0, forKey: AppSettingKey.metalfxMode)
        case .temporal:
            defaults.set(true, forKey: AppSettingKey.metalfxEnabled)
            defaults.set(1, forKey: AppSettingKey.metalfxMode)
        }
    }

    // MARK: - Project JSON Properties

    private func loadProjectProperties(for item: WallpaperItem) {
        // The cache holds the raw authored defaults; persisted overrides are overlaid on
        // every load so the live values, the cache, and the store never drift.
        if let cached = cachedProjectProperties[item.id] {
            properties = applyOverrides(to: cached, key: item.name)
            return
        }
        let projectURL = item.projectURL
        let key = item.name
        DispatchQueue.global(qos: .userInitiated).async {
            let parsed = Self.parseProjectProperties(projectURL: projectURL)
            DispatchQueue.main.async {
                self.cachedProjectProperties[item.id] = parsed
                self.properties = self.applyOverrides(to: parsed, key: key)
            }
        }
    }

    private static func parseProjectProperties(projectURL: URL) -> [ProjectPropertyItem] {
        guard let data = try? Data(contentsOf: projectURL),
              let jsonAny = try? JSONSerialization.jsonObject(with: data),
              let jsonObject = jsonAny as? [String: Any],
              let general = jsonObject["general"] as? [String: Any],
              let props = general["properties"] as? [String: Any] else {
            return []
        }

        var parsed: [ProjectPropertyItem] = []

        for (name, raw) in props {
            guard let dict = raw as? [String: Any] else {
                continue
            }

            let typeRaw = (dict["type"] as? String) ?? "group"
            let type = ProjectPropertyKind(rawValue: typeRaw.lowercased()) ?? .unknown
            let text = dict["text"] as? String ?? ""
            let order = dict["order"] as? Int ?? 0
            let condition: String? = {
                guard let raw = dict["condition"] as? String else { return nil }
                let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                return trimmed.isEmpty ? nil : trimmed
            }()
            let renderedText = text.contains("<") ? HTMLTextRenderer.shared.rendered(html: text) : nil

            let valueRaw = dict["value"]
            let boolValue: Bool = {
                if let boolValue = valueRaw as? Bool { return boolValue }
                if let numberValue = valueRaw as? NSNumber { return numberValue.intValue != 0 }
                if let stringValue = valueRaw as? String { return (stringValue as NSString).boolValue }
                return false
            }()
            let numberValue: Double = {
                if let numberValue = valueRaw as? NSNumber { return numberValue.doubleValue }
                if let stringValue = valueRaw as? String { return Double(stringValue) ?? 0 }
                return 0
            }()
            let stringValue: String = {
                if let stringValue = valueRaw as? String { return stringValue }
                if let numberValue = valueRaw as? NSNumber { return numberValue.stringValue }
                if let boolValue = valueRaw as? Bool { return boolValue ? "true" : "false" }
                return ""
            }()

            let minValue = (dict["min"] as? NSNumber)?.doubleValue ?? 0
            let maxValue = (dict["max"] as? NSNumber)?.doubleValue ?? 0
            let stepValue = (dict["step"] as? NSNumber)?.doubleValue ?? 0
            let options: [ProjectPropertyOption] = {
                guard let rawOptions = dict["options"] as? [[String: Any]] else { return [] }
                return rawOptions.compactMap { opt in
                    guard let label = opt["label"] as? String else { return nil }
                    let value: String
                    if let v = opt["value"] as? String { value = v }
                    else if let v = opt["value"] as? NSNumber { value = v.stringValue }
                    else { value = label }
                    return ProjectPropertyOption(label: label, value: value)
                }
            }()

            parsed.append(ProjectPropertyItem(id: name,
                                              name: name,
                                              text: text,
                                              renderedText: renderedText,
                                              kind: type,
                                              boolValue: boolValue,
                                              numberValue: numberValue,
                                              stringValue: stringValue,
                                              minValue: minValue,
                                              maxValue: maxValue,
                                              stepValue: stepValue,
                                              options: options,
                                              order: order,
                                              condition: condition,
                                              defaultBoolValue: boolValue,
                                              defaultNumberValue: numberValue,
                                              defaultStringValue: stringValue))
        }

        parsed.sort { lhs, rhs in
            if lhs.order == rhs.order {
                return lhs.name < rhs.name
            }
            return lhs.order < rhs.order
        }

        return parsed
    }
}
