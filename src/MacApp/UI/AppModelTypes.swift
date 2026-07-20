import Foundation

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
