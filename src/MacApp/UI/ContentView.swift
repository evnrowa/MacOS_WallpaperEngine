import SwiftUI
import AppKit

struct ContentView: View {
    @ObservedObject var model: AppViewModel

    var body: some View {
        NavigationSplitView(columnVisibility: .constant(model.sidebarCollapsed ? .detailOnly : .all)) {
            SidebarView(model: model)
                .navigationSplitViewColumnWidth(min: 200, ideal: 240, max: 280)
        } detail: {
            ContentAreaView(model: model)
        }
        .frame(minWidth: 900, minHeight: 600)
        .sheet(item: $model.activeSheet) { sheet in
            switch sheet {
            case .settings:
                SettingsSheet(model: model)
            case .detail(let item):
                WallpaperDetailSheet(model: model, item: item)
            case .wallpaperSettings(let item):
                WallpaperSettingsSheet(model: model, item: item)
            }
        }
    }
}

// MARK: - Sidebar

struct SidebarView: View {
    @ObservedObject var model: AppViewModel

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            SidebarHeader(model: model)
            SidebarCategoryList(model: model)
            Spacer()
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }
}

private struct SidebarHeader: View {
    @ObservedObject var model: AppViewModel

    var body: some View {
        HStack {
            Button(action: { model.sidebarCollapsed.toggle() }) {
                Image(systemName: "sidebar.left")
                    .font(.system(size: 14))
                    .foregroundColor(.secondary)
            }
            .buttonStyle(.plain)
            .padding(8)

            Spacer()
        }
        .padding(.horizontal, 8)
        .padding(.top, 8)
    }
}

private struct SidebarCategoryList: View {
    @ObservedObject var model: AppViewModel

    var body: some View {
        DisclosureGroup(isExpanded: .constant(true)) {
            VStack(alignment: .leading, spacing: 2) {
                ForEach(WallpaperType.allCases) { type in
                    let count = model.wallpapersByType[type] ?? 0
                    if count > 0 {
                        CategoryRow(
                            type: type,
                            count: count,
                            isSelected: model.selectedCategory == type
                        )
                        .onTapGesture {
                            model.selectedCategory = (model.selectedCategory == type) ? nil : type
                        }
                    }
                }
            }
            .padding(.leading, 8)
        } label: {
            HStack {
                Image(systemName: "square.and.arrow.down")
                    .font(.system(size: 12))
                Text("Imported (\(model.totalWallpaperCount))")
                    .font(.subheadline)
                    .fontWeight(.medium)
            }
            .foregroundColor(.primary)
        }
        .padding(.horizontal, 12)
        .padding(.top, 16)
    }
}

struct CategoryRow: View {
    let type: WallpaperType
    let count: Int
    let isSelected: Bool

    var body: some View {
        HStack {
            Image(systemName: type.iconName)
                .font(.system(size: 12))
                .foregroundColor(isSelected ? .white : .secondary)
                .frame(width: 20)

            Text(type.displayName)
                .font(.subheadline)
                .foregroundColor(isSelected ? .white : .primary)

            Spacer()

            Text("\(count)")
                .font(.caption)
                .foregroundColor(isSelected ? .white.opacity(0.8) : .secondary)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(
            RoundedRectangle(cornerRadius: 6)
                .fill(isSelected ? Color.accentColor : Color.clear)
        )
    }
}

// MARK: - Content Area

struct ContentAreaView: View {
    @ObservedObject var model: AppViewModel

    var body: some View {
        VStack(spacing: 0) {
            TopToolbar(model: model)
            Divider()
            WallpaperGridView(model: model)
        }
        .background(Color(nsColor: .controlBackgroundColor))
    }
}

struct TopToolbar: View {
    @ObservedObject var model: AppViewModel

    var body: some View {
        HStack(spacing: 16) {
            if model.sidebarCollapsed {
                Button(action: { model.sidebarCollapsed = false }) {
                    Image(systemName: "sidebar.left")
                        .font(.system(size: 14))
                }
                .buttonStyle(.plain)
            }

            Text("Wallpapers")
                .font(.title2)
                .fontWeight(.semibold)

            Spacer()

            Button(action: { model.importWallpapers() }) {
                Image(systemName: "folder.badge.plus")
                    .font(.system(size: 16))
            }
            .buttonStyle(.plain)
            .help("导入壁纸")

            Button(action: { model.toggleDebugOptions() }) {
                Image(systemName: "ladybug")
                    .font(.system(size: 16))
            }
            .buttonStyle(.plain)
            .help("调试")
            .foregroundColor(model.debugOptionsEnabled ? .accentColor : .primary)

            Button(action: { model.presentSettings() }) {
                Image(systemName: "gearshape")
                    .font(.system(size: 16))
            }
            .buttonStyle(.plain)
            .help("设置")

            SearchField(text: $model.searchText)
                .frame(width: 200)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(Color(nsColor: .windowBackgroundColor))
    }
}

private struct SearchField: View {
    @Binding var text: String

    var body: some View {
        HStack {
            Image(systemName: "magnifyingglass")
                .foregroundColor(.secondary)
            TextField("Search Wallpapers", text: $text)
                .textFieldStyle(.plain)
            if !text.isEmpty {
                Button(action: { text = "" }) {
                    Image(systemName: "xmark.circle.fill")
                        .foregroundColor(.secondary)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(
            RoundedRectangle(cornerRadius: 8)
                .fill(Color(nsColor: .controlBackgroundColor))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(Color(nsColor: .separatorColor), lineWidth: 1)
        )
    }
}

// MARK: - Wallpaper Grid

struct WallpaperGridView: View {
    @ObservedObject var model: AppViewModel

    private let columns = [
        GridItem(.adaptive(minimum: 280), spacing: 16)
    ]

    var body: some View {
        ScrollView {
            if model.filteredWallpapers.isEmpty {
                EmptyStateView(model: model)
            } else {
                LazyVGrid(columns: columns, spacing: 16) {
                    ForEach(model.filteredWallpapers) { item in
                        WallpaperCard(item: item, isApplied: model.appliedId == item.id)
                            .onTapGesture {
                                model.presentDetail(for: item)
                            }
                    }
                }
                .padding(16)
            }
        }
    }
}

private struct EmptyStateView: View {
    @ObservedObject var model: AppViewModel

    var body: some View {
        VStack(spacing: 16) {
            Image(systemName: "photo.on.rectangle.angled")
                .font(.system(size: 48))
                .foregroundColor(.secondary)
            Text(model.searchText.isEmpty ? "没有壁纸" : "没有匹配的壁纸")
                .font(.headline)
                .foregroundColor(.secondary)
            if model.searchText.isEmpty {
                Button("导入壁纸") {
                    model.importWallpapers()
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(.top, 100)
    }
}

// MARK: - Wallpaper Card

struct WallpaperCard: View {
    let item: WallpaperItem
    let isApplied: Bool

    var body: some View {
        VStack(spacing: 0) {
            ZStack(alignment: .bottomLeading) {
                thumbnail
                    .frame(height: 160)
                    .clipped()

                HStack(spacing: 4) {
                    Image(systemName: item.type.iconName)
                        .font(.system(size: 10))
                    Text(item.type.displayName)
                        .font(.caption2)
                        .fontWeight(.medium)
                }
                .foregroundColor(.white)
                .padding(.horizontal, 6)
                .padding(.vertical, 3)
                .background(
                    Capsule()
                        .fill(Color.black.opacity(0.6))
                )
                .padding(8)

                if isApplied {
                    HStack {
                        Spacer()
                        Image(systemName: "checkmark.circle.fill")
                            .font(.system(size: 20))
                            .foregroundColor(.green)
                            .padding(8)
                    }
                }
            }

            HStack {
                Text(item.title)
                    .font(.subheadline)
                    .fontWeight(.medium)
                    .lineLimit(1)
                    .truncationMode(.tail)
                Spacer()
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
            .background(Color(nsColor: .controlBackgroundColor))
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .cornerRadius(12)
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(isApplied ? Color.accentColor : Color(nsColor: .separatorColor), lineWidth: isApplied ? 2 : 1)
        )
        .shadow(color: .black.opacity(0.1), radius: 4, x: 0, y: 2)
    }

    private var thumbnail: some View {
        Group {
            if let url = item.previewURL, let image = NSImage(contentsOf: url) {
                Image(nsImage: image)
                    .resizable()
                    .scaledToFill()
            } else {
                ZStack {
                    Rectangle().fill(
                        LinearGradient(
                            colors: [Color.gray.opacity(0.3), Color.gray.opacity(0.1)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    Image(systemName: "photo")
                        .font(.system(size: 36))
                        .foregroundColor(.secondary)
                }
            }
        }
    }
}

// MARK: - Wallpaper Detail Sheet

struct WallpaperDetailSheet: View {
    @ObservedObject var model: AppViewModel
    let item: WallpaperItem

    var body: some View {
        VStack(spacing: 0) {
            SheetHeader(title: "Details", systemImage: "info.circle") {
                model.dismissSheet()
            }

            Divider()

            HStack(spacing: 0) {
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        if let url = item.previewURL, let image = NSImage(contentsOf: url) {
                            Image(nsImage: image)
                                .resizable()
                                .scaledToFit()
                                .frame(maxHeight: 200)
                                .cornerRadius(8)
                        }

                        HStack {
                            Image(systemName: item.type.iconName)
                                .foregroundColor(.secondary)
                            Text(item.title)
                                .font(.title3)
                                .fontWeight(.semibold)
                        }

                        HStack(spacing: 8) {
                            TypeBadge(text: item.type.displayName.uppercased())
                        }
                    }
                    .padding(16)
                }

                Divider()

                WallpaperSettingsPanel(model: model, item: item, autoPreviewOnAppear: false)
                    .frame(width: 360)
            }

            Divider()

            HStack(spacing: 12) {
                Button(action: {
                    model.preview(item)
                }) {
                    HStack {
                        Image(systemName: "eye")
                        Text("预览")
                    }
                }
                .buttonStyle(.bordered)

                Button(action: {
                    model.apply(item)
                    model.dismissSheet()
                }) {
                    HStack {
                        Image(systemName: "display")
                        Text("设为壁纸")
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(model.isApplying)

                Button(action: {
                    model.openInFinder(item)
                }) {
                    Image(systemName: "folder")
                }
                .buttonStyle(.bordered)
            }
            .padding(16)
        }
        .frame(width: 900, height: 600)
    }
}

private struct SheetHeader: View {
    let title: String
    let systemImage: String
    let onClose: () -> Void

    var body: some View {
        HStack {
            Image(systemName: systemImage)
                .foregroundColor(.secondary)
            Text(title)
                .font(.headline)
            Spacer()
            Button(action: onClose) {
                Image(systemName: "xmark")
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(.secondary)
            }
            .buttonStyle(.plain)
        }
        .padding(16)
    }
}

struct TypeBadge: View {
    let text: String

    var body: some View {
        Text(text)
            .font(.caption)
            .fontWeight(.medium)
            .foregroundColor(.white)
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
            .background(
                Capsule()
                    .fill(Color.gray)
            )
    }
}

// MARK: - Settings Sheet

/// Consistent, compact caption rendered under a setting control.
private struct SettingCaption: View {
    let lines: [String]
    let warning: Bool

    init(_ lines: [String], warning: Bool = false) {
        self.lines = lines
        self.warning = warning
    }

    init(_ line: String, warning: Bool = false) {
        self.init([line], warning: warning)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            ForEach(Array(lines.enumerated()), id: \.offset) { _, line in
                Text(line)
            }
        }
        .font(.caption)
        .foregroundColor(warning ? .orange : .secondary)
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private enum SettingsDestination: String, Hashable, CaseIterable {
    case generalDisplay
    case generalResources
    case performanceCore
    case performanceExperimental
    case privacyPermissions
    case advancedRenderer

    var title: String {
        switch self {
        case .generalDisplay: return "显示与帧率"
        case .generalResources: return "资源目录"
        case .performanceCore: return "基础优化"
        case .performanceExperimental: return "实验性"
        case .privacyPermissions: return "隐私权限"
        case .advancedRenderer: return "渲染诊断"
        }
    }

    var systemImage: String {
        switch self {
        case .generalDisplay: return "display"
        case .generalResources: return "folder"
        case .performanceCore: return "speedometer"
        case .performanceExperimental: return "flask"
        case .privacyPermissions: return "hand.raised"
        case .advancedRenderer: return "wrench.and.screwdriver"
        }
    }
}

private struct SettingsSidebar: View {
    @Binding var selection: SettingsDestination

    private let groups: [(String, [SettingsDestination])] = [
        ("常规", [.generalDisplay, .generalResources]),
        ("性能", [.performanceCore, .performanceExperimental]),
        ("权限", [.privacyPermissions]),
        ("高级", [.advancedRenderer]),
    ]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                ForEach(Array(groups.enumerated()), id: \.offset) { _, group in
                    VStack(alignment: .leading, spacing: 5) {
                        Text(group.0)
                            .font(.caption)
                            .fontWeight(.semibold)
                            .foregroundColor(.secondary)
                            .padding(.horizontal, 10)

                        ForEach(group.1, id: \.self) { destination in
                            Button {
                                selection = destination
                            } label: {
                                HStack(spacing: 9) {
                                    Image(systemName: destination.systemImage)
                                        .font(.system(size: 13, weight: .medium))
                                        .frame(width: 18)
                                    Text(destination.title)
                                        .font(.system(size: 13, weight: .medium))
                                    Spacer(minLength: 0)
                                }
                                .foregroundColor(selection == destination ? .accentColor : .primary)
                                .padding(.horizontal, 10)
                                .frame(height: 32)
                                .background(
                                    RoundedRectangle(cornerRadius: 7, style: .continuous)
                                        .fill(selection == destination
                                              ? Color.accentColor.opacity(0.14)
                                              : Color.clear)
                                )
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            }
            .padding(12)
        }
        .frame(width: 190)
        .background(Color(nsColor: .controlBackgroundColor).opacity(0.55))
    }
}

private struct SettingsInfoButton: View {
    let lines: [String]
    let warning: Bool
    @State private var isPresented = false
    @State private var isPinned = false

    init(_ lines: [String], warning: Bool = false) {
        self.lines = lines
        self.warning = warning
    }

    init(_ line: String, warning: Bool = false) {
        self.init([line], warning: warning)
    }

    var body: some View {
        Button {
            isPinned.toggle()
            isPresented = isPinned
        } label: {
            Image(systemName: warning ? "exclamationmark.circle" : "info.circle")
                .font(.system(size: 13, weight: .medium))
                .foregroundColor(warning ? .orange : .secondary)
                .frame(width: 22, height: 22)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { inside in
            guard !isPinned else { return }
            isPresented = inside
        }
        .popover(isPresented: $isPresented, arrowEdge: .trailing) {
            VStack(alignment: .leading, spacing: 9) {
                Label(warning ? "注意" : "说明",
                      systemImage: warning ? "exclamationmark.triangle.fill" : "info.circle.fill")
                    .font(.headline)
                    .foregroundColor(warning ? .orange : .accentColor)
                SettingCaption(lines, warning: warning)
            }
            .padding(14)
            .frame(width: 310, alignment: .leading)
        }
        .help("悬停查看说明；点击可保持展开")
        .onChange(of: isPresented) { visible in
            if !visible {
                isPinned = false
            }
        }
    }
}

private struct SettingsControlRow<Control: View>: View {
    let title: String
    let info: [String]?
    let warning: Bool
    let control: Control

    init(_ title: String,
         info: [String]? = nil,
         warning: Bool = false,
         @ViewBuilder control: () -> Control) {
        self.title = title
        self.info = info
        self.warning = warning
        self.control = control()
    }

    init(_ title: String,
         info: String,
         warning: Bool = false,
         @ViewBuilder control: () -> Control) {
        self.init(title, info: [info], warning: warning, control: control)
    }

    var body: some View {
        HStack(spacing: 12) {
            Text(title)
                .font(.body)
            Spacer(minLength: 18)
            control
            if let info {
                SettingsInfoButton(info, warning: warning)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 11)
    }
}

private struct SettingsCard<Content: View>: View {
    let title: String
    let badge: String?
    let content: Content

    init(_ title: String,
         badge: String? = nil,
         @ViewBuilder content: () -> Content) {
        self.title = title
        self.badge = badge
        self.content = content()
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Text(title)
                    .font(.subheadline)
                    .fontWeight(.semibold)
                if let badge {
                    Text(badge)
                        .font(.caption2)
                        .fontWeight(.semibold)
                        .foregroundColor(.orange)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(Color.orange.opacity(0.13)))
                }
                Spacer()
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 11)

            Divider()
            content
        }
        .background(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .fill(Color(nsColor: .controlBackgroundColor).opacity(0.72))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .stroke(Color.primary.opacity(0.08), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
    }
}

private struct SettingsExperimentalNotice: View {
    var body: some View {
        HStack(alignment: .top, spacing: 11) {
            Image(systemName: "flask.fill")
                .foregroundColor(.orange)
                .font(.system(size: 16, weight: .semibold))
                .frame(width: 22)
            VStack(alignment: .leading, spacing: 3) {
                Text("MetalFX 自动档默认启用")
                    .font(.subheadline)
                    .fontWeight(.semibold)
                Text("自动档只在完整链路确认更快时使用 0.75× 空域放大，否则保持原生渲染；其余实验性选项默认关闭。")
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(13)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(Color.orange.opacity(0.08))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .stroke(Color.orange.opacity(0.18), lineWidth: 1)
        )
    }
}

struct SettingsSheet: View {
    @ObservedObject var model: AppViewModel
    @State private var selection: SettingsDestination = .generalDisplay
    @State private var fpsDraft: Double = 60
    @State private var fpsEditing: Bool = false
    @State private var metalfxDraft: Double = 0.75
    @State private var metalfxEditing: Bool = false
    @State private var metalfxLastCommit: Date = .distantPast

    var body: some View {
        VStack(spacing: 0) {
            SheetHeader(title: "设置", systemImage: "gearshape") {
                model.dismissSheet()
            }

            Divider()
            HStack(spacing: 0) {
                SettingsSidebar(selection: $selection)
                Divider()
                selectedPage
            }
        }
        .frame(width: 860, height: 640)
        .onAppear {
            fpsDraft = model.maxFps
            metalfxDraft = model.metalfxPolicy == .automatic ? 0.75 : model.metalfxScale
            model.refreshPrivacyPermissions()
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            model.refreshPrivacyPermissions()
        }
        .onChange(of: model.maxFps) { newValue in
            if !fpsEditing {
                fpsDraft = newValue
            }
        }
        .onChange(of: model.metalfxScale) { newValue in
            if !metalfxEditing {
                metalfxDraft = model.metalfxPolicy == .automatic ? 0.75 : newValue
            }
        }
        .onChange(of: model.metalfxPolicy) { newValue in
            if !metalfxEditing {
                metalfxDraft = newValue == .automatic ? 0.75 : model.metalfxScale
            }
        }
        .onChange(of: metalfxDraft) { newValue in
            guard metalfxEditing else { return }
            let now = Date()
            if now.timeIntervalSince(metalfxLastCommit) >= 0.1 {
                metalfxLastCommit = now
                let rounded = roundedValue(newValue, step: 0.05)
                if rounded != model.metalfxScale {
                    model.metalfxScale = rounded
                    model.updateRenderOptions()
                }
            }
        }
    }

    @ViewBuilder
    private var selectedPage: some View {
        switch selection {
        case .generalDisplay:
            settingsPage(
                title: "显示与帧率",
                subtitle: "控制画面适配、抗锯齿与渲染节奏。") {
                SettingsCard("显示") {
                    SettingsControlRow("画面填充") {
                        Picker("", selection: $model.outputScalingMode) {
                            ForEach(OutputScalingMode.allCases) { mode in
                                Text(mode.displayName).tag(mode)
                            }
                        }
                        .labelsHidden()
                        .pickerStyle(.segmented)
                        .frame(width: 285)
                    }
                    .onChange(of: model.outputScalingMode) { _ in
                        model.updateRenderOptions()
                    }

                    Divider().padding(.leading, 16)

                    SettingsControlRow("抗锯齿") {
                        Picker("", selection: $model.antiAliasingMode) {
                            ForEach(AntiAliasingMode.allCases) { mode in
                                Text(mode.displayName).tag(mode)
                            }
                        }
                        .labelsHidden()
                        .pickerStyle(.segmented)
                        .frame(width: 285)
                    }
                    .onChange(of: model.antiAliasingMode) { _ in
                        model.updateRenderOptions()
                    }

                    Divider().padding(.leading, 16)

                    SettingsControlRow(
                        "Web 清晰度",
                        info: [
                            "提高未适配 Retina 的 WebGL/Canvas 壁纸内部画布尺寸，减少放大锯齿。",
                            "• 省电：0.5×，保持旧版低功耗行为",
                            "• 平衡：0.75×，默认兼顾边缘质量和 GPU 负载",
                            "• 原生：1.0×，按显示器物理像素渲染",
                            "• 仅影响 Web 壁纸，不改变 Scene/Video 渲染管线",
                        ]) {
                        Picker("", selection: $model.webRenderScale) {
                            ForEach(WebRenderScale.allCases) { scale in
                                Text(scale.displayName).tag(scale)
                            }
                        }
                        .labelsHidden()
                        .pickerStyle(.segmented)
                        .frame(width: 285)
                    }
                    .onChange(of: model.webRenderScale) { _ in
                        model.updateRenderOptions()
                    }
                }

                SettingsCard("帧率") {
                    FpsSliderRow(model: model,
                                 fpsDraft: $fpsDraft,
                                 fpsEditing: $fpsEditing)
                        .padding(16)

                    Divider().padding(.leading, 16)

                    AdaptiveFrameRateRow(model: model, targetFps: fpsDraft)
                }
            }

        case .generalResources:
            settingsPage(
                title: "资源目录",
                subtitle: "管理 Wallpaper Engine 公共资源的查找位置。") {
                SettingsCard("assets 目录") {
                    VStack(alignment: .leading, spacing: 12) {
                        HStack(spacing: 8) {
                            Image(systemName: model.assetsDirectoryIsValid
                                  ? "folder.fill" : "folder.badge.questionmark")
                                .foregroundColor(model.assetsDirectoryIsValid ? .accentColor : .orange)
                                .font(.system(size: 18))
                            VStack(alignment: .leading, spacing: 3) {
                                Text(model.assetsDirectoryURL == nil ? "自动查找" : "自定义目录")
                                    .fontWeight(.medium)
                                Text(model.assetsDirectoryDisplayText)
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                                    .lineLimit(3)
                                    .truncationMode(.middle)
                                    .textSelection(.enabled)
                            }
                            Spacer(minLength: 12)
                            Button("选择…") {
                                model.chooseAssetsDirectory()
                            }
                            .buttonStyle(.borderedProminent)

                            if model.assetsDirectoryURL != nil {
                                Button("恢复自动") {
                                    model.clearAssetsDirectory()
                                }
                                .buttonStyle(.bordered)
                            }
                        }

                        if !model.assetsDirectoryIsValid {
                            Label("当前目录不存在，请重新选择。", systemImage: "exclamationmark.triangle.fill")
                                .font(.caption)
                                .foregroundColor(.orange)
                        }
                    }
                    .padding(16)
                }
            }

        case .performanceCore:
            settingsPage(
                title: "基础优化",
                subtitle: "适合日常使用的稳定性能与画质选项。") {
                SettingsCard("渲染策略") {
                    SettingsControlRow(
                        "静态图层缓存",
                        info: [
                            "静止图层只渲染一次并重复使用，可降低功耗与发热。",
                            "• 背景、装饰、静态树木等会被缓存",
                            "• 时间、鼠标、视差或脚本驱动的图层会自动保持逐帧渲染",
                        ]) {
                        Toggle("", isOn: $model.aggressiveOptimizationEnabled)
                            .labelsHidden()
                            .toggleStyle(.switch)
                    }
                    .onChange(of: model.aggressiveOptimizationEnabled) { _ in
                        model.updateRenderOptions()
                    }
                }

                SettingsCard("效果画质") {
                    SettingsControlRow(
                        "内部渲染分辨率",
                        info: [
                            "降低特效与光效的内部渲染分辨率，换取更低的功耗与发热。",
                            "• 自动：短暂比较高/中画质，仅在确认更快时使用中画质",
                            "• 高：全分辨率；中：0.75×；低：0.5×",
                            "• 精细遮罩图层不会被此选项隐式降采样",
                        ]) {
                        Picker("", selection: $model.dynamicDistortionQuality) {
                            ForEach(DynamicDistortionQuality.allCases) { mode in
                                Text(mode.displayName).tag(mode)
                            }
                        }
                        .labelsHidden()
                        .pickerStyle(.segmented)
                        .frame(width: 300)
                    }
                    .onChange(of: model.dynamicDistortionQuality) { _ in
                        model.updateRenderOptions()
                    }
                }
            }

        case .performanceExperimental:
            settingsPage(
                title: "实验性",
                subtitle: "MetalFX 自动档默认启用，其余高级性能路径保持关闭。") {
                SettingsExperimentalNotice()

                SettingsCard("MetalFX", badge: "实验性") {
                    SettingsControlRow(
                        "渲染策略",
                        info: [
                            "• 自动：比较完整原生链路与 0.75× 空域放大，仅在确认更快时启用 MetalFX",
                            "• 原生：始终按显示分辨率渲染，不运行 MetalFX",
                            "• 空域 / 时域：按下方手动倍率渲染并放大",
                            "• 时域模式依赖运动信息，透明和粒子内容可能产生重影",
                        ],
                        warning: true) {
                        Picker("", selection: $model.metalfxPolicy) {
                            ForEach(MetalFXPolicy.allCases) { policy in
                                Text(policy.displayName).tag(policy)
                            }
                        }
                        .labelsHidden()
                        .pickerStyle(.segmented)
                        .frame(width: 320)
                    }
                    .onChange(of: model.metalfxPolicy) { _ in
                        model.applyMetalFXPolicySelection()
                    }

                    Divider().padding(.leading, 16)

                    SettingsControlRow(
                        "内部倍率",
                        info: "数值越低，GPU 像素负载通常越小，但上采样痕迹也更容易出现。") {
                        HStack(spacing: 9) {
                            Slider(value: $metalfxDraft,
                                   in: 0.5...1.0,
                                   step: 0.05,
                                   onEditingChanged: commitMetalFXScale)
                                .frame(width: 170)
                            Text(String(format: "%.2f", metalfxDraft))
                                .foregroundColor(.secondary)
                                .monospacedDigit()
                                .frame(width: 38, alignment: .trailing)
                        }
                        .disabled(!model.metalfxPolicy.usesManualScale || model.dynamicResolutionEnabled)
                    }

                    Divider().padding(.leading, 16)

                    SettingsControlRow(
                        "动态分辨率",
                        info: [
                            "根据实时负载自动升降内部分辨率，再超分回原生分辨率。",
                            "• 开启后接管内部倍率",
                            "• 不能与帧插值同时使用",
                        ],
                        warning: true) {
                        Toggle("", isOn: $model.dynamicResolutionEnabled)
                            .labelsHidden()
                            .toggleStyle(.switch)
                            .disabled(!model.metalfxPolicy.usesManualScale)
                    }
                    .onChange(of: model.dynamicResolutionEnabled) { _ in
                        model.updateRenderOptions()
                    }

                    Divider().padding(.leading, 16)

                    SettingsControlRow(
                        "文字层超采样",
                        info: [
                            "文字 backing texture 与本地后处理按当前缩放倍率超采样。",
                            "• 图层仍按原顺序回贴，不改变遮挡关系",
                        ]) {
                        Toggle("", isOn: $model.textSupersamplingEnabled)
                            .labelsHidden()
                            .toggleStyle(.switch)
                            .disabled(!(model.metalfxPolicy.mayUpscale || model.dynamicResolutionEnabled))
                    }
                    .onChange(of: model.textSupersamplingEnabled) { _ in
                        model.updateRenderOptions()
                    }

                    Divider().padding(.leading, 16)

                    SettingsControlRow(
                        "着色器运动向量",
                        info: "为支持的着色器效果生成运动向量，供时域 MetalFX 使用；不支持的路径会重置历史。",
                        warning: true) {
                        Toggle("", isOn: $model.shaderMotionInjectionEnabled)
                            .labelsHidden()
                            .toggleStyle(.switch)
                            .disabled(model.metalfxPolicy != .temporal)
                    }
                    .onChange(of: model.shaderMotionInjectionEnabled) { _ in
                        model.updateRenderOptions()
                    }

                    if model.frameInterpolationAvailable {
                        Divider().padding(.leading, 16)

                        SettingsControlRow(
                            "帧插值",
                            info: frameInterpolationInfo,
                            warning: true) {
                            Toggle("", isOn: $model.frameInterpolationEnabled)
                                .labelsHidden()
                                .toggleStyle(.switch)
                                .disabled(model.currentSceneHasVideo || model.metalfxPolicy == .automatic)
                        }
                        .onChange(of: model.frameInterpolationEnabled) { _ in
                            model.updateRenderOptions()
                        }
                    }
                }

                SettingsCard("特效优化", badge: "有损") {
                    SettingsControlRow(
                        "精细遮罩特效",
                        info: [
                            "仅降低通过严格结构验证的模糊特效内部，遮罩边缘仍以全分辨率重建。",
                            "• 平衡：内部 0.75×；性能：内部 0.5×",
                            "• 属于有损优化；不支持的效果会自动回退到原路径",
                        ],
                        warning: true) {
                        Picker("", selection: $model.maskBoundaryReconstructionQuality) {
                            ForEach(MaskBoundaryReconstructionQuality.allCases) { mode in
                                Text(mode.displayName).tag(mode)
                            }
                        }
                        .labelsHidden()
                        .pickerStyle(.segmented)
                        .frame(width: 245)
                    }
                    .onChange(of: model.maskBoundaryReconstructionQuality) { _ in
                        model.updateRenderOptions()
                    }

                    Divider().padding(.leading, 16)

                    SettingsControlRow(
                        "Godrays 采样合并",
                        info: [
                            "合并光束着色器的相邻采样，减少纹理读取。",
                            "• 与原版可能存在极轻微的光束差异",
                        ],
                        warning: true) {
                        Toggle("", isOn: $model.godraysSamplePairingEnabled)
                            .labelsHidden()
                            .toggleStyle(.switch)
                    }
                    .onChange(of: model.godraysSamplePairingEnabled) { _ in
                        model.updateRenderOptions()
                    }
                }

                SettingsCard("区域优化", badge: "实验性") {
                    SettingsControlRow(
                        "最终效果 ROI",
                        info: [
                            "只在最终特效真正覆盖的区域运行重负载着色器。",
                            "• 接近无损，但鼠标、音频或瞬间扩散的效果仍需观察",
                        ],
                        warning: true) {
                        Toggle("", isOn: $model.deferredFinalRoiEnabled)
                            .labelsHidden()
                            .toggleStyle(.switch)
                    }
                    .onChange(of: model.deferredFinalRoiEnabled) { _ in
                        model.updateRenderOptions()
                    }
                }
            }

        case .privacyPermissions:
            settingsPage(
                title: "隐私权限",
                subtitle: "查看系统授权状态，并跳转到对应的 macOS 设置。") {
                SettingsCard("系统权限") {
                    PrivacyPermissionsSection(model: model)
                }
            }

        case .advancedRenderer:
            settingsPage(
                title: "渲染诊断",
                subtitle: "稳定的底层优化开关；通常不需要修改。") {
                SettingsCard("资源生命周期") {
                    SettingsControlRow(
                        "按需创建图层中间缓冲",
                        info: "默认开启。直接绘制或没有特效的图层不会提前创建未使用的 ping-pong 缓冲。") {
                        Toggle("", isOn: $model.lazyImagePingRtsEnabled)
                            .labelsHidden()
                            .toggleStyle(.switch)
                    }
                    .onChange(of: model.lazyImagePingRtsEnabled) { _ in
                        model.updateRenderOptions()
                    }
                }

                SettingsCard("Render pass") {
                    SettingsControlRow(
                        "首写初始化优化",
                        info: "默认开启。完整覆盖目标的首个 pass 使用 DontCare，避免不必要的 tile 清理；画面不应发生变化。") {
                        Toggle("", isOn: $model.loadActionDontCareEnabled)
                            .labelsHidden()
                            .toggleStyle(.switch)
                    }
                    .onChange(of: model.loadActionDontCareEnabled) { _ in
                        model.updateRenderOptions()
                    }
                }
            }
        }
    }

    private var frameInterpolationInfo: [String] {
        var lines = [
            "在真实渲染帧之间生成中间帧，可降低给定显示帧率下的场景渲染次数。",
            "• 透明、粒子和复杂特效可能产生重影，默认关闭",
        ]
        if model.currentSceneHasVideo {
            lines.append("• 当前壁纸含视频组件，已自动禁用")
        }
        if model.metalfxPolicy == .automatic {
            lines.append("• MetalFX 自动档下已禁用")
        }
        return lines
    }

    private func commitMetalFXScale(_ editing: Bool) {
        metalfxEditing = editing
        if !editing {
            guard model.metalfxPolicy.usesManualScale,
                  !model.dynamicResolutionEnabled else {
                metalfxDraft = model.metalfxPolicy == .automatic ? 0.75 : model.metalfxScale
                return
            }
            let rounded = roundedValue(metalfxDraft, step: 0.05)
            metalfxDraft = rounded
            if rounded != model.metalfxScale {
                model.metalfxScale = rounded
                model.updateRenderOptions()
            }
        }
    }

    private func settingsPage<Content: View>(
        title: String,
        subtitle: String,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 4) {
                Text(title)
                    .font(.title2)
                    .fontWeight(.semibold)
                Text(subtitle)
                    .font(.subheadline)
                    .foregroundColor(.secondary)
            }
            .padding(.horizontal, 24)
            .padding(.top, 20)
            .padding(.bottom, 16)

            ScrollView {
                VStack(spacing: 14) {
                    content()
                }
                .padding(.horizontal, 24)
                .padding(.bottom, 24)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color(nsColor: .windowBackgroundColor))
    }
}

private struct PrivacyPermissionsSection: View {
    @ObservedObject var model: AppViewModel

    var body: some View {
        VStack(spacing: 0) {
            ForEach(Array(model.privacyPermissions.enumerated()), id: \.element.id) { index, permission in
                PrivacyPermissionRow(permission: permission) {
                    model.requestPrivacyPermission(permission.id)
                }
                if index < model.privacyPermissions.count - 1 {
                    Divider().padding(.leading, 52)
                }
            }
        }
    }
}

private struct PrivacyPermissionRow: View {
    let permission: PrivacyPermissionItem
    let requestAuthorization: () -> Void

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: permission.systemImage)
                .font(.system(size: 16, weight: .semibold))
                .foregroundColor(statusColor)
                .frame(width: 22, height: 24)

            HStack(spacing: 4) {
                Text(permission.title)
                    .font(.body)
                SettingsInfoButton(permission.detail)
            }

            Spacer(minLength: 12)

            VStack(alignment: .trailing, spacing: 6) {
                PermissionStatusLabel(state: permission.state)
                if let actionTitle = permission.state.actionTitle {
                    Button(action: requestAuthorization) {
                        Label(actionTitle, systemImage: "arrow.up.forward.app")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            }
            .frame(minWidth: 92, alignment: .trailing)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 11)
    }

    private var statusColor: Color {
        switch permission.state {
        case .authorized: return .green
        case .needsAuthorization: return .orange
        case .denied: return .red
        case .unavailable: return .secondary
        }
    }
}

private struct PermissionStatusLabel: View {
    let state: PrivacyPermissionState

    var body: some View {
        Label(state.displayName, systemImage: systemImage)
            .font(.caption)
            .fontWeight(.semibold)
            .foregroundColor(color)
    }

    private var systemImage: String {
        switch state {
        case .authorized: return "checkmark.circle.fill"
        case .needsAuthorization: return "exclamationmark.circle.fill"
        case .denied: return "xmark.circle.fill"
        case .unavailable: return "minus.circle.fill"
        }
    }

    private var color: Color {
        switch state {
        case .authorized: return .green
        case .needsAuthorization: return .orange
        case .denied: return .red
        case .unavailable: return .secondary
        }
    }
}

private struct FpsSliderRow: View {
    @ObservedObject var model: AppViewModel
    @Binding var fpsDraft: Double
    @Binding var fpsEditing: Bool
    @State private var lastCommit: Date = .distantPast

    // When FI is active, the actual GPU render rate is fpsDraft / 2
    // (every second tick is a synthesized frame).  Show the real-
    // render rate inline so users understand the cost of maxFps being
    // too low under FI, and get a visible "cap 30 → render 15" signal
    // that guides them to >=60.
    private var fpsCaption: String {
        let target = Double(Int(fpsDraft.rounded()))
        var details: [String] = []
        if model.adaptiveFrameRateEnabled && target >= 60.0 {
            details.append("idle \(fpsDisplayText(target / 2.0))")
        }
        if model.frameInterpolationEnabled && model.frameInterpolationAvailable && !model.currentSceneHasVideo {
            details.append("FI 实渲 \(fpsDisplayText(target / 2.0)) fps")
        }
        let configured = fpsDisplayText(target)
        return details.isEmpty ? configured : "\(configured)   （\(details.joined(separator: " · "))）"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("最高帧率")
                Spacer()
                Text(fpsCaption)
                    .foregroundColor(.secondary)
                    .monospacedDigit()
            }
            Slider(value: $fpsDraft, in: 15...120, onEditingChanged: { editing in
                fpsEditing = editing
                if !editing {
                    let rounded = Double(Int(fpsDraft.rounded()))
                    fpsDraft = rounded
                    if rounded != model.maxFps {
                        model.maxFps = rounded
                        model.updateRenderOptions()
                    }
                }
            })
        }
        .onChange(of: fpsDraft) { newValue in
            guard fpsEditing else { return }
            let now = Date()
            if now.timeIntervalSince(lastCommit) >= 0.1 {
                lastCommit = now
                let rounded = Double(Int(newValue.rounded()))
                if rounded != model.maxFps {
                    model.maxFps = rounded
                    model.updateRenderOptions()
                }
            }
        }
    }
}

private struct AdaptiveFrameRateRow: View {
    @ObservedObject var model: AppViewModel
    let targetFps: Double

    private var roundedTarget: Double {
        Double(Int(targetFps.rounded()))
    }

    private var caption: [String] {
        guard roundedTarget >= 60.0 else {
            return ["仅当目标帧率至少为 60 fps 时生效；当前帧率不会触发自适应。"]
        }

        let idleFps = roundedTarget / 2.0
        var lines = [
            "连续 3 秒没有用户交互后，上限从 \(fpsDisplayText(roundedTarget)) 降至 \(fpsDisplayText(idleFps)) fps；交互后立即恢复。",
            "• 只降低帧率上限，不会改写上方配置，也不影响暂停与窗口遮挡策略",
        ]
        if model.frameInterpolationEnabled && model.frameInterpolationAvailable && !model.currentSceneHasVideo {
            lines.append("• 帧插值开启时，idle 阶段真实场景渲染约 \(fpsDisplayText(idleFps / 2.0)) fps")
        }
        return lines
    }

    var body: some View {
        SettingsControlRow(
            "自适应帧率",
            info: caption,
            warning: roundedTarget < 60.0) {
            Toggle("", isOn: $model.adaptiveFrameRateEnabled)
                .labelsHidden()
                .onChange(of: model.adaptiveFrameRateEnabled) { _ in
                    model.updateRenderOptions()
                }
                .toggleStyle(.switch)
        }
    }
}

private func fpsDisplayText(_ value: Double) -> String {
    let rounded = value.rounded()
    if abs(value - rounded) < 0.0001 {
        return String(Int(rounded))
    }
    return String(format: "%.1f", value)
}

// MARK: - Wallpaper Settings Sheet

struct WallpaperSettingsSheet: View {
    @ObservedObject var model: AppViewModel
    let item: WallpaperItem

    var body: some View {
        VStack(spacing: 0) {
            SheetHeader(title: "壁纸设置", systemImage: "slider.horizontal.3") {
                model.dismissSheet()
            }

            Divider()

            WallpaperSettingsPanel(model: model, item: item, autoPreviewOnAppear: true)
        }
        .frame(width: 560, height: 660)
    }
}

private struct WallpaperSettingsPanel: View {
    @ObservedObject var model: AppViewModel
    let item: WallpaperItem
    let autoPreviewOnAppear: Bool
    @State private var searchText: String = ""
    @State private var showOnlyModified: Bool = false

    private var hasSettings: Bool {
        (model.previewId == item.id) || (model.appliedId == item.id)
    }

    private var isLoadingThisItem: Bool {
        model.isPreviewing && model.previewingId == item.id
    }

    private var usePreview: Bool {
        (model.previewId == item.id) && (model.appliedId != item.id)
    }

    // Lookup used by condition evaluation: every property by name, with its current value.
    private var valueLookup: [String: ProjectPropertyItem] {
        Dictionary(model.properties.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
    }

    // Properties whose `condition` currently evaluates true (or have no condition).
    private var visibleProperties: [ProjectPropertyItem] {
        let lookup = valueLookup
        return model.properties.filter { PropertyCondition.isVisible($0.condition, values: lookup) }
    }

    private var anyModified: Bool {
        model.properties.contains { $0.isModified }
    }

    private var modifiedCount: Int {
        model.properties.filter { $0.isModified }.count
    }

    private var visibleActionableCount: Int {
        visibleProperties.filter { $0.kind != .group && $0.kind != .text && $0.kind != .unknown }.count
    }

    // Group the visible, search-filtered properties into sections delimited by `group`
    // headers (Wallpaper Engine authors these as section titles).
    private struct SettingsSection: Identifiable {
        let id: String
        let header: ProjectPropertyItem?
        let items: [ProjectPropertyItem]
    }

    private var sections: [SettingsSection] {
        let query = searchText.trimmingCharacters(in: .whitespaces).lowercased()
        var result: [SettingsSection] = []
        var header: ProjectPropertyItem? = nil
        var items: [ProjectPropertyItem] = []
        func flush() {
            if !items.isEmpty {
                result.append(SettingsSection(id: header?.id ?? "section-\(result.count)", header: header, items: items))
            }
        }
        func matches(_ prop: ProjectPropertyItem) -> Bool {
            if showOnlyModified && !prop.isModified { return false }
            guard !query.isEmpty else { return true }
            let label = (prop.text.isEmpty ? prop.name : prop.text).lowercased()
            return label.contains(query) || prop.name.lowercased().contains(query)
        }
        for prop in visibleProperties {
            if prop.kind == .group {
                flush()
                header = prop
                items = []
            } else if matches(prop) {
                items.append(prop)
            }
        }
        flush()
        return result
    }

    private var filteredActionableCount: Int {
        sections.reduce(0) { $0 + $1.items.filter { $0.kind != .text && $0.kind != .unknown }.count }
    }

    var body: some View {
        VStack(spacing: 0) {
            if autoPreviewOnAppear {
                wallpaperSummary
                Divider()
            }

            propertiesToolbar
            Divider()

            ScrollView {
                LazyVStack(alignment: .leading, spacing: 14) {
                    if model.debugOptionsEnabled {
                        componentSection
                    }

                    if model.properties.isEmpty {
                        if !hasSettings {
                            loadingOrPromptView
                        } else {
                            WallpaperSettingsEmptyState(
                                systemImage: "slider.horizontal.below.rectangle",
                                title: "没有项目设置",
                                detail: "这个壁纸没有提供可调整的项目属性。")
                        }
                    } else if sections.isEmpty {
                        filteredEmptyView
                    } else {
                        ForEach(sections) { section in
                            sectionView(section)
                        }
                    }
                }
                .padding(14)
            }
            .background(Color(nsColor: .controlBackgroundColor).opacity(0.28))
        }
        .onAppear {
            if autoPreviewOnAppear && !hasSettings && !isLoadingThisItem {
                model.preview(item)
            }
        }
        .onChange(of: anyModified) { modified in
            if !modified {
                showOnlyModified = false
            }
        }
    }

    private var wallpaperSummary: some View {
        HStack(spacing: 13) {
            wallpaperThumbnail
                .frame(width: 58, height: 58)
                .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 9, style: .continuous)
                        .stroke(Color.primary.opacity(0.09), lineWidth: 1)
                )

            VStack(alignment: .leading, spacing: 5) {
                Text(item.title)
                    .font(.headline)
                    .lineLimit(1)
                    .truncationMode(.tail)

                HStack(spacing: 6) {
                    Label(item.type.displayName, systemImage: item.type.iconName)
                        .font(.caption)
                        .foregroundColor(.secondary)
                    Text("·")
                        .foregroundColor(.secondary.opacity(0.5))
                    Text(settingsTargetText)
                        .font(.caption)
                        .fontWeight(.medium)
                        .foregroundColor(settingsTargetColor)
                }
            }

            Spacer(minLength: 8)

            if isLoadingThisItem {
                ProgressView()
                    .controlSize(.small)
                    .help("正在加载壁纸预览")
            } else if hasSettings {
                Image(systemName: "checkmark.circle.fill")
                    .foregroundColor(.green)
                    .font(.system(size: 16, weight: .semibold))
                    .help("设置已连接到当前壁纸")
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 13)
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private var wallpaperThumbnail: some View {
        Group {
            if let url = item.previewURL, let image = NSImage(contentsOf: url) {
                Image(nsImage: image)
                    .resizable()
                    .scaledToFill()
            } else {
                ZStack {
                    LinearGradient(
                        colors: [Color.accentColor.opacity(0.22), Color.secondary.opacity(0.08)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing)
                    Image(systemName: item.type.iconName)
                        .font(.system(size: 20, weight: .medium))
                        .foregroundColor(.secondary)
                }
            }
        }
    }

    private var settingsTargetText: String {
        if usePreview { return "预览设置" }
        if model.appliedId == item.id { return "当前壁纸" }
        return "尚未加载"
    }

    private var settingsTargetColor: Color {
        hasSettings ? .accentColor : .secondary
    }

    private var componentSection: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Label("组件渲染", systemImage: "square.3.layers.3d")
                    .font(.subheadline.weight(.semibold))
                if !model.components.isEmpty {
                    Text("\(model.components.count)")
                        .font(.caption2.weight(.semibold))
                        .foregroundColor(.secondary)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(Color.secondary.opacity(0.12)))
                }
                Spacer()
                Text("调试")
                    .font(.caption2.weight(.semibold))
                    .foregroundColor(.orange)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 11)

            Divider()

            if !hasSettings {
                loadingOrPromptView
                    .padding(.vertical, 6)
            } else if model.components.isEmpty {
                Text("未检测到可切换的组件")
                    .font(.callout)
                    .foregroundColor(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(14)
            } else {
                ForEach(Array(model.components.enumerated()), id: \.element.id) { index, component in
                    HStack(spacing: 10) {
                        Text(component.name)
                            .font(.callout)
                            .lineLimit(1)
                        Spacer()
                        Toggle("", isOn: Binding(get: {
                            component.visible
                        }, set: { newValue in
                            model.toggleComponent(component, visible: newValue, preview: usePreview)
                        }))
                        .labelsHidden()
                        .toggleStyle(.switch)
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 9)

                    if index < model.components.count - 1 {
                        Divider().padding(.leading, 14)
                    }
                }
            }
        }
        .background(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .fill(Color(nsColor: .controlBackgroundColor).opacity(0.78))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .stroke(Color.primary.opacity(0.08), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
    }

    private var propertiesToolbar: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 7) {
                Text("项目设置")
                    .font(.headline)

                if !model.properties.isEmpty {
                    Text("\(visibleActionableCount) 项")
                        .font(.caption)
                        .foregroundColor(.secondary)
                }

                if modifiedCount > 0 {
                    Text("\(modifiedCount) 项已修改")
                        .font(.caption2.weight(.semibold))
                        .foregroundColor(.orange)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(Capsule().fill(Color.orange.opacity(0.12)))
                }

                Spacer()

                if anyModified {
                    Button {
                        showOnlyModified.toggle()
                    } label: {
                        Image(systemName: showOnlyModified
                              ? "line.3.horizontal.decrease.circle.fill"
                              : "line.3.horizontal.decrease.circle")
                            .foregroundColor(showOnlyModified ? .accentColor : .secondary)
                    }
                    .buttonStyle(.plain)
                    .help(showOnlyModified ? "显示全部设置" : "仅显示已修改的设置")

                    Button {
                        model.resetAllProperties(preview: usePreview)
                    } label: {
                        Label("全部恢复", systemImage: "arrow.counterclockwise")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .help("将所有已修改的设置恢复为壁纸默认值")
                }
            }

            if visibleActionableCount > 6 {
                HStack(spacing: 7) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundColor(.secondary)
                    TextField("搜索设置", text: $searchText)
                        .textFieldStyle(.plain)
                    if !searchText.isEmpty {
                        Button {
                            searchText = ""
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundColor(.secondary)
                        }
                        .buttonStyle(.plain)
                        .help("清除搜索")
                    }
                    if !searchText.isEmpty || showOnlyModified {
                        Text("\(filteredActionableCount) 个结果")
                            .font(.caption)
                            .foregroundColor(.secondary)
                    }
                }
                .padding(.horizontal, 9)
                .frame(height: 30)
                .background(
                    RoundedRectangle(cornerRadius: 7, style: .continuous)
                        .fill(Color(nsColor: .controlBackgroundColor).opacity(0.78))
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 7, style: .continuous)
                        .stroke(Color.primary.opacity(0.09), lineWidth: 1)
                )
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(Color(nsColor: .windowBackgroundColor))
    }

    @ViewBuilder
    private func sectionView(_ section: SettingsSection) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            if let header = section.header {
                HStack {
                    HTMLText(html: header.text.isEmpty ? header.name : header.text,
                             attributed: header.renderedText)
                        .font(.subheadline.weight(.semibold))
                    Spacer()
                    Text("\(section.items.filter { $0.kind != .text && $0.kind != .unknown }.count)")
                        .font(.caption2.weight(.semibold))
                        .foregroundColor(.secondary)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)

                Divider()
            }

            ForEach(Array(section.items.enumerated()), id: \.element.id) { index, prop in
                propertyRow(prop: prop, preview: usePreview)
                    .padding(.horizontal, 14)
                    .padding(.vertical, prop.kind == .text ? 9 : 10)

                if index < section.items.count - 1 {
                    Divider().padding(.leading, 14)
                }
            }
        }
        .background(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .fill(Color(nsColor: .controlBackgroundColor).opacity(0.78))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .stroke(Color.primary.opacity(0.08), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
    }

    private var filteredEmptyView: some View {
        WallpaperSettingsEmptyState(
            systemImage: showOnlyModified ? "arrow.counterclockwise.circle" : "magnifyingglass",
            title: showOnlyModified ? "没有已修改的设置" : "没有匹配的设置",
            detail: showOnlyModified
                ? "当前筛选范围内的设置都保持默认值。"
                : "没有找到与“\(searchText)”匹配的项目设置。",
            actionTitle: "清除筛选") {
                searchText = ""
                showOnlyModified = false
            }
    }

    @ViewBuilder
    private var loadingOrPromptView: some View {
        if isLoadingThisItem {
            VStack(spacing: 11) {
                ProgressView()
                    .controlSize(.small)
                Text("正在加载壁纸设置…")
                    .font(.callout.weight(.medium))
                Text("预览准备完成后，调整会立即显示在壁纸上。")
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 34)
        } else {
            WallpaperSettingsEmptyState(
                systemImage: "play.rectangle",
                title: "先加载壁纸预览",
                detail: "预览加载后，这里的修改会实时应用到画面。",
                actionTitle: "加载预览") {
                    model.preview(item)
            }
        }
    }
}

private struct WallpaperSettingsEmptyState: View {
    let systemImage: String
    let title: String
    let detail: String
    let actionTitle: String?
    let action: (() -> Void)?

    init(systemImage: String,
         title: String,
         detail: String,
         actionTitle: String? = nil,
         action: (() -> Void)? = nil) {
        self.systemImage = systemImage
        self.title = title
        self.detail = detail
        self.actionTitle = actionTitle
        self.action = action
    }

    var body: some View {
        VStack(spacing: 9) {
            Image(systemName: systemImage)
                .font(.system(size: 25, weight: .medium))
                .foregroundColor(.secondary)
                .frame(width: 42, height: 42)
                .background(Circle().fill(Color.secondary.opacity(0.09)))

            Text(title)
                .font(.callout.weight(.semibold))

            Text(detail)
                .font(.caption)
                .foregroundColor(.secondary)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)

            if let actionTitle, let action {
                Button(actionTitle, action: action)
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .padding(.top, 2)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 24)
        .padding(.vertical, 34)
    }
}

private extension WallpaperSettingsPanel {
    @ViewBuilder
    func resetButton(for prop: ProjectPropertyItem, preview: Bool) -> some View {
        if prop.isModified {
            Button {
                model.resetProperty(prop, preview: preview)
            } label: {
                Image(systemName: "arrow.counterclockwise")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundColor(.orange)
                    .frame(width: 23, height: 23)
                    .background(Circle().fill(Color.orange.opacity(0.11)))
            }
            .buttonStyle(.plain)
            .help("恢复“\(prop.text.isEmpty ? prop.name : prop.text)”的默认值")
        }
    }

    @ViewBuilder
    func propertyRow(prop: ProjectPropertyItem, preview: Bool) -> some View {
        let labelHTML = prop.text.isEmpty ? prop.name : prop.text
        switch prop.kind {
        case .group:
            HTMLText(html: labelHTML, attributed: prop.renderedText)
                .font(.headline)
        case .text:
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "info.circle")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundColor(.secondary)
                    .padding(.top, 2)
                HTMLText(html: labelHTML, attributed: prop.renderedText)
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
        case .bool:
            HStack(spacing: 10) {
                HTMLText(html: labelHTML, attributed: prop.renderedText)
                    .font(.callout)
                Spacer(minLength: 12)
                resetButton(for: prop, preview: preview)
                Toggle("", isOn: Binding(get: {
                    prop.boolValue
                }, set: { newValue in
                    model.updateProperty(prop, boolValue: newValue, preview: preview)
                }))
                .labelsHidden()
                .toggleStyle(.switch)
            }
        case .slider:
            SliderPropertyRow(model: model, prop: prop, preview: preview, labelHTML: labelHTML)
        case .combo:
            HStack(spacing: 10) {
                HTMLText(html: labelHTML, attributed: prop.renderedText)
                    .font(.callout)
                Spacer(minLength: 12)
                resetButton(for: prop, preview: preview)
                if prop.options.isEmpty {
                    TextField("", text: Binding(get: {
                        prop.stringValue
                    }, set: { newValue in
                        model.updateProperty(prop, stringValue: newValue, preview: preview)
                    }))
                    .textFieldStyle(.roundedBorder)
                    .frame(minWidth: 140, idealWidth: 185, maxWidth: 205)
                } else {
                    Picker("", selection: Binding(get: {
                        prop.stringValue
                    }, set: { newValue in
                        model.updateProperty(prop, stringValue: newValue, preview: preview)
                    })) {
                        ForEach(prop.options) { opt in
                            Text(opt.label).tag(opt.value)
                        }
                    }
                    .labelsHidden()
                    .frame(minWidth: 140, idealWidth: 185, maxWidth: 205)
                }
            }
        case .color:
            HStack(spacing: 10) {
                HTMLText(html: labelHTML, attributed: prop.renderedText)
                    .font(.callout)
                Spacer(minLength: 12)
                resetButton(for: prop, preview: preview)
                ColorPicker("", selection: Binding(get: {
                    colorFromString(prop.stringValue)
                }, set: { newColor in
                    model.updateProperty(prop, stringValue: colorString(from: newColor), preview: preview)
                }))
                .labelsHidden()
            }
        case .textinput, .scenetexture:
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    HTMLText(html: labelHTML, attributed: prop.renderedText)
                        .font(.callout)
                    Spacer()
                    resetButton(for: prop, preview: preview)
                }
                TextField("", text: Binding(get: {
                    prop.stringValue
                }, set: { newValue in
                    model.updateProperty(prop, stringValue: newValue, preview: preview)
                }))
                .textFieldStyle(.roundedBorder)
            }
        case .file, .directory:
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    HTMLText(html: labelHTML, attributed: prop.renderedText)
                        .font(.callout)
                    Spacer()
                    resetButton(for: prop, preview: preview)
                }
                HStack(spacing: 8) {
                    TextField("", text: Binding(get: {
                        prop.stringValue
                    }, set: { newValue in
                        model.updateProperty(prop, stringValue: newValue, preview: preview)
                    }))
                    .textFieldStyle(.roundedBorder)
                    Button("选择…") {
                        let panel = NSOpenPanel()
                        let choosesDirectory = prop.kind == .directory
                        panel.canChooseDirectories = choosesDirectory
                        panel.canChooseFiles = !choosesDirectory
                        panel.allowsMultipleSelection = false
                        panel.canCreateDirectories = choosesDirectory
                        if panel.runModal() == .OK, let url = panel.url {
                            model.updateProperty(prop,
                                                 stringValue: url.standardizedFileURL.path,
                                                 preview: preview)
                        }
                    }
                }
            }
        case .unknown:
            HStack(spacing: 8) {
                Image(systemName: "questionmark.circle")
                    .foregroundColor(.secondary)
                HTMLText(html: labelHTML, attributed: prop.renderedText)
                    .font(.callout)
                Spacer()
                Text("不支持")
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }
        }
    }
}

private struct SliderPropertyRow: View {
    @ObservedObject var model: AppViewModel
    let prop: ProjectPropertyItem
    let preview: Bool
    let labelHTML: String
    @State private var draft: Double
    @State private var isEditing: Bool = false
    @State private var lastCommit: Date = .distantPast

    init(model: AppViewModel, prop: ProjectPropertyItem, preview: Bool, labelHTML: String) {
        self.model = model
        self.prop = prop
        self.preview = preview
        self.labelHTML = labelHTML
        _draft = State(initialValue: prop.numberValue)
    }

    // Guard against authored min==max (or inverted) ranges so SwiftUI's Slider never
    // gets an empty range.
    private var safeRange: ClosedRange<Double> {
        prop.maxValue > prop.minValue ? prop.minValue...prop.maxValue : prop.minValue...(prop.minValue + 1)
    }

    private var formattedDraft: String {
        if prop.stepValue >= 1 { return String(format: "%.0f", draft) }
        if prop.stepValue >= 0.1 { return String(format: "%.1f", draft) }
        if prop.stepValue >= 0.01 { return String(format: "%.2f", draft) }
        return String(format: "%.3f", draft)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                HTMLText(html: labelHTML, attributed: prop.renderedText)
                    .font(.callout)
                Spacer()
                if prop.isModified {
                    Button {
                        model.resetProperty(prop, preview: preview)
                    } label: {
                        Image(systemName: "arrow.counterclockwise")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundColor(.orange)
                            .frame(width: 23, height: 23)
                            .background(Circle().fill(Color.orange.opacity(0.11)))
                    }
                    .buttonStyle(.plain)
                    .help("恢复默认值")
                }
                Text(formattedDraft)
                    .font(.caption.monospacedDigit())
                    .foregroundColor(.secondary)
                    .frame(minWidth: 42, alignment: .trailing)
                    .padding(.horizontal, 7)
                    .frame(height: 23)
                    .background(
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .fill(Color.secondary.opacity(0.08))
                    )
            }
            Slider(value: $draft, in: safeRange, onEditingChanged: { editing in
                isEditing = editing
                if !editing {
                    let rounded = roundedValue(draft, step: prop.stepValue)
                    draft = rounded
                    model.updateProperty(prop, numberValue: rounded, preview: preview)
                }
            })
        }
        .onChange(of: prop.numberValue) { newValue in
            if !isEditing {
                draft = newValue
            }
        }
        .onChange(of: draft) { newValue in
            guard isEditing else { return }
            let now = Date()
            if now.timeIntervalSince(lastCommit) >= 0.1 {
                lastCommit = now
                let rounded = roundedValue(newValue, step: prop.stepValue)
                model.updateProperty(prop, numberValue: rounded, preview: preview)
            }
        }
    }
}


private func colorFromString(_ value: String) -> Color {
    let cleaned = value.replacingOccurrences(of: ",", with: " ")
    let parts = cleaned.split(separator: " ").compactMap { Double($0) }
    if parts.count >= 3 {
        let r = parts[0] > 1 ? parts[0] / 255.0 : parts[0]
        let g = parts[1] > 1 ? parts[1] / 255.0 : parts[1]
        let b = parts[2] > 1 ? parts[2] / 255.0 : parts[2]
        return Color(red: r, green: g, blue: b)
    }
    return Color.white
}

private func colorString(from color: Color) -> String {
    let nsColor = NSColor(color).usingColorSpace(.deviceRGB) ?? NSColor.white
    return String(format: "%.6f %.6f %.6f", nsColor.redComponent, nsColor.greenComponent, nsColor.blueComponent)
}

private func roundedValue(_ value: Double, step: Double) -> Double {
    guard step > 0 else { return value }
    let scaled = (value / step).rounded()
    return scaled * step
}
