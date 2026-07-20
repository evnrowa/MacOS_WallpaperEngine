import SwiftUI
import AppKit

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

struct WallpaperSettingsPanel: View {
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

func roundedValue(_ value: Double, step: Double) -> Double {
    guard step > 0 else { return value }
    let scaled = (value / step).rounded()
    return scaled * step
}
