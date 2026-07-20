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
                SettingsSheet(model: model, renderSettings: model.renderSettings)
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

struct SheetHeader: View {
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
