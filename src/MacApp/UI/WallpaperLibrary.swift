import AppKit
import Foundation

extension AppViewModel {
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

    func restoreWallpaperLibrary() {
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

    func persistWallpaperSelection() {
        if let selectedId,
           let selected = wallpapers.first(where: { $0.id == selectedId }) {
            UserDefaults.standard.set(normalizedProjectPath(selected.projectURL), forKey: AppSettingKey.lastSelectedProjectPath)
        } else {
            UserDefaults.standard.removeObject(forKey: AppSettingKey.lastSelectedProjectPath)
        }
    }

    func persistWallpaperApplication() {
        if let appliedId,
           let applied = wallpapers.first(where: { $0.id == appliedId }) {
            UserDefaults.standard.set(normalizedProjectPath(applied.projectURL), forKey: AppSettingKey.lastAppliedProjectPath)
        } else {
            UserDefaults.standard.removeObject(forKey: AppSettingKey.lastAppliedProjectPath)
        }
    }
}
