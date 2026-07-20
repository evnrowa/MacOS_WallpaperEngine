import Foundation
import AppKit
import SwiftUI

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

    let controller: SceneAppController
    let renderSettings: RenderSettingsModel
    let privacyPermissionManager = PrivacyPermissionManager()
    private var cachedProjectProperties: [UUID: [ProjectPropertyItem]] = [:]
    private var previewCloseObserver: NSObjectProtocol?

    private let propertyOverrideStore = ProjectPropertyOverrideStore()

    init(controller: SceneAppController) {
        self.controller = controller
        self.renderSettings = RenderSettingsModel(controller: controller)
        let storedAssetsDirectoryURL = AppSettingsStore.url(forKey: AppSettingKey.assetsDirectoryPath)?.standardizedFileURL
        self.assetsDirectoryURL = storedAssetsDirectoryURL
        if let storedAssetsDirectoryURL {
            controller.assetsDirectoryURL = storedAssetsDirectoryURL
        }

        self.previewCloseObserver = NotificationCenter.default.addObserver(
            forName: NSNotification.Name.SceneAppControllerPreviewDidClose,
            object: controller,
            queue: .main
        ) { [weak self] _ in
            self?.clearPreviewState()
        }
        renderSettings.activate()
        privacyPermissionManager.refresh()
        restoreWallpaperLibrary()
    }

    deinit {
        if let observer = previewCloseObserver {
            NotificationCenter.default.removeObserver(observer)
        }
    }

    // MARK: - UI Actions

    func presentSettings() {
        privacyPermissionManager.refresh()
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
                    self.renderSettings.refreshSceneState()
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

    // The folder name of the wallpaper currently being edited (preview or applied).
    private func currentWallpaperKey(preview: Bool) -> String? {
        let id = preview ? previewId : appliedId
        guard let id else { return nil }
        return wallpapers.first(where: { $0.id == id })?.name
    }

    private func persistOverride(for property: ProjectPropertyItem, preview: Bool) {
        guard let key = currentWallpaperKey(preview: preview) else { return }
        propertyOverrideStore.persist(property, wallpaperKey: key)
    }

    // Push the about-to-load wallpaper's overrides into the engine so they replay on load
    // (restores persisted edits, and bakes any shader-#define combo before compile).
    private func pushOverridesToController(for item: WallpaperItem) {
        controller.setPersistedPropertyOverrides(
            propertyOverrideStore.persistedOverrides(for: item.name)
        )
    }

    // MARK: - Project JSON Properties

    private func loadProjectProperties(for item: WallpaperItem) {
        // The cache holds the raw authored defaults; persisted overrides are overlaid on
        // every load so the live values, the cache, and the store never drift.
        if let cached = cachedProjectProperties[item.id] {
            properties = propertyOverrideStore.applyingOverrides(
                to: cached,
                wallpaperKey: item.name
            )
            return
        }
        let projectURL = item.projectURL
        let key = item.name
        DispatchQueue.global(qos: .userInitiated).async {
            let parsed = ProjectPropertyParser.parse(projectURL: projectURL)
            DispatchQueue.main.async {
                self.cachedProjectProperties[item.id] = parsed
                self.properties = self.propertyOverrideStore.applyingOverrides(
                    to: parsed,
                    wallpaperKey: key
                )
            }
        }
    }

}
