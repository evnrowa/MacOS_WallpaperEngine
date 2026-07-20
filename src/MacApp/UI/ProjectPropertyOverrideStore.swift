import Foundation

final class ProjectPropertyOverrideStore {
    private static let defaultsKey = "wallpaperPropertyOverrides"

    private let defaults: UserDefaults
    private var overrides: [String: [String: String]]

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        if let data = defaults.data(forKey: Self.defaultsKey),
           let decoded = try? JSONDecoder().decode([String: [String: String]].self, from: data) {
            self.overrides = decoded
        } else {
            self.overrides = [:]
        }
    }

    func persist(_ property: ProjectPropertyItem, wallpaperKey: String) {
        var values = overrides[wallpaperKey] ?? [:]
        if property.isModified {
            values[property.name] = property.stringValue
        } else {
            values.removeValue(forKey: property.name)
        }

        if values.isEmpty {
            overrides.removeValue(forKey: wallpaperKey)
        } else {
            overrides[wallpaperKey] = values
        }
        save()
    }

    func applyingOverrides(
        to parsed: [ProjectPropertyItem],
        wallpaperKey: String
    ) -> [ProjectPropertyItem] {
        guard let values = overrides[wallpaperKey], !values.isEmpty else {
            return parsed
        }

        return parsed.map { property in
            guard let raw = values[property.name] else { return property }
            var updated = property
            switch property.kind {
            case .bool:
                updated.boolValue = (raw as NSString).boolValue
                updated.stringValue = raw
            case .slider:
                updated.numberValue = Double(raw) ?? property.numberValue
                updated.stringValue = raw
            case .combo, .color, .textinput, .scenetexture, .file, .directory:
                updated.stringValue = raw
            case .text, .group, .unknown:
                break
            }
            return updated
        }
    }

    func persistedOverrides(for wallpaperKey: String) -> [String: String]? {
        guard let values = overrides[wallpaperKey], !values.isEmpty else {
            return nil
        }
        return values
    }

    private func save() {
        if let data = try? JSONEncoder().encode(overrides) {
            defaults.set(data, forKey: Self.defaultsKey)
        }
    }
}
