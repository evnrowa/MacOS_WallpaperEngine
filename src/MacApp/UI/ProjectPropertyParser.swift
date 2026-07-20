import Foundation

enum ProjectPropertyParser {
    static func parse(projectURL: URL) -> [ProjectPropertyItem] {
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
