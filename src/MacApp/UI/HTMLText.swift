import SwiftUI
import AppKit

struct HTMLText: View {
    let html: String
    let attributed: AttributedString?

    var body: some View {
        if let attributed {
            Text(attributed)
        } else if let cached = HTMLTextRenderer.shared.rendered(html: html) {
            Text(cached)
        } else {
            Text(html)
        }
    }
}

final class HTMLTextRenderer {
    static let shared = HTMLTextRenderer()

    private let cache = NSCache<NSString, NSAttributedString>()

    private init() {
        cache.countLimit = 512
    }

    func rendered(html: String) -> AttributedString? {
        if html.isEmpty {
            return nil
        }
        if let cached = cache.object(forKey: html as NSString) {
            return AttributedString(cached)
        }
        guard html.contains("<") else {
            return nil
        }
        guard let attributed = parseHTML(html) else {
            return nil
        }
        cache.setObject(attributed, forKey: html as NSString)
        return AttributedString(attributed)
    }

    private func parseHTML(_ html: String) -> NSAttributedString? {
        let wrappedHTML = styledHTML(replacingImages(in: html))
        guard let data = wrappedHTML.data(using: .utf8) else {
            return nil
        }
        let options: [NSAttributedString.DocumentReadingOptionKey: Any] = [
            .documentType: NSAttributedString.DocumentType.html,
            .characterEncoding: String.Encoding.utf8.rawValue
        ]
        return try? NSAttributedString(data: data, options: options, documentAttributes: nil)
    }

    private func styledHTML(_ html: String) -> String {
        let style = """
        <style>
        :root { font-family: -apple-system, SF Pro Text, Helvetica, Arial, sans-serif; color: #1f1f1f; }
        body { font-size: 12px; line-height: 1.35; margin: 0; }
        a { color: #2d6cdf; text-decoration: none; }
        a:hover { text-decoration: underline; }
        b, strong { color: #111111; }
        big { font-size: 14px; }
        hr { border: 0; border-top: 1px solid #e0e0e0; margin: 6px 0; }
        img { border-radius: 6px; }
        </style>
        """
        return "<html><head>\(style)</head><body>\(html)</body></html>"
    }

    private func replacingImages(in html: String) -> String {
        let pattern = "<img\\b[^>]*>"
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else {
            return html
        }
        let range = NSRange(html.startIndex..<html.endIndex, in: html)
        return regex.stringByReplacingMatches(in: html, options: [], range: range, withTemplate: "[图片已省略]")
    }
}
