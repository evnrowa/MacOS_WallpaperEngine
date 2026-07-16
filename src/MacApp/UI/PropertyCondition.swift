import Foundation

// Evaluates the `condition` expressions Wallpaper Engine authors on project properties,
// e.g. `c.value`, `beijing.value==0`, `av.value && c.value && av_style.value == "2"`,
// `(clock1.value || clock2.value) && c.value`. WE evaluates these as JavaScript, so we
// mirror JS semantics: `&&`/`||`/`!`, `==`/`!=` with loose coercion (`3 == "3"`),
// `<`/`<=`/`>`/`>=`, parentheses, number/string/bool literals, and `<ident>.value`
// operands resolved against the current property values.
//
// Fail-open: an empty/nil/unparseable condition is treated as visible, so a parsing gap
// never hides a setting the user expects to see.
enum PropertyCondition {
    static func isVisible(_ condition: String?,
                          values: [String: ProjectPropertyItem]) -> Bool {
        guard let condition, !condition.isEmpty else { return true }
        var parser = Parser(condition, values: values)
        guard let result = parser.parseFull() else { return true }
        return result.truthy
    }

    // MARK: Value model (JS-ish)
    enum JSValue {
        case number(Double)
        case string(String)
        case bool(Bool)
        case undefined

        var truthy: Bool {
            switch self {
            case .bool(let b): return b
            case .number(let n): return n != 0 && !n.isNaN
            case .string(let s): return !s.isEmpty
            case .undefined: return false
            }
        }

        var asNumber: Double {
            switch self {
            case .number(let n): return n
            case .bool(let b): return b ? 1 : 0
            case .string(let s): return Double(s.trimmingCharacters(in: .whitespaces)) ?? .nan
            case .undefined: return .nan
            }
        }
    }

    private static func looseEquals(_ a: JSValue, _ b: JSValue) -> Bool {
        switch (a, b) {
        case (.string(let x), .string(let y)):
            return x == y
        case (.undefined, .undefined):
            return true
        case (.undefined, _), (_, .undefined):
            return false
        default:
            let x = a.asNumber, y = b.asNumber
            if x.isNaN || y.isNaN {
                // Fall back to string comparison when not both numeric.
                if case .string = a { return stringOf(a) == stringOf(b) }
                if case .string = b { return stringOf(a) == stringOf(b) }
                return false
            }
            return x == y
        }
    }

    private static func stringOf(_ v: JSValue) -> String {
        switch v {
        case .string(let s): return s
        case .bool(let b): return b ? "true" : "false"
        case .number(let n): return n == n.rounded() ? String(Int(n)) : String(n)
        case .undefined: return ""
        }
    }

    // MARK: Tokenizer
    private enum Token: Equatable {
        case ident(String)
        case number(Double)
        case string(String)
        case op(String)        // && || ! == != <= >= < > ( )
        case boolean(Bool)
    }

    private static func tokenize(_ s: String) -> [Token]? {
        var tokens: [Token] = []
        let chars = Array(s)
        var i = 0
        func match(_ lit: String) -> Bool {
            let n = lit.count
            guard i + n <= chars.count else { return false }
            for k in 0..<n where chars[i + k] != Array(lit)[k] { return false }
            return true
        }
        while i < chars.count {
            let c = chars[i]
            if c.isWhitespace { i += 1; continue }
            // multi-char operators first
            if let lit = ["&&", "||", "==", "!=", "<=", ">="].first(where: { match($0) }) {
                tokens.append(.op(lit)); i += lit.count
                continue
            }
            switch c {
            case "(", ")", "!", "<", ">":
                tokens.append(.op(String(c))); i += 1
            case "\"", "'":
                let quote = c
                i += 1
                var str = ""
                while i < chars.count && chars[i] != quote { str.append(chars[i]); i += 1 }
                guard i < chars.count else { return nil } // unterminated
                i += 1
                tokens.append(.string(str))
            default:
                if c.isNumber || (c == "." && i + 1 < chars.count && chars[i + 1].isNumber) {
                    var num = ""
                    while i < chars.count && (chars[i].isNumber || chars[i] == ".") { num.append(chars[i]); i += 1 }
                    guard let d = Double(num) else { return nil }
                    tokens.append(.number(d))
                } else if c.isLetter || c == "_" {
                    var ident = ""
                    while i < chars.count && (chars[i].isLetter || chars[i].isNumber || chars[i] == "_" || chars[i] == ".") {
                        ident.append(chars[i]); i += 1
                    }
                    if ident == "true" { tokens.append(.boolean(true)) }
                    else if ident == "false" { tokens.append(.boolean(false)) }
                    else { tokens.append(.ident(ident)) }
                } else {
                    return nil // unrecognized character
                }
            }
        }
        return tokens
    }

    // MARK: Recursive-descent parser/evaluator
    private struct Parser {
        let tokens: [Token]
        let values: [String: ProjectPropertyItem]
        var pos = 0

        init(_ s: String, values: [String: ProjectPropertyItem]) {
            self.tokens = PropertyCondition.tokenize(s) ?? []
            self.values = values
        }

        mutating func parseFull() -> JSValue? {
            guard !tokens.isEmpty else { return nil }
            guard let v = parseOr() else { return nil }
            guard pos == tokens.count else { return nil } // trailing garbage
            return v
        }

        func peek() -> Token? { pos < tokens.count ? tokens[pos] : nil }
        mutating func advance() -> Token? { defer { pos += 1 }; return peek() }

        mutating func parseOr() -> JSValue? {
            guard var left = parseAnd() else { return nil }
            while case .op("||")? = peek() {
                pos += 1
                guard let right = parseAnd() else { return nil }
                left = .bool(left.truthy || right.truthy)
            }
            return left
        }

        mutating func parseAnd() -> JSValue? {
            guard var left = parseComparison() else { return nil }
            while case .op("&&")? = peek() {
                pos += 1
                guard let right = parseComparison() else { return nil }
                left = .bool(left.truthy && right.truthy)
            }
            return left
        }

        mutating func parseComparison() -> JSValue? {
            guard let left = parseUnary() else { return nil }
            if case .op(let o)? = peek(), ["==", "!=", "<", "<=", ">", ">="].contains(o) {
                pos += 1
                guard let right = parseUnary() else { return nil }
                switch o {
                case "==": return .bool(looseEquals(left, right))
                case "!=": return .bool(!looseEquals(left, right))
                case "<": return .bool(left.asNumber < right.asNumber)
                case "<=": return .bool(left.asNumber <= right.asNumber)
                case ">": return .bool(left.asNumber > right.asNumber)
                case ">=": return .bool(left.asNumber >= right.asNumber)
                default: return nil
                }
            }
            return left
        }

        mutating func parseUnary() -> JSValue? {
            if case .op("!")? = peek() {
                pos += 1
                guard let v = parseUnary() else { return nil }
                return .bool(!v.truthy)
            }
            return parsePrimary()
        }

        mutating func parsePrimary() -> JSValue? {
            guard let t = advance() else { return nil }
            switch t {
            case .op("("):
                guard let v = parseOr() else { return nil }
                guard case .op(")")? = peek() else { return nil }
                pos += 1
                return v
            case .number(let n): return .number(n)
            case .string(let s): return .string(s)
            case .boolean(let b): return .bool(b)
            case .ident(let name):
                return resolve(name)
            default:
                return nil
            }
        }

        func resolve(_ ident: String) -> JSValue {
            // Strip a trailing `.value` (and any other dotted suffix we don't model).
            let base = ident.split(separator: ".").first.map(String.init) ?? ident
            guard let prop = values[base] else { return .undefined }
            switch prop.kind {
            case .bool:
                return .bool(prop.boolValue)
            case .slider:
                return .number(prop.numberValue)
            case .combo, .color, .textinput, .scenetexture, .file, .directory:
                if let n = Double(prop.stringValue) { return .number(n) }
                return .string(prop.stringValue)
            case .text, .group, .unknown:
                return .undefined
            }
        }
    }
}
