import Foundation

struct Replacement: Codable, Identifiable, Hashable {
    var id = UUID()
    var from: String
    var to: String

    enum CodingKeys: String, CodingKey { case from, to }
    init(from: String, to: String) { self.from = from; self.to = to }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        from = try c.decode(String.self, forKey: .from)
        to = try c.decode(String.self, forKey: .to)
    }
}

struct TermItem: Codable, Identifiable, Hashable {
    var id = UUID()
    var text: String
    init(_ text: String) { self.text = text }
    init(from decoder: Decoder) throws { text = try decoder.singleValueContainer().decode(String.self) }
    func encode(to encoder: Encoder) throws { var c = encoder.singleValueContainer(); try c.encode(text) }
}

/// User vocabulary.
/// - `terms`: hot words. Sent to the ASR model as a prompt (bias) and to the LLM
///   as "spell exactly like this".
/// - `replacements`: applied after recognition, case-insensitive. Fixes words the
///   model keeps getting wrong.
struct Vocabulary: Codable, Equatable {
    var terms: [TermItem] = []
    var replacements: [Replacement] = []

    var termStrings: [String] {
        terms.map { $0.text.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    /// Words the LLM must keep as-is: terms plus the targets of replacement rules,
    /// so it never "corrects" a word a rule has just fixed.
    /// At most `llmTermLimit` terms from the front of the list (most important first; a large glossary would make
    /// the cleanup prompt long and pull ordinary words towards terms), plus every replacement target.
    var llmTerms: [String] { llmTerms(limit: Self.llmTermLimit) }

    /// `limit` 0 = every term.
    func llmTerms(limit: Int) -> [String] {
        var seen = Set<String>(), out: [String] = []
        let front = limit > 0 ? Array(termStrings.prefix(limit)) : termStrings
        for t in front + replacements.map({ $0.to.trimmingCharacters(in: .whitespaces) })
        where !t.isEmpty && seen.insert(t.lowercased()).inserted { out.append(t) }
        return out
    }
    static let llmTermLimit = 300

    /// Whisper `initial_prompt`: all terms, in order. The engine keeps as many whole terms from the
    /// front as fit Whisper's prompt limit (~220 tokens, about 55–60 terms), so put the terms that are
    /// misheard most often first.
    var asrPrompt: String { asrPrompt(priority: []) }

    /// Same, with `priority` terms (e.g. words that were misheard before) moved to the front.
    func asrPrompt(priority: [String]) -> String {
        let all = termStrings
        let known = Set(all.map { $0.lowercased() })
        let first = priority.filter { known.contains($0.lowercased()) }
        let firstSet = Set(first.map { $0.lowercased() })
        return (first + all.filter { !firstSet.contains($0.lowercased()) }).joined(separator: "、")
    }

    /// Normalised key for comparing "heard" forms: lower-case, no spaces.
    static func key(_ s: String) -> String { s.lowercased().replacingOccurrences(of: " ", with: "") }

    func hasRule(from: String) -> Bool {
        let k = Self.key(from)
        return replacements.contains { Self.key($0.from) == k }
    }

    func apply(_ text: String) -> String {
        var out = text
        for r in replacements where !r.from.isEmpty {
            out = out.replacingOccurrences(of: r.from, with: r.to, options: [.caseInsensitive])
        }
        return out
    }

    // MARK: Import / export

    func exportJSON() throws -> Data { try JSONEncoder.pretty.encode(self) }

    /// CSV columns: type,from,to   (type = term | replace)
    func exportCSV() -> String {
        var lines = ["type,from,to"]
        for t in termStrings { lines.append("term,\(csvField(t)),") }
        for r in replacements { lines.append("replace,\(csvField(r.from)),\(csvField(r.to))") }
        return lines.joined(separator: "\n") + "\n"
    }

    static func importData(_ data: Data, isCSV: Bool) throws -> Vocabulary {
        if !isCSV {
            if let v = try? JSONDecoder().decode(Vocabulary.self, from: data) { return v }
            return try importGlossary(data)
        }
        guard let s = String(data: data, encoding: .utf8) else { throw VocabError.badEncoding }
        var v = Vocabulary()
        for (i, row) in parseCSV(s).enumerated() {
            guard let type = row.first?.lowercased().trimmingCharacters(in: .whitespaces) else { continue }
            if i == 0 && type == "type" { continue }
            let from = row.count > 1 ? row[1] : ""
            let to = row.count > 2 ? row[2] : ""
            if type == "term", !from.isEmpty { v.terms.append(TermItem(from)) }
            else if type == "replace", !from.isEmpty { v.replacements.append(Replacement(from: from, to: to)) }
        }
        return v
    }

    /// Generic glossary JSON, e.g. {"products": ["Kubernetes", ...], "typos": {"agnet": "agent"}}:
    /// every list of strings becomes terms, every string→string map becomes replacements.
    /// A top-level list of strings is also accepted.
    static func importGlossary(_ data: Data) throws -> Vocabulary {
        let obj = try JSONSerialization.jsonObject(with: data)
        var v = Vocabulary()
        func walk(_ x: Any) {
            if let list = x as? [Any] {
                for item in list {
                    if let s = item as? String { v.terms.append(TermItem(s)) }
                    else if let d = item as? [String: Any], let f = d["from"] as? String, let t = d["to"] as? String {
                        v.replacements.append(Replacement(from: f, to: t))
                    } else { walk(item) }
                }
            } else if let dict = x as? [String: Any] {
                if !dict.isEmpty, dict.values.allSatisfy({ $0 is String }) {
                    for (f, t) in dict.sorted(by: { $0.key < $1.key }) {
                        v.replacements.append(Replacement(from: f, to: t as! String))
                    }
                } else {
                    // JSON object order is lost, so put categories most useful as speech hints first
                    // (only the first ~200 characters of terms reach the speech model).
                    let priority = ["terms", "products", "tools_services", "tools", "people", "dev_terms", "aliases"]
                    let keys = dict.keys.sorted { a, b in
                        let ia = priority.firstIndex(of: a) ?? priority.count - 1
                        let ib = priority.firstIndex(of: b) ?? priority.count - 1
                        return ia != ib ? ia < ib : a < b
                    }
                    for key in keys { walk(dict[key]!) }
                }
            }
        }
        walk(obj)
        guard !v.terms.isEmpty || !v.replacements.isEmpty else { throw VocabError.unknownFormat }
        var dedup = Vocabulary()
        dedup.merge(v)
        return dedup
    }

    /// Merge without duplicates.
    mutating func merge(_ other: Vocabulary) {
        var have = Set(termStrings.map { $0.lowercased() })
        for t in other.terms {
            let k = t.text.trimmingCharacters(in: .whitespaces).lowercased()
            if !k.isEmpty, have.insert(k).inserted { terms.append(TermItem(t.text)) }
        }
        var haveR = Set(replacements.map { $0.from.lowercased() })
        for r in other.replacements where haveR.insert(r.from.lowercased()).inserted {
            replacements.append(Replacement(from: r.from, to: r.to))
        }
    }
}

enum VocabError: LocalizedError {
    case badEncoding, unknownFormat
    var errorDescription: String? {
        switch self {
        case .badEncoding: return "The file is not UTF-8 text"
        case .unknownFormat: return "No terms or replacements found in this file"
        }
    }
}

private func csvField(_ s: String) -> String {
    if s.contains(",") || s.contains("\"") || s.contains("\n") {
        return "\"" + s.replacingOccurrences(of: "\"", with: "\"\"") + "\""
    }
    return s
}

private func parseCSV(_ text: String) -> [[String]] {
    var rows: [[String]] = [], row: [String] = [], field = ""
    var inQuotes = false
    var it = Array(text.replacingOccurrences(of: "\r\n", with: "\n")).makeIterator()
    var pending: Character? = nil
    while let c = pending ?? it.next() {
        pending = nil
        if inQuotes {
            if c == "\"" {
                if let n = it.next() {
                    if n == "\"" { field.append("\"") } else { inQuotes = false; pending = n }
                } else { inQuotes = false }
            } else { field.append(c) }
        } else {
            switch c {
            case "\"": inQuotes = true
            case ",": row.append(field); field = ""
            case "\n": row.append(field); rows.append(row); row = []; field = ""
            default: field.append(c)
            }
        }
    }
    if !field.isEmpty || !row.isEmpty { row.append(field); rows.append(row) }
    return rows
}
