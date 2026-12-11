import Foundation

struct HistoryItem: Codable, Identifiable, Hashable {
    var id = UUID()
    var date = Date()
    var mode: OutputMode
    var target: String?        // translate target
    var raw: String            // ASR output (after replacements)
    var text: String           // final text that was inserted
    var audioSeconds: Double
    var asrMs: Int
    var llmMs: Int?
    var asrModel: String
    var appName: String?       // frontmost app when inserted
    var applied: [String]? = nil   // corrections the LLM applied ("heard => intended")
    var fixed: [String]? = nil     // other misrecognitions the LLM fixed ("heard => intended")
    var uncertain: [String]? = nil // low-confidence parts reported by the recognizer
    var guarded: String? = nil     // the LLM's result when the <check> guard undid unlisted edits (text = guarded output)
    var guardDistance: Int? = nil
}

final class HistoryStore: ObservableObject {
    @Published private(set) var items: [HistoryItem] = []
    private let file = "history.json"
    private let limit = 500

    init() { items = Storage.load([HistoryItem].self, file) ?? [] }

    func add(_ item: HistoryItem) {
        items.insert(item, at: 0)
        if items.count > limit { items.removeLast(items.count - limit) }
        save()
    }

    /// What was dictated just before in the same app, oldest first: up to `limit` items within `within` seconds
    /// of each other and of now (a pause longer than that starts a new topic). Translations give their source.
    func recentContext(app: String?, within: TimeInterval = 180, limit: Int = 2, maxChars: Int = 200) -> [String] {
        var out: [String] = []
        var t = Date()
        for item in items.prefix(limit) {
            guard item.appName == app, t.timeIntervalSince(item.date) <= within else { break }
            let text = (item.mode == .translate ? item.raw : item.text).trimmingCharacters(in: .whitespacesAndNewlines)
            if !text.isEmpty { out.insert(String(text.suffix(maxChars)), at: 0) }
            t = item.date
        }
        return out
    }

    /// Misrecognitions corrected in earlier dictations, most frequent first ("heard => intended").
    /// Pairs already covered by a replacement rule are left out (the rule is sent anyway).
    func pastCorrections(excluding vocab: Vocabulary, limit: Int = 15) -> [String] {
        var count: [String: (n: Int, last: Int, text: String)] = [:]
        for (i, item) in items.prefix(400).enumerated() {
            for pair in (item.applied ?? []) + (item.fixed ?? []) {
                let parts = pair.components(separatedBy: "=>")
                guard parts.count == 2 else { continue }
                let from = parts[0].trimmingCharacters(in: .whitespaces), to = parts[1].trimmingCharacters(in: .whitespaces)
                guard !from.isEmpty, !to.isEmpty, !vocab.hasRule(from: from) else { continue }
                let k = Vocabulary.key(from) + "=>" + Vocabulary.key(to)
                let old = count[k]
                count[k] = ((old?.n ?? 0) + 1, min(old?.last ?? i, i), "\(from) => \(to)")
            }
        }
        return count.values.sorted { $0.n != $1.n ? $0.n > $1.n : $0.last < $1.last }.prefix(limit).map(\.text)
    }

    /// Intended words of past corrections, most frequent first: they go to the front of the ASR prompt.
    func frequentTargets(limit: Int = 20) -> [String] {
        // count, then first appearance (items are newest first) as the tie-break: Dictionary order changes from call to
        // call (per-instance hash seed), and the order decides which terms fit into Whisper's prompt
        var n: [String: (count: Int, first: Int)] = [:]
        var i = 0
        for item in items.prefix(400) {
            for pair in (item.applied ?? []) + (item.fixed ?? []) {
                if let to = pair.components(separatedBy: "=>").last?.trimmingCharacters(in: .whitespaces), !to.isEmpty {
                    n[to, default: (0, i)].count += 1
                    i += 1
                }
            }
        }
        return n.sorted { $0.value.count != $1.value.count ? $0.value.count > $1.value.count : $0.value.first < $1.value.first }
            .prefix(limit).map(\.key)
    }

    func delete(_ ids: Set<UUID>) { items.removeAll { ids.contains($0.id) }; save() }
    func clear() { items = []; save() }
    private func save() { Storage.save(items, file) }
}
