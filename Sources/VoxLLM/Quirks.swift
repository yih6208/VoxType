import Foundation

/// Optional request parameters some models reject; learned from errors and persisted in llm_quirks.json.
///
/// Bedrock entries are keyed by the model id alone (file format of VoxType ≤ 0.3.2, unchanged); every other
/// provider uses "provider:model" keys (e.g. "openai:gpt-6-luna", "custom:claude-haiku-5-5").
public final class LLMQuirks: @unchecked Sendable {
    private let lock = NSLock()
    private var noTemperature: Set<String>
    /// key -> value for Anthropic `thinking.type` ("" = do not send the field at all).
    private var thinkingType: [String: String]
    /// Keys that rejected a cache marker (Bedrock cachePoint, cache_control, prompt_cache_breakpoint / options).
    private var noCachePoint: Set<String>
    /// key -> reasoning value (OpenAI effort, Gemini thinking level, OpenRouter effort); "" = omit the field.
    private var reasoning: [String: String]
    /// key -> output-limit field name (chat: max_completion_tokens <-> max_tokens).
    private var maxTokensField: [String: String]
    /// key -> role for the system prompt ("system" when "developer" is rejected).
    private var systemRole: [String: String]
    /// Keys whose warm-up cannot pre-write the cache (prewarm / max_tokens 0 rejected).
    private var noPrewarm: Set<String>
    /// key -> anthropic-version header to send instead of the current one.
    private var anthropicVersion: [String: String]
    /// key -> top-level body fields the server rejected as unknown (e.g. "store" on an older gateway).
    private var dropFields: [String: Set<String>]
    private let url: URL?

    /// `file` nil: in memory only (tests).
    public init(file: URL? = LLMEnv.dataDir.appendingPathComponent("llm_quirks.json")) {
        url = file
        let saved = file.flatMap { try? Data(contentsOf: $0) }
            .flatMap { try? JSONDecoder().decode([String: [String]].self, from: $0) } ?? [:]
        func pairs(_ k: String) -> [String: String] {
            var out: [String: String] = [:]
            for entry in saved[k] ?? [] {                       // stored as "key=value"
                if let eq = entry.lastIndex(of: "=") { out[String(entry[..<eq])] = String(entry[entry.index(after: eq)...]) }
            }
            return out
        }
        noTemperature = Set(saved["no_temperature"] ?? [])
        noCachePoint = Set(saved["no_cache_point"] ?? [])
        var t = pairs("thinking_type")
        for m in saved["no_thinking"] ?? [] { t[m] = "" }      // older file format
        thinkingType = t
        reasoning = pairs("reasoning")
        maxTokensField = pairs("max_tokens_field")
        systemRole = pairs("system_role")
        noPrewarm = Set(saved["no_prewarm"] ?? [])
        anthropicVersion = pairs("anthropic_version")
        var drops: [String: Set<String>] = [:]
        for (k, v) in pairs("drop_fields") { drops[k] = Set(v.split(separator: ",").map(String.init)) }
        dropFields = drops
    }

    // MARK: Bedrock (unchanged behaviour; keyed by model id)

    /// Claude 5 generation models reject `temperature`; skip it up front.
    public func sendTemperature(_ model: String) -> Bool {
        lock.lock(); defer { lock.unlock() }
        if noTemperature.contains(model) { return false }
        return model.range(of: #"claude-(haiku|sonnet|opus)-5"#, options: .regularExpression) == nil
    }

    /// Whether to put a prompt-cache point after the static system prompt. Sent to every model until one
    /// rejects it; models below the minimum cacheable size just ignore it.
    public func sendCachePoint(_ model: String) -> Bool {
        lock.lock(); defer { lock.unlock() }
        return !noCachePoint.contains(model)
    }

    /// The `thinking` object that turns reasoning off for this model, or nil to omit it.
    public func thinkingOff(_ model: String) -> [String: String]? {
        lock.lock(); defer { lock.unlock() }
        let type = thinkingType[model] ?? "disabled"
        return type.isEmpty ? nil : ["type": type]
    }

    /// Bedrock: returns true when the error was a rejected optional parameter (now remembered → retry).
    public func learn(from error: Error, model: String) -> Bool {
        let m = (error as? LLMError)?.message ?? error.localizedDescription
        lock.lock()
        var changed = false
        if m.localizedCaseInsensitiveContains("thinking") {
            changed = learnThinking(m, key: model, current: thinkingType[model] ?? "disabled")
        } else if m.localizedCaseInsensitiveContains("temperature"), !noTemperature.contains(model) {
            noTemperature.insert(model); changed = true
        } else if m.localizedCaseInsensitiveContains("cachePoint") || m.localizedCaseInsensitiveContains("caching")
                    || m.localizedCaseInsensitiveContains("cache point"), !noCachePoint.contains(model) {
            // e.g. 403 "You invoked an unsupported model or your request did not allow prompt caching."
            noCachePoint.insert(model); changed = true
        }
        let snapshot = snapshotLocked()
        lock.unlock()
        if changed { persist(snapshot, key: model, message: m) }
        return changed
    }

    // MARK: Other providers ("provider:model" keys)

    /// The documented capability with what was learned for this key applied on top.
    public func effective(_ base: Capability, key: String) -> Capability {
        lock.lock(); defer { lock.unlock() }
        var c = base
        if noTemperature.contains(key) { c.temperature = false }
        if let r = reasoning[key] {
            c.reasoningOff = r.isEmpty ? nil : r
            // OpenAI: temperature is only accepted with effort none (GPT-6 guide); a learned higher effort drops it.
            let model = key.split(separator: ":", maxSplits: 1).last.map(String.init) ?? key
            if c.reasoningField?.hasPrefix("reasoning") == true, ModelFamily.isOpenAI(model), r != "none" { c.temperature = false }
        }
        if let t = thinkingType[key], c.reasoningField == "thinking.type" { c.reasoningOff = t.isEmpty ? nil : t }
        if let f = maxTokensField[key] { c.maxTokensField = f }
        if let r = systemRole[key] { c.systemRole = r }
        if noCachePoint.contains(key) {
            c.cache = (c.cache == .localPrefix || c.cache == .implicitPrefix) ? c.cache : .implicitPrefix
            if base.cache == .cacheControl || base.cache == .explicitBreakpoint { c.notes.append("cache marker rejected earlier (learned)") }
        }
        if noPrewarm.contains(key) { c.prewarm = false }
        return c
    }

    public func anthropicVersion(_ key: String, default v: String) -> String {
        lock.lock(); defer { lock.unlock() }
        return anthropicVersion[key] ?? v
    }
    public func dropped(_ key: String) -> Set<String> {
        lock.lock(); defer { lock.unlock() }
        return dropFields[key] ?? []
    }
    /// Everything learned for one key, for the Settings capability table.
    public func learnedSummary(_ key: String) -> [String] {
        lock.lock(); defer { lock.unlock() }
        var out: [String] = []
        if noTemperature.contains(key) { out.append("no temperature") }
        if let r = reasoning[key] { out.append("reasoning=\(r.isEmpty ? "omitted" : r)") }
        if let t = thinkingType[key] { out.append("thinking=\(t.isEmpty ? "omitted" : t)") }
        if let f = maxTokensField[key] { out.append(f) }
        if let r = systemRole[key] { out.append("role=\(r)") }
        if noCachePoint.contains(key) { out.append("no cache marker") }
        if noPrewarm.contains(key) { out.append("no prewarm") }
        if let v = anthropicVersion[key] { out.append("anthropic-version \(v)") }
        if let d = dropFields[key], !d.isEmpty { out.append("dropped " + d.sorted().joined(separator: ",")) }
        return out
    }
    /// Forget what was learned for one key (Settings → Reset learned).
    public func reset(_ key: String) {
        lock.lock()
        noTemperature.remove(key); thinkingType[key] = nil; noCachePoint.remove(key); reasoning[key] = nil
        maxTokensField[key] = nil; systemRole[key] = nil; noPrewarm.remove(key); anthropicVersion[key] = nil
        dropFields[key] = nil
        let snapshot = snapshotLocked()
        lock.unlock()
        write(snapshot)
    }

    /// After a 400 / 422 from an HTTP provider: remember the rejected optional field so the retry leaves it out
    /// or uses the documented alternative. `body` is the request that failed, `warm` whether it was a warm-up.
    public func learn(from error: Error, key: String, format: WireFormat, body: [String: Any], warm: Bool = false) -> Bool {
        let m = (error as? LLMError)?.message ?? error.localizedDescription
        let lower = m.lowercased()
        func has(_ s: String) -> Bool { lower.contains(s.lowercased()) }
        lock.lock()
        var changed = false
        let gen = body["generationConfig"] as? [String: Any]
        let sentTemperature = body["temperature"] != nil || gen?["temperature"] != nil
        let sentReasoning = body["reasoning"] != nil || body["reasoning_effort"] != nil
        if warm, has("prewarm") || (format == .anthropic && has("max_tokens")), !noPrewarm.contains(key) {
            noPrewarm.insert(key); changed = true
        } else if has("anthropic-version") || (has("version") && has("header")) {
            if anthropicVersion[key] != "2023-06-01" { anthropicVersion[key] = "2023-06-01"; changed = true }
        } else if sentTemperature, has("temperature"), !noTemperature.contains(key) {
            noTemperature.insert(key); changed = true
        } else if format == .anthropic, body["thinking"] != nil, has("thinking") {
            changed = learnThinking(m, key: key, current: thinkingType[key] ?? ((body["thinking"] as? [String: Any])?["type"] as? String ?? ""))
        } else if format == .gemini, gen?["thinkingConfig"] != nil, has("thinking") {
            let cfg = gen?["thinkingConfig"] as? [String: Any]
            let current = (cfg?["thinkingLevel"] as? String) ?? (cfg?["thinkingBudget"] != nil ? "budget:0" : "")
            // MINIMAL rejected -> LOW; LOW, thinkingBudget or thinkingLevel rejected -> omit thinkingConfig.
            let next = current == "MINIMAL" ? "LOW" : ""
            if !current.isEmpty, reasoning[key] != next { reasoning[key] = next; changed = true }
        } else if format == .responses || format == .chat, sentReasoning, has("reasoning") {
            let current = ((body["reasoning"] as? [String: Any])?["effort"] as? String) ?? (body["reasoning_effort"] as? String) ?? ""
            let unknownField = has("unrecognized") || has("unknown") || has("extra inputs") || has("not permitted")
                || (has("unsupported parameter") && !has("value"))
            var next = ""
            if !unknownField, !current.isEmpty {
                // Supported-value lists in the message win ("Supported values are: 'low', 'medium' and 'high'").
                let ladder = ["none", "minimal", "low"]
                let after = ladder.drop { $0 != current }.dropFirst()
                next = after.first { lower.contains("'\($0)'") || lower.contains("\"\($0)\"") } ?? after.first ?? ""
            }
            if reasoning[key] != next { reasoning[key] = next; changed = true }
        } else if format == .chat, has("max_completion_tokens") || has("max_tokens") {
            let current = body["max_completion_tokens"] != nil ? "max_completion_tokens" : "max_tokens"
            let next = current == "max_tokens" ? "max_completion_tokens" : "max_tokens"
            if maxTokensField[key] == nil || maxTokensField[key] == current { maxTokensField[key] = next; changed = true }
        } else if has("developer"), systemRole[key] != "system" {
            systemRole[key] = "system"; changed = true
        } else if has("cache_control") || has("prompt_cache") || has("cachepoint") || has("cache point") || has("caching"),
                  !noCachePoint.contains(key) {
            noCachePoint.insert(key); changed = true
        } else if let field = Self.rejectedField(m), body[field] != nil, !(dropFields[key]?.contains(field) ?? false) {
            dropFields[key, default: []].insert(field); changed = true
        }
        let snapshot = snapshotLocked()
        lock.unlock()
        if changed { persist(snapshot, key: key, message: m) }
        return changed
    }

    /// "Unrecognized request argument supplied: store", "Unsupported parameter: 'store'", "unknown field `store`",
    /// "store: Extra inputs are not permitted" → "store".
    static func rejectedField(_ m: String) -> String? {
        let patterns = [#"(?i)unrecognized request arguments? supplied:\s*([A-Za-z_]+)"#,
                        #"(?i)unsupported parameter:?\s*['"`]?([A-Za-z_]+)"#,
                        #"(?i)unknown (?:field|parameter|name)[^A-Za-z_]*['"`]?([A-Za-z_]+)"#,
                        #"(?i)['"`]?([A-Za-z_]+)['"`]?:? extra inputs are not permitted"#,
                        #"\[param: ([A-Za-z_]+)\]"#]
        for p in patterns {
            if let r = m.range(of: p, options: .regularExpression) {
                let s = String(m[r])
                if let g = try? NSRegularExpression(pattern: p).firstMatch(in: s, range: NSRange(s.startIndex..., in: s)),
                   g.numberOfRanges > 1, let rr = Range(g.range(at: 1), in: s) { return String(s[rr]) }
            }
        }
        return nil
    }

    // MARK: -

    /// Anthropic `thinking.type` learning (lock held). Uses the value the error suggests, e.g.
    /// 'To turn thinking off on this model, send "thinking": {"type": "between_tools"} instead'; otherwise omits it.
    private func learnThinking(_ m: String, key: String, current: String) -> Bool {
        let suggested = m.range(of: #"send\s+"thinking"\s*:\s*\{\s*"type"\s*:\s*"([a-z_]+)""#, options: .regularExpression)
            .flatMap { r -> String? in
                let part = String(m[r])
                guard let q = part.range(of: #""([a-z_]+)"$"#, options: .regularExpression) else { return nil }
                return String(part[q]).trimmingCharacters(in: CharacterSet(charactersIn: "\""))
            }
        let next = suggested ?? ""                       // no suggestion: stop sending the field
        if next != current { thinkingType[key] = next; return true }
        return false
    }

    private func snapshotLocked() -> [String: [String]] {
        var s = ["no_temperature": noTemperature.sorted(),
                 "thinking_type": thinkingType.map { "\($0.key)=\($0.value)" }.sorted()]
        if !noCachePoint.isEmpty { s["no_cache_point"] = noCachePoint.sorted() }
        if !reasoning.isEmpty { s["reasoning"] = reasoning.map { "\($0.key)=\($0.value)" }.sorted() }
        if !maxTokensField.isEmpty { s["max_tokens_field"] = maxTokensField.map { "\($0.key)=\($0.value)" }.sorted() }
        if !systemRole.isEmpty { s["system_role"] = systemRole.map { "\($0.key)=\($0.value)" }.sorted() }
        if !noPrewarm.isEmpty { s["no_prewarm"] = noPrewarm.sorted() }
        if !anthropicVersion.isEmpty { s["anthropic_version"] = anthropicVersion.map { "\($0.key)=\($0.value)" }.sorted() }
        let drops = dropFields.filter { !$0.value.isEmpty }
        if !drops.isEmpty { s["drop_fields"] = drops.map { "\($0.key)=\($0.value.sorted().joined(separator: ","))" }.sorted() }
        return s
    }

    private func persist(_ snapshot: [String: [String]], key: String, message: String) {
        write(snapshot)
        LLMEnv.log("llm quirk learned for \(key): \(message.prefix(120))")
    }

    private func write(_ snapshot: [String: [String]]) {
        guard let url else { return }
        let e = JSONEncoder()
        e.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        guard let data = try? e.encode(snapshot) else { return }
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? data.write(to: url, options: .atomic)
    }
}
