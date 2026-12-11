import Foundation

// Anthropic Messages API and Google Gemini generateContent. Shapes: docs/llm-providers.md §3 and §4.

public enum AnthropicAPI {
    /// Current API version (versioning page, read 2026-12-08). Removes temperature / top_p / top_k.
    public static let version = "2026-10-21"
    public static let legacyVersion = "2023-06-01"
}

struct AnthropicLLM: CloudLLM {
    let setup: ProviderSetup
    var quirkKey: String { setup.quirkKey }

    func body(system: (static: String, dynamic: String), user: String, maxTokens: Int, cap: Capability,
              version: String) -> [String: Any] {
        var blocks: [[String: Any]] = [["type": "text", "text": system.static]]
        // Explicit breakpoint at the end of the static part (automatic caching would put it on the last block,
        // which changes with every dictation).
        if cap.cache == .cacheControl { blocks[0]["cache_control"] = ["type": "ephemeral"] }
        if !system.dynamic.isEmpty { blocks.append(["type": "text", "text": system.dynamic]) }
        var b: [String: Any] = ["model": setup.model, "max_tokens": maxTokens, "system": blocks,
                                "messages": [["role": "user", "content": user]]]
        if let t = cap.reasoningOff { b["thinking"] = ["type": t] }
        if cap.temperature, version == AnthropicAPI.legacyVersion { b["temperature"] = 0 }
        return b
    }

    private func send(system: (static: String, dynamic: String), user: String, maxTokens: Int, quirks: LLMQuirks,
                      warm: Bool) async throws -> [String: Any] {
        let key = quirkKey, setup = setup
        return try await Send.withRetries(timeout: setup.timeout, key: key, quirks: quirks, format: .anthropic, build: {
            let cap = quirks.effective(setup.capability, key: key)
            let version = quirks.anthropicVersion(key, default: AnthropicAPI.version)
            // Learned "no prewarm": the warm-up asks for 1 token instead of 0.
            let limit = (warm && maxTokens == 0 && !cap.prewarm) ? 1 : maxTokens
            var b = self.body(system: system, user: user, maxTokens: limit, cap: cap, version: version)
            for f in quirks.dropped(key) { b[f] = nil }
            var h = setup.authHeaders
            h["anthropic-version"] = version
            return (try endpoint(setup.baseURL, "messages"), b, h)
        }, secret: setup.key, warm: warm)
    }

    func complete(system: (static: String, dynamic: String), user: String, maxTokens: Int, quirks: LLMQuirks) async throws -> LLMReply {
        let reply = try Self.parse(try await send(system: system, user: user, maxTokens: maxTokens, quirks: quirks, warm: false))
        logUsage(reply.usage)
        return reply
    }

    func warm(staticPrompt: String?, quirks: LLMQuirks) async throws -> LLMUsage? {
        let cap = quirks.effective(setup.capability, key: quirkKey)
        if let staticPrompt, cap.cache == .cacheControl {
            // Pre-warming: max_tokens 0 reads the prompt and writes the cache at the breakpoint, no output is billed.
            // Same thinking configuration as the real requests (it is part of the cached prefix).
            let obj = try await send(system: (staticPrompt, ""), user: "warmup", maxTokens: 0, quirks: quirks, warm: true)
            let u = Self.usage(obj["usage"] as? [String: Any])
            logUsage(u, warm: true)
            return u
        }
        var h = setup.authHeaders
        h["anthropic-version"] = quirks.anthropicVersion(quirkKey, default: AnthropicAPI.version)
        try await warmGET(endpoint(setup.baseURL, "models/" + setup.model), headers: h, timeout: setup.timeout, secret: setup.key)
        return nil
    }

    static func usage(_ u: [String: Any]?) -> LLMUsage? {
        guard let u else { return nil }
        return LLMUsage(input: int(u["input_tokens"]), cacheRead: int(u["cache_read_input_tokens"]),
                        cacheWrite: int(u["cache_creation_input_tokens"]), output: int(u["output_tokens"]))
    }

    static func parse(_ obj: [String: Any]) throws -> LLMReply {
        if (obj["type"] as? String) == "error" {
            throw LLMError.badReply(((obj["error"] as? [String: Any])?["message"] as? String) ?? "error")
        }
        let text = (obj["content"] as? [[String: Any]] ?? [])
            .filter { ($0["type"] as? String) == "text" }.compactMap { $0["text"] as? String }.joined()
        return LLMReply(text: text, usage: usage(obj["usage"] as? [String: Any]), finish: obj["stop_reason"] as? String)
    }
}

// MARK: - Gemini

struct GeminiLLM: CloudLLM {
    let setup: ProviderSetup
    var quirkKey: String { setup.quirkKey }
    private var modelPath: String { setup.model.hasPrefix("models/") ? setup.model : "models/" + setup.model }

    func body(system: (static: String, dynamic: String), user: String, maxTokens: Int, cap: Capability) -> [String: Any] {
        // Static part first: implicit caching matches the request's token prefix.
        var parts: [[String: Any]] = [["text": system.static]]
        if !system.dynamic.isEmpty { parts.append(["text": system.dynamic]) }
        var gen: [String: Any] = ["maxOutputTokens": maxTokens]
        if let t = cap.reasoningOff {
            if t.hasPrefix("budget:") { gen["thinkingConfig"] = ["thinkingBudget": Int(t.dropFirst(7)) ?? 0] }
            else { gen["thinkingConfig"] = ["thinkingLevel": t] }
        }
        if cap.temperature { gen["temperature"] = 0 }
        return ["systemInstruction": ["parts": parts],
                "contents": [["role": "user", "parts": [["text": user]]]],
                "generationConfig": gen]
    }

    func complete(system: (static: String, dynamic: String), user: String, maxTokens: Int, quirks: LLMQuirks) async throws -> LLMReply {
        let key = quirkKey, setup = setup, path = modelPath
        let obj = try await Send.withRetries(timeout: setup.timeout, key: key, quirks: quirks, format: .gemini, build: {
            var b = self.body(system: system, user: user, maxTokens: maxTokens, cap: quirks.effective(setup.capability, key: key))
            for f in quirks.dropped(key) { b[f] = nil }
            return (try endpoint(setup.baseURL, path + ":generateContent"), b, setup.authHeaders)
        }, secret: setup.key)
        let reply = try Self.parse(obj)
        logUsage(reply.usage)
        return reply
    }

    func warm(staticPrompt: String?, quirks: LLMQuirks) async throws -> LLMUsage? {
        // Implicit caching cannot be pre-written cheaply (and the cleanup prompt is below the 4,096-token floor):
        // models.get only opens the connection and checks the key.
        try await warmGET(endpoint(setup.baseURL, modelPath), headers: setup.authHeaders, timeout: setup.timeout, secret: setup.key)
        return nil
    }

    static func usage(_ u: [String: Any]?) -> LLMUsage? {
        guard let u else { return nil }
        let prompt = int(u["promptTokenCount"]), cached = int(u["cachedContentTokenCount"])
        let thoughts = optInt(u["thoughtsTokenCount"])
        return LLMUsage(input: max(0, prompt - cached), cacheRead: cached, cacheWrite: 0,
                        output: int(u["candidatesTokenCount"]) + (thoughts ?? 0), reasoning: thoughts)
    }

    static func parse(_ obj: [String: Any]) throws -> LLMReply {
        guard let cand = (obj["candidates"] as? [[String: Any]])?.first else {
            let reason = (obj["promptFeedback"] as? [String: Any])?["blockReason"] as? String
            throw LLMError.badReply(reason.map { "prompt blocked: \($0)" } ?? "no candidates")
        }
        let parts = (cand["content"] as? [String: Any])?["parts"] as? [[String: Any]] ?? []
        let text = parts.filter { ($0["thought"] as? Bool) != true }.compactMap { $0["text"] as? String }.joined()
        return LLMReply(text: text, usage: usage(obj["usageMetadata"] as? [String: Any]), finish: cand["finishReason"] as? String)
    }
}
