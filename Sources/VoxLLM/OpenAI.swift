import Foundation

// OpenAI Responses API and Chat Completions (also the OpenAI-compatible path for OpenRouter, Ollama, LM Studio,
// LiteLLM and other gateways). Shapes: docs/llm-providers.md §1 and §2.

/// Cheap warm-up GET: opens the TLS connection and checks the key. 404 / 405 are fine (the route only matters for
/// the connection); 401 / 403 are reported.
func warmGET(_ url: URL, headers: [String: String], timeout: TimeInterval, secret: String?) async throws {
    do { _ = try await HTTP.get(url, headers: headers, timeout: timeout, secret: secret) }
    catch let e as LLMError {
        if let s = e.status, [404, 405].contains(s) { return }
        if case .badReply = e { return }
        throw e
    }
}

func logUsage(_ u: LLMUsage?, warm: Bool = false) {
    guard let u else { return }
    LLMEnv.log(warm ? "llm warm tokens in=\(u.input) cacheRead=\(u.cacheRead) cacheWrite=\(u.cacheWrite)" : "llm tokens \(u.logLine)")
}

/// Text of a reply with any leading <think>…</think> block removed (some local reasoning models put their
/// thinking into the content).
func stripThink(_ s: String) -> String {
    guard let r = s.range(of: #"^\s*<think>[\s\S]*?</think>\s*"#, options: .regularExpression) else { return s }
    return String(s[r.upperBound...])
}

// MARK: - Responses API

struct OpenAIResponsesLLM: CloudLLM {
    let setup: ProviderSetup
    var quirkKey: String { setup.quirkKey }

    func body(system: (static: String, dynamic: String), user: String?, maxTokens: Int, cap: Capability,
              prewarm: Bool) -> [String: Any] {
        let role = cap.systemRole
        var input: [[String: Any]] = []
        if cap.cache == .explicitBreakpoint {
            // Top-level `instructions` cannot carry a breakpoint and, from GPT-6.2 on, is appended after `input` and
            // billed uncached; the reusable part therefore goes into the first developer message.
            input.append(["role": role, "content": [["type": "input_text", "text": system.static,
                                                     "prompt_cache_breakpoint": ["mode": "explicit"]]]])
        } else {
            input.append(["role": role, "content": system.static])
        }
        if !prewarm, !system.dynamic.isEmpty { input.append(["role": role, "content": system.dynamic]) }
        if let user { input.append(["role": "user", "content": user]) }
        var b: [String: Any] = ["model": setup.model, "input": input]
        if !prewarm { b[cap.maxTokensField] = max(16, maxTokens) }     // documented minimum 16
        if let e = cap.reasoningOff { b["reasoning"] = ["effort": e] }
        if cap.temperature { b["temperature"] = 0 }
        if setup.dialect == .openai || setup.dialect == .generic { b["store"] = false }   // default true: do not keep transcripts
        if cap.cache == .explicitBreakpoint {
            var o: [String: Any] = ["mode": "explicit"]
            if prewarm { o["prewarm"] = true }
            b["prompt_cache_options"] = o
        } else if cap.cache == .implicitPrefix, setup.dialect == .openai {
            b["prompt_cache_key"] = "voxtype-cleanup"       // routes requests with the same prefix to the same cache
        }
        return b
    }

    private func send(_ build: @escaping (Capability) -> [String: Any], quirks: LLMQuirks, warm: Bool) async throws -> [String: Any] {
        let key = quirkKey, setup = setup
        return try await Send.withRetries(timeout: setup.timeout, key: key, quirks: quirks, format: .responses, build: {
            let cap = quirks.effective(setup.capability, key: key)
            var b = build(cap)
            for f in quirks.dropped(key) { b[f] = nil }
            return (try endpoint(setup.baseURL, "responses"), b, setup.authHeaders)
        }, secret: setup.key, warm: warm)
    }

    func complete(system: (static: String, dynamic: String), user: String, maxTokens: Int, quirks: LLMQuirks) async throws -> LLMReply {
        let obj = try await send({ self.body(system: system, user: user, maxTokens: maxTokens, cap: $0, prewarm: false) },
                                 quirks: quirks, warm: false)
        let reply = try Self.parse(obj)
        logUsage(reply.usage)
        return reply
    }

    func warm(staticPrompt: String?, quirks: LLMQuirks) async throws -> LLMUsage? {
        let cap = quirks.effective(setup.capability, key: quirkKey)
        if let staticPrompt, cap.prewarm, cap.cache == .explicitBreakpoint {
            // prompt_cache_options.prewarm: writes the prefix up to the breakpoint without generating output.
            let obj = try await send({ self.body(system: (staticPrompt, ""), user: nil, maxTokens: 0, cap: $0, prewarm: true) },
                                     quirks: quirks, warm: true)
            let u = Self.usage(obj["usage"] as? [String: Any])
            logUsage(u, warm: true)
            return u
        }
        try await warmGET(endpoint(setup.baseURL, "models/" + setup.model), headers: setup.authHeaders,
                          timeout: setup.timeout, secret: setup.key)
        return nil
    }

    static func usage(_ u: [String: Any]?) -> LLMUsage? {
        guard let u else { return nil }
        let d = u["input_tokens_details"] as? [String: Any]
        let total = int(u["input_tokens"]), cached = int(d?["cached_tokens"]), write = int(d?["cache_write_tokens"])
        return LLMUsage(input: max(0, total - cached - write), cacheRead: cached, cacheWrite: write,
                        output: int(u["output_tokens"]),
                        reasoning: optInt((u["output_tokens_details"] as? [String: Any])?["reasoning_tokens"]))
    }

    static func parse(_ obj: [String: Any]) throws -> LLMReply {
        if let e = obj["error"] as? [String: Any], let m = e["message"] as? String { throw LLMError.badReply(m) }
        var texts: [String] = [], refusal: String?
        for item in obj["output"] as? [[String: Any]] ?? [] where (item["type"] as? String) == "message" {
            for part in item["content"] as? [[String: Any]] ?? [] {
                switch part["type"] as? String {
                case "output_text": if let t = part["text"] as? String { texts.append(t) }
                case "refusal": refusal = part["refusal"] as? String
                default: break
                }
            }
        }
        if texts.isEmpty, let t = obj["output_text"] as? String { texts = [t] }       // some gateways
        var finish = obj["status"] as? String
        if let r = (obj["incomplete_details"] as? [String: Any])?["reason"] as? String { finish = (finish ?? "") + ":" + r }
        if texts.isEmpty, let refusal { throw LLMError.badReply("refusal: \(refusal.prefix(200))") }
        return LLMReply(text: texts.joined(), usage: usage(obj["usage"] as? [String: Any]), finish: finish)
    }
}

// MARK: - Chat Completions

struct OpenAIChatLLM: CloudLLM {
    let setup: ProviderSetup
    var quirkKey: String { setup.quirkKey }

    func body(system: (static: String, dynamic: String), user: String, maxTokens: Int, cap: Capability) -> [String: Any] {
        let content: Any
        switch cap.cache {
        case .cacheControl:
            // OpenRouter / LiteLLM: Anthropic-style breakpoint on the static text part.
            var parts: [[String: Any]] = [["type": "text", "text": system.static, "cache_control": ["type": "ephemeral"]]]
            if !system.dynamic.isEmpty { parts.append(["type": "text", "text": system.dynamic]) }
            content = parts
        case .explicitBreakpoint:
            var parts: [[String: Any]] = [["type": "text", "text": system.static, "prompt_cache_breakpoint": ["mode": "explicit"]]]
            if !system.dynamic.isEmpty { parts.append(["type": "text", "text": system.dynamic]) }
            content = parts
        default:
            content = system.static + system.dynamic      // one string: identical prefix for implicit / local KV caching
        }
        var b: [String: Any] = ["model": setup.model,
                                "messages": [["role": cap.systemRole, "content": content], ["role": "user", "content": user]]]
        b[cap.maxTokensField] = maxTokens
        if let e = cap.reasoningOff {
            if setup.dialect == .openrouter { b["reasoning"] = ["effort": e] } else { b["reasoning_effort"] = e }
        }
        if cap.temperature { b["temperature"] = 0 }
        if setup.dialect == .openai {
            if cap.cache == .explicitBreakpoint { b["prompt_cache_options"] = ["mode": "explicit"] }
            else if cap.cache == .implicitPrefix { b["prompt_cache_key"] = "voxtype-cleanup" }
        }
        return b
    }

    private func send(system: (static: String, dynamic: String), user: String, maxTokens: Int, quirks: LLMQuirks,
                      warm: Bool) async throws -> [String: Any] {
        let key = quirkKey, setup = setup
        return try await Send.withRetries(timeout: setup.timeout, key: key, quirks: quirks, format: .chat, build: {
            var b = self.body(system: system, user: user, maxTokens: maxTokens, cap: quirks.effective(setup.capability, key: key))
            for f in quirks.dropped(key) { b[f] = nil }
            return (try endpoint(setup.baseURL, "chat/completions"), b, setup.authHeaders)
        }, secret: setup.key, warm: warm)
    }

    func complete(system: (static: String, dynamic: String), user: String, maxTokens: Int, quirks: LLMQuirks) async throws -> LLMReply {
        let reply = try Self.parse(try await send(system: system, user: user, maxTokens: maxTokens, quirks: quirks, warm: false))
        logUsage(reply.usage)
        return reply
    }

    func warm(staticPrompt: String?, quirks: LLMQuirks) async throws -> LLMUsage? {
        let cap = quirks.effective(setup.capability, key: quirkKey)
        if cap.prewarm, setup.preset.local {
            // Local server: a 1-token request loads the model into memory and leaves the static prefix in its KV cache.
            let obj = try await send(system: (staticPrompt ?? "", ""), user: "ok", maxTokens: 1, quirks: quirks, warm: true)
            let u = Self.usage(obj["usage"] as? [String: Any])
            logUsage(u, warm: true)
            return u
        }
        try await warmGET(endpoint(setup.baseURL, "models/" + setup.model), headers: setup.authHeaders,
                          timeout: setup.timeout, secret: setup.key)
        return nil
    }

    static func usage(_ u: [String: Any]?) -> LLMUsage? {
        guard let u else { return nil }
        let d = u["prompt_tokens_details"] as? [String: Any]
        let total = int(u["prompt_tokens"]), cached = int(d?["cached_tokens"]), write = int(d?["cache_write_tokens"])
        return LLMUsage(input: max(0, total - cached - write), cacheRead: cached, cacheWrite: write,
                        output: int(u["completion_tokens"]),
                        reasoning: optInt((u["completion_tokens_details"] as? [String: Any])?["reasoning_tokens"]))
    }

    static func parse(_ obj: [String: Any]) throws -> LLMReply {
        if let e = obj["error"] as? [String: Any] { throw LLMError.badReply((e["message"] as? String) ?? "error") }
        guard let choice = (obj["choices"] as? [[String: Any]])?.first else { throw LLMError.badReply("no choices") }
        if let e = choice["error"] as? [String: Any] { throw LLMError.badReply((e["message"] as? String) ?? "error") }
        let msg = choice["message"] as? [String: Any]
        var text = ""
        if let s = msg?["content"] as? String { text = s }
        else if let parts = msg?["content"] as? [[String: Any]] { text = parts.compactMap { $0["text"] as? String }.joined() }
        if text.isEmpty, let r = msg?["refusal"] as? String, !r.isEmpty { throw LLMError.badReply("refusal: \(r.prefix(200))") }
        return LLMReply(text: stripThink(text), usage: usage(obj["usage"] as? [String: Any]),
                        finish: choice["finish_reason"] as? String)
    }
}
