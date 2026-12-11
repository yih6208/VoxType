import Foundation

/// Request / response format an adapter speaks.
public enum WireFormat: String, Codable, CaseIterable, Sendable, Identifiable {
    case bedrock        // Amazon Bedrock Converse (SigV4)
    case responses      // OpenAI Responses API, POST {base}/responses
    case chat           // OpenAI Chat Completions, POST {base}/chat/completions (also OpenAI-compatible servers)
    case anthropic      // Anthropic Messages API, POST {base}/messages
    case gemini         // Google Gemini API generateContent, POST {base}/models/{model}:generateContent
    public var id: String { rawValue }
    public var label: String {
        switch self {
        case .bedrock: return "Amazon Bedrock Converse"
        case .responses: return "OpenAI Responses (/v1/responses)"
        case .chat: return "OpenAI Chat Completions (/v1/chat/completions)"
        case .anthropic: return "Anthropic Messages (/v1/messages)"
        case .gemini: return "Google Gemini generateContent"
        }
    }
}

/// Server behind an OpenAI-style endpoint: decides the optional fields that are sent (each server documents a
/// different subset, see docs/llm-providers.md).
public enum ChatDialect: String, Codable, Sendable {
    case openai, openrouter, ollama, lmstudio, generic
}

public enum AuthStyle: String, Codable, CaseIterable, Sendable, Identifiable {
    case bearer          // Authorization: Bearer <key>   (OpenAI, OpenRouter, LM Studio, LiteLLM)
    case xApiKey         // x-api-key: <key>              (Anthropic)
    case googApiKey      // x-goog-api-key: <key>         (Gemini)
    case none            // no key (local servers)
    case sigv4           // AWS credentials from ~/.aws (Bedrock)
    public var id: String { rawValue }
    public var label: String {
        switch self {
        case .bearer: return "Authorization: Bearer"
        case .xApiKey: return "x-api-key"
        case .googApiKey: return "x-goog-api-key"
        case .none: return "No key"
        case .sigv4: return "AWS SigV4"
        }
    }
    func headers(_ key: String?) -> [String: String] {
        guard let key, !key.isEmpty else { return [:] }
        switch self {
        case .bearer: return ["Authorization": "Bearer \(key)"]
        case .xApiKey: return ["x-api-key": key]
        case .googApiKey: return ["x-goog-api-key": key]
        case .none, .sigv4: return [:]
        }
    }
}

/// How a provider caches the static system prompt.
public enum CacheMode: String, Codable, Sendable {
    case cachePoint          // Bedrock: {"cachePoint": {"type": "default"}} block after the static part
    case cacheControl        // Anthropic / OpenRouter / LiteLLM: "cache_control": {"type": "ephemeral"} on the static block
    case explicitBreakpoint  // OpenAI GPT-5.6+: "prompt_cache_breakpoint" on the static block, prompt_cache_options.mode explicit
    case implicitPrefix      // automatic prefix caching (OpenAI before 5.6 with prompt_cache_key, Gemini, DeepSeek …)
    case localPrefix         // local server reuses the KV cache of an identical prompt prefix
    case none
    public var label: String {
        switch self {
        case .cachePoint: return "cachePoint after static part"
        case .cacheControl: return "cache_control on static block"
        case .explicitBreakpoint: return "explicit breakpoint + prewarm"
        case .implicitPrefix: return "implicit prefix (automatic)"
        case .localPrefix: return "local KV prefix reuse"
        case .none: return "off"
        }
    }
}

/// What a provider + model accepts, pre-filled from the providers' docs (docs/llm-providers.md, read 2026-12-08)
/// and then overridden by what VoxType learned from 400 errors (LLMQuirks).
public struct Capability: Equatable, Sendable {
    /// Request field that controls reasoning / thinking (for display), e.g. "reasoning.effort".
    public var reasoningField: String?
    /// Value sent to turn reasoning off or to its minimum; nil = the field is not sent.
    public var reasoningOff: String?
    /// False when the model cannot turn reasoning off (the value above is only its minimum).
    public var reasoningCanBeOff = true
    /// Send `temperature: 0`.
    public var temperature = true
    /// Name of the output-token limit field.
    public var maxTokensField = "max_tokens"
    public var cache: CacheMode = .none
    /// The warm-up writes the static prompt to the cache (OpenAI prewarm, Anthropic max_tokens 0, Bedrock 1 token).
    public var prewarm = false
    /// Role of the system prompt message (chat / responses): "developer" or "system".
    public var systemRole = "system"
    /// Prompts below this many tokens are not cached by the provider (documented minimum), when known.
    public var minCacheTokens: Int? = nil
    public var notes: [String] = []
    public init() {}

    public var reasoningLabel: String {
        guard let f = reasoningField else { return "—" }
        guard let v = reasoningOff else { return "\(f): not sent" + (reasoningCanBeOff ? "" : " (cannot be turned off)") }
        return "\(f) = \(v)" + (reasoningCanBeOff ? "" : " (minimum; cannot be turned off)")
    }
}

/// Model-family rules from the providers' documentation. Model ids are matched without a provider prefix
/// ("anthropic/claude-haiku-5.5" = "claude-haiku-5-5").
public enum ModelFamily {
    public static func bare(_ model: String) -> String {
        var m = model.lowercased()
        if let slash = m.lastIndex(of: "/") { m = String(m[m.index(after: slash)...]) }
        for p in ["us.", "eu.", "apac.", "global.", "anthropic.", "openai.", "google."] where m.hasPrefix(p) {
            m = String(m.dropFirst(p.count))
        }
        if m.hasPrefix("anthropic.") { m = String(m.dropFirst(10)) }
        if m.hasPrefix("models/") { m = String(m.dropFirst(7)) }
        return m
    }
    /// Claude ids with dots turned into dashes (OpenRouter writes claude-haiku-5.5).
    static func claude(_ model: String) -> String? {
        let m = bare(model).replacingOccurrences(of: ".", with: "-")
        return m.contains("claude") ? m : nil
    }

    // MARK: OpenAI (reasoning guide, GPT-6 guide, model pages)

    /// Lowest documented `reasoning.effort` / `reasoning_effort`, nil for non-reasoning models.
    public static func openAIEffort(_ model: String) -> String? {
        let m = bare(model)
        if m.contains("chat-latest") || m.hasPrefix("gpt-4") || m.hasPrefix("gpt-3") || m.hasPrefix("chatgpt") { return nil }
        // GPT-6.2 Astra / Sol reject none; GPT-6 Astra and GPT-6.1 Sol support neither none nor minimal.
        if m.hasPrefix("gpt-6.2") || m.hasPrefix("gpt-6-astra") || m.hasPrefix("gpt-6.1-sol") { return "low" }
        if m.hasSuffix("-pro") || m.contains("-pro-") { return "low" }
        if m.hasPrefix("gpt-6") { return "none" }            // GPT-6 Luna, GPT-6 Sol, GPT-6.1 Terra support none
        if m.hasPrefix("gpt-5.") { return "none" }           // GPT-5.1 and later: lowest setting none
        if m.hasPrefix("gpt-5") { return "minimal" }         // original GPT-5 family
        if m.hasPrefix("gpt-oss") { return "low" }           // cannot disable thinking
        if m.hasPrefix("o1") || m.hasPrefix("o3") || m.hasPrefix("o4") { return "low" }
        return nil
    }
    public static func isOpenAI(_ model: String) -> Bool {
        let m = bare(model)
        return m.hasPrefix("gpt-") || m.hasPrefix("o1") || m.hasPrefix("o3") || m.hasPrefix("o4") || m.hasPrefix("chatgpt")
    }
    /// GPT-5.6 and later: explicit cache breakpoints, prompt_cache_options, prewarm.
    public static func openAIExplicitCache(_ model: String) -> Bool {
        let m = bare(model)
        if m.hasPrefix("gpt-6") || m.hasPrefix("gpt-7") { return true }
        if m.hasPrefix("gpt-5."), let minor = Int(m.dropFirst(6).prefix { $0.isNumber }) { return minor >= 6 }
        return false
    }

    // MARK: Anthropic (thinking, prompt caching, API versioning pages)

    /// The `thinking.type` that turns thinking off (or lowest), nil = omit; second value: can it be off.
    public static func claudeThinking(_ model: String) -> (String?, Bool) {
        guard let m = claude(model) else { return ("disabled", true) }
        if m.contains("fable") || m.contains("mythos") || m.contains("opus-5-5") { return (nil, false) }
        if m.contains("sonnet-5-5") { return ("between_tools", true) }
        if m.contains("haiku-5-5") || m.contains("opus-5") || m.contains("sonnet-5") { return ("disabled", true) }
        // Claude 4.x: thinking is off when the field is omitted.
        if m.range(of: #"-4-[0-9]"#, options: .regularExpression) != nil || m.contains("-4-") { return (nil, true) }
        return ("disabled", true)
    }
    /// Minimum cacheable prompt length on the Claude API (prompt caching page).
    public static func claudeMinCache(_ model: String) -> Int? {
        guard let m = claude(model) else { return nil }
        if m.contains("opus-4-6") || m.contains("opus-4-5") || m.contains("haiku-4-5") { return 4096 }
        if m.contains("opus-4-7") || m.contains("mythos-preview") { return 2048 }
        if m.contains("opus-4-8") || m.contains("sonnet-4-6") || m.contains("opus-4-1") || m.contains("sonnet-4") { return 1024 }
        if m.contains("sonnet-5-5") || m.contains("haiku-5-5") || m.contains("opus-5") || m.contains("fable") || m.contains("mythos") { return 512 }
        if m.contains("sonnet-5") { return 1024 }
        return nil
    }
    /// Claude models that still accept a non-default temperature (Claude 4.7 and later accept only the defaults;
    /// API version 2026-10-21 removes the parameter everywhere).
    static func claudeTemperature(_ model: String) -> Bool {
        guard let m = claude(model) else { return true }
        if m.range(of: #"claude-(haiku|sonnet|opus)-5"#, options: .regularExpression) != nil { return false }
        if m.contains("fable") || m.contains("mythos") || m.contains("opus-4-7") || m.contains("opus-4-8") { return false }
        return true
    }

    // MARK: Google Gemini (thinking guide, troubleshooting, caching pages)

    /// thinkingConfig value: "MINIMAL" / "LOW" (thinkingLevel), "budget:0" (thinkingBudget), nil = omit.
    public static func geminiThinking(_ model: String) -> (String?, Bool) {
        let m = bare(model)
        guard m.contains("gemini") else { return (nil, true) }
        if m.hasPrefix("gemini-2.5-flash-lite") { return (nil, true) }          // off by default
        if m.hasPrefix("gemini-2.5") { return ("budget:0", true) }
        if m.hasPrefix("gemini-4") { return ("LOW", false) }                     // cannot be disabled
        for p in ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3-flash"] where m.hasPrefix(p) {
            return ("MINIMAL", true)                                             // "near-off"
        }
        if m.hasPrefix("gemini-3") { return ("LOW", false) }                     // 3.8 Flash, 3.x Pro: low is the minimum
        return ("LOW", false)
    }
    /// Gemini 3.6+ and 4 ignore temperature (and will reject it); earlier Gemini 3: keep the default.
    static func geminiTemperature(_ model: String) -> Bool { bare(model).hasPrefix("gemini-2") }

    /// Temperature 0 allowed for this model through an OpenAI-style endpoint.
    static func chatTemperature(_ model: String, effort: String?) -> Bool {
        if isOpenAI(model) { return effort == nil || effort == "none" }
        if claude(model) != nil { return claudeTemperature(model) }
        if bare(model).contains("gemini") { return geminiTemperature(model) }
        return true
    }
}

public enum Capabilities {
    /// Documented defaults for a wire format / server / model (before learned quirks).
    public static func defaults(format: WireFormat, dialect: ChatDialect, model: String) -> Capability {
        var c = Capability()
        switch format {
        case .bedrock:
            c.reasoningField = ModelFamily.claude(model) != nil ? "additionalModelRequestFields.thinking.type" : nil
            c.reasoningOff = c.reasoningField == nil ? nil : "disabled"
            c.temperature = model.range(of: #"claude-(haiku|sonnet|opus)-5"#, options: .regularExpression) == nil
            c.maxTokensField = "inferenceConfig.maxTokens"
            c.cache = .cachePoint
            c.prewarm = true
        case .anthropic:
            let (t, off) = ModelFamily.claudeThinking(model)
            c.reasoningField = "thinking.type"; c.reasoningOff = t; c.reasoningCanBeOff = off
            c.temperature = false                  // removed in anthropic-version 2026-10-21
            c.maxTokensField = "max_tokens"
            c.cache = .cacheControl
            c.prewarm = true                       // max_tokens: 0 pre-warm request
            c.minCacheTokens = ModelFamily.claudeMinCache(model)
        case .gemini:
            let (t, off) = ModelFamily.geminiThinking(model)
            c.reasoningField = t?.hasPrefix("budget:") == true ? "thinkingConfig.thinkingBudget" : "thinkingConfig.thinkingLevel"
            c.reasoningOff = t; c.reasoningCanBeOff = off
            c.temperature = ModelFamily.geminiTemperature(model)
            c.maxTokensField = "maxOutputTokens"
            c.cache = .implicitPrefix
            c.minCacheTokens = ModelFamily.bare(model).hasPrefix("gemini-2") ? nil : 4096
            c.notes.append("Implicit caching only; explicit cachedContents is not used (storage fee, separate lifecycle)")
        case .responses:
            let effort = ModelFamily.openAIEffort(model)
            c.maxTokensField = "max_output_tokens"
            c.systemRole = "developer"
            switch dialect {
            case .openai, .generic:
                c.reasoningField = "reasoning.effort"; c.reasoningOff = effort
                c.reasoningCanBeOff = effort == nil || effort == "none"
                c.temperature = ModelFamily.chatTemperature(model, effort: effort)
                if dialect == .openai || ModelFamily.isOpenAI(model) {
                    let explicit = ModelFamily.openAIExplicitCache(model)
                    c.cache = explicit ? .explicitBreakpoint : .implicitPrefix
                    c.prewarm = explicit && dialect == .openai
                    c.minCacheTokens = 1024
                } else { c.cache = .implicitPrefix }
            case .ollama, .lmstudio:
                c.reasoningField = "reasoning.effort"
                c.reasoningOff = dialect == .ollama ? "none" : nil
                c.cache = .localPrefix; c.systemRole = "system"
            case .openrouter:
                c.reasoningField = "reasoning.effort"; c.reasoningOff = "none"
                c.temperature = ModelFamily.chatTemperature(model, effort: effort ?? "none")
                c.cache = ModelFamily.claude(model) != nil ? .cacheControl : .implicitPrefix
            }
        case .chat:
            let effort = ModelFamily.openAIEffort(model)
            switch dialect {
            case .openai:
                c.reasoningField = "reasoning_effort"; c.reasoningOff = effort
                c.reasoningCanBeOff = effort == nil || effort == "none"
                c.temperature = ModelFamily.chatTemperature(model, effort: effort)
                c.maxTokensField = "max_completion_tokens"
                c.systemRole = "developer"
                c.cache = ModelFamily.openAIExplicitCache(model) ? .explicitBreakpoint : .implicitPrefix
                c.minCacheTokens = 1024
            case .openrouter:
                // OpenRouter's unified `reasoning` object: effort "none" disables reasoning entirely.
                c.reasoningField = "reasoning.effort"; c.reasoningOff = "none"
                if ModelFamily.claude(model) != nil {
                    let (_, off) = ModelFamily.claudeThinking(model); c.reasoningCanBeOff = off
                }
                c.temperature = ModelFamily.chatTemperature(model, effort: effort ?? "none")
                c.maxTokensField = "max_tokens"
                let isClaude = ModelFamily.claude(model) != nil
                c.cache = isClaude ? .cacheControl : .implicitPrefix
                if isClaude { c.minCacheTokens = ModelFamily.claudeMinCache(model) }
            case .ollama:
                // reasoning_effort "none" requests think=false on thinking models; GPT-OSS cannot disable (maps to low).
                c.reasoningField = "reasoning_effort"; c.reasoningOff = "none"
                c.reasoningCanBeOff = !ModelFamily.bare(model).hasPrefix("gpt-oss")
                c.maxTokensField = "max_tokens"
                c.cache = .localPrefix
                c.prewarm = true
            case .lmstudio:
                c.reasoningField = nil
                c.maxTokensField = "max_tokens"
                c.cache = .localPrefix
                c.prewarm = true
            case .generic:
                if let effort { c.reasoningField = "reasoning_effort"; c.reasoningOff = effort; c.reasoningCanBeOff = effort == "none" }
                c.temperature = ModelFamily.chatTemperature(model, effort: effort)
                c.maxTokensField = ModelFamily.isOpenAI(model) ? "max_completion_tokens" : "max_tokens"
                let isClaude = ModelFamily.claude(model) != nil
                c.cache = isClaude ? .cacheControl : .implicitPrefix
                if isClaude { c.minCacheTokens = ModelFamily.claudeMinCache(model) }
            }
        }
        return c
    }
}
