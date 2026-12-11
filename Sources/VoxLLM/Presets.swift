import Foundation

public struct ModelSuggestion: Identifiable, Hashable, Sendable {
    public let id: String
    public let note: String
    public init(_ id: String, _ note: String) { self.id = id; self.note = note }
}

/// A provider as offered in Settings: wire format + base URL + auth style + suggested models.
/// Suggested models come from the providers' model pages read on 2026-12-08; they are only suggestions, any model
/// id can be typed (or fetched with the provider's list-models endpoint).
public struct ProviderPreset: Identifiable, Sendable {
    public let id: String               // = AppSettings.llmProvider raw value
    public let name: String
    public let format: WireFormat
    /// Formats the user may pick for this preset (first = default).
    public let formats: [WireFormat]
    public let dialect: ChatDialect
    public let baseURL: String
    public let auth: AuthStyle
    public let keyRequired: Bool
    public let local: Bool
    public let models: [ModelSuggestion]
    public let keyURL: String?
    public let docsURL: String
    public let note: String

    public var timeout: TimeInterval { local ? LLMTimeout.local : LLMTimeout.cloud }
    public var keyEnvName: String { "VOXTYPE_\(id.uppercased())_API_KEY" }

    public static let all: [ProviderPreset] = [
        ProviderPreset(id: "bedrock", name: "Amazon Bedrock", format: .bedrock, formats: [.bedrock], dialect: .generic,
                       baseURL: "", auth: .sigv4, keyRequired: false, local: false, models: [],
                       keyURL: nil, docsURL: "https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html",
                       note: "AWS credentials from a ~/.aws profile (access keys or credential_process)"),
        ProviderPreset(id: "openai", name: "OpenAI", format: .responses, formats: [.responses, .chat], dialect: .openai,
                       baseURL: "https://api.openai.com/v1", auth: .bearer, keyRequired: true, local: false,
                       models: [ModelSuggestion("gpt-6-luna", "Most efficient, reasoning effort none (suggested)"),
                                ModelSuggestion("gpt-6.1-terra", "Fast; effort none"),
                                ModelSuggestion("gpt-5.4-mini", "Mini model; effort none"),
                                ModelSuggestion("gpt-6.2-sol", "Everyday flagship; rejects none, so effort low (slower)")],
                       keyURL: "https://platform.openai.com/api-keys", docsURL: "https://developers.openai.com/api/reference/resources/responses/methods/create",
                       note: "Responses API with store: false; Chat Completions can be selected instead"),
        ProviderPreset(id: "anthropic", name: "Anthropic", format: .anthropic, formats: [.anthropic], dialect: .generic,
                       baseURL: "https://api.anthropic.com/v1", auth: .xApiKey, keyRequired: true, local: false,
                       models: [ModelSuggestion("claude-haiku-5-5", "Fastest; thinking disabled; caches from 512 tokens (suggested)"),
                                ModelSuggestion("claude-sonnet-5-5", "Thinking off via between_tools; slower"),
                                ModelSuggestion("claude-haiku-4-5-20251001", "Older; the static prompt is below its 4,096-token cache minimum")],
                       keyURL: "https://platform.claude.com/settings/keys", docsURL: "https://platform.claude.com/docs/en/api/messages",
                       note: "anthropic-version 2026-10-21; cache_control on the static system block"),
        ProviderPreset(id: "gemini", name: "Google Gemini", format: .gemini, formats: [.gemini], dialect: .generic,
                       baseURL: "https://generativelanguage.googleapis.com/v1beta", auth: .googApiKey, keyRequired: true, local: false,
                       models: [ModelSuggestion("gemini-3.5-flash-lite", "Fastest; thinking MINIMAL (suggested)"),
                                ModelSuggestion("gemini-3.1-flash-lite", "Thinking MINIMAL"),
                                ModelSuggestion("gemini-3.8-flash", "Thinking LOW (cannot be turned off)"),
                                ModelSuggestion("gemini-4-hydrogen", "Thinking LOW (cannot be turned off); slower")],
                       keyURL: "https://aistudio.google.com/apikey", docsURL: "https://ai.google.dev/api/generate-content",
                       note: "Implicit caching only (prompts ≥ 4,096 tokens); the cleanup prompt is shorter, so it is not cached"),
        ProviderPreset(id: "openrouter", name: "OpenRouter", format: .chat, formats: [.chat, .responses], dialect: .openrouter,
                       baseURL: "https://openrouter.ai/api/v1", auth: .bearer, keyRequired: true, local: false,
                       models: [ModelSuggestion("anthropic/claude-haiku-5.5", "Claude Haiku 5.5 (cache_control on the static part)"),
                                ModelSuggestion("openai/gpt-6-luna", "GPT-6 Luna"),
                                ModelSuggestion("google/gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite"),
                                ModelSuggestion("deepseek/deepseek-v4.1-flash", "DeepSeek V4.1 Flash")],
                       keyURL: "https://openrouter.ai/settings/keys", docsURL: "https://openrouter.ai/docs/api/reference/overview",
                       note: "OpenAI-compatible; reasoning: {effort: none}"),
        ProviderPreset(id: "ollama", name: "Ollama (local)", format: .chat, formats: [.chat, .responses], dialect: .ollama,
                       baseURL: "http://localhost:11434/v1", auth: .none, keyRequired: false, local: true,
                       models: [ModelSuggestion("qwen3.5:9b", "Qwen 3.5 9B"),
                                ModelSuggestion("gemma4:12b", "Gemma 4 12B"),
                                ModelSuggestion("qwen3.8:27b", "Qwen 3.8 27B (needs a lot of memory)")],
                       keyURL: nil, docsURL: "https://docs.ollama.com/api/openai-compatibility",
                       note: "Runs on this Mac; `ollama pull <model>` first. 30 s timeout (model loading)"),
        ProviderPreset(id: "lmstudio", name: "LM Studio (local)", format: .chat, formats: [.chat, .responses], dialect: .lmstudio,
                       baseURL: "http://localhost:1234/v1", auth: .bearer, keyRequired: false, local: true,
                       models: [],
                       keyURL: nil, docsURL: "https://lmstudio.ai/docs/developer/openai-compat",
                       note: "Start the server in LM Studio (Developer tab); use Fetch models for the loaded model ids. Key only if server auth is on"),
        ProviderPreset(id: "custom", name: "Custom (OpenAI- / Anthropic-compatible)", format: .chat,
                       formats: [.chat, .responses, .anthropic], dialect: .generic,
                       baseURL: "", auth: .bearer, keyRequired: false, local: false,
                       models: [ModelSuggestion("claude-haiku-5-5", "Example: LiteLLM gateway https://llm-gateway.example.com/v1, Anthropic format")],
                       keyURL: nil, docsURL: "https://docs.litellm.ai/",
                       note: "Any gateway (LiteLLM, vLLM, llama.cpp server …): base URL up to /v1, format and auth style"),
    ]

    public static func find(_ id: String) -> ProviderPreset { all.first { $0.id == id } ?? all[0] }
}

/// What a provider is configured with (Settings), resolved against its preset.
public struct ProviderSetup: Sendable {
    public var preset: ProviderPreset
    public var format: WireFormat
    public var baseURL: String
    public var auth: AuthStyle
    public var model: String
    public var key: String?
    /// Tests / vxcheck: replaces the preset's timeout.
    public var timeoutOverride: TimeInterval?
    public init(preset: ProviderPreset, format: WireFormat? = nil, baseURL: String? = nil, auth: AuthStyle? = nil,
                model: String, key: String?) {
        self.preset = preset
        self.format = format.flatMap { preset.formats.contains($0) ? $0 : nil } ?? preset.format
        let b = (baseURL ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        self.baseURL = Self.normalizedBaseURL(b.isEmpty ? preset.baseURL : b, format: self.format)
        // Custom endpoints in Anthropic format default to x-api-key only when nothing was chosen.
        self.auth = auth ?? preset.auth
        self.model = model.trimmingCharacters(in: .whitespacesAndNewlines)
        self.key = key
    }
    /// A base URL given as just a host ("https://gateway.example.com" or with a trailing "/") gets "/v1" for the
    /// OpenAI and Anthropic formats: their paths are /v1/responses, /v1/chat/completions and /v1/messages, and
    /// OpenAI-compatible servers (LiteLLM, vLLM, llama.cpp, Ollama, LM Studio) serve them under /v1. A URL that already
    /// has a path is used as typed. Gemini and Bedrock are left alone.
    public static func normalizedBaseURL(_ raw: String, format: WireFormat) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        while s.hasSuffix("/") { s.removeLast() }
        guard [.responses, .chat, .anthropic].contains(format), let u = URL(string: s), u.host != nil,
              u.path.isEmpty || u.path == "/", u.query == nil else { return s }
        return s + "/v1"
    }

    /// The URL a request goes to (shown in Settings), or nil when the base URL is not usable.
    public var requestURL: String? {
        let path: String
        switch format {
        case .responses: path = "responses"
        case .chat: path = "chat/completions"
        case .anthropic: path = "messages"
        case .gemini: path = "models/\(model.isEmpty ? "<model>" : model):generateContent"
        case .bedrock: return nil
        }
        return (try? endpoint(baseURL, path))?.absoluteString
    }

    /// Dialect: presets fix it; a custom endpoint pointing at a known host behaves like that host.
    public var dialect: ChatDialect {
        if preset.id != "custom" { return preset.dialect }
        let host = URL(string: baseURL)?.host ?? ""
        if host == "api.openai.com" { return .openai }
        if host.hasSuffix("openrouter.ai") { return .openrouter }
        return .generic
    }
    public var quirkKey: String { "\(preset.id):\(model)" }
    public var capability: Capability { Capabilities.defaults(format: format, dialect: dialect, model: model) }
    public var timeout: TimeInterval { timeoutOverride ?? preset.timeout }

    /// The adapter for this setup (Bedrock is created by the app with its AWS profile / region).
    public func makeClient() throws -> CloudLLM {
        if model.isEmpty { throw LLMError.notConfigured("No model set for \(preset.name)") }
        if format != .bedrock, baseURL.isEmpty { throw LLMError.notConfigured("No base URL set for \(preset.name)") }
        if preset.keyRequired, (key ?? "").isEmpty {
            throw LLMError.notConfigured("No API key for \(preset.name): add it in Settings → Models (stored in the Keychain)")
        }
        switch format {
        case .responses: return OpenAIResponsesLLM(setup: self)
        case .chat: return OpenAIChatLLM(setup: self)
        case .anthropic: return AnthropicLLM(setup: self)
        case .gemini: return GeminiLLM(setup: self)
        case .bedrock: throw LLMError.notConfigured("Bedrock is created with its AWS profile")
        }
    }

    var authHeaders: [String: String] { auth.headers(key) }
}
