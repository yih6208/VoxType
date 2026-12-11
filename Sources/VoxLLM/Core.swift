import Foundation

// VoxLLM: the cloud / local LLM adapters behind VoxType's cleanup step. Every adapter only moves text: the prompt is
// built (and the reply parsed) by the app (Sources/VoxType/LLM/Prompt.swift), identical for every provider.
// Request and response shapes follow the providers' documentation as recorded in docs/llm-providers.md.

/// Where the library keeps llm_quirks.json and how it logs. The app points both at its own folders; tools and tests
/// use the defaults (`VOXTYPE_LLM_DATA_DIR`, or the same Application Support folder the app uses) and stderr.
public enum LLMEnv {
    nonisolated(unsafe) public static var dataDir: URL = {
        if let d = ProcessInfo.processInfo.environment["VOXTYPE_LLM_DATA_DIR"], !d.isEmpty {
            return URL(fileURLWithPath: d, isDirectory: true)
        }
        let name = (Bundle.main.object(forInfoDictionaryKey: "VoxTypeDataName") as? String) ?? "VoxType"
        return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(name, isDirectory: true)
    }()
    nonisolated(unsafe) public static var log: @Sendable (String) -> Void = { msg in
        FileHandle.standardError.write(Data(("llm: " + msg + "\n").utf8))
    }
}

/// Token usage of one request, normalised for app.log (`llm tokens in=… cacheRead=… cacheWrite=… out=…`):
/// `input` = input tokens neither read from nor written to the cache (Bedrock / Anthropic report it this way;
/// OpenAI and Gemini report a total, from which cached / written tokens are subtracted).
public struct LLMUsage: Codable, Equatable, Sendable {
    public var input = 0, cacheRead = 0, cacheWrite = 0, output = 0
    /// Output tokens spent on reasoning / thinking, when the provider reports them (OpenAI, Gemini).
    public var reasoning: Int? = nil
    public init(input: Int = 0, cacheRead: Int = 0, cacheWrite: Int = 0, output: Int = 0, reasoning: Int? = nil) {
        self.input = input; self.cacheRead = cacheRead; self.cacheWrite = cacheWrite; self.output = output
        self.reasoning = reasoning
    }
    public var logLine: String {
        "in=\(input) cacheRead=\(cacheRead) cacheWrite=\(cacheWrite) out=\(output)" + (reasoning.map { " reasoning=\($0)" } ?? "")
    }
    public var totalInput: Int { input + cacheRead + cacheWrite }
}

public struct LLMReply: Sendable {
    public var text: String
    public var usage: LLMUsage?
    /// Provider's stop reason (stop_reason / finish_reason / finishReason / status), for warnings.
    public var finish: String?
    public init(text: String, usage: LLMUsage? = nil, finish: String? = nil) {
        self.text = text; self.usage = usage; self.finish = finish
    }
}

/// A cloud (or local) LLM endpoint. Implementations only move text; prompt building and reply parsing are shared.
public protocol CloudLLM: Sendable {
    /// "provider:model" — key for learned quirks and for the app's idle / warm-up bookkeeping.
    var quirkKey: String { get }
    /// Send one system + user message, return the reply. The system prompt comes in two parts:
    /// `system.static` is the same for every request (providers may cache it), `system.dynamic` follows it.
    func complete(system: (static: String, dynamic: String), user: String, maxTokens: Int,
                  quirks: LLMQuirks) async throws -> LLMReply
    /// Make the next call fast: credentials, TLS and, when given and supported, the prompt cache for
    /// `staticPrompt` (the static part the next request will send). Must be cheap.
    @discardableResult
    func warm(staticPrompt: String?, quirks: LLMQuirks) async throws -> LLMUsage?
}

public enum LLMError: LocalizedError {
    case http(Int, String), badReply(String), notConfigured(String)
    public var errorDescription: String? {
        switch self {
        case .http(let code, let msg): return "HTTP \(code): \(msg)"
        case .badReply(let m): return "Unexpected reply: \(m)"
        case .notConfigured(let m): return m
        }
    }
    public var message: String { if case .http(_, let m) = self { return m }; return localizedDescription }
    public var status: Int? { if case .http(let c, _) = self { return c }; return nil }
}

public enum LLMTimeout {
    /// A dictation should not hang on a slow network; after this the transcript is pasted instead.
    public static let cloud: TimeInterval = 12
    /// Local servers (Ollama, LM Studio) may have to load the model into memory on the first request.
    public static let local: TimeInterval = 30
}

/// Shared JSON-over-HTTPS helper.
public enum HTTP {
    public static let session: URLSession = {
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 60
        c.httpMaximumConnectionsPerHost = 4
        return URLSession(configuration: c)
    }()

    /// Error message from any of the documented error shapes:
    /// OpenAI / OpenRouter / Gemini / Anthropic `{"error": {"message": …}}` (Anthropic adds `"type": "error"`),
    /// Bedrock `{"message": …}` / `{"Message": …}`, plain `{"error": "…"}` (Ollama, LiteLLM), else the raw body.
    public static func errorMessage(_ data: Data) -> String {
        let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        if let e = obj?["error"] as? [String: Any] {
            var m = (e["message"] as? String) ?? ""
            // OpenRouter puts the upstream provider's text in error.metadata.raw.
            if let raw = (e["metadata"] as? [String: Any])?["raw"] as? String, !raw.isEmpty { m += " (" + raw.prefix(300) + ")" }
            if let p = e["param"] as? String, !p.isEmpty, !m.contains(p) { m += " [param: \(p)]" }
            if !m.isEmpty { return m }
        }
        return (obj?["message"] as? String) ?? (obj?["Message"] as? String) ?? (obj?["error"] as? String)
            ?? String(data: data, encoding: .utf8)?.prefix(300).description ?? ""
    }

    public static func json(_ req: URLRequest, secret: String? = nil) async throws -> [String: Any] {
        let (data, resp) = try await session.data(for: req)
        let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(code) else {
            throw LLMError.http(code, Redact.text(errorMessage(data) + notFoundHint(code, req), secret: secret))
        }
        guard let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw LLMError.badReply(String(data: data, encoding: .utf8)?.prefix(200).description ?? "")
        }
        return obj
    }

    /// A 404 almost always means a wrong base URL (or model id): name the URL that was requested, and suggest /v1
    /// when its path has none (e.g. base URL "https://gateway.example.com/" → POST .../messages).
    static func notFoundHint(_ code: Int, _ req: URLRequest) -> String {
        guard code == 404, let url = req.url else { return "" }
        var u = URLComponents(url: url, resolvingAgainstBaseURL: false)
        u?.query = nil                                      // never echo query parameters (some carry keys)
        let shown = u?.string ?? url.absoluteString
        var hint = " — \(req.httpMethod ?? "GET") \(shown) was not found."
        let host = url.host ?? ""
        if !url.path.contains("/v1"), !host.hasSuffix("amazonaws.com"), !host.hasSuffix("googleapis.com") {
            hint += " Check the base URL: OpenAI- / Anthropic-compatible endpoints usually end with /v1."
        } else {
            hint += " Check the base URL and the model id."
        }
        return hint
    }

    /// GET for list / metadata endpoints (warm-up, Fetch models).
    public static func get(_ url: URL, headers: [String: String], timeout: TimeInterval, secret: String?) async throws -> [String: Any] {
        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        req.timeoutInterval = timeout
        for (k, v) in headers { req.setValue(v, forHTTPHeaderField: k) }
        return try await json(req, secret: secret)
    }

    static func post(_ url: URL, body: [String: Any], headers: [String: String], timeout: TimeInterval,
                     secret: String?) async throws -> [String: Any] {
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.httpBody = try JSONSerialization.data(withJSONObject: body, options: [.withoutEscapingSlashes])
        req.timeoutInterval = timeout
        req.setValue("application/json", forHTTPHeaderField: "content-type")
        for (k, v) in headers { req.setValue(v, forHTTPHeaderField: k) }
        return try await json(req, secret: secret)
    }
}

/// API keys never reach app.log: provider error messages that echo a key are masked.
public enum Redact {
    public static func text(_ s: String, secret: String?) -> String {
        var out = s
        if let secret, secret.count >= 6 { out = out.replacingOccurrences(of: secret, with: "***") }
        // Typical key shapes (sk-…, sk-ant-…, sk-or-…, AIza…), also when partly masked by the provider.
        out = out.replacingOccurrences(of: #"(sk-[A-Za-z0-9_\-*]{6,}|AIza[0-9A-Za-z_\-]{10,})"#, with: "***",
                                       options: .regularExpression)
        return out
    }
}

/// Request plumbing shared by the HTTP adapters: retries for rejected optional fields (learned quirks) and
/// transient server errors, within one overall deadline.
enum Send {
    /// `build` makes the body for the current quirks; `learn` is asked after a 400 whether a quirk was learned.
    static func withRetries(timeout: TimeInterval, key: String, quirks: LLMQuirks, format: WireFormat,
                            build: () throws -> (URL, [String: Any], [String: String]), secret: String?,
                            warm: Bool = false) async throws -> [String: Any] {
        let deadline = Date().addingTimeInterval(timeout)
        var transientRetried = false
        for attempt in 0..<5 {
            let (url, body, headers) = try build()
            let left = max(1, deadline.timeIntervalSinceNow)
            do {
                return try await HTTP.post(url, body: body, headers: headers, timeout: left, secret: secret)
            } catch let e as LLMError {
                guard case .http(let code, _) = e else { throw e }
                if (code == 400 || code == 422), attempt < 4,
                   quirks.learn(from: e, key: key, format: format, body: body, warm: warm) { continue }
                // 5xx / 529 overloaded: one quick retry when there is time left. 429 is not retried (rate limit or
                // spend cap; the dictation pastes the transcript instead).
                if [500, 502, 503, 504, 529].contains(code), !transientRetried, deadline.timeIntervalSinceNow > 3 {
                    transientRetried = true
                    try? await Task.sleep(nanoseconds: 300_000_000)
                    continue
                }
                throw e
            }
        }
        throw LLMError.badReply("request rejected after retries")
    }
}

func int(_ v: Any?) -> Int { (v as? NSNumber)?.intValue ?? (v as? Int) ?? 0 }
func optInt(_ v: Any?) -> Int? { (v as? NSNumber)?.intValue ?? (v as? Int) }

/// Join a base URL ("https://api.openai.com/v1", with or without trailing slash) and a path ("responses").
func endpoint(_ base: String, _ path: String) throws -> URL {
    var b = base.trimmingCharacters(in: .whitespacesAndNewlines)
    while b.hasSuffix("/") { b.removeLast() }
    guard let u = URL(string: b + "/" + path), u.scheme == "http" || u.scheme == "https" else {
        throw LLMError.notConfigured("Invalid base URL: \(base)")
    }
    return u
}
