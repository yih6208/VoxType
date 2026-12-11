import Foundation

/// "Fetch models": the provider's list-models endpoint.
public enum ModelList {
    public static func fetch(_ setup: ProviderSetup) async throws -> [String] {
        var headers = setup.auth.headers(setup.key)
        switch setup.format {
        case .bedrock:
            return []
        case .gemini:
            // GET /v1beta/models → models[].name ("models/gemini-…"), only those that support generateContent.
            let obj = try await HTTP.get(try endpoint(setup.baseURL, "models?pageSize=1000"), headers: headers,
                                         timeout: setup.timeout, secret: setup.key)
            return (obj["models"] as? [[String: Any]] ?? []).compactMap { m -> String? in
                let methods = m["supportedGenerationMethods"] as? [String]
                guard methods == nil || methods!.contains("generateContent"), let n = m["name"] as? String else { return nil }
                return n.hasPrefix("models/") ? String(n.dropFirst(7)) : n
            }.sorted()
        case .anthropic:
            headers["anthropic-version"] = AnthropicAPI.version
            let obj = try await HTTP.get(try endpoint(setup.baseURL, "models?limit=1000"), headers: headers,
                                         timeout: setup.timeout, secret: setup.key)
            return ids(obj)
        case .responses, .chat:
            // OpenAI, OpenRouter, Ollama, LM Studio, LiteLLM: GET /v1/models → data[].id
            let obj = try await HTTP.get(try endpoint(setup.baseURL, "models"), headers: headers,
                                         timeout: setup.timeout, secret: setup.key)
            return ids(obj)
        }
    }
    private static func ids(_ obj: [String: Any]) -> [String] {
        (obj["data"] as? [[String: Any]] ?? []).compactMap { $0["id"] as? String }.sorted()
    }
}

/// Settings → Test: what one test request showed and what looks wrong.
public struct LLMTestRun: Sendable {
    public var ms: Int
    public var usage: LLMUsage?
    public var text: String
    public var finish: String?
    public init(ms: Int, usage: LLMUsage?, text: String, finish: String?) {
        self.ms = ms; self.usage = usage; self.text = text; self.finish = finish
    }
}

public enum LLMTestCheck {
    /// Warnings for two consecutive requests with the same static prompt (`second` should read the cache).
    public static func warnings(cap: Capability, first: LLMTestRun, second: LLMTestRun?, staticChars: Int,
                                local: Bool) -> [String] {
        var w: [String] = []
        let runs = [first] + (second.map { [$0] } ?? [])
        if let r = runs.compactMap({ $0.usage?.reasoning }).max(), r > 0 {
            w.append("Reasoning not disabled: \(r) reasoning tokens" + (cap.reasoningCanBeOff ? "" : " (this model cannot turn it off)"))
        } else if !cap.reasoningCanBeOff {
            w.append("This model cannot turn reasoning off (\(cap.reasoningLabel))")
        }
        let slow = local ? 4000 : 2500
        if let fastest = runs.map(\.ms).min(), fastest > slow { w.append("Slow: \(fastest) ms (dictations wait for this)") }
        if let f = runs.compactMap(\.finish).first(where: { ["length", "max_tokens", "MAX_TOKENS", "incomplete:max_output_tokens"].contains($0) }) {
            w.append("Reply cut off (\(f)): reasoning may be using the output budget")
        }
        if let s = second?.usage {
            switch cap.cache {
            case .cachePoint, .cacheControl, .explicitBreakpoint, .implicitPrefix:
                if s.cacheRead == 0 {
                    let estTokens = staticChars / 3
                    var msg = "Cache not used on the second request"
                    if let min = cap.minCacheTokens, estTokens < min { msg += " (static prompt ≈\(estTokens) tokens, provider minimum \(min))" }
                    w.append(msg)
                }
            case .localPrefix, .none:
                break
            }
        }
        if runs.contains(where: { $0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) { w.append("Empty reply") }
        return w
    }
}
