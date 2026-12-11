import Foundation

// MARK: - Amazon Bedrock (Converse API, SigV4 with ~/.aws profiles)
// Behaviour unchanged from VoxType 0.3.2 (moved from Sources/VoxType/LLM/Providers.swift); only the return type
// now carries the token usage for the Settings test.

public struct BedrockLLM: CloudLLM {
    public let profile: String
    public let region: String
    public let model: String
    public init(profile: String, region: String, model: String) {
        self.profile = profile; self.region = region; self.model = model
    }
    public var quirkKey: String { model }

    private var host: String { "bedrock-runtime.\(region).amazonaws.com" }

    public func complete(system: (static: String, dynamic: String), user: String, maxTokens: Int,
                         quirks: LLMQuirks) async throws -> LLMReply {
        let reply = try await converse(system: system, user: user, maxTokens: maxTokens, quirks: quirks)
        let usage = Self.usage(reply["usage"] as? [String: Any])
        if let u = reply["usage"] as? [String: Any] {
            LLMEnv.log("llm tokens in=\(u["inputTokens"] ?? 0) cacheRead=\(u["cacheReadInputTokens"] ?? 0) "
                + "cacheWrite=\(u["cacheWriteInputTokens"] ?? 0) out=\(u["outputTokens"] ?? 0)")
        }
        let parts = ((reply["output"] as? [String: Any])?["message"] as? [String: Any])?["content"] as? [[String: Any]] ?? []
        return LLMReply(text: parts.compactMap { $0["text"] as? String }.joined(), usage: usage,
                        finish: reply["stopReason"] as? String)
    }

    @discardableResult
    public func warm(staticPrompt: String?, quirks: LLMQuirks) async throws -> LLMUsage? {
        // With a cache point the static prompt is written to the cache while the user is still talking, so the
        // real request reads it. Without one, sending it would only cost input tokens, so send just "ok".
        let system = staticPrompt.flatMap { quirks.sendCachePoint(model) ? ($0, "") : nil }
        let reply = try await converse(system: system, user: "ok", maxTokens: 1, quirks: quirks)
        if system != nil, let u = reply["usage"] as? [String: Any] {
            LLMEnv.log("llm warm tokens in=\(u["inputTokens"] ?? 0) cacheRead=\(u["cacheReadInputTokens"] ?? 0) "
                + "cacheWrite=\(u["cacheWriteInputTokens"] ?? 0)")
        }
        return Self.usage(reply["usage"] as? [String: Any])
    }

    static func usage(_ u: [String: Any]?) -> LLMUsage? {
        guard let u else { return nil }
        return LLMUsage(input: int(u["inputTokens"]), cacheRead: int(u["cacheReadInputTokens"]),
                        cacheWrite: int(u["cacheWriteInputTokens"]), output: int(u["outputTokens"]))
    }

    private func converse(system: (static: String, dynamic: String)?, user: String, maxTokens: Int,
                          quirks: LLMQuirks) async throws -> [String: Any] {
        for attempt in 0..<4 {
            var body: [String: Any] = ["messages": [["role": "user", "content": [["text": user]]]]]
            if let system {
                // Cache point after the static part: later requests with the same settings and vocabulary read
                // it from the prompt cache (5 min TTL, refreshed on every hit) instead of reprocessing it.
                var blocks: [[String: Any]] = [["text": system.static]]
                if quirks.sendCachePoint(model) { blocks.append(["cachePoint": ["type": "default"]]) }
                if !system.dynamic.isEmpty { blocks.append(["text": system.dynamic]) }
                body["system"] = blocks
            }
            var inf: [String: Any] = ["maxTokens": maxTokens]
            if quirks.sendTemperature(model) { inf["temperature"] = 0 }
            body["inferenceConfig"] = inf
            if model.contains("anthropic"), let thinking = quirks.thinkingOff(model) {
                body["additionalModelRequestFields"] = ["thinking": thinking]
            }
            let data = try JSONSerialization.data(withJSONObject: body)
            let creds = try await AWSCredentialStore.shared.credentials(profile: profile)
            var req = SigV4.signedRequest(host: host, pathSegments: ["model", model, "converse"], body: data,
                                          region: region, service: "bedrock", creds: creds)
            req.timeoutInterval = LLMTimeout.cloud
            do {
                return try await HTTP.json(req)
            } catch let e as LLMError {
                if case .http(let code, let msg) = e {
                    if code == 403, msg.contains("expired") || msg.contains("security token") {
                        _ = try await AWSCredentialStore.shared.credentials(profile: profile, forceRefresh: true)
                        continue
                    }
                    // Rejected optional fields come back as 400; an unsupported cachePoint as 403 AccessDenied
                    // ("... your request did not allow prompt caching").
                    if code == 400 || code == 403, attempt < 3, quirks.learn(from: e, model: model) { continue }
                }
                throw e
            }
        }
        throw LLMError.badReply("request rejected after retries")
    }
}
