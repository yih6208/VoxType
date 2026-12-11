import Foundation
import XCTest
@testable import VoxLLM

/// Every adapter against Tools/llm-mock/mock_server.py, which checks the request against the documented shape
/// (unknown fields, types, headers) and answers like the provider, including its error bodies.
final class MockServer: @unchecked Sendable {
    static let shared = MockServer()
    let port: Int
    private let process: Process

    private init() {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        p.arguments = ["python3", root.appendingPathComponent("Tools/llm-mock/mock_server.py").path, "--port", "0"]
        let out = Pipe()
        p.standardOutput = out
        try! p.run()
        process = p
        var line = ""
        let h = out.fileHandleForReading
        while !line.contains("\n") { line += String(data: h.availableData, encoding: .utf8) ?? "" }
        port = Int(line.trimmingCharacters(in: .whitespacesAndNewlines).split(separator: " ").last!)!
        atexit { MockServer.shared.process.terminate() }
    }

    var v1: String { "http://127.0.0.1:\(port)/v1" }
    var v1beta: String { "http://127.0.0.1:\(port)/v1beta" }

    func reset() {
        var r = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/__reset")!)
        r.httpMethod = "POST"
        _ = try? syncData(r)
    }
    func requests() -> [[String: Any]] {
        let d = try! syncData(URLRequest(url: URL(string: "http://127.0.0.1:\(port)/__requests")!))
        return (try! JSONSerialization.jsonObject(with: d)) as! [[String: Any]]
    }
    var posts: [[String: Any]] { requests().filter { ($0["method"] as? String) == "POST" } }

    private func syncData(_ r: URLRequest) throws -> Data {
        let sem = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var out: Data?
        URLSession.shared.dataTask(with: r) { d, _, _ in out = d; sem.signal() }.resume()
        sem.wait()
        return out ?? Data()
    }
}

final class VoxLLMTests: XCTestCase {
    let mock = MockServer.shared
    // ~1,700 tokens of static prompt (above the 1,024-token OpenAI minimum), like the real cleanup prompt.
    let staticPart = "You clean up dictated text.\n" + (1...120).map { "- Rule \($0): keep the speaker's words unless rule \($0) applies." }.joined(separator: "\n")
    let user = "<transcript>\n呃 那個 今天下午三點開會\n</transcript>"

    override func setUp() { mock.reset() }

    func setup(_ preset: String, model: String, format: WireFormat? = nil, auth: AuthStyle? = nil, key: String? = "test-key",
               base: String? = nil) -> ProviderSetup {
        let p = ProviderPreset.find(preset)
        let b = base ?? (p.format == .gemini ? mock.v1beta : mock.v1)
        return ProviderSetup(preset: p, format: format, baseURL: b, auth: auth, model: model, key: key)
    }

    func call(_ s: ProviderSetup, quirks: LLMQuirks = LLMQuirks(file: nil), dynamic: String = "\nUncertain: none") async throws -> LLMReply {
        try await s.makeClient().complete(system: (staticPart, dynamic), user: user, maxTokens: 800, quirks: quirks)
    }

    func lastBody() -> [String: Any] { mock.posts.last!["body"] as! [String: Any] }
    func lastHeaders() -> [String: String] { mock.posts.last!["headers"] as! [String: String] }
    func assertNoSchemaErrors(file: StaticString = #filePath, line: UInt = #line) {
        for r in mock.requests() { XCTAssertEqual((r["errors"] as? [String]) ?? [], [], "schema errors in \(r["path"]!)", file: file, line: line) }
    }

    // MARK: OpenAI Responses

    func testResponsesShapeAndExplicitCache() async throws {
        let s = setup("openai", model: "gpt-6-luna")
        let q = LLMQuirks(file: nil)
        let r1 = try await call(s, quirks: q)
        XCTAssertTrue(r1.text.contains("<result>呃 那個 今天下午三點開會</result>"))
        let b = lastBody()
        let input = b["input"] as! [[String: Any]]
        XCTAssertEqual(input.map { $0["role"] as! String }, ["developer", "developer", "user"])
        let first = (input[0]["content"] as! [[String: Any]])[0]
        XCTAssertEqual(first["type"] as? String, "input_text")
        XCTAssertEqual((first["prompt_cache_breakpoint"] as? [String: String])?["mode"], "explicit")
        XCTAssertEqual((b["reasoning"] as? [String: String])?["effort"], "none")
        XCTAssertEqual(b["temperature"] as? Int, 0)
        XCTAssertEqual(b["store"] as? Bool, false)
        XCTAssertEqual(b["max_output_tokens"] as? Int, 800)
        XCTAssertEqual((b["prompt_cache_options"] as? [String: String])?["mode"], "explicit")
        XCTAssertNil(b["instructions"])
        XCTAssertTrue(lastHeaders()["authorization"]!.hasPrefix("Bearer"))
        XCTAssertGreaterThan(r1.usage!.cacheWrite, 500)
        let r2 = try await call(s, quirks: q, dynamic: "\nUncertain: 三點")
        XCTAssertGreaterThan(r2.usage!.cacheRead, 500, "second request reads the static prefix")
        XCTAssertEqual(r2.usage!.cacheWrite, 0)
        assertNoSchemaErrors()
    }

    func testResponsesPrewarm() async throws {
        let s = setup("openai", model: "gpt-6-luna")
        let q = LLMQuirks(file: nil)
        let u = try await s.makeClient().warm(staticPrompt: staticPart, quirks: q)
        XCTAssertGreaterThan(u?.cacheWrite ?? 0, 500)
        let b = lastBody()
        XCTAssertEqual((b["prompt_cache_options"] as? [String: Any])?["prewarm"] as? Bool, true)
        XCTAssertNil(b["max_output_tokens"])
        XCTAssertEqual((b["input"] as! [[String: Any]]).count, 1, "prewarm sends the static developer message only")
        let r = try await call(s, quirks: q)
        XCTAssertGreaterThan(r.usage!.cacheRead, 500, "real request reads what the warm-up wrote")
        assertNoSchemaErrors()
    }

    func testResponsesOlderModelImplicitCache() async throws {
        let s = setup("openai", model: "gpt-5.4-mini")
        _ = try await call(s)
        let b = lastBody()
        XCTAssertNil(b["prompt_cache_options"], "explicit caching is GPT-5.6+ only")
        XCTAssertEqual(b["prompt_cache_key"] as? String, "voxtype-cleanup")
        XCTAssertTrue((b["input"] as! [[String: Any]])[0]["content"] is String)
        let r2 = try await call(s)
        XCTAssertGreaterThan(r2.usage!.cacheRead, 500)
        assertNoSchemaErrors()
    }

    func testResponsesLearnsEffortAndTemperature() async throws {
        let s = setup("openai", model: "gpt-6-luna+effortmin=low")
        let q = LLMQuirks(file: nil)
        let r = try await call(s, quirks: q)
        XCTAssertTrue(r.text.contains("<result>"))
        XCTAssertEqual((lastBody()["reasoning"] as? [String: String])?["effort"], "low")
        XCTAssertNil(lastBody()["temperature"], "temperature only with effort none")
        XCTAssertEqual(mock.posts.count, 2, "one rejected request, one retry")
        XCTAssertEqual(q.learnedSummary(s.quirkKey), ["reasoning=low"], "a learned effort above none also drops temperature")
        _ = try await call(s, quirks: q)
        XCTAssertEqual(mock.posts.count, 3, "learned: no retry needed")
    }

    func testResponsesDropsUnknownField() async throws {
        let s = setup("custom", model: "mock-model+reject=store", format: .responses)
        let q = LLMQuirks(file: nil)
        _ = try await call(s, quirks: q)
        XCTAssertNil(lastBody()["store"])
        XCTAssertTrue(q.dropped(s.quirkKey).contains("store"))
    }

    func testMockRejectsMalformedRequests() async throws {
        // The validator itself: shapes outside the documented ones answer 418 (never 400, so nothing is "learned").
        func post(_ path: String, _ body: [String: Any], _ headers: [String: String]) async throws -> Int {
            var r = URLRequest(url: URL(string: "http://127.0.0.1:\(mock.port)\(path)")!)
            r.httpMethod = "POST"
            r.httpBody = try JSONSerialization.data(withJSONObject: body)
            r.setValue("application/json", forHTTPHeaderField: "content-type")
            for (k, v) in headers { r.setValue(v, forHTTPHeaderField: k) }
            return ((try await URLSession.shared.data(for: r)).1 as! HTTPURLResponse).statusCode
        }
        let bearer = ["Authorization": "Bearer x"]
        let st1 = try await post("/v1/responses", ["model": "gpt-6-luna", "input": "hi", "max_output_tokens": 8], bearer)
        XCTAssertEqual(st1, 418)
        let st2 = try await post("/v1/responses", ["model": "gpt-6-luna", "input": "hi", "reasoning": ["effort": "off"]], bearer)
        XCTAssertEqual(st2, 418)
        let st3 = try await post("/v1/messages", ["model": "claude-haiku-5-5", "max_tokens": 10,
                                                  "messages": [["role": "user", "content": "hi"]]], ["x-api-key": "k"])
        XCTAssertEqual(st3, 418, "missing anthropic-version header")
        let st4 = try await post("/v1/chat/completions", ["model": "m", "messages": [["role": "user", "content": "hi"]],
                                                          "max_tokens": 5, "max_completion_tokens": 5], bearer)
        XCTAssertEqual(st4, 418)
        let st5 = try await post("/v1/chat/completions", ["model": "m", "messages": [["role": "user", "content": "hi"]], "foo": 1], bearer)
        XCTAssertEqual(st5, 400, "unknown top-level field: documented 400")
        let st6 = try await post("/v1beta/models/gemini-4-hydrogen:generateContent",
                                 ["contents": [["parts": [["text": "hi"]]]], "generationConfig": ["temperature": 0]], ["x-goog-api-key": "k"])
        XCTAssertEqual(st6, 418, "temperature on Gemini 4")
    }

    // MARK: Chat Completions

    func testChatOpenAI() async throws {
        let s = setup("openai", model: "gpt-6-luna", format: .chat)
        let q = LLMQuirks(file: nil)
        let r = try await call(s, quirks: q)
        XCTAssertTrue(r.text.contains("<result>"))
        let b = lastBody()
        let msgs = b["messages"] as! [[String: Any]]
        XCTAssertEqual(msgs[0]["role"] as? String, "developer")
        let parts = msgs[0]["content"] as! [[String: Any]]
        XCTAssertNotNil(parts[0]["prompt_cache_breakpoint"])
        XCTAssertEqual(b["max_completion_tokens"] as? Int, 800)
        XCTAssertNil(b["max_tokens"])
        XCTAssertEqual(b["reasoning_effort"] as? String, "none")
        XCTAssertEqual((b["prompt_cache_options"] as? [String: String])?["mode"], "explicit")
        let r2 = try await call(s, quirks: q, dynamic: "\nother")
        XCTAssertGreaterThan(r2.usage!.cacheRead, 500)
        assertNoSchemaErrors()
    }

    func testChatLearnsRoleAndMaxTokensField() async throws {
        let s = setup("openai", model: "gpt-6-luna+nodeveloper+maxtokens=max_tokens", format: .chat)
        let q = LLMQuirks(file: nil)
        _ = try await call(s, quirks: q)
        let b = lastBody()
        XCTAssertEqual((b["messages"] as! [[String: Any]])[0]["role"] as? String, "system")
        XCTAssertEqual(b["max_tokens"] as? Int, 800)
        XCTAssertNil(b["max_completion_tokens"])
        XCTAssertEqual(Set(q.learnedSummary(s.quirkKey)), ["role=system", "max_tokens"])
    }

    func testOpenRouterClaude() async throws {
        let s = setup("openrouter", model: "anthropic/claude-haiku-5.5")
        let q = LLMQuirks(file: nil)
        _ = try await call(s, quirks: q)
        let b = lastBody()
        let msgs = b["messages"] as! [[String: Any]]
        XCTAssertEqual(msgs[0]["role"] as? String, "system")
        let parts = msgs[0]["content"] as! [[String: Any]]
        XCTAssertEqual((parts[0]["cache_control"] as? [String: String])?["type"], "ephemeral")
        XCTAssertNil(parts[1]["cache_control"])
        XCTAssertEqual((b["reasoning"] as? [String: String])?["effort"], "none")
        XCTAssertNil(b["reasoning_effort"])
        XCTAssertNil(b["temperature"], "Claude 5 accepts only the default temperature")
        XCTAssertEqual(b["max_tokens"] as? Int, 800)
        let r2 = try await call(s, quirks: q)
        XCTAssertGreaterThan(r2.usage!.cacheRead, 500)
        assertNoSchemaErrors()
    }

    func testOllamaLocalNoKey() async throws {
        let s = setup("ollama", model: "qwen3.5:9b+local", key: nil)
        let q = LLMQuirks(file: nil)
        _ = try await call(s, quirks: q)
        let b = lastBody()
        let msgs = b["messages"] as! [[String: Any]]
        XCTAssertEqual(msgs[0]["role"] as? String, "system")
        XCTAssertEqual(msgs[0]["content"] as? String, staticPart + "\nUncertain: none", "one string = identical prefix")
        XCTAssertEqual(b["reasoning_effort"] as? String, "none")
        XCTAssertEqual(b["temperature"] as? Int, 0)
        XCTAssertEqual(b["max_tokens"] as? Int, 800)
        XCTAssertNil(lastHeaders()["authorization"])
        // Warm-up loads the model: a 1-token request with the static prompt.
        _ = try await s.makeClient().warm(staticPrompt: staticPart, quirks: q)
        XCTAssertEqual(lastBody()["max_tokens"] as? Int, 1)
        assertNoSchemaErrors()
    }

    func testLMStudio() async throws {
        let s = setup("lmstudio", model: "qwen/qwen3.5-9b+local", key: nil)
        _ = try await call(s)
        let b = lastBody()
        XCTAssertNil(b["reasoning_effort"]); XCTAssertNil(b["reasoning"])
        XCTAssertEqual(b["max_tokens"] as? Int, 800)
        assertNoSchemaErrors()
    }

    // MARK: Anthropic

    func testAnthropicShapeWarmAndCache() async throws {
        let s = setup("anthropic", model: "claude-haiku-5-5")
        let q = LLMQuirks(file: nil)
        let w = try await s.makeClient().warm(staticPrompt: staticPart, quirks: q)
        XCTAssertGreaterThan(w?.cacheWrite ?? 0, 500)
        XCTAssertEqual(lastBody()["max_tokens"] as? Int, 0, "pre-warm with max_tokens 0")
        let h = lastHeaders()
        XCTAssertEqual(h["anthropic-version"], "2026-10-21")
        XCTAssertNotNil(h["x-api-key"])
        let r = try await call(s, quirks: q)
        XCTAssertGreaterThan(r.usage!.cacheRead, 500)
        XCTAssertEqual(r.finish, "end_turn")
        let b = lastBody()
        let sys = b["system"] as! [[String: Any]]
        XCTAssertEqual(sys.count, 2)
        XCTAssertEqual((sys[0]["cache_control"] as? [String: String])?["type"], "ephemeral")
        XCTAssertNil(sys[1]["cache_control"])
        XCTAssertEqual((b["thinking"] as? [String: String])?["type"], "disabled")
        XCTAssertNil(b["temperature"])
        assertNoSchemaErrors()
    }

    func testAnthropicLearnsThinkingType() async throws {
        let s = setup("anthropic", model: "mock-sonnet-5-5")      // not matched by the table: sends "disabled"
        let q = LLMQuirks(file: nil)
        _ = try await call(s, quirks: q)
        XCTAssertEqual((lastBody()["thinking"] as? [String: String])?["type"], "between_tools")
        XCTAssertEqual(q.learnedSummary(s.quirkKey), ["thinking=between_tools"])
        // Table entries need no learning.
        mock.reset()
        _ = try await call(setup("anthropic", model: "claude-sonnet-5-5"))
        XCTAssertEqual(mock.posts.count, 1)
        XCTAssertEqual((lastBody()["thinking"] as? [String: String])?["type"], "between_tools")
        _ = try await call(setup("anthropic", model: "claude-opus-5-5"))
        XCTAssertNil(lastBody()["thinking"], "cannot be turned off: field omitted")
    }

    func testAnthropicNoPrewarmFallsBackToOneToken() async throws {
        let s = setup("anthropic", model: "claude-haiku-5-5+noprewarm")
        let q = LLMQuirks(file: nil)
        _ = try await s.makeClient().warm(staticPrompt: staticPart, quirks: q)
        XCTAssertEqual(lastBody()["max_tokens"] as? Int, 1)
        XCTAssertEqual(q.learnedSummary(s.quirkKey), ["no prewarm"])
    }

    func testCustomAnthropicGatewayBearer() async throws {
        // Like the LiteLLM gateway: Anthropic format, Bearer auth.
        let s = setup("custom", model: "claude-haiku-5-5", format: .anthropic, auth: .bearer, key: "gw-key")
        _ = try await call(s)
        XCTAssertTrue(lastHeaders()["authorization"]!.hasPrefix("Bearer"))
        XCTAssertNil(lastHeaders()["x-api-key"])
        XCTAssertTrue(mock.posts.last!["path"] as! String == "/v1/messages")
        assertNoSchemaErrors()
    }

    // MARK: Gemini

    func testGeminiShape() async throws {
        let s = setup("gemini", model: "gemini-3.5-flash-lite")
        let r = try await call(s)
        XCTAssertTrue(r.text.contains("<result>"))
        XCTAssertEqual(mock.posts.last!["path"] as? String, "/v1beta/models/gemini-3.5-flash-lite:generateContent")
        XCTAssertNotNil(lastHeaders()["x-goog-api-key"])
        let b = lastBody()
        let parts = ((b["systemInstruction"] as! [String: Any])["parts"] as! [[String: String]])
        XCTAssertEqual(parts.map { $0["text"]! }, [staticPart, "\nUncertain: none"])
        let gen = b["generationConfig"] as! [String: Any]
        XCTAssertEqual((gen["thinkingConfig"] as? [String: String])?["thinkingLevel"], "MINIMAL")
        XCTAssertNil(gen["temperature"])
        XCTAssertEqual(gen["maxOutputTokens"] as? Int, 800)
        assertNoSchemaErrors()
        _ = try await call(setup("gemini", model: "gemini-4-hydrogen"))
        XCTAssertEqual(((lastBody()["generationConfig"] as! [String: Any])["thinkingConfig"] as? [String: String])?["thinkingLevel"], "LOW")
        _ = try await call(setup("gemini", model: "gemini-2.5-flash"))
        let g25 = lastBody()["generationConfig"] as! [String: Any]
        XCTAssertEqual((g25["thinkingConfig"] as? [String: Int])?["thinkingBudget"], 0)
        XCTAssertEqual(g25["temperature"] as? Int, 0)
        assertNoSchemaErrors()
    }

    func testGeminiLearnsThinkingLevel() async throws {
        let s = setup("gemini", model: "gemini-3.5-flash-lite+nominimal")
        let q = LLMQuirks(file: nil)
        let r = try await call(s, quirks: q)
        XCTAssertGreaterThan(r.usage!.input, 0)
        XCTAssertEqual(((lastBody()["generationConfig"] as! [String: Any])["thinkingConfig"] as? [String: String])?["thinkingLevel"], "LOW")
        XCTAssertEqual(q.learnedSummary(s.quirkKey), ["reasoning=LOW"])
    }

    func testGeminiReasoningTokensReported() async throws {
        let r = try await call(setup("gemini", model: "gemini-4-hydrogen+think=40"))
        XCTAssertEqual(r.usage?.reasoning, 40)
    }

    // MARK: Errors, retries, timeouts

    func testErrorsAreParsedAndRedacted() async throws {
        for (preset, model) in [("openai", "gpt-6-luna+status=401"), ("anthropic", "claude-haiku-5-5+status=401"),
                                ("gemini", "gemini-3.5-flash-lite+status=401")] {
            do { _ = try await call(setup(preset, model: model)); XCTFail("expected 401") }
            catch let e as LLMError {
                XCTAssertEqual(e.status, 401)
                XCTAssertFalse(e.message.isEmpty)
                XCTAssertFalse(e.message.contains("sk-mo"), "key-like text is masked: \(e.message)")
            }
        }
    }

    func testRateLimitIsNotRetried() async throws {
        do { _ = try await call(setup("openai", model: "gpt-6-luna+status=429")); XCTFail() }
        catch let e as LLMError { XCTAssertEqual(e.status, 429) }
        XCTAssertEqual(mock.posts.count, 1)
    }

    func testServerErrorRetriedOnce() async throws {
        let r = try await call(setup("anthropic", model: "claude-haiku-5-5+status=529once"))
        XCTAssertTrue(r.text.contains("<result>"))
        XCTAssertEqual(mock.posts.count, 2)
        do { _ = try await call(setup("gemini", model: "gemini-3.5-flash-lite+status=500")); XCTFail() }
        catch let e as LLMError { XCTAssertEqual(e.status, 500) }
    }

    func testTimeout() async throws {
        var s = setup("openai", model: "gpt-6-luna+slow=3")
        s.timeoutOverride = 1
        let t = Date()
        do { _ = try await call(s); XCTFail("expected a timeout") }
        catch { XCTAssertTrue((error as? URLError)?.code == .timedOut, "\(error)") }
        XCTAssertLessThan(Date().timeIntervalSince(t), 2.5)
    }

    func testMissingKeyIsNotConfigured() {
        XCTAssertThrowsError(try setup("openai", model: "gpt-6-luna", key: nil).makeClient())
        XCTAssertNoThrow(try setup("ollama", model: "x", key: nil).makeClient())
    }

    // MARK: Quirks persistence, Bedrock compatibility

    func testQuirksPersistAndKeepBedrockFormat() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let file = dir.appendingPathComponent("llm_quirks.json")
        // A 0.3.2 file.
        try #"{"no_temperature": [], "thinking_type": ["us.anthropic.claude-sonnet-5-5=between_tools"]}"#.write(to: file, atomically: true, encoding: .utf8)
        let q = LLMQuirks(file: file)
        XCTAssertEqual(q.thinkingOff("us.anthropic.claude-sonnet-5-5"), ["type": "between_tools"])
        XCTAssertEqual(q.thinkingOff("us.anthropic.claude-haiku-5-5"), ["type": "disabled"])
        XCTAssertFalse(q.sendTemperature("us.anthropic.claude-haiku-5-5"))
        XCTAssertTrue(q.sendTemperature("us.anthropic.claude-haiku-4-5-20251001-v1:0"))
        // Bedrock learning as before.
        XCTAssertTrue(q.learn(from: LLMError.http(403, "your request did not allow prompt caching"), model: "m1"))
        XCTAssertFalse(q.sendCachePoint("m1"))
        XCTAssertTrue(q.learn(from: LLMError.http(400, "temperature is not supported"), model: "m1"))
        XCTAssertFalse(q.learn(from: LLMError.http(400, "temperature is not supported"), model: "m1"))
        // Provider keys stay separate from Bedrock's.
        XCTAssertTrue(q.learn(from: LLMError.http(400, "Unsupported value: 'reasoning_effort' does not support 'none'. Supported values are: 'low'."),
                              key: "openai:gpt-x", format: .chat, body: ["reasoning_effort": "none"]))
        let q2 = LLMQuirks(file: file)
        XCTAssertEqual(q2.learnedSummary("openai:gpt-x"), ["reasoning=low"])
        XCTAssertFalse(q2.sendCachePoint("m1"))
        XCTAssertEqual(q2.thinkingOff("us.anthropic.claude-sonnet-5-5"), ["type": "between_tools"])
        let saved = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as! [String: [String]]
        XCTAssertEqual(saved["no_temperature"], ["m1"])
        XCTAssertEqual(saved["reasoning"], ["openai:gpt-x=low"])
        q2.reset("openai:gpt-x")
        XCTAssertEqual(LLMQuirks(file: file).learnedSummary("openai:gpt-x"), [])
    }

    func testRejectedFieldParsing() {
        XCTAssertEqual(LLMQuirks.rejectedField("Unrecognized request argument supplied: store"), "store")
        XCTAssertEqual(LLMQuirks.rejectedField("Unsupported parameter: 'prompt_cache_key' is not supported"), "prompt_cache_key")
        XCTAssertEqual(LLMQuirks.rejectedField("store: Extra inputs are not permitted"), "store")
        XCTAssertEqual(LLMQuirks.rejectedField(#"Invalid JSON payload received. Unknown name "labels": Cannot find field."#), "labels")
    }

    // MARK: Capability table (documented defaults)

    func testCapabilityDefaults() {
        func cap(_ f: WireFormat, _ d: ChatDialect, _ m: String) -> Capability { Capabilities.defaults(format: f, dialect: d, model: m) }
        XCTAssertEqual(cap(.responses, .openai, "gpt-6.2-sol").reasoningOff, "low")
        XCTAssertFalse(cap(.responses, .openai, "gpt-6.2-sol").temperature)
        XCTAssertEqual(cap(.responses, .openai, "gpt-6-luna").reasoningOff, "none")
        XCTAssertTrue(cap(.responses, .openai, "gpt-6-luna").temperature)
        XCTAssertEqual(cap(.responses, .openai, "gpt-6-luna").cache, .explicitBreakpoint)
        XCTAssertEqual(cap(.responses, .openai, "gpt-5.4-mini").cache, .implicitPrefix)
        XCTAssertNil(cap(.responses, .openai, "gpt-4.1").reasoningOff)
        XCTAssertEqual(cap(.anthropic, .generic, "claude-sonnet-5-5").reasoningOff, "between_tools")
        XCTAssertEqual(cap(.anthropic, .generic, "claude-haiku-5-5").reasoningOff, "disabled")
        XCTAssertEqual(cap(.anthropic, .generic, "claude-haiku-5-5").minCacheTokens, 512)
        XCTAssertNil(cap(.anthropic, .generic, "claude-haiku-4-5-20251001").reasoningOff)
        XCTAssertEqual(cap(.anthropic, .generic, "claude-haiku-4-5-20251001").minCacheTokens, 4096)
        XCTAssertFalse(cap(.anthropic, .generic, "claude-opus-5-5").reasoningCanBeOff)
        XCTAssertEqual(cap(.gemini, .generic, "gemini-3.5-flash-lite").reasoningOff, "MINIMAL")
        XCTAssertEqual(cap(.gemini, .generic, "gemini-4-hydrogen").reasoningOff, "LOW")
        XCTAssertFalse(cap(.gemini, .generic, "gemini-4-hydrogen").reasoningCanBeOff)
        XCTAssertEqual(cap(.gemini, .generic, "gemini-2.5-flash").reasoningOff, "budget:0")
        XCTAssertEqual(cap(.chat, .openrouter, "anthropic/claude-haiku-5.5").cache, .cacheControl)
        XCTAssertEqual(cap(.chat, .generic, "claude-haiku-5-5").cache, .cacheControl)
        XCTAssertEqual(cap(.chat, .openai, "gpt-6-luna").maxTokensField, "max_completion_tokens")
    }

    func testCustomDialectFromHost() {
        let p = ProviderPreset.find("custom")
        XCTAssertEqual(ProviderSetup(preset: p, baseURL: "https://api.openai.com/v1", model: "gpt-6-luna", key: nil).dialect, .openai)
        XCTAssertEqual(ProviderSetup(preset: p, baseURL: "https://llm-gateway.example.com/v1", model: "x", key: nil).dialect, .generic)
    }

    // MARK: Model lists, Keychain, test warnings

    func testModelList() async throws {
        let ids = try await ModelList.fetch(setup("custom", model: "x", format: .chat))
        XCTAssertEqual(ids, ["mock-a", "mock-b"])
        let g = try await ModelList.fetch(setup("gemini", model: "x"))
        XCTAssertEqual(g, ["gemini-3.5-flash-lite"], "only generateContent models")
        let a = try await ModelList.fetch(setup("anthropic", model: "x"))
        XCTAssertEqual(a, ["mock-a", "mock-b"])
    }

    func testKeyStore() {
        let ks = KeyStore(service: "io.github.yih6208.voxtype.unittest.\(UUID().uuidString)")
        XCTAssertEqual(ks.source("openai"), .none)
        XCTAssertNil(ks.save("sk-test-not-a-real-key", provider: "openai"))
        XCTAssertEqual(ks.key("openai").0, "sk-test-not-a-real-key")
        XCTAssertEqual(ks.source("openai"), .keychain)
        XCTAssertNil(ks.save("sk-test-replaced", provider: "openai"))
        XCTAssertEqual(ks.key("openai").0, "sk-test-replaced")
        XCTAssertTrue(ks.delete("openai"))
        XCTAssertEqual(ks.source("openai"), .none)
    }

    func testWarnings() {
        var cap = Capabilities.defaults(format: .anthropic, dialect: .generic, model: "claude-haiku-4-5-20251001")
        let first = LLMTestRun(ms: 3200, usage: LLMUsage(input: 2000, output: 30), text: "x", finish: "end_turn")
        let second = LLMTestRun(ms: 2900, usage: LLMUsage(input: 2000, output: 30), text: "x", finish: "end_turn")
        let w = LLMTestCheck.warnings(cap: cap, first: first, second: second, staticChars: 7000, local: false)
        XCTAssertTrue(w.contains { $0.hasPrefix("Slow") })
        XCTAssertTrue(w.contains { $0.contains("Cache not used") && $0.contains("4096") })
        cap = Capabilities.defaults(format: .gemini, dialect: .generic, model: "gemini-4-hydrogen")
        let r = LLMTestRun(ms: 500, usage: LLMUsage(input: 10, output: 50, reasoning: 40), text: "x", finish: "STOP")
        XCTAssertTrue(LLMTestCheck.warnings(cap: cap, first: r, second: nil, staticChars: 100, local: false)
            .contains { $0.hasPrefix("Reasoning not disabled") })
    }

    func testBaseURLNormalisation() {
        let n = ProviderSetup.normalizedBaseURL
        XCTAssertEqual(n("https://gateway.example.com/", .anthropic), "https://gateway.example.com/v1")
        XCTAssertEqual(n("https://gateway.example.com", .responses), "https://gateway.example.com/v1")
        XCTAssertEqual(n(" http://localhost:8080 ", .chat), "http://localhost:8080/v1")
        XCTAssertEqual(n("https://gateway.example.com/v1/", .chat), "https://gateway.example.com/v1")
        XCTAssertEqual(n("https://openrouter.ai/api/v1", .chat), "https://openrouter.ai/api/v1")
        XCTAssertEqual(n("https://gateway.example.com/openai", .chat), "https://gateway.example.com/openai")   // a path: as typed
        XCTAssertEqual(n("https://generativelanguage.googleapis.com", .gemini), "https://generativelanguage.googleapis.com")
        let custom = ProviderPreset.find("custom")
        let s = ProviderSetup(preset: custom, format: .anthropic, baseURL: "https://gateway.example.com/", model: "m", key: nil)
        XCTAssertEqual(s.baseURL, "https://gateway.example.com/v1")
        XCTAssertEqual(s.requestURL, "https://gateway.example.com/v1/messages")
    }

    func testNotFoundHint() {
        var r = URLRequest(url: URL(string: "https://gateway.example.com/messages?key=secret")!)
        r.httpMethod = "POST"
        let h = HTTP.notFoundHint(404, r)
        XCTAssertTrue(h.contains("POST https://gateway.example.com/messages was not found"))
        XCTAssertTrue(h.contains("usually end with /v1"))
        XCTAssertFalse(h.contains("secret"))
        r.url = URL(string: "https://gateway.example.com/v1/messages")
        XCTAssertTrue(HTTP.notFoundHint(404, r).contains("Check the base URL and the model id"))
        XCTAssertEqual(HTTP.notFoundHint(400, r), "")
    }
}
