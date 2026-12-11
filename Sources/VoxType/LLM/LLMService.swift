import Foundation
import VoxLLM

/// Runs the cleanup / translation step with the configured provider (called directly from the app).
@MainActor
final class LLMService {
    let quirks: LLMQuirks
    let keys = KeyStore.shared
    private var lastCall: [String: Date] = [:]
    private var warming = Set<String>()
    private var refresher: Task<Void, Never>?

    init() {
        // The adapters live in VoxLLM; point it at the app's data folder (llm_quirks.json) and app.log.
        LLMEnv.dataDir = Storage.dir
        LLMEnv.log = { AppLog.write($0) }
        quirks = LLMQuirks(file: Storage.dir.appendingPathComponent("llm_quirks.json"))
    }

    /// Provider + model + base URL + key for a non-Bedrock provider (nil for Bedrock). Uses the key only if it was
    /// already loaded (`loadKey`): never touches the Keychain, so it is safe on the main thread.
    func setup(for s: AppSettings) -> ProviderSetup? {
        guard s.llmProvider != .bedrock else { return nil }
        let preset = ProviderPreset.find(s.llmProvider.rawValue)
        let cfg = s.llmConfig(s.llmProvider)
        let model = cfg.model.isEmpty ? (preset.models.first?.id ?? "") : cfg.model
        return ProviderSetup(preset: preset, format: cfg.format.flatMap(WireFormat.init(rawValue:)), baseURL: cfg.baseURL,
                             auth: cfg.auth.flatMap(AuthStyle.init(rawValue:)), model: model,
                             key: keys.cached(preset.id)?.0)
    }

    /// Reads the current provider's API key in the background (a Keychain permission dialog must not block the UI).
    func loadKey(_ s: AppSettings) async {
        guard s.llmProvider != .bedrock else { return }
        _ = await keys.load(ProviderPreset.find(s.llmProvider.rawValue).id)
    }

    private func keyLoaded(_ s: AppSettings) -> Bool {
        s.llmProvider == .bedrock || keys.cached(ProviderPreset.find(s.llmProvider.rawValue).id) != nil
    }

    func cloud(for s: AppSettings) throws -> CloudLLM {
        switch s.llmProvider {
        case .bedrock: return BedrockLLM(profile: s.bedrockProfile, region: s.bedrockRegion, model: s.bedrockModel)
        default: return try setup(for: s)!.makeClient()
        }
    }

    private func key(_ s: AppSettings) -> String {
        switch s.llmProvider {
        case .bedrock: return "bedrock:\(s.bedrockProfile):\(s.bedrockRegion):\(s.bedrockModel)"
        default:
            let st = setup(for: s)
            return "\(s.llmProvider.rawValue):\(st?.format.rawValue ?? ""):\(st?.baseURL ?? ""):\(st?.model ?? "")"
        }
    }

    /// Documented capability of the current provider + model with the learned quirks applied (Settings table).
    func capability(for s: AppSettings) -> (Capability, [String]) {
        if s.llmProvider == .bedrock {
            var c = Capabilities.defaults(format: .bedrock, dialect: .generic, model: s.bedrockModel)
            c.temperature = quirks.sendTemperature(s.bedrockModel)
            if c.reasoningField != nil { c.reasoningOff = quirks.thinkingOff(s.bedrockModel)?["type"] }
            if !quirks.sendCachePoint(s.bedrockModel) { c.cache = .none; c.prewarm = false }
            return (c, [])
        }
        guard let st = setup(for: s) else { return (Capability(), []) }
        return (quirks.effective(st.capability, key: st.quirkKey), quirks.learnedSummary(st.quirkKey))
    }

    /// The request `run` sends, minus the per-dictation parts (uncertain spans, earlier mistakes).
    static func request(task: String, style: String, target: String, text: String, terms: [String],
                        replacements: [Replacement], s: AppSettings) -> LLMRequest {
        var req = LLMRequest(task: task, style: style, target: target, text: text, terms: terms,
                             replacements: replacements, script: s.script)
        req.language = s.language
        req.userNotes = s.llmNotes
        req.digits = s.numbersAsDigits
        return req
    }

    func run(task: String, style: String, target: String, text: String, terms: [String],
             replacements: [Replacement], uncertain: [UncertainSpan] = [], historyFixes: [String] = [],
             context: [String] = [], s: AppSettings, engine: EngineManager) async throws -> LLMResult {
        var req = Self.request(task: task, style: style, target: target, text: text, terms: terms,
                               replacements: replacements, s: s)
        req.uncertain = uncertain
        req.historyFixes = historyFixes
        req.context = context
        await loadKey(s)
        let t0 = Date()
        let reply: LLMReply
        do {
            let provider = try cloud(for: s)
            reply = try await provider.complete(system: LLMPrompt.systemParts(req), user: LLMPrompt.user(text),
                                                maxTokens: LLMPrompt.maxTokens(req), quirks: quirks)
        } catch {
            AppLog.write("llm \(key(s)) failed: \(error.localizedDescription)")
            throw error
        }
        let raw = reply.text
        lastCall[key(s)] = Date()
        var out = LLMPrompt.parse(raw, request: req, ms: Int(Date().timeIntervalSince(t0) * 1000))
        if let conv = LLMPrompt.neededConversion(out.text, req) {
            out.text = await engine.convert(out.text, script: conv)
        }
        AppLog.write("llm \(key(s)) \(out.ms) ms")
        var guarded: String? = nil, distance: Int? = nil
        if s.llmGuard {
            let g = LLMGuard.apply(transcript: text, reply: raw, result: out.text, rules: req.replacements, task: task)
            if let f = g.fired {
                AppLog.write("llm guard: \(f.distance) unlisted content edits (> 3), \(f.fixes) listed fix(es); llm=\(out.text) -> \(g.text)")
                guarded = out.text; distance = f.distance
                out.text = g.text
            }
        }
        return LLMResult(text: out.text, llm_ms: out.ms, applied: out.applied, fixed: out.fixed,
                         guarded: guarded, guardDistance: distance, usage: reply.usage, finish: reply.finish)
    }

    /// Settings → Test: two cleanup requests with the real prompt (your vocabulary and rules), so the second one
    /// shows whether the provider's prompt cache is used.
    func test(s: AppSettings, terms: [String], replacements: [Replacement], engine: EngineManager) async -> LLMTestOutcome {
        await loadKey(s)
        let samples = ["呃 那個 今天下午三點要開會 討論軟體更新", "嗯 我們明天再 review 一下那個 GitHub 的 PR 好不好"]
        var runs: [LLMTestRun] = []
        var outcome = LLMTestOutcome()
        for text in samples {
            do {
                let r = try await run(task: "clean", style: "plain", target: s.translateTarget, text: text, terms: terms,
                                      replacements: replacements, s: s, engine: engine)
                runs.append(LLMTestRun(ms: r.llm_ms, usage: r.usage, text: r.text, finish: r.finish))
            } catch {
                outcome.error = error.localizedDescription
                break
            }
        }
        outcome.runs = runs
        if let first = runs.first {
            let staticChars = LLMPrompt.systemParts(Self.request(task: "clean", style: "plain", target: s.translateTarget,
                                                                  text: "", terms: terms, replacements: replacements, s: s)).static.count
            let local = s.llmProvider == .ollama || s.llmProvider == .lmstudio
            outcome.warnings = LLMTestCheck.warnings(cap: capability(for: s).0, first: first, second: runs.dropFirst().first,
                                                     staticChars: staticChars, local: local)
        }
        AppLog.write("llm test \(key(s)): " + (outcome.error ?? runs.map { "\($0.ms) ms \($0.usage?.logLine ?? "")" }.joined(separator: " | "))
            + (outcome.warnings.isEmpty ? "" : " warnings: " + outcome.warnings.joined(separator: "; ")))
        return outcome
    }

    /// Before a dictation: if the provider has been idle for a while, open the connection and
    /// resolve credentials in the background so the real request does not pay for it.
    /// `next`: the request the coming dictation will send (without text-dependent parts); its static prompt
    /// is pre-written to the provider's prompt cache where the provider supports that.
    func warm(_ s: AppSettings, next: LLMRequest? = nil, ifIdleFor idle: TimeInterval = 120) {
        if !keyLoaded(s) {                           // read the key off the main thread first, then warm
            Task { await self.loadKey(s); self.warm(s, next: next, ifIdleFor: idle) }
            return
        }
        let k = key(s)
        if let last = lastCall[k], Date().timeIntervalSince(last) < idle { return }
        guard !warming.contains(k) else { return }
        let provider: CloudLLM
        do { provider = try cloud(for: s) } catch {
            AppLog.write("llm warm \(k) skipped: \(error.localizedDescription)"); return
        }
        warming.insert(k)
        startRefresher(s)
        let quirks = quirks
        let staticPrompt = next.map { LLMPrompt.systemParts($0).static }
        Task {
            let t = Date()
            do {
                try await provider.warm(staticPrompt: staticPrompt, quirks: quirks)
                self.lastCall[k] = Date()
                AppLog.write("llm warm \(k) in \(String(format: "%.2f", Date().timeIntervalSince(t))) s")
            } catch {
                AppLog.write("llm warm \(k) failed: \(error.localizedDescription)")
            }
            self.warming.remove(k)
        }
    }

    /// Bedrock: refresh credential_process credentials before they expire, so no dictation waits for them.
    private func startRefresher(_ s: AppSettings) {
        guard s.llmProvider == .bedrock else { refresher?.cancel(); refresher = nil; return }
        let profile = s.bedrockProfile
        refresher?.cancel()
        refresher = Task.detached {
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 60_000_000_000)
                if let dt = await AWSCredentialStore.shared.refreshIfNeeded(profile: profile) {
                    AppLog.write("aws: refreshed credentials for \(profile) in \(String(format: "%.1f", dt)) s")
                }
            }
        }
    }
}

struct LLMTestOutcome {
    var runs: [LLMTestRun] = []
    var warnings: [String] = []
    var error: String?
}
