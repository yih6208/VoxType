import Foundation
import VoxLLM
import VoxASR
import VoxOpenCC

enum EngineStatus: Equatable {
    case stopped, starting, loading(String?), ready, unloaded, error(String)
    var label: String {
        switch self {
        case .stopped: return "Engine stopped"
        case .starting: return "Engine starting…"
        case .loading(let m):
            guard let m else { return "Loading model…" }
            return m.hasPrefix("Downloading") ? m : "Loading model… " + (m as NSString).lastPathComponent
        case .ready: return "Engine ready"
        case .unloaded: return "Engine ready (models unloaded, reload on next use)"
        case .error(let e): return "Engine error: \(e)"
        }
    }
    /// Unloaded still accepts work: models reload on the next request.
    var isReady: Bool { self == .ready || self == .unloaded }
}

/// Hugging Face cache check, so the UI can show which models are already on disk.
func isModelDownloaded(_ repo: String) -> Bool { ModelStore.isDownloaded(repo) }

struct UncertainSpan: Codable, Hashable {
    let text: String
    let p: Double
    let candidates: [String]?
}

struct TranscribeResult: Decodable {
    let text: String; let asr_ms: Int; let audio_s: Double; let uncertain: [UncertainSpan]?
    var note: String? = nil      // a Qwen3-ASR guard emptied the result (speech gate / context echo)
}
struct LLMResult: Decodable {
    let text: String; let llm_ms: Int; let applied: [String]?; let fixed: [String]?
    var guarded: String? = nil       // the LLM's own result when the <check> guard replaced it
    var guardDistance: Int? = nil    // content-token edits the guard found
    var usage: LLMUsage? = nil       // provider token usage (Settings → Test)
    var finish: String? = nil        // provider stop reason
}

struct EngineMemory: Equatable {
    var activeMB = 0, cacheMB = 0, footprintMB = 0, contextMB = 0
    var idle: Double = 0
}

enum EngineError: LocalizedError {
    case notReady, badSetup(String)
    var errorDescription: String? {
        switch self {
        case .notReady: return "Engine is not ready"
        case .badSetup(let s): return s
        }
    }
}

/// Owns the in-process speech engine (VoxASR.ASREngine: Whisper or Qwen3-ASR on MLX) and publishes its state for the UI.
@MainActor
final class EngineManager: ObservableObject {
    @Published private(set) var status: EngineStatus = .stopped
    @Published private(set) var loadedASR: String?
    /// Live memory numbers; only published while the Models tab asks for them.
    @Published private(set) var memory = EngineMemory()
    var trackMemory = false {
        didSet { if trackMemory { startMemoryPolling() } else { memoryTask?.cancel(); memoryTask = nil } }
    }
    private var lastConfig: (Int, Int)?
    private var asr: ASREngine?
    private var memoryTask: Task<Void, Never>?
    /// Called on the main actor when the engine becomes ready (after a load).
    var onReady: (() -> Void)?

    var logURL: URL { Storage.logDir.appendingPathComponent("engine.log") }

    func start(settings: AppSettings) {
        status = .starting
        if asr == nil {
            do {
                let log = EngineLog(url: logURL)
                asr = try ASREngine(cacheLimitMB: 512, onState: { [weak self] s in
                    Task { @MainActor in self?.apply(s) }
                }, log: { log.write($0) })
            } catch {
                status = .error(error.localizedDescription)
                return
            }
        }
        lastConfig = nil
        configure(settings, force: true)
        ensureModels(settings)
        Task.detached { OpenCC.preload() }
    }

    /// Reload the model (Settings → Models → Reload Model / Retry; an interrupted download resumes).
    func restart(settings: AppSettings) {
        guard let asr else { start(settings: settings); return }
        status = .starting
        loadedASR = nil
        Task {
            await asr.unload(reason: "restart")
            self.ensureModels(settings)
        }
    }

    func stop() {
        guard let asr else { return }
        Task { await asr.unload(reason: "stop") }
        status = .stopped
    }

    private func apply(_ s: ASRState) {
        let next: EngineStatus
        switch s {
        case .starting: next = .starting
        case .loading(let m): next = .loading(m)
        case .ready: next = .ready
        case .unloaded: next = .unloaded
        case .error(let e): next = .error(e)
        }
        if status != next {
            status = next
            if next == .ready { onReady?() }
        }
        let loaded = asr?.loadedModel
        if loadedASR != loaded { loadedASR = loaded }
    }

    private func startMemoryPolling() {
        memoryTask?.cancel()
        memoryTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self, let asr = self.asr else { return }
                let m = asr.memory()
                let e = EngineMemory(activeMB: m.activeMB, cacheMB: m.cacheMB, footprintMB: m.footprintMB, contextMB: m.contextMB,
                                     idle: m.idle.rounded())
                if self.memory != e { self.memory = e }
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
        }
    }

    /// Idle-memory settings (on start and on change).
    func configure(_ s: AppSettings, force: Bool = false) {
        let cfg = (s.cacheClearSeconds, s.unloadSeconds)
        if !force, let last = lastConfig, last == cfg { return }
        lastConfig = cfg
        guard let asr else { return }
        Task { await asr.configure(cacheClearAfter: Double(cfg.0), unloadAfter: Double(cfg.1)) }
    }

    /// Simplified → Traditional (Taiwan) or back (OpenCC s2twp / t2s, same rules as the old engine's /convert).
    func convert(_ text: String, script: String) async -> String {
        await Task.detached { OpenCC.convertScript(text, script: script) }.value
    }

    /// Load (and warm up) the selected model; downloads it first when it is not in the Hugging Face cache.
    func ensureModels(_ s: AppSettings) {
        guard let asr else { return }
        if status == .unloaded { AppLog.write("reloading models after idle unload") }
        guard asr.loadedModel != s.asrModel || status == .unloaded else { return }
        let model = s.asrModel
        Task { try? await asr.load(model) }
    }

    // MARK: API

    func transcribe(_ audio: [Float], s: AppSettings, prompt: String, confidence: Bool = false,
                    context: String = "") async throws -> TranscribeResult {
        guard let asr else { throw EngineError.notReady }
        let r = try await TaskRole.foreground {
            try await asr.transcribe(audio, model: s.asrModel, language: s.language, prompt: prompt, script: s.script,
                                     confidence: confidence, context: context.isEmpty ? nil : context)
        }
        return TranscribeResult(text: r.text, asr_ms: r.asrMs, audio_s: r.audioS,
                                uncertain: r.uncertain.map { UncertainSpan(text: $0.text, p: $0.p, candidates: $0.candidates) },
                                note: r.note)
    }

    /// Precompute the term prompt's caches (Qwen3-ASR context KV cache); no-op for Whisper or while busy.
    func prepare(_ s: AppSettings, prompt: String) async {
        guard let asr, asr.loadedModel == s.asrModel else { return }
        await TaskRole.foreground { await asr.prepare(model: s.asrModel, prompt: prompt) }
    }

    /// Returns nil when the engine is busy (preview skipped).
    func transcribePartial(_ audio: [Float], s: AppSettings, prompt: String) async -> String? {
        guard let asr else { return nil }
        return await TaskRole.foreground {
            await asr.transcribePartial(audio, model: s.asrModel, language: s.language, prompt: prompt, script: s.script)
        }
    }
}

/// engine.log (Logs/VoxType): model loading / downloads, idle cache clear / unload.
final class EngineLog: @unchecked Sendable {
    private let h: FileHandle?
    private let lock = NSLock()
    private let fmt: DateFormatter = { let f = DateFormatter(); f.dateFormat = "HH:mm:ss"; return f }()
    init(url: URL) {
        if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
        h = try? FileHandle(forWritingTo: url)
        _ = try? h?.seekToEnd()
    }
    func write(_ s: String) {
        lock.lock(); defer { lock.unlock() }
        h?.write("\(fmt.string(from: Date())) \(s)\n".data(using: .utf8)!)
    }
}
