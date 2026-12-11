// The in-process speech engine: one serial actor owns MLX (like engine/server.py's Worker thread), runs the loaded
// backend (ASRBackend.swift: Whisper = Worker.transcribe with prompt fitting, segment / hallucination filters; or
// Qwen3-ASR with its guards), adds term candidates and script conversion, loads / downloads models and frees memory
// when idle.
import Darwin
import Foundation
import MLX
import VoxOpenCC

public struct ASRSpan: Sendable, Equatable {
    public let text: String
    public let p: Double
    /// nil when the prompt had no terms (server.py leaves the key out).
    public let candidates: [String]?
}

public struct ASRResult: Sendable {
    public let text: String
    public let asrMs: Int
    public let audioS: Double
    public let uncertain: [ASRSpan]
    /// The backend's transcript before script conversion / normalisation ("" when a guard emptied it).
    public var raw: String = ""
    /// Why a guard emptied the result (Qwen3-ASR), else nil.
    public var note: String? = nil
    /// Other log line of this run (Qwen3-ASR: the context prefix was prefilled, with its time).
    public var info: String? = nil
}

public enum ASRState: Sendable, Equatable {
    case starting
    case loading(String)          // model id or a download progress line
    case ready
    case unloaded                 // idle unload: the next request reloads
    case error(String)
}

public struct ASRMemory: Sendable, Equatable {
    public var activeMB = 0, cacheMB = 0, footprintMB = 0
    /// Part of activeMB held by the context prefix cache (Qwen3-ASR), 0 when there is none.
    public var contextMB = 0
    public var idle: Double = 0
    public init() {}
}

/// Thread-safe value box.
final class Locked<T>: @unchecked Sendable {
    private var v: T
    private let lock = NSLock()
    init(_ v: T) { self.v = v }
    func get() -> T { lock.lock(); defer { lock.unlock() }; return v }
    func set(_ n: T) { lock.lock(); v = n; lock.unlock() }
    @discardableResult func update<R>(_ f: (inout T) -> R) -> R { lock.lock(); defer { lock.unlock() }; return f(&v) }
}

public actor ASREngine {
    public static let defaultModel = "david20571015/Breeze-ASR-25-mlx-q8"
    public static let sampleRate = 16000

    private let queue = DispatchSerialQueue(label: "voxtype.asr", qos: .userInitiated)
    public nonisolated var unownedExecutor: UnownedSerialExecutor { queue.asUnownedSerialExecutor() }

    private var backend: ASRBackend?
    private var modelID: String?
    private var loadTask: (id: String, token: UUID, task: Task<ASRBackend, Error>)?
    private let tokenizer: WhisperTokenizer

    // idle memory management
    private var cacheClearAfter = 30.0
    private var unloadAfter = 0.0
    private var cacheCleared = true
    private var idleTask: Task<Void, Never>?
    /// Jobs running or queued (a partial transcription is skipped when > 0); last time a job finished.
    private nonisolated let jobs = Locked((count: 0, lastUsed: DispatchTime.now().uptimeNanoseconds))
    private nonisolated let stateBox = Locked<ASRState>(.starting)
    /// Final transcriptions requested and not finished: a running live-preview pass stops early for them.
    private nonisolated let finalsWaiting = Locked(0)
    private nonisolated let loadedBox = Locked<String?>(nil)
    private nonisolated let kindBox = Locked<ASRBackendKind?>(nil)
    private nonisolated let contextBytes = Locked(0)

    private let onState: @Sendable (ASRState) -> Void
    private let log: @Sendable (String) -> Void

    /// `cacheLimitMB`: MLX keeps at most this much freed GPU memory for reuse (Memory.cacheLimit).
    public init(cacheLimitMB: Int = 512, onState: @escaping @Sendable (ASRState) -> Void = { _ in },
                log: @escaping @Sendable (String) -> Void = { _ in }) throws {
        Memory.cacheLimit = cacheLimitMB * 1_000_000
        tokenizer = try WhisperTokenizer(resources: WhisperEngine.resourcesURL)
        self.onState = onState
        self.log = log
    }

    // MARK: state (readable from any thread)

    public nonisolated var state: ASRState { stateBox.get() }
    public nonisolated var loadedModel: String? { loadedBox.get() }
    /// Backend of the loaded model (nil while nothing is loaded).
    public nonisolated var loadedKind: ASRBackendKind? { kindBox.get() }
    public nonisolated var isBusy: Bool { jobs.get().count > 0 }

    private func setState(_ s: ASRState) {
        guard stateBox.get() != s else { return }
        stateBox.set(s)
        onState(s)
    }

    /// MLX memory, the process footprint (what Activity Monitor shows) and idle seconds.
    public nonisolated func memory() -> ASRMemory {
        var m = ASRMemory()
        m.activeMB = Memory.activeMemory / 1_000_000
        m.cacheMB = Memory.cacheMemory / 1_000_000
        m.footprintMB = Self.footprintMB()
        m.contextMB = contextBytes.get() / 1_000_000
        let j = jobs.get()
        m.idle = j.count > 0 ? 0 : Double(DispatchTime.now().uptimeNanoseconds - j.lastUsed) / 1e9
        return m
    }

    public nonisolated static func footprintMB() -> Int {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        return kr == KERN_SUCCESS ? Int(info.phys_footprint / 1_000_000) : 0
    }

    // MARK: jobs

    private nonisolated func begin() { jobs.update { $0.count += 1 } }
    private nonisolated func end() {
        jobs.update { $0.count -= 1; $0.lastUsed = DispatchTime.now().uptimeNanoseconds }
    }
    /// Like Worker.try_submit: refuse when anything is running or queued.
    private nonisolated func tryBegin() -> Bool {
        jobs.update { j in
            if j.count > 0 { return false }
            j.count += 1
            return true
        }
    }

    /// Load (download if needed) and warm up `model`.
    public nonisolated func load(_ model: String) async throws {
        begin(); defer { end() }
        _ = try await ensureLoaded(model)
    }

    /// Worker.transcribe. `language` "auto" = detect; `script` tw | cn | none; `confidence` adds uncertain spans;
    /// `context`: the previous dictation(s), put at the end of the prompt.
    public nonisolated func transcribe(_ audio: [Float], model: String, language: String, prompt: String?,
                                       script: String, confidence: Bool = false, context: String? = nil) async throws -> ASRResult {
        begin(); defer { end() }
        finalsWaiting.update { $0 += 1 }
        defer { finalsWaiting.update { $0 -= 1 } }
        return try await run(audio, model: model, language: language, prompt: prompt, script: script,
                             confidence: confidence, context: context)
    }

    /// Live preview: nil (skipped, not queued) when the engine is busy; a running preview stops (nil) as soon as a
    /// final transcription is requested, so the final one never waits for it.
    public nonisolated func transcribePartial(_ audio: [Float], model: String, language: String, prompt: String?,
                                              script: String) async -> String? {
        guard tryBegin() else { return nil }
        defer { end() }
        return try? await run(audio, model: model, language: language, prompt: prompt, script: script,
                              confidence: false, context: nil, partial: true).text
    }

    /// Precompute what depends only on the prompt (Qwen3-ASR: the term list's KV cache) so the next dictation does
    /// not pay for it: after loading and after a vocabulary change. Skipped when the engine is busy or another model
    /// is loaded (the next dictation does it then).
    public nonisolated func prepare(model: String, prompt: String?) async {
        guard tryBegin() else { return }
        defer { end() }
        await prepareNow(model: model, prompt: prompt)
    }

    private func prepareNow(model: String, prompt: String?) {
        guard let w = backend, modelID == model else { return }
        if let line = w.prepare(prompt: prompt) { log(line + " (prepared)") }
        contextBytes.set(w.contextCacheBytes)
        cacheCleared = false
    }

    /// Idle thresholds in seconds (0 = never), like POST /config.
    public func configure(cacheClearAfter: Double, unloadAfter: Double) {
        self.cacheClearAfter = max(0, cacheClearAfter)
        self.unloadAfter = max(0, unloadAfter)
        log("config: cache_clear_after=\(Int(self.cacheClearAfter))s unload_after=\(Int(self.unloadAfter))s")
        startIdleMonitor()
    }

    /// Drop the model (next request reloads it).
    public func unload(reason: String = "unload") {
        let before = Memory.activeMemory + Memory.cacheMemory
        loadTask?.task.cancel()
        loadTask = nil
        backend = nil
        modelID = nil
        loadedBox.set(nil); kindBox.set(nil); contextBytes.set(0)
        Memory.clearCache()
        cacheCleared = true
        let after = Memory.activeMemory + Memory.cacheMemory
        log(String(format: "%@: unloaded models (%.2f GB -> %.2f GB)", reason, Double(before) / 1e9, Double(after) / 1e9))
        if case .error = stateBox.get() { return }
        setState(.unloaded)
    }

    // MARK: implementation (on the engine queue)

    private func ensureLoaded(_ model: String) async throws -> ASRBackend {
        if let w = backend, modelID == model { return w }
        if let lt = loadTask, lt.id == model { return try await lt.task.value }
        let task = Task { try await self.loadNow(model) }
        // a token, not the model id: a cancelled load of the same model (Reload Model) must not clear its successor
        let token = UUID()
        loadTask = (model, token, task)
        do {
            let w = try await task.value
            if loadTask?.token == token { loadTask = nil }
            return w
        } catch {
            if loadTask?.token == token { loadTask = nil }
            throw error
        }
    }

    private func loadNow(_ model: String) async throws -> ASRBackend {
        setState(.loading(model))
        log("loading ASR \(model)")
        do {
            let last = Locked(-1)
            let dir = try await ModelStore.resolve(model) { [onState, stateBox, log] frac, text in
                let pct = Int(frac * 100)
                guard last.update({ l -> Bool in if l == pct { return false }; l = pct; return true }) else { return }
                if pct % 10 == 0 { log(text) }
                stateBox.set(.loading(text)); onState(.loading(text))
            } log: { [log] m in log(m) }
            try Task.checkCancellation()
            setState(.loading(model))
            // free the previous model before loading the next one
            backend = nil; modelID = nil; loadedBox.set(nil); kindBox.set(nil); contextBytes.set(0)
            Memory.clearCache()
            let t0 = DispatchTime.now().uptimeNanoseconds
            let kind = ASRBackendKind.of(dir)
            let w: ASRBackend = kind == .qwen3 ? try QwenBackend(modelDir: dir) : try WhisperBackend(modelDir: dir, tokenizer: tokenizer)
            let t1 = DispatchTime.now().uptimeNanoseconds
            let loadedMB = Self.footprintMB()
            // warm-up: compiles the Metal kernels before the first dictation
            try w.warmUp()
            let t2 = DispatchTime.now().uptimeNanoseconds
            log(String(format: "ASR ready (%@) in %.2fs (load %.2fs, warm-up %.2fs), footprint %d MB after load, %d MB after warm-up",
                       kind.rawValue, Double(t2 - t0) / 1e9, Double(t1 - t0) / 1e9, Double(t2 - t1) / 1e9, loadedMB, Self.footprintMB()))
            backend = w
            modelID = model
            loadedBox.set(model); kindBox.set(kind)
            cacheCleared = false
            setState(.ready)
            return w
        } catch is CancellationError {
            log("loading \(model) cancelled")      // unload / Reload Model: the next load continues a partial download
            throw CancellationError()
        } catch {
            log("loading \(model) failed: \(error.localizedDescription)")
            setState(.error(error.localizedDescription))
            throw error
        }
    }

    private func run(_ audio: [Float], model: String, language: String, prompt: String?, script: String,
                     confidence: Bool, context: String?, partial: Bool = false) async throws -> ASRResult {
        if audio.count < Self.sampleRate / 4 { return ASRResult(text: "", asrMs: 0, audioS: 0, uncertain: []) }
        let w = try await ensureLoaded(model)
        if stateBox.get() == .unloaded { setState(.ready) }
        defer { cacheCleared = false }
        let promptTerms = (prompt ?? "").components(separatedBy: "、").filter { !$0.isEmpty }
        let t0 = DispatchTime.now().uptimeNanoseconds
        let waiting = finalsWaiting
        let out: BackendOutput
        do {
            out = try w.transcribe(audio, language: language, prompt: prompt, context: context, confidence: confidence,
                                   abort: partial ? { waiting.get() > 0 } : nil)
        } catch is WhisperAborted {
            log("live preview stopped after \((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000) ms: final transcription waiting")
            throw CancellationError()
        }
        if let info = out.info { log(info + (partial ? " (live preview)" : "")) }
        contextBytes.set(w.contextCacheBytes)
        if let note = out.note, !partial { log(note) }
        let raw = out.raw
        var spans = out.spans.map {
            ASRSpan(text: $0.text, p: $0.p,
                    candidates: promptTerms.isEmpty ? nil : PostProcess.termCandidates($0.text, terms: promptTerms))
        }
        let text = w.normalize(OpenCC.convertScript(raw, script: script))
        if script == "tw" || script == "cn" || w.kind != .whisper {
            spans = spans.map { ASRSpan(text: w.normalize(OpenCC.convertScript($0.text, script: script)), p: $0.p, candidates: $0.candidates) }
        }
        let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
        return ASRResult(text: text, asrMs: ms, audioS: (Double(audio.count) / Double(Self.sampleRate) * 100).rounded() / 100,
                         uncertain: spans, raw: raw, note: out.note, info: out.info)
    }

    // MARK: idle

    private func startIdleMonitor() {
        guard idleTask == nil else { return }
        idleTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                guard let self else { return }
                await self.idleTick()
            }
        }
    }

    private func idleTick() {
        let j = jobs.get()
        guard j.count == 0, loadTask == nil else { return }
        let idle = Double(DispatchTime.now().uptimeNanoseconds - j.lastUsed) / 1e9
        if unloadAfter > 0, idle >= unloadAfter, backend != nil {
            unload(reason: "idle \(Int(idle))s")
        } else if cacheClearAfter > 0, idle >= cacheClearAfter, !cacheCleared {
            let before = Memory.cacheMemory
            Memory.clearCache()
            cacheCleared = true
            log("idle \(Int(idle))s: cleared MLX cache (\(before / 1_000_000) MB)")
        }
    }
}
