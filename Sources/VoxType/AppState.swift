import AppKit
import Combine
import KeyboardShortcuts
import SwiftUI
import VoxASR
import VoxLLM

extension KeyboardShortcuts.Name {
    /// Uses the mode currently selected (Transcribe / Translate).
    static let dictate = Self("dictate", default: .init(.space, modifiers: [.option]))
    /// Always translates, whatever the selected mode is.
    static let translate = Self("translate", default: .init(.space, modifiers: [.option, .shift]))
    /// Active only while recording.
    static let cancelRecording = Self("cancelRecording", default: .init(.escape))
}

enum Phase: Equatable {
    case idle
    case recording
    case transcribing
    case processing(String)      // LLM step label
    case done(String)            // short result message
    case failed(String)

    var isBusy: Bool {
        switch self {
        case .recording, .transcribing, .processing: return true
        default: return false
        }
    }
}

@MainActor
final class AppState: ObservableObject {
    static let shared = AppState()

    @Published var settings: AppSettings { didSet { settingsChanged(oldValue) } }
    @Published var vocabulary: Vocabulary {
        didSet {
            Storage.save(vocabulary, "vocabulary.json")
            if vocabulary.termStrings != oldValue.termStrings { prepareASRContext(delay: 2) }
        }
    }
    @Published fileprivate(set) var phase: Phase = .idle
    @Published private(set) var level: Float = 0
    @Published private(set) var partialText = ""
    @Published fileprivate(set) var activeMode: OutputMode = .transcribe
    @Published private(set) var elapsed: Double = 0
    /// Hybrid mode: true after a short tap, i.e. recording continues until the next press.
    @Published private(set) var latched = false
    /// HUD drag-to-place mode (Settings → General → Floating HUD).
    @Published private(set) var hudPositioning = false

    let engine = EngineManager()
    let llm = LLMService()
    let history = HistoryStore()
    private let recorder = AudioRecorder()
    private let modifierMonitor = ModifierKeyMonitor()
    private var keyHeld = false
    private var pressStoppedRecording = false
    private var pressStartedRecording = false
    private var pressStart = Date()
    fileprivate lazy var hud = HUDController(state: self)
    private lazy var suggestions = SuggestionController()
    let rejected = RejectedSuggestions()

    private var previewTask: Task<Void, Never>?
    private var tickTimer: Timer?
    private var stopping = false          // key released, still recording the tail
    private var micOpenedAt: Date?        // cold start: waiting for the first audio before the start sound
    private var warnedBluetooth = false
    private var recordStart = Date()
    private var resetTask: Task<Void, Never>?
    private var targetApp: NSRunningApplication?
    private var cancellables = Set<AnyCancellable>()

    private init() {
        settings = Storage.load(AppSettings.self, "settings.json") ?? AppSettings()
        vocabulary = Storage.load(Vocabulary.self, "vocabulary.json") ?? Vocabulary(
            terms: ["GitHub", "Kubernetes", "PostgreSQL", "PyTorch"].map(TermItem.init),
            replacements: [Replacement(from: "吉特哈伯", to: "GitHub")])

        // Qwen3-ASR: prefill the term list's KV cache as soon as the model is ready (not on the first dictation)
        engine.onReady = { [weak self] in self?.prepareASRContext(delay: 0) }
        // Re-publish nested objects so menu views refresh.
        engine.objectWillChange.sink { [weak self] _ in self?.objectWillChange.send() }.store(in: &cancellables)
        history.objectWillChange.sink { [weak self] _ in self?.objectWillChange.send() }.store(in: &cancellables)

        recorder.onLevel = { [weak self] v in
            Task { @MainActor in
                guard let self else { return }
                self.level = self.level * 0.5 + v * 0.5
            }
        }
        // A freshly opened microphone takes a moment to deliver audio: play the start sound only then, so
        // speaking at the sound never loses the first word.
        recorder.onFirstAudio = { [weak self] in
            Task { @MainActor in
                guard let self, let t = self.micOpenedAt else { return }
                self.micOpenedAt = nil
                AppLog.write("mic: first audio after \(Int(Date().timeIntervalSince(t) * 1000)) ms")
                if self.phase == .recording, !self.stopping, self.settings.playSounds { Sounds.start() }
            }
        }
    }

    /// The speech model's term prompt. Whisper keeps only the front of it (~220 tokens), so words that were misheard
    /// before go first; Qwen3-ASR reads the whole list and caches it (reordering would invalidate the cache on every
    /// change of the history ranking), so it gets the list in its own order.
    func asrPrompt(_ s: AppSettings, _ vocab: Vocabulary) -> String {
        guard ASRBackendKind.guess(s.asrModel) == .qwen3 else { return vocab.asrPrompt(priority: history.frequentTargets()) }
        let terms = vocab.termStrings
        return (s.asrTermLimit > 0 ? Array(terms.prefix(s.asrTermLimit)) : terms).joined(separator: "、")
    }

    private var prepareTask: Task<Void, Never>?
    /// After loading / a vocabulary change (debounced): let the engine precompute what depends on the term prompt.
    func prepareASRContext(delay: Double) {
        prepareTask?.cancel()
        prepareTask = Task { @MainActor [weak self] in
            if delay > 0 { try? await Task.sleep(nanoseconds: UInt64(delay * 1e9)) }
            guard let self, !Task.isCancelled else { return }
            await self.engine.prepare(self.settings, prompt: self.asrPrompt(self.settings, self.vocabulary))
        }
    }

    func launch() {
        AppLog.write("launch, task role \(TaskRole.current)")
        // Debug triggers for scripts/hud_test.sh. Any local process can post distributed notifications
        // (one of them records the microphone), so they are off unless explicitly enabled:
        //   defaults write io.github.yih6208.voxtype VoxTypeDebugHooks -bool true   (then restart VoxType)
        // Notification names start with the bundle id, so a dev build (<bundle id>.dev) and the installed
        // app never react to each other's triggers.
        let hook = Bundle.main.bundleIdentifier ?? "io.github.yih6208.voxtype"
        if UserDefaults.standard.bool(forKey: "VoxTypeDebugHooks") {
            AppLog.write("debug hooks enabled")
            // Debug: `voxtype-hud-test` (scripts/hud_test.sh) flashes the HUD for 3 s.
            DistributedNotificationCenter.default().addObserver(forName: .init(hook + ".hudtest"),
                                                                object: nil, queue: .main) { _ in
                MainActor.assumeIsolated {
                    let s = AppState.shared
                    guard !s.phase.isBusy else { return }
                    s.phase = .done("HUD test")
                    s.hud.show()
                    s.scheduleReset(after: 3)
                }
            }
            // Debug: `scripts/hud_test.sh <delay> rec` records 2.5 s, then cancels (nothing is pasted).
            DistributedNotificationCenter.default().addObserver(forName: .init(hook + ".hudtestrec"),
                                                                object: nil, queue: .main) { _ in
                MainActor.assumeIsolated {
                    let s = AppState.shared
                    s.startRecording(mode: s.settings.mode)
                    DispatchQueue.main.asyncAfter(deadline: .now() + 2.5) { s.cancel() }
                }
            }
            // Debug: `scripts/hud_test.sh <delay> suggest` shows a sample suggestion popup.
            DistributedNotificationCenter.default().addObserver(forName: .init(hook + ".suggesttest"),
                                                                object: nil, queue: .main) { _ in
                MainActor.assumeIsolated {
                    AppState.shared.offerSuggestions(["pie torch => PyTorch", "voice type => VoxType"], test: true)
                }
            }
            // Debug: `scripts/hud_test.sh 0 llm` runs one LLM request on a sample sentence (see app.log).
            DistributedNotificationCenter.default().addObserver(forName: .init(hook + ".pipelinetest"),
                                                                object: nil, queue: .main) { note in
                let path = note.userInfo?["path"] as? String ?? ""
                let model = note.userInfo?["model"] as? String
                let skipLLM = note.userInfo?["llm"] as? String == "0"     // ASR only (latency checks), no Bedrock call
                let noHUD = note.userInfo?["hud"] as? String == "0"       // latency checks without the HUD on screen
                MainActor.assumeIsolated {
                    let s = AppState.shared
                    guard !s.phase.isBusy, let audio = AudioFile.load16k(path) else {
                        AppLog.write("pipeline test: cannot read \(path)"); return
                    }
                    var cfg = s.settings
                    if cfg.cleanup == .off { cfg.cleanup = .clean }
                    if let model, !model.isEmpty { cfg.setLLMModel(model) }
                    s.activeMode = .transcribe
                    if !noHUD { s.hud.show() }
                    s.process(audio, seconds: Double(audio.count) / 16000, s: cfg, mode: .transcribe, deliver: false, skipLLM: skipLLM)
                }
            }
            // Debug: open Settings on a tab (screenshots): userInfo tab = general | models | vocabulary | hotkeys | history;
            // action = reload (Models → Reload Model) | close | snapshot (path = PNG of the window)
            DistributedNotificationCenter.default().addObserver(forName: .init(hook + ".settingstest"),
                                                                object: nil, queue: .main) { note in
                let tab = note.userInfo?["tab"] as? String ?? "general"
                let action = note.userInfo?["action"] as? String ?? ""
                MainActor.assumeIsolated {
                    if action == "reload" { AppState.shared.engine.restart(settings: AppState.shared.settings); return }
                    // asrmodel = switch Settings → Models → Speech recognition model (value = repo id), as the picker does
                    if action == "asrmodel", let m = note.userInfo?["value"] as? String, !m.isEmpty {
                        AppState.shared.settings.asrModel = m
                        AppLog.write("settingstest: asr model \(m)")
                        return
                    }
                    if action == "close" { WindowManager.shared.close("settings"); return }
                    // addterm / removeterm = edit the term list as Settings → Vocabulary does (value = the term)
                    if action == "addterm" || action == "removeterm", let t = note.userInfo?["value"] as? String, !t.isEmpty {
                        let s = AppState.shared
                        if action == "addterm" { s.vocabulary.terms.append(TermItem(t)) } else { s.vocabulary.terms.removeAll { $0.text == t } }
                        AppLog.write("settingstest: \(action) \(t), \(s.vocabulary.terms.count) terms")
                        return
                    }
                    // runtest = press Settings → Models → Test (the result shows in the window and in app.log)
                    if action == "runtest" { NotificationCenter.default.post(name: .voxTypeRunLLMTest, object: nil); return }
                    // provider = LLMProvider raw value; optional model / baseURL / format / auth (screenshots, mock tests)
                    if action == "provider", let p = LLMProvider(rawValue: note.userInfo?["value"] as? String ?? "") {
                        var s = AppState.shared.settings
                        s.llmProvider = p
                        if p != .bedrock {
                            var c = s.llmConfig(p)
                            if let m = note.userInfo?["model"] as? String { c.model = m }
                            if let b = note.userInfo?["baseURL"] as? String { c.baseURL = b }
                            if let f = note.userInfo?["format"] as? String { c.format = f }
                            if let a = note.userInfo?["auth"] as? String { c.auth = a }
                            s.llmConfigs[p.rawValue] = c
                        }
                        AppState.shared.settings = s
                        AppLog.write("settingstest: provider \(p.rawValue)")
                        return
                    }
                    if action == "snapshot", let path = note.userInfo?["path"] as? String {
                        let h = Double(note.userInfo?["height"] as? String ?? "") ?? 0     // taller window: whole form
                        WindowManager.shared.resize("settings", height: h)
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.8) {
                            AppLog.write("settings snapshot \(path): \(WindowManager.shared.snapshot("settings", to: path))")
                        }
                        return
                    }
                    WindowManager.shared.showSettings(tab: SettingsTab(rawValue: tab) ?? .general)
                }
            }
            DistributedNotificationCenter.default().addObserver(forName: .init(hook + ".llmtest"),
                                                                object: nil, queue: .main) { note in
                let model = note.userInfo?["model"] as? String
                MainActor.assumeIsolated {
                    let s = AppState.shared
                    var cfg = s.settings
                    if let model, !model.isEmpty { cfg.setLLMModel(model) }
                    Task {
                        do {
                            let r = try await s.llm.run(task: "clean", style: "plain", target: "English",
                                                        text: "呃 那個 幫我確認一下 Docker 的 pie torch 版本 Jason 檔案",
                                                        terms: s.vocabulary.llmTerms(limit: cfg.llmTermLimit), replacements: s.vocabulary.replacements,
                                                        s: cfg, engine: s.engine)
                            AppLog.write("llmtest ok \(r.llm_ms) ms: \(r.text) applied=\(r.applied ?? []) fixed=\(r.fixed ?? [])")
                        } catch { AppLog.write("llmtest error: \(error.localizedDescription)") }
                    }
                }
            }
        }
        // Dev builds (Info.plist VoxTypeDevBuild, scripts/build_app.sh --dev) run next to the installed app: no global
        // shortcuts and no onboarding window; they are driven through the debug hooks.
        let devBuild = Bundle.main.object(forInfoDictionaryKey: "VoxTypeDevBuild") as? Bool ?? false
        if devBuild { AppLog.write("dev build: global shortcuts off") } else { setupHotkeys() }
        engine.start(settings: settings)
        llm.warm(settings, next: needsLLM(settings.mode) ? nextLLMRequest(settings.mode) : nil, ifIdleFor: 0)
        if !devBuild, !settings.onboardingDone || Permissions.microphone != .authorized || !Permissions.accessibility {
            WindowManager.shared.showOnboarding()
        }
    }

    private func settingsChanged(_ old: AppSettings) {
        Storage.save(settings, "settings.json")
        if old.asrTermLimit != settings.asrTermLimit { prepareASRContext(delay: 1) }
        if settings.micHoldSeconds == 0 || old.inputDeviceUID != settings.inputDeviceUID { recorder.release() }
        if old.cacheClearSeconds != settings.cacheClearSeconds || old.unloadSeconds != settings.unloadSeconds {
            engine.configure(settings)
        }
        if old.llmProvider != settings.llmProvider || old.llmConfigs != settings.llmConfigs
            || old.bedrockModel != settings.bedrockModel
            || old.bedrockProfile != settings.bedrockProfile || old.bedrockRegion != settings.bedrockRegion {
            llm.warm(settings, next: needsLLM(settings.mode) ? nextLLMRequest(settings.mode) : nil, ifIdleFor: 0)
        }
        if old.hudPosition != settings.hudPosition || old.hudScale != settings.hudScale
            || old.hudWidth != settings.hudWidth || old.hudPreviewLines != settings.hudPreviewLines
            || old.hudOpacity != settings.hudOpacity {
            if hudPositioning || phase != .idle { hud.layout() }
            if phase == .done("HUD preview") { scheduleReset(after: 4) }     // keep the preview up while adjusting
        }
        if old.asrModel != settings.asrModel {
            engine.ensureModels(settings)
        }
        if old.modifierTrigger != settings.modifierTrigger { modifierMonitor.configure(settings.modifierTrigger) }
    }

    private func needsLLM(_ mode: OutputMode) -> Bool { mode == .translate || settings.cleanup != .off }

    /// The LLM request a dictation in `mode` will send, without its text: same task / style / target /
    /// terms / rules as in `process`, so its static prompt (and prompt cache entry) is identical.
    private func nextLLMRequest(_ mode: OutputMode) -> LLMRequest {
        let s = settings, vocab = vocabulary
        let smart = s.replacementMode == .smart && !vocab.replacements.isEmpty
        return LLMService.request(task: mode == .translate ? "clean_translate" : "clean",
                                  style: s.cleanup == .bullets ? "bullets" : "plain", target: s.translateTarget,
                                  text: "", terms: vocab.llmTerms(limit: s.llmTermLimit), replacements: smart ? vocab.replacements : [], s: s)
    }

    // MARK: Rule suggestions

    /// After a dictation: offer the LLM's new corrections as vocabulary rules (default: No).
    fileprivate func offerSuggestions(_ fixed: [String], test: Bool = false) {
        guard settings.suggestRules else { return }
        let items = fixed.compactMap(RuleSuggestion.parse).filter { s in
            test || (!vocabulary.hasRule(from: s.from) && !rejected.contains(s))
        }
        guard !items.isEmpty else { return }
        suggestions.show(items, anchor: hud.frame, scale: CGFloat(settings.hudScale),
                         opacity: CGFloat(max(settings.hudOpacity, 0.9)), timeout: settings.suggestTimeout,
                         yes: { [weak self] chosen in
                             guard let self, !test else { return }
                             for c in chosen where !self.vocabulary.hasRule(from: c.from) {
                                 self.vocabulary.replacements.append(Replacement(from: c.from, to: c.to))
                             }
                         },
                         no: { [weak self] all in if !test { self?.rejected.add(all) } })
    }

    // MARK: HUD placement

    /// Show the HUD with sample text for a few seconds, using the current position and size.
    func previewHUD() {
        guard !phase.isBusy, !hudPositioning else { return }
        resetTask?.cancel()
        activeMode = settings.mode
        partialText = "這是預覽文字 — this is how dictated text looks while you talk, 第二行會在這裡出現。"
        phase = .done("HUD preview")
        hud.show()
        scheduleReset(after: 4)
    }

    func startHUDPositioning() {
        guard !phase.isBusy else { return }
        resetTask?.cancel()
        phase = .idle
        partialText = ""
        hudPositioning = true
        hud.beginPositioning()
    }

    func hudDrag(ended: Bool) { hud.drag(ended: ended) }

    func finishHUDPositioning() {
        guard hudPositioning else { return }
        hudPositioning = false
        if let p = hud.endPositioning() {
            settings.hudCustomX = p.x
            settings.hudCustomY = p.y
            settings.hudPosition = .custom
        }
        hud.hide()
    }

    // MARK: Hotkeys

    private func setupHotkeys() {
        KeyboardShortcuts.onKeyDown(for: .dictate) { [weak self] in self?.hotkeyDown(self?.settings.mode ?? .transcribe) }
        KeyboardShortcuts.onKeyUp(for: .dictate) { [weak self] in self?.hotkeyUp() }
        KeyboardShortcuts.onKeyDown(for: .translate) { [weak self] in self?.hotkeyDown(.translate) }
        KeyboardShortcuts.onKeyUp(for: .translate) { [weak self] in self?.hotkeyUp() }
        KeyboardShortcuts.onKeyDown(for: .cancelRecording) { [weak self] in self?.cancel() }
        KeyboardShortcuts.disable(.cancelRecording)

        modifierMonitor.onDown = { [weak self] in self?.hotkeyDown(self?.settings.mode ?? .transcribe) }
        modifierMonitor.onUp = { [weak self] in self?.hotkeyUp() }
        modifierMonitor.onCancel = { [weak self] in self?.hotkeyAbort() }
        modifierMonitor.configure(settings.modifierTrigger)

        // Editing / resetting a shortcut re-registers it; keep the cancel key inactive unless recording.
        NotificationCenter.default.addObserver(forName: UserDefaults.didChangeNotification, object: nil, queue: .main) { _ in
            MainActor.assumeIsolated {
                let s = AppState.shared
                if s.phase != .recording { KeyboardShortcuts.disable(.cancelRecording) }
            }
        }
    }

    private func hotkeyDown(_ mode: OutputMode) {
        AppLog.write("hotkey down mode=\(mode.rawValue) phase=\(phase) keyHeld=\(keyHeld)")
        guard !keyHeld else { return }          // ignore auto-repeat
        keyHeld = true
        pressStart = Date()
        pressStoppedRecording = false
        pressStartedRecording = false
        if phase == .recording {
            // Second press ends a latched / toggle recording.
            pressStoppedRecording = true
            stopAndProcess()
        } else {
            startRecording(mode: mode)
            pressStartedRecording = phase == .recording
        }
    }

    private func hotkeyUp() {
        AppLog.write("hotkey up phase=\(phase) keyHeld=\(keyHeld)")
        guard keyHeld else { return }
        keyHeld = false
        guard !pressStoppedRecording, pressStartedRecording, phase == .recording else { return }
        let held = Date().timeIntervalSince(pressStart)
        switch settings.hotkeyMode {
        case .toggle:
            break                                   // wait for the next press
        case .hold:
            if held < 0.3 { cancel() } else { stopAndProcess() }
        case .hybrid:
            if held < 0.35 { latched = true }       // short tap → keep recording until next press
            else { stopAndProcess() }               // held → release pastes immediately
        }
    }

    /// Trigger modifier was used in a combo (e.g. Right ⌘ + C): drop a recording it started.
    private func hotkeyAbort() {
        keyHeld = false
        if pressStartedRecording, phase == .recording, !latched { cancel() }
    }

    // MARK: Recording

    func toggle(mode: OutputMode? = nil) {
        if phase == .recording { stopAndProcess() } else { startRecording(mode: mode ?? settings.mode) }
    }

    func startRecording(mode: OutputMode) {
        if hudPositioning { finishHUDPositioning() }
        if suggestions.isShowing { suggestions.dismiss(animated: false) }
        guard !phase.isBusy else { AppLog.write("start ignored: busy \(phase)"); return }
        guard Permissions.microphone == .authorized else {
            fail("No microphone permission")
            WindowManager.shared.showOnboarding()
            return
        }
        guard engine.status.isReady else {
            // a failed load / download is retried (resumed) when you try to dictate
            if case .error = engine.status { engine.ensureModels(settings) }
            fail(engine.status.label)
            return
        }
        resetTask?.cancel()
        activeMode = mode
        targetApp = NSWorkspace.shared.frontmostApplication
        partialText = ""
        latched = false
        let bluetooth = AudioDevices.isBluetooth(uid: settings.inputDeviceUID)
        let wasOpen: Bool
        do {
            micOpenedAt = Date()
            wasOpen = try recorder.start(deviceUID: settings.inputDeviceUID, preRoll: settings.preRollSeconds)
        } catch {
            micOpenedAt = nil
            fail(error.localizedDescription)
            return
        }
        if wasOpen { micOpenedAt = nil }
        AppLog.write(wasOpen ? "mic: ready, recording includes \(String(format: "%.2f", recorder.duration)) s before the key"
                             : "mic: opening")
        stopping = false
        engine.ensureModels(settings)                                          // reload after an idle unload while talking
        if needsLLM(mode) { llm.warm(settings, next: nextLLMRequest(mode)) }   // warm the LLM while talking
        recordStart = Date()
        elapsed = 0
        phase = .recording
        KeyboardShortcuts.enable(.cancelRecording)
        if wasOpen, settings.playSounds { Sounds.start() }     // mic already running (else: on first audio)
        if bluetooth, !warnedBluetooth {
            warnedBluetooth = true
            let name = AudioDevices.inputName(uid: settings.inputDeviceUID) ?? "Bluetooth headset"
            partialText = "Using the \(name) microphone: Bluetooth mics record in low call quality. "
                + "For better accuracy choose the built-in microphone in Settings → General."
            AppLog.write("mic: bluetooth input \(name)")
        }
        hud.show()

        tickTimer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self, self.phase == .recording else { return }
                self.elapsed = Date().timeIntervalSince(self.recordStart)
                if self.elapsed > 300 { self.stopAndProcess() }     // 5 min safety cap
            }
        }
        if settings.livePreview { startPreviewLoop() }
    }

    private func startPreviewLoop() {
        previewTask = Task { [weak self] in
            while let self, !Task.isCancelled, self.phase == .recording {
                try? await Task.sleep(nanoseconds: 900_000_000)
                guard !Task.isCancelled, self.phase == .recording, self.recorder.duration > 0.6 else { continue }
                let audio = self.recorder.snapshot(lastSeconds: 25)
                if let t = await self.engine.transcribePartial(audio, s: self.settings, prompt: self.asrPrompt(self.settings, self.vocabulary)),
                   self.phase == .recording {
                    self.partialText = self.vocabulary.apply(t)
                }
            }
        }
    }

    private func endRecording() -> [Float] {
        tickTimer?.invalidate(); tickTimer = nil
        previewTask?.cancel(); previewTask = nil
        KeyboardShortcuts.disable(.cancelRecording)
        level = 0
        latched = false
        stopping = false
        micOpenedAt = nil
        // Keep the microphone ready for the next dictation (not for Bluetooth headsets: call mode).
        let hold = AudioDevices.isBluetooth(uid: settings.inputDeviceUID) ? 0 : settings.micHoldSeconds
        let audio = recorder.stop(holdFor: hold)
        AppLog.write("mic: recorded \(String(format: "%.2f", Double(audio.count) / AudioRecorder.sampleRate)) s, keep open \(Int(hold)) s")
        return audio
    }

    func cancel() {
        guard phase == .recording else { return }
        _ = endRecording()
        phase = .idle
        partialText = ""
        hud.hide()
    }

    func stopAndProcess() {
        guard phase == .recording, !stopping else { return }
        // Keep recording a moment after the key is released: the last syllable is often still being spoken.
        let tail = settings.tailSeconds
        guard tail > 0 else { finishRecording(); return }
        stopping = true
        Task { [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(tail * 1e9))
            guard let self, self.phase == .recording, self.stopping else { return }
            self.finishRecording()
        }
    }

    private func finishRecording() {
        let audio = endRecording()
        if settings.playSounds { Sounds.stop() }               // after the tail, so it is not recorded
        let seconds = Double(audio.count) / AudioRecorder.sampleRate
        guard seconds >= 0.3 else { phase = .idle; hud.hide(); return }

        process(audio, seconds: seconds, s: settings, mode: activeMode, deliver: true)
    }

    /// Transcribe → (LLM) → paste. `deliver: false` (debug) skips pasting, clipboard and history.
    fileprivate func process(_ audio: [Float], seconds: Double, s: AppSettings, mode: OutputMode, deliver: Bool,
                             skipLLM: Bool = false) {
        phase = .transcribing
        let vocab = vocabulary
        let t0 = Date()
        Task {
            do {
                let useLLMStep = mode == .translate || s.cleanup != .off
                let asrPrompt = self.asrPrompt(s, vocab)
                let context = s.useContext ? history.recentContext(app: targetApp?.localizedName) : []
                if !context.isEmpty { AppLog.write("context: \(context.count) earlier dictation(s)") }
                let asr = try await engine.transcribe(audio, s: s, prompt: asrPrompt, confidence: useLLMStep,
                                                      context: s.contextForASR ? context.joined(separator: " ") : "")
                let uncertain = asr.uncertain ?? []
                let exact = vocab.apply(asr.text)
                if let note = asr.note { AppLog.write("asr: \(note)") }
                guard !exact.isEmpty else {
                    if !deliver { AppLog.write("pipeline test: no speech (model \(s.asrModel), asr \(asr.asr_ms) ms)") }
                    finish("No speech detected"); return
                }
                partialText = exact

                let useLLM = useLLMStep && !skipLLM
                // Smart mode: the LLM gets the untouched transcript plus the rules and decides per
                // occurrence. Otherwise rules are applied by exact match before and after the LLM.
                let smart = useLLM && s.replacementMode == .smart && !vocab.replacements.isEmpty
                let raw = smart ? asr.text : exact
                var final = raw
                var llmMs: Int? = nil
                var applied: [String]? = nil
                var fixed: [String] = []
                var guarded: String? = nil, guardDistance: Int? = nil
                var llmFailed: String? = nil
                if useLLM {
                    let task = mode == .translate ? "clean_translate" : "clean"
                    phase = .processing(mode == .translate ? "Translating to \(s.translateTarget)…" : "Cleaning up…")
                    do {
                        let r = try await llm.run(task: task, style: s.cleanup == .bullets ? "bullets" : "plain",
                                                  target: s.translateTarget, text: raw, terms: vocab.llmTerms(limit: s.llmTermLimit),
                                                  replacements: smart ? vocab.replacements : [],
                                                  uncertain: uncertain,
                                                  historyFixes: history.pastCorrections(excluding: vocab),
                                                  context: context, s: s, engine: engine)
                        final = smart ? r.text : vocab.apply(r.text)
                        llmMs = r.llm_ms
                        fixed = r.fixed ?? []
                        guarded = r.guarded; guardDistance = r.guardDistance
                        if smart {
                            let targets = Set(vocab.replacements.map { $0.to.lowercased() })
                            applied = (r.applied ?? []).filter { a in
                                let parts = a.components(separatedBy: "=>")
                                return parts.count == 2 && targets.contains(parts[1].trimmingCharacters(in: .whitespaces).lowercased())
                            }
                        }
                        if final.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                            throw LLMError.badReply("empty result")
                        }
                    } catch {
                        // Never lose the dictation: fall back to the transcript with exact-match rules.
                        final = exact
                        llmFailed = error.localizedDescription
                        AppLog.write("llm failed, pasted transcript: \(error.localizedDescription)")
                    }
                }

                guard deliver else {
                    AppLog.write("pipeline test: model \(s.asrModel) total \(Int(Date().timeIntervalSince(t0) * 1000)) ms asr \(asr.asr_ms) ms llm \(llmMs ?? 0) ms audio \(String(format: "%.2f", seconds)) s footprint \(ASREngine.footprintMB()) MB role \(TaskRole.current) asr_text=\(asr.text)")
                    AppLog.write("pipeline test: asr_prompt=\(asrPrompt)")
                    AppLog.write("pipeline test: \(llmFailed == nil ? "ok" : "LLM FAILED (\(llmFailed!))") -> \(final) fixed=\(fixed)\(guarded.map { " guard=\(guardDistance ?? 0) llm=\($0)" } ?? "") uncertain=\(uncertain.map { "\($0.text):\($0.p) \($0.candidates ?? [])" })")
                    if let llmFailed { warn("LLM failed – would paste the original transcript", detail: llmFailed) }
                    else { finish("Pipeline test done") }
                    offerSuggestions(fixed)
                    return
                }
                // Paste back into the app that was in front when recording started.
                if let app = targetApp, app != NSRunningApplication.current,
                   NSWorkspace.shared.frontmostApplication != app {
                    app.activate()
                    try? await Task.sleep(nanoseconds: 150_000_000)
                }
                let pasted = TextInserter.insert(final, autoPaste: s.autoPaste, restoreClipboard: s.restoreClipboard)
                history.add(HistoryItem(mode: mode, target: mode == .translate ? s.translateTarget : nil,
                                        raw: raw, text: final, audioSeconds: seconds, asrMs: asr.asr_ms,
                                        llmMs: llmMs, asrModel: s.asrModel, appName: targetApp?.localizedName,
                                        applied: applied, fixed: fixed.isEmpty ? nil : fixed,
                                        uncertain: uncertain.isEmpty ? nil : uncertain.map { "\($0.text) (\(String(format: "%.2f", $0.p)))" },
                                        guarded: guarded, guardDistance: guardDistance))
                partialText = final
                var msg = pasted ? "Pasted" : "Copied to clipboard"
                if s.autoPaste && !Permissions.accessibility { msg += " (no Accessibility permission, cannot auto-paste)" }
                if let llmFailed {
                    let what = mode == .translate ? "translation" : "cleanup"
                    warn("LLM \(what) failed – \(pasted ? "pasted" : "copied") the original transcript", detail: llmFailed)
                } else {
                    finish(msg)
                }
                offerSuggestions(fixed)
            } catch {
                fail(error.localizedDescription)
            }
        }
    }

    private func finish(_ msg: String) {
        phase = .done(msg)
        scheduleReset(after: 1.6)
    }

    /// Something went wrong but the dictation was still delivered: show it a bit longer.
    private func warn(_ msg: String, detail: String) {
        if settings.playSounds { Sounds.error() }
        phase = .failed(msg)
        partialText = detail
        hud.show()
        scheduleReset(after: 4)
    }

    private func fail(_ msg: String) {
        if settings.playSounds { Sounds.error() }
        phase = .failed(msg)
        hud.show()
        scheduleReset(after: 3.5)
    }

    fileprivate func scheduleReset(after sec: Double) {
        resetTask?.cancel()
        resetTask = Task {
            try? await Task.sleep(nanoseconds: UInt64(sec * 1e9))
            guard !Task.isCancelled, !phase.isBusy else { return }
            phase = .idle
            partialText = ""
            hud.hide()
        }
    }

    // MARK: History helpers

    func copy(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }
}
