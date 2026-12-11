import AppKit
import AVFoundation
import Combine
import KeyboardShortcuts
import SwiftUI
import UniformTypeIdentifiers
import VoxASR
import VoxLLM

// MARK: - Settings window

enum SettingsTab: String, CaseIterable, Identifiable {
    case general, models, vocabulary, hotkeys, history
    var id: String { rawValue }
    var label: String {
        switch self {
        case .general: return "General"
        case .models: return "Models"
        case .vocabulary: return "Vocabulary"
        case .hotkeys: return "Shortcuts"
        case .history: return "History"
        }
    }
    var icon: String {
        switch self {
        case .general: return "gearshape"
        case .models: return "cpu"
        case .vocabulary: return "character.book.closed"
        case .hotkeys: return "keyboard"
        case .history: return "clock.arrow.circlepath"
        }
    }
}

@MainActor
final class SettingsNav: ObservableObject {
    static let shared = SettingsNav()
    @Published var tab: SettingsTab = .general
}

struct SettingsView: View {
    @EnvironmentObject var nav: SettingsNav

    var body: some View {
        TabView(selection: $nav.tab) {
            GeneralSettings().tabItem { Label(SettingsTab.general.label, systemImage: SettingsTab.general.icon) }.tag(SettingsTab.general)
            ModelSettings().tabItem { Label(SettingsTab.models.label, systemImage: SettingsTab.models.icon) }.tag(SettingsTab.models)
            VocabularySettings().tabItem { Label(SettingsTab.vocabulary.label, systemImage: SettingsTab.vocabulary.icon) }.tag(SettingsTab.vocabulary)
            HotkeySettings().tabItem { Label(SettingsTab.hotkeys.label, systemImage: SettingsTab.hotkeys.icon) }.tag(SettingsTab.hotkeys)
            HistoryView().tabItem { Label(SettingsTab.history.label, systemImage: SettingsTab.history.icon) }.tag(SettingsTab.history)
        }
        .padding()
        .frame(minWidth: 680, minHeight: 520)
    }
}

struct GeneralSettings: View {
    @EnvironmentObject var state: AppState
    @State private var devices = AudioDevices.inputs()

    var body: some View {
        Form {
            Section("Output") {
                Picker("Mode", selection: $state.settings.mode) {
                    ForEach(OutputMode.allCases) { Text($0.label).tag($0) }
                }.pickerStyle(.segmented)
                Picker("Translate to", selection: $state.settings.translateTarget) {
                    ForEach(translateTargets, id: \.self) { Text($0).tag($0) }
                }
                Picker("LLM post-processing", selection: $state.settings.cleanup) {
                    ForEach(Cleanup.allCases) { Text($0.label).tag($0) }
                }
                Text("Translate mode always removes fillers before translating. In Transcribe mode, LLM post-processing is off by default; turning it on adds about 0.5–1 s per utterance.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Language") {
                Picker("Spoken language", selection: $state.settings.language) {
                    ForEach(LanguageOption.all) { Text($0.label).tag($0.id) }
                }
                Picker("Chinese script", selection: $state.settings.script) {
                    ForEach(ScriptOption.all) { Text($0.label).tag($0.id) }
                }
            }
            Section("Microphone") {
                HStack {
                    Picker("Input device", selection: $state.settings.inputDeviceUID) {
                        Text("System Default" + (AudioDevices.defaultInputName().map { " (\($0))" } ?? "")).tag(String?.none)
                        ForEach(devices) { Text($0.name).tag(Optional($0.uid)) }
                    }
                    Button { devices = AudioDevices.inputs() } label: { Image(systemName: "arrow.clockwise") }
                        .help("Rescan devices")
                }
                Picker("Keep microphone ready after dictating", selection: $state.settings.micHoldSeconds) {
                    Text("Off").tag(0.0)
                    Text("10 s").tag(10.0)
                    Text("30 s").tag(30.0)
                    Text("60 s").tag(60.0)
                }
                Text("While the microphone stays ready, the next dictation starts instantly and includes the half second before you press the key, so the first word is not cut off. Nothing is recorded or kept unless you dictate; macOS shows the microphone indicator during that time. Not used with Bluetooth headsets (AirPods), which would stay in low-quality call mode.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Floating HUD") {
                Picker("Position", selection: $state.settings.hudPosition) {
                    ForEach(HUDPosition.allCases) { Text($0.label).tag($0) }
                }
                HStack {
                    if state.hudPositioning {
                        Text("Drag the HUD on screen, then:").foregroundStyle(.secondary)
                        Button("Done") { state.finishHUDPositioning() }.keyboardShortcut(.defaultAction)
                    } else {
                        Button("Drag to Position…") { state.startHUDPositioning() }
                        Button("Preview") { state.previewHUD() }
                    }
                    Spacer()
                    Button("Reset") {
                        state.settings.hudPosition = .bottomCenter
                        state.settings.hudScale = 1
                        state.settings.hudWidth = 420
                        state.settings.hudPreviewLines = 2
                        state.settings.hudOpacity = 1
                    }
                }
                LabeledContent("Size") {
                    HStack {
                        Slider(value: $state.settings.hudScale, in: 0.7...1.6, step: 0.05)
                        Text("\(Int((state.settings.hudScale * 100).rounded()))%").monospacedDigit().frame(width: 44, alignment: .trailing)
                    }
                }
                LabeledContent("Width") {
                    HStack {
                        Slider(value: $state.settings.hudWidth, in: 300...900, step: 10)
                        Text("\(Int(state.settings.hudWidth))").monospacedDigit().frame(width: 44, alignment: .trailing)
                    }
                }
                LabeledContent("Opacity") {
                    HStack {
                        Slider(value: $state.settings.hudOpacity, in: 0.3...1.0, step: 0.05)
                        Text("\(Int((state.settings.hudOpacity * 100).rounded()))%").monospacedDigit().frame(width: 44, alignment: .trailing)
                    }
                }
                Stepper("Preview text lines: \(state.settings.hudPreviewLines)",
                        value: $state.settings.hudPreviewLines, in: 1...6)
                Text("Position and size follow the screen the mouse pointer is on. Changes apply live while the preview is showing.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Paste") {
                Toggle("Paste at the cursor automatically (needs Accessibility)", isOn: $state.settings.autoPaste)
                Toggle("Restore the previous clipboard after pasting", isOn: $state.settings.restoreClipboard)
                Toggle("Show live preview while recording", isOn: $state.settings.livePreview)
                Toggle("Play sounds on start and stop", isOn: $state.settings.playSounds)
            }
            Section("Context") {
                Toggle("Use what I dictated just before (same app, last 3 minutes)", isOn: $state.settings.useContext)
                Text("The previous one or two dictations are sent with the next one so the LLM understands the topic and fixes misheard words. They are only used for understanding, never pasted again.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
    }
}

struct ModelSettings: View {
    @EnvironmentObject var state: AppState
    @State private var customASR = ""
    @State private var customBedrock = ""
    @State private var testOutcome: LLMTestOutcome?
    @State private var testing = false

    var body: some View {
        Form {
            Section {
                LabeledContent("Status") {
                    HStack {
                        Text(state.engine.status.label).foregroundStyle(state.engine.status.isReady ? .green : .secondary)
                        if case .error = state.engine.status {
                            Button("Retry") { state.engine.restart(settings: state.settings) }
                                .help("Loads the model again; an interrupted download continues where it stopped")
                        } else {
                            Button("Reload Model") { state.engine.restart(settings: state.settings) }
                        }
                        Button("Show Log") { NSWorkspace.shared.open(state.engine.logURL) }
                    }
                }
            } header: { Text("Speech engine (on this Mac, MLX)") }

            Section("Speech recognition model") {
                modelPicker(presets: asrPresets, selection: $state.settings.asrModel, loaded: state.engine.loadedASR)
                HStack {
                    TextField("Custom Hugging Face repo (MLX Whisper or Qwen3-ASR format)", text: $customASR)
                    Button("Use") { if !customASR.isEmpty { state.settings.asrModel = customASR } }
                }
            }
            Section("LLM (translation and post-processing)") {
                Picker("Provider", selection: $state.settings.llmProvider) {
                    ForEach(LLMProvider.allCases) { Text($0.label).tag($0) }
                }
                if state.settings.llmProvider == .bedrock {
                    Group {
                        Picker("AWS profile", selection: $state.settings.bedrockProfile) {
                            let profiles = awsProfiles()
                            ForEach(profiles.contains(state.settings.bedrockProfile) ? profiles : profiles + [state.settings.bedrockProfile],
                                    id: \.self) { Text($0).tag($0) }
                        }
                        TextField("Region", text: $state.settings.bedrockRegion)
                        bedrockModelPicker
                        HStack {
                            TextField("Custom model or inference profile ID", text: $customBedrock)
                            Button("Use") { if !customBedrock.isEmpty { state.settings.bedrockModel = customBedrock } }
                        }
                        Text("Only the recognized text is sent to Bedrock (never audio). Credentials come from the selected ~/.aws profile (access keys in ~/.aws/credentials or a credential_process in ~/.aws/config); for SSO use credential_process = aws configure export-credentials --profile NAME --format process.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                } else {
                    ProviderFields(provider: state.settings.llmProvider).id(state.settings.llmProvider)
                }
                CapabilityTable(provider: state.settings.llmProvider)
                VStack(alignment: .leading, spacing: 4) {
                    Text("About you (optional)")
                    TextEditor(text: $state.settings.llmNotes)
                        .font(.body).frame(height: 54)
                        .overlay(RoundedRectangle(cornerRadius: 4).strokeBorder(.quaternary))
                    Text("Added to the cleanup prompt so the LLM knows your topics, e.g. \"Software engineer; talks about Kubernetes, databases and code reviews on GitHub.\" Leave empty if not needed. The prompt's wording follows Settings → General → Spoken language and Chinese script.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Button(testing ? "Testing…" : "Test") { runTest() }.disabled(testing)
                        Text("Two cleanup requests with your vocabulary and rules; the second one should read the prompt cache.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    if let o = testOutcome { TestOutcomeView(outcome: o) }
                }
            }
            Section("Memory when idle") {
                Picker("Free scratch memory after", selection: $state.settings.cacheClearSeconds) {
                    ForEach(cacheClearChoices, id: \.self) { Text(durationLabel($0)).tag($0) }
                }
                Picker("Unload models after", selection: $state.settings.unloadSeconds) {
                    ForEach(unloadChoices, id: \.self) { Text(durationLabel($0)).tag($0) }
                }
                LabeledContent("Now") {
                    let m = state.engine.memory
                    Text("VoxType \(gb(m.footprintMB)) · models \(gb(m.activeMB))\(m.contextMB > 0 ? " (term list cache \(gb(m.contextMB)))" : "") · scratch \(gb(m.cacheMB)) · idle \(Int(m.idle)) s")
                        .monospacedDigit().foregroundStyle(.secondary)
                }
                Text("Scratch memory is MLX's reusable work buffers; freeing it costs a few milliseconds on the next sentence. Unloading frees the models too; the next dictation reloads them first (about 0.5–3 s here, several seconds on smaller Macs). Reloading starts as soon as you begin recording, so part of it overlaps with your speech.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
        .onReceive(NotificationCenter.default.publisher(for: .voxTypeRunLLMTest)) { _ in if !testing { runTest() } }
        .onAppear { state.engine.trackMemory = true }
        .onDisappear { state.engine.trackMemory = false }
    }

    @ViewBuilder
    private var bedrockModelPicker: some View {
        let sel = state.settings.bedrockModel
        let all = bedrockPresets.contains { $0.id == sel } ? bedrockPresets
            : bedrockPresets + [ModelPreset(id: sel, name: sel, size: "", note: "Custom")]
        Picker("Model", selection: $state.settings.bedrockModel) {
            ForEach(all) { p in
                VStack(alignment: .leading) {
                    Text(p.name)
                    Text(p.note).font(.caption).foregroundStyle(.secondary)
                }.tag(p.id)
            }
        }
        .pickerStyle(.radioGroup)
    }

    private func runTest() {
        testing = true
        testOutcome = nil
        let s = state.settings, vocab = state.vocabulary
        Task {
            testOutcome = await state.llm.test(s: s, terms: vocab.llmTerms(limit: s.llmTermLimit), replacements: vocab.replacements, engine: state.engine)
            testing = false
        }
    }

    @ViewBuilder
    private func modelPicker(presets: [ModelPreset], selection: Binding<String>, loaded: String?) -> some View {
        let all = presets.contains { $0.id == selection.wrappedValue } ? presets
            : presets + [ModelPreset(id: selection.wrappedValue, name: selection.wrappedValue, size: "", note: "Custom")]
        Picker("Model", selection: selection) {
            ForEach(all) { p in
                VStack(alignment: .leading) {
                    HStack {
                        Text(p.name)
                        if loaded == p.id { Text("Loaded").font(.caption).foregroundStyle(.green) }
                        else if isModelDownloaded(p.id) { Text("Downloaded").font(.caption).foregroundStyle(.secondary) }
                        else { Text("Download \(p.size)").font(.caption).foregroundStyle(.orange) }
                    }
                    Text(p.note).font(.caption).foregroundStyle(.secondary)
                }.tag(p.id)
            }
        }
        .pickerStyle(.radioGroup)
    }
}

private func gb(_ mb: Int) -> String { String(format: "%.2f GB", Double(mb) / 1000) }

struct VocabularySettings: View {
    @EnvironmentObject var state: AppState
    @State private var newTerm = ""
    @State private var selTerms = Set<UUID>()
    @State private var selRules = Set<UUID>()
    @State private var termFilter = ""
    @State private var rejectedTick = 0
    @State private var newFrom = ""
    @State private var newTo = ""
    @State private var message: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top, spacing: 16) {
                VStack(alignment: .leading) {
                    Text("Terms").font(.headline)
                    Text("Given to the speech model and the LLM as hints, so names and jargon are spelled right.").font(.caption).foregroundStyle(.secondary)
                    TextField("Filter \(state.vocabulary.terms.count) terms", text: $termFilter)
                        .textFieldStyle(.roundedBorder)
                    List(selection: $selTerms) {
                        ForEach($state.vocabulary.terms) { $t in
                            if termFilter.isEmpty || t.text.localizedCaseInsensitiveContains(termFilter) {
                                TextField("", text: $t.text).tag(t.id)
                            }
                        }
                    }
                    .onDeleteCommand { deleteTerms() }
                    HStack {
                        TextField("Add a term, e.g. Kubernetes", text: $newTerm).onSubmit(addTerm)
                        Button("Add", action: addTerm)
                        Button(role: .destructive) { deleteTerms() } label: { Image(systemName: "minus") }
                            .help("Delete selected terms (⌘-click / ⇧-click to select several, or press Delete)")
                            .disabled(selTerms.isEmpty)
                    }
                }
                VStack(alignment: .leading) {
                    Text("Replacements").font(.headline)
                    Text("Applied after recognition (case-insensitive) to fix words the model keeps getting wrong.").font(.caption).foregroundStyle(.secondary)
                    Table($state.vocabulary.replacements, selection: $selRules) {
                        TableColumn("Recognized as") { $r in TextField("", text: $r.from) }
                        TableColumn("Replace with") { $r in TextField("", text: $r.to) }
                    }
                    .onDeleteCommand { deleteRules() }
                    HStack {
                        TextField("Heard as", text: $newFrom)
                        Image(systemName: "arrow.right")
                        TextField("Replace with", text: $newTo).onSubmit(addRule)
                        Button("Add", action: addRule)
                        Button(role: .destructive) { deleteRules() } label: { Image(systemName: "minus") }
                            .help("Delete selected rules").disabled(selRules.isEmpty)
                    }
                }
            }
            Divider()
            HStack {
                Button("Import…") { importVocab() }
                Menu("Export") {
                    Button("JSON…") { exportVocab(csv: false) }
                    Button("CSV…") { exportVocab(csv: true) }
                }.fixedSize()
                if let message { Text(message).font(.caption).foregroundStyle(.secondary) }
                Spacer()
                Text("CSV format: type,from,to (type is term or replace)").font(.caption).foregroundStyle(.tertiary)
            }
            HStack {
                Toggle("Ask to add new corrections the LLM makes", isOn: $state.settings.suggestRules)
                Stepper("fade out after \(Int(state.settings.suggestTimeout)) s", value: $state.settings.suggestTimeout, in: 2...15, step: 1)
                    .disabled(!state.settings.suggestRules)
                Spacer()
                Button("Forget rejected (\(state.rejected.keys.count))") { state.rejected.clear(); rejectedTick += 1 }
                    .disabled(state.rejected.keys.isEmpty)
                    .help("Suggestions you answered No to are never offered again; this clears that list.")
                    .id(rejectedTick)
            }
            Picker("Apply replacements", selection: $state.settings.replacementMode) {
                ForEach(ReplacementMode.allCases) { Text($0.label).tag($0) }
            }
            Text(state.settings.replacementMode == .smart
                 ? "When cleanup or translation runs, the rules go to the LLM in the same request; it applies a rule only where the context fits (e.g. keeps 傑洛特 in a sentence about The Witcher) and also catches near-misses like \"bay rock\". Without an LLM step, rules use exact match. Most reliable with Claude Haiku 5.5."
                 : "Rules are plain case-insensitive find-and-replace, applied before and after the LLM.")
                .font(.caption).foregroundStyle(.secondary)
            TermLimitRows()
            Toggle("Undo unlisted LLM edits", isOn: $state.settings.llmGuard)
            Text("Cleanup: when the LLM changes more than 3 words without listing them as misheard (a rewrite instead of a fix), those changes are undone; its punctuation and filler removal stay. History shows what the LLM wrote.")
                .font(.caption).foregroundStyle(.secondary)
            Toggle("Write numbers as digits", isOn: $state.settings.numbersAsDigits)
            Text("Cleanup: quantities, times, dates, versions, model numbers, percentages and prices become Arabic digits (十分鐘 → 10 分鐘, 零點二 → 0.2, 百分之五 → 5%); idioms and words such as 一石二鳥, 一下, 一起 and small counts like 一個人 stay as they are. Off: numbers stay as the speech model wrote them.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .padding(8)
    }

    private func addTerm() {
        let t = newTerm.trimmingCharacters(in: .whitespaces)
        guard !t.isEmpty, !state.vocabulary.termStrings.contains(t) else { return }
        state.vocabulary.terms.append(TermItem(t)); newTerm = ""
    }

    private func deleteTerms() {
        state.vocabulary.terms.removeAll { selTerms.contains($0.id) }
        selTerms = []
    }

    private func deleteRules() {
        state.vocabulary.replacements.removeAll { selRules.contains($0.id) }
        selRules = []
    }

    private func addRule() {
        guard !newFrom.isEmpty else { return }
        state.vocabulary.replacements.append(Replacement(from: newFrom, to: newTo)); newFrom = ""; newTo = ""
    }

    /// Present open/save panels as a sheet on the Settings window. A free-standing runModal()
    /// panel can end up off-screen in a menu bar app, which looks like a hang.
    private func present(_ p: NSSavePanel, _ done: @escaping (URL) -> Void) {
        NSApp.activate(ignoringOtherApps: true)
        let host = NSApp.windows.first { $0.identifier?.rawValue == "settings" && $0.isVisible } ?? NSApp.keyWindow
        if let host {
            host.makeKeyAndOrderFront(nil)
            p.beginSheetModal(for: host) { r in if r == .OK, let u = p.url { done(u) } }
        } else {
            p.begin { r in if r == .OK, let u = p.url { done(u) } }
            p.orderFrontRegardless()
        }
    }

    private func importVocab() {
        let p = NSOpenPanel()
        p.allowedContentTypes = [.json, .commaSeparatedText]
        p.allowsMultipleSelection = false
        present(p) { url in doImport(url) }
    }

    private func doImport(_ url: URL) {
        do {
            let v = try Vocabulary.importData(Data(contentsOf: url), isCSV: url.pathExtension.lowercased() == "csv")
            state.vocabulary.merge(v)
            message = "Imported \(v.terms.count) terms and \(v.replacements.count) replacements (duplicates skipped)"
        } catch { message = "Import failed: \(error.localizedDescription)" }
    }

    private func exportVocab(csv: Bool) {
        let p = NSSavePanel()
        p.nameFieldStringValue = csv ? "voxtype-vocabulary.csv" : "voxtype-vocabulary.json"
        p.allowedContentTypes = [csv ? .commaSeparatedText : .json]
        present(p) { url in doExport(url, csv: csv) }
    }

    private func doExport(_ url: URL, csv: Bool) {
        do {
            let data = csv ? Data(state.vocabulary.exportCSV().utf8) : try state.vocabulary.exportJSON()
            try data.write(to: url)
            message = "Exported to \(url.lastPathComponent)"
        } catch { message = "Export failed: \(error.localizedDescription)" }
    }
}

struct HotkeySettings: View {
    @EnvironmentObject var state: AppState

    var body: some View {
        Form {
            Section {
                KeyboardShortcuts.Recorder("Dictate (current mode):", name: .dictate)
                KeyboardShortcuts.Recorder("Translate:", name: .translate)
                KeyboardShortcuts.Recorder("Cancel recording:", name: .cancelRecording)
                HStack {
                    Text("Click a field and press the new combination (needs at least one of ⌘ ⌥ ⌃ ⇧); press ⌫ or the ✕ to clear. \"Cancel recording\" is only active while recording.")
                        .font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button("Restore Defaults") {
                        KeyboardShortcuts.reset(.dictate, .translate, .cancelRecording)
                        KeyboardShortcuts.disable(.cancelRecording)
                    }
                }
            } header: { Text("Key combinations") }

            Section {
                Picker("Single key (hold to talk)", selection: $state.settings.modifierTrigger) {
                    ForEach(ModifierTrigger.allCases) { Text($0.label).tag($0) }
                }
                Text("Trigger with a single modifier key (current mode); works alongside the combinations above. Pressing another key while holding it (e.g. Right ⌘ + C) cancels the recording, so normal shortcuts keep working. Needs Accessibility. For Fn, set System Settings → Keyboard → \"Press 🌐 key to\" to \"Do Nothing\".")
                    .font(.caption).foregroundStyle(.secondary)
                if state.settings.modifierTrigger != .none && !Permissions.accessibility {
                    Label("Accessibility is not granted; the single-key trigger will not work", systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange)
                }
            } header: { Text("Single-key trigger") }

            Section("Trigger behavior") {
                Picker("Behavior", selection: $state.settings.hotkeyMode) {
                    ForEach(HotkeyMode.allCases) { Text($0.label).tag($0) }
                }.pickerStyle(.radioGroup)
            }
        }
        .formStyle(.grouped)
    }
}

struct HistoryView: View {
    @EnvironmentObject var state: AppState
    @State private var query = ""
    @State private var selection = Set<UUID>()

    private var items: [HistoryItem] {
        query.isEmpty ? state.history.items
            : state.history.items.filter { $0.text.localizedCaseInsensitiveContains(query) || $0.raw.localizedCaseInsensitiveContains(query) }
    }

    var body: some View {
        VStack {
            HStack {
                TextField("Search history", text: $query).textFieldStyle(.roundedBorder)
                Button("Delete Selected") { state.history.delete(selection); selection = [] }.disabled(selection.isEmpty)
                Button("Clear All", role: .destructive) { state.history.clear() }
            }
            List(items, selection: $selection) { item in
                HStack(alignment: .top) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(item.text).textSelection(.enabled)
                        if item.raw != item.text {
                            Text("Original: " + item.raw).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                        }
                        if let a = item.applied, !a.isEmpty {
                            Text("Corrections: " + a.joined(separator: ", ")).font(.caption).foregroundStyle(.blue)
                        }
                        if let f = item.fixed, !f.isEmpty {
                            Text("LLM fixed: " + f.joined(separator: ", ")).font(.caption).foregroundStyle(.teal)
                        }
                        if let u = item.uncertain, !u.isEmpty {
                            Text("Unsure: " + u.joined(separator: ", ")).font(.caption).foregroundStyle(.orange)
                        }
                        if let g = item.guarded {
                            Text("Guard undid \(item.guardDistance ?? 0) unlisted LLM edits; LLM wrote: " + g)
                                .font(.caption).foregroundStyle(.purple).textSelection(.enabled)
                        }
                        Text(meta(item)).font(.caption2).foregroundStyle(.tertiary)
                    }
                    Spacer()
                    Button { state.copy(item.text) } label: { Image(systemName: "doc.on.doc") }
                        .buttonStyle(.borderless).help("Copy")
                }
                .padding(.vertical, 2)
                .contextMenu {
                    Button("Copy Result") { state.copy(item.text) }
                    Button("Copy Original") { state.copy(item.raw) }
                }
            }
        }
    }

    private func meta(_ i: HistoryItem) -> String {
        var s = i.date.formatted(date: .abbreviated, time: .standard)
        s += " · " + (i.mode == .translate ? "Translate → \(i.target ?? "")" : "Transcribe")
        s += String(format: " · audio %.1fs · ASR %dms", i.audioSeconds, i.asrMs)
        if let l = i.llmMs { s += " · LLM \(l)ms" }
        if let a = i.appName { s += " · \(a)" }
        return s
    }
}

// MARK: - Onboarding

struct OnboardingView: View {
    @EnvironmentObject var state: AppState
    @State private var mic = Permissions.microphone
    @State private var ax = Permissions.accessibility
    private let timer = Timer.publish(every: 1, on: .main, in: .common).autoconnect()

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Text("VoxType needs two permissions").font(.title2.bold())
            Text("Without them features fail silently, so check them here. This page refreshes every second.")
                .foregroundStyle(.secondary)

            permissionRow(ok: mic == .authorized, title: "Microphone", detail: "Records your voice. Speech is recognized on this Mac; audio is never uploaded.",
                          action: mic == .notDetermined ? "Allow" : "Open System Settings") {
                if mic == .notDetermined { Task { _ = await Permissions.requestMicrophone(); mic = Permissions.microphone } }
                else { Permissions.openMicrophoneSettings() }
            }
            permissionRow(ok: ax, title: "Accessibility", detail: "Pastes text at the cursor (simulates ⌘V). Optional: without it you paste yourself.",
                          action: "Open System Settings") {
                Permissions.requestAccessibility()
                Permissions.openAccessibilitySettings()
            }
            HStack(alignment: .top, spacing: 12) {
                Image(systemName: "info.circle").foregroundStyle(.secondary).frame(width: 24)
                VStack(alignment: .leading, spacing: 3) {
                    Text("Speech Recognition (Apple): not needed").font(.headline)
                    Text("VoxType uses a local MLX model (Breeze-ASR-25), not Apple's speech recognition service.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }

            Divider()
            HStack {
                Image(systemName: state.engine.status.isReady ? "checkmark.circle.fill" : "hourglass")
                    .foregroundStyle(state.engine.status.isReady ? .green : .orange)
                Text(state.engine.status.label)
            }
            KeyboardShortcuts.Recorder("Dictate shortcut:", name: .dictate)
            KeyboardShortcuts.Recorder("Translate shortcut:", name: .translate)
            Text("Hold the shortcut and talk, release to paste; a short tap keeps recording until you press again. More options (single-key trigger, behavior) are in Settings → Shortcuts.")
                .font(.caption).foregroundStyle(.secondary)
            Spacer()
            HStack {
                Spacer()
                Button("Open Settings") { WindowManager.shared.showSettings() }
                Button("Done") {
                    state.settings.onboardingDone = true
                    WindowManager.shared.close("onboarding")
                }.keyboardShortcut(.defaultAction)
            }
        }
        .padding(24)
        .onReceive(timer) { _ in mic = Permissions.microphone; ax = Permissions.accessibility }
    }

    private func permissionRow(ok: Bool, title: String, detail: String, action: String, run: @escaping () -> Void) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: ok ? "checkmark.circle.fill" : "xmark.circle.fill")
                .font(.title2).foregroundStyle(ok ? .green : .red).frame(width: 24)
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.headline)
                Text(detail).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if !ok { Button(action, action: run) } else { Text("Granted").foregroundStyle(.green) }
        }
    }
}


/// How many terms (from the top of the list) go to the speech model and to the LLM, with rough cost estimates.
struct TermLimitRows: View {
    @EnvironmentObject var state: AppState
    // measured: 2,618 terms = 9,389 Qwen tokens, KV cache 1204 MB; 600 terms = 1,983 tokens, 352 MB (~112 KB per token + 1024 reserved)
    private static let tokensPerTerm = 3.6, kvMBPerToken = 0.1125

    var body: some View {
        let total = state.vocabulary.termStrings.count
        let qwen = ASRBackendKind.guess(state.settings.asrModel) == .qwen3
        VStack(alignment: .leading, spacing: 6) {
            Picker("Terms for the speech model", selection: $state.settings.asrTermLimit) {
                ForEach(options(total, [300, 600, 1000, 1500]), id: \.self) { Text(label($0, total)).tag($0) }
            }
            Text(qwen ? asrNote(total) : "Breeze / Whisper only reads about 220 tokens (~55 terms) from the top of the list; this setting is used by Qwen3-ASR.")
                .font(.caption).foregroundStyle(.secondary)
            Picker("Terms for the LLM", selection: $state.settings.llmTermLimit) {
                ForEach(options(total, [100, 300, 600, 1000]), id: \.self) { Text(label($0, total)).tag($0) }
            }
            Text(llmNote(total)).font(.caption).foregroundStyle(.secondary)
        }
    }

    private func options(_ total: Int, _ base: [Int]) -> [Int] {
        var o = base.filter { $0 < total }
        let cur = [state.settings.asrTermLimit, state.settings.llmTermLimit].filter { $0 > 0 && !o.contains($0) && $0 < total }
        o += cur
        return o.sorted() + [0]
    }
    private func label(_ n: Int, _ total: Int) -> String { n == 0 ? "All (\(total))" : "Top \(n)" }
    private func count(_ limit: Int, _ total: Int) -> Int { limit == 0 ? total : min(limit, total) }

    private func asrNote(_ total: Int) -> String {
        let n = count(state.settings.asrTermLimit, total)
        let tokens = Double(n) * Self.tokensPerTerm
        return String(format: "≈ %.0f tokens, ≈ %.1f GB extra memory while the model is loaded, about %.1f s to prepare after launch or a change (done in the background). More terms help rare words but can pull ordinary words towards terms.",
                      tokens, (tokens + 1024) * Self.kvMBPerToken / 1024, max(0.1, tokens / 6000))
    }
    private func llmNote(_ total: Int) -> String {
        let n = count(state.settings.llmTermLimit, total)
        return String(format: "≈ %.0f tokens in the cached part of the cleanup prompt (no memory on this Mac). 300 is the tested default; more terms make it more likely that ordinary words are turned into terms.",
                      Double(n) * Self.tokensPerTerm)
    }
}
