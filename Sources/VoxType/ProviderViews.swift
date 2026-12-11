import AppKit
import SwiftUI
import VoxLLM

extension Notification.Name {
    /// Debug hook settingstest action=runtest: Settings → Models → Test.
    static let voxTypeRunLLMTest = Notification.Name("VoxTypeRunLLMTest")
}

/// Settings → Models → LLM for the non-Bedrock providers: format, base URL, auth, model, API key (Keychain).
struct ProviderFields: View {
    @EnvironmentObject var state: AppState
    let provider: LLMProvider
    @State private var keyInput = ""
    @State private var keySource: KeySource = .none
    @State private var keyMessage: String?
    @State private var customModel = ""
    @State private var fetched: [String] = []
    @State private var fetchMessage: String?
    @State private var fetching = false

    private var preset: ProviderPreset { ProviderPreset.find(provider.rawValue) }
    private var config: Binding<LLMProviderConfig> {
        Binding(get: { state.settings.llmConfig(provider) },
                set: { state.settings.llmConfigs[provider.rawValue] = $0 })
    }
    private var model: String { config.wrappedValue.model.isEmpty ? (preset.models.first?.id ?? "") : config.wrappedValue.model }

    /// The full URL of a cleanup request with the current settings (base URL normalised like the adapter does).
    private var requestURL: String? {
        let c = config.wrappedValue
        let fmt = c.format.flatMap(WireFormat.init(rawValue:)) ?? preset.format
        return ProviderSetup(preset: preset, format: fmt, baseURL: c.baseURL, model: c.model, key: nil).requestURL
    }

    var body: some View {
        Group {
            if preset.formats.count > 1 {
                Picker("API format", selection: Binding(
                    get: { config.wrappedValue.format ?? preset.format.rawValue },
                    set: { config.wrappedValue.format = $0 })) {
                    ForEach(preset.formats) { Text($0.label).tag($0.rawValue) }
                }
            }
            if provider == .custom || preset.local {
                TextField("Base URL", text: config.baseURL,
                          prompt: Text(preset.baseURL.isEmpty ? "https://gateway.example.com/v1" : preset.baseURL))
                if let url = requestURL {
                    Text("Requests go to \(url)").font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                }
            }
            if provider == .custom {
                Picker("Authentication", selection: Binding(
                    get: { config.wrappedValue.auth ?? preset.auth.rawValue },
                    set: { config.wrappedValue.auth = $0 })) {
                    ForEach([AuthStyle.bearer, .xApiKey, .none]) { Text($0.label).tag($0.rawValue) }
                }
                Text("Example (LiteLLM gateway): base URL https://llm-gateway.example.com/v1, format Anthropic Messages (or Responses / Chat Completions), Authorization: Bearer, model claude-haiku-5-5. The base URL ends before /messages, /responses or /chat/completions.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            modelPicker
            HStack {
                TextField("Model ID", text: $customModel, prompt: Text("any model id"))
                Button("Use") {
                    let m = customModel.trimmingCharacters(in: .whitespaces)
                    if !m.isEmpty { config.wrappedValue.model = m }
                }
                Button(fetching ? "Fetching…" : "Fetch models") { fetchModels() }.disabled(fetching)
            }
            if !fetched.isEmpty {
                Picker("Available models", selection: Binding(get: { fetched.contains(model) ? model : "" },
                                                              set: { if !$0.isEmpty { config.wrappedValue.model = $0 } })) {
                    Text("Choose…").tag("")
                    ForEach(fetched, id: \.self) { Text($0).tag($0) }
                }
            }
            if let fetchMessage { Text(fetchMessage).font(.caption).foregroundStyle(.secondary) }
            if preset.auth != .none || provider == .custom {
                keyRow
            }
            Text(preset.note + ". Suggested models are from the provider's model list (2026-12); any model id works. Only the recognized text is sent (never audio).")
                .font(.caption).foregroundStyle(.secondary)
        }
        .task(id: provider) {
            keySource = state.llm.keys.cached(provider.rawValue)?.1 ?? .none
            keySource = await state.llm.keys.load(provider.rawValue).1     // off the main thread (Keychain dialog)
        }
    }

    @ViewBuilder
    private var modelPicker: some View {
        let sel = model
        let all = preset.models.contains { $0.id == sel } || sel.isEmpty ? preset.models
            : preset.models + [ModelSuggestion(sel, "Custom model")]
        if !all.isEmpty {
            Picker("Model", selection: Binding(get: { sel }, set: { config.wrappedValue.model = $0 })) {
                ForEach(all) { m in
                    VStack(alignment: .leading) {
                        Text(m.id)
                        Text(m.note).font(.caption).foregroundStyle(.secondary)
                    }.tag(m.id)
                }
            }
            .pickerStyle(.radioGroup)
        } else {
            LabeledContent("Model") { Text(sel.isEmpty ? "not set: type a model id or fetch the list" : sel).foregroundStyle(.secondary) }
        }
    }

    @ViewBuilder
    private var keyRow: some View {
        HStack {
            SecureField(keySource == .keychain ? "Saved in the Keychain — type a new key to replace it" : "API key",
                        text: $keyInput)
            Button("Save") {
                let err = state.llm.keys.save(keyInput, provider: provider.rawValue)
                keyMessage = err ?? "Saved in the Keychain"
                if err == nil { keyInput = "" }
                keySource = state.llm.keys.cached(provider.rawValue)?.1 ?? .none
                state.llm.warm(state.settings, ifIdleFor: 0)
            }.disabled(keyInput.trimmingCharacters(in: .whitespaces).isEmpty)
            Button("Delete") {
                state.llm.keys.delete(provider.rawValue)
                keySource = state.llm.keys.cached(provider.rawValue)?.1 ?? .none
                keyMessage = "Deleted from the Keychain"
            }.disabled(keySource != .keychain)
        }
        HStack(spacing: 6) {
            switch keySource {
            case .keychain: Label("Key saved in the Keychain", systemImage: "checkmark.seal.fill").foregroundStyle(.green)
            case .environment: Label("Key from environment variable \(KeyStore.envName(provider.rawValue))", systemImage: "terminal").foregroundStyle(.orange)
            case .none:
                Label(preset.keyRequired ? "No key yet" : "No key (optional for this provider)", systemImage: "key")
                    .foregroundStyle(preset.keyRequired ? .orange : .secondary)
            }
            if let keyMessage, keyMessage != "Saved in the Keychain" { Text(keyMessage).foregroundStyle(.secondary) }
            if let u = preset.keyURL, let url = URL(string: u) {
                Spacer()
                Button("Get a key…") { NSWorkspace.shared.open(url) }.buttonStyle(.link)
            }
        }
        .font(.caption)
    }

    private func fetchModels() {
        fetching = true
        fetchMessage = nil
        Task {
            await state.llm.loadKey(state.settings)
            guard let st = state.llm.setup(for: state.settings) else { fetching = false; return }
            do {
                fetched = try await ModelList.fetch(st)
                fetchMessage = fetched.isEmpty ? "The provider returned no models" : "\(fetched.count) models"
            } catch {
                fetchMessage = "Fetch failed: " + error.localizedDescription
            }
            fetching = false
        }
    }
}

/// What VoxType sends for the current provider + model (documented defaults, learned quirks applied).
struct CapabilityTable: View {
    @EnvironmentObject var state: AppState
    let provider: LLMProvider
    @State private var refresh = 0

    var body: some View {
        let (cap, learned) = state.llm.capability(for: state.settings)
        let _ = refresh
        VStack(alignment: .leading, spacing: 3) {
            Text("Request settings for this model").font(.callout)
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 2) {
                row("Reasoning / thinking", cap.reasoningLabel, warn: !cap.reasoningCanBeOff)
                row("Temperature", cap.temperature ? "0" : "not sent (model accepts only the default)")
                row("Output limit", cap.maxTokensField)
                row("Prompt caching", cap.cache.label + (cap.minCacheTokens.map { ", minimum \($0) tokens" } ?? ""))
                row("Warm-up", cap.prewarm ? "writes the static prompt to the cache" : "opens the connection only")
                if provider != .bedrock {
                    GridRow {
                        Text("Learned from errors").foregroundStyle(.secondary)
                        HStack {
                            Text(learned.isEmpty ? "nothing" : learned.joined(separator: ", "))
                            if !learned.isEmpty, let st = state.llm.setup(for: state.settings) {
                                Button("Reset") { state.llm.quirks.reset(st.quirkKey); refresh += 1 }.buttonStyle(.link)
                            }
                        }
                    }
                }
            }
            .font(.caption)
            ForEach(cap.notes, id: \.self) { Text($0).font(.caption).foregroundStyle(.secondary) }
        }
        .onAppear { refresh += 1 }
    }

    private func row(_ k: String, _ v: String, warn: Bool = false) -> some View {
        GridRow {
            Text(k).foregroundStyle(.secondary)
            Text(v).foregroundStyle(warn ? .orange : .primary).textSelection(.enabled)
        }
    }
}

struct TestOutcomeView: View {
    let outcome: LLMTestOutcome

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            ForEach(Array(outcome.runs.enumerated()), id: \.offset) { i, r in
                Text("✓ #\(i + 1): \(r.ms) ms" + usage(r.usage)).monospacedDigit()
                Text("→ " + r.text).textSelection(.enabled).lineLimit(2)
            }
            if let e = outcome.error { Text("✗ " + e).foregroundStyle(.red).textSelection(.enabled) }
            ForEach(outcome.warnings, id: \.self) { Text("⚠︎ " + $0).foregroundStyle(.orange) }
            if outcome.error == nil, outcome.warnings.isEmpty, !outcome.runs.isEmpty {
                Text("No warnings").foregroundStyle(.green)
            }
        }
        .font(.caption)
    }

    private func usage(_ u: LLMUsage?) -> String {
        guard let u else { return "" }
        var s = " · input \(u.input) · cached \(u.cacheRead)"
        if u.cacheWrite > 0 { s += " · cache write \(u.cacheWrite)" }
        s += " · output \(u.output)"
        if let r = u.reasoning, r > 0 { s += " (reasoning \(r))" }
        return s
    }
}
