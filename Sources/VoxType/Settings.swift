import Foundation

// MARK: - Options

enum OutputMode: String, Codable, CaseIterable, Identifiable {
    case transcribe, translate
    var id: String { rawValue }
    var label: String { self == .transcribe ? "Transcribe" : "Translate" }
}

enum Cleanup: String, Codable, CaseIterable, Identifiable {
    case off, clean, bullets
    var id: String { rawValue }
    var label: String {
        switch self {
        case .off: return "Off (raw transcript)"
        case .clean: return "Remove fillers + punctuation"
        case .bullets: return "Remove fillers + bullet points"
        }
    }
}

enum HotkeyMode: String, Codable, CaseIterable, Identifiable {
    case hybrid, hold, toggle
    var id: String { rawValue }
    var label: String {
        switch self {
        case .hybrid: return "Hold to talk, release to paste; short tap toggles (recommended)"
        case .hold: return "Hold to talk only, release to send"
        case .toggle: return "Press to start, press again to stop"
        }
    }
}

/// A single modifier key used as an extra push-to-talk trigger.
enum ModifierTrigger: String, Codable, CaseIterable, Identifiable {
    case none, rightOption, rightCommand, rightControl, fn
    var id: String { rawValue }
    var label: String {
        switch self {
        case .none: return "None"
        case .rightOption: return "Right ⌥ Option"
        case .rightCommand: return "Right ⌘ Command"
        case .rightControl: return "Right ⌃ Control"
        case .fn: return "Fn / 🌐"
        }
    }
}

struct LanguageOption: Identifiable, Hashable {
    let id: String      // whisper code or "auto"
    let label: String
    static let all = [
        LanguageOption(id: "zh", label: "Chinese (incl. mixed English)"),
        LanguageOption(id: "en", label: "English"),
        LanguageOption(id: "ja", label: "Japanese"),
        LanguageOption(id: "auto", label: "Auto-detect"),
    ]
}

struct ScriptOption: Identifiable, Hashable {
    let id: String      // tw | cn | none
    let label: String
    static let all = [
        ScriptOption(id: "tw", label: "Traditional Chinese (Taiwan)"),
        ScriptOption(id: "cn", label: "Simplified Chinese"),
        ScriptOption(id: "none", label: "No conversion"),
    ]
}

let translateTargets = ["English", "Traditional Chinese", "Simplified Chinese", "Japanese", "Korean", "Spanish", "French", "German"]

enum HUDPosition: String, Codable, CaseIterable, Identifiable {
    case bottomCenter, topCenter, center, bottomLeft, bottomRight, topLeft, topRight, nearCursor, custom
    var id: String { rawValue }
    var label: String {
        switch self {
        case .bottomCenter: return "Bottom center"
        case .topCenter: return "Top center"
        case .center: return "Center"
        case .bottomLeft: return "Bottom left"
        case .bottomRight: return "Bottom right"
        case .topLeft: return "Top left"
        case .topRight: return "Top right"
        case .nearCursor: return "Near the mouse pointer"
        case .custom: return "Custom (drag to place)"
        }
    }
}

enum ReplacementMode: String, Codable, CaseIterable, Identifiable {
    case smart, exact
    var id: String { rawValue }
    var label: String {
        self == .smart ? "LLM checks the context (when an LLM step runs)" : "Exact match, always (instant, no model)"
    }
}

/// LLM provider; the raw value is the preset id in Sources/VoxLLM/Presets.swift. (The local MLX LLM was removed with
/// the Python engine; an old "local" setting, or any unknown value, decodes as Bedrock, see AppSettings.init(from:).)
enum LLMProvider: String, Codable, CaseIterable, Identifiable {
    case bedrock, openai, anthropic, gemini, openrouter, ollama, lmstudio, custom
    var id: String { rawValue }
    var label: String {
        switch self {
        case .bedrock: return "Amazon Bedrock"
        case .openai: return "OpenAI"
        case .anthropic: return "Anthropic"
        case .gemini: return "Google Gemini"
        case .openrouter: return "OpenRouter"
        case .ollama: return "Ollama (local)"
        case .lmstudio: return "LM Studio (local)"
        case .custom: return "Custom (OpenAI- / Anthropic-compatible)"
        }
    }
}

/// Per-provider settings for the non-Bedrock providers (Bedrock keeps its own fields). Empty values mean the
/// preset's default. API keys are never stored here (Keychain, see VoxLLM.KeyStore).
struct LLMProviderConfig: Codable, Equatable {
    var model = ""
    var baseURL = ""
    var format: String? = nil       // VoxLLM.WireFormat raw value (OpenAI / OpenRouter / local / Custom)
    var auth: String? = nil         // VoxLLM.AuthStyle raw value (Custom)
    init(model: String = "", baseURL: String = "", format: String? = nil, auth: String? = nil) {
        self.model = model; self.baseURL = baseURL; self.format = format; self.auth = auth
    }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        model = (try? c.decodeIfPresent(String.self, forKey: .model)) ?? ""
        baseURL = (try? c.decodeIfPresent(String.self, forKey: .baseURL)) ?? ""
        format = (try? c.decodeIfPresent(String.self, forKey: .format)) ?? nil
        auth = (try? c.decodeIfPresent(String.self, forKey: .auth)) ?? nil
    }
}

struct ModelPreset: Identifiable, Hashable {
    let id: String      // Hugging Face repo
    let name: String
    let size: String
    let note: String
}

let asrPresets = [
    ModelPreset(id: "david20571015/Breeze-ASR-25-mlx-q8", name: "Breeze-ASR-25 Q8", size: "1.6 GB",
                note: "Best for Taiwanese Mandarin and mixed zh/en; 8-bit, accuracy close to FP16 (default)"),
    ModelPreset(id: "eoleedi/Breeze-ASR-25-mlx", name: "Breeze-ASR-25 FP16", size: "3.1 GB",
                note: "Full precision; about 0.8 GB more memory than Q8, barely more accurate"),
    ModelPreset(id: "mlx-community/whisper-large-v3-turbo", name: "Whisper large-v3-turbo", size: "1.6 GB",
                note: "Fastest, multilingual, weaker on Taiwanese accent"),
    ModelPreset(id: "mlx-community/Qwen3-ASR-1.7B-8bit", name: "Qwen3-ASR 1.7B (8-bit) — experimental", size: "2.3 GB",
                note: "Better on non-Taiwanese accents and fast speech; may write numbers as Chinese characters; ~2.3 GB download"),
]

extension AppSettings {
    func llmConfig(_ p: LLMProvider) -> LLMProviderConfig { llmConfigs[p.rawValue] ?? LLMProviderConfig() }
    /// Debug hooks (llm / pipeline test with another model): the model of the current provider.
    mutating func setLLMModel(_ model: String) {
        if llmProvider == .bedrock { bedrockModel = model; return }
        var c = llmConfig(llmProvider); c.model = model; llmConfigs[llmProvider.rawValue] = c
    }
}

let bedrockPresets = [
    ModelPreset(id: "us.anthropic.claude-haiku-4-5-20251001-v1:0", name: "Claude Haiku 4.5", size: "",
                note: "Fastest, about 0.65 s (default)"),
    ModelPreset(id: "us.anthropic.claude-haiku-5-5", name: "Claude Haiku 5.5", size: "",
                note: "About 0.8 s, more faithful translations"),
]

/// Idle thresholds offered in Settings (seconds; 0 = never).
let cacheClearChoices = [0, 5, 10, 30, 60, 120]
let unloadChoices = [0, 10, 20, 30, 60, 120, 300, 600, 900, 1800]

func durationLabel(_ s: Int) -> String {
    if s == 0 { return "Never" }
    if s < 60 { return "\(s) s" }
    return "\(s / 60) min"
}

/// Profile names from ~/.aws/config.
func awsProfiles() -> [String] {
    let url = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".aws/config")
    guard let text = try? String(contentsOf: url, encoding: .utf8) else { return [] }
    return text.split(separator: "\n").compactMap { line in
        let l = line.trimmingCharacters(in: .whitespaces)
        guard l.hasPrefix("[") && l.hasSuffix("]") else { return nil }
        let name = l.dropFirst().dropLast().trimmingCharacters(in: .whitespaces)
        if name == "default" { return "default" }
        return name.hasPrefix("profile ") ? String(name.dropFirst(8)).trimmingCharacters(in: .whitespaces) : nil
    }
}

// MARK: - Settings

struct AppSettings: Codable, Equatable {
    var mode: OutputMode = .transcribe
    var translateTarget = "English"
    var cleanup: Cleanup = .off
    var language = "zh"
    var script = "tw"
    var asrModel = asrPresets[0].id
    var llmProvider: LLMProvider = .bedrock
    var replacementMode: ReplacementMode = .smart
    var hudPosition: HUDPosition = .bottomCenter
    var hudCustomX = 0.5          // custom position: panel centre, fraction of the screen's visible width
    var hudCustomY = 0.1          // custom position: panel bottom, fraction of the visible height
    var hudScale = 1.0            // text and padding size, 0.7 … 1.6
    var hudWidth = 420.0          // points at scale 1.0
    var hudPreviewLines = 2
    var hudOpacity = 1.0          // 0.3 … 1.0
    var llmNotes = ""             // optional "about the speaker" text added to the cleanup prompt
    var suggestRules = true       // ask to add new corrections the LLM made
    var llmGuard = true           // cleanup: undo LLM edits that its <check> line does not list (LLMGuard, eval/acc3ab.py)
    var asrTermLimit = 0          // terms given to Qwen3-ASR as context (front of the list); 0 = all
    var llmTermLimit = 300        // terms in the cleanup prompt (front of the list, plus replacement targets); 0 = all
    var numbersAsDigits = true    // cleanup: the LLM writes quantities, times, versions ... as Arabic digits (十分鐘 -> 10 分鐘)
    var suggestTimeout = 3.0      // seconds before the suggestion fades out (= No)
    var cacheClearSeconds = 30    // idle seconds before the engine frees MLX scratch memory; 0 = never
    var unloadSeconds = 0         // idle seconds before the engine unloads all models; 0 = never
    var bedrockProfile = "default"
    var bedrockRegion = "us-west-2"
    var bedrockModel = bedrockPresets[0].id
    var llmConfigs: [String: LLMProviderConfig] = [:]   // provider raw value -> model / base URL / format / auth
    var hotkeyMode: HotkeyMode = .hybrid
    var modifierTrigger: ModifierTrigger = .none
    var inputDeviceUID: String? = nil      // nil = system default
    var micHoldSeconds = 30.0     // keep the microphone open after a dictation (pre-roll for the next one); 0 = off
    var preRollSeconds = 0.5      // audio from just before the key press, when the microphone is still open
    var tailSeconds = 0.25        // keep recording this long after the key is released
    var useContext = false        // send the previous dictation(s) in the same app (last 3 min) to the LLM (off: no gain on real speech, see eval)
    var contextForASR = false     // also give it to the speech recognizer (Whisper prompt)
    var autoPaste = true
    var restoreClipboard = true
    var livePreview = true
    var playSounds = true
    var onboardingDone = false

    // Tolerate missing keys when the struct grows, and unknown keys / values from older versions
    // (llmModel, enginePython / engineScript / enginePort of the Python engine; llmProvider "local" -> Bedrock).
    // Settings from before the multi-provider change have no llmConfigs and keep Bedrock exactly as configured.
    init() {}
    init(from decoder: Decoder) throws {
        let d = AppSettings()
        let c = try decoder.container(keyedBy: CodingKeys.self)
        func v<T: Decodable>(_ k: CodingKeys, _ def: T) -> T { (try? c.decodeIfPresent(T.self, forKey: k)) ?? def }
        mode = v(.mode, d.mode)
        let legacy = ["繁體中文": "Traditional Chinese", "简体中文": "Simplified Chinese", "日本語": "Japanese",
                      "한국어": "Korean", "Español": "Spanish", "Français": "French", "Deutsch": "German"]
        let t = v(.translateTarget, d.translateTarget)
        translateTarget = translateTargets.contains(t) ? t : (legacy[t] ?? d.translateTarget)
        cleanup = v(.cleanup, d.cleanup); language = v(.language, d.language); script = v(.script, d.script)
        asrModel = v(.asrModel, d.asrModel)
        replacementMode = v(.replacementMode, d.replacementMode)
        hudPosition = v(.hudPosition, d.hudPosition); hudCustomX = v(.hudCustomX, d.hudCustomX)
        hudCustomY = v(.hudCustomY, d.hudCustomY); hudScale = v(.hudScale, d.hudScale)
        hudWidth = v(.hudWidth, d.hudWidth); hudPreviewLines = v(.hudPreviewLines, d.hudPreviewLines)
        hudOpacity = v(.hudOpacity, d.hudOpacity)
        llmNotes = v(.llmNotes, d.llmNotes)
        llmGuard = v(.llmGuard, d.llmGuard); numbersAsDigits = v(.numbersAsDigits, d.numbersAsDigits)
        asrTermLimit = v(.asrTermLimit, d.asrTermLimit); llmTermLimit = v(.llmTermLimit, d.llmTermLimit)
        suggestRules = v(.suggestRules, d.suggestRules); suggestTimeout = v(.suggestTimeout, d.suggestTimeout)
        cacheClearSeconds = v(.cacheClearSeconds, d.cacheClearSeconds); unloadSeconds = v(.unloadSeconds, d.unloadSeconds)
        llmProvider = v(.llmProvider, d.llmProvider); bedrockProfile = v(.bedrockProfile, d.bedrockProfile)
        bedrockRegion = v(.bedrockRegion, d.bedrockRegion); bedrockModel = v(.bedrockModel, d.bedrockModel)
        llmConfigs = v(.llmConfigs, d.llmConfigs)
        hotkeyMode = v(.hotkeyMode, d.hotkeyMode); modifierTrigger = v(.modifierTrigger, d.modifierTrigger)
        inputDeviceUID = (try? c.decodeIfPresent(String.self, forKey: .inputDeviceUID)) ?? nil
        micHoldSeconds = v(.micHoldSeconds, d.micHoldSeconds); preRollSeconds = v(.preRollSeconds, d.preRollSeconds)
        tailSeconds = v(.tailSeconds, d.tailSeconds)
        useContext = v(.useContext, d.useContext); contextForASR = v(.contextForASR, d.contextForASR)
        autoPaste = v(.autoPaste, d.autoPaste); restoreClipboard = v(.restoreClipboard, d.restoreClipboard)
        livePreview = v(.livePreview, d.livePreview); playSounds = v(.playSounds, d.playSounds)
        onboardingDone = v(.onboardingDone, d.onboardingDone)
    }
}

// MARK: - Storage helpers

enum Storage {
    /// "VoxType", or the Info.plist key VoxTypeDataName (dev builds: "VoxType Dev"), so a dev build never
    /// touches the installed app's settings, vocabulary, history or logs.
    static let dataName = (Bundle.main.object(forInfoDictionaryKey: "VoxTypeDataName") as? String) ?? "VoxType"
    static let dir: URL = {
        let u = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(dataName, isDirectory: true)
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }()
    static let logDir: URL = {
        let u = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/" + dataName)
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }()

    static func load<T: Decodable>(_ type: T.Type, _ name: String) -> T? {
        guard let data = try? Data(contentsOf: dir.appendingPathComponent(name)) else { return nil }
        return try? JSONDecoder.iso.decode(T.self, from: data)
    }

    static func save<T: Encodable>(_ value: T, _ name: String) {
        guard let data = try? JSONEncoder.pretty.encode(value) else { return }
        try? data.write(to: dir.appendingPathComponent(name), options: .atomic)
    }
}

extension JSONEncoder {
    static let pretty: JSONEncoder = {
        let e = JSONEncoder()
        e.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        e.dateEncodingStrategy = .iso8601
        return e
    }()
}

extension JSONDecoder {
    static let iso: JSONDecoder = {
        let d = JSONDecoder()
        d.dateDecodingStrategy = .iso8601
        return d
    }()
}
