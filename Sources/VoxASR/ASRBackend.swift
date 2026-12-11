// Speech backends behind ASREngine: Whisper (Breeze-ASR-25 and other mlx-whisper models) and Qwen3-ASR.
// A backend turns audio into the raw transcript + uncertain spans (before script conversion); ASREngine owns loading,
// idle memory, partial / final scheduling, term candidates and OpenCC, the same for both.
import Foundation
import MLX

public enum ASRBackendKind: String, Sendable {
    case whisper, qwen3

    /// From the model folder (config.json).
    static func of(_ dir: URL) -> ASRBackendKind { Qwen3ASRConfig.isQwen3ASR(dir) ? .qwen3 : .whisper }

    /// From a repo id, without the files (UI hints).
    public static func guess(_ model: String) -> ASRBackendKind { model.lowercased().contains("qwen3-asr") ? .qwen3 : .whisper }
}

struct BackendOutput {
    var raw: String
    var spans: [PostProcess.Span] = []
    /// Why the result was emptied by a guard (logged).
    var note: String? = nil
    /// Other things worth a log line (Qwen: the context prefix was prefilled).
    var info: String? = nil
}

protocol ASRBackend: AnyObject {
    var kind: ASRBackendKind { get }
    /// Compile the Metal kernels before the first dictation.
    func warmUp() throws
    /// `prompt`: vocabulary terms joined by 、; `context`: the previous dictation(s) (Whisper only).
    func transcribe(_ audio: [Float], language: String, prompt: String?, context: String?, confidence: Bool,
                    abort: (() -> Bool)?) throws -> BackendOutput
    /// Applied to the text and the span texts after script conversion.
    func normalize(_ text: String) -> String
    /// Precompute what depends only on the prompt (Qwen: the context's KV cache); a log line when work was done.
    func prepare(prompt: String?) -> String?
    /// Free per-prompt caches (Qwen: the context's KV cache).
    func dropCaches()
    /// Bytes held by per-prompt caches.
    var contextCacheBytes: Int { get }
}

extension ASRBackend {
    func prepare(prompt: String?) -> String? { nil }
    func dropCaches() {}
    var contextCacheBytes: Int { 0 }
}

// MARK: - Whisper

/// server.py's Worker: prompt fitting (terms from the front, the previous dictation at the end), Whisper with its
/// segment / hallucination filters, uncertain spans. Unchanged from the single-backend engine.
final class WhisperBackend: ASRBackend {
    static let promptLimit = 220
    static let contextTokens = 70    // room kept at the end of the Whisper prompt for the previous dictation

    let kind = ASRBackendKind.whisper
    let engine: WhisperEngine
    private let tokenizer: WhisperTokenizer
    private var promptCache: [String: String] = [:]

    init(modelDir: URL, tokenizer: WhisperTokenizer) throws {
        engine = try WhisperEngine(modelDir: modelDir, tokenizer: tokenizer)
        self.tokenizer = tokenizer
    }

    func warmUp() throws {
        // server.py loads with 1 s of silence
        _ = try engine.transcribe([Float](repeating: 0, count: ASREngine.sampleRate), language: "zh", promptTokens: [])
    }

    func transcribe(_ audio: [Float], language: String, prompt: String?, context: String?, confidence: Bool,
                    abort: (() -> Bool)?) throws -> BackendOutput {
        var fitted: String?
        let ctx = fitContext(context)
        if !ctx.isEmpty {
            let room = Self.promptLimit - tokenizer.encode(" " + ctx).count - 1
            let terms = fitPrompt(prompt, limit: room) ?? ""
            fitted = terms.isEmpty ? ctx : "\(terms)。\(ctx)"
        } else {
            fitted = fitPrompt(prompt, limit: Self.promptLimit)
        }
        // mlx_whisper: initial_prompt or None -> tokenizer.encode(" " + initial_prompt.strip())
        let promptTokens = (fitted ?? "").isEmpty ? [] : tokenizer.encode(" " + fitted!.trimmingCharacters(in: .whitespacesAndNewlines))
        let r = try engine.transcribe(audio, language: language == "auto" ? nil : language, promptTokens: promptTokens, abort: abort)
        let raw = PostProcess.joinText(r.segments, tokenizer: engine.tokenizer)
        let spans = confidence && !raw.isEmpty ? PostProcess.uncertainSpans(r.steps, text: raw, tokenizer: engine.tokenizer) : []
        return BackendOutput(raw: raw, spans: spans)
    }

    func normalize(_ text: String) -> String { text }

    /// Worker.fit_context: the end of the previous dictation(s), at most `contextTokens` tokens.
    func fitContext(_ context: String?) -> String {
        var c = Array((context ?? "").trimmingCharacters(in: .whitespacesAndNewlines).unicodeScalars)
        func str() -> String { var v = String.UnicodeScalarView(); v.append(contentsOf: c); return String(v) }
        while !c.isEmpty && tokenizer.encode(" " + str()).count > Self.contextTokens {
            c.removeFirst(max(1, c.count / 8))
        }
        return str()
    }

    /// Worker.fit_prompt: Whisper keeps only the LAST ~223 prompt tokens, which would drop the front of the term
    /// list (the most important terms). Keep as many whole terms from the front as fit in `limit` tokens.
    func fitPrompt(_ prompt: String?, limit: Int) -> String? {
        guard let prompt, !prompt.isEmpty else { return prompt }
        let key = "\(limit)\u{0}\(prompt)"
        if let c = promptCache[key] { return c }
        var acc = ""
        for term in prompt.components(separatedBy: "、") {
            let cand = acc.isEmpty ? term : "\(acc)、\(term)"
            if tokenizer.encode(" " + cand).count > limit { break }
            acc = cand
        }
        if promptCache.count > 32 { promptCache.removeAll() }
        promptCache[key] = acc
        return acc
    }
}

// MARK: - Qwen3-ASR

/// Qwen3-ASR with the whole vocabulary as context (no 220-token limit), language forced per the setting, and the
/// guards Whisper's no-speech handling gave for free: a speech gate before the model and the context-echo check after
/// it (Qwen writes the term list back on silence / noise). The previous-dictation context is not used.
final class QwenBackend: ASRBackend {
    let kind = ASRBackendKind.qwen3
    let engine: QwenEngine

    init(modelDir: URL) throws { engine = try QwenEngine(modelDir: modelDir) }

    func warmUp() throws {
        // 1 s of silence without context: compiles the encoder / prefill / decode kernels
        _ = try engine.transcribe([Float](repeating: 0, count: ASREngine.sampleRate), language: "zh", context: "")
    }

    func transcribe(_ audio: [Float], language: String, prompt: String?, context: String?, confidence: Bool,
                    abort: (() -> Bool)?) throws -> BackendOutput {
        // VOXTYPE_QWEN_GUARDS=echo (no speech gate) | none: for the guard tests only (vxcheck)
        let guards = ProcessInfo.processInfo.environment["VOXTYPE_QWEN_GUARDS"] ?? "all"
        if guards == "all", let why = SpeechGate.reject(audio) { return BackendOutput(raw: "", note: "qwen3: no speech (\(why)), skipped") }
        let ctx = fitContext(prompt ?? "")
        // stop decoding as soon as the output turns into the term list (else ~1 s spent writing all of it)
        let echo: ((String) -> Bool)? = guards == "none" || ctx.isEmpty ? nil : { QwenGuards.contextEcho($0, context: ctx) }
        let out = try engine.transcribe(audio, language: language, context: ctx, abort: abort, stopIf: echo)
        let pre = engine.usePrefixCache && !out.prefill.cached && out.prefill.tokens > 0 ? info(out.prefill) : nil
        let raw = out.text.trimmingCharacters(in: .whitespacesAndNewlines)
        if guards == "none" { return BackendOutput(raw: raw, info: pre) }
        if QwenGuards.contextEcho(raw, context: ctx) {
            return BackendOutput(raw: "", note: "qwen3: output repeats the vocabulary (context echo), treated as no speech: \(raw.prefix(80))…", info: pre)
        }
        if QwenGuards.fillerOnly(raw) {
            return BackendOutput(raw: "", note: "qwen3: only a filler (\(raw)), treated as no speech", info: pre)
        }
        var spans: [PostProcess.Span] = []
        if confidence && !raw.isEmpty {
            let tok = engine.tokenizer
            spans = PostProcess.uncertainSpans(pieces: out.steps.map { (tok.tokenBytes($0.0), $0.1) }, text: raw)
        }
        return BackendOutput(raw: raw, spans: spans, info: pre)
    }

    func normalize(_ text: String) -> String { QwenText.normalize(text) }

    /// Qwen reads the whole term list as its system prompt (the user's 2,618 terms are ~10k tokens). Its keys /
    /// values are computed once per context and reused (QwenEngine prefix cache), so a long list costs a one-time
    /// prefill plus attention over it on every step, not a prefill per dictation. `contextTokenLimit` is only a
    /// safety net (memory: ~112 KB of KV cache per token): whole terms from the front (most important first) up to it.
    static let contextTokenLimit = 16384
    private var fitCache: (String, String, Int)?
    func fitContext(_ prompt: String) -> String {
        if let c = fitCache, c.0 == prompt { return c.1 }
        var out: [Substring] = [], used = 0
        for term in prompt.split(separator: "、") where !term.isEmpty {
            let n = engine.tokenizer.encode(String(term)).count + 1
            if used + n > Self.contextTokenLimit { break }
            out.append(term); used += n
        }
        let fitted = out.joined(separator: "、")
        fitCache = (prompt, fitted, out.count)
        return fitted
    }

    /// Context prefix for `prompt` prefilled now (after loading / a vocabulary change), so the next dictation does
    /// not wait for it. Returns a log line, nil when it was cached already.
    func prepare(prompt: String?) -> String? {
        let ctx = fitContext(prompt ?? "")
        guard engine.usePrefixCache, !ctx.isEmpty else { return nil }
        _ = engine.prefixCaches(ctx)
        let p = engine.lastPrefill
        return p.cached ? nil : info(p)
    }

    func dropCaches() { engine.dropPrefixCache() }
    var contextCacheBytes: Int { engine.prefixCacheBytes }

    private func info(_ p: QwenEngine.PrefillInfo) -> String {
        let terms = fitCache?.2 ?? 0
        return String(format: "qwen3: context %d terms, %d tokens prefilled in %.0f ms, KV cache %.0f MB", terms, p.tokens, p.ms,
                      Double(p.cacheBytes) / 1e6)
    }
}

// MARK: - guards

public enum SpeechGate {
    /// nil when the audio may contain speech, else the reason: shorter than 0.3 s, the loudest 20 ms frame below
    /// -50 dBFS (near silence), or a flat level (95th - 10th percentile of the frame levels < 6 dB: steady noise,
    /// hum, fan; speech has pauses and syllables, >= 11.6 dB on all 1174 evaluation items). Digital silence
    /// (< -100 dBFS, e.g. the first frames after the mic opens) is left out of the percentiles.
    public static func reject(_ audio: [Float], sampleRate: Int = 16000) -> String? {
        let frame = sampleRate / 50
        if audio.count < sampleRate * 3 / 10 { return String(format: "%.2f s", Double(audio.count) / Double(sampleRate)) }
        var db: [Float] = []
        db.reserveCapacity(audio.count / frame)
        var i = 0
        while i + frame <= audio.count {
            var s: Float = 0
            for j in i ..< i + frame { s += audio[j] * audio[j] }
            db.append(10 * log10(s / Float(frame) + 1e-20))
            i += frame
        }
        guard let mx = db.max() else { return "empty" }
        if mx < -50 { return String(format: "max level %.0f dBFS", mx) }
        let live = db.filter { $0 > -100 }.sorted()
        let p = { (q: Double) in live[min(live.count - 1, Int(Double(live.count - 1) * q))] }
        let range = p(0.95) - p(0.10)
        if range < 6 { return String(format: "steady level %.0f dBFS, range %.1f dB", p(0.5), range) }
        return nil
    }
}

public enum QwenGuards {
    private static let echoTerms = Locked<(String, [String])?>(nil)

    /// qcommon.context_echo: the output contains `n` consecutive context terms, in the context's order (letters and
    /// digits only, lower case). Qwen3-ASR does this on silence / noise when a term list is given.
    public static func contextEcho(_ raw: String, context: String, n: Int = 3) -> Bool {
        guard !context.isEmpty, !raw.isEmpty else { return false }
        func norm<S: StringProtocol>(_ s: S) -> String {
            var v = String.UnicodeScalarView()
            for c in s.lowercased().unicodeScalars where c.properties.isAlphabetic || c.properties.numericType != nil
                || c.properties.generalCategory == .nonspacingMark { v.append(c) }
            return String(v)
        }
        // normalised terms cached per context (checked every 8 decoded tokens; the whole list is thousands of terms)
        let terms = echoTerms.update { c -> [String] in
            if let c, c.0 == context { return c.1 }
            let t = context.split(whereSeparator: { "、,，:：".contains($0) }).map(norm).filter { !$0.isEmpty }
            c = (context, t)
            return t
        }
        guard terms.count >= n else { return false }
        let out = norm(raw)
        for i in 0 ... (terms.count - n) where out.contains(terms[i]) && out.contains(terms[i ..< i + n].joined()) { return true }
        return false
    }

    static let fillers = Set("嗯呃啊哦唔额欸诶哎嘿哈呵喔噢恩".unicodeScalars)

    /// Only filler sounds and punctuation ("嗯。", Qwen's answer to noise without context).
    public static func fillerOnly(_ raw: String) -> Bool {
        var any = false
        for c in raw.unicodeScalars {
            if fillers.contains(c) { any = true; continue }
            if c.properties.isWhitespace || c.properties.generalCategory.isPunctuation { continue }
            return false
        }
        return any
    }
}

extension Unicode.GeneralCategory {
    var isPunctuation: Bool {
        switch self {
        case .connectorPunctuation, .dashPunctuation, .openPunctuation, .closePunctuation, .initialPunctuation,
             .finalPunctuation, .otherPunctuation: return true
        default: return false
        }
    }
}

// MARK: - output normalisation

/// Qwen3-ASR's output in Breeze's style before the rest of the pipeline: spelled-out letters joined ("A P I" ->
/// "API", "s t" -> "st": runs of >= 2 single ASCII letters of the same case separated by one space, not next to
/// another letter or digit; "I I" / "a b"-like pairs that may be words are left alone) and a space between CJK and
/// Latin letters / digits ("Docker的image" -> "Docker 的 image"), as Whisper's tokens produce. Numbers written in Chinese
/// characters ("零點二") and the punctuation (incl. a final 。) are kept: the cleanup LLM writes numbers as digits
/// ("Write numbers as digits", default on; it can tell 十分鐘 from 一石二鳥) and adds punctuation anyway.
public enum QwenText {
    static let letters = try! NSRegularExpression(pattern: #"(?<![A-Za-z0-9'’_.\-])(?:[A-Z](?: [A-Z])+|[a-z](?: [a-z])+)(?![A-Za-z0-9'’_\-])"#)
    static let cjkLatin = try! NSRegularExpression(pattern: #"([\p{Han}\p{Hiragana}\p{Katakana}])([A-Za-z0-9])"#)
    static let latinCJK = try! NSRegularExpression(pattern: #"([A-Za-z0-9])([\p{Han}\p{Hiragana}\p{Katakana}])"#)

    public static func normalize(_ text: String) -> String {
        spaceCJK(mergeLetters(text))
    }

    public static func mergeLetters(_ text: String) -> String {
        let ns = text as NSString
        var out = "", last = 0
        for m in letters.matches(in: text, range: NSRange(location: 0, length: ns.length)) {
            let run = ns.substring(with: m.range)
            let ls = run.split(separator: " ")
            let keep = Set(ls).count == 1                                         // "I I", "A A": a stutter or words
                || (ls.count == 2 && ["a", "i"].contains(String(ls[0])))          // "a b": article + letter
            out += ns.substring(with: NSRange(location: last, length: m.range.location - last))
            out += keep ? run : ls.joined()
            last = m.range.location + m.range.length
        }
        return out + ns.substring(from: last)
    }

    public static func spaceCJK(_ text: String) -> String {
        var s = text
        for re in [cjkLatin, latinCJK] {
            s = re.stringByReplacingMatches(in: s, range: NSRange(location: 0, length: (s as NSString).length), withTemplate: "$1 $2")
        }
        return s
    }
}
