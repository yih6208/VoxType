// Qwen3-ASR transcription: log-mel (mlx_qwen3_asr.audio, Whisper-style 128 bins), 30 s chunks split at low-energy
// points (mlx_qwen3_asr.chunking), the chat prompt (system = context, user = audio, assistant prefix
// "language X<asr_text>" when the language is forced), greedy decoding with per-token log-probs, the same stop rules
// (EOS, repetition detector, duration-based token budget) and output parsing as mlx_qwen3_asr.transcribe.
import Foundation
import MLX
import MLXFFT

public struct QwenOutput: Sendable {
    /// Transcript as the model wrote it (Simplified Chinese, punctuation), chunks joined.
    public var text: String
    /// (token, log-prob) of every transcript token (special tokens left out), for uncertain spans.
    public var steps: [(Int, Float)]
    /// Detected (auto) or forced language name, e.g. "Chinese".
    public var language: String?
    public var promptTokens = 0, generatedTokens = 0
    /// The first chunk's context prefix: from the cache or prefilled (ms).
    public var prefill = QwenEngine.PrefillInfo()
}

public final class QwenEngine: @unchecked Sendable {
    public let model: Qwen3ASRModel
    public let tokenizer: QwenTokenizer
    let resources: URL
    private var contextCache: (String, [Int])?
    private let fixed: (system: [Int], nl: [Int], user: [Int], assistant: [Int])

    public static let eos: Set<Int> = [QwenTokenizer.endOfText, QwenTokenizer.imEnd]
    static let maxChunkSeconds = 30.0

    public init(modelDir: URL, resources: URL? = nil) throws {
        self.resources = resources ?? WhisperEngine.resourcesURL
        tokenizer = try QwenTokenizer(modelDir: modelDir)
        model = try Qwen3ASRModel.load(modelDir)
        fixed = (tokenizer.encode("system\n"), tokenizer.encode("\n"), tokenizer.encode("user\n"), tokenizer.encode("assistant\n"))
    }

    /// App language code (zh / en / ja / auto ...) -> the name Qwen3-ASR expects after "language ", nil = detect.
    public static func languageName(_ code: String?) -> String? {
        guard let c = code?.lowercased(), !c.isEmpty, c != "auto" else { return nil }
        let names = ["zh": "Chinese", "en": "English", "ja": "Japanese", "ko": "Korean", "yue": "Cantonese",
                     "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese", "it": "Italian", "ru": "Russian",
                     "ar": "Arabic", "id": "Indonesian", "th": "Thai", "vi": "Vietnamese", "tr": "Turkish", "hi": "Hindi",
                     "ms": "Malay", "nl": "Dutch", "sv": "Swedish", "da": "Danish", "fi": "Finnish", "pl": "Polish",
                     "cs": "Czech", "fil": "Filipino", "fa": "Persian", "el": "Greek", "ro": "Romanian", "hu": "Hungarian",
                     "mk": "Macedonian"]
        return names[c] ?? code
    }

    // MARK: audio

    /// (n_mels, frames) log-mel as mlx_qwen3_asr.audio.log_mel_spectrogram: reflect-padded STFT, periodic Hann,
    /// filters @ |X|^2, last frame dropped, clamp to max - 8, (x + 4) / 4.
    func logMel(_ samples: [Float], nMels: Int) throws -> MLXArray {
        let nFFT = WhisperAudio.nFFT, hop = WhisperAudio.hop, p = nFFT / 2
        var x = MLXArray(samples)
        let n = x.dim(0)
        x = concatenated([x[1 ..< (p + 1)][.stride(by: -1)], x, x[(n - p - 1) ..< (n - 1)][.stride(by: -1)]])
        let t = 1 + (x.dim(0) - nFFT) / hop
        let frames = asStrided(x, [t, nFFT], strides: [hop, 1])
        let mags = abs(MLXFFT.rfft(frames * WhisperAudio.window)).square()
        let mel = matmul(try WhisperAudio.melFilters(nMels, resources: resources), mags.T)     // (n_mels, t)
        var logSpec = log10(maximum(mel, MLXArray(Float(1e-10))))[0..., 0 ..< (t - 1)]
        logSpec = maximum(logSpec, logSpec.max() - 8.0)
        return (logSpec + 4.0) / 4.0
    }

    /// mlx_qwen3_asr.chunking.split_audio_into_chunks: halve recursively at the lowest-RMS 0.5 s window in the
    /// middle 60 % until every chunk is at most 30 s.
    static func split(_ a: ArraySlice<Float>, sr: Int = 16000) -> [ArraySlice<Float>] {
        if Double(a.count) / Double(sr) <= maxChunkSeconds { return [a] }
        let n = a.count, mid = n / 2
        let start = Int(Double(n) * 0.2), end = Int(Double(n) * 0.8)
        let win = sr / 2, step = max(1, win / 2)
        var best = mid, minE = Float.infinity
        var pos = start
        while pos < end - win {
            var s: Float = 0
            for i in 0 ..< win { let v = a[a.startIndex + pos + i]; s += v * v }
            let rms = (s / Float(win)).squareRoot()
            if rms < minE { minE = rms; best = pos + win / 2 }
            pos += step
        }
        if best <= 0 || best >= n { best = max(1, n / 2) }
        let cut = a.startIndex + best
        return split(a[a.startIndex ..< cut], sr: sr) + split(a[cut ..< a.endIndex], sr: sr)
    }

    // MARK: transcription

    /// `abort` is polled before every decode step (live preview): throws WhisperAborted.
    /// `stopIf` is checked on the decoded text every 8 tokens: true ends the chunk early (context echo).
    public func transcribe(_ samples: [Float], language: String?, context: String,
                           abort: (() -> Bool)? = nil, stopIf: ((String) -> Bool)? = nil) throws -> QwenOutput {
        let lang = Self.languageName(language)
        var texts: [String] = [], steps: [(Int, Float)] = [], langs: [String] = []
        var promptN = 0, genN = 0
        var prefill: PrefillInfo? = nil
        for chunk in Self.split(samples[...]) {
            guard chunk.count > WhisperAudio.nFFT / 2 + WhisperAudio.hop else { continue }
            let r = try transcribeChunk(Array(chunk), lang: lang, context: context, abort: abort, stopIf: stopIf)
            if prefill == nil { prefill = lastPrefill }
            if !r.text.isEmpty { texts.append(r.text) }
            steps += r.steps
            if let l = r.language { langs.append(l) }
            promptN += r.promptTokens; genN += r.generatedTokens
        }
        let noSpace = Set(["chinese", "cantonese", "japanese"])
        let joiner = (lang.map { noSpace.contains($0.lowercased()) } ?? langs.allSatisfy { noSpace.contains($0.lowercased()) }) ? "" : " "
        var seen = Set<String>()
        return QwenOutput(text: texts.joined(separator: joiner).trimmingCharacters(in: .whitespacesAndNewlines), steps: steps,
                          language: lang ?? langs.filter { seen.insert($0).inserted }.joined(separator: ",").nilIfEmpty,
                          promptTokens: promptN, generatedTokens: genN, prefill: prefill ?? PrefillInfo())
    }

    func contextTokens(_ context: String) -> [Int] {
        if let c = contextCache, c.0 == context { return c.1 }
        let t = context.isEmpty ? [] : tokenizer.encode(context)
        contextCache = (context, t)
        return t
    }

    // MARK: context prefix cache

    /// The chat prompt up to the audio (system = the term list, then the user turn's <audio_start>) is the same for
    /// every dictation with the same context, so its keys / values are computed once and reused: each chunk rewinds
    /// the caches to the prefix and runs only the audio + suffix block (it sees the whole prefix, no mask on it).
    /// Keyed by the context string; replaced when the context changes; dropped with the engine (idle unload) or by
    /// `dropPrefixCache`. VOXTYPE_QWEN_PREFIX_CACHE=0: the whole prompt in one block per chunk (no cache).
    final class PrefixCache {
        let context: String, tokens: Int, caches: [QKVCache]
        init(context: String, tokens: Int, caches: [QKVCache]) { self.context = context; self.tokens = tokens; self.caches = caches }
        var bytes: Int { caches.reduce(0) { $0 + $1.bytes } }
    }
    public struct PrefillInfo: Sendable {
        /// Prefix tokens, whether they came from the cache, and the prefill time (ms, 0 when cached).
        public var tokens = 0, cached = false, ms = 0.0, cacheBytes = 0
    }
    private var prefixCache: PrefixCache?
    public var usePrefixCache = ProcessInfo.processInfo.environment["VOXTYPE_QWEN_PREFIX_CACHE"] != "0"
    /// Prefill block size for a long context (bounds the attention scratch memory).
    static let prefillStep = 2048
    /// Positions kept free after the prefix: audio (30 s chunk = 390) + suffix + up to 512 generated tokens.
    static let prefixHeadroom = 1024
    /// Last chunk's prefix handling (logging / vxcheck).
    public private(set) var lastPrefill = PrefillInfo()
    /// Bytes held by the context prefix cache (0 when there is none).
    public var prefixCacheBytes: Int { prefixCache?.bytes ?? 0 }

    public func dropPrefixCache() { prefixCache = nil }

    func prefixIds(_ context: String) -> [Int] {
        let T = QwenTokenizer.self
        return [T.imStart] + fixed.system + contextTokens(context) + [T.imEnd] + fixed.nl + [T.imStart] + fixed.user + [T.audioStart]
    }

    /// Caches holding the prefix for `context`, rewound to its end (built on the first use of a context).
    func prefixCaches(_ context: String) -> [QKVCache] {
        if let p = prefixCache, p.context == context {
            for c in p.caches { c.offset = p.tokens }
            lastPrefill = PrefillInfo(tokens: p.tokens, cached: true, ms: 0, cacheBytes: p.bytes)
            return p.caches
        }
        prefixCache = nil                                   // free the old one before building the next
        let t0 = DispatchTime.now().uptimeNanoseconds
        let ids = prefixIds(context)
        let caches = model.makeCaches()
        for c in caches { c.capacityHint = ids.count + Self.prefixHeadroom }
        var start = 0
        while start < ids.count {
            let end = min(ids.count, start + Self.prefillStep)
            _ = model.text(model.text.embed(MLXArray(ids[start ..< end].map { Int32($0) })).expandedDimensions(axis: 0), caches: caches)
            eval(caches.flatMap { [$0.keys!, $0.values!] })
            start = end
        }
        for c in caches { c.reserve(Self.prefixHeadroom) }
        let p = PrefixCache(context: context, tokens: ids.count, caches: caches)
        prefixCache = p
        lastPrefill = PrefillInfo(tokens: ids.count, cached: false,
                                  ms: Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6, cacheBytes: p.bytes)
        return caches
    }

    func transcribeChunk(_ samples: [Float], lang: String?, context: String, abort: (() -> Bool)?,
                         stopIf: ((String) -> Bool)? = nil) throws -> QwenOutput {
        let seconds = Double(samples.count) / 16000
        let maxNew = min(512, max(128, Int((seconds * 12).rounded(.up)) + 32))
        let mel = try logMel(samples, nMels: model.config.audio.num_mel_bins)
        let feats = model.audio(mel.asType(model.dtype))                 // (n_audio, hidden)
        let nAudio = feats.dim(0)
        let T = QwenTokenizer.self
        let prefix = prefixIds(context)
        var suffix = [T.audioEnd, T.imEnd] + fixed.nl + [T.imStart] + fixed.assistant
        if let lang { suffix += tokenizer.encode("language \(lang)<asr_text>") }
        let embed = model.text.embed
        func emb(_ ids: [Int]) -> MLXArray { embed(MLXArray(ids.map { Int32($0) })) }
        let x: MLXArray, caches: [QKVCache]
        if usePrefixCache {
            caches = prefixCaches(context)
            x = concatenated([feats.asType(model.dtype), emb(suffix)], axis: 0).expandedDimensions(axis: 0)
        } else {
            caches = model.makeCaches()
            x = concatenated([emb(prefix), feats.asType(model.dtype), emb(suffix)], axis: 0).expandedDimensions(axis: 0)
            lastPrefill = PrefillInfo(tokens: prefix.count, cached: false, ms: 0)   // lazy: part of the first step
        }

        func sample(_ h: MLXArray) -> (MLXArray, MLXArray) {
            let logits = model.logits(h[0..., -1, 0...]).asType(.float32).reshaped(-1)
            let tok = argMax(logits, axis: -1)
            let lp = logits[tok] - logSumExp(logits, axis: -1)
            return (tok, lp)
        }
        var y = sample(model.text(x, caches: caches))
        asyncEval(y.0, y.1)
        var gen: [Int] = [], lps: [Float] = []
        while true {
            if abort?() == true { throw WhisperAborted() }
            // the next step is queued before the current token is read (mlx-lm style), so the GPU never waits
            let next = sample(model.text(embed(y.0.reshaped(1, 1).asType(.int32)), caches: caches))
            asyncEval(next.0, next.1)
            let t = y.0.item(Int.self)
            gen.append(t); lps.append(y.1.item(Float.self))
            if Self.eos.contains(t) || gen.count >= maxNew || Self.repeating(gen) { break }
            if let stopIf, gen.count % 8 == 0, stopIf(tokenizer.decode(gen)) { break }
            y = next
        }
        var raw = Self.fixRepetitions(tokenizer.decode(gen))
        var detected: String? = lang
        var first = 0
        if lang == nil {
            if let r = raw.range(of: "<asr_text>") {
                let head = raw[..<r.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
                detected = head.hasPrefix("language ") ? String(head.dropFirst(9)).trimmingCharacters(in: .whitespaces) : nil
                raw = String(raw[r.upperBound...])
            }
            if let i = gen.firstIndex(of: T.asrText) { first = i + 1 }
        } else if let r = raw.range(of: "<asr_text>") {
            raw = String(raw[r.upperBound...])
        }
        raw = Self.stripTrailingSpecials(raw)
        if detected?.lowercased() == "none" { raw = "" }     // "language None<asr_text>": no speech
        let steps = zip(gen, lps).dropFirst(first).filter { !tokenizer.isSpecial($0.0) }.map { ($0.0, $0.1) }
        return QwenOutput(text: raw, steps: steps, language: detected, promptTokens: prefix.count + nAudio + suffix.count,
                          generatedTokens: gen.count)
    }

    /// vxcheck qwentensors: mel, encoder output and the first-step logits of one chunk (no context, forced language).
    public func debugTensors(_ samples: [Float], language: String?, context: String) throws -> [String: MLXArray] {
        let mel = try logMel(samples, nMels: model.config.audio.num_mel_bins)
        let feats = model.audio(mel.asType(model.dtype))
        let T = QwenTokenizer.self
        let prefix = [T.imStart] + fixed.system + contextTokens(context) + [T.imEnd] + fixed.nl + [T.imStart] + fixed.user + [T.audioStart]
        var suffix = [T.audioEnd, T.imEnd] + fixed.nl + [T.imStart] + fixed.assistant
        if let lang = Self.languageName(language) { suffix += tokenizer.encode("language \(lang)<asr_text>") }
        func emb(_ ids: [Int]) -> MLXArray { model.text.embed(MLXArray(ids.map { Int32($0) })) }
        let x = concatenated([emb(prefix), feats.asType(model.dtype), emb(suffix)], axis: 0).expandedDimensions(axis: 0)
        let h = model.text(x, caches: model.makeCaches())
        let logits = model.logits(h[0..., -1, 0...]).asType(.float32)
        let L = x.dim(1)
        let mask = triu(MLXArray.full([L, L], values: MLXArray(Float(-1e9))), k: 1).asType(x.dtype).reshaped(1, 1, L, L)
        let h0 = model.text.layers[0](x, mask: mask, cache: QKVCache())
        let ly = model.text.layers[0], at = ly.attn
        let hx = ly.ln1(x)
        let qp = at.q(hx)
        let qn = at.qNorm(qp.reshaped(1, L, 16, 128)).transposed(0, 2, 1, 3)
        let kn = at.kNorm(at.k(hx).reshaped(1, L, 8, 128)).transposed(0, 2, 1, 3)
        let vv = at.v(hx).reshaped(1, L, 8, 128).transposed(0, 2, 1, 3)
        let pos = MLXArray((0 ..< L).map { Float($0) })
        let f = pos.expandedDimensions(axis: 1) * at._invFreq.expandedDimensions(axis: 0)
        let embR = concatenated([f, f], axis: -1)
        let c = cos(embR).asType(x.dtype), sn = sin(embR).asType(x.dtype)
        func rot(_ t: MLXArray) -> MLXArray { concatenated([-t[.ellipsis, 64...], t[.ellipsis, 0 ..< 64]], axis: -1) }
        let qr = qn * c + rot(qn) * sn, kr = kn * c + rot(kn) * sn
        let ao = MLXFast.scaledDotProductAttention(queries: qr, keys: kr, values: vv, scale: at.scale, mask: .array(mask))
        let dbg: [String: MLXArray] = ["d_hx": hx, "d_qp": qp, "d_qn": qn, "d_qr": qr, "d_ao": ao, "d_inv": at._invFreq]
        let ids = MLXArray((prefix + [Int](repeating: T.audioPad, count: feats.dim(0)) + suffix).map { Int32($0) })
        return ["mel": mel.asType(.float32), "feats": feats.asType(.float32), "logits": logits, "ids": ids,
                "emb": x.asType(.float32), "h0": h0.asType(.float32)].merging(dbg.mapValues { $0.asType(.float32) }) { a, _ in a }
    }

    // MARK: mlx_qwen3_asr helpers

    /// generate._detect_repetition: one token >= 20 times in a row, or a 2-10 token pattern repeated
    /// >= max(2, 20 / length) times at the end.
    static func repeating(_ t: [Int], threshold: Int = 20) -> Bool {
        guard t.count >= threshold else { return false }
        var count = 1
        for i in stride(from: t.count - 1, to: 0, by: -1) {
            if t[i] == t[i - 1] { count += 1; if count >= threshold { return true } } else { break }
        }
        for len in 2 ..< min(11, t.count / 2 + 1) {
            let pat = Array(t.suffix(len))
            var reps = 1, pos = t.count - len * 2
            while pos >= 0, Array(t[pos ..< pos + len]) == pat { reps += 1; pos -= len }
            if reps >= max(2, threshold / len) { return true }
        }
        return false
    }

    /// tokenizer._detect_and_fix_repetitions: runs of one character > 20 -> one; a 1-20 character pattern repeated
    /// >= 20 times -> once (python string semantics: unicode scalars).
    static func fixRepetitions(_ text: String, threshold: Int = 20) -> String {
        var s = Array(text.unicodeScalars)
        var out: [Unicode.Scalar] = []
        var i = 0
        while i < s.count {
            var j = i + 1
            while j < s.count && s[j] == s[i] { j += 1 }
            if j - i > threshold { out.append(s[i]) } else { out += s[i ..< j] }
            i = j
        }
        s = out
        func patterns(_ s: ArraySlice<Unicode.Scalar>) -> [Unicode.Scalar] {
            let n = s.count, b = s.startIndex
            if n < threshold * 2 { return Array(s) }
            var res: [Unicode.Scalar] = []
            var i = 0
            while i <= n - threshold * 2 {
                for k in 1 ... 20 {
                    if i + k * threshold > n { break }
                    let p = s[(b + i) ..< (b + i + k)]
                    var ok = true
                    for rep in 1 ..< threshold where !s[(b + i + rep * k) ..< (b + i + rep * k + k)].elementsEqual(p) { ok = false; break }
                    if !ok { continue }
                    var end = i + threshold * k
                    while end + k <= n && s[(b + end) ..< (b + end + k)].elementsEqual(p) { end += k }
                    return res + Array(p) + patterns(s[(b + end)...])
                }
                res.append(s[b + i]); i += 1
            }
            return res + Array(s[(b + i)...])
        }
        var v = String.UnicodeScalarView()
        v.append(contentsOf: patterns(s[...]))
        return String(v)
    }

    static func stripTrailingSpecials(_ s: String) -> String {
        var out = s.trimmingCharacters(in: .whitespacesAndNewlines)
        var changed = true
        while changed {
            changed = false
            for t in ["<|im_end|>", "<|endoftext|>"] where out.hasSuffix(t) {
                out = String(out.dropLast(t.count)).trimmingCharacters(in: .whitespacesAndNewlines); changed = true
            }
        }
        return out
    }
}

extension String {
    var nilIfEmpty: String? { isEmpty ? nil : self }
}
