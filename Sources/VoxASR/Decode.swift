// Greedy decoding + the 30 s seek loop, a port of mlx_whisper decoding.py / transcribe.py restricted to what
// VoxType uses (temperature 0, no fallback, condition_on_previous_text=False, initial prompt, timestamps on),
// reproducing mlx-whisper's behaviour exactly (including its ApplyTimestampRules quirk, see below).
import Foundation
import MLX
import MLXNN
import zlib

public struct WhisperSegment: Sendable {
    public var start: Double, end: Double
    public var tokens: [Int]
    public var text: String
    public var avgLogprob: Double, noSpeechProb: Double, compressionRatio: Double
}

public struct WhisperResult: Sendable {
    public var segments: [WhisperSegment]
    public var language: String
    /// Every sampled token with its log-probability (after the logit filters), like server.py's TokenRecorder.
    public var steps: [(Int, Float)]
}

struct DecodingResult {
    var tokens: [Int]; var text: String; var avgLogprob: Double; var noSpeechProb: Double; var compressionRatio: Double
}

func compressionRatio(_ text: String) -> Double {
    let b = Data(text.utf8)
    guard !b.isEmpty else { return 0 }
    // zlib.compress(b) (level 6 with the zlib header), as in mlx_whisper.decoding.compression_ratio
    var len = compressBound(uLong(b.count))
    var out = [UInt8](repeating: 0, count: Int(len))
    let rc = b.withUnsafeBytes { compress2(&out, &len, $0.bindMemory(to: Bytef.self).baseAddress, uLong(b.count), 6) }
    return rc == Z_OK ? Double(b.count) / Double(len) : 0
}

/// Thrown when `transcribe`'s abort check returns true.
public struct WhisperAborted: Error {}

public final class WhisperEngine: @unchecked Sendable {
    public let model: WhisperModel
    public let tokenizer: WhisperTokenizer
    let resources: URL
    let dtype: DType = .float16
    private var suppressMask: MLXArray!
    let profile = ProcessInfo.processInfo.environment["VX_PROFILE"] != nil
    private var blankMask: MLXArray!

    /// The module's Resources (mel filters, tiktoken vocabulary, special tokens).
    public static var resourcesURL: URL { Bundle.module.resourceURL!.appendingPathComponent("Resources") }

    public init(modelDir: URL, resources: URL? = nil, tokenizer: WhisperTokenizer? = nil) throws {
        let res = resources ?? Self.resourcesURL
        self.resources = res
        self.tokenizer = try tokenizer ?? WhisperTokenizer(resources: res)
        model = try WhisperModel.load(modelDir)
        let s = self.tokenizer.specials, n = model.dims.n_vocab
        var sup = Set(s.non_speech_tokens)
        sup.formUnion([s.transcribe, s.translate, s.sot, s.sot_prev, s.sot_lm, s.no_speech])
        var m = [Float](repeating: 0, count: n)
        for t in sup where t < n { m[t] = -Float.infinity }
        suppressMask = MLXArray(m)
        var b = [Float](repeating: 0, count: n)
        for t in s.blank + [s.eot] { b[t] = -Float.infinity }
        blankMask = MLXArray(b)
    }

    // MARK: transcribe (transcribe.py)

    /// language nil = detect from the first 30 s. promptTokens = tokenizer.encode(" " + prompt.strip()).
    /// `abort` is checked before each window and decoding step (a live-preview pass stops when the final one is waiting).
    public func transcribe(_ audio: [Float], language: String?, promptTokens: [Int],
                           abort: (() -> Bool)? = nil) throws -> WhisperResult {
        let mel = try WhisperAudio.logMel(audio, nMels: model.dims.n_mels, padding: WhisperAudio.nSamples, resources: resources)
        let contentFrames = mel.dim(0) - WhisperAudio.nFrames
        var lang = language ?? "en"
        if language == nil {
            lang = detectLanguage(WhisperAudio.padOrTrim(mel).asType(dtype))
        }
        var steps: [(Int, Float)] = []
        var segments: [WhisperSegment] = []
        let inputStride = WhisperAudio.nFrames / model.dims.n_audio_ctx
        let timePrecision = Double(inputStride * WhisperAudio.hop) / Double(WhisperAudio.sampleRate)
        let tsBegin = tokenizer.timestampBegin
        var seek = 0
        var first = true
        while seek < contentFrames {
            let timeOffset = Double(seek * WhisperAudio.hop) / Double(WhisperAudio.sampleRate)
            let segmentSize = min(WhisperAudio.nFrames, contentFrames - seek)
            let segment = WhisperAudio.padOrTrim(mel[seek ..< (seek + segmentSize)]).asType(dtype)
            let segmentDuration = Double(segmentSize * WhisperAudio.hop) / Double(WhisperAudio.sampleRate)
            // condition_on_previous_text=False: only the first window sees the prompt
            if abort?() == true { throw WhisperAborted() }
            let r = try decode(segment, language: lang, prompt: first ? promptTokens : [], steps: &steps, abort: abort)
            first = false
            if r.noSpeechProb > 0.6 && !(r.avgLogprob > -1.0) {
                seek += segmentSize
                continue
            }
            let tokens = r.tokens
            let isTs = tokens.map { $0 >= tsBegin }
            let singleTsEnding = isTs.count >= 2 && !isTs[isTs.count - 2] && isTs[isTs.count - 1]
            var consecutive: [Int] = []
            if tokens.count >= 2 { for i in 1 ..< tokens.count where isTs[i - 1] && isTs[i] { consecutive.append(i) } }
            var current: [WhisperSegment] = []
            func newSeg(_ start: Double, _ end: Double, _ toks: [Int]) -> WhisperSegment {
                WhisperSegment(start: start, end: end, tokens: toks, text: tokenizer.decode(toks.filter { $0 < tokenizer.eot }),
                               avgLogprob: r.avgLogprob, noSpeechProb: r.noSpeechProb, compressionRatio: r.compressionRatio)
            }
            if !consecutive.isEmpty {
                var slices = consecutive
                if singleTsEnding { slices.append(tokens.count) }
                var last = 0
                for cur in slices {
                    let sl = Array(tokens[last ..< cur])
                    current.append(newSeg(timeOffset + Double(sl[0] - tsBegin) * timePrecision,
                                          timeOffset + Double(sl[sl.count - 1] - tsBegin) * timePrecision, sl))
                    last = cur
                }
                if singleTsEnding { seek += segmentSize } else { seek += (tokens[last - 1] - tsBegin) * inputStride }
            } else {
                var duration = segmentDuration
                if let lastTs = tokens.last(where: { $0 >= tsBegin }), lastTs != tsBegin {
                    duration = Double(lastTs - tsBegin) * timePrecision
                }
                current.append(newSeg(timeOffset, timeOffset + duration, tokens))
                seek += segmentSize
            }
            for i in current.indices where current[i].start == current[i].end || current[i].text.trimmingCharacters(in: .whitespaces).isEmpty {
                current[i].text = ""; current[i].tokens = []
            }
            segments += current
        }
        return WhisperResult(segments: segments, language: lang, steps: steps)
    }

    func detectLanguage(_ mel: MLXArray) -> String {
        let feats = model.encoder(mel.expandedDimensions(axis: 0))
        var cache: TextDecoder.Cache? = nil
        let logits = model.decoder(MLXArray([Int32(tokenizer.specials.sot)]).reshaped(1, 1), feats, cache: &cache)[0, 0].asType(.float32)
        let langs = tokenizer.specials.languages.indices.map { tokenizer.specials.sot + 1 + $0 }
        var mask = [Float](repeating: -Float.infinity, count: model.dims.n_vocab)
        for t in langs { mask[t] = 0 }
        let best = argMax(logits + MLXArray(mask)).item(Int.self)
        return tokenizer.languageCode(best) ?? "en"
    }

    // MARK: decode one 30 s window (decoding.py DecodingTask.run, greedy, batch 1)

    func decode(_ mel: MLXArray, language: String, prompt: [Int], steps: inout [(Int, Float)],
                abort: (() -> Bool)? = nil) throws -> DecodingResult {
        let s = tokenizer.specials
        let nCtx = model.dims.n_text_ctx
        let sampleLen = nCtx / 2
        let sotSeq = [s.sot, tokenizer.languageToken(language) ?? (s.sot + 1), s.transcribe]
        var initial = sotSeq
        if !prompt.isEmpty { initial = [s.sot_prev] + Array(prompt.suffix(nCtx / 2 - 1)) + sotSeq }
        let sampleBegin = initial.count
        let sotIndex = initial.firstIndex(of: s.sot)!
        let maxInitialTsIndex = Int((1.0 / (Double(WhisperAudio.chunk) / Double(model.dims.n_audio_ctx))).rounded())

        let tp0 = DispatchTime.now().uptimeNanoseconds
        let feats = model.encoder(mel.expandedDimensions(axis: 0))
        if profile { eval(feats) }
        let tp1 = DispatchTime.now().uptimeNanoseconds
        var cache: TextDecoder.Cache? = nil
        var tokens = initial
        var sumLogprob: Float = 0
        var noSpeech: Double = .nan

        // first step: the whole initial sequence
        var pre = model.decoder(MLXArray(initial.map { Int32($0) }).reshaped(1, -1), feats, cache: &cache).asType(.float32)
        let probsAtSot = softmax(pre[0, sotIndex], axis: -1)[s.no_speech]
        var logits = pre[0, -1]
        var completed = false
        for i in 0 ..< sampleLen {
            if i > 0 {
                if tokens.count > nCtx { break }
                if abort?() == true { throw WhisperAborted() }
                pre = model.decoder(MLXArray([Int32(tokens.last!)]).reshaped(1, 1), feats, cache: &cache).asType(.float32)
                logits = pre[0, -1]
            }
            // logit filters: SuppressBlank, SuppressTokens, ApplyTimestampRules
            if tokens.count == sampleBegin { logits = logits + blankMask }
            logits = logits + suppressMask
            logits = applyTimestampRules(logits, tokens: tokens, sampleBegin: sampleBegin, maxInitial: maxInitialTsIndex)
            // GreedyDecoder.update
            if completed {   // python computes one more step after EOT (forced to EOT, recorded), then stops
                let lp = logits[s.eot] - logSumExp(logits, axis: -1)
                steps.append((s.eot, lp.item(Float.self)))
                break
            }
            let next = argMax(logits, axis: -1)
            let lp = logits[next] - logSumExp(logits, axis: -1)
            eval(next, lp, probsAtSot)
            if i == 0 { noSpeech = Double(probsAtSot.item(Float.self)) }
            let nt = next.item(Int.self)
            let lpv = lp.item(Float.self)
            steps.append((nt, lpv))
            sumLogprob += lpv
            tokens.append(nt)
            completed = nt == s.eot
        }
        if profile {
            let tp2 = DispatchTime.now().uptimeNanoseconds
            FileHandle.standardError.write("encoder \((tp1 - tp0) / 1_000_000) ms, decode \((tp2 - tp1) / 1_000_000) ms for \(tokens.count - sampleBegin) tokens (prompt \(sampleBegin))\n".data(using: .utf8)!)
        }
        var out = Array(tokens[sampleBegin...])
        if let e = out.firstIndex(of: s.eot) { out = Array(out[..<e]) }
        let text = tokenizer.decode(out).trimmingCharacters(in: .whitespacesAndNewlines)
        return DecodingResult(tokens: out, text: text, avgLogprob: Double(sumLogprob) / Double(out.count + 1),
                              noSpeechProb: noSpeech, compressionRatio: compressionRatio(text))
    }

    // MARK: tensor parity (vxcheck tensors, Experiments/eval/tensor_parity.py)

    /// The first window's fp16 log-mel (3000 × n_mels), the encoder output and the decoder logits (float32, before the
    /// logit filters) for the initial sequence, as `decode` computes them.
    public func debugTensors(_ audio: [Float], language: String, promptTokens: [Int]) throws -> (initial: [Int], tensors: [String: MLXArray]) {
        let mel = try WhisperAudio.logMel(audio, nMels: model.dims.n_mels, padding: WhisperAudio.nSamples, resources: resources)
        let content = mel.dim(0) - WhisperAudio.nFrames
        let seg = WhisperAudio.padOrTrim(mel[0 ..< min(WhisperAudio.nFrames, content)]).asType(dtype)
        let s = tokenizer.specials, nCtx = model.dims.n_text_ctx
        let sotSeq = [s.sot, tokenizer.languageToken(language) ?? (s.sot + 1), s.transcribe]
        let initial = promptTokens.isEmpty ? sotSeq : [s.sot_prev] + Array(promptTokens.suffix(nCtx / 2 - 1)) + sotSeq
        let feats = model.encoder(seg.expandedDimensions(axis: 0))
        var cache: TextDecoder.Cache? = nil
        let logits = model.decoder(MLXArray(initial.map { Int32($0) }).reshaped(1, -1), feats, cache: &cache)[0, -1].asType(.float32)
        // encoder stages, to see where the two implementations part
        let enc = model.encoder, x0 = seg.expandedDimensions(axis: 0)
        let c1 = gelu(enc.conv1(x0)), c2 = gelu(enc.conv2(c1))
        let x1 = c2 + enc.pos.a
        let ln0 = enc.blocks[0].attnLn(x1)
        let q0 = enc.blocks[0].attn.query(ln0)
        let a0 = enc.blocks[0].attn(ln0).0
        let b0 = enc.blocks[0](x1).0
        eval(seg, feats, logits, c1, c2, b0, ln0, a0, q0)
        return (initial, ["audio": MLXArray(audio), "mel": seg, "feats": feats[0], "first_logits": logits,
                          "conv1": c1[0], "conv2": c2[0], "pos": enc.pos.a, "ln0": ln0[0], "q0": q0[0],
                          "attn0": a0[0], "block0": b0[0]])
    }

    /// mlx_whisper ApplyTimestampRules. NB: mlx-whisper 0.4.3 collects timestamp *indices* (`i for i, v in enumerate(seq)`)
    /// instead of values, so its "timestamps must not decrease" mask is always empty; reproduced as is.
    func applyTimestampRules(_ logits: MLXArray, tokens: [Int], sampleBegin: Int, maxInitial: Int) -> MLXArray {
        let s = tokenizer.specials, tb = s.timestamp_begin, n = logits.dim(-1)
        var mask = [Float](repeating: 0, count: n)
        mask[s.no_timestamps] = -.infinity
        let seq = Array(tokens[sampleBegin...])
        let lastWas = seq.count >= 1 && seq[seq.count - 1] >= tb
        let penultWas = seq.count < 2 || seq[seq.count - 2] >= tb
        if lastWas {
            if penultWas { for i in tb ..< n { mask[i] = -.infinity } } else { for i in 0 ..< s.eot { mask[i] = -.infinity } }
        }
        let tsIdx = seq.indices.filter { seq[$0] > tb }
        if var last = tsIdx.last {
            if last == 0 || penultWas { last += 1 }
            if last > tb { for i in tb ..< min(last, n) { mask[i] = -.infinity } }   // (never true: index, not value)
        }
        if tokens.count == sampleBegin {
            for i in 0 ..< tb { mask[i] = -.infinity }
            for i in (tb + maxInitial + 1) ..< n { mask[i] = -.infinity }
        }
        let lp = logits - logSumExp(logits, axis: -1, keepDims: true)
        let tsLp = logSumExp(lp[tb...], axis: -1)
        let maxText = lp[..<tb].max()
        var m = MLXArray(mask)
        let textMask = which(tsLp .> maxText, MLXArray(Float(-Float.infinity)), m[..<tb])
        m = concatenated([textMask, m[tb...]])
        return logits + m
    }
}
