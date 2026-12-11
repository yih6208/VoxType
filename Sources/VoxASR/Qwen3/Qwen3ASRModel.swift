// Qwen3-ASR (audio encoder + Qwen3 text decoder) on MLX. Module structure, weight names and the Swift layer code are
// adapted from mlx-audio-swift's MLXAudioSTT/Models/Qwen3ASR (MIT, Copyright (c) 2025 Prince Canuma, see NOTICE.md);
// the encoder's chunk / window handling follows mlx_qwen3_asr (moona3k, Apache-2.0), the runtime whose outputs matched
// the official qwen-asr on the evaluation (Experiments/qwen3-asr): per-100-frame conv chunks (a tail shorter than one
// chunk is not padded), per-chunk sinusoidal positions, attention within 8 s windows, encoder in the weights' dtype.
import Foundation
import MLX
import MLXNN

public struct Qwen3ASRConfig: Sendable {
    public struct Audio: Decodable, Sendable {
        let num_mel_bins, encoder_layers, encoder_attention_heads, encoder_ffn_dim, d_model: Int
        let max_source_positions, n_window, output_dim, n_window_infer, downsample_hidden_size: Int
    }
    public struct Text: Decodable, Sendable {
        let vocab_size, hidden_size, intermediate_size, num_hidden_layers, num_attention_heads, num_key_value_heads: Int
        let head_dim: Int
        let rms_norm_eps: Float
        let rope_theta: Float
        let tie_word_embeddings: Bool?
    }
    public struct Quant: Decodable, Sendable { let group_size: Int; let bits: Int }
    let audio: Audio
    let text: Text
    let quant: Quant?
    public let supportLanguages: [String]

    struct File: Decodable {
        struct Thinker: Decodable { let audio_config: Audio; let text_config: Text }
        let thinker_config: Thinker?
        let audio_config: Audio?
        let text_config: Text?
        let quantization: Quant?
        let support_languages: [String]?
        let model_type: String?
    }

    public static func load(_ dir: URL) throws -> Qwen3ASRConfig {
        let f = try JSONDecoder().decode(File.self, from: Data(contentsOf: dir.appendingPathComponent("config.json")))
        guard let a = f.thinker_config?.audio_config ?? f.audio_config, let t = f.thinker_config?.text_config ?? f.text_config
        else { throw ModelError.notFound("config.json is not a Qwen3-ASR config") }
        return Qwen3ASRConfig(audio: a, text: t, quant: f.quantization, supportLanguages: f.support_languages ?? [])
    }

    /// config.json says model_type qwen3_asr (Whisper configs have n_mels / n_audio_ctx instead).
    public static func isQwen3ASR(_ dir: URL) -> Bool {
        guard let d = try? Data(contentsOf: dir.appendingPathComponent("config.json")),
              let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return false }
        return (o["model_type"] as? String)?.hasPrefix("qwen3_asr") == true || o["thinker_config"] != nil
    }
}

// MARK: - audio encoder

final class QAudioAttention: Module {
    let heads: Int, headDim: Int, scale: Float
    @ModuleInfo(key: "q_proj") var q: Linear
    @ModuleInfo(key: "k_proj") var k: Linear
    @ModuleInfo(key: "v_proj") var v: Linear
    @ModuleInfo(key: "out_proj") var o: Linear

    init(_ d: Int, _ heads: Int) {
        self.heads = heads; headDim = d / heads; scale = pow(Float(d / heads), -0.5)
        _q.wrappedValue = Linear(d, d); _k.wrappedValue = Linear(d, d)
        _v.wrappedValue = Linear(d, d); _o.wrappedValue = Linear(d, d)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray? = nil) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        let qs = q(x).reshaped(B, L, heads, headDim).transposed(0, 2, 1, 3)
        let ks = k(x).reshaped(B, L, heads, headDim).transposed(0, 2, 1, 3)
        let vs = v(x).reshaped(B, L, heads, headDim).transposed(0, 2, 1, 3)
        let a = MLXFast.scaledDotProductAttention(queries: qs, keys: ks, values: vs, scale: scale,
                                                  mask: mask.map { .array($0) } ?? .none)
        return o(a.transposed(0, 2, 1, 3).reshaped(B, L, -1))
    }
}

final class QAudioLayer: Module {
    @ModuleInfo(key: "self_attn") var attn: QAudioAttention
    @ModuleInfo(key: "self_attn_layer_norm") var ln1: LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    @ModuleInfo(key: "final_layer_norm") var ln2: LayerNorm

    init(_ c: Qwen3ASRConfig.Audio) {
        _attn.wrappedValue = QAudioAttention(c.d_model, c.encoder_attention_heads)
        _ln1.wrappedValue = LayerNorm(dimensions: c.d_model)
        _fc1.wrappedValue = Linear(c.d_model, c.encoder_ffn_dim)
        _fc2.wrappedValue = Linear(c.encoder_ffn_dim, c.d_model)
        _ln2.wrappedValue = LayerNorm(dimensions: c.d_model)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray? = nil) -> MLXArray {
        let h = x + attn(ln1(x), mask: mask)
        let y = h + fc2(gelu(fc1(ln2(h))))
        // as the official torch encoder: clamp float16 activations after each layer (no inf / nan)
        return y.dtype == .float16 ? clip(y, min: MLXArray(Float(-64504)), max: MLXArray(Float(64504))).asType(.float16) : y
    }
}

final class QAudioEncoder: Module {
    let c: Qwen3ASRConfig.Audio
    @ModuleInfo(key: "conv2d1") var conv1: Conv2d
    @ModuleInfo(key: "conv2d2") var conv2: Conv2d
    @ModuleInfo(key: "conv2d3") var conv3: Conv2d
    @ModuleInfo(key: "conv_out") var convOut: Linear
    @ModuleInfo(key: "layers") var layers: [QAudioLayer]
    @ModuleInfo(key: "ln_post") var lnPost: LayerNorm
    @ModuleInfo(key: "proj1") var proj1: Linear
    @ModuleInfo(key: "proj2") var proj2: Linear
    let _pe: MLXArray      // not a parameter (leading underscore)

    init(_ c: Qwen3ASRConfig.Audio) {
        self.c = c
        let h = c.downsample_hidden_size
        _conv1.wrappedValue = Conv2d(inputChannels: 1, outputChannels: h, kernelSize: 3, stride: 2, padding: 1)
        _conv2.wrappedValue = Conv2d(inputChannels: h, outputChannels: h, kernelSize: 3, stride: 2, padding: 1)
        _conv3.wrappedValue = Conv2d(inputChannels: h, outputChannels: h, kernelSize: 3, stride: 2, padding: 1)
        let freq = ((((c.num_mel_bins + 1) / 2) + 1) / 2 + 1) / 2
        _convOut.wrappedValue = Linear(h * freq, c.d_model, bias: false)
        _layers.wrappedValue = (0 ..< c.encoder_layers).map { _ in QAudioLayer(c) }
        _lnPost.wrappedValue = LayerNorm(dimensions: c.d_model)
        _proj1.wrappedValue = Linear(c.d_model, c.d_model)
        _proj2.wrappedValue = Linear(c.d_model, c.output_dim)
        // official: log(10000) / (half - 1) (Python float), positions and timescales in float32
        let half = c.d_model / 2
        let inc = Float(Foundation.log(10000.0) / Double(half - 1))
        let inv = exp(-inc * MLXArray(0 ..< half).asType(.float32))
        let t = MLXArray(0 ..< c.max_source_positions).asType(.float32).expandedDimensions(axis: 1) * inv.expandedDimensions(axis: 0)
        _pe = concatenated([sin(t), cos(t)], axis: 1)
        eval(_pe)
    }

    private func stem(_ x: MLXArray) -> MLXArray { gelu(conv3(gelu(conv2(gelu(conv1(x)))))) }

    /// (n_mels, frames) -> (tokens, output_dim)
    func callAsFunction(_ mel: MLXArray) -> MLXArray {
        let total = mel.dim(1), chunk = c.n_window * 2, nMels = mel.dim(0)
        let nFull = total / chunk
        var parts: [MLXArray] = [], lens: [Int] = []
        if nFull > 0 {
            let full = mel[0..., 0 ..< nFull * chunk].reshaped(nMels, nFull, chunk).transposed(1, 0, 2)
            var x = stem(full.expandedDimensions(axis: -1))          // (n, F', T', C)
            let (F, T, C) = (x.dim(1), x.dim(2), x.dim(3))
            x = x.transposed(0, 2, 3, 1).reshaped(nFull * T, C * F)
            parts.append(x)
            lens += [Int](repeating: T, count: nFull)
        }
        if nFull * chunk < total {
            var tail = mel[0..., (nFull * chunk)...]
            let valid = (tail.dim(1) + 7) / 8
            if nFull > 0 { tail = padded(tail, widths: [IntOrPair((0, 0)), IntOrPair((0, chunk - tail.dim(1)))]) }
            var x = stem(tail.expandedDimensions(axis: 0).expandedDimensions(axis: -1))
            x = x[0..., 0..., 0 ..< valid, 0...]
            let (F, T, C) = (x.dim(1), x.dim(2), x.dim(3))
            parts.append(x.transposed(0, 2, 3, 1).reshaped(T, C * F))
            lens.append(T)
        }
        var x = convOut(concatenated(parts, axis: 0))
        let pos = concatenated(lens.map { _pe[0 ..< $0] }, axis: 0)
        x = x + pos.asType(x.dtype)
        // attention only within windows of n_window_infer frames (= 8 full chunks = 104 tokens), as mlx_qwen3_asr:
        // fewer than 20 windows (< 160 s) = one pass with an additive block-diagonal mask, else window by window
        let perWindow = lens[0] * (c.n_window_infer / chunk)
        let n = x.dim(0)
        var cu = [0]
        while cu.last! < n { cu.append(min(cu.last! + perWindow, n)) }
        var h = x.expandedDimensions(axis: 0)
        if cu.count <= 2 {
            for l in layers { h = l(h) }
        } else if cu.count - 1 < 20 {
            var ids = [Int32](repeating: 0, count: n)
            for w in 0 ..< cu.count - 1 { for i in cu[w] ..< cu[w + 1] { ids[i] = Int32(w) } }
            let wid = MLXArray(ids)
            let same = wid.expandedDimensions(axis: 1) .== wid.expandedDimensions(axis: 0)
            let minV: Float = h.dtype == .bfloat16 ? -3.3895313892515355e38 : (h.dtype == .float16 ? -65504 : -Float.greatestFiniteMagnitude)
            let mask = MLX.where(same, MLXArray(Float(0)), MLXArray(minV)).asType(h.dtype).reshaped(1, 1, n, n)
            for l in layers { h = l(h, mask: mask) }
        } else {
            for l in layers {
                h = concatenated((0 ..< cu.count - 1).map { l(h[0..., cu[$0] ..< cu[$0 + 1], 0...]) }, axis: 1)
            }
        }
        x = h[0]
        return proj2(gelu(proj1(lnPost(x))))
    }
}

// MARK: - text decoder

/// Keys / values preallocated in steps of 256 positions (mlx-lm's KVCacheSimple). A cached context prefix
/// (QwenEngine.PrefixCache) keeps its first `offset` positions and is rewound to them before every chunk: later
/// positions are overwritten before they are read (attention reads 0 ..< offset only).
final class QKVCache {
    var keys: MLXArray?, values: MLXArray?
    var offset = 0
    let step = 256
    /// Positions to allocate on the first update (chunked prefill of a long context: one allocation, no copies).
    var capacityHint = 0

    /// Room for `extra` more positions without a reallocation (a reallocation copies the whole buffer).
    func reserve(_ extra: Int) {
        guard let k = keys, let v = values, offset + extra > k.dim(2) else { return }
        let size = ((offset + extra - k.dim(2) + step - 1) / step) * step
        keys = concatenated([k, MLXArray.zeros([k.dim(0), k.dim(1), size, k.dim(3)], dtype: k.dtype)], axis: 2)
        values = concatenated([v, MLXArray.zeros([v.dim(0), v.dim(1), size, v.dim(3)], dtype: v.dtype)], axis: 2)
    }

    var bytes: Int { (keys?.nbytes ?? 0) + (values?.nbytes ?? 0) }
    func update(_ k: MLXArray, _ v: MLXArray) -> (MLXArray, MLXArray) {
        let prev = offset, n = k.dim(2)
        if keys == nil || prev + n > keys!.dim(2) {
            let size = ((max(n, keys == nil ? capacityHint - prev : 0) + step - 1) / step) * step
            let nk = MLXArray.zeros([k.dim(0), k.dim(1), size, k.dim(3)], dtype: k.dtype)
            let nv = MLXArray.zeros([v.dim(0), v.dim(1), size, v.dim(3)], dtype: v.dtype)
            if var ok = keys, var ov = values {
                if prev % step != 0 { ok = ok[.ellipsis, 0 ..< prev, 0...]; ov = ov[.ellipsis, 0 ..< prev, 0...] }
                keys = concatenated([ok, nk], axis: 2); values = concatenated([ov, nv], axis: 2)
            } else { keys = nk; values = nv }
        }
        offset += n
        keys![.ellipsis, prev ..< offset, 0...] = k
        values![.ellipsis, prev ..< offset, 0...] = v
        return (keys![.ellipsis, 0 ..< offset, 0...], values![.ellipsis, 0 ..< offset, 0...])
    }
}

final class QTextAttention: Module {
    let heads: Int, kvHeads: Int, headDim: Int, scale: Float
    @ModuleInfo(key: "q_proj") var q: Linear
    @ModuleInfo(key: "k_proj") var k: Linear
    @ModuleInfo(key: "v_proj") var v: Linear
    @ModuleInfo(key: "o_proj") var o: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    let _invFreq: MLXArray      // not a parameter

    init(_ c: Qwen3ASRConfig.Text) {
        heads = c.num_attention_heads; kvHeads = c.num_key_value_heads; headDim = c.head_dim
        scale = pow(Float(c.head_dim), -0.5)
        _q.wrappedValue = Linear(c.hidden_size, heads * headDim, bias: false)
        _k.wrappedValue = Linear(c.hidden_size, kvHeads * headDim, bias: false)
        _v.wrappedValue = Linear(c.hidden_size, kvHeads * headDim, bias: false)
        _o.wrappedValue = Linear(heads * headDim, c.hidden_size, bias: false)
        // eps 1e-5 (MLX's default) as mlx_qwen3_asr, the evaluation's reference; the official code uses rms_norm_eps
        // (1e-6): no measurable effect on the transcripts, the reference's numerics are kept
        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-5)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-5)
        // interleaved M-RoPE with the same position on all three axes (audio + text only) = rotate-half RoPE;
        // computed like mlx_qwen3_asr (cos / sin in float32, cast to the activations' dtype) for the same rounding
        if c.rope_theta == 1_000_000 && c.head_dim == 128 {
            _invFreq = MLXArray(Self.invFreq1e6.map { Float(bitPattern: $0) })
        } else {
            _invFreq = 1 / pow(MLXArray(c.rope_theta), MLXArray(stride(from: 0, to: c.head_dim, by: 2).map { Float($0) }) / Float(c.head_dim))
        }
    }

    /// 1 / 1e6 ** (arange(0, 128, 2) / 128) exactly as Python mlx 0.32.5 computes it on the GPU (mlx_qwen3_asr): this
    /// build's Metal pow rounds differently in 2/3 of the entries (different metallib compile), which moved the
    /// rotary angles by an ulp and flipped ~5 % of the transcripts on near-ties vs the evaluation's reference.
    static let invFreq1e6: [UInt32] = [
        0x3f800000, 0x3f4e4bad, 0x3f263de0, 0x3f05f6ef, 0x3ed7e89b, 0x3eadfcfe, 0x3e8c3504, 0x3e61f835, 0x3e361887, 0x3e12bd91,
        0x3dec7fd4, 0x3dbe94c6, 0x3d99940d, 0x3d778511, 0x3d47763e, 0x3d20bc1d, 0x3d0186e3, 0x3cd0c1a7, 0x3ca8398a, 0x3c879007,
        0x3c5a7bf2, 0x3c301051, 0x3c0de12d, 0x3be4aa46, 0x3bb8449c, 0x3b947dad, 0x3b6f520c, 0x3b40dac5, 0x3b1b690d, 0x3afa78f0,
        0x3ac9d75c, 0x3aa2a6f6, 0x3a83126f, 0x3a533f28, 0x3a2a3b43, 0x3a092e02, 0x39dd1725, 0x39b229fa, 0x398f9272, 0x39676490,
        0x393a7753, 0x39164323, 0x38f22ce2, 0x38c327b4, 0x389d43a4, 0x387d75d4, 0x384c3fbc, 0x382497aa, 0x3804a2b2, 0x37d5c441,
        0x37ac431d, 0x378ad0ed, 0x375fba4f, 0x37344a0d, 0x371148e3, 0x36ea2732, 0x36bcb0c1, 0x36980e01, 0x36751070, 0x36457bab,
        0x361f23e3, 0x36003dec, 0x35ceaf78, 0x35a68e4b,
    ]

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: QKVCache) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        var qs = qNorm(q(x).reshaped(B, L, heads, headDim)).transposed(0, 2, 1, 3)
        var ks = kNorm(k(x).reshaped(B, L, kvHeads, headDim)).transposed(0, 2, 1, 3)
        let vs = v(x).reshaped(B, L, kvHeads, headDim).transposed(0, 2, 1, 3)
        let pos = MLXArray((cache.offset ..< cache.offset + L).map { Float($0) })
        let f = pos.expandedDimensions(axis: 1) * _invFreq.expandedDimensions(axis: 0)
        let emb = concatenated([f, f], axis: -1)
        let cosE = cos(emb).asType(qs.dtype), sinE = sin(emb).asType(qs.dtype)
        func rot(_ t: MLXArray) -> MLXArray {
            let h = headDim / 2
            return concatenated([-t[.ellipsis, h...], t[.ellipsis, 0 ..< h]], axis: -1)
        }
        qs = qs * cosE + rot(qs) * sinE
        ks = ks * cosE + rot(ks) * sinE
        let (kc, vc) = cache.update(ks, vs)
        let a = MLXFast.scaledDotProductAttention(queries: qs, keys: kc, values: vc, scale: scale,
                                                  mask: mask.map { .array($0) } ?? .none)
        return o(a.transposed(0, 2, 1, 3).reshaped(B, L, -1))
    }
}

final class QTextMLP: Module {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    init(_ c: Qwen3ASRConfig.Text) {
        _gate.wrappedValue = Linear(c.hidden_size, c.intermediate_size, bias: false)
        _up.wrappedValue = Linear(c.hidden_size, c.intermediate_size, bias: false)
        _down.wrappedValue = Linear(c.intermediate_size, c.hidden_size, bias: false)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { down(silu(gate(x)) * up(x)) }
}

final class QTextLayer: Module {
    @ModuleInfo(key: "self_attn") var attn: QTextAttention
    @ModuleInfo(key: "mlp") var mlp: QTextMLP
    @ModuleInfo(key: "input_layernorm") var ln1: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var ln2: RMSNorm
    init(_ c: Qwen3ASRConfig.Text) {
        _attn.wrappedValue = QTextAttention(c)
        _mlp.wrappedValue = QTextMLP(c)
        _ln1.wrappedValue = RMSNorm(dimensions: c.hidden_size, eps: c.rms_norm_eps)
        _ln2.wrappedValue = RMSNorm(dimensions: c.hidden_size, eps: c.rms_norm_eps)
    }
    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: QKVCache) -> MLXArray {
        let h = x + attn(ln1(x), mask: mask, cache: cache)
        return h + mlp(ln2(h))
    }
}

final class QTextModel: Module {
    @ModuleInfo(key: "embed_tokens") var embed: Embedding
    @ModuleInfo(key: "layers") var layers: [QTextLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm
    init(_ c: Qwen3ASRConfig.Text) {
        _embed.wrappedValue = Embedding(embeddingCount: c.vocab_size, dimensions: c.hidden_size)
        _layers.wrappedValue = (0 ..< c.num_hidden_layers).map { _ in QTextLayer(c) }
        _norm.wrappedValue = RMSNorm(dimensions: c.hidden_size, eps: c.rms_norm_eps)
    }
    func callAsFunction(_ h0: MLXArray, caches: [QKVCache]) -> MLXArray {
        var h = h0
        // a block of tokens: additive causal mask (-1e9 above the diagonal, mlx_qwen3_asr); after a cached prefix of
        // `offset` tokens the block sees all of it (zeros in front). One token: no mask.
        let L = h.dim(1)
        var mask: MLXArray? = nil
        if L > 1 {
            let offset = caches.first?.offset ?? 0
            var m = triu(MLXArray.full([L, L], values: MLXArray(Float(-1e9))), k: 1)
            if offset > 0 { m = concatenated([MLXArray.zeros([L, offset]), m], axis: 1) }
            mask = m.asType(h.dtype).reshaped(1, 1, L, offset + L)
        }
        for (l, c) in zip(layers, caches) { h = l(h, mask: mask, cache: c) }
        return norm(h)
    }
}

public final class Qwen3ASRModel: Module {
    public let config: Qwen3ASRConfig
    @ModuleInfo(key: "audio_tower") var audio: QAudioEncoder
    @ModuleInfo(key: "model") var text: QTextModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    init(_ c: Qwen3ASRConfig) {
        config = c
        _audio.wrappedValue = QAudioEncoder(c.audio)
        _text.wrappedValue = QTextModel(c.text)
        _lmHead.wrappedValue = (c.text.tie_word_embeddings ?? true) ? nil : Linear(c.text.hidden_size, c.text.vocab_size, bias: false)
    }

    var dtype: DType { text.norm.weight.dtype }

    func logits(_ h: MLXArray) -> MLXArray { lmHead.map { $0(h) } ?? text.embed.asLinear(h) }

    func makeCaches() -> [QKVCache] { text.layers.map { _ in QKVCache() } }

    /// Weights in the mlx-community layout (model.safetensors[.index.json]); quantized layers where `<path>.scales`
    /// exists (the audio tower stays in bf16).
    public static func load(_ dir: URL) throws -> Qwen3ASRModel {
        let c = try Qwen3ASRConfig.load(dir)
        let m = Qwen3ASRModel(c)
        var w: [String: MLXArray] = [:]
        let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }.sorted { $0.path < $1.path }
        for f in files { w.merge(try loadArrays(url: f)) { _, b in b } }
        var clean: [String: MLXArray] = [:]
        for (k, v) in w {
            var key = k
            if key.hasPrefix("thinker.") { key = String(key.dropFirst(8)) }
            if key == "lm_head.weight" && (c.text.tie_word_embeddings ?? true) { continue }
            // float16 activations like mlx_qwen3_asr's default (the evaluation's reference): floating weights, scales
            // and biases cast from bf16; packed quantized weights stay uint32
            clean[key] = v.dtype == .bfloat16 || v.dtype == .float32 ? v.asType(.float16) : v
        }
        if let q = c.quant {
            quantize(model: m, filter: { (path: String, _: Module) -> (groupSize: Int, bits: Int, mode: QuantizationMode)? in
                guard !path.hasPrefix("audio_tower"), clean["\(path).scales"] != nil else { return nil }
                return (groupSize: q.group_size, bits: q.bits, mode: .affine)
            })
        }
        try m.update(parameters: ModuleParameters.unflattened(clean), verify: .all)
        eval(m)
        return m
    }
}
