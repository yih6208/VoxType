// Whisper model, a port of mlx_whisper/whisper.py. Module / parameter names match the mlx-whisper safetensors
// (encoder.blocks.N.attn.query ...), so the same weights files load unchanged (fp16 and quantized).
// Linear / Embedding layers are built directly from the loaded arrays (QuantizedLinear / QuantizedEmbedding when the
// file has `<path>.scales`), so loading never materialises a float layer first.
import Foundation
import MLX
import MLXNN

public struct WhisperDims: Decodable, Sendable {
    public let n_mels, n_audio_ctx, n_audio_state, n_audio_head, n_audio_layer: Int
    public let n_vocab, n_text_ctx, n_text_state, n_text_head, n_text_layer: Int
    public struct Quant: Decodable, Sendable { public let group_size: Int; public let bits: Int }
    public let quantization: Quant?
}

final class Box { let a: MLXArray; init(_ a: MLXArray) { self.a = a } }

/// The loaded weights file, handing out layers built from its arrays.
final class Weights {
    let w: [String: MLXArray]
    let quant: WhisperDims.Quant?
    init(_ w: [String: MLXArray], quant: WhisperDims.Quant?) { self.w = w; self.quant = quant }

    func linear(_ path: String, bias: Bool = true) -> Linear {
        guard let weight = w["\(path).weight"] else { fatalError("missing \(path).weight") }
        let b = bias ? w["\(path).bias"] : nil
        if let q = quant, let scales = w["\(path).scales"] {
            return QuantizedLinear(weight: weight, bias: b, scales: scales, biases: w["\(path).biases"],
                                   groupSize: q.group_size, bits: q.bits)
        }
        return Linear(weight: weight, bias: b)
    }

    func embedding(_ path: String) -> Embedding {
        guard let weight = w["\(path).weight"] else { fatalError("missing \(path).weight") }
        if let q = quant, let scales = w["\(path).scales"] {
            return QuantizedEmbedding(weight: weight, scales: scales, biases: w["\(path).biases"],
                                      groupSize: q.group_size, bits: q.bits)
        }
        return Embedding(weight: weight)
    }
}

func sinusoids(_ length: Int, _ channels: Int, maxTimescale: Float = 10000) -> MLXArray {
    // in Double like Python (math.log / int), then float32: a Float log here differs by one ulp and made the
    // positional embedding (and every encoder output) differ from mlx_whisper
    let inc = Float(Foundation.log(Double(maxTimescale)) / Double(channels / 2 - 1))
    let inv = exp(-inc * MLXArray(0 ..< (channels / 2)).asType(.float32))
    let t = MLXArray(0 ..< length).asType(.float32).expandedDimensions(axis: 1) * inv.expandedDimensions(axis: 0)
    return concatenated([sin(t), cos(t)], axis: 1)
}

final class MultiHeadAttention: Module {
    let nHead: Int
    @ModuleInfo var query: Linear
    @ModuleInfo var key: Linear
    @ModuleInfo var value: Linear
    @ModuleInfo var out: Linear

    init(_ nHead: Int, _ w: Weights, _ p: String) {
        self.nHead = nHead
        _query.wrappedValue = w.linear("\(p).query")
        _key.wrappedValue = w.linear("\(p).key", bias: false)
        _value.wrappedValue = w.linear("\(p).value")
        _out.wrappedValue = w.linear("\(p).out")
    }

    /// Returns (output, (k, v)).
    func callAsFunction(_ x: MLXArray, xa: MLXArray? = nil, mask: MLXArray? = nil, kv: (MLXArray, MLXArray)? = nil)
        -> (MLXArray, (MLXArray, MLXArray))
    {
        let q = query(x)
        var k: MLXArray, v: MLXArray
        if let xa {
            if let kv { (k, v) = kv } else { k = key(xa); v = value(xa) }
        } else {
            k = key(x); v = value(x)
            if let kv { k = concatenated([kv.0, k], axis: 1); v = concatenated([kv.1, v], axis: 1) }
        }
        return (out(qkv(q, k, v, mask)), (k, v))
    }

    private func qkv(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, _ mask: MLXArray?) -> MLXArray {
        let (b, nCtx, nState) = (q.dim(0), q.dim(1), q.dim(2))
        let scale = pow(Float(nState / nHead), -0.25)
        let q = q.reshaped(b, nCtx, nHead, -1).transposed(0, 2, 1, 3) * scale
        let k = k.reshaped(b, k.dim(1), nHead, -1).transposed(0, 2, 3, 1) * scale
        let v = v.reshaped(b, v.dim(1), nHead, -1).transposed(0, 2, 1, 3)
        var qk = matmul(q, k)
        if let mask { qk = qk + mask[0 ..< nCtx, 0 ..< nCtx] }
        let w = softmax(qk, axis: -1, precise: true)
        return matmul(w, v).transposed(0, 2, 1, 3).reshaped(b, nCtx, nState)
    }
}

final class ResidualAttentionBlock: Module {
    @ModuleInfo var attn: MultiHeadAttention
    @ModuleInfo(key: "attn_ln") var attnLn: LayerNorm
    @ModuleInfo(key: "cross_attn") var crossAttn: MultiHeadAttention?
    @ModuleInfo(key: "cross_attn_ln") var crossAttnLn: LayerNorm?
    @ModuleInfo var mlp1: Linear
    @ModuleInfo var mlp2: Linear
    @ModuleInfo(key: "mlp_ln") var mlpLn: LayerNorm

    init(_ nState: Int, _ nHead: Int, cross: Bool, _ w: Weights, _ p: String) {
        _attn.wrappedValue = MultiHeadAttention(nHead, w, "\(p).attn")
        _attnLn.wrappedValue = LayerNorm(dimensions: nState)
        _crossAttn.wrappedValue = cross ? MultiHeadAttention(nHead, w, "\(p).cross_attn") : nil
        _crossAttnLn.wrappedValue = cross ? LayerNorm(dimensions: nState) : nil
        _mlp1.wrappedValue = w.linear("\(p).mlp1")
        _mlp2.wrappedValue = w.linear("\(p).mlp2")
        _mlpLn.wrappedValue = LayerNorm(dimensions: nState)
    }

    typealias KV = (MLXArray, MLXArray)
    func callAsFunction(_ x: MLXArray, xa: MLXArray? = nil, mask: MLXArray? = nil, cache: (KV?, KV?) = (nil, nil))
        -> (MLXArray, (KV?, KV?))
    {
        var x = x
        let (y, kv) = attn(attnLn(x), mask: mask, kv: cache.0)
        x = x + y
        var cross: KV? = nil
        if let crossAttn, let crossAttnLn {
            let (y2, ckv) = crossAttn(crossAttnLn(x), xa: xa, kv: cache.1)
            x = x + y2
            cross = ckv
        }
        x = x + mlp2(gelu(mlp1(mlpLn(x))))
        return (x, (kv, cross))
    }
}

final class AudioEncoder: Module {
    @ModuleInfo var conv1: Conv1d
    @ModuleInfo var conv2: Conv1d
    @ModuleInfo var blocks: [ResidualAttentionBlock]
    @ModuleInfo(key: "ln_post") var lnPost: LayerNorm
    let pos: Box

    init(_ d: WhisperDims, dtype: DType, _ w: Weights) {
        _conv1.wrappedValue = Conv1d(inputChannels: d.n_mels, outputChannels: d.n_audio_state, kernelSize: 3, padding: 1)
        _conv2.wrappedValue = Conv1d(inputChannels: d.n_audio_state, outputChannels: d.n_audio_state, kernelSize: 3, stride: 2, padding: 1)
        pos = Box(sinusoids(d.n_audio_ctx, d.n_audio_state).asType(dtype))
        _blocks.wrappedValue = (0 ..< d.n_audio_layer).map {
            ResidualAttentionBlock(d.n_audio_state, d.n_audio_head, cross: false, w, "encoder.blocks.\($0)")
        }
        _lnPost.wrappedValue = LayerNorm(dimensions: d.n_audio_state)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var x = gelu(conv1(x))
        x = gelu(conv2(x))
        x = x + pos.a
        for b in blocks { x = b(x).0 }
        return lnPost(x)
    }
}

final class TextDecoder: Module {
    @ModuleInfo(key: "token_embedding") var tokenEmbedding: Embedding
    @ParameterInfo(key: "positional_embedding") var positionalEmbedding: MLXArray
    @ModuleInfo var blocks: [ResidualAttentionBlock]
    @ModuleInfo var ln: LayerNorm
    let mask: Box

    init(_ d: WhisperDims, dtype: DType, _ w: Weights) {
        _tokenEmbedding.wrappedValue = w.embedding("decoder.token_embedding")
        _positionalEmbedding.wrappedValue = MLXArray.zeros([d.n_text_ctx, d.n_text_state])
        _blocks.wrappedValue = (0 ..< d.n_text_layer).map {
            ResidualAttentionBlock(d.n_text_state, d.n_text_head, cross: true, w, "decoder.blocks.\($0)")
        }
        _ln.wrappedValue = LayerNorm(dimensions: d.n_text_state)
        mask = Box(MultiHeadAttention.causalMask(d.n_text_ctx).asType(dtype))
    }

    typealias Cache = [(ResidualAttentionBlock.KV?, ResidualAttentionBlock.KV?)]

    func callAsFunction(_ x: MLXArray, _ xa: MLXArray, cache: inout Cache?) -> MLXArray {
        let offset = cache?.first?.0?.0.dim(1) ?? 0
        var h = tokenEmbedding(x) + positionalEmbedding[offset ..< (offset + x.dim(-1))]
        var newCache: Cache = []
        for (i, b) in blocks.enumerated() {
            let (y, c) = b(h, xa: xa, mask: mask.a, cache: cache?[i] ?? (nil, nil))
            h = y
            newCache.append(c)
        }
        cache = newCache
        return tokenEmbedding.asLinear(ln(h))
    }
}

extension MultiHeadAttention {
    /// nn.MultiHeadAttention.create_additive_causal_mask
    static func causalMask(_ n: Int) -> MLXArray {
        let idx = MLXArray(0 ..< n)
        let m = idx.expandedDimensions(axis: 1) .< idx.expandedDimensions(axis: 0)
        return m.asType(.float32) * Float(-1e9)
    }
}

public final class WhisperModel: Module {
    public let dims: WhisperDims
    @ModuleInfo var encoder: AudioEncoder
    @ModuleInfo var decoder: TextDecoder

    init(_ d: WhisperDims, dtype: DType, _ w: Weights) {
        dims = d
        _encoder.wrappedValue = AudioEncoder(d, dtype: dtype, w)
        _decoder.wrappedValue = TextDecoder(d, dtype: dtype, w)
    }

    /// Loads an mlx-whisper model directory (config.json + weights.safetensors), e.g. the HF snapshot of
    /// david20571015/Breeze-ASR-25-mlx-q8.
    public static func load(_ dir: URL, dtype: DType = .float16) throws -> WhisperModel {
        let d = try JSONDecoder().decode(WhisperDims.self, from: Data(contentsOf: dir.appendingPathComponent("config.json")))
        var w = try loadArrays(url: dir.appendingPathComponent("weights.safetensors"))
        w.removeValue(forKey: "alignment_heads")
        let m = WhisperModel(d, dtype: dtype, Weights(w, quant: d.quantization))
        // LayerNorms, convolutions and the positional embedding (the layers built above already hold their arrays)
        try m.update(parameters: ModuleParameters.unflattened(w), verify: [.noUnusedKeys])
        eval(m.parameters())
        return m
    }
}
