// MLX Swift prototype: mwbench MODEL_DIR ITEMS.json OUT.jsonl [--load-only] [--cache-limit MB]
import Foundation
import MLX
import MLXWhisper

let a = CommandLine.arguments
let modelDir = URL(fileURLWithPath: a[1]), itemsPath = a[2], outPath = a[3]
let out = Bench.Writer(outPath)
if let i = a.firstIndex(of: "--cache-limit") { MLX.Memory.cacheLimit = Int(a[i + 1])! * 1_000_000 }

let t0 = Bench.now()
let eng = try WhisperEngine(modelDir: modelDir)
let loadMs = Bench.now() - t0
let t1 = Bench.now()
_ = try eng.transcribe([Float](repeating: 0, count: 16000), language: "zh", promptTokens: [])
let warm = Bench.now() - t1
out.write(["backend": "mlx-swift", "model": a[1], "load_ms": Int(loadMs), "warmup_ms": Int(warm),
           "footprint_mb_load": Bench.footprint().1, "peak_mlx_mb_load": MLX.Memory.peakMemory / 1_000_000])
if a.contains("--tok-test") {
    // tokenizer check: encode each item's prompt text like python (" " + prompt)
    struct P: Decodable { let prompt: String; let prompt_tokens: [Int] }
    let ps = try JSONDecoder().decode([P].self, from: Data(contentsOf: URL(fileURLWithPath: itemsPath)))
    print("tokenizer matches:", eng.tokenizer.encode(" " + ps[0].prompt) == ps[0].prompt_tokens)
}
let terms: [String] = a.firstIndex(of: "--terms").map {
    (try? String(contentsOfFile: a[$0 + 1], encoding: .utf8))?.split(separator: "、").map(String.init).filter { !$0.isEmpty } ?? []
} ?? []
if !a.contains("--load-only") {
    for it in try Bench.items(itemsPath) {
        let audio = try Bench.wav(it.wav)
        let t = Bench.now()
        let r = try eng.transcribe(audio, language: it.language == "auto" ? nil : it.language, promptTokens: it.prompt_tokens)
        let ms = Bench.now() - t
        var post: [String: Any] = [:]
        if a.contains("--post") {
            let raw = PostProcess.joinText(r.segments, tokenizer: eng.tokenizer)
            let unc = raw.isEmpty ? [] : PostProcess.uncertainSpans(r.steps, text: raw, tokenizer: eng.tokenizer)
            post = ["raw": raw, "uncertain": unc.map { ["text": $0.text, "p": $0.p,
                                                         "candidates": PostProcess.termCandidates($0.text, terms: terms)] as [String: Any] }]
        }
        out.write(["id": it.id, "ms": ms, "post": post, "audio_s": Double(audio.count) / 16000,
                   "segments": r.segments.map { ["tokens": $0.tokens, "avg_logprob": $0.avgLogprob, "no_speech_prob": $0.noSpeechProb,
                                                  "compression_ratio": $0.compressionRatio, "start": $0.start, "end": $0.end] as [String: Any] },
                   "steps": r.steps.map { [Double($0.0), Double($0.1)] }])
    }
}
out.write(["end": true, "footprint_mb_peak": Bench.footprint().1, "peak_mlx_mb": MLX.Memory.peakMemory / 1_000_000])
