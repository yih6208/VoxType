// WhisperKit prototype: wkbench MODEL_DIR ITEMS.json OUT.jsonl [--gpu|--ane|--cpu] [--load-only] [--no-ts]
import CoreML
import Foundation
import WhisperKit

let a = CommandLine.arguments
let modelDir = a[1], itemsPath = a[2], outPath = a[3]
let units: MLComputeUnits = a.contains("--gpu") ? .cpuAndGPU : a.contains("--cpu") ? .cpuOnly : a.contains("--all") ? .all : .cpuAndNeuralEngine
let specials = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments.first(where: { $0.hasSuffix("whisper_specials.json") }) ?? "../assets/whisper_specials.json"))) as! [String: Any]
let out = Bench.Writer(outPath)

let t0 = Bench.now()
let config = WhisperKitConfig(modelFolder: modelDir,
                              tokenizerFolder: URL(fileURLWithPath: (ProcessInfo.processInfo.environment["MODELS"] ?? NSHomeDirectory() + "/models") + "/Breeze-ASR-25-hf"),
                              computeOptions: ModelComputeOptions(melCompute: .cpuAndGPU, audioEncoderCompute: units, textDecoderCompute: units),
                              verbose: false, logLevel: .error, prewarm: false, load: true, download: false)
let wk = try await WhisperKit(config)
let loadMs = Bench.now() - t0
// warm-up (first prediction on the ANE is slower)
let t1 = Bench.now()
_ = try await wk.transcribe(audioArray: [Float](repeating: 0, count: 16000), decodeOptions: DecodingOptions(language: "zh", temperatureFallbackCount: 0))
let warmMs = Bench.now() - t1
out.write(["backend": "whisperkit", "model": modelDir, "units": "\(units.rawValue)", "load_ms": Int(loadMs), "warmup_ms": Int(warmMs),
           "footprint_mb_load": Bench.footprint().1])

var suppress = (specials["non_speech_tokens"] as! [Int])
for k in ["transcribe", "translate", "sot", "sot_prev", "sot_lm", "no_speech"] { suppress.append(specials[k] as! Int) }

if !a.contains("--load-only") {
    for it in try Bench.items(itemsPath) {
        let audio = try Bench.wav(it.wav)
        var opt = DecodingOptions(task: .transcribe, language: it.language == "auto" ? nil : it.language, temperature: 0,
                                  temperatureFallbackCount: 0, usePrefillPrompt: true, detectLanguage: it.language == "auto",
                                  skipSpecialTokens: false, withoutTimestamps: a.contains("--no-ts"), maxInitialTimestamp: 1.0,
                                  promptTokens: it.prompt_tokens.isEmpty ? nil : it.prompt_tokens,
                                  suppressBlank: true, suppressTokens: suppress,
                                  compressionRatioThreshold: 2.4, logProbThreshold: -1.0, firstTokenLogProbThreshold: nil,
                                  noSpeechThreshold: 0.6)
        opt.chunkingStrategy = ChunkingStrategy.none
        let t = Bench.now()
        let res = try await wk.transcribe(audioArray: audio, decodeOptions: opt)
        let ms = Bench.now() - t
        var segs: [[String: Any]] = [], steps: [[Double]] = []
        for r in res { for s in r.segments {
            segs.append(["tokens": s.tokens, "avg_logprob": s.avgLogprob, "no_speech_prob": s.noSpeechProb,
                         "compression_ratio": s.compressionRatio, "start": s.start, "end": s.end])
            for d in s.tokenLogProbs { for (k, v) in d { steps.append([Double(k), Double(v)]) } }
        } }
        out.write(["id": it.id, "ms": ms, "audio_s": Double(audio.count) / 16000, "segments": segs, "steps": steps])
    }
}
out.write(["end": true, "footprint_mb_peak": Bench.footprint().1])
