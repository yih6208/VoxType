// vxcheck: checks for the native engine (no app needed).
//   vxcheck asr FIXTURE.json --prompt-file P [--model M] [--limit N] [--out OUT.jsonl]
//       every fixture item through ASREngine.transcribe (as the app calls it), text + uncertain spans vs Python
//   vxcheck long OUT.wav [--model M] [--prompt-file P] [--script tw] WAV...
//       concatenate WAVs (> 30 s: seek loop), write OUT.wav, transcribe, print JSON (compare: Experiments/eval/worker_ref.py)
//   vxcheck opencc IN.json OUT.json
//       IN = ["text", ...]; OUT = [{"s2twp", "t2s", "tw", "cn"}] (compare: Experiments/eval/opencc_parity.py)
//   vxcheck partial WAV     (live preview is skipped, not queued, while busy)
//   vxcheck download [REPO]   (into $HF_HUB_CACHE: resume, size + sha256 check)
//   vxcheck serve   (stdin JSON lines -> asr_ms per wav, for Experiments/eval/bench_asr.py)
//   vxcheck llm --provider P --model M [--base-url U] [--format F] [--auth A] [--key-env VAR] [--repeat N] [--warm]
//       one cleanup request through the VoxLLM adapter (key from an environment variable; see LLMCheck.swift)
//   vxcheck qwen ITEMS.json [--model M] [--context-file F] [--ref RUN.json] [--limit N] [--out OUT.jsonl]
//       Qwen3-ASR through ASREngine (guards, normalisation) vs the Python reference (see QwenCheck.swift)
//   vxcheck qwentensors WAV OUT.safetensors [--context-file F]   (mel / encoder / layer 0 / first logits, vs Python)
//   vxcheck qwentok TEXTFILE [--model M]   (Qwen tokenizer: token ids of the file's text, one JSON line)
//   vxcheck mem [--model M] [--prompt-file P] WAV...
//       footprint / MLX memory after load, after N dictations, after clearing the cache and after unloading
import AVFoundation
import Foundation
import MLX
import VoxASR
import VoxOpenCC

func arg(_ name: String) -> String? {
    let a = CommandLine.arguments
    return a.firstIndex(of: name).flatMap { $0 + 1 < a.count ? a[$0 + 1] : nil }
}
/// Positional arguments after the subcommand (options with values removed).
func positional() -> [String] {
    var out: [String] = []
    var skip = false
    for a in CommandLine.arguments.dropFirst(2) {
        if skip { skip = false; continue }
        if a.hasPrefix("--") { skip = true; continue }
        out.append(a)
    }
    return out
}
func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }
func json(_ o: Any) -> String {
    String(data: try! JSONSerialization.data(withJSONObject: o, options: [.sortedKeys, .withoutEscapingSlashes]), encoding: .utf8)!
}
func eprint(_ s: String) { FileHandle.standardError.write((s + "\n").data(using: .utf8)!) }

/// 16 kHz mono float32.
func wav(_ path: String) throws -> [Float] {
    guard let a = AudioFileReader.load16k(path) else { throw ModelError.notFound("cannot read \(path)") }
    return a
}

func writeWav(_ samples: [Float], _ path: String) throws {
    let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
    let settings: [String: Any] = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 16000, AVNumberOfChannelsKey: 1,
                                   AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true]
    let f = try AVAudioFile(forWriting: URL(fileURLWithPath: path), settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
    let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(samples.count))!
    buf.frameLength = AVAudioFrameCount(samples.count)
    samples.withUnsafeBufferPointer { buf.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
    try f.write(from: buf)
}

let model = arg("--model") ?? "david20571015/Breeze-ASR-25-mlx-q8"
let prompt = try arg("--prompt-file").map { try String(contentsOfFile: $0, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines) }
let cmd = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : ""

func makeEngine() throws -> ASREngine {
    try ASREngine(cacheLimitMB: Int(arg("--cache-limit") ?? "512")!, log: { eprint("engine: " + $0) })
}

struct Fixture: Decodable {
    struct Span: Decodable, Equatable { let text: String; let p: Double; let candidates: [String]? }
    struct Item: Decodable { let id: String; let set: String; let wav: String; let language: String; let script: String
                             let text: String; let uncertain: [Span] }
    let model: String
    let items: [Item]
}

switch cmd {
case "llm":
    try await runLLMCheck()

case "qwen":
    try await runQwenCheck()

case "qwentensors":
    // vxcheck qwentensors WAV OUT.safetensors [--context-file F]: Qwen3-ASR mel / encoder output / first logits
    let p = positional()
    let repo = arg("--model") ?? "mlx-community/Qwen3-ASR-1.7B-8bit"
    guard let dir = ModelStore.cachedSnapshot(repo) else { eprint("\(repo) not in the HF cache"); exit(1) }
    let q = try QwenEngine(modelDir: dir)
    let ctx = try arg("--context-file").map { try String(contentsOfFile: $0, encoding: .utf8) } ?? ""
    try save(arrays: try q.debugTensors(try wav(p[0]), language: "zh", context: ctx), url: URL(fileURLWithPath: p[1]))

case "qwennorm":
    // Qwen3-ASR output normalisation + guards on fixed cases (expected output after =>)
    let cases: [(String, String)] = [
        ("請把 Trello 上的 A B C 卡片指派給我", "請把 Trello 上的 ABC 卡片指派給我"),
        ("然後 v of s t 加一就是 r t 加一", "然後 v of st 加一就是 rt 加一"),
        ("這個 V set 的 S A 啊", "這個 V set 的 SA 啊"),
        ("Docker的image太大了之後", "Docker 的 image 太大了之後"),
        ("I I think it's a b test", "I I think it's a b test"),
        ("A I 很重要，用了5個 G P U。", "AI 很重要，用了 5 個 GPU。"),
        ("eight, eight, e i g h t, eight.", "eight, eight, eight, eight."),
        ("向右零點二分", "向右零點二分"),
        ("ESP32的GPIO設定", "ESP32 的 GPIO 設定"),
    ]
    var bad = 0
    for (i, o) in cases {
        let got = QwenText.normalize(i)
        if got != o { bad += 1 }
        print("\(got == o ? "ok  " : "FAIL") \(i) => \(got)")
    }
    let ctx = "Kubernetes、Grafana、GitHub、PyTorch、Docker、Redis"
    let echo: [(String, Bool)] = [("Kubernetes、Grafana、GitHub、PyTorch。", true), ("kubernetes grafana github", true),
                                  ("我把 Kubernetes 的 Grafana 上傳到 GitHub", false), ("GitHub、PyTorch、Docker", true), ("PyTorch、GitHub、Kubernetes", false)]
    for (t, want) in echo {
        let got = QwenGuards.contextEcho(t, context: ctx)
        if got != want { bad += 1 }
        print("\(got == want ? "ok  " : "FAIL") echo(\(t)) = \(got)")
    }
    for (t, want) in [("嗯。", true), ("嗯，啊。", true), ("嗯好", false), ("", false), ("呃 OK", false)] {
        let got = QwenGuards.fillerOnly(t)
        if got != want { bad += 1 }
        print("\(got == want ? "ok  " : "FAIL") filler(\(t)) = \(got)")
    }
    print(bad == 0 ? "all ok" : "\(bad) FAILED")

case "qwentok":
    let repo = arg("--model") ?? "mlx-community/Qwen3-ASR-1.7B-8bit"
    guard let dir = ModelStore.cachedSnapshot(repo) else { eprint("\(repo) not in the HF cache"); exit(1) }
    let tok = try QwenTokenizer(modelDir: dir)
    let text = try String(contentsOfFile: positional()[0], encoding: .utf8)
    let ids = tok.encode(text)
    print(json(["ids": ids, "decoded_equal": tok.decode(ids) == text]))

case "asr":
    let fx = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: URL(fileURLWithPath: positional()[0])))
    let limit = Int(arg("--limit") ?? "") ?? fx.items.count
    let eng = try makeEngine()
    let t0 = now()
    try await eng.load(model)
    eprint(String(format: "load + warm-up %.0f ms, footprint %d MB", now() - t0, ASREngine.footprintMB()))
    var out: FileHandle? = nil
    if let o = arg("--out") { FileManager.default.createFile(atPath: o, contents: nil); out = FileHandle(forWritingAtPath: o) }
    var textDiff = 0, spanDiff = 0, n = 0, spans = 0
    var lat: [Double] = []
    for it in fx.items.prefix(limit) {
        let audio = try wav(it.wav)
        let t = now()
        let r = try await eng.transcribe(audio, model: model, language: it.language, prompt: prompt, script: it.script, confidence: true)
        lat.append(now() - t)
        n += 1
        let sw = r.uncertain.map { Fixture.Span(text: $0.text, p: $0.p, candidates: $0.candidates) }
        spans += it.uncertain.count
        let td = r.text != it.text, sd = sw != it.uncertain
        if td { textDiff += 1 }
        if sd { spanDiff += 1 }
        if td || sd {
            print("\(it.id) [\(it.set)]\(td ? " TEXT" : "")\(sd ? " SPANS" : "")")
            if td { print("  python: \(it.text)\n  swift:  \(r.text)") }
            if sd { print("  python: \(it.uncertain.map { "\($0.text):\($0.p) \($0.candidates ?? [])" })\n  swift:  \(sw.map { "\($0.text):\($0.p) \($0.candidates ?? [])" })") }
        }
        out?.write((json(["id": it.id, "text": r.text, "ms": lat.last!, "asr_ms": r.asrMs,
                          "uncertain": r.uncertain.map { ["text": $0.text, "p": $0.p, "candidates": $0.candidates ?? []] }]) + "\n").data(using: .utf8)!)
    }
    let s = lat.sorted()
    print(String(format: "items %d: text differs %d, uncertain spans differ %d (python spans %d); latency median %.0f ms p90 %.0f ms; footprint %d MB, MLX active %d MB cache %d MB, peak %d MB",
                 n, textDiff, spanDiff, spans, s[s.count / 2], s[Int(Double(s.count) * 0.9)], ASREngine.footprintMB(),
                 Memory.activeMemory / 1_000_000, Memory.cacheMemory / 1_000_000, Memory.peakMemory / 1_000_000))

case "long":
    let p = positional()
    var audio: [Float] = []
    for w in p.dropFirst() { audio += try wav(w); audio += [Float](repeating: 0, count: 8000) }
    try writeWav(audio, p[0])
    let eng = try makeEngine()
    try await eng.load(model)
    let t = now()
    let r = try await eng.transcribe(audio, model: model, language: "zh", prompt: prompt, script: arg("--script") ?? "tw", confidence: true)
    print(json(["wav": p[0], "audio_s": r.audioS, "ms": Int(now() - t), "text": r.text,
                "uncertain": r.uncertain.map { ["text": $0.text, "p": $0.p, "candidates": $0.candidates ?? []] as [String: Any] }]))

case "opencc":
    let p = positional()
    let texts = try JSONDecoder().decode([String].self, from: Data(contentsOf: URL(fileURLWithPath: p[0])))
    let t = now()
    OpenCC.preload()
    eprint(String(format: "dictionaries loaded in %.0f ms", now() - t))
    let t1 = now()
    let out = texts.map { s in ["s2twp": OpenCC.convert(s, .s2twp), "t2s": OpenCC.convert(s, .t2s),
                                "tw": OpenCC.convertScript(s, script: "tw"), "cn": OpenCC.convertScript(s, script: "cn")] }
    eprint(String(format: "%d texts converted in %.0f ms", texts.count, now() - t1))
    try JSONSerialization.data(withJSONObject: out, options: [.withoutEscapingSlashes]).write(to: URL(fileURLWithPath: p[1]))

case "mem":
    let wavs = try positional().map(wav)
    let rounds = Int(arg("--rounds") ?? "20")!
    func report(_ what: String) {
        print(String(format: "%-28@ footprint %5d MB  MLX active %5d MB  cache %5d MB  peak %5d MB", what as NSString,
                     ASREngine.footprintMB(), Memory.activeMemory / 1_000_000, Memory.cacheMemory / 1_000_000, Memory.peakMemory / 1_000_000))
    }
    report("start")
    let eng = try makeEngine()
    let t0 = now()
    try await eng.load(model)
    print(String(format: "load + warm-up %.0f ms", now() - t0))
    report("after load")
    for i in 0 ..< rounds {
        _ = try await eng.transcribe(wavs[i % wavs.count], model: model, language: "zh", prompt: prompt, script: "tw", confidence: true)
    }
    report("after \(rounds) dictations")
    Memory.clearCache()
    report("after cache clear")
    await eng.unload()
    report("after unload")
    try await Task.sleep(nanoseconds: 3_000_000_000)
    report("after unload + 3 s")
    if let pause = arg("--pause") {
        print("pid \(getpid()), pausing \(pause) s"); fflush(stdout)
        try await Task.sleep(nanoseconds: UInt64(Double(pause)! * 1e9))
    }
    let t1 = now()
    _ = try await eng.transcribe(wavs[0], model: model, language: "zh", prompt: prompt, script: "tw")
    print(String(format: "reload + first dictation %.0f ms", now() - t1))
    report("after reload")

case "partial":
    // a partial transcription is skipped (nil) while a full one runs, and runs when the engine is idle
    let audio = try wav(positional()[0])
    let eng = try makeEngine()
    try await eng.load(model)
    let full = Task { try await eng.transcribe(audio, model: model, language: "zh", prompt: prompt, script: "tw", confidence: true) }
    try await Task.sleep(nanoseconds: 50_000_000)
    let busy = await eng.transcribePartial(audio, model: model, language: "zh", prompt: prompt, script: "tw")
    let f = try await full.value
    let idle = await eng.transcribePartial(audio, model: model, language: "zh", prompt: prompt, script: "tw")
    print("while busy: \(busy.map { "\"\($0)\"" } ?? "nil (skipped)")\nfull: \(f.text)\nwhen idle: \(idle ?? "nil")")
    // a final transcription requested while a preview (25 s of audio) runs: the preview stops, the final does not wait
    var long: [Float] = []
    while long.count < 25 * 16000 { long += audio }
    long = Array(long.prefix(25 * 16000))
    var t = now()
    _ = await eng.transcribePartial(long, model: model, language: "zh", prompt: prompt, script: "tw")
    let previewAlone = now() - t
    t = now()
    _ = try await eng.transcribe(audio, model: model, language: "zh", prompt: prompt, script: "tw", confidence: true)
    let finalAlone = now() - t
    let preview = Task { await eng.transcribePartial(long, model: model, language: "zh", prompt: prompt, script: "tw") }
    try await Task.sleep(nanoseconds: 150_000_000)
    t = now()
    _ = try await eng.transcribe(audio, model: model, language: "zh", prompt: prompt, script: "tw", confidence: true)
    let finalDuring = now() - t
    let pv = await preview.value
    print(String(format: "preview of 25 s alone %.0f ms; final alone %.0f ms; final requested 150 ms into a preview %.0f ms (preview %@)",
                 previewAlone, finalAlone, finalDuring, pv == nil ? "stopped" : "finished first"))

case "download":
    // vxcheck download REPO: resolve / download into $HF_HUB_CACHE (resumes a partial file, verifies size + sha256)
    let repo = positional().first ?? model
    let t = now()
    let dir = try await ModelStore.resolve(repo, progress: { _, text in eprint(text) }, log: { eprint("store: " + $0) })
    print(json(["dir": dir.path, "ms": Int(now() - t)]))

case "tensors":
    // vxcheck tensors OUTDIR ID...: Swift side of Experiments/eval/tensor_parity.py (items + prompt tokens from
    // /tmp/voxtype_phase1/items.json); writes OUTDIR/<id>.swift.safetensors + .swift.json
    let p = positional()
    let outDir = p[0]
    struct It: Decodable { let id: String; let wav: String; let language: String; let prompt_tokens: [Int] }
    let items = try JSONDecoder().decode([It].self, from: Data(contentsOf: URL(fileURLWithPath: "/tmp/voxtype_phase1/items.json")))
    guard let dir = ModelStore.cachedSnapshot(model) else { eprint("\(model) not in the HF cache"); exit(1) }
    let w = try WhisperEngine(modelDir: dir)
    try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
    for id in p.dropFirst() {
        guard let it = items.first(where: { $0.id == id }) else { eprint("no item \(id)"); continue }
        let audio = try wav(it.wav)
        let (initial, t) = try w.debugTensors(audio, language: it.language, promptTokens: it.prompt_tokens)
        try save(arrays: t, url: URL(fileURLWithPath: "\(outDir)/\(id).swift.safetensors"))
        let r = try w.transcribe(audio, language: it.language, promptTokens: it.prompt_tokens)
        let text = PostProcess.joinText(r.segments, tokenizer: w.tokenizer)
        try json(["id": id, "initial": initial, "text": text, "steps": r.steps.map { [$0.0, Double($0.1)] as [Any] }] as [String: Any])
            .write(toFile: "\(outDir)/\(id).swift.json", atomically: true, encoding: .utf8)
        print(id, text)
    }

case "serve":
    // one request per stdin line: {"wav", "prompt"?, "language"?, "script"?, "confidence"?} -> one JSON line
    // {"asr_ms" (engine-internal, = the app's asr_ms), "wall_ms", "text"}; used to interleave with the app (bench_asr.py)
    let eng = try makeEngine()
    try await eng.load(model)
    print(json(["ready": true])); fflush(stdout)
    while let line = readLine() {
        guard let d = line.data(using: .utf8), let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
              let w = o["wav"] as? String else { continue }
        let audio = try wav(w)
        let t = now()
        let r = try await eng.transcribe(audio, model: model, language: o["language"] as? String ?? "zh",
                                         prompt: o["prompt"] as? String ?? prompt, script: o["script"] as? String ?? "tw",
                                         confidence: o["confidence"] as? Bool ?? true)
        print(json(["asr_ms": r.asrMs, "wall_ms": Int(now() - t), "text": r.text])); fflush(stdout)
    }

default:
    eprint("usage: vxcheck asr|qwen|qwentok|long|opencc|mem|partial|download|tensors|serve|llm ... (see Tools/vxcheck/main.swift)")
    exit(2)
}
