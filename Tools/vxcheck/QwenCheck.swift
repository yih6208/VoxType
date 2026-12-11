// vxcheck qwen ITEMS.json [--model M] [--context-file F | --prompt-file P] [--language zh] [--ref RUN.json]
//                          [--limit N] [--out OUT.jsonl] [--no-confidence] [--rounds N]
//   Every item through ASREngine.transcribe as the app calls it (Qwen3-ASR backend: speech gate, context echo guard,
//   normalisation). ITEMS = [{"key", "wav", "script"?, "ref"?}] (Experiments/qwen3-asr/items.py, $QW_WORK/items_*.json).
//   --ref: a qwen_run.py result file ({key: {"raw", "text"}}, e.g. $QW_WORK/runs/moona__Qwen3-ASR-1.7B-8bit__zh-A.json):
//   the raw transcript (before OpenCC) is compared with the Python reference; items the guards emptied while the
//   reference has text are listed as guard false positives.
import Foundation
import MLX
import VoxASR

func runQwenCheck() async throws {
    struct Item: Decodable { let key: String; let wav: String; let script: String?; let ref: String? }
    struct Ref: Decodable { let raw: String?; let text: String? }
    let model = arg("--model") ?? "mlx-community/Qwen3-ASR-1.7B-8bit"
    let items = try JSONDecoder().decode([Item].self, from: Data(contentsOf: URL(fileURLWithPath: positional()[0])))
    var ctx = try (arg("--context-file") ?? arg("--prompt-file")).map {
        try String(contentsOfFile: $0, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
    }
    // --fit N: whole terms from the front up to N tokens (the app's cap before the prefix cache: 1000)
    if let n = Int(arg("--fit") ?? ""), let c = ctx {
        let tok = try QwenTokenizer(modelDir: try await ModelStore.resolve(model) { _, _ in } log: { _ in })
        var out: [Substring] = [], used = 0
        for term in c.split(separator: "、") where !term.isEmpty {
            let k = tok.encode(String(term)).count + 1
            if used + k > n { break }
            out.append(term); used += k
        }
        ctx = out.joined(separator: "、")
        eprint("--fit \(n): \(out.count) terms, \(used) tokens")
    }
    let refs = try arg("--ref").map { try JSONDecoder().decode([String: Ref].self, from: Data(contentsOf: URL(fileURLWithPath: $0))) }
    let language = arg("--language") ?? "zh"
    let limit = Int(arg("--limit") ?? "") ?? items.count
    let rounds = Int(arg("--rounds") ?? "1") ?? 1
    let confidence = !CommandLine.arguments.contains("--no-confidence")
    let eng = try makeEngine()
    let t0 = now()
    try await eng.load(model)
    eprint(String(format: "load + warm-up %.0f ms, footprint %d MB, backend %@", now() - t0, ASREngine.footprintMB(),
                  eng.loadedKind?.rawValue ?? "?"))
    var out: FileHandle? = nil
    if let o = arg("--out") { FileManager.default.createFile(atPath: o, contents: nil); out = FileHandle(forWritingAtPath: o) }
    var n = 0, same = 0, differ = 0, guarded = 0, falsePos = 0, spans = 0
    var lat: [Double] = [], editsSum = 0, charsSum = 0
    for round in 0 ..< rounds {
        for it in items.prefix(limit) {
            let audio = try wav(it.wav)
            let t = now()
            let r = try await eng.transcribe(audio, model: model, language: language, prompt: ctx, script: it.script ?? "tw",
                                             confidence: confidence)
            let ms = now() - t
            lat.append(ms)
            guard round == 0 else { continue }
            n += 1
            spans += r.uncertain.count
            if r.note != nil { guarded += 1 }
            var status = "-"
            if let ref = refs?[it.key]?.raw {
                if r.raw == ref { same += 1; status = "same" } else {
                    differ += 1; status = "differs"
                    let e = editDistance(Array(ref.unicodeScalars), Array(r.raw.unicodeScalars))
                    editsSum += e; charsSum += max(1, ref.unicodeScalars.count)
                    if r.raw.isEmpty && !ref.isEmpty && r.note != nil { falsePos += 1; status = "GUARD-FP" }
                    print("\(it.key) [\(status)] edits \(e)\n  python: \(ref)\n  swift:  \(r.raw)\(r.note.map { "\n  note: \($0)" } ?? "")")
                }
            } else if r.note != nil || refs == nil {
                print("\(it.key): \(r.text.isEmpty ? "(empty)" : r.text)\(r.note.map { "  [\($0)]" } ?? "")  \(r.asrMs) ms")
            }
            if let i = r.info { eprint(i) }
            out?.write((json(["key": it.key, "raw": r.raw, "text": r.text, "ms": Int(ms), "asr_ms": r.asrMs, "status": status,
                              "note": r.note ?? "", "info": r.info ?? "", "audio_s": r.audioS,
                              "uncertain": r.uncertain.map { ["text": $0.text, "p": $0.p, "candidates": $0.candidates ?? []] }]) + "\n").data(using: .utf8)!)
        }
    }
    let s = lat.sorted()
    print(String(format: "items %d (x%d rounds): raw identical %d, differs %d (char edits %.2f%% of the reference), guards fired %d (false positives vs reference %d), spans %d; latency median %.0f ms p90 %.0f ms; footprint %d MB, MLX active %d MB (context cache %d MB) cache %d MB, peak %d MB",
                 n, rounds, same, differ, charsSum > 0 ? 100 * Double(editsSum) / Double(charsSum) : 0, guarded, falsePos, spans,
                 s.isEmpty ? 0 : s[s.count / 2], s.isEmpty ? 0 : s[Int(Double(s.count) * 0.9)], ASREngine.footprintMB(),
                 Memory.activeMemory / 1_000_000, eng.memory().contextMB, Memory.cacheMemory / 1_000_000, Memory.peakMemory / 1_000_000))
}

func editDistance<T: Equatable>(_ a: [T], _ b: [T]) -> Int {
    if a.isEmpty { return b.count }
    if b.isEmpty { return a.count }
    var prev = Array(0 ... b.count), cur = [Int](repeating: 0, count: b.count + 1)
    for i in 1 ... a.count {
        cur[0] = i
        for j in 1 ... b.count { cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1)) }
        swap(&prev, &cur)
    }
    return prev[b.count]
}
