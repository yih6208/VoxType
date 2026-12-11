// whisper.cpp prototype: wcbench MODEL.bin ITEMS.json OUT.jsonl [--no-flash] [--threads N] [--load-only] [--beam N]
import CWhisper
import Foundation

let a = CommandLine.arguments
let modelPath = a[1], itemsPath = a[2], outPath = a[3]
func opt(_ k: String) -> String? { a.firstIndex(of: k).map { a[$0 + 1] } }
let threads = Int32(opt("--threads") ?? "4")!
let out = Bench.Writer(outPath)

let t0 = Bench.now()
var cp = whisper_context_default_params()
cp.use_gpu = true
cp.flash_attn = !a.contains("--no-flash")
guard let ctx = whisper_init_from_file_with_params(modelPath, cp) else { fatalError("load failed") }
let loadMs = Bench.now() - t0

func run(_ audio: [Float], _ lang: String, _ prompt: [Int]) -> [String: Any] {
    var p = whisper_full_default_params(opt("--beam") != nil ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY)
    if let b = opt("--beam") { p.beam_search.beam_size = Int32(b)! }
    p.n_threads = threads
    p.no_context = true
    p.no_timestamps = a.contains("--no-ts")
    p.print_progress = false; p.print_realtime = false; p.print_special = false; p.print_timestamps = false
    p.suppress_blank = true
    p.suppress_nst = true
    p.temperature = 0
    p.temperature_inc = 0          // no fallback (server.py: temperature=0.0 only)
    p.max_initial_ts = 1.0
    p.logprob_thold = -1.0
    p.no_speech_thold = 0.6
    let langC = strdup(lang == "auto" ? "auto" : lang)
    defer { free(langC) }
    p.language = UnsafePointer(langC)
    p.detect_language = false
    let toks = prompt.map { whisper_token($0) }
    return toks.withUnsafeBufferPointer { tp in
        if !toks.isEmpty { p.prompt_tokens = tp.baseAddress; p.prompt_n_tokens = Int32(toks.count) }
        let rc = audio.withUnsafeBufferPointer { whisper_full(ctx, p, $0.baseAddress, Int32(audio.count)) }
        precondition(rc == 0, "whisper_full failed \(rc)")
        var segs: [[String: Any]] = [], steps: [[Double]] = []
        for s in 0..<whisper_full_n_segments(ctx) {
            var ids: [Int] = [], lp = 0.0
            let n = whisper_full_n_tokens(ctx, s)
            for i in 0..<n {
                let d = whisper_full_get_token_data(ctx, s, i)
                ids.append(Int(d.id)); lp += Double(d.plog)
                steps.append([Double(d.id), Double(d.plog)])
            }
            segs.append(["tokens": ids, "avg_logprob": n > 0 ? lp / Double(n + 1) : 0,
                         "no_speech_prob": Double(whisper_full_get_segment_no_speech_prob(ctx, s)),
                         "start": Double(whisper_full_get_segment_t0(ctx, s)) / 100, "end": Double(whisper_full_get_segment_t1(ctx, s)) / 100])
        }
        return ["segments": segs, "steps": steps]
    }
}

let t1 = Bench.now()
_ = run([Float](repeating: 0, count: 16000), "zh", [])
let warm = Bench.now() - t1
out.write(["backend": "whisper.cpp", "model": modelPath, "units": cp.flash_attn ? "fa" : "nofa", "load_ms": Int(loadMs), "warmup_ms": Int(warm),
           "footprint_mb_load": Bench.footprint().1])
if !a.contains("--load-only") {
    for it in try Bench.items(itemsPath) {
        let audio = try Bench.wav(it.wav)
        let t = Bench.now()
        var r = run(audio, it.language, it.prompt_tokens)
        r["ms"] = Bench.now() - t; r["id"] = it.id; r["audio_s"] = Double(audio.count) / 16000
        out.write(r)
    }
}
out.write(["end": true, "footprint_mb_peak": Bench.footprint().1])
whisper_free(ctx)
