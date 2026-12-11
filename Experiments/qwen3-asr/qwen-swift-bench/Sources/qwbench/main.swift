// qwbench MODEL_DIR ITEMS.json OUT.jsonl [--context-file F] [--language Chinese]
//   ITEMS = [{"key", "wav"}] (Experiments/qwen3-asr/items.py); one model load, greedy (temperature 0), per item wall ms.
//   First line: {"load_ms", "warmup_ms", footprint after load / warm-up}; last line {"end": true, footprint, lifetime peak}.
import AVFoundation
import Foundation
import MLX
import MLXAudioSTT

func arg(_ n: String) -> String? { let a = CommandLine.arguments; return a.firstIndex(of: n).flatMap { $0 + 1 < a.count ? a[$0 + 1] : nil } }
func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }
func footprint() -> (Int, Int) {
    var r = rusage_info_v4()
    let ok = withUnsafeMutablePointer(to: &r) { p in
        p.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0) } }
    return ok == 0 ? (Int(r.ri_phys_footprint / 1_000_000), Int(r.ri_lifetime_max_phys_footprint / 1_000_000)) : (-1, -1)
}
func wav(_ path: String) throws -> [Float] {
    let f = try AVAudioFile(forReading: URL(fileURLWithPath: path))
    let buf = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length))!
    try f.read(into: buf)
    precondition(f.processingFormat.sampleRate == 16000 && f.processingFormat.channelCount == 1)
    return Array(UnsafeBufferPointer(start: buf.floatChannelData![0], count: Int(buf.frameLength)))
}
func line(_ o: [String: Any]) -> String {
    String(data: try! JSONSerialization.data(withJSONObject: o, options: [.sortedKeys]), encoding: .utf8)! + "\n"
}
let a = CommandLine.arguments
let items = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: a[2]))) as! [[String: Any]]
let ctx = try arg("--context-file").map { try String(contentsOfFile: $0, encoding: .utf8) } ?? ""
let lang = arg("--language")
FileManager.default.createFile(atPath: a[3], contents: nil)
let out = FileHandle(forWritingAtPath: a[3])!
if let cl = arg("--cache-limit") { Memory.cacheLimit = Int(cl)! * 1_000_000 }
let f0 = footprint()
var t = now()
let model = try await Qwen3ASRModel.fromModelDirectory(URL(fileURLWithPath: a[1]))
let loadMs = now() - t
let f1 = footprint()
t = now()
_ = model.generate(audio: MLXArray([Float](repeating: 0, count: 16000)), context: "", language: lang)
let warmMs = now() - t
let f2 = footprint()
out.write(line(["load_ms": Int(loadMs), "warmup_ms": Int(warmMs), "fp_start": f0.0, "fp_after_load": f1.0,
                "fp_after_warmup": f2.0, "fp_peak_after_warmup": f2.1]).data(using: .utf8)!)
for it in items {
    let audio = try wav(it["wav"] as! String)
    let t = now()
    let r = model.generate(audio: MLXArray(audio), context: ctx, language: lang)
    let ms = now() - t
    out.write(line(["id": it["key"] as! String, "ms": Int(ms), "text": r.text, "audio_s": Double(audio.count) / 16000]).data(using: .utf8)!)
}
let f3 = footprint()
out.write(line(["end": true, "fp_end": f3.0, "fp_peak": f3.1, "mlx_peak_mb": Memory.peakMemory / 1_000_000]).data(using: .utf8)!)
