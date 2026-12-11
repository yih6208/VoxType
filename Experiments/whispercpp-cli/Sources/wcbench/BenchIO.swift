// Shared by the phase-1 backend prototypes (copied into each package): items.json in, JSONL out, wav loading, memory.
import AVFoundation
import Darwin
import Foundation

struct BenchItem: Decodable { let id: String; let wav: String; let language: String; let prompt_tokens: [Int] }

enum Bench {
    static func items(_ path: String) throws -> [BenchItem] {
        try JSONDecoder().decode([BenchItem].self, from: Data(contentsOf: URL(fileURLWithPath: path)))
    }

    /// 16 kHz mono float32 samples.
    static func wav(_ path: String) throws -> [Float] {
        let f = try AVAudioFile(forReading: URL(fileURLWithPath: path))
        let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
        if f.processingFormat.sampleRate == 16000 && f.processingFormat.channelCount == 1 {
            let buf = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length))!
            try f.read(into: buf)
            return Array(UnsafeBufferPointer(start: buf.floatChannelData![0], count: Int(buf.frameLength)))
        }
        let conv = AVAudioConverter(from: f.processingFormat, to: fmt)!
        let inBuf = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length))!
        try f.read(into: inBuf)
        let out = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(Double(f.length) * 16000 / f.processingFormat.sampleRate) + 1024)!
        var done = false
        _ = conv.convert(to: out, error: nil) { _, st in
            if done { st.pointee = .noDataNow; return nil }
            done = true; st.pointee = .haveData; return inBuf
        }
        return Array(UnsafeBufferPointer(start: out.floatChannelData![0], count: Int(out.frameLength)))
    }

    /// (current, peak) physical footprint in MB (what Activity Monitor shows as "Memory"; includes Metal / ANE buffers).
    static func footprint() -> (Int, Int) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        guard kr == KERN_SUCCESS else { return (0, 0) }
        return (Int(info.phys_footprint / 1_000_000), Int(info.ledger_phys_footprint_peak / 1_000_000))
    }

    final class Writer {
        let h: FileHandle
        init(_ path: String) { FileManager.default.createFile(atPath: path, contents: nil); h = FileHandle(forWritingAtPath: path)! }
        func write(_ obj: [String: Any]) {
            var d = try! JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
            d.append(0x0A); h.write(d)
        }
    }

    static func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }
}
