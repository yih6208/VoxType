// Audio files -> 16 kHz mono float32 (vxcheck, the app's pipeline debug hook).
import AVFoundation

public enum AudioFileReader {
    /// The whole file as 16 kHz mono float32, or nil. Reads in chunks: a single AVAudioFile.read(into:) with a buffer
    /// of the file's length can stop at a multiple of 4096 frames (it returned 69,632 of 70,012 frames for the TTS
    /// wavs), which changed the log-mel and the transcript of those items.
    public static func load16k(_ path: String) -> [Float]? {
        guard let f = try? AVAudioFile(forReading: URL(fileURLWithPath: path)) else { return nil }
        let inFmt = f.processingFormat
        guard let outFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)
        else { return nil }
        let chunk: AVAudioFrameCount = 16384
        func next() -> AVAudioPCMBuffer? {
            guard f.framePosition < f.length, let b = AVAudioPCMBuffer(pcmFormat: inFmt, frameCapacity: chunk),
                  (try? f.read(into: b)) != nil, b.frameLength > 0 else { return nil }
            return b
        }
        var out: [Float] = []
        out.reserveCapacity(Int(Double(f.length) * 16000 / inFmt.sampleRate) + 16)
        if inFmt.sampleRate == 16000 && inFmt.channelCount == 1 && inFmt.commonFormat == .pcmFormatFloat32 {
            while let b = next() { out += UnsafeBufferPointer(start: b.floatChannelData![0], count: Int(b.frameLength)) }
            return out
        }
        guard let conv = AVAudioConverter(from: inFmt, to: outFmt) else { return nil }
        var ended = false
        while true {
            guard let ob = AVAudioPCMBuffer(pcmFormat: outFmt, frameCapacity: chunk) else { return nil }
            var err: NSError?
            let st = conv.convert(to: ob, error: &err) { _, status in
                if ended { status.pointee = .endOfStream; return nil }
                guard let b = next() else { ended = true; status.pointee = .endOfStream; return nil }
                status.pointee = .haveData
                return b
            }
            if err != nil { return nil }
            if ob.frameLength > 0 { out += UnsafeBufferPointer(start: ob.floatChannelData![0], count: Int(ob.frameLength)) }
            if st == .endOfStream || st == .error || (ended && ob.frameLength == 0) { break }
        }
        return out
    }
}
