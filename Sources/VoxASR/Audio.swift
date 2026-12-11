// Log-mel spectrogram, a line-by-line port of mlx_whisper/audio.py.
import Foundation
import MLX
import MLXFFT

public enum WhisperAudio {
    public static let sampleRate = 16000, nFFT = 400, hop = 160, chunk = 30
    public static let nSamples = chunk * sampleRate     // 480000
    public static let nFrames = nSamples / hop          // 3000

    nonisolated(unsafe) static var filters: [Int: MLXArray] = [:]

    static func melFilters(_ n: Int, resources: URL) throws -> MLXArray {
        if let f = filters[n] { return f }
        let a = try loadArrays(url: resources.appendingPathComponent("mel_filters.safetensors"))["mel_\(n)"]!
        filters[n] = a
        return a
    }

    /// np.hanning(401)[:-1]
    static let window: MLXArray = {
        let n = nFFT + 1
        let w = (0..<n).map { 0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(n - 1)) }
        return MLXArray(w.prefix(nFFT).map { Float($0) })
    }()

    /// (n_frames, n_mels), audio padded with `padding` zero samples on the right first.
    public static func logMel(_ samples: [Float], nMels: Int, padding: Int, resources: URL) throws -> MLXArray {
        var x = MLXArray(samples)
        if padding > 0 { x = MLX.padded(x, widths: [IntOrPair((0, padding))]) }
        // stft, reflect padding nperseg/2
        let p = nFFT / 2
        let n = x.dim(0)
        let prefix = x[1 ..< (p + 1)][.stride(by: -1)]
        let suffix = x[(n - p - 1) ..< (n - 1)][.stride(by: -1)]
        x = concatenated([prefix, x, suffix])
        let t = (x.size - nFFT + hop) / hop
        let frames = asStrided(x, [t, nFFT], strides: [hop, 1])
        let freqs = MLXFFT.rfft(frames * window)
        let mags = abs(freqs[0 ..< (t - 1)]).square()
        let melSpec = matmul(mags, try melFilters(nMels, resources: resources).T)
        var logSpec = log10(maximum(melSpec, MLXArray(Float(1e-10))))
        logSpec = maximum(logSpec, logSpec.max() - 8.0)
        return (logSpec + 4.0) / 4.0
    }

    /// pad_or_trim along axis 0 (frames) to `length`.
    static func padOrTrim(_ mel: MLXArray, _ length: Int = nFrames) -> MLXArray {
        let n = mel.dim(0)
        if n > length { return mel[0 ..< length] }
        if n < length { return MLX.padded(mel, widths: [IntOrPair((0, length - n)), IntOrPair((0, 0))]) }
        return mel
    }
}
