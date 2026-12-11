// Whisper multilingual tokenizer: tiktoken byte-level BPE (multilingual.tiktoken from openai/whisper, MIT),
// same pre-tokenizer regex and special-token layout as mlx_whisper.tokenizer.get_encoding.
import Foundation

public final class WhisperTokenizer: @unchecked Sendable {
    public struct Specials: Decodable {
        public let languages: [String]
        public let eot, sot, sot_prev, sot_lm, no_speech, no_timestamps, timestamp_begin, transcribe, translate: Int
        public let non_speech_tokens: [Int]
        public let blank: [Int]
        public let n_vocab: Int
    }

    public let specials: Specials
    private var ranks: [Data: Int] = [:]
    private var bytesOf: [Data] = []           // token id -> bytes (ordinary tokens)
    private let regex: NSRegularExpression
    private var cache: [String: [Int]] = [:]
    private let lock = NSLock()

    public var eot: Int { specials.eot }
    public var timestampBegin: Int { specials.timestamp_begin }

    public init(resources: URL) throws {
        specials = try JSONDecoder().decode(Specials.self, from: Data(contentsOf: resources.appendingPathComponent("whisper_specials.json")))
        let text = try String(contentsOf: resources.appendingPathComponent("multilingual.tiktoken"), encoding: .utf8)
        var list: [(Data, Int)] = []
        for line in text.split(separator: "\n") {
            let p = line.split(separator: " ")
            guard p.count == 2, let d = Data(base64Encoded: String(p[0])), let r = Int(p[1]) else { continue }
            list.append((d, r))
        }
        bytesOf = [Data](repeating: Data(), count: list.count)
        ranks.reserveCapacity(list.count)
        for (d, r) in list { ranks[d] = r; bytesOf[r] = d }
        regex = try NSRegularExpression(pattern: #"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#)
    }

    public func languageToken(_ code: String) -> Int? {
        specials.languages.firstIndex(of: code).map { specials.sot + 1 + $0 }
    }

    public func languageCode(_ token: Int) -> String? {
        let i = token - specials.sot - 1
        return i >= 0 && i < specials.languages.count ? specials.languages[i] : nil
    }

    /// Bytes of an ordinary token (empty for special tokens).
    public func tokenBytes(_ t: Int) -> Data { t >= 0 && t < bytesOf.count ? bytesOf[t] : Data() }

    public func decode(_ tokens: [Int]) -> String {
        var d = Data()
        for t in tokens where t < specials.eot { d.append(tokenBytes(t)) }
        return String(decoding: d, as: UTF8.self)   // invalid sequences -> U+FFFD, like tiktoken errors="replace"
    }

    public func encode(_ text: String) -> [Int] {
        let ns = text as NSString
        var out: [Int] = []
        for m in regex.matches(in: text, range: NSRange(location: 0, length: ns.length)) {
            let piece = ns.substring(with: m.range)
            lock.lock(); let c = cache[piece]; lock.unlock()
            if let c { out += c; continue }
            let ids = bpe(Data(piece.utf8))
            lock.lock(); if cache.count > 50_000 { cache.removeAll() }; cache[piece] = ids; lock.unlock()
            out += ids
        }
        return out
    }

    /// tiktoken's byte_pair_merge: repeatedly merge the adjacent pair with the lowest rank.
    private func bpe(_ piece: Data) -> [Int] {
        if let r = ranks[piece] { return [r] }
        let bytes = [UInt8](piece)
        var parts = Array(0...bytes.count)            // boundaries
        func rank(_ i: Int) -> Int {                 // rank of merging parts[i]..<parts[i+2]
            guard i + 2 < parts.count else { return Int.max }
            return ranks[Data(bytes[parts[i]..<parts[i + 2]])] ?? Int.max
        }
        var rs = (0..<parts.count).map { rank($0) }
        while true {
            var best = Int.max, bi = -1
            for i in 0..<(parts.count - 1) where rs[i] < best { best = rs[i]; bi = i }
            if bi < 0 { break }
            parts.remove(at: bi + 1); rs.remove(at: bi + 1)
            rs[bi] = rank(bi)
            if bi > 0 { rs[bi - 1] = rank(bi - 1) }
        }
        return (0..<(parts.count - 1)).map { ranks[Data(bytes[parts[$0]..<parts[$0 + 1]])]! }
    }
}
