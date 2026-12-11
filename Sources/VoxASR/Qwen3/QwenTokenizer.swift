// Qwen2 byte-level BPE tokenizer (vocab.json + merges.txt + tokenizer_config.json's added tokens), the same algorithm
// as mlx_qwen3_asr's _NativeQwenBPETokenizer / transformers' Qwen2Tokenizer: added tokens are matched first
// (longest first), the rest is split with Qwen2's pre-tokenizer regex, mapped to GPT-2's byte-to-unicode alphabet and
// merged by merge rank. Decoding maps token strings back to bytes (invalid UTF-8 -> U+FFFD, errors="replace").
import Foundation

public final class QwenTokenizer: @unchecked Sendable {
    public static let endOfText = 151643, imStart = 151644, imEnd = 151645
    public static let audioStart = 151669, audioEnd = 151670, audioPad = 151676, asrText = 151704

    private var encoder: [String: Int] = [:]
    private var bytesOf: [Int: Data] = [:]            // ordinary token id -> bytes
    private var added: [String: Int] = [:]
    private var addedOf: [Int: String] = [:]
    private var addedSorted: [String] = []            // longest first
    private var ranks: [String: Int] = [:]            // "a b" -> merge rank
    private let byteEncoder: [Unicode.Scalar]          // byte -> unicode char
    private let regex: NSRegularExpression
    private var cache: [String: [Int]] = [:]
    private let lock = NSLock()

    /// GPT-2's bytes_to_unicode.
    static func bytesToUnicode() -> [Unicode.Scalar] {
        var bs = Array(33...126) + Array(161...172) + Array(174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) { bs.append(b); cs.append(256 + n); n += 1 }
        var out = [Unicode.Scalar](repeating: " ", count: 256)
        for (b, c) in zip(bs, cs) { out[b] = Unicode.Scalar(UInt32(c))! }
        return out
    }

    public init(modelDir: URL) throws {
        byteEncoder = Self.bytesToUnicode()
        var byteDecoder: [Unicode.Scalar: UInt8] = [:]
        for (b, c) in byteEncoder.enumerated() { byteDecoder[c] = UInt8(b) }
        encoder = try JSONDecoder().decode([String: Int].self, from: Data(contentsOf: modelDir.appendingPathComponent("vocab.json")))
        bytesOf.reserveCapacity(encoder.count)
        for (tok, id) in encoder {
            var d = Data(capacity: tok.unicodeScalars.count)
            var ok = true
            for ch in tok.unicodeScalars { if let b = byteDecoder[ch] { d.append(b) } else { ok = false; break } }
            bytesOf[id] = ok ? d : Data(tok.utf8)
        }
        let merges = try String(contentsOf: modelDir.appendingPathComponent("merges.txt"), encoding: .utf8)
        var i = 0
        for line in merges.split(separator: "\n", omittingEmptySubsequences: false) {
            defer { i += 1 }
            let l = line.trimmingCharacters(in: .whitespaces)
            if l.isEmpty || l.hasPrefix("#") { continue }
            let p = l.split(separator: " ")
            guard p.count == 2 else { continue }
            ranks["\(p[0]) \(p[1])"] = i        // python: enumerate(lines) index, header line included
        }
        if let d = try? Data(contentsOf: modelDir.appendingPathComponent("tokenizer_config.json")),
           let o = try JSONSerialization.jsonObject(with: d) as? [String: Any],
           let a = o["added_tokens_decoder"] as? [String: Any] {
            for (k, v) in a {
                guard let id = Int(k), let m = v as? [String: Any], let c = m["content"] as? String, !c.isEmpty else { continue }
                added[c] = id; addedOf[id] = c
            }
        }
        addedSorted = added.keys.sorted { $0.count > $1.count }
        regex = try NSRegularExpression(pattern:
            #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)
    }

    public func isSpecial(_ id: Int) -> Bool { addedOf[id] != nil }

    /// Bytes of an ordinary token, nil for added / special tokens.
    public func tokenBytes(_ id: Int) -> Data? { addedOf[id] == nil ? bytesOf[id] : nil }

    public func decode(_ ids: [Int]) -> String {
        var out = "", buf = Data()
        for id in ids {
            if let a = addedOf[id] {
                out += String(decoding: buf, as: UTF8.self); buf = Data()
                out += a
            } else if let b = bytesOf[id] { buf.append(b) }
        }
        return out + String(decoding: buf, as: UTF8.self)
    }

    public func encode(_ text: String) -> [Int] {
        var out: [Int] = []
        var rest = Substring(text)
        while !rest.isEmpty {
            // earliest added token (longest at the same position), like re.finditer over an alternation sorted by length
            var best: (Range<Substring.Index>, String)? = nil
            for a in addedSorted {
                if let r = rest.range(of: a), best == nil || r.lowerBound < best!.0.lowerBound { best = (r, a) }
            }
            guard let (r, a) = best else { out += encodeOrdinary(String(rest)); break }
            if r.lowerBound > rest.startIndex { out += encodeOrdinary(String(rest[rest.startIndex ..< r.lowerBound])) }
            out.append(added[a]!)
            rest = rest[r.upperBound...]
        }
        return out
    }

    private func encodeOrdinary(_ text: String) -> [Int] {
        let ns = text as NSString
        var out: [Int] = []
        for m in regex.matches(in: text, range: NSRange(location: 0, length: ns.length)) {
            let piece = ns.substring(with: m.range)
            lock.lock(); let c = cache[piece]; lock.unlock()
            if let c { out += c; continue }
            var mapped = String.UnicodeScalarView()
            mapped.append(contentsOf: piece.utf8.map { byteEncoder[Int($0)] })
            let ids = bpe(String(mapped)).map { encoder[$0] ?? Self.endOfText }
            lock.lock(); if cache.count > 50_000 { cache.removeAll() }; cache[piece] = ids; lock.unlock()
            out += ids
        }
        return out
    }

    /// Repeatedly merge the adjacent pair with the lowest merge rank (all its occurrences, left to right).
    private func bpe(_ token: String) -> [String] {
        var word = token.unicodeScalars.map { String($0) }
        guard word.count > 1 else { return word }
        while word.count > 1 {
            var best = Int.max, pair: (String, String)? = nil
            for i in 0 ..< word.count - 1 {
                if let r = ranks["\(word[i]) \(word[i + 1])"], r < best { best = r; pair = (word[i], word[i + 1]) }
            }
            guard let (a, b) = pair else { break }
            var nw: [String] = []
            nw.reserveCapacity(word.count)
            var i = 0
            while i < word.count {
                if i < word.count - 1 && word[i] == a && word[i + 1] == b { nw.append(a + b); i += 2 }
                else { nw.append(word[i]); i += 1 }
            }
            word = nw
        }
        return word
    }
}
