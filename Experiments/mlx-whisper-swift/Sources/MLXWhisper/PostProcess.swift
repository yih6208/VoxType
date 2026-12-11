// server.py's post-processing in Swift: segment filters + joining + hallucination filter, uncertain_spans,
// term_candidates (difflib.SequenceMatcher.ratio), locate_ignoring_spaces. Works on unicode scalars like Python str.
import Foundation

public enum PostProcess {
    public static let hallucinations = [
        "字幕", "訂閱", "订阅", "點贊", "点赞", "打賞", "打赏", "明鏡", "明镜",
        "請不吝", "请不吝", "感謝觀看", "感谢观看", "謝謝觀看", "谢谢观看",
        "Amara.org", "優優獨播", "优优独播",
    ]

    static func isASCIIAlnum(_ c: Unicode.Scalar) -> Bool { c.isASCII && (c.properties.isAlphabetic || ("0"..."9").contains(c)) }

    /// Segments -> text (server.Worker.transcribe before OpenCC).
    public static func joinText(_ segs: [WhisperSegment], tokenizer: WhisperTokenizer) -> String {
        var text = ""
        for s in segs {
            if s.noSpeechProb > 0.6 && s.avgLogprob < -1.0 { continue }
            if s.compressionRatio > 2.6 { continue }
            let p = tokenizer.decode(s.tokens).trimmingCharacters(in: .whitespacesAndNewlines)
            if let l = text.unicodeScalars.last, let f = p.unicodeScalars.first, isASCIIAlnum(l), f.isASCII { text += " " }
            text += p
        }
        text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return hallucinations.contains(where: { text.contains($0) }) ? "" : text
    }

    public struct Span: Equatable { public var text: String; public var p: Double; public var candidates: [String] }

    public static func uncertainSpans(_ steps: [(Int, Float)], text: String, tokenizer: WhisperTokenizer,
                                      threshold: Double = 0.5, limit: Int = 6) -> [Span] {
        guard !steps.isEmpty else { return [] }
        var stream: [(Unicode.Scalar, Double)] = []
        var buf = Data(), probs: [Double] = []
        for (t, lp) in steps {
            if t >= tokenizer.eot { buf = Data(); probs = []; continue }
            buf.append(tokenizer.tokenBytes(t))
            probs.append(exp(Double(lp)))
            guard let piece = String(data: buf, encoding: .utf8) else { continue }   // incomplete UTF-8: wait for more
            let p = probs.min()!
            stream += piece.unicodeScalars.map { ($0, p) }
            buf = Data(); probs = []
        }
        func isLatin(_ c: Unicode.Scalar) -> Bool { c.isASCII && (isASCIIAlnum(c) || "-_'.".unicodeScalars.contains(c)) }
        func isPunct(_ c: Unicode.Scalar) -> Bool {
            switch c.properties.generalCategory {
            case .connectorPunctuation, .dashPunctuation, .openPunctuation, .closePunctuation, .initialPunctuation,
                 .finalPunctuation, .otherPunctuation: return true
            default: return false
            }
        }
        var units: [(Int, Int, Double)] = []
        var i = 0
        while i < stream.count {
            let ch = stream[i].0
            if isLatin(ch) {
                var j = i
                while j < stream.count && isLatin(stream[j].0) { j += 1 }
                units.append((i, j, stream[i ..< j].map(\.1).min()!)); i = j
            } else if ch.properties.isWhitespace || isPunct(ch) {
                i += 1
            } else {
                units.append((i, i + 1, stream[i].1)); i += 1
            }
        }
        func str(_ a: Int, _ b: Int) -> String { var s = String.UnicodeScalarView(); s.append(contentsOf: stream[a ..< b].map(\.0)); return String(s) }
        var spans: [(Int, Int, Double)] = []
        var cur: (Int, Int, Double)? = nil
        for (st, en, p) in units {
            if p < threshold {
                if let c = cur, str(c.1, st).trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    cur = (c.0, en, min(c.2, p))
                } else {
                    if let c = cur { spans.append(c) }
                    cur = (st, en, p)
                }
            } else if let c = cur { spans.append(c); cur = nil }
        }
        if let c = cur { spans.append(c) }
        var out: [Span] = []
        for (st, en, p) in spans {
            let t = locateIgnoringSpaces(text, str(st, en))
            if !t.isEmpty { out.append(Span(text: t, p: (p * 100).rounded() / 100, candidates: [])) }
        }
        // Python: round(p, 2) then stable sort by p
        out = out.enumerated().sorted { ($0.element.p, $0.offset) < ($1.element.p, $1.offset) }.map(\.element)
        return Array(out.prefix(limit))
    }

    public static func locateIgnoringSpaces(_ text: String, _ needle: String) -> String {
        let n = Array(needle.unicodeScalars.filter { $0 != " " }.map { String($0).lowercased() }.joined().unicodeScalars)
        guard !n.isEmpty else { return "" }
        let ts = Array(text.unicodeScalars)
        let idx = ts.indices.filter { ts[$0] != " " }
        let flat = Array(idx.map { String(ts[$0]).lowercased() }.joined().unicodeScalars)
        guard flat.count == idx.count, flat.count >= n.count else { return "" }   // (lowercasing kept the length)
        for k in 0 ... (flat.count - n.count) where Array(flat[k ..< k + n.count]) == n {
            var s = String.UnicodeScalarView(); s.append(contentsOf: ts[idx[k] ... idx[k + n.count - 1]]); return String(s)
        }
        return ""
    }

    // MARK: term_candidates

    public static func termCandidates(_ span: String, terms: [String], limit: Int = 3) -> [String] {
        func key(_ x: String) -> [Unicode.Scalar] { Array(x.lowercased().unicodeScalars.filter { isASCIIAlnum($0) }) }
        let k = key(span)
        if k.count < 3 { return [] }
        var scored: [(Double, Int, String)] = []
        for (n, t) in terms.enumerated() {
            let kt = key(t)
            if kt.count < 2 || kt == k { continue }
            var r = ratio(k, kt)
            let contains = (kt.count <= k.count && contains(k, kt)) || (k.count <= kt.count && contains(kt, k))
            let mn = min(k.count, kt.count), mx = max(k.count, kt.count)
            if contains && mn >= 3 && Double(mn) / Double(mx) >= 0.6 { r = max(r, 0.8) }
            if kt.count <= 2 || abs(kt.count - k.count) > max(2, k.count / 2) { r -= 0.2 }
            if r >= 0.65 { scored.append((r, n, t)) }
        }
        scored.sort { ($0.0, -$0.1) > ($1.0, -$1.1) }   // python: stable sort by -r
        var out: [String] = []
        for (_, _, t) in scored where !out.contains(t) { out.append(t) }
        return Array(out.prefix(limit))
    }

    static func contains(_ a: [Unicode.Scalar], _ b: [Unicode.Scalar]) -> Bool {
        if b.isEmpty { return true }
        if b.count > a.count { return false }
        for i in 0 ... (a.count - b.count) where Array(a[i ..< i + b.count]) == b { return true }
        return false
    }

    /// difflib.SequenceMatcher(None, a, b).ratio() (no autojunk: inputs are far below 200 items).
    static func ratio(_ a: [Unicode.Scalar], _ b: [Unicode.Scalar]) -> Double {
        var b2j: [Unicode.Scalar: [Int]] = [:]
        for (j, c) in b.enumerated() { b2j[c, default: []].append(j) }
        func longest(_ alo: Int, _ ahi: Int, _ blo: Int, _ bhi: Int) -> (Int, Int, Int) {
            var besti = alo, bestj = blo, bestsize = 0
            var j2len: [Int: Int] = [:]
            for i in alo ..< ahi {
                var newj2len: [Int: Int] = [:]
                for j in b2j[a[i]] ?? [] {
                    if j < blo { continue }
                    if j >= bhi { break }
                    let k = (j2len[j - 1] ?? 0) + 1
                    newj2len[j] = k
                    if k > bestsize { besti = i - k + 1; bestj = j - k + 1; bestsize = k }
                }
                j2len = newj2len
            }
            return (besti, bestj, bestsize)
        }
        var matches = 0
        var queue = [(0, a.count, 0, b.count)]
        while let (alo, ahi, blo, bhi) = queue.popLast() {
            let (i, j, k) = longest(alo, ahi, blo, bhi)
            if k > 0 {
                matches += k
                if alo < i && blo < j { queue.append((alo, i, blo, j)) }
                if i + k < ahi && j + k < bhi { queue.append((i + k, ahi, j + k, bhi)) }
            }
        }
        let t = a.count + b.count
        return t > 0 ? 2.0 * Double(matches) / Double(t) : 1.0
    }
}
