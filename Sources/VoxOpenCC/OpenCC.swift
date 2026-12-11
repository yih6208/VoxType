// Simplified <-> Traditional Chinese conversion: a small Swift port of OpenCC 1.4.2 (Apache-2.0) for the two
// configurations VoxType uses, with the dictionaries of the Python `opencc` 1.4.2 package exported to text
// (Dictionaries/*.txt, `opencc_dict -f ocd2 -t text`).
//
//   s2twp: normalization (CJK_Compatibility_Ideographs) -> mmseg segmentation (STPhrases ∪ STPhrases_Generated…)
//          -> per segment: [STPhrases ∪ STPhrases_Generated…] | STCharacters
//          -> per segment: TWPhrases | TWVariantsPhrases | TWVariants
//   t2s:   normalization -> whole text: TSPhrases | TSCharactersExt | TSCharacters
// ("∪" = union group: longest match over all dictionaries; "|" = short-circuit group: the first dictionary that has
// any prefix match decides.) Each step is OpenCC's forward maximum match: at every position take the longest key
// that is a prefix of the remaining text, output its first value; unmatched characters are copied.
// Not ported: ideographic description sequences (U+2FF0…U+2FFF) as unmatched units (never seen in dictation).
import Foundation

public final class OpenCCDict: @unchecked Sendable {
    // Keyed by scalars, not String: String equality is canonical equivalence, which would merge e.g. the
    // CJK compatibility ideographs with their unified forms (OpenCC compares bytes).
    let map: [[Unicode.Scalar]: [Unicode.Scalar]]
    let maxLen: Int          // in unicode scalars

    init(file: String) {
        var m: [[Unicode.Scalar]: [Unicode.Scalar]] = [:]
        var maxLen = 0
        if let url = OpenCC.dictionaryURL(file), let data = try? Data(contentsOf: url) {
            // byte-wise: "key\tvalue1 value2 ...\n" (Character-based splitting could glue combining marks to "\n")
            for line in data.split(separator: 0x0A) {
                guard let tab = line.firstIndex(of: 0x09) else { continue }
                let key = Array(String(decoding: line[line.startIndex ..< tab], as: UTF8.self).unicodeScalars)
                let rest = line[(tab + 1)...]
                let firstValue = rest.split(separator: 0x20, maxSplits: 1).first ?? Data()
                let first = Array(String(decoding: firstValue, as: UTF8.self).unicodeScalars)
                guard !key.isEmpty, !first.isEmpty else { continue }
                m[key] = first
                maxLen = max(maxLen, key.count)
            }
        }
        map = m
        self.maxLen = maxLen
    }

    /// Longest key that is a prefix of s[i...]: (length in scalars, value).
    func matchPrefix(_ s: [Unicode.Scalar], _ i: Int) -> (Int, [Unicode.Scalar])? {
        let n = min(maxLen, s.count - i)
        guard n > 0 else { return nil }
        for len in stride(from: n, through: 1, by: -1) {
            if let v = map[Array(s[i ..< i + len])] { return (len, v) }
        }
        return nil
    }
}

/// A dictionary or a group of them.
indirect enum DictNode {
    case dict(OpenCCDict)
    case union([DictNode])          // longest match over all members
    case shortCircuit([DictNode])   // first member with any match

    func matchPrefix(_ s: [Unicode.Scalar], _ i: Int) -> (Int, [Unicode.Scalar])? {
        switch self {
        case .dict(let d): return d.matchPrefix(s, i)
        case .union(let ds):
            var best: (Int, [Unicode.Scalar])? = nil
            for d in ds { if let m = d.matchPrefix(s, i), m.0 > (best?.0 ?? 0) { best = m } }
            return best
        case .shortCircuit(let ds):
            for d in ds { if let m = d.matchPrefix(s, i) { return m } }
            return nil
        }
    }

    /// Conversion::Convert on one segment.
    func convert(_ s: [Unicode.Scalar]) -> [Unicode.Scalar] {
        var out: [Unicode.Scalar] = []
        out.reserveCapacity(s.count)
        var i = 0
        while i < s.count {
            if let (len, v) = matchPrefix(s, i) {
                out.append(contentsOf: v); i += len
            } else {
                out.append(s[i]); i += 1
            }
        }
        return out
    }

    /// MaxMatchSegmentation: dictionary words become their own segments, runs of other characters are merged.
    func segment(_ s: [Unicode.Scalar]) -> [[Unicode.Scalar]] {
        var segs: [[Unicode.Scalar]] = []
        var run: [Unicode.Scalar] = []
        var i = 0
        while i < s.count {
            if let (len, _) = matchPrefix(s, i) {
                if !run.isEmpty { segs.append(run); run = [] }
                segs.append(Array(s[i ..< i + len])); i += len
            } else {
                run.append(s[i]); i += 1
            }
        }
        if !run.isEmpty { segs.append(run) }
        return segs
    }
}

public enum OpenCC {
    public enum Config: Sendable { case s2twp, t2s }

    /// Dictionaries/<name>.txt in this module's resource bundle.
    static func dictionaryURL(_ name: String) -> URL? {
        Bundle.module.url(forResource: name, withExtension: "txt", subdirectory: "Dictionaries")
    }

    private final class Loaded: @unchecked Sendable {
        let norm: DictNode
        let s2twpSeg: DictNode
        let s2twpChain: [DictNode]
        let t2sChain: [DictNode]
        init() {
            func d(_ f: String) -> DictNode { .dict(OpenCCDict(file: f)) }
            norm = d("CJK_Compatibility_Ideographs")
            let st = DictNode.union([d("STPhrases"), d("STPhrases_GeneratedFromRegionalPhrases")])
            s2twpSeg = st
            s2twpChain = [.shortCircuit([st, d("STCharacters")]),
                          .shortCircuit([d("TWPhrases"), d("TWVariantsPhrases"), d("TWVariants")])]
            t2sChain = [.shortCircuit([d("TSPhrases"), d("TSCharactersExt"), d("TSCharacters")])]
        }
    }
    private static let loaded = Loaded()

    /// Load the dictionaries now (about 0.1 s) instead of on the first conversion.
    public static func preload() { _ = loaded }

    /// opencc.OpenCC("<config>.json").convert(text)
    public static func convert(_ text: String, _ config: Config) -> String {
        guard !text.isEmpty else { return text }
        let L = loaded
        let s = L.norm.convert(Array(text.unicodeScalars))
        var out = String.UnicodeScalarView()
        switch config {
        case .s2twp:
            for seg in L.s2twpSeg.segment(s) {
                var x = seg
                for c in L.s2twpChain { x = c.convert(x) }
                out.append(contentsOf: x)
            }
        case .t2s:
            var x = s
            for c in L.t2sChain { x = c.convert(x) }
            out.append(contentsOf: x)
        }
        return String(out)
    }

    /// OpenCC s2twp phrase conversions that are wrong in everyday Taiwan usage (engine/server.py S2TWP_FIXUPS).
    public static let s2twpFixups = [("許可權", "權限")]

    /// engine/server.py Worker._convert: script "tw" (s2twp, skipped when the text is already Traditional, plus
    /// the fixups) or "cn" (t2s); anything else returns the text unchanged.
    public static func convertScript(_ text: String, script: String) -> String {
        guard !text.isEmpty else { return text }
        switch script {
        case "tw":
            // Already Traditional: converting again corrupts valid characters (干擾 -> 幹擾).
            // (compared by scalars like Python, not by canonical equivalence)
            if !convert(text, .t2s).unicodeScalars.elementsEqual(text.unicodeScalars) { return text }
            var out = convert(text, .s2twp)
            for (a, b) in s2twpFixups { out = out.replacingOccurrences(of: a, with: b, options: .literal) }
            return out
        case "cn":
            return convert(text, .t2s)
        default:
            return text
        }
    }
}
