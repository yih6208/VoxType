// <check> guard parity harness: reads the cases written by guard_parity.py, prints the Swift LLMGuard output as JSON.
import Foundation

struct GCase: Decodable {
    let transcript, reply, result, task: String
    let rules: [[String: String]]
    let k: Int
    let expected_only, false_starts: Bool
}

let cases = try! JSONDecoder().decode([GCase].self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
var out: [[String: Any]] = []
for c in cases {
    let rules = c.rules.map { Replacement(from: $0["from"] ?? "", to: $0["to"] ?? "") }
    let r = LLMGuard.apply(transcript: c.transcript, reply: c.reply, result: c.result, rules: rules, task: c.task,
                           k: c.k, expectedOnly: c.expected_only, falseStarts: c.false_starts)
    let fixes = LLMGuard.listedFixes(c.reply, transcript: c.transcript, result: c.result, rules: rules)
    let norms = [c.transcript, c.result].map { LLMGuard.numMerge(LLMGuard.tokens($0).toks).map(\.norm) }
    out.append(["text": r.text, "distance": r.fired?.distance ?? -1, "fixes": fixes.map { "\($0.0) => \($0.1)" }, "norms": norms])
}
FileHandle.standardOutput.write(try! JSONSerialization.data(withJSONObject: out))
