// Parity harness: reads cases.json (written by parity.py), prints the Swift prompts as JSON.
import Foundation

struct Case: Decodable {
    let task, style, target, script, language, user_notes: String
    let terms: [String]
    let replacements: [[String: String]]
    let uncertain: [UncertainSpan]
    let history_fixes: [String]
    let context: [String]
    let digits: Bool
}

let data = try! Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
let cases = try! JSONDecoder().decode([Case].self, from: data)
var out: [[String: String]] = []
for c in cases {
    var r = LLMRequest(task: c.task, style: c.style, target: c.target, text: "", terms: c.terms,
                       replacements: c.replacements.map { Replacement(from: $0["from"] ?? "", to: $0["to"] ?? "") },
                       script: c.script)
    r.uncertain = c.uncertain
    r.historyFixes = c.history_fixes
    r.language = c.language
    r.userNotes = c.user_notes
    r.context = c.context
    r.digits = c.digits
    let parts = LLMPrompt.systemParts(r)
    out.append(["system": LLMPrompt.system(r), "static": parts.static, "dynamic": parts.dynamic])
}
FileHandle.standardOutput.write(try! JSONSerialization.data(withJSONObject: out, options: [.sortedKeys]))
