// term_candidates parity harness: reads {"terms": [...], "spans": [...]}, prints [[candidates]] as JSON.
import Foundation
struct Input: Decodable { let terms: [String]; let spans: [String] }
let inp = try! JSONDecoder().decode(Input.self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
let out = inp.spans.map { PostProcess.termCandidates($0, terms: inp.terms) }
FileHandle.standardOutput.write(try! JSONSerialization.data(withJSONObject: out))
