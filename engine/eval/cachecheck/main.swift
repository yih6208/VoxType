// Calls BedrockLLM.complete twice per model with a >512-token static system part and prints the log
// (token usage incl. cacheRead / cacheWrite, learned quirks). Run through scripts/bedrock_cache_check.sh.
import Foundation

LLMEnv.log = { print("  log: \($0)") }      // quirks go to $VOXTYPE_LLM_DATA_DIR (a temp dir, see the script)
let args = CommandLine.arguments
let profile = args[1], region = args[2], models = Array(args[3...])
let rules = (1...60).map { "- Rule \($0): keep the speaker's wording unless rule \($0) clearly applies." }
let staticPart = "You are a test assistant for a prompt-cache check (\(UUID().uuidString)).\n" + rules.joined(separator: "\n")
let quirks = LLMQuirks(file: LLMEnv.dataDir.appendingPathComponent("llm_quirks.json"))
for model in models {
    print("== \(model) (cachePoint: \(quirks.sendCachePoint(model)))")
    let llm = BedrockLLM(profile: profile, region: region, model: model)
    for i in 1...2 {
        let t = Date()
        do {
            let out = try await llm.complete(system: (staticPart, "\n\nReply with the word OK only."),
                                             user: "test \(i)", maxTokens: 10, quirks: quirks)
            print("  call \(i): \(Int(Date().timeIntervalSince(t) * 1000)) ms -> \(out.text.prefix(20))")
        } catch {
            print("  call \(i) FAILED: \(error.localizedDescription)")
        }
    }
    print("  cachePoint now: \(quirks.sendCachePoint(model))")
}
