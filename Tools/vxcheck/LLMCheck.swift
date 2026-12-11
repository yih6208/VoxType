// vxcheck llm: one cleanup-style request through the VoxLLM adapter of any provider (real tests with your own key,
// or against Tools/llm-mock/mock_server.py). Keys come only from environment variables, never from the Keychain
// or the command line:
//   VOXTYPE_OPENAI_API_KEY=… vxcheck llm --provider openai --model gpt-6-luna
//   vxcheck llm --provider custom --base-url https://llm-gateway.example.com/v1 --format anthropic --auth bearer \
//       --model claude-haiku-5-5 --key-env MY_GATEWAY_KEY --repeat 2
//   vxcheck llm --provider bedrock --model us.anthropic.claude-haiku-5-5 [--profile default --region us-west-2]
// Options: --format responses|chat|anthropic|gemini  --auth bearer|xApiKey|googApiKey|none  --text "…"
//          --system-file F (static system part)  --warm (pre-write the cache first)  --repeat N  --timeout S
//          --quirks-file F (persist learned quirks; default in memory)
import Foundation
import VoxLLM

let sampleStatic: String = {
    let rules = (1...70).map { "- Term \($0): keep the speaker's wording unless the context clearly needs term \($0)." }
    return """
    You clean up dictated text. Remove fillers (呃, 嗯, 那個, um, uh), fix punctuation and obvious recognition \
    errors, keep every other word. Reply with one line <check>heard -> intended, …</check> (or <check>none</check>) \
    and then <result>the cleaned text</result>, nothing else.
    Vocabulary and rules (stable part of the prompt, cached by providers that support it):
    """ + "\n" + rules.joined(separator: "\n") + "\n"
}()

func runLLMCheck() async throws {
    let providerID = arg("--provider") ?? "openai"
    let preset = ProviderPreset.find(providerID)
    guard preset.id == providerID else { eprint("unknown provider \(providerID): " + ProviderPreset.all.map(\.id).joined(separator: ", ")); exit(2) }
    let modelID = arg("--model") ?? preset.models.first?.id ?? ""
    let staticPart = try arg("--system-file").map { try String(contentsOfFile: $0, encoding: .utf8) } ?? sampleStatic
    let text = arg("--text") ?? "呃 那個 今天下午三點要開會 討論軟體更新"
    let user = "<transcript>\n\(text)\n</transcript>"
    let quirks = LLMQuirks(file: arg("--quirks-file").map { URL(fileURLWithPath: $0) })
    LLMEnv.log = { eprint("  log: " + $0) }
    let repeats = Int(arg("--repeat") ?? "1") ?? 1

    let client: CloudLLM
    var cap: Capability
    var local = false
    if preset.format == .bedrock {
        client = BedrockLLM(profile: arg("--profile") ?? "default", region: arg("--region") ?? "us-west-2", model: modelID)
        cap = Capabilities.defaults(format: .bedrock, dialect: .generic, model: modelID)
    } else {
        let envName = arg("--key-env") ?? KeyStore.envName(preset.id)
        let key = ProcessInfo.processInfo.environment[envName].flatMap { $0.isEmpty ? nil : $0 }
        var setup = ProviderSetup(preset: preset, format: arg("--format").flatMap(WireFormat.init(rawValue:)),
                                  baseURL: arg("--base-url"), auth: arg("--auth").flatMap(AuthStyle.init(rawValue:)),
                                  model: modelID, key: key)
        if let t = arg("--timeout").flatMap(Double.init) { setup.timeoutOverride = t }
        eprint("provider \(preset.id) format \(setup.format.rawValue) dialect \(setup.dialect.rawValue) base \(setup.baseURL) "
               + "auth \(setup.auth.rawValue) model \(setup.model) key \(key == nil ? "none" : "from $\(envName)")")
        client = try setup.makeClient()
        cap = quirks.effective(setup.capability, key: setup.quirkKey)
        local = preset.local
    }
    eprint("capability: \(cap.reasoningLabel); temperature \(cap.temperature ? "0" : "not sent"); \(cap.maxTokensField); "
           + "cache \(cap.cache.rawValue)\(cap.prewarm ? " + prewarm" : "")")
    if CommandLine.arguments.contains("--warm") {
        let t = now()
        let u = try await client.warm(staticPrompt: staticPart, quirks: quirks)
        eprint(String(format: "warm %.0f ms", now() - t) + (u.map { " " + $0.logLine } ?? ""))
    }
    var runs: [LLMTestRun] = []
    for i in 0..<max(1, repeats) {
        let t = now()
        do {
            let r = try await client.complete(system: (staticPart, "\nUncertain words: none (request \(i + 1))"), user: user,
                                              maxTokens: 400, quirks: quirks)
            let ms = Int(now() - t)
            runs.append(LLMTestRun(ms: ms, usage: r.usage, text: r.text, finish: r.finish))
            print(json(["request": i + 1, "ms": ms, "finish": r.finish ?? "", "usage": r.usage?.logLine ?? "", "text": r.text]))
        } catch {
            print(json(["request": i + 1, "ms": Int(now() - t), "error": error.localizedDescription]))
            exit(1)
        }
    }
    if preset.format != .bedrock { cap = quirks.effective(cap, key: client.quirkKey) }
    for w in LLMTestCheck.warnings(cap: cap, first: runs[0], second: runs.dropFirst().first, staticChars: staticPart.count, local: local) {
        eprint("warning: " + w)
    }
}
