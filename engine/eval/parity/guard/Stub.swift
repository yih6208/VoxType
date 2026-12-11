// Stand-ins so Prompt.swift compiles without the rest of the app (parity harness only).
struct UncertainSpan: Codable, Hashable { let text: String; let p: Double; let candidates: [String]? }
