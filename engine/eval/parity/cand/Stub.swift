// Stand-ins so Sources/VoxASR/PostProcess.swift compiles alone (term_candidates parity harness only).
import Foundation
public struct WhisperSegment { public var tokens: [Int] = []; public var noSpeechProb = 0.0; public var avgLogprob = 0.0; public var compressionRatio = 0.0 }
public struct WhisperTokenizer { public var eot = 0; public func decode(_ t: [Int]) -> String { "" }; public func tokenBytes(_ t: Int) -> Data { Data() } }
