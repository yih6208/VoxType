import CryptoKit
import Foundation

// MARK: - AWS credentials from ~/.aws (credential_process / static keys)

public struct AWSCredentials: Sendable {
    let accessKey: String
    let secretKey: String
    let sessionToken: String?
    let expiration: Date?

    func expiresSoon(within seconds: TimeInterval) -> Bool {
        guard let e = expiration else { return false }
        return e.timeIntervalSinceNow < seconds
    }
}

public enum AWSError: LocalizedError {
    case profileNotFound(String), noCredentials(String), processFailed(String), badResponse(String)
    public var errorDescription: String? {
        switch self {
        case .profileNotFound(let p): return "AWS profile '\(p)' not found in ~/.aws/config"
        case .noCredentials(let p): return "AWS profile '\(p)' has no credential_process or access keys"
        case .processFailed(let m): return "credential_process failed: \(m) (check the profile's credential_process / refresh your login)"
        case .badResponse(let m): return m
        }
    }
}

/// Reads ~/.aws/config and ~/.aws/credentials, runs `credential_process` when needed and caches the result.
public actor AWSCredentialStore {
    public static let shared = AWSCredentialStore()
    private var cache: [String: AWSCredentials] = [:]

    public func credentials(profile: String, forceRefresh: Bool = false) async throws -> AWSCredentials {
        if !forceRefresh, let c = cache[profile], !c.expiresSoon(within: 300) { return c }
        let c = try await resolve(profile)
        cache[profile] = c
        return c
    }

    /// Refresh in the background when the cached credentials expire within 10 minutes.
    public func refreshIfNeeded(profile: String) async -> TimeInterval? {
        guard let c = cache[profile], c.expiresSoon(within: 600) else { return nil }
        let t = Date()
        _ = try? await credentials(profile: profile, forceRefresh: true)
        return Date().timeIntervalSince(t)
    }

    private func resolve(_ profile: String) async throws -> AWSCredentials {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let config = Self.ini(home.appendingPathComponent(".aws/config"))
        let creds = Self.ini(home.appendingPathComponent(".aws/credentials"))
        let section = config[profile == "default" ? "default" : "profile \(profile)"] ?? config[profile]
        let credSection = creds[profile]
        guard section != nil || credSection != nil else { throw AWSError.profileNotFound(profile) }

        if let k = credSection?["aws_access_key_id"] ?? section?["aws_access_key_id"],
           let s = credSection?["aws_secret_access_key"] ?? section?["aws_secret_access_key"] {
            return AWSCredentials(accessKey: k, secretKey: s,
                                  sessionToken: credSection?["aws_session_token"] ?? section?["aws_session_token"],
                                  expiration: nil)
        }
        guard let cmd = section?["credential_process"] else { throw AWSError.noCredentials(profile) }
        return try await Self.runCredentialProcess(cmd)
    }

    private static func runCredentialProcess(_ cmd: String) async throws -> AWSCredentials {
        try await withCheckedThrowingContinuation { cont in
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/bin/sh")
            p.arguments = ["-c", cmd]
            var env = ProcessInfo.processInfo.environment
            let home = FileManager.default.homeDirectoryForCurrentUser.path
            env["PATH"] = ["\(home)/.toolbox/bin", "/opt/homebrew/bin", "/usr/local/bin", env["PATH"] ?? "/usr/bin:/bin"]
                .joined(separator: ":")
            p.environment = env
            let out = Pipe(), err = Pipe()
            p.standardOutput = out
            p.standardError = err
            p.terminationHandler = { proc in
                let data = out.fileHandleForReading.readDataToEndOfFile()
                let errText = String(data: err.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
                guard proc.terminationStatus == 0,
                      let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                      let k = obj["AccessKeyId"] as? String, let s = obj["SecretAccessKey"] as? String else {
                    cont.resume(throwing: AWSError.processFailed(errText.trimmingCharacters(in: .whitespacesAndNewlines)
                        .split(separator: "\n").last.map(String.init) ?? "exit \(proc.terminationStatus)"))
                    return
                }
                let exp = (obj["Expiration"] as? String).flatMap { ISO8601DateFormatter().date(from: $0) }
                cont.resume(returning: AWSCredentials(accessKey: k, secretKey: s,
                                                      sessionToken: obj["SessionToken"] as? String, expiration: exp))
            }
            do { try p.run() } catch { cont.resume(throwing: AWSError.processFailed(error.localizedDescription)); return }
            // A credential_process can wait forever (e.g. an expired interactive login): give up after 20 s.
            DispatchQueue.global().asyncAfter(deadline: .now() + 20) { if p.isRunning { p.terminate() } }
        }
    }

    /// Minimal INI parser: [section] / key = value.
    public static func ini(_ url: URL) -> [String: [String: String]] {
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return [:] }
        var out: [String: [String: String]] = [:], current: String?
        for raw in text.components(separatedBy: .newlines) {
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.isEmpty || line.hasPrefix("#") || line.hasPrefix(";") { continue }
            if line.hasPrefix("["), line.hasSuffix("]") {
                let name = String(line.dropFirst().dropLast()).trimmingCharacters(in: .whitespaces)
                current = name
                if out[name] == nil { out[name] = [:] }
            } else if let c = current, let eq = line.firstIndex(of: "=") {
                let k = line[..<eq].trimmingCharacters(in: .whitespaces)
                let v = line[line.index(after: eq)...].trimmingCharacters(in: .whitespaces)
                out[c]?[k] = v
            }
        }
        return out
    }
}

// MARK: - SigV4

enum SigV4 {
    /// RFC 3986 unreserved characters stay; everything else is percent-encoded.
    static func encode(_ s: String) -> String {
        let allowed = CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
        return s.addingPercentEncoding(withAllowedCharacters: allowed) ?? s
    }

    static func hex(_ d: some Sequence<UInt8>) -> String { d.map { String(format: "%02x", $0) }.joined() }
    static func sha256(_ d: Data) -> String { hex(SHA256.hash(data: d)) }
    static func hmac(_ key: Data, _ msg: String) -> Data {
        Data(HMAC<SHA256>.authenticationCode(for: Data(msg.utf8), using: SymmetricKey(data: key)))
    }

    /// Signs a POST with a JSON body. `pathSegments` are raw (unencoded) path segments.
    static func signedRequest(host: String, pathSegments: [String], body: Data, region: String, service: String,
                              creds: AWSCredentials, date: Date = Date()) -> URLRequest {
        let path = "/" + pathSegments.map(encode).joined(separator: "/")
        // Non-S3 services: each segment is encoded twice in the canonical URI.
        let canonicalURI = "/" + pathSegments.map { encode(encode($0)) }.joined(separator: "/")
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = TimeZone(identifier: "UTC")
        f.dateFormat = "yyyyMMdd'T'HHmmss'Z'"
        let amzDate = f.string(from: date)
        let day = String(amzDate.prefix(8))

        var headers: [(String, String)] = [("content-type", "application/json"), ("host", host), ("x-amz-date", amzDate)]
        if let t = creds.sessionToken { headers.append(("x-amz-security-token", t)) }
        headers.sort { $0.0 < $1.0 }
        let canonicalHeaders = headers.map { "\($0.0):\($0.1)\n" }.joined()
        let signedHeaders = headers.map(\.0).joined(separator: ";")
        let canonical = ["POST", canonicalURI, "", canonicalHeaders, signedHeaders, sha256(body)].joined(separator: "\n")

        let scope = "\(day)/\(region)/\(service)/aws4_request"
        let toSign = ["AWS4-HMAC-SHA256", amzDate, scope, sha256(Data(canonical.utf8))].joined(separator: "\n")
        var key = hmac(Data("AWS4\(creds.secretKey)".utf8), day)
        key = hmac(key, region); key = hmac(key, service); key = hmac(key, "aws4_request")
        let signature = hex(hmac(key, toSign))

        var req = URLRequest(url: URL(string: "https://\(host)\(path)")!)
        req.httpMethod = "POST"
        req.httpBody = body
        for (k, v) in headers where k != "host" { req.setValue(v, forHTTPHeaderField: k) }
        req.setValue("AWS4-HMAC-SHA256 Credential=\(creds.accessKey)/\(scope), SignedHeaders=\(signedHeaders), Signature=\(signature)",
                     forHTTPHeaderField: "Authorization")
        return req
    }
}
