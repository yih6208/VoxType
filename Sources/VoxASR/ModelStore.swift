// Model files in the Hugging Face cache layout the Python engine (huggingface_hub) uses, so both share one copy:
//   <hub>/models--<org>--<name>/{refs/main, snapshots/<commit>/<file> -> ../../blobs/<etag>, blobs/<etag>}
// <hub> = $HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub.
import CryptoKit
import Foundation

public enum ModelStore {
    /// Files an mlx-whisper model needs.
    static let required = ["config.json", "weights.safetensors"]
    /// Qwen3-ASR (mlx-community layout): tokenizer + config files and the weights (model.safetensors, or the shards an
    /// index lists).
    static let qwenRequired = ["config.json", "vocab.json", "merges.txt", "tokenizer_config.json"]
    static let qwenOptional = ["generation_config.json", "preprocessor_config.json", "chat_template.json", "model.safetensors.index.json"]

    public static var hubDir: URL {
        let env = ProcessInfo.processInfo.environment
        if let h = env["HF_HUB_CACHE"], !h.isEmpty { return URL(fileURLWithPath: (h as NSString).expandingTildeInPath) }
        if let h = env["HF_HOME"], !h.isEmpty {
            return URL(fileURLWithPath: (h as NSString).expandingTildeInPath).appendingPathComponent("hub")
        }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".cache/huggingface/hub")
    }

    static func repoDir(_ repo: String) -> URL {
        hubDir.appendingPathComponent("models--" + repo.replacingOccurrences(of: "/", with: "--"))
    }

    static func complete(_ dir: URL) -> Bool {
        let has = { (f: String) in FileManager.default.fileExists(atPath: dir.appendingPathComponent(f).path) }   // follows symlinks
        if required.allSatisfy(has) { return true }
        guard qwenRequired.allSatisfy(has) else { return false }
        if let d = try? Data(contentsOf: dir.appendingPathComponent("model.safetensors.index.json")),
           let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let map = o["weight_map"] as? [String: String] {
            return Set(map.values).allSatisfy(has)
        }
        return has("model.safetensors")
    }

    /// A local directory path (with config.json) is used as is.
    static func localDir(_ model: String) -> URL? {
        guard model.hasPrefix("/") || model.hasPrefix("~") else { return nil }
        let u = URL(fileURLWithPath: (model as NSString).expandingTildeInPath)
        return complete(u) ? u : nil
    }

    /// The cached snapshot with every required file: refs/main first, else the newest complete snapshot.
    public static func cachedSnapshot(_ repo: String) -> URL? {
        if let l = localDir(repo) { return l }
        let rd = repoDir(repo)
        let fm = FileManager.default
        if let ref = try? String(contentsOf: rd.appendingPathComponent("refs/main"), encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines), !ref.isEmpty {
            let s = rd.appendingPathComponent("snapshots/" + ref)
            if complete(s) { return s }
        }
        let snaps = (try? fm.contentsOfDirectory(at: rd.appendingPathComponent("snapshots"),
                                                 includingPropertiesForKeys: [.contentModificationDateKey])) ?? []
        let ok = snaps.filter(complete)
        return ok.max { a, b in
            let da = (try? a.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            let db = (try? b.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            return da < db
        }
    }

    public static func isDownloaded(_ repo: String) -> Bool { cachedSnapshot(repo) != nil }

    /// The cached snapshot, downloading the missing files first. `progress(fraction, text)`.
    public static func resolve(_ repo: String, progress: @escaping @Sendable (Double, String) -> Void,
                               log: @escaping @Sendable (String) -> Void = { _ in }) async throws -> URL {
        if let s = cachedSnapshot(repo) { return s }
        if localDir(repo) == nil && (repo.hasPrefix("/") || repo.hasPrefix("~")) {
            throw ModelError.notFound("\(repo) has no config.json + weights.safetensors (Whisper) or the Qwen3-ASR files")
        }
        return try await download(repo, progress: progress, log: log)
    }

    struct Info: Decodable {
        let sha: String
        struct Sibling: Decodable {
            let rfilename: String; let size: Int?; let blobId: String?
            struct LFS: Decodable { let sha256: String? }
            let lfs: LFS?
        }
        let siblings: [Sibling]
    }

    static let session: URLSession = {
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 60
        c.timeoutIntervalForResource = 6 * 3600
        return URLSession(configuration: c)
    }()

    /// Download the missing files into the cache layout. A file is first written to `blobs/<etag>.incomplete`
    /// (huggingface_hub's name, so either side can resume the other's partial file); an interrupted download keeps it
    /// and the next attempt continues with an HTTP Range request. Finished files are checked against the size and
    /// sha256 (LFS) / git blob id from the Hub metadata; a file that does not match is deleted and downloaded again once.
    static func download(_ repo: String, progress: @escaping @Sendable (Double, String) -> Void,
                         log: @escaping @Sendable (String) -> Void) async throws -> URL {
        let api = URL(string: "https://huggingface.co/api/models/\(repo)?blobs=true")!
        let (data, resp) = try await session.data(from: api)
        guard (resp as? HTTPURLResponse)?.statusCode == 200 else {
            throw ModelError.notFound("\(repo) not found on huggingface.co (HTTP \((resp as? HTTPURLResponse)?.statusCode ?? 0))")
        }
        let info = try JSONDecoder().decode(Info.self, from: data)
        let files = try filesToDownload(repo, info.siblings)
        let rd = repoDir(repo), fm = FileManager.default
        let blobs = rd.appendingPathComponent("blobs"), snap = rd.appendingPathComponent("snapshots/" + info.sha)
        try fm.createDirectory(at: blobs, withIntermediateDirectories: true)
        try fm.createDirectory(at: snap, withIntermediateDirectories: true)
        let total = Double(files.reduce(0) { $0 + ($1.size ?? 0) })
        var done = 0.0
        for f in files {
            let etag = f.lfs?.sha256 ?? f.blobId ?? UUID().uuidString
            let blob = blobs.appendingPathComponent(etag)
            let link = snap.appendingPathComponent(f.rfilename)
            if fm.fileExists(atPath: blob.path), let size = f.size, fileSize(blob) != Int64(size) {
                log("\(f.rfilename): cached blob has \(fileSize(blob)) bytes, expected \(size); downloading again")
                try? fm.removeItem(at: blob)
            }
            if !fm.fileExists(atPath: blob.path) {
                let url = URL(string: "https://huggingface.co/\(repo)/resolve/\(info.sha)/\(f.rfilename)")!
                let part = blobs.appendingPathComponent(etag + ".incomplete")
                let base = done
                let report: @Sendable (Int64) -> Void = { got in
                    let frac = total > 0 ? min(1, (base + Double(got)) / total) : 0
                    progress(frac, String(format: "Downloading %@ %.0f%% of %.1f GB", repo, frac * 100, total / 1e9))
                }
                var attempt = 0, netErrors = 0
                while true {
                    do {
                        try await fetch(url, to: part, expected: f.size.map(Int64.init), progress: report, log: log)
                    } catch {
                        // keep the partial file; network errors are retried (resuming) a few times, cancellation is not
                        let kept = String(format: "%.0f MB kept", Double(max(0, fileSize(part))) / 1e6)
                        if Task.isCancelled || (error as? URLError)?.code == .cancelled || error is CancellationError {
                            log("\(f.rfilename): download cancelled, \(kept)")
                            throw CancellationError()
                        }
                        netErrors += 1
                        log("\(f.rfilename): download interrupted (\(error.localizedDescription)), \(kept)")
                        if netErrors >= 3 || error is ModelError {
                            throw ModelError.notFound("download interrupted: \(error.localizedDescription) (\(kept); Retry continues the download)")
                        }
                        try await Task.sleep(nanoseconds: UInt64(netErrors) * 2_000_000_000)
                        continue
                    }
                    attempt += 1
                    let problem = verify(part, f)
                    if problem == nil { break }
                    try? fm.removeItem(at: part)
                    log("\(f.rfilename): \(problem!), partial file deleted")
                    if attempt >= 2 {
                        throw ModelError.notFound("download of \(f.rfilename) is corrupt (\(problem!)); Retry downloads it again")
                    }
                }
                try? fm.removeItem(at: blob)
                try fm.moveItem(at: part, to: blob)
            }
            done += Double(f.size ?? 0)
            try? fm.removeItem(at: link)
            try fm.createSymbolicLink(atPath: link.path, withDestinationPath: "../../blobs/" + etag)
        }
        try fm.createDirectory(at: rd.appendingPathComponent("refs"), withIntermediateDirectories: true)
        try info.sha.write(to: rd.appendingPathComponent("refs/main"), atomically: true, encoding: .utf8)
        guard complete(snap) else { throw ModelError.notFound("download of \(repo) is incomplete") }
        return snap
    }

    /// Whisper: config.json + weights.safetensors. Qwen3-ASR: config, tokenizer files and every *.safetensors.
    static func filesToDownload(_ repo: String, _ siblings: [Info.Sibling]) throws -> [Info.Sibling] {
        func pick(_ names: [String]) -> [Info.Sibling] { names.compactMap { f in siblings.first { $0.rfilename == f } } }
        let whisper = pick(required)
        if whisper.count == required.count { return whisper }
        let q = pick(qwenRequired)
        let weights = siblings.filter { $0.rfilename.hasSuffix(".safetensors") && !$0.rfilename.contains("/") }
        if q.count == qwenRequired.count, !weights.isEmpty { return q + pick(qwenOptional) + weights }
        throw ModelError.notFound("\(repo) is not an MLX Whisper model (needs \(required.joined(separator: " + "))) or an MLX Qwen3-ASR model (needs \(qwenRequired.joined(separator: " + ")) + *.safetensors)")
    }

    static func fileSize(_ u: URL) -> Int64 {
        ((try? FileManager.default.attributesOfItem(atPath: u.path))?[.size] as? NSNumber)?.int64Value ?? -1
    }

    /// nil when `file` matches the Hub metadata: size, sha256 for LFS files, else the git blob id (sha1 of "blob <n>\0" + data).
    static func verify(_ file: URL, _ f: Info.Sibling) -> String? {
        let size = fileSize(file)
        if let want = f.size, size != Int64(want) { return "size \(size) bytes, expected \(want)" }
        if let want = f.lfs?.sha256 {
            guard let got = Hash.sha256(file) else { return "cannot read the file" }
            return got == want.lowercased() ? nil : "sha256 \(got.prefix(12))…, expected \(want.prefix(12))…"
        }
        if let want = f.blobId, want.count == 40 {
            guard let got = Hash.gitBlobSHA1(file, size: size) else { return "cannot read the file" }
            return got == want.lowercased() ? nil : "git blob id \(got.prefix(12))…, expected \(want.prefix(12))…"
        }
        return nil
    }

    /// Download `url` into `part`, continuing an existing partial file with a Range request.
    static func fetch(_ url: URL, to part: URL, expected: Int64?, progress: @escaping @Sendable (Int64) -> Void,
                      log: @escaping @Sendable (String) -> Void) async throws {
        let fm = FileManager.default
        var have = fm.fileExists(atPath: part.path) ? max(0, fileSize(part)) : 0
        if let expected, have > expected {
            log("\(url.lastPathComponent): partial file larger than expected (\(have) > \(expected)), starting over")
            try? fm.removeItem(at: part); have = 0
        }
        if let expected, have == expected { return }        // complete; verified by the caller
        if !fm.fileExists(atPath: part.path) { fm.createFile(atPath: part.path, contents: nil) }
        var req = URLRequest(url: url)
        if have > 0 {
            req.setValue("bytes=\(have)-", forHTTPHeaderField: "Range")
            log(String(format: "%@: resuming at %.1f MB", url.lastPathComponent, Double(have) / 1e6))
        }
        let sink = try FileSink(part, offset: have, progress: progress)
        defer { sink.close() }
        try await sink.run(req, session: session)
    }

    /// Streams a response into a file (URLSessionDataDelegate); 206 appends at the offset, 200 starts the file over.
    final class FileSink: NSObject, URLSessionDataDelegate, @unchecked Sendable {
        private let lock = NSLock()
        private let handle: FileHandle
        private var written: Int64
        private let offset: Int64
        private let progress: @Sendable (Int64) -> Void
        private var cont: CheckedContinuation<Void, Error>?
        private var task: URLSessionDataTask?
        private var failure: Error?
        private var lastReport = DispatchTime.now().uptimeNanoseconds
        private let url: URL

        init(_ url: URL, offset: Int64, progress: @escaping @Sendable (Int64) -> Void) throws {
            self.url = url
            handle = try FileHandle(forWritingTo: url)
            try handle.truncate(atOffset: UInt64(offset))
            try handle.seekToEnd()
            written = offset
            self.offset = offset
            self.progress = progress
        }

        func close() { try? handle.synchronize(); try? handle.close() }

        func run(_ req: URLRequest, session: URLSession) async throws {
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
                    lock.lock()
                    cont = c
                    let t = session.dataTask(with: req)
                    t.delegate = self
                    task = t
                    lock.unlock()
                    t.resume()
                }
            } onCancel: {
                lock.lock(); let t = task; lock.unlock()
                t?.cancel()
            }
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            lock.lock(); defer { lock.unlock() }
            switch code {
            case 206 where offset > 0:
                completionHandler(.allow)
            case 200:
                // no Range support (or no partial file): start over
                do { try handle.truncate(atOffset: 0); written = 0; completionHandler(.allow) }
                catch { failure = error; completionHandler(.cancel) }
            default:
                failure = ModelError.notFound("download failed: HTTP \(code) for \(url.deletingPathExtension().lastPathComponent.prefix(16))")
                completionHandler(.cancel)
            }
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
            lock.lock()
            do { try handle.write(contentsOf: data); written += Int64(data.count) }
            catch { failure = error; task?.cancel() }
            let now = DispatchTime.now().uptimeNanoseconds, w = written
            let report = now - lastReport > 250_000_000
            if report { lastReport = now }
            lock.unlock()
            if report { progress(w) }
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            lock.lock()
            let c = cont; cont = nil
            let err = failure ?? error
            let w = written
            lock.unlock()
            progress(w)
            if let err { c?.resume(throwing: err) } else { c?.resume() }
        }
    }
}

public enum ModelError: LocalizedError {
    case notFound(String)
    public var errorDescription: String? { if case .notFound(let s) = self { return s }; return nil }
}

enum Hash {
    /// Hex sha256 of a file, read in 8 MB chunks.
    static func sha256(_ url: URL) -> String? {
        guard let h = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? h.close() }
        var d = SHA256()
        while let chunk = try? h.read(upToCount: 8 << 20), !chunk.isEmpty { d.update(data: chunk) }
        return d.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// git's blob id: sha1("blob <size>\0" + content) (Hub `blobId` of non-LFS files).
    static func gitBlobSHA1(_ url: URL, size: Int64) -> String? {
        guard let h = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? h.close() }
        var d = Insecure.SHA1()
        d.update(data: Data("blob \(size)\0".utf8))
        while let chunk = try? h.read(upToCount: 8 << 20), !chunk.isEmpty { d.update(data: chunk) }
        return d.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
