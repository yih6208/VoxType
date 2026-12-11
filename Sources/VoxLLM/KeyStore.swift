import Foundation
import Security

/// API keys: the macOS Keychain (generic passwords, one per provider), never settings.json or logs.
/// For development a key is also read from the environment variable `VOXTYPE_<PROVIDER>_API_KEY`
/// (e.g. VOXTYPE_OPENAI_API_KEY, VOXTYPE_CUSTOM_API_KEY) when the Keychain has none.
public enum KeySource: String, Sendable { case keychain, environment, none }

public final class KeyStore: @unchecked Sendable {
    /// Keychain service; the dev build (<bundle id>.dev) gets its own items.
    public let service: String
    private let lock = NSLock()
    private var cache: [String: String?] = [:]

    public static let shared = KeyStore()

    public init(service: String? = nil) {
        self.service = service ?? ((Bundle.main.bundleIdentifier ?? "io.github.yih6208.voxtype") + ".llm-api-keys")
    }

    public static func envName(_ provider: String) -> String { "VOXTYPE_\(provider.uppercased())_API_KEY" }

    /// Key for a provider and where it came from.
    public func key(_ provider: String) -> (String?, KeySource) {
        if let k = keychainValue(provider), !k.isEmpty { return (k, .keychain) }
        if let e = ProcessInfo.processInfo.environment[Self.envName(provider)], !e.isEmpty { return (e, .environment) }
        return (nil, .none)
    }

    public func source(_ provider: String) -> KeySource { key(provider).1 }

    private func keychainValue(_ provider: String) -> String? {
        lock.lock()
        if let c = cache[provider] { lock.unlock(); return c }
        lock.unlock()
        var q = baseQuery(provider)
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var out: CFTypeRef?
        let status = SecItemCopyMatching(q as CFDictionary, &out)
        let value = status == errSecSuccess ? (out as? Data).flatMap { String(data: $0, encoding: .utf8) } : nil
        lock.lock(); cache[provider] = .some(value); lock.unlock()
        return value
    }

    /// Store (or replace) a provider's key. Returns an error text, nil on success.
    @discardableResult
    public func save(_ key: String, provider: String) -> String? {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "Empty key" }
        let data = Data(trimmed.utf8)
        var status = SecItemUpdate(baseQuery(provider) as CFDictionary, [kSecValueData as String: data] as CFDictionary)
        if status == errSecItemNotFound {
            var add = baseQuery(provider)
            add[kSecValueData as String] = data
            add[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
            add[kSecAttrLabel as String] = "VoxType \(provider) API key"
            status = SecItemAdd(add as CFDictionary, nil)
        }
        lock.lock(); cache[provider] = nil; lock.unlock()
        return status == errSecSuccess ? nil : (SecCopyErrorMessageString(status, nil) as String? ?? "Keychain error \(status)")
    }

    @discardableResult
    public func delete(_ provider: String) -> Bool {
        let status = SecItemDelete(baseQuery(provider) as CFDictionary)
        lock.lock(); cache[provider] = nil; lock.unlock()
        return status == errSecSuccess || status == errSecItemNotFound
    }

    private func baseQuery(_ provider: String) -> [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: service,
         kSecAttrAccount as String: provider]
    }
}
