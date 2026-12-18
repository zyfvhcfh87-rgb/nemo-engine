import Foundation
import Security

/// Where the API key lives (design §4 `network.api_key`, §8): never in config.json, argv or logs;
/// handed to the server in env NEMO_API_KEY.
public protocol SecretStore: Sendable {
    func read() -> String?
    func write(_ value: String) throws
    func delete() throws
}

public struct KeychainError: Error, CustomStringConvertible, Sendable {
    public let status: OSStatus
    public var description: String {
        let m = SecCopyErrorMessageString(status, nil) as String? ?? "OSStatus \(status)"
        return "Keychain: \(m)"
    }
}

/// Generic password item in the login keychain (service `local.nemo.engine`, account `api-key`).
public struct Keychain: SecretStore {
    public let service: String
    public let account: String

    public init(service: String = "local.nemo.engine", account: String = "api-key") {
        self.service = service
        self.account = account
    }

    private var query: [String: Any] {
        [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service, kSecAttrAccount as String: account]
    }

    public func read() -> String? {
        var q = query
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var out: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let d = out as? Data else { return nil }
        return String(data: d, encoding: .utf8)
    }

    public func write(_ value: String) throws {
        let data = Data(value.utf8)
        let st = SecItemUpdate(query as CFDictionary, [kSecValueData as String: data] as CFDictionary)
        if st == errSecItemNotFound {
            var q = query
            q[kSecValueData as String] = data
            q[kSecAttrLabel as String] = "NemoEngine API key"
            q[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlock
            let a = SecItemAdd(q as CFDictionary, nil)
            if a != errSecSuccess { throw KeychainError(status: a) }
        } else if st != errSecSuccess {
            throw KeychainError(status: st)
        }
    }

    public func delete() throws {
        let st = SecItemDelete(query as CFDictionary)
        if st != errSecSuccess && st != errSecItemNotFound { throw KeychainError(status: st) }
    }

    /// A random key for "Generate" (URL-safe, 32 chars).
    public static func generateKey() -> String {
        var b = [UInt8](repeating: 0, count: 24)
        _ = SecRandomCopyBytes(kSecRandomDefault, b.count, &b)
        return "nemo-" + Data(b).base64EncodedString().replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_").replacingOccurrences(of: "=", with: "")
    }
}

/// In-memory store (tests, previews).
public final class MemorySecretStore: SecretStore, @unchecked Sendable {
    private let lock = NSLock()
    private var value: String?
    public init(_ v: String? = nil) { value = v }
    public func read() -> String? { lock.withLock { value } }
    public func write(_ v: String) throws { lock.withLock { value = v } }
    public func delete() throws { lock.withLock { value = nil } }
}
