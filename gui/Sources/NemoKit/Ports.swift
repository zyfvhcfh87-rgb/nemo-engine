import Darwin
import Foundation

/// Port checks (design §2 "Port in use", §6 validation): a trial bind, the owner via lsof
/// (argv array, no shell) and "Use next free port".
public enum PortProbe {
    /// True when `host:port` can be bound right now (SO_REUSEADDR off, like the server's bind).
    public static func isFree(host: String = "127.0.0.1", port: Int) -> Bool {
        guard (1...65535).contains(port) else { return false }
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(UInt16(port).bigEndian)
        let h = (host == "localhost" || host.isEmpty) ? "127.0.0.1" : host
        guard inet_pton(AF_INET, h, &addr.sin_addr) == 1 else {
            // non-IPv4 host (e.g. ::1): fall back to the loopback check
            return isFree(host: "127.0.0.1", port: port)
        }
        let r = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
        }
        return r == 0
    }

    /// The next bindable port after `port` (wrapping within 1024–65535), or nil.
    public static func nextFree(after port: Int, host: String = "127.0.0.1", tries: Int = 200,
                                isFree: (String, Int) -> Bool = { PortProbe.isFree(host: $0, port: $1) }) -> Int? {
        var p = port
        for _ in 0..<tries {
            p += 1
            if p > 65535 { p = 1024 }
            if isFree(host, p) { return p }
        }
        return nil
    }

    /// "COMMAND PID USER" of the listener on `port`, from `lsof -nP -iTCP:<port> -sTCP:LISTEN`.
    public static func owner(port: Int) -> String? {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/sbin/lsof")
        p.arguments = ["-nP", "-iTCP:\(port)", "-sTCP:LISTEN"]
        let out = Pipe()
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        do { try p.run() } catch { return nil }
        let data = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return parseLsof(String(decoding: data, as: UTF8.self))
    }

    /// First listener row of lsof output → "nemo (pid 4242, user razvan)".
    public static func parseLsof(_ text: String) -> String? {
        let rows = text.split(separator: "\n").map { $0.split(separator: " ", omittingEmptySubsequences: true) }
        guard rows.count >= 2, rows[1].count >= 3 else { return nil }
        return "\(rows[1][0]) (pid \(rows[1][1]), user \(rows[1][2]))"
    }
}
