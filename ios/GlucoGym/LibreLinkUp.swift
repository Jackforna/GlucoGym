import Foundation
import CryptoKit
import Security

// MARK: - Glucose data

struct GlucoseReading: Identifiable, Hashable {
    let date: Date
    let mgdl: Double
    var id: Date { date }
}

struct CurrentGlucose: Hashable {
    let reading: GlucoseReading
    /// Trend arrow as returned by LibreLinkUp: 1 falling fast, 2 falling, 3 stable, 4 rising, 5 rising fast
    let trend: Int

    var trendText: String {
        ["", "falling fast", "falling", "stable", "rising", "rising fast"][min(max(trend, 0), 5)]
    }

    var arrowSymbol: String {
        ["arrow.right", "arrow.down", "arrow.down.right", "arrow.right", "arrow.up.right", "arrow.up"][min(max(trend, 0), 5)]
    }
}

enum LibreError: LocalizedError {
    case loginFailed, termsToAccept, noConnection, http(Int), badResponse

    var errorDescription: String? {
        switch self {
        case .loginFailed: return "Login failed: check email and password in Settings."
        case .termsToAccept: return "LibreLinkUp asks to accept new terms: open the LibreLinkUp app, accept them, then retry."
        case .noConnection: return "No connections: share your Libre data with this LibreLinkUp account first."
        case .http(let code): return "LibreLinkUp answered with error \(code)."
        case .badResponse: return "Unexpected answer from LibreLinkUp."
        }
    }
}

// MARK: - LibreLinkUp client

/// LibreLinkUp has no official public API: this uses the same unofficial endpoints as the LibreLinkUp app
/// and open-source projects such as Nightscout. Abbott can change them at any time.
@MainActor
final class LibreLinkUpClient {
    private var base: URL
    private var token: String?
    private var tokenExpires = Date.distantPast
    private var accountId = ""
    private var patientId: String?
    private(set) var region: String?
    var version = "4.16.0"

    init(region: String?) {
        let region = (region?.isEmpty ?? true) ? nil : region
        self.region = region
        base = URL(string: region.map { "https://api-\($0).libreview.io" } ?? "https://api.libreview.io")!
    }

    private func request(_ path: String, body: [String: String]? = nil) async throws -> [String: Any] {
        var req = URLRequest(url: base.appendingPathComponent(path))
        req.timeoutInterval = 20
        let headers = ["product": "llu.android", "version": version, "Accept": "application/json",
                       "Content-Type": "application/json", "Cache-Control": "no-cache"]
        for (key, value) in headers {
            req.setValue(value, forHTTPHeaderField: key)
        }
        if let token {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
            // Newer API versions require the SHA-256 of the user id in every request
            req.setValue(accountId, forHTTPHeaderField: "Account-Id")
        }
        if let body {
            req.httpMethod = "POST"
            req.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        let (data, response) = try await URLSession.shared.data(for: req)
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            if http.statusCode == 401 { token = nil }
            throw LibreError.http(http.statusCode)
        }
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw LibreError.badResponse
        }
        return json
    }

    private func login(email: String, password: String) async throws {
        token = nil
        let res = try await request("llu/auth/login", body: ["email": email, "password": password])
        let data = res["data"] as? [String: Any] ?? [:]
        if (data["redirect"] as? Bool) == true, let newRegion = data["region"] as? String {
            // The account lives in another region: log in again there
            region = newRegion
            base = URL(string: "https://api-\(newRegion).libreview.io")!
            return try await login(email: email, password: password)
        }
        if (res["status"] as? NSNumber)?.intValue == 4 {
            throw LibreError.termsToAccept
        }
        guard let ticket = data["authTicket"] as? [String: Any],
              let newToken = ticket["token"] as? String,
              let user = data["user"] as? [String: Any],
              let userId = user["id"] as? String else {
            throw LibreError.loginFailed
        }
        token = newToken
        let expires = (ticket["expires"] as? NSNumber)?.doubleValue ?? Date().addingTimeInterval(3600).timeIntervalSince1970
        tokenExpires = Date(timeIntervalSince1970: expires)
        accountId = SHA256.hash(data: Data(userId.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    /// Current glucose and the history of the last 12 hours
    func graph(email: String, password: String) async throws -> (current: CurrentGlucose?, readings: [GlucoseReading]) {
        if token == nil || Date() > tokenExpires.addingTimeInterval(-300) {
            try await login(email: email, password: password)
        }
        if patientId == nil {
            let res = try await request("llu/connections")
            guard let list = res["data"] as? [[String: Any]],
                  let id = list.first?["patientId"] as? String else {
                throw LibreError.noConnection
            }
            patientId = id
        }
        let res = try await request("llu/connections/\(patientId ?? "")/graph")
        guard let data = res["data"] as? [String: Any] else { throw LibreError.badResponse }

        let history = data["graphData"] as? [[String: Any]] ?? []
        let readings = history.compactMap { Self.reading($0) }.sorted { $0.date < $1.date }
        var current: CurrentGlucose?
        if let connection = data["connection"] as? [String: Any],
           let measurement = connection["glucoseMeasurement"] as? [String: Any],
           let reading = Self.reading(measurement) {
            current = CurrentGlucose(reading: reading, trend: (measurement["TrendArrow"] as? NSNumber)?.intValue ?? 3)
        }
        return (current, readings)
    }

    /// FactoryTimestamp is in UTC, e.g. "12/7/2026 4:18:00 PM"
    private static let timestampFormat: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = TimeZone(identifier: "UTC")
        f.dateFormat = "M/d/yyyy h:mm:ss a"
        return f
    }()

    private static func reading(_ m: [String: Any]) -> GlucoseReading? {
        guard let text = m["FactoryTimestamp"] as? String,
              let date = timestampFormat.date(from: text),
              let value = (m["ValueInMgPerDl"] as? NSNumber)?.doubleValue else { return nil }
        return GlucoseReading(date: date, mgdl: value)
    }
}

// MARK: - Keychain

/// Email and password are kept in the iPhone Keychain, never in plain files
enum Keychain {
    private static func query(_ key: String) -> [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: "GlucoGym",
         kSecAttrAccount as String: key]
    }

    static func set(_ value: String, for key: String) {
        SecItemDelete(query(key) as CFDictionary)
        guard !value.isEmpty else { return }
        var add = query(key)
        add[kSecValueData as String] = Data(value.utf8)
        // Readable after the first unlock, so the background refresh can use it
        add[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlock
        SecItemAdd(add as CFDictionary, nil)
    }

    static func get(_ key: String) -> String? {
        var q = query(key)
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var result: AnyObject?
        guard SecItemCopyMatching(q as CFDictionary, &result) == errSecSuccess,
              let data = result as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }
}
