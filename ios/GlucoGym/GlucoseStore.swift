import Foundation
import Observation

/// Current glucose and history, refreshed from LibreLinkUp (or simulated in demo mode)
@MainActor
@Observable
final class GlucoseStore {
    var current: CurrentGlucose?
    var readings: [GlucoseReading] = []
    var lastError: String?
    var lastUpdate: Date?
    var isLoading = false
    @ObservationIgnored private var client: LibreLinkUpClient?

    var demoMode: Bool { UserDefaults.standard.bool(forKey: "demo_mode") }

    /// Called when the account or the demo setting changes
    func resetConnection() {
        client = nil
        current = nil
        readings = []
        lastError = nil
    }

    func refresh() async {
        if demoMode {
            let demo = Self.demoData()
            current = demo.current
            readings = demo.readings
            lastError = nil
            lastUpdate = Date()
            return
        }
        guard let email = Keychain.get("llu_email"), let password = Keychain.get("llu_password"), !email.isEmpty else {
            lastError = "Add your LibreLinkUp account in Settings, or turn on demo data."
            return
        }
        if client == nil {
            client = LibreLinkUpClient(region: UserDefaults.standard.string(forKey: "llu_region"))
        }
        guard let client else { return }
        isLoading = true
        defer { isLoading = false }
        do {
            let result = try await client.graph(email: email, password: password)
            var points = result.readings
            // The history comes every 15 minutes: the current value is added at the end
            if let cur = result.current, (points.last?.date ?? .distantPast) < cur.reading.date {
                points.append(cur.reading)
            }
            current = result.current
            readings = points.filter { $0.date > Date().addingTimeInterval(-12 * 3600) }
            lastError = nil
            lastUpdate = Date()
            if let region = client.region {
                UserDefaults.standard.set(region, forKey: "llu_region")
            }
        } catch {
            lastError = error.localizedDescription
        }
    }

    /// Minutes since the current reading
    var readingAge: Int? {
        current.map { Int(Date().timeIntervalSince($0.reading.date) / 60) }
    }

    /// Change of glucose in mg/dL per hour over the last ~20 minutes
    var trendPerHour: Double {
        guard let cur = current else { return 0 }
        let recent = readings.filter {
            $0.date < cur.reading.date && cur.reading.date.timeIntervalSince($0.date) <= 20 * 60
        }
        guard let first = recent.first else { return 0 }
        let minutes = cur.reading.date.timeIntervalSince(first.date) / 60
        return minutes >= 5 ? (cur.reading.mgdl - first.mgdl) / minutes * 60 : 0
    }

    /// Plausible fake day, to try the app without an account: two meals, a reading every 5 minutes
    static func demoData() -> (current: CurrentGlucose?, readings: [GlucoseReading]) {
        let now = Date(timeIntervalSince1970: (Date().timeIntervalSince1970 / 60).rounded(.down) * 60)
        let calendar = Calendar.current
        var points: [GlucoseReading] = []
        for i in stride(from: 144, through: 0, by: -1) {
            let t = now.addingTimeInterval(Double(-i * 5 * 60))
            let c = calendar.dateComponents([.hour, .minute], from: t)
            let h = Double(c.hour ?? 0) + Double(c.minute ?? 0) / 60
            var g = 120 + 15 * sin(h / 3)
            for (mealHour, rise) in [(13.5, 90.0), (20.3, 60.0)] {
                let dt = (h - mealHour + 24).truncatingRemainder(dividingBy: 24)
                if dt < 5 {
                    g += rise * (dt / 1.2) * exp(1 - dt / 1.2)
                }
            }
            g += Double.random(in: -4...4)
            points.append(GlucoseReading(date: t, mgdl: g.rounded()))
        }
        let rate = (points[points.count - 1].mgdl - points[points.count - 4].mgdl) / 15
        let trend = rate < -2 ? 1 : rate < -1 ? 2 : rate <= 1 ? 3 : rate <= 2 ? 4 : 5
        return (CurrentGlucose(reading: points[points.count - 1], trend: trend), points)
    }
}
