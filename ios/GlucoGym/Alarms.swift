import Foundation
import Observation
import UserNotifications
import BackgroundTasks
import UIKit

struct AlarmSettings: Codable, Equatable {
    var urgentLowOn = true
    var urgentLow = 55.0
    var lowOn = true
    var low = 70.0
    var highOn = true
    var high = 250.0
    var fallingFast = true
    var risingFast = false
    var signalLossOn = true
    var signalLoss = 20.0       // minutes without a new reading
    var repeatMinutes = 15.0
    var sound = true
}

struct AlarmRecord: Identifiable, Codable, Hashable {
    var id = UUID()
    var date: Date
    var kind: String
    var message: String
    var glucose: Double?
}

/// Checks every new reading against the alarm settings and sends local notifications.
/// iOS lets an app run in the background only now and then (every 15-30 minutes at best, not guaranteed):
/// these alarms are reliable only with the app open. Keep the LibreLink app alarms on for hypoglycemia.
@MainActor
@Observable
final class AlarmManager {
    static let taskId = "com.glucogym.refresh"
    private static let settingsKey = "alarm_settings"
    private static let historyKey = "alarm_history"

    var settings: AlarmSettings {
        didSet {
            if let data = try? JSONEncoder().encode(settings) {
                UserDefaults.standard.set(data, forKey: Self.settingsKey)
            }
        }
    }
    private(set) var history: [AlarmRecord] = []
    /// The alarm shown in the banner until the user taps OK or Snooze
    var active: AlarmRecord?
    private(set) var snoozedUntil: Date?
    @ObservationIgnored private var lastFired: [String: Date] = [:]

    init() {
        let defaults = UserDefaults.standard
        if let data = defaults.data(forKey: Self.settingsKey),
           let saved = try? JSONDecoder().decode(AlarmSettings.self, from: data) {
            settings = saved
        } else {
            settings = AlarmSettings()
        }
        if let data = defaults.data(forKey: Self.historyKey),
           let saved = try? JSONDecoder().decode([AlarmRecord].self, from: data) {
            history = saved
        }
    }

    /// The most urgent alarm condition for the current reading, if any
    private func condition(_ store: GlucoseStore) -> (kind: String, message: String)? {
        let s = settings
        if s.signalLossOn, let age = store.readingAge, Double(age) >= s.signalLoss {
            return ("signal_loss", "No new reading for \(age) minutes")
        }
        guard let current = store.current else { return nil }
        let g = Int(current.reading.mgdl)
        if s.urgentLowOn && current.reading.mgdl <= s.urgentLow {
            return ("urgent_low", "Urgent low: \(g) mg/dL")
        }
        if s.lowOn && current.reading.mgdl <= s.low {
            return ("low", "Low: \(g) mg/dL")
        }
        if s.highOn && current.reading.mgdl >= s.high {
            return ("high", "High: \(g) mg/dL")
        }
        if s.fallingFast && current.trend == 1 {
            return ("falling_fast", "Falling fast: \(g) mg/dL")
        }
        if s.risingFast && current.trend == 5 {
            return ("rising_fast", "Rising fast: \(g) mg/dL")
        }
        return nil
    }

    func evaluate(_ store: GlucoseStore) {
        guard store.lastUpdate != nil, let found = condition(store) else {
            // Back in range: the next episode alarms at once
            active = nil
            lastFired.removeAll()
            return
        }
        let now = Date()
        // Snooze silences everything except the urgent low
        if found.kind != "urgent_low", let until = snoozedUntil, now < until {
            return
        }
        if let last = lastFired[found.kind], now.timeIntervalSince(last) < settings.repeatMinutes * 60 {
            return
        }
        lastFired[found.kind] = now
        fire(AlarmRecord(date: now, kind: found.kind, message: found.message, glucose: store.current?.reading.mgdl))
    }

    private func fire(_ record: AlarmRecord) {
        history.insert(record, at: 0)
        history = Array(history.prefix(200))
        saveHistory()
        active = record

        let content = UNMutableNotificationContent()
        content.title = "GlucoGym"
        content.body = record.message
        content.sound = settings.sound ? .default : nil
        content.interruptionLevel = .timeSensitive
        let request = UNNotificationRequest(identifier: record.id.uuidString, content: content, trigger: nil)
        UNUserNotificationCenter.current().add(request)
        UINotificationFeedbackGenerator().notificationOccurred(.warning)
    }

    func snooze(minutes: Double = 30) {
        snoozedUntil = Date().addingTimeInterval(minutes * 60)
        active = nil
    }

    func dismiss() {
        active = nil
    }

    func test() {
        fire(AlarmRecord(date: Date(), kind: "test", message: "Test alarm: notifications work"))
    }

    func clearHistory() {
        history = []
        saveHistory()
    }

    private func saveHistory() {
        if let data = try? JSONEncoder().encode(history) {
            UserDefaults.standard.set(data, forKey: Self.historyKey)
        }
    }

    @discardableResult
    func requestPermission() async -> Bool {
        (try? await UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound, .badge])) ?? false
    }

    // MARK: Background refresh

    /// Asks iOS to wake the app in about 15 minutes. iOS decides when (and whether) it really happens.
    static func scheduleBackgroundRefresh() {
        let request = BGAppRefreshTaskRequest(identifier: taskId)
        request.earliestBeginDate = Date(timeIntervalSinceNow: 15 * 60)
        try? BGTaskScheduler.shared.submit(request)
    }

    /// Runs when iOS wakes the app in the background: new reading, alarm check, next wake-up
    static func backgroundCheck() async {
        scheduleBackgroundRefresh()
        await Shared.store.refresh()
        Shared.alarms.evaluate(Shared.store)
    }
}

/// Shows notifications also while the app is open
final class NotificationDelegate: NSObject, UNUserNotificationCenterDelegate {
    static let shared = NotificationDelegate()

    nonisolated func userNotificationCenter(_ center: UNUserNotificationCenter,
                                            willPresent notification: UNNotification) async -> UNNotificationPresentationOptions {
        [.banner, .sound, .list]
    }
}
