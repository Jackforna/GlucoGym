import SwiftUI
import UserNotifications

/// The app's data, shared by the views and the background refresh
@MainActor
enum Shared {
    static let store = GlucoseStore()
    static let log = EventLog()
    static let alarms = AlarmManager()
}

@main
struct GlucoGymApp: App {
    @Environment(\.scenePhase) private var phase

    init() {
        UNUserNotificationCenter.current().delegate = NotificationDelegate.shared
    }

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environment(Shared.store)
                .environment(Shared.log)
                .environment(Shared.alarms)
        }
        .onChange(of: phase) { _, newPhase in
            if newPhase == .background {
                AlarmManager.scheduleBackgroundRefresh()
            }
        }
        .backgroundTask(.appRefresh(AlarmManager.taskId)) {
            await AlarmManager.backgroundCheck()
        }
    }
}
