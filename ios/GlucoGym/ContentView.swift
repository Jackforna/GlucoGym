import SwiftUI

struct ContentView: View {
    @Environment(GlucoseStore.self) private var store
    @Environment(AlarmManager.self) private var alarms
    @Environment(\.scenePhase) private var phase
    @State private var tab = 0

    var body: some View {
        TabView(selection: $tab) {
            GlucoseView()
                .tabItem { Label("Glucose", systemImage: "waveform.path.ecg") }
                .tag(0)
            MealView()
                .tabItem { Label("Meal", systemImage: "fork.knife") }
                .tag(1)
            AlarmsView()
                .tabItem { Label("Alarms", systemImage: "bell") }
                .badge(alarms.active == nil ? 0 : 1)
                .tag(2)
            SettingsView()
                .tabItem { Label("Settings", systemImage: "gearshape") }
                .tag(3)
        }
        .safeAreaInset(edge: .top) {
            if let alarm = alarms.active {
                AlarmBanner(alarm: alarm)
            }
        }
        // While the app is open: a new reading every minute
        .task(id: phase) {
            guard phase == .active else { return }
            while !Task.isCancelled {
                await store.refresh()
                alarms.evaluate(store)
                try? await Task.sleep(for: .seconds(60))
            }
        }
        .task {
            await alarms.requestPermission()
        }
    }
}

struct AlarmBanner: View {
    let alarm: AlarmRecord
    @Environment(AlarmManager.self) private var alarms

    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.title2)
            VStack(alignment: .leading) {
                Text(alarm.message).font(.headline)
                Text(alarm.date, style: .time).font(.caption)
            }
            Spacer()
            Button("Snooze 30 min") { alarms.snooze() }
                .buttonStyle(.bordered)
                .tint(.white)
            Button("OK") { alarms.dismiss() }
                .buttonStyle(.borderedProminent)
                .tint(.white.opacity(0.3))
        }
        .font(.subheadline)
        .foregroundStyle(.white)
        .padding(12)
        .background(alarm.kind.contains("low") ? Color.red : Color.orange, in: RoundedRectangle(cornerRadius: 14))
        .padding(.horizontal)
    }
}
