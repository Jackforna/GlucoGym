import SwiftUI
import UserNotifications

struct AlarmsView: View {
    @Environment(AlarmManager.self) private var alarms
    @State private var permission: UNAuthorizationStatus = .notDetermined

    var body: some View {
        @Bindable var alarms = alarms
        NavigationStack {
            Form {
                Section {
                    threshold("Urgent low", isOn: $alarms.settings.urgentLowOn, value: $alarms.settings.urgentLow,
                              range: 40...70, step: 1, unit: "mg/dL")
                    threshold("Low", isOn: $alarms.settings.lowOn, value: $alarms.settings.low,
                              range: 55...120, step: 5, unit: "mg/dL")
                    threshold("High", isOn: $alarms.settings.highOn, value: $alarms.settings.high,
                              range: 140...400, step: 10, unit: "mg/dL")
                    Toggle("Falling fast", isOn: $alarms.settings.fallingFast)
                    Toggle("Rising fast", isOn: $alarms.settings.risingFast)
                    threshold("Signal loss", isOn: $alarms.settings.signalLossOn, value: $alarms.settings.signalLoss,
                              range: 10...120, step: 5, unit: "min")
                } header: {
                    Text("Alarms")
                } footer: {
                    Text("The urgent low alarm also sounds during a snooze.")
                }

                Section("Behaviour") {
                    Stepper("Repeat every \(Int(alarms.settings.repeatMinutes)) min",
                            value: $alarms.settings.repeatMinutes, in: 5...120, step: 5)
                    Toggle("Sound", isOn: $alarms.settings.sound)
                    if let until = alarms.snoozedUntil, until > Date() {
                        Text("Snoozed until \(until.formatted(date: .omitted, time: .shortened))")
                            .foregroundStyle(.secondary)
                    }
                }

                Section {
                    if permission != .authorized {
                        Button("Allow notifications") {
                            Task {
                                await alarms.requestPermission()
                                await readPermission()
                            }
                        }
                        if permission == .denied {
                            Text("Notifications are off: turn them on in Settings › GlucoGym › Notifications.")
                                .foregroundStyle(.red)
                        }
                    }
                    Button("Test alarm") { alarms.test() }
                } footer: {
                    Text("iOS wakes the app in the background only now and then (every 15–30 minutes at best). These alarms are reliable only with the app open: keep the LibreLink alarms on for hypoglycemia.")
                }

                Section("History") {
                    if alarms.history.isEmpty {
                        Text("No alarms yet.").foregroundStyle(.secondary)
                    }
                    ForEach(alarms.history.prefix(50)) { record in
                        HStack {
                            Image(systemName: record.kind.contains("low") ? "arrow.down.circle.fill" : "bell.fill")
                                .foregroundStyle(record.kind.contains("low") ? .red : .orange)
                            Text(record.message)
                            Spacer()
                            Text(record.date.formatted(date: .abbreviated, time: .shortened))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    if !alarms.history.isEmpty {
                        Button("Clear history", role: .destructive) { alarms.clearHistory() }
                    }
                }
            }
            .navigationTitle("Alarms")
            .task { await readPermission() }
        }
    }

    private func threshold(_ title: String, isOn: Binding<Bool>, value: Binding<Double>,
                           range: ClosedRange<Double>, step: Double, unit: String) -> some View {
        VStack(alignment: .leading) {
            Toggle(title, isOn: isOn)
            if isOn.wrappedValue {
                Stepper("\(Int(value.wrappedValue)) \(unit)", value: value, in: range, step: step)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func readPermission() async {
        permission = await UNUserNotificationCenter.current().notificationSettings().authorizationStatus
    }
}
