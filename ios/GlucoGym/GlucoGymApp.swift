import SwiftUI
import UIKit

/// A text field for numbers: accepts "12,5" and "12.5"; empty means no value
struct NumberField: View {
    let label: String
    let unit: String
    @Binding var value: Double?
    @State private var text = ""

    var body: some View {
        HStack {
            Text(label)
            Spacer()
            TextField("0", text: $text)
                .keyboardType(.decimalPad)
                .multilineTextAlignment(.trailing)
                .frame(maxWidth: 110)
            Text(unit)
                .foregroundStyle(.secondary)
                .frame(width: 44, alignment: .leading)
        }
        .onAppear { text = formatNumber(value) }
        .onChange(of: text) { _, newText in value = parseNumber(newText) }
    }
}

/// Closes the keyboard
@MainActor
func hideKeyboard() {
    UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
}

struct MealView: View {
    @Environment(GlucoseStore.self) private var store
    @Environment(EventLog.self) private var log
    @AppStorage("carb_ratio") private var carbRatio = 0.0
    @AppStorage("isf") private var isf = 0.0
    @AppStorage("target") private var target = 110.0

    @State private var formId = UUID()
    @State private var name = MealNames.all[1]
    @State private var time = Date()
    @State private var carbs: Double?
    @State private var sugars: Double?
    @State private var protein: Double?
    @State private var fat: Double?
    @State private var fiber: Double?
    @State private var glucose: Double?
    @State private var advice: BolusAdvice?
    @State private var warnings: [String] = []
    @State private var units: Double?
    @State private var bolusKind = "prebolus"
    @State private var bolusTime = Date()
    @State private var notes = ""
    @State private var saved: String?

    private var settings: BolusSettings { BolusSettings(carbRatio: carbRatio, isf: isf, target: target) }

    var body: some View {
        NavigationStack {
            Form {
                Section("Meal") {
                    Picker("Meal", selection: $name) {
                        ForEach(MealNames.all, id: \.self) { Text($0.capitalized) }
                    }
                    DatePicker("Time", selection: $time)
                    NumberField(label: "Carbohydrates", unit: "g", value: $carbs)
                    NumberField(label: "of which sugars", unit: "g", value: $sugars)
                    NumberField(label: "Protein", unit: "g", value: $protein)
                    NumberField(label: "Fat", unit: "g", value: $fat)
                    NumberField(label: "Fiber", unit: "g", value: $fiber)
                }
                Section {
                    NumberField(label: "Glucose", unit: "mg/dL", value: $glucose)
                    if let cur = store.current {
                        Button("Use the sensor: \(Int(cur.reading.mgdl)) mg/dL") {
                            glucose = cur.reading.mgdl
                            formId = UUID()
                        }
                    }
                } header: {
                    Text("Glucose now")
                } footer: {
                    Text("Empty = the last sensor reading.")
                }
                Section {
                    Button("Calculate insulin", action: calculate)
                        .frame(maxWidth: .infinity)
                        .bold()
                        .disabled(carbs == nil || !settings.isComplete)
                    if !settings.isComplete {
                        Text("Set carb ratio and ISF in Settings first.")
                            .foregroundStyle(.red)
                    }
                }
                if let advice {
                    adviceSection(advice)
                }
                Section("Insulin taken") {
                    NumberField(label: "Units", unit: "U", value: $units)
                    Picker("Type", selection: $bolusKind) {
                        ForEach(["prebolus", "meal bolus", "postbolus"], id: \.self) { Text($0) }
                    }
                    DatePicker("Time", selection: $bolusTime)
                    TextField("Notes", text: $notes, axis: .vertical)
                }
                Section {
                    Button("Save meal to the log", action: save)
                        .frame(maxWidth: .infinity)
                        .bold()
                        .disabled(carbs == nil)
                    if let saved {
                        Label(saved, systemImage: "checkmark.circle.fill")
                            .foregroundStyle(.green)
                    }
                }
            }
            .id(formId)
            .navigationTitle("Meal")
            .toolbar {
                ToolbarItemGroup(placement: .keyboard) {
                    Spacer()
                    Button("Done") { hideKeyboard() }
                }
            }
        }
    }

    private func adviceSection(_ a: BolusAdvice) -> some View {
        Section("Standard calculator") {
            row("Meal", "\(formatNumber(a.mealUnits)) U")
            row("Correction", "\(formatNumber(a.correctionUnits)) U")
            row("Insulin on board", "−\(formatNumber(a.insulinOnBoard)) U")
            HStack {
                Text("Suggested dose").bold()
                Spacer()
                Text("\(formatNumber(a.dose)) U")
                    .font(.title2.bold())
                    .foregroundStyle(.blue)
            }
            if a.fpu >= 1 {
                Text("\(formatNumber(a.fpu)) fat-protein units: expect a slower rise of about \(Int(a.fpu * 10)) g of carbs after 3–5 hours (not in the dose).")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            ForEach(warnings, id: \.self) { w in
                Label(w, systemImage: "exclamationmark.triangle")
                    .font(.footnote)
                    .foregroundStyle(.orange)
            }
            Text("Advice only: always check the dose yourself.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    private func row(_ title: String, _ value: String) -> some View {
        HStack {
            Text(title)
            Spacer()
            Text(value).foregroundStyle(.secondary)
        }
    }

    private func calculate() {
        hideKeyboard()
        var notes: [String] = []
        let bg = glucose ?? store.current?.reading.mgdl
        guard let bg else {
            warnings = ["No glucose value: type it or wait for the sensor."]
            advice = nil
            return
        }
        if glucose == nil, let age = store.readingAge, age > 15 {
            notes.append("The sensor reading is \(age) minutes old.")
        }
        if bg < 70 {
            notes.append("Glucose below 70: treat the hypo first, no bolus now.")
        } else if bg < 90 {
            notes.append("Glucose below 90: consider injecting later, at the start of the meal.")
        }
        if glucose == nil, store.current?.trend == 1 {
            notes.append("Glucose is falling fast.")
        }
        if log.events.isEmpty {
            notes.append("No boluses in the log: insulin on board counts as 0.")
        }
        let result = BolusCalculator.standard(carbs: carbs ?? 0, protein: protein ?? 0, fat: fat ?? 0, glucose: bg,
                                              insulinOnBoard: log.insulinOnBoard(at: Date()), settings: settings)
        advice = result
        warnings = notes
        if units == nil {
            units = result.dose
        }
        // Rebuilds the fields so they show the values set here
        formId = UUID()
    }

    private func save() {
        hideKeyboard()
        if let s = sugars, let c = carbs, s > c {
            saved = nil
            warnings = ["Sugars cannot be more than carbohydrates."]
            return
        }
        let mealId = log.newMealId(date: time, name: name)
        var events = [LogEvent(timestamp: time, type: "meal", mealId: mealId, name: name, carbs: carbs,
                               sugars: sugars, protein: protein, fat: fat, fiber: fiber,
                               glucose: glucose ?? store.current?.reading.mgdl, notes: notes)]
        if let u = units, u > 0 {
            events.append(LogEvent(timestamp: bolusTime, type: "bolus", mealId: mealId, name: bolusKind,
                                   insulin: u, insulinType: "rapid"))
        }
        log.add(events)
        let insulinText = (units ?? 0) > 0 ? ", \(formatNumber(units)) U" : ""
        saved = "Saved: \(name) \(formatNumber(carbs ?? 0)) g\(insulinText)"
        carbs = nil; sugars = nil; protein = nil; fat = nil; fiber = nil; glucose = nil
        units = nil; notes = ""; advice = nil; warnings = []
        time = Date(); bolusTime = Date()
        formId = UUID()
    }
}
