import SwiftUI

/// All the values of a logged meal and its boluses. Changes stay in a draft:
/// "Save" writes them to the log, "Back" leaves without changing anything.
struct MealEditView: View {
    @Environment(EventLog.self) private var log
    @Environment(\.dismiss) private var dismiss

    @State private var draft: LogEvent
    @State private var boluses: [LogEvent] = []
    @State private var removed: Set<UUID> = []
    @State private var loaded = false
    @State private var error: String?
    @State private var confirmDelete = false

    init(meal: LogEvent) {
        _draft = State(initialValue: meal)
    }

    var body: some View {
        Form {
            Section("Meal") {
                Picker("Meal", selection: $draft.name) {
                    ForEach(Set(MealNames.all + [draft.name]).sorted(), id: \.self) { Text($0.capitalized) }
                }
                DatePicker("Time", selection: $draft.timestamp)
                NumberField(label: "Carbohydrates", unit: "g", value: $draft.carbs)
                NumberField(label: "of which sugars", unit: "g", value: $draft.sugars)
                NumberField(label: "Protein", unit: "g", value: $draft.protein)
                NumberField(label: "Fat", unit: "g", value: $draft.fat)
                NumberField(label: "Fiber", unit: "g", value: $draft.fiber)
                NumberField(label: "Glucose", unit: "mg/dL", value: $draft.glucose)
                Picker("Source", selection: $draft.source) {
                    ForEach(Set(["manual", "estimate", draft.source]).sorted(), id: \.self) { Text($0) }
                }
                TextField("Notes", text: $draft.notes, axis: .vertical)
            }

            Section("Derived") {
                derived("Energy", "\(Int(kcal)) kcal")
                derived("Fat-protein units", formatNumber((4 * (draft.protein ?? 0) + 9 * (draft.fat ?? 0)) / 100))
                derived("Insulin", "\(formatNumber(totalUnits)) U")
                if totalUnits > 0, let carbs = draft.carbs {
                    derived("Carbs per unit", "\(formatNumber(carbs / totalUnits)) g/U")
                }
            }

            Section {
                ForEach($boluses) { $bolus in
                    VStack(alignment: .leading) {
                        Picker("Type", selection: $bolus.name) {
                            ForEach(Set(["prebolus", "meal bolus", "postbolus", "correction", bolus.name]).sorted(),
                                    id: \.self) { Text($0) }
                        }
                        NumberField(label: "Units", unit: "U", value: $bolus.insulin)
                        DatePicker("Time", selection: $bolus.timestamp)
                    }
                }
                .onDelete { offsets in
                    for i in offsets {
                        removed.insert(boluses[i].id)
                    }
                    boluses.remove(atOffsets: offsets)
                }
                Button {
                    boluses.append(LogEvent(timestamp: draft.timestamp, type: "bolus", mealId: draft.mealId,
                                            name: "postbolus", insulin: nil, insulinType: "rapid"))
                } label: {
                    Label("Add bolus", systemImage: "plus")
                }
            } header: {
                Text("Boluses")
            } footer: {
                Text("Swipe left on a bolus to delete it.")
            }

            if let error {
                Text(error).foregroundStyle(.red)
            }

            Section {
                Button("Save changes", action: save)
                    .frame(maxWidth: .infinity)
                    .bold()
                Button("Back without saving") { dismiss() }
                    .frame(maxWidth: .infinity)
                Button("Delete meal", role: .destructive) { confirmDelete = true }
                    .frame(maxWidth: .infinity)
            }
        }
        .navigationTitle(draft.name.capitalized)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .confirmationAction) {
                Button("Save", action: save)
            }
            ToolbarItemGroup(placement: .keyboard) {
                Spacer()
                Button("Done") { hideKeyboard() }
            }
        }
        .confirmationDialog("Delete this meal and its boluses?", isPresented: $confirmDelete, titleVisibility: .visible) {
            Button("Delete", role: .destructive) {
                let original = log.events.first { $0.id == draft.id } ?? draft
                log.remove(ids: Set([draft.id] + log.boluses(for: original).map(\.id)))
                dismiss()
            }
        }
        .onAppear {
            guard !loaded else { return }
            loaded = true
            boluses = log.boluses(for: draft).sorted { $0.timestamp < $1.timestamp }
        }
    }

    private var kcal: Double {
        4 * (draft.carbs ?? 0) + 4 * (draft.protein ?? 0) + 9 * (draft.fat ?? 0)
    }

    private var totalUnits: Double {
        boluses.compactMap(\.insulin).reduce(0, +)
    }

    private func derived(_ title: String, _ value: String) -> some View {
        HStack {
            Text(title)
            Spacer()
            Text(value).foregroundStyle(.secondary)
        }
    }

    private func save() {
        hideKeyboard()
        for value in [draft.carbs, draft.sugars, draft.protein, draft.fat, draft.fiber] {
            if let value, value < 0 || value > 1000 {
                error = "Values must be between 0 and 1000 g."
                return
            }
        }
        if let s = draft.sugars, s > (draft.carbs ?? 0) {
            error = "Sugars cannot be more than carbohydrates."
            return
        }
        if boluses.contains(where: { ($0.insulin ?? 0) <= 0 || ($0.insulin ?? 0) > 50 }) {
            error = "Each bolus needs between 0.5 and 50 U (swipe left to delete an empty one)."
            return
        }
        var meal = draft
        if meal.mealId.isEmpty {
            meal.mealId = log.newMealId(date: meal.timestamp, name: meal.name)
        }
        let existing = Set(log.events.map(\.id))
        let all = boluses.map { b -> LogEvent in
            var b = b
            b.mealId = meal.mealId
            return b
        }
        log.remove(ids: removed)
        log.update([meal] + all.filter { existing.contains($0.id) })
        log.add(all.filter { !existing.contains($0.id) })
        dismiss()
    }
}
