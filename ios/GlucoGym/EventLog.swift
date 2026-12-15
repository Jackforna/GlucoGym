import Foundation
import Observation

/// One row of the event log: same fields as data/events.csv in the project
struct LogEvent: Identifiable, Codable, Hashable {
    var id = UUID()
    var timestamp: Date
    var type: String                // meal | bolus | sugar | basal | activity | note
    var mealId = ""                 // links boluses to their meal, e.g. "2026-12-07_lunch"
    var name = ""
    var carbs: Double?
    var sugars: Double?
    var protein: Double?
    var fat: Double?
    var fiber: Double?
    var insulin: Double?
    var insulinType = ""
    var glucose: Double?
    var source = "manual"
    var notes = ""
}

enum MealNames {
    static let all = ["breakfast", "lunch", "dinner", "snack"]
}

/// The meal and insulin log, saved on the phone and exportable as CSV for dataset.py
@MainActor
@Observable
final class EventLog {
    private(set) var events: [LogEvent] = []
    @ObservationIgnored private let fileURL = URL.documentsDirectory.appending(path: "events.json")

    init() {
        load()
    }

    private func load() {
        guard let data = try? Data(contentsOf: fileURL),
              let saved = try? JSONDecoder().decode([LogEvent].self, from: data) else { return }
        events = saved
    }

    private func save() {
        // In time order; at the same minute the bolus comes before its meal
        events.sort { a, b in
            a.timestamp == b.timestamp ? (a.type == "bolus" && b.type != "bolus") : a.timestamp < b.timestamp
        }
        if let data = try? JSONEncoder().encode(events) {
            try? data.write(to: fileURL, options: .atomic)
        }
    }

    func add(_ new: [LogEvent]) {
        events.append(contentsOf: new)
        save()
    }

    func update(_ changed: [LogEvent]) {
        for e in changed {
            if let i = events.firstIndex(where: { $0.id == e.id }) {
                events[i] = e
            }
        }
        save()
    }

    func remove(ids: Set<UUID>) {
        events.removeAll { ids.contains($0.id) }
        save()
    }

    /// A free meal id for a new meal, e.g. "2026-12-07_dinner" (or "_2" if already used that day)
    func newMealId(date: Date, name: String) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd"
        let base = "\(f.string(from: date))_\(name.isEmpty ? "meal" : name)"
        let used = Set(events.map(\.mealId))
        var id = base
        var n = 2
        while used.contains(id) {
            id = "\(base)_\(n)"
            n += 1
        }
        return id
    }

    func boluses(for meal: LogEvent) -> [LogEvent] {
        guard !meal.mealId.isEmpty else { return [] }
        return events.filter { $0.type == "bolus" && $0.mealId == meal.mealId }
    }

    /// The meal an event belongs to (itself for a meal, the linked meal for a bolus)
    func meal(for event: LogEvent) -> LogEvent? {
        if event.type == "meal" { return event }
        guard !event.mealId.isEmpty else { return nil }
        return events.first { $0.type == "meal" && $0.mealId == event.mealId }
    }

    /// Insulin still active from the logged boluses (same curve as env.py)
    func insulinOnBoard(at now: Date) -> Double {
        events.reduce(0) { sum, e in
            guard e.type == "bolus", let units = e.insulin else { return sum }
            let age = now.timeIntervalSince(e.timestamp) / 60
            return age >= 0 && age < 360 ? sum + units * Insulin.onBoard(minutes: age) : sum
        }
    }

    // MARK: CSV, same columns as data/events.csv

    static let columns = ["timestamp", "type", "meal_id", "name", "carbs_g", "sugars_g", "protein_g", "fat_g",
                          "fiber_g", "insulin_U", "insulin_type", "glucose_mgdl", "source", "notes"]

    static let csvDate: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = .current
        f.dateFormat = "yyyy-MM-dd HH:mm"
        return f
    }()

    func csv() -> String {
        func num(_ v: Double?) -> String { v.map { String(format: "%g", $0) } ?? "" }
        func quote(_ s: String) -> String {
            s.contains(where: { ",\"\n".contains($0) }) ? "\"" + s.replacingOccurrences(of: "\"", with: "\"\"") + "\"" : s
        }
        var lines = [Self.columns.joined(separator: ",")]
        for e in events {
            let fields = [Self.csvDate.string(from: e.timestamp), e.type, e.mealId, e.name,
                          num(e.carbs), num(e.sugars), num(e.protein), num(e.fat), num(e.fiber),
                          num(e.insulin), e.insulinType, num(e.glucose), e.source, e.notes]
            lines.append(fields.map(quote).joined(separator: ","))
        }
        return lines.joined(separator: "\n") + "\n"
    }

    /// Writes the CSV to a temporary file, to share it (AirDrop, Files, Mail...)
    func exportFile() -> URL {
        let url = FileManager.default.temporaryDirectory.appending(path: "events.csv")
        try? csv().write(to: url, atomically: true, encoding: .utf8)
        return url
    }

    /// Adds the events of a CSV file (e.g. data/events.csv), skipping those already in the log.
    /// Returns how many events were added.
    func importCSV(_ text: String) -> Int {
        let rows = Self.parseCSV(text.replacingOccurrences(of: "\u{FEFF}", with: ""))
        guard let header = rows.first else { return 0 }
        let index = Dictionary(header.enumerated().map { ($1.trimmingCharacters(in: .whitespaces), $0) },
                               uniquingKeysWith: { first, _ in first })
        func value(_ row: [String], _ key: String) -> String {
            guard let i = index[key], i < row.count else { return "" }
            return row[i]
        }
        func number(_ s: String) -> Double? {
            Double(s.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: ",", with: "."))
        }

        let existing = Set(events.map { Self.key($0) })
        var added: [LogEvent] = []
        for row in rows.dropFirst() where row.count > 1 {
            guard let date = Self.csvDate.date(from: value(row, "timestamp")) else { continue }
            let e = LogEvent(timestamp: date, type: value(row, "type"), mealId: value(row, "meal_id"),
                             name: value(row, "name"), carbs: number(value(row, "carbs_g")),
                             sugars: number(value(row, "sugars_g")), protein: number(value(row, "protein_g")),
                             fat: number(value(row, "fat_g")), fiber: number(value(row, "fiber_g")),
                             insulin: number(value(row, "insulin_U")), insulinType: value(row, "insulin_type"),
                             glucose: number(value(row, "glucose_mgdl")), source: value(row, "source"),
                             notes: value(row, "notes"))
            if !existing.contains(Self.key(e)) {
                added.append(e)
            }
        }
        add(added)
        return added.count
    }

    private static func key(_ e: LogEvent) -> String {
        "\(csvDate.string(from: e.timestamp))|\(e.type)|\(e.mealId)|\(e.name)"
    }

    /// Minimal CSV reader: commas, quoted fields with commas, quotes and new lines inside
    static func parseCSV(_ text: String) -> [[String]] {
        var rows: [[String]] = []
        var row: [String] = []
        var field = ""
        var inQuotes = false
        let chars = Array(text.replacingOccurrences(of: "\r\n", with: "\n"))
        var i = 0
        while i < chars.count {
            let c = chars[i]
            if inQuotes {
                if c == "\"" {
                    if i + 1 < chars.count && chars[i + 1] == "\"" {
                        field.append("\"")
                        i += 1
                    } else {
                        inQuotes = false
                    }
                } else {
                    field.append(c)
                }
            } else if c == "\"" {
                inQuotes = true
            } else if c == "," {
                row.append(field)
                field = ""
            } else if c == "\n" {
                row.append(field)
                rows.append(row)
                row = []
                field = ""
            } else {
                field.append(c)
            }
            i += 1
        }
        if !field.isEmpty || !row.isEmpty {
            row.append(field)
            rows.append(row)
        }
        return rows
    }
}
