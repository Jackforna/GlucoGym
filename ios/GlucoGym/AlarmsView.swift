import SwiftUI
import Charts

func glucoseColor(_ mgdl: Double) -> Color {
    mgdl < 70 ? .red : mgdl > 180 ? .orange : .green
}

struct GlucoseView: View {
    @Environment(GlucoseStore.self) private var store
    @Environment(EventLog.self) private var log
    @State private var path: [LogEvent] = []

    var body: some View {
        NavigationStack(path: $path) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    currentCard
                    if let error = store.lastError {
                        Label(error, systemImage: "exclamationmark.circle")
                            .font(.footnote)
                            .foregroundStyle(.red)
                    }
                    GlucoseChart(readings: store.readings, events: chartEvents) { event in
                        if let meal = log.meal(for: event) {
                            path.append(meal)
                        }
                    }
                    .frame(height: 300)
                    statsRow
                    recentMeals
                }
                .padding()
            }
            .navigationTitle("Glucose")
            .refreshable { await store.refresh() }
            .navigationDestination(for: LogEvent.self) { meal in
                MealEditView(meal: meal)
            }
        }
    }

    private var chartEvents: [LogEvent] {
        let start = Date().addingTimeInterval(-12 * 3600)
        return log.events.filter { $0.timestamp >= start && ($0.type == "meal" || $0.type == "bolus") }
    }

    private var currentCard: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            if let cur = store.current {
                Text("\(Int(cur.reading.mgdl))")
                    .font(.system(size: 64, weight: .bold, design: .rounded))
                    .foregroundStyle(glucoseColor(cur.reading.mgdl))
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Image(systemName: cur.arrowSymbol)
                        Text("mg/dL")
                    }
                    .font(.title3)
                    Text(cur.trendText).foregroundStyle(.secondary)
                    if let age = store.readingAge {
                        Text(age == 0 ? "now" : "\(age) min ago")
                            .foregroundStyle(age > 15 ? .red : .secondary)
                    }
                }
            } else {
                Text(store.isLoading ? "Loading…" : "No data")
                    .font(.title)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            if store.demoMode {
                Text("DEMO")
                    .font(.caption.bold())
                    .padding(6)
                    .background(.yellow.opacity(0.4), in: Capsule())
            }
        }
    }

    private var statsRow: some View {
        let values = store.readings.map(\.mgdl)
        let inRange = values.filter { $0 >= 70 && $0 <= 180 }.count
        return HStack {
            stat("Average", values.isEmpty ? "–" : "\(Int(values.reduce(0, +) / Double(values.count)))")
            stat("In range", values.isEmpty ? "–" : "\(Int(Double(inRange) / Double(values.count) * 100))%")
            stat("Min", values.min().map { "\(Int($0))" } ?? "–")
            stat("Max", values.max().map { "\(Int($0))" } ?? "–")
        }
    }

    private func stat(_ title: String, _ value: String) -> some View {
        VStack {
            Text(value).font(.title3.bold())
            Text(title).font(.caption).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 8)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
    }

    private var recentMeals: some View {
        let meals = log.events.filter { $0.type == "meal" }.suffix(8).reversed()
        return VStack(alignment: .leading, spacing: 8) {
            Text("Recent meals").font(.headline)
            if meals.isEmpty {
                Text("No meals logged yet.").foregroundStyle(.secondary)
            }
            ForEach(Array(meals)) { meal in
                NavigationLink(value: meal) {
                    MealRow(meal: meal, units: log.boluses(for: meal).compactMap(\.insulin).reduce(0, +))
                }
                .buttonStyle(.plain)
            }
        }
    }
}

struct MealRow: View {
    let meal: LogEvent
    let units: Double

    var body: some View {
        HStack {
            Image(systemName: "fork.knife")
                .foregroundStyle(.orange)
            VStack(alignment: .leading) {
                Text(meal.name.capitalized).font(.body.weight(.medium))
                Text(meal.timestamp.formatted(date: .abbreviated, time: .shortened))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Text("\(formatNumber(meal.carbs ?? 0)) g")
            if units > 0 {
                Text("\(formatNumber(units)) U").foregroundStyle(.blue)
            }
            Image(systemName: "chevron.right")
                .font(.caption)
                .foregroundStyle(.tertiary)
        }
        .padding(10)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
    }
}

/// Last 12 hours: target band 70-180, lines at 70 and 250, meals and boluses as tappable markers
struct GlucoseChart: View {
    let readings: [GlucoseReading]
    let events: [LogEvent]
    let onSelect: (LogEvent) -> Void

    private struct Point: Identifiable {
        let reading: GlucoseReading
        let segment: Int
        var id: Date { reading.date }
    }

    /// The line breaks where readings are missing for more than 20 minutes,
    /// but the last point is always joined to the one before
    private var points: [Point] {
        var result: [Point] = []
        var segment = 0
        for (i, r) in readings.enumerated() {
            if i > 0 {
                let gap = r.date.timeIntervalSince(readings[i - 1].date)
                if gap > 20 * 60 && i != readings.count - 1 {
                    segment += 1
                }
            }
            result.append(Point(reading: r, segment: segment))
        }
        return result
    }

    private var yTop: Double { max(300, (readings.map(\.mgdl).max() ?? 0) + 30) }

    var body: some View {
        let end = Date()
        let start = end.addingTimeInterval(-12 * 3600)
        let meals = events.filter { $0.type == "meal" }
        let boluses = events.filter { $0.type == "bolus" }

        Chart {
            RectangleMark(xStart: .value("Time", start), xEnd: .value("Time", end),
                          yStart: .value("mg/dL", 70), yEnd: .value("mg/dL", 180))
                .foregroundStyle(.green.opacity(0.12))
            RuleMark(y: .value("mg/dL", 70))
                .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
                .foregroundStyle(.red.opacity(0.7))
            RuleMark(y: .value("mg/dL", 250))
                .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
                .foregroundStyle(.orange.opacity(0.7))

            ForEach(meals) { meal in
                RuleMark(x: .value("Time", meal.timestamp))
                    .foregroundStyle(.orange.opacity(0.35))
                PointMark(x: .value("Time", meal.timestamp), y: .value("mg/dL", yTop - 15))
                    .symbol {
                        Image(systemName: "fork.knife.circle.fill")
                            .font(.title3)
                            .foregroundStyle(.orange)
                    }
                    .annotation(position: .bottom, spacing: 2) {
                        Text("\(formatNumber(meal.carbs ?? 0)) g")
                            .font(.caption2.bold())
                            .foregroundStyle(.orange)
                    }
            }
            ForEach(boluses) { bolus in
                PointMark(x: .value("Time", bolus.timestamp), y: .value("mg/dL", 50))
                    .symbol {
                        Image(systemName: "syringe.fill")
                            .font(.caption)
                            .foregroundStyle(.blue)
                    }
                    .annotation(position: .top, spacing: 2) {
                        Text("\(formatNumber(bolus.insulin ?? 0)) U")
                            .font(.caption2.bold())
                            .foregroundStyle(.blue)
                    }
            }

            ForEach(points) { p in
                LineMark(x: .value("Time", p.reading.date), y: .value("mg/dL", p.reading.mgdl),
                         series: .value("Segment", p.segment))
                    .foregroundStyle(.gray)
                    .interpolationMethod(.monotone)
                PointMark(x: .value("Time", p.reading.date), y: .value("mg/dL", p.reading.mgdl))
                    .symbolSize(18)
                    .foregroundStyle(glucoseColor(p.reading.mgdl))
            }
        }
        .chartXScale(domain: start...end)
        .chartYScale(domain: 40...yTop)
        .chartYAxis {
            AxisMarks(values: [70, 180, 250])
        }
        .chartXAxis {
            AxisMarks(values: .stride(by: .hour, count: 2)) { _ in
                AxisGridLine()
                AxisValueLabel(format: .dateTime.hour())
            }
        }
        .chartOverlay { proxy in
            GeometryReader { geo in
                Rectangle()
                    .fill(.clear)
                    .contentShape(Rectangle())
                    .onTapGesture { location in
                        guard let frame = proxy.plotFrame else { return }
                        let x = location.x - geo[frame].origin.x
                        guard let date: Date = proxy.value(atX: x) else { return }
                        // The meal or bolus closest to the tap, within 20 minutes
                        let nearest = events.min {
                            abs($0.timestamp.timeIntervalSince(date)) < abs($1.timestamp.timeIntervalSince(date))
                        }
                        if let nearest, abs(nearest.timestamp.timeIntervalSince(date)) < 20 * 60 {
                            onSelect(nearest)
                        }
                    }
            }
        }
    }
}
