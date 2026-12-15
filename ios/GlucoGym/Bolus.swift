import Foundation

enum Insulin {
    /// Fraction of a bolus still to act `minutes` after the injection.
    /// Same exponential model as insulin_on_board in env.py: peak after `peak` minutes, over after `duration`.
    static func onBoard(minutes: Double, peak: Double = 75, duration: Double = 360) -> Double {
        let t = min(max(minutes, 0), duration)
        let tau = peak * (1 - peak / duration) / (1 - 2 * peak / duration)
        let a = 2 * tau / duration
        let s = 1 / (1 - a + (1 + a) * exp(-duration / tau))
        return 1 - s * (1 - a) * ((t * t / (tau * duration * (1 - a)) - t / tau - 1) * exp(-t / tau) + 1)
    }
}

struct BolusSettings {
    var carbRatio: Double       // grams of carbohydrates covered by 1 U
    var isf: Double             // mg/dL lowered by 1 U
    var target: Double          // mg/dL

    var isComplete: Bool { carbRatio > 0 && isf > 0 && target > 0 }
}

struct BolusAdvice {
    let mealUnits: Double
    let correctionUnits: Double
    let insulinOnBoard: Double
    let rawUnits: Double
    let dose: Double
    /// Fat-protein units (Warsaw method): a delayed rise like ~10 g of carbs each, 3-5 hours later
    let fpu: Double
}

/// Standard bolus calculator, the method used by clinical bolus calculators:
/// meal insulin + correction - insulin on board, rounded down to half units (pens).
enum BolusCalculator {
    static let step = 0.5

    static func standard(carbs: Double, protein: Double, fat: Double, glucose: Double,
                         insulinOnBoard iob: Double, settings s: BolusSettings) -> BolusAdvice {
        let meal = carbs / s.carbRatio
        let correction = (glucose - s.target) / s.isf
        let raw = meal + correction - iob
        let dose = glucose < 70 ? 0 : max(0, (raw / step).rounded(.down) * step)
        return BolusAdvice(mealUnits: meal, correctionUnits: correction, insulinOnBoard: iob,
                           rawUnits: raw, dose: dose, fpu: (4 * protein + 9 * fat) / 100)
    }
}

/// Numbers typed by the user: accepts both "12,5" and "12.5"; empty means no value
func parseNumber(_ text: String) -> Double? {
    Double(text.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: ",", with: "."))
}

func formatNumber(_ value: Double?, digits: Int = 1) -> String {
    guard let value else { return "" }
    return value.formatted(.number.precision(.fractionLength(0...digits)))
}
