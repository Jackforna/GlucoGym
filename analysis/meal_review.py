"""
Every logged meal of one kind, with the dose taken and the dose that would have brought the glucose
back to where it started.

    python -m analysis.meal_review                       breakfasts
    python -m analysis.meal_review --kind dinner --isf 31
    python -m analysis.meal_review --out data/breakfasts.csv

THE QUESTION

Not "what dose does the calculator say", which is a model talking about itself, but: given what the
sensor actually recorded, how much insulin would have left the glucose at the end of the meal where
it was before the first bite. That is a counterfactual and it cannot be measured, only estimated,
so the arithmetic is kept as small and as visible as possible:

    dose that was needed = all the rapid insulin actually taken + (glucose at the end - at the start) / ISF

If the glucose ended 60 mg/dL higher than it started and one unit moves it 30, two units were
missing. The whole estimate rests on that one division, which is why ISF is a flag: run it again
with another value and see how much the answer moves.

"All the rapid insulin actually taken" means the meal bolus AND any correction injected before the
window closes. A correction at 14:00 for a breakfast at 11:30 is part of what that breakfast
needed; charging it elsewhere would make the meal look better dosed than it was.

WHAT MAKES A ROW UNRELIABLE, AND IT IS SAID IN THE ROW

- The window closes at the next meal, so a lunch three hours after breakfast leaves the insulin
  still working and the glucose still falling. Those rows are marked `short`.
- Sugar taken during the window means the glucose was caught on the way down: the end value is
  held up by the sugar, so the estimate understates how much the dose overshot. Marked `sugar`.
- A gap in the sensor at either end drops the meal entirely rather than interpolating over it.

The implied ratio in the last column is carbohydrates over the dose that was needed. It is the
same quantity calibration.py fits, arrived at from the opposite direction -- one meal at a time,
with no physiology in between -- so the two agreeing is worth something and the two disagreeing is
worth more.

Never a dose. An estimate of what the log says, to show a diabetologist.
"""

import argparse
import os

import numpy as np
import pandas as pd

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from data_io.dataset import load_events
from data_io.load_libre import GLUCOSE_FILE, load_libre

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERNS = {"breakfast": "breakfast|colazione", "lunch": "lunch|pranzo", "dinner": "dinner|cena"}
WINDOW_H = 6.0           # how long after the meal to look, unless the next meal comes first
SHORT_H = 4.5            # a window shorter than this is flagged: the insulin is still working
TOL_MIN = 20             # how stale a sensor reading may be to count as "the glucose at that time"
LATE_MIN = 45            # a bolus linked to the meal but later than this is a correction, not the meal bolus


def glucose_at(glucose, when, tol_min=TOL_MIN):
    past = glucose[glucose.index <= when]
    if past.empty or (when - past.index[-1]).total_seconds() / 60 > tol_min:
        return None
    return float(past.iloc[-1])


def review(events, glucose, kind, isf, window_h):
    meals = events[events["type"] == "meal"].copy()
    meals = meals[meals["name"].str.lower().str.contains(PATTERNS.get(kind, kind), na=False)]
    all_meals = events[events["type"] == "meal"]["timestamp"].sort_values()
    boluses = events[events["type"] == "bolus"]
    sugars = events[events["type"] == "sugar"]

    rows, skipped = [], []
    for _, m in meals.sort_values("timestamp").iterrows():
        t0 = m["timestamp"]
        later = all_meals[all_meals > t0]
        end = min(t0 + pd.Timedelta(hours=window_h),
                  later.iloc[0] if len(later) else t0 + pd.Timedelta(hours=window_h))
        g0, g1 = glucose_at(glucose, t0), glucose_at(glucose, end)
        if g0 is None or g1 is None:
            skipped.append((t0.strftime("%d/%m"), "no sensor reading at the start or the end"))
            continue

        window = (boluses["timestamp"] >= t0) & (boluses["timestamp"] < end)
        linked = boluses["meal_id"] == m["meal_id"]
        # A correction hours later is often logged under the meal it follows, so being linked is
        # not enough to be the meal bolus: a pre-bolus comes minutes BEFORE the meal, a correction
        # well after it. Without this a 6.5 U lunch with a 2 U correction at 17:58 reads as 8.5 U
        # of meal insulin, and the ratio the row implies is wrong by a third.
        late = linked & (boluses["timestamp"] > t0 + pd.Timedelta(minutes=LATE_MIN))
        u_meal = float(boluses[linked & ~late]["insulin_U"].fillna(0).sum())
        # Only unlinked boluses count as this meal's corrections. A pre-bolus for the NEXT meal is
        # injected minutes before it and therefore falls inside this window, but it belongs to that
        # meal and carries its meal_id: charging it here made a 5.5 U breakfast look like 10.5 U.
        free = boluses["meal_id"].isna() | (boluses["meal_id"].astype(str).str.strip() == "")
        u_extra = float(boluses[(window & ~linked & free) | late]["insulin_U"].fillna(0).sum())
        sugar_g = float(sugars[(sugars["timestamp"] >= t0)
                               & (sugars["timestamp"] < end)]["carbs_g"].fillna(0).sum())
        hours = (end - t0).total_seconds() / 3600
        taken = u_meal + u_extra
        needed = taken + (g1 - g0) / isf
        peak = glucose[(glucose.index >= t0) & (glucose.index <= end)].max()

        flags = []
        if hours < SHORT_H:
            flags.append("short")
        if sugar_g > 0:
            flags.append("sugar")
        rows.append({
            "date": t0.strftime("%d/%m"), "time": t0.strftime("%H:%M"),
            "carbs_g": round(float(m["carbs_g"] or 0), 1),
            "sugars_g": round(float(m["sugars_g"] or 0), 1),
            "protein_g": round(float(m["protein_g"] or 0), 1),
            "fat_g": round(float(m["fat_g"] or 0), 1),
            "fibre_g": round(float(m["fiber_g"] or 0), 1),
            "U_meal": round(u_meal, 1), "U_later": round(u_extra, 1), "U_taken": round(taken, 1),
            "glucose_start": round(g0), "peak": round(float(peak)), "glucose_end": round(g1),
            "change": round(g1 - g0), "hours": round(hours, 1), "sugar_g": round(sugar_g, 1),
            "U_needed": round(needed, 1), "difference": round(needed - taken, 1),
            "implied_g_per_U": round(float(m["carbs_g"]) / needed, 1)
            if needed > 0.3 and (m["carbs_g"] or 0) > 0 else None,
            "flags": " ".join(flags),
        })
    return pd.DataFrame(rows), skipped


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", default="breakfast", help="breakfast, lunch, dinner, or any name")
    p.add_argument("--isf", type=float, default=30.2,
                   help="mg/dL per unit used to turn the leftover glucose into units; "
                        "the fitted breakfast value is the default")
    p.add_argument("--window", type=float, default=WINDOW_H)
    p.add_argument("--min-carbs", type=float, default=20.0,
                   help="entries below this are listed but left out of the averages")
    p.add_argument("--libre-csv", default=os.path.join(ROOT, GLUCOSE_FILE))
    p.add_argument("--events", default=os.path.join(ROOT, "data", "events.csv"))
    p.add_argument("--full", action="store_true", help="print every column, not just the main ones")
    p.add_argument("--out")
    args = p.parse_args()

    glucose, _ = load_libre(args.libre_csv)
    events = load_events(args.events)
    t, skipped = review(events, glucose, args.kind, args.isf, args.window)
    if t.empty:
        raise SystemExit(f"No {args.kind} with a usable sensor trace.")

    print(f"\n{len(t)} {args.kind}s, ISF {args.isf} mg/dL per U, window {args.window:g} h "
          f"or until the next meal\n")
    cols = list(t.columns) if args.full else [
        "date", "time", "carbs_g", "protein_g", "fat_g", "U_meal", "U_later",
        "glucose_start", "peak", "glucose_end", "change", "U_needed", "difference",
        "implied_g_per_U", "flags"]
    print(t[cols].to_string(index=False))

    # Entries of a few grams are a coffee or a biscuit logged under the same name: they are listed
    # but kept out of the averages, where a 1.9 g "breakfast" produces a ratio of 1.3 g/U.
    real = t[t["carbs_g"] >= args.min_carbs]
    clean = real[real["flags"] == ""]
    print(f"\n--- {len(real)} of {len(t)} rows over {args.min_carbs:g} g of carbohydrate, "
          f"{len(clean)} of those unflagged ---")
    for label, sub in (("real meals", real), ("unflagged only", clean)):
        if sub.empty:
            continue
        print(f"  {label:<16} taken {sub['U_taken'].mean():.1f} U, needed "
              f"{sub['U_needed'].mean():.1f} U, difference {sub['difference'].mean():+.1f} U "
              f"(median {sub['difference'].median():+.1f})")
        ratios = sub["implied_g_per_U"].dropna()
        if len(ratios):
            print(f"  {'':<16} implied ratio: median {ratios.median():.1f} g/U, "
                  f"from {ratios.min():.1f} to {ratios.max():.1f}")
    under = (real["difference"] > 0.5).sum()
    over = (real["difference"] < -0.5).sum()
    print(f"\n  short by more than half a unit: {under}    over by more than half: {over}"
          f"    within half a unit: {len(real) - under - over}")
    n_short = (real["flags"].str.contains("short")).sum()
    if n_short:
        print(f"  {n_short} of {len(real)} windows closed early at the next meal. The insulin was "
              "still working then,\n  so those end values are higher than the real endpoint and "
              "their 'needed' is overstated.")
    for when, why in skipped:
        print(f"  skipped {when}: {why}")
    print(f"\n  Every 'needed' moves with ISF: at ISF {args.isf * 0.75:.0f} the average difference "
          f"would be {(t['U_taken'] + (t['change']) / (args.isf * 0.75) - t['U_taken']).mean():+.1f} U, "
          f"at ISF {args.isf * 1.25:.0f} it would be "
          f"{(t['U_taken'] + (t['change']) / (args.isf * 1.25) - t['U_taken']).mean():+.1f} U.")
    print("  An estimate of what the log says, to show a diabetologist. Never a dose.")

    if args.out:
        t.to_csv(args.out, index=False)
        print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
