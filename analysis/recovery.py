"""
How long the glucose takes to come back to where it was before the meal, by kind of meal.

    python -m analysis.recovery
    python -m analysis.recovery --max-hours 12 --rise 20

THE QUESTION, AND WHY IT IS NOT A SIMPLE AVERAGE

CR and ISF say how far the glucose moves. They say nothing about how long it takes to come back,
and the two are not the same question: a meal can need the right amount of insulin and still sit
high for hours.

The honest measurement is blocked by the obvious thing: the next meal. A breakfast at 11:30 with
lunch at 14:00 can only be watched for two and a half hours, and if it had not come back by then
all the log records is "not yet". Throwing those meals away would keep only the ones that happened
to recover quickly and would answer the opposite of the question asked. So the ones still high
when the window closes are kept as CENSORED: known to have taken at least that long, exact value
unknown. That is what Kaplan-Meier is for, and `--detail` prints the curve.

A censored observation hides a LATE return. It can never hide an early one -- a meal that came back
in 90 minutes is visible in any window longer than 90 minutes. So the count of fast returns can be
compared between kinds with no correction at all, and that comparison is the one this module leans
on, with a binomial probability next to it.

WHAT IS MEASURED, AND WHAT IS DELIBERATELY NOT

  rise_h    meal to the highest reading in the window
  t_h       meal to the first reading back at or below the pre-meal value, after the peak
  returned  False when the window closed first: t_h is then a lower bound, not the answer

Meals under `--min-carbs` are skipped, and so are meals whose glucose never rose `--rise` above the
start: with nothing to come back from there is nothing to time. Meals where sugar was taken are
skipped too -- rescue carbohydrate holds the glucose up and would make a well-dosed meal look slow.

Time to return mixes two things that cannot be separated here: how fast the insulin works, and
whether there was enough of it. A meal that was under-dosed never comes back at all. Read it with
meal_review.py, which says how far each dose was from what the glucose actually needed.

Never a dose, and never a reason to correct earlier. An estimate of what the log says.
"""

import argparse
import os
from math import comb

import numpy as np
import pandas as pd

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from data_io.dataset import load_events
from data_io.load_libre import GLUCOSE_FILE, load_libre

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERNS = {"breakfast": "breakfast|colazione", "lunch": "lunch|pranzo", "dinner": "dinner|cena"}
KINDS = ("breakfast", "lunch", "dinner")


def measure(events, glucose, min_carbs, rise, max_hours):
    meals = events[events["type"] == "meal"].copy()
    meals["kind"] = ""
    for kind, pattern in PATTERNS.items():
        meals.loc[meals["name"].str.lower().str.contains(pattern, na=False), "kind"] = kind
    every_meal = events[events["type"] == "meal"]["timestamp"].sort_values()
    sugars = events[events["type"] == "sugar"]["timestamp"]
    last_reading = glucose.index.max()

    rows, dropped = [], {"no sensor": 0, "rescue sugar": 0, "no rise": 0}
    for _, m in meals[(meals["kind"] != "") & (meals["carbs_g"] >= min_carbs)] \
            .sort_values("timestamp").iterrows():
        t0 = m["timestamp"]
        later = every_meal[every_meal > t0]
        limit = min(t0 + pd.Timedelta(hours=max_hours), last_reading,
                    later.iloc[0] if len(later) else t0 + pd.Timedelta(hours=max_hours))
        trace = glucose[(glucose.index >= t0) & (glucose.index <= limit)]
        if len(trace) < 6:
            dropped["no sensor"] += 1
            continue
        if len(sugars[(sugars >= t0) & (sugars <= limit)]):
            dropped["rescue sugar"] += 1
            continue
        start = float(trace.iloc[0])
        top = int(np.argmax(trace.to_numpy()))
        if float(trace.iloc[top]) < start + rise:
            dropped["no rise"] += 1
            continue
        after_peak = trace.iloc[top:]
        back = after_peak[after_peak <= start]
        returned = len(back) > 0
        hours = ((back.index[0] if returned else trace.index[-1]) - t0).total_seconds() / 3600
        rows.append({
            "kind": m["kind"], "date": t0.strftime("%d/%m"), "time": t0.strftime("%H:%M"),
            "carbs_g": round(float(m["carbs_g"]), 0), "glucose_start": round(start),
            "peak": round(float(trace.iloc[top])),
            "rise_h": round((trace.index[top] - t0).total_seconds() / 3600, 1),
            "t_h": round(hours, 1), "returned": returned,
        })
    return pd.DataFrame(rows), dropped


def kaplan_meier(sub):
    """Fraction not yet back, step by step. Censored rows leave the risk set without an event."""
    curve, still_out = [], 1.0
    for u in np.sort(sub["t_h"].unique()):
        at_risk = int((sub["t_h"] >= u).sum())
        events = int(((sub["t_h"] == u) & sub["returned"]).sum())
        if at_risk:
            still_out *= 1 - events / at_risk
        curve.append((float(u), still_out))
    return curve


def returned_by(curve, hours):
    out = 1.0
    for u, v in curve:
        if u <= hours:
            out = v
    return 1 - out


def observable(sub, hours):
    """Meals whose answer by `hours` is known: back by then, or still watched at then."""
    back = int(((sub["t_h"] <= hours) & sub["returned"]).sum())
    return back, back + int((sub["t_h"] >= hours).sum())


def binomial_tail(k, n, p):
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-carbs", type=float, default=20.0)
    p.add_argument("--rise", type=float, default=15.0,
                   help="mg/dL the glucose must climb for the meal to count as an excursion")
    p.add_argument("--max-hours", type=float, default=10.0)
    p.add_argument("--against", default="breakfast", help="the kind compared against the others")
    p.add_argument("--detail", action="store_true", help="print the curve and every meal")
    p.add_argument("--libre-csv", default=os.path.join(ROOT, GLUCOSE_FILE))
    p.add_argument("--events", default=os.path.join(ROOT, "data", "events.csv"))
    args = p.parse_args()

    glucose, _ = load_libre(args.libre_csv)
    events = load_events(args.events)
    t, dropped = measure(events, glucose, args.min_carbs, args.rise, args.max_hours)
    if t.empty:
        raise SystemExit("No meal with a usable trace.")

    print(f"\n{len(t)} meals over {args.min_carbs:g} g that rose at least {args.rise:g} mg/dL, "
          f"watched up to {args.max_hours:g} h or until the next meal\n")
    print(f"{'':<10} {'n':>3} {'back':>6} {'peak at':>8}   back by (Kaplan-Meier)")
    print(f"{'':<10} {'':>3} {'':>6} {'':>8}   {'2h':>5} {'3h':>5} {'4h':>5} {'5h':>5} {'6h':>5}")
    for kind in KINDS:
        sub = t[t["kind"] == kind]
        if sub.empty:
            continue
        curve = kaplan_meier(sub)
        print(f"{kind:<10} {len(sub):>3} {str(sub['returned'].sum()) + '/' + str(len(sub)):>6} "
              f"{sub['rise_h'].median():>7.1f}h   "
              + " ".join(f"{returned_by(curve, h) * 100:>4.0f}%" for h in (2, 3, 4, 5, 6)))

    print(f"\n  The curve is only as good as the meals still being watched, and by the last few "
          f"hours\n  that is a handful: read the fast returns below instead, which need no model.\n")
    print("  Fast returns, which censoring cannot hide:")
    for hours in (2.0, 3.0, 4.0):
        line = f"    back within {hours:.0f} h:"
        for kind in KINDS:
            k, n = observable(t[t["kind"] == kind], hours)
            line += f"   {kind} {k}/{n}" if n else f"   {kind} --"
        print(line)

    this = t[t["kind"] == args.against]
    rest = t[t["kind"] != args.against]
    print(f"\n  Taking the other meals as the yardstick for {args.against}:")
    for hours in (2.0, 3.0, 4.0):
        k, n = observable(this, hours)
        rk, rn = observable(rest, hours)
        if not n or not rn:
            continue
        rate = rk / rn
        print(f"    within {hours:.0f} h: {args.against} {k}/{n}, the others {rate * 100:.0f}%"
              f"  ->  that few would happen by chance with probability "
              f"{binomial_tail(k, n, rate):.3f}")

    print(f"\n  peak reached at:    "
          + ",  ".join(f"{k} {t[t['kind'] == k]['rise_h'].median():.1f} h" for k in KINDS
                       if not t[t['kind'] == k].empty))
    print(f"  fastest return seen:"
          + ",  ".join(f" {k} {t[(t['kind'] == k) & t['returned']]['t_h'].min():.1f} h"
                       for k in KINDS if ((t["kind"] == k) & t["returned"]).any()))
    for why, n in dropped.items():
        if n:
            print(f"  skipped {n} for: {why}")

    if args.detail:
        print()
        for kind in KINDS:
            sub = t[t["kind"] == kind]
            if sub.empty:
                continue
            print(f"  {kind}: " + "  ".join(
                f"{u:.1f}h->{v * 100:.0f}% out" for u, v in kaplan_meier(sub)))
        print("\n" + t.sort_values(["kind", "t_h"]).to_string(index=False))
    print("\n  Never a dose, and never a reason to correct earlier. "
          "An estimate of what the log says.")


if __name__ == "__main__":
    main()
