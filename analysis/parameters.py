"""
CR and ISF fitted from the log itself, by meal, by hour, and by whether it is the first meal.

    python -m analysis.parameters
    python -m analysis.parameters --window 5 --out data/parameters.csv

One carbohydrate ratio for the whole day cannot be right here. The ratios that actually worked,
counted straight off the log as grams eaten over units injected, are 9.1 g/U at breakfast, 15.6 at
dinner and 20.6 at lunch: a spread of 2.3 times. A single global CR of about 20 is the lunch ratio,
and applying it at breakfast asks for half the insulin that fifteen breakfasts have needed.

That raw ratio is not the parameter, though. It is what was injected, not what was needed, so a meal
that ended at 220 mg/dL still reports the ratio of the dose that failed. This script fits the
parameters properly instead, with the same least squares the rest of the project uses:

    real change = CR * carbohydrates absorbed - ISF * insulin acted

fitted over every usable 5-minute step and every forecast horizon, so the whole shape of each curve
carries weight and a dose that undershot shows up as a smaller fitted CR rather than being taken at
face value. Unlike isf_by_time.py, which holds CR at the global value and frees only ISF, here BOTH
are free in each group: that is the point, since the question is whether the ratio itself moves.

The yardstick for every number is the same one isf_by_time.py uses, and it is what makes the
difference between a result and a story: each group is cut in half and fitted again on each half.
Two halves of the SAME group cannot differ because of the meal or the hour, so what they differ by
is the error of the method. A gap between groups counts only when it is larger than that.

THE FIRST-MEAL QUESTION

Asked directly, as its own comparison: lunches eaten after breakfast against lunches eaten as the
first meal of the day. An earlier attempt at this, isf_by_meal.py, found a ratio of 1.16 against a
noise of 25% and could not call it. This one fits both parameters instead of one, over the meal
windows rather than whole bands, so it is a sharper instrument on the same question -- which does
not promise it will find anything. If the two groups sit inside each other's noise, that is the
answer and it is printed as such.

Not a prescription. These are the numbers this log supports, for a diabetologist to look at.
"""

# On Windows torch must be imported before numpy and pandas (error WinError 1114 on c10.dll)
import torch  # noqa: F401  (imported for its side effect on Windows)

import argparse

import numpy as np
import pandas as pd

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from analysis.isf_by_day import MIN_POINTS
from analysis.isf_by_time import DEFAULT_BANDS, BAND_NAMES, band_rows
from data_io.dataset import load_events
from data_io.load_libre import GLUCOSE_FILE, load_libre
from glucogym.env import Gluco_env
from training.finetune import event_table
from training.finetune_residual import HORIZON_STEPS, fit_parameters, physiology_terms

WINDOW_H = 5.0           # hours after a meal that still belong to it
KINDS = {"breakfast": "breakfast|colazione", "lunch": "lunch|pranzo", "dinner": "dinner|cena"}
# A fitted value outside these is the fit failing, not the body: say so rather than print it
CR_SANE = (0.5, 12.0)    # mg/dL per gram
ISF_SANE = (3.0, 150.0)  # mg/dL per unit


def fit_both(rows, cgm, carb_term, insulin_term):
    """
    CR and ISF together on an arbitrary subset of steps.

    fit_parameters does this for the whole log and fit_isf_one_day does ISF alone on a subset;
    this is the missing combination, and the same normal equations as both.
    """
    change, a_carb, a_ins = [], [], []
    for k in range(1, HORIZON_STEPS + 1):
        future = cgm[rows + k]
        ok = np.isfinite(future)
        if not ok.any():
            continue
        r = rows[ok]
        change.append(future[ok] - cgm[r])
        a_carb.append(carb_term[r, k - 1])
        a_ins.append(-insulin_term[r, k - 1])
    if not change:
        return np.nan, np.nan, 0
    b = np.concatenate(change)
    A = np.stack([np.concatenate(a_carb), np.concatenate(a_ins)], axis=1)
    if len(b) < 50 or np.linalg.matrix_rank(A) < 2:
        return np.nan, np.nan, len(b)
    (cr, isf), *_ = np.linalg.lstsq(A, b, rcond=None)
    return float(cr), float(isf), len(b)


def half_noise(rows, cgm, carb_term, insulin_term):
    """The method's own error on this group: fit each half and compare. Returned as a fraction."""
    if len(rows) < 2 * MIN_POINTS // HORIZON_STEPS:
        return np.nan, np.nan
    halves = [fit_both(part, cgm, carb_term, insulin_term) for part in np.array_split(rows, 2)]
    crs = [h[0] for h in halves if np.isfinite(h[0]) and h[0] > 0]
    isfs = [h[1] for h in halves if np.isfinite(h[1]) and h[1] > 0]
    cr_n = float(np.std(crs, ddof=1) / np.mean(crs)) if len(crs) == 2 else np.nan
    isf_n = float(np.std(isfs, ddof=1) / np.mean(isfs)) if len(isfs) == 2 else np.nan
    return cr_n, isf_n


def windows(index, starts, stops, last):
    """A boolean mask over the steps covered by the given meal windows."""
    sel = np.zeros(last, dtype=bool)
    for t0, t1 in zip(starts, stops):
        a, b = index.searchsorted(t0), index.searchsorted(t1)
        if a < last:
            sel[a:min(b, last)] = True
    return sel


def meal_windows(meals, index, last, window_h):
    """Each meal owns the steps from itself to `window_h` later, or to the next meal if sooner."""
    t = meals["timestamp"].sort_values().to_numpy()
    stops = []
    for i, start in enumerate(t):
        end = start + np.timedelta64(int(window_h * 60), "m")
        if i + 1 < len(t):
            end = min(end, t[i + 1])
        stops.append(end)
    return t, np.array(stops)


def describe(label, rows, cgm, carb_term, insulin_term, extra=""):
    cr, isf, n = fit_both(rows, cgm, carb_term, insulin_term)
    cr_n, isf_n = half_noise(rows, cgm, carb_term, insulin_term)
    sane = (np.isfinite(cr) and CR_SANE[0] <= cr <= CR_SANE[1]
            and np.isfinite(isf) and ISF_SANE[0] <= isf <= ISF_SANE[1])
    return {"group": label, "detail": extra, "CR_mgdl_per_g": cr, "ISF_mgdl_per_U": isf,
            "g_per_U": isf / cr if sane else np.nan, "points": n,
            "CR_noise_pct": None if not np.isfinite(cr_n) else round(cr_n * 100, 1),
            "ISF_noise_pct": None if not np.isfinite(isf_n) else round(isf_n * 100, 1),
            "usable": sane, "rows": len(rows)}


def show(title, out):
    print(f"\n=== {title} ===")
    print(f"  {'group':<26} {'g per U':>8} {'ISF':>7} {'CR':>6} {'noise CR':>9} {'noise ISF':>9}"
          f" {'points':>8}")
    for r in out:
        if not r["usable"]:
            print(f"  {r['group']:<26} {'not fitted':>8}   ({r['rows']} steps, "
                  f"{r['points']} points: too few or the fit ran outside what a body does)")
            continue
        cn = "n/a" if r["CR_noise_pct"] is None else f"{r['CR_noise_pct']:.0f}%"
        inn = "n/a" if r["ISF_noise_pct"] is None else f"{r['ISF_noise_pct']:.0f}%"
        print(f"  {r['group']:<26} {r['g_per_U']:8.1f} {r['ISF_mgdl_per_U']:7.1f}"
              f" {r['CR_mgdl_per_g']:6.2f} {cn:>9} {inn:>9} {r['points']:8d}")


def compare(a, b, what):
    """Two groups against the noise of each. Prints the verdict and returns whether it is real."""
    if not (a["usable"] and b["usable"]):
        print(f"  {what}: one of the two could not be fitted, so there is nothing to compare.")
        return False
    ratio = a["g_per_U"] / b["g_per_U"]
    noises = [n for n in (a["CR_noise_pct"], b["CR_noise_pct"]) if n is not None]
    noise = max(noises) / 100 if noises else np.nan
    print(f"  {what}")
    print(f"    {a['group']}: {a['g_per_U']:.1f} g/U (ISF {a['ISF_mgdl_per_U']:.1f}), "
          f"{a['points']} points")
    print(f"    {b['group']}: {b['g_per_U']:.1f} g/U (ISF {b['ISF_mgdl_per_U']:.1f}), "
          f"{b['points']} points")
    gap = abs(ratio - 1)
    if not np.isfinite(noise):
        print(f"    ratio {ratio:.2f}x, but neither group has enough points to measure the method's")
        print("    own error, so the gap cannot be told apart from noise.")
        return False
    if gap > noise:
        print(f"    ratio {ratio:.2f}x against a method error of {noise * 100:.0f}%: "
              "larger than the noise.")
        return True
    print(f"    ratio {ratio:.2f}x against a method error of {noise * 100:.0f}%: "
          "inside the noise, so this log does not support a difference.")
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("libre_csv", nargs="?", default=GLUCOSE_FILE)
    p.add_argument("--events", default="data/events.csv")
    p.add_argument("--window", type=float, default=WINDOW_H,
                   help="hours after a meal that count as that meal's")
    p.add_argument("--out", help="write the table to this CSV")
    args = p.parse_args()

    glucose, _ = load_libre(args.libre_csv)
    events = load_events(args.events)
    env = Gluco_env()
    table, complete = event_table(glucose, events)
    carb_term, insulin_term = physiology_terms(table, events, env)

    _, (cr0, isf0), n0 = fit_parameters(table, carb_term, insulin_term)
    print(f"Whole log: CR {cr0:.2f} mg/dL per g ({isf0 / cr0:.1f} g per U), "
          f"ISF {isf0:.1f} mg/dL per U, from {n0} points and {len(complete)} complete days")

    cgm = table["cgm"].to_numpy(dtype=np.float32)
    last = len(table) - HORIZON_STEPS
    usable = table["usable"].to_numpy()[:last] & np.isfinite(cgm[:last])
    index = table.index

    meals = events[events["type"] == "meal"].copy()
    meals["kind"] = ""
    for kind, pattern in KINDS.items():
        meals.loc[meals["name"].str.lower().str.contains(pattern, na=False), "kind"] = kind
    meals["day"] = meals["timestamp"].dt.date
    first = meals.sort_values("timestamp").groupby("day")["timestamp"].first()
    meals["is_first"] = meals["timestamp"].isin(first.to_numpy())
    starts, stops = meal_windows(meals, index, last, args.window)
    meals = meals.sort_values("timestamp").reset_index(drop=True)
    meals["win_start"], meals["win_stop"] = starts, stops

    def rows_for(mask):
        sub = meals[mask]
        if sub.empty:
            return np.array([], dtype=int)
        sel = windows(index, sub["win_start"], sub["win_stop"], last)
        return np.flatnonzero(usable & sel)

    # --- by meal -----------------------------------------------------------
    by_meal = [describe(f"{kind} ({(meals['kind'] == kind).sum()} meals)",
                        rows_for(meals["kind"] == kind), cgm, carb_term, insulin_term)
               for kind in KINDS]
    show(f"fitted per meal, {args.window:g} h after each", by_meal)

    # --- by hour -----------------------------------------------------------
    hours = (index.hour.to_numpy() + index.minute.to_numpy() / 60.0)[:last]
    edges = list(DEFAULT_BANDS)
    by_band = [describe(BAND_NAMES.get((lo, hi), f"{lo:02d}-{hi:02d}"),
                        np.flatnonzero(usable & band_rows(hours, lo, hi)),
                        cgm, carb_term, insulin_term)
               for lo, hi in zip(edges, edges[1:] + edges[:1])]
    show("fitted per hour of the day, every step", by_band)

    # --- first meal or not -------------------------------------------------
    n_first, n_later = meals["is_first"].sum(), (~meals["is_first"]).sum()
    by_order = [describe(f"first meal of the day ({n_first})", rows_for(meals["is_first"]),
                         cgm, carb_term, insulin_term),
                describe(f"after an earlier meal ({n_later})", rows_for(~meals["is_first"]),
                         cgm, carb_term, insulin_term)]
    show("fitted by whether it is the first meal", by_order)

    # --- the question asked: lunch with and without breakfast --------------
    is_lunch = meals["kind"] == "lunch"
    after = is_lunch & ~meals["is_first"]
    alone = is_lunch & meals["is_first"]
    lunches = [describe(f"lunch after breakfast ({after.sum()})", rows_for(after),
                        cgm, carb_term, insulin_term),
               describe(f"lunch as first meal ({alone.sum()})", rows_for(alone),
                        cgm, carb_term, insulin_term)]
    show("the first-meal question, on lunches only", lunches)

    print("\n--- what the log supports ---")
    real = []
    if compare(by_order[0], by_order[1], "first meal against a later one, over every meal:"):
        real.append("whether it is the first meal")
    print()
    if compare(lunches[0], lunches[1], "lunch after breakfast against lunch as the first meal:"):
        real.append("breakfast before lunch")

    usable_meals = [r for r in by_meal if r["usable"]]
    if len(usable_meals) >= 2:
        lo = min(usable_meals, key=lambda r: r["g_per_U"])
        hi = max(usable_meals, key=lambda r: r["g_per_U"])
        noises = [r["CR_noise_pct"] for r in (lo, hi) if r["CR_noise_pct"] is not None]
        spread = hi["g_per_U"] / lo["g_per_U"]
        print(f"\n  widest gap between meals: {lo['group'].split()[0]} {lo['g_per_U']:.1f} g/U "
              f"against {hi['group'].split()[0]} {hi['g_per_U']:.1f} g/U, {spread:.2f}x"
              + (f", method error up to {max(noises):.0f}%" if noises else ""))
        if noises and spread - 1 > max(noises) / 100:
            real.append("which meal it is")

    print()
    if real:
        print("  Fit a separate ratio by: " + ", ".join(real) + ".")
        print("  Everything else in this run sits inside the method's own error.")
    else:
        print("  Nothing here beats the method's own error. The log is still too short to split the")
        print("  parameters, and the honest move is to keep the global values until it grows.")

    rows = by_meal + by_band + by_order + lunches
    if args.out:
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"\nTable written to {args.out}")


if __name__ == "__main__":
    main()
