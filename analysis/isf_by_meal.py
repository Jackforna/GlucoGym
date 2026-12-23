"""
Does the insulin sensitivity depend on whether you have already eaten that day, rather than on the
hour?

    python isf_by_meal.py
    python isf_by_meal.py --out data/isf_by_meal.csv

isf_by_time.py found the morning band (11-15) three times less sensitive than the evening one, and
read that as an hour-of-the-day effect. It cannot be read that way, and the log itself says why:
breakfast is at about 11:50, so in that band "first meal of the day" and "late morning" are the same
set of meals. The hour was never separated from the fast.

This separates them, with the only contrast the data allow. Every 5-minute step is labelled by
whether a meal had already been eaten THAT CALENDAR DAY, and the same least squares as
finetune_residual.py is fitted on each group with CR held global:

    real change - CR * carbohydrates absorbed = - ISF * insulin acted

Then the contrast that carries the answer: LUNCHES ONLY, split into the ones that followed a
breakfast and the ones that were the first meal of the day. Same food, same hours, different fast.
If the hour is what matters, those two are the same. If the fast is what matters, they are not.

Each group is also cut in half and refitted, so the difference between groups can be compared with
the error of the method. With a handful of days on each side the error is large; the script prints
how many days and meals each number rests on, and says when a difference is inside the noise.
"""

# On Windows torch must be imported before numpy and pandas (error WinError 1114 on c10.dll)
import torch  # noqa: F401  (imported for its side effect on Windows)

import argparse

import numpy as np
import pandas as pd

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from data_io.dataset import load_events
from glucogym.env import Gluco_env
from training.finetune import event_table
from training.finetune_residual import HORIZON_STEPS, physiology_terms
from analysis.isf_by_day import MIN_INSULIN, MIN_POINTS, fit_isf_one_day
from analysis.isf_by_time import half_split_noise
from data_io.load_libre import GLUCOSE_FILE, load_libre

MIN_MEAL_CARBS = 5.0         # below this a row is not a meal for the purpose of "have you eaten"
AFTER_MEAL_H = 5.0           # how long a meal's steps are attributed to it


def meal_table(ev):
    """The meals of the log, in order, with their rank inside their own calendar day."""
    m = ev[(ev["type"] == "meal") & (ev["carbs_g"].fillna(0) > MIN_MEAL_CARBS)].copy()
    m = m.sort_values("timestamp")
    m["day"] = m["timestamp"].dt.date
    m["order"] = m.groupby("day").cumcount() + 1
    m["hour"] = m["timestamp"].dt.hour + m["timestamp"].dt.minute / 60
    return m


def fit_group(rows, cgm, carb_term, insulin_term, cr, insulin_total):
    """ISF of a set of rows, with the strength of the insulin signal behind it."""
    if len(rows) < MIN_POINTS // HORIZON_STEPS:
        return np.nan, np.nan, len(rows)
    isf, _, _ = fit_isf_one_day(rows, cgm, carb_term, insulin_term, cr)
    return isf, insulin_total, len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("libre_csv", nargs="?", default=GLUCOSE_FILE)
    p.add_argument("--events", default="data/events.csv")
    p.add_argument("--out")
    args = p.parse_args()

    glucose, _ = load_libre(args.libre_csv)
    ev = load_events(args.events)
    env = Gluco_env()
    df, complete = event_table(glucose, ev)
    carb_term, insulin_term = physiology_terms(df, ev, env)
    cgm = df["cgm"].to_numpy(dtype=np.float32)
    from training.finetune_residual import fit_parameters
    _, (cr, isf_all), n_all = fit_parameters(df, carb_term, insulin_term)
    print(f"{len(complete)} complete days, whole log ISF {isf_all:.1f}, CR {cr:.2f}\n")

    meals = meal_table(ev)
    stamps = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df["t"])
    usable = df["usable"].to_numpy()[: len(df) - HORIZON_STEPS]
    rows_all = np.arange(len(df) - HORIZON_STEPS)[usable]

    # For every usable step: which meal is it after, and was that meal the day's first?
    at = stamps[rows_all]
    order = np.zeros(len(rows_all), dtype=int)          # 0 = no meal yet today
    name = np.array([""] * len(rows_all), dtype=object)
    for _, m in meals.iterrows():
        hit = (at >= m["timestamp"]) & (at < m["timestamp"] + pd.Timedelta(hours=AFTER_MEAL_H))
        order[hit] = int(m["order"])
        name[hit] = str(m["name"])
    strength = np.abs(insulin_term[rows_all]).sum(axis=1).mean() if len(rows_all) else np.nan

    groups = [("no meal yet today (fasting)", order == 0),
              ("after the FIRST meal of the day", order == 1),
              ("after a LATER meal", order >= 2)]
    out = []
    print("  group                              ISF    points   method error")
    for label, mask in groups:
        rows = rows_all[mask]
        v, _, n = fit_group(rows, cgm, carb_term, insulin_term, cr, strength)
        noise = half_split_noise(rows, cgm, carb_term, insulin_term, cr, v)
        print(f"  {label:33s} {v:6.1f}  {n:8d}   "
              f"{'' if not np.isfinite(noise) else f'{noise * 100:5.1f}%'}")
        out.append({"group": label, "ISF": v, "points": n, "noise": noise})

    # The contrast that answers the question: lunches only, with and without a breakfast before them.
    # Selected by NAME, not by the hour: breakfast is at about 11:50 in this log, so an hour window
    # around lunch catches the breakfasts too and the comparison collapses back into breakfast
    # against lunch, which is the very thing being separated here.
    lunches = meals[meals["name"].str.lower().str.contains("lunch|pranzo", na=False)]
    first = set(lunches[lunches["order"] == 1]["timestamp"])
    later = set(lunches[lunches["order"] >= 2]["timestamp"])
    print(f"\n  Meals named lunch: {len(later)} after an earlier meal, {len(first)} as the "
          f"first meal of the day.")
    if len(first) < 3 or len(later) < 3:
        print("  Too few on one side to fit: this contrast needs more days before it means "
              "anything.")
    else:
        for label, stamps_set in (("lunch AFTER an earlier meal", later),
                                  ("lunch as the FIRST meal", first)):
            mask = np.zeros(len(rows_all), dtype=bool)
            for ts in stamps_set:
                mask |= (at >= ts) & (at < ts + pd.Timedelta(hours=AFTER_MEAL_H))
            rows = rows_all[mask]
            v, _, n = fit_group(rows, cgm, carb_term, insulin_term, cr, strength)
            noise = half_split_noise(rows, cgm, carb_term, insulin_term, cr, v)
            print(f"  {label:33s} {v:6.1f}  {n:8d}   "
                  f"{'' if not np.isfinite(noise) else f'{noise * 100:5.1f}%'}")
            out.append({"group": label, "ISF": v, "points": n, "noise": noise})
        a = [r for r in out if r["group"] == "lunch AFTER an earlier meal"][0]
        b = [r for r in out if r["group"] == "lunch as the FIRST meal"][0]
        if np.isfinite(a["ISF"]) and np.isfinite(b["ISF"]) and a["ISF"] > 0 and b["ISF"] > 0:
            ratio = max(a["ISF"], b["ISF"]) / min(a["ISF"], b["ISF"])
            noise = np.nanmean([a["noise"], b["noise"]])
            print(f"\n  Ratio between the two: {ratio:.2f} times, against a method error of "
                  f"{noise * 100:.0f}% on the same rows.")
            if not np.isfinite(noise):
                print("  VERDICT: the error of the method could not be measured, so the ratio "
                      "cannot be judged.")
            elif ratio - 1 > 2 * noise:
                higher = "after an earlier meal" if a["ISF"] > b["ISF"] else "as the first meal"
                print(f"  VERDICT: larger than the noise, and the insulin works MORE when lunch "
                      f"comes {higher}.\n  On these data the fast explains the difference better "
                      f"than the hour does.")
            else:
                print("  VERDICT: inside the noise. These data cannot tell the two apart, which is "
                      "not the same\n  as saying they are equal: with this many days the test would "
                      "miss a real difference.")

    # And the observation that needs no model at all
    print("\n  Carbohydrates per unit actually used at lunch, which rests on no fit:")
    for label, stamps_set in (("after an earlier meal", later), ("as the first meal", first)):
        sel = meals[meals["timestamp"].isin(stamps_set)]
        tot_c = tot_u = 0.0
        for _, m in sel.iterrows():
            b = ev[(ev["type"] == "bolus") & (ev["meal_id"] == m["meal_id"])]
            if len(b):
                tot_c += float(m["carbs_g"])
                tot_u += float(b["insulin_U"].sum())
        if tot_u > 0:
            print(f"    {label:20s} n {len(sel):2d}   {tot_c / tot_u:5.1f} g per unit "
                  f"({tot_c:.0f} g, {tot_u:.1f} U)")

    print("\n  What this still cannot separate: on the days you skip breakfast you may also eat a "
          "different\n  lunch, or be out of the house, or have slept differently. The fast is the "
          "variable being\n  tested, not the only one that changes with it.")
    if args.out:
        pd.DataFrame(out).to_csv(args.out, index=False)
        print(f"\nWritten {args.out}")


if __name__ == "__main__":
    main()
