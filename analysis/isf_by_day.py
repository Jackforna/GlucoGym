"""
Insulin sensitivity measured one day at a time, and what the watch says about it.

env.py changes the patient's sensitivity every day with a random number:

    self.daily_isf_sd = 0.10    # daily change in sensitivity (sleep, stress, activity)
    'isf_mult': float(np.clip(rng.normal(1.0, self.daily_isf_sd), 0.7, 1.3))

The comment names the three causes and then gives up on them, because the simulator has no way of
knowing them. Here they are measured instead:

    - finetune_residual.py fits ONE insulin sensitivity (ISF) on all the data at once. The same
      least squares is run here on each complete day on its own, which gives one ISF per day and
      therefore the real spread of `isf_mult`: the number that should replace the 0.10 above.
    - each day is then put next to the Garmin data of that day and of the day before, to see whether
      the days with more training, more sleep or less stress are the days with higher sensitivity.

Two warnings about what comes out, both of which belong in any write-up of these numbers:

    - a single day holds a few hundred usable points and only a handful of boluses, so each daily
      ISF is noisy. The spread measured here is therefore an UPPER bound: part of it is real
      day-to-day change, part is just the error of the fit. The script prints both the raw spread
      and an estimate of how much of it the fit error alone could explain.
    - insulin and carbohydrates are collinear in the data (a bolus is almost always followed by a
      meal), so the effect per gram is fixed to the value fitted on the whole dataset and only ISF
      is fitted per day. Fitting both on one day gives unusable numbers.

Usage:
    python isf_by_day.py
    python isf_by_day.py --out data/isf_by_day.csv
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
from glucogym.env import DT, Gluco_env
from training.finetune import event_table
from training.finetune_residual import HORIZON_STEPS, fit_parameters, physiology_terms
from data_io.load_garmin import GARMIN_DIR, GARMIN_FEATURES, load_activities, load_daily, load_sleep
from data_io.load_libre import GLUCOSE_FILE, load_libre

MIN_POINTS = 2000        # fitted points needed before a day's ISF is believable
MIN_INSULIN = 0.05       # mg/dL of insulin effect: below this the day says nothing about ISF
ENV_DAILY_ISF_SD = 0.10  # the value env.py uses today, for comparison


def fit_isf_one_day(rows, cgm, carb_term, insulin_term, cr):
    """
    ISF of a single day, with the effect per gram of carbohydrate held at the global value.

    Same least squares as fit_parameters, over every usable step of the day and every horizon:
        real change - CR * carbs_absorbed = -ISF * insulin_acted
    Returns the fitted ISF, how many points it used, and how much insulin effect those points
    contain (the weaker it is, the less the day can say about sensitivity).
    """
    change, a_ins = [], []
    for k in range(1, HORIZON_STEPS + 1):
        future = cgm[rows + k]
        ok = np.isfinite(future)
        if not ok.any():
            continue
        r = rows[ok]
        change.append(future[ok] - cgm[r] - cr * carb_term[r, k - 1])
        a_ins.append(-insulin_term[r, k - 1])
    if not change:
        return np.nan, 0, 0.0
    b = np.concatenate(change)
    a = np.concatenate(a_ins)
    strength = float(np.abs(a).mean())
    if len(b) < MIN_POINTS or strength < MIN_INSULIN:
        return np.nan, len(b), strength
    isf, *_ = np.linalg.lstsq(a[:, None], b, rcond=None)
    return float(isf[0]), len(b), strength


def fit_error_sd(rows, cgm, carb_term, insulin_term, cr, isf, n_splits=2):
    """
    How much of the spread could be the fit's own noise.

    The day is cut into `n_splits` halves and ISF is fitted on each: two halves of the SAME day
    cannot differ because of sleep or training, so what they do differ by is the error of the
    method. Returns the standard deviation of the halves around the day's own value.
    """
    if len(rows) < 2 * MIN_POINTS // HORIZON_STEPS:
        return np.nan
    out = []
    for part in np.array_split(rows, n_splits):
        v, n, strength = fit_isf_one_day(part, cgm, carb_term, insulin_term, cr)
        if np.isfinite(v):
            out.append(v)
    if len(out) < 2 or not np.isfinite(isf) or isf <= 0:
        return np.nan
    return float(np.std(out, ddof=1) / isf)


def garmin_by_day(days, folder=GARMIN_DIR):
    """One row per day with the watch values of that day, plus the training of the day before."""
    sleep, daily, acts = load_sleep(folder), load_daily(folder), load_activities(folder)
    index = pd.DatetimeIndex(days)
    out = pd.DataFrame(index=index)
    for table, cols in ((sleep, ["sleep_h", "sleep_quality"]),
                        (daily, ["stress_avg", "body_battery_low", "resting_hr", "steps_k"])):
        for c in cols:
            out[c] = table[c].reindex(index).to_numpy() if len(table) and c in table else np.nan

    # Training hours of the day itself and of the day before: exercise raises insulin sensitivity
    # for about a day, so yesterday's session is expected to show up in today's ISF
    hours = pd.Series(0.0, index=index)
    if not acts.empty:
        per_day = acts.assign(d=acts["start"].dt.normalize()).groupby("d")["minutes"].sum() / 60
        hours = per_day.reindex(index).fillna(0.0)
    out["training_h"] = hours
    out["training_h_prev"] = hours.shift(1) if len(hours) > 1 else 0.0
    yesterday = pd.DatetimeIndex([d - pd.Timedelta(days=1) for d in index])
    if not acts.empty:
        per_day = acts.assign(d=acts["start"].dt.normalize()).groupby("d")["minutes"].sum() / 60
        out["training_h_prev"] = per_day.reindex(yesterday).fillna(0.0).to_numpy()
    return out


def main():
    parser = argparse.ArgumentParser(description="Insulin sensitivity day by day, next to the Garmin data.")
    parser.add_argument("libre_csv", nargs="?", default=GLUCOSE_FILE)
    parser.add_argument("--events", default="data/events.csv")
    parser.add_argument("--garmin-folder", default=GARMIN_DIR)
    parser.add_argument("--cr", type=float, help="effect per gram: by default the one fitted on all the data")
    parser.add_argument("--out", help="save the daily table to this CSV")
    args = parser.parse_args()

    env = Gluco_env()
    glucose, _ = load_libre(args.libre_csv)
    ev = load_events(args.events)
    df, complete = event_table(glucose, ev)
    carb_term, insulin_term = physiology_terms(df, ev, env)

    fitted, (cr, isf_all), n_points = fit_parameters(df, carb_term, insulin_term)
    if args.cr is not None:
        cr = args.cr
    print(f"Whole dataset: ISF {isf_all:.1f} mg/dL per U, {cr:.2f} mg/dL per g "
          f"({isf_all / cr:.0f} g per U), from {n_points} points")
    if abs(fitted[0] - cr) > 1e-6:
        print(f"  (the raw fit wanted {fitted[0]:.2f} mg/dL per g and was clipped: the per-day "
              f"numbers inherit that choice)")

    cgm = df["cgm"].to_numpy(dtype=np.float32)
    usable = df["usable"].to_numpy()
    day_of = df.index.normalize()
    last = len(df) - HORIZON_STEPS

    rows_out = []
    for d in complete:
        rows = np.flatnonzero(usable[:last] & (day_of[:last] == d) & np.isfinite(cgm[:last]))
        isf_d, n, strength = fit_isf_one_day(rows, cgm, carb_term, insulin_term, cr)
        rows_out.append({"date": d, "isf": isf_d, "points": n, "insulin_strength": strength,
                         "split_sd": fit_error_sd(rows, cgm, carb_term, insulin_term, cr, isf_d)})
    table = pd.DataFrame(rows_out).set_index("date")
    table["isf_mult"] = table["isf"] / isf_all

    ok = table["isf"].notna()
    print(f"\nComplete days: {len(table)}, with a usable fit: {int(ok.sum())}")
    print("  date         ISF   multiplier   points")
    for d, r in table.iterrows():
        if np.isfinite(r["isf"]):
            print(f"  {d:%Y-%m-%d}  {r['isf']:5.1f}       {r['isf_mult']:4.2f}     {int(r['points']):6d}")
        else:
            why = "too few points" if r["points"] < MIN_POINTS else "almost no insulin effect"
            print(f"  {d:%Y-%m-%d}      -          -     {int(r['points']):6d}   ({why})")

    good = table[ok]
    if len(good) < 5:
        raise SystemExit("\nToo few days with a usable fit: log more complete days.")

    spread = float(good["isf_mult"].std(ddof=1))
    noise = float(np.nanmedian(good["split_sd"])) if good["split_sd"].notna().any() else np.nan
    real = np.sqrt(max(spread ** 2 - noise ** 2, 0.0)) if np.isfinite(noise) else np.nan
    print(f"\nDaily sensitivity: mean ISF {good['isf'].mean():.1f} mg/dL per U, "
          f"between {good['isf'].min():.1f} and {good['isf'].max():.1f}")
    print(f"  spread of the multiplier          {spread:.3f}")
    if np.isfinite(noise):
        print(f"  of which the fit's own error      {noise:.3f}  (two halves of the same day)")
        print(f"  left as real day-to-day change    {real:.3f}")
    print(f"  env.py uses today                 {ENV_DAILY_ISF_SD:.3f}")
    # When the fit's own error is as large as the spread between days, the spread IS the error:
    # nothing can be said about the real variability except that it is somewhere below the spread.
    measurable = np.isfinite(noise) and noise < 0.8 * spread
    if not measurable:
        print(f"  -> not measurable with these data: two halves of the same day disagree as much as\n"
              f"     two different days do, so anything between 0 and {spread:.2f} fits what we see,\n"
              f"     the {ENV_DAILY_ISF_SD:.2f} of env.py included. Leave env.py as it is.")
    else:
        verdict = ("about right" if abs(real - ENV_DAILY_ISF_SD) < 0.03
                   else "too high, the simulated patient varies more than you do"
                   if real < ENV_DAILY_ISF_SD else
                   "too low, the simulated patient is steadier than you are")
        print(f"  -> {verdict}")

    g = garmin_by_day(good.index, args.garmin_folder)
    cols = ["training_h", "training_h_prev"] + [c for c in GARMIN_FEATURES
                                                if c in g and not c.startswith("training")]
    print("\nWhat the watch says about it (+ means: more of this, higher sensitivity)")
    any_strong = False
    for c in cols:
        sub = pd.concat([g[c], good["isf_mult"]], axis=1).dropna()
        if len(sub) < 5 or sub[c].std() == 0:
            continue
        r = float(sub[c].corr(sub["isf_mult"]))
        mark = "  <--" if abs(r) >= 0.5 else ""
        any_strong = any_strong or abs(r) >= 0.5
        print(f"  {c:<18} {r:+.2f}   ({len(sub)} days){mark}")
    print(f"\nWith {int(ok.sum())} days a correlation needs to be around 0.5 before it means anything, "
          "and even then\nit is one patient, one month: it says what to look at next, not what is true.")
    if not measurable:
        print("Here it means less than that: the daily ISF values above are mostly the error of the\n"
              "fit, and a correlation computed against noise is noise. Read this block only once the\n"
              "line above says the daily change is measurable.")
    elif not any_strong:
        print("Nothing reaches that bar here, so env.py keeps its random draw for now.")

    if args.out:
        good.join(g).to_csv(args.out, float_format="%.3f")
        print(f"\nDaily table saved in {args.out}")


if __name__ == "__main__":
    main()
