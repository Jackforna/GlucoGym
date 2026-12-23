"""
Does the insulin sensitivity factor change with the time of day, in these data?

    python isf_by_time.py
    python isf_by_time.py --bands 0,6,11,15,20    (your own band edges, in hours)
    python isf_by_time.py --out data/isf_by_time.csv

Same least squares as finetune_residual.py, but fitted separately on each band of the day instead
of on the whole log:

    real change - CR * carbohydrates absorbed = - ISF * insulin acted

with CR held at the global value, so the only free parameter is the sensitivity of that band. Each
band is then cut in half and fitted again on each half: two halves of the SAME band, across the same
days, cannot differ because of the time of day, so what they do differ by is the error of the
method. A difference between bands means something only if it is larger than that error.

Fasting matters here and the fit cannot see it directly, so each band is also reported for the steps
with no carbohydrate on board (empty stomach) and for the rest, which is the nearest this log can
get to the question.

Not a medical result and not a dose: a number that says whether the data support a different
correction factor in the morning, and nothing more.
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
from analysis.isf_by_day import MIN_INSULIN, MIN_POINTS, fit_isf_one_day
from data_io.load_libre import GLUCOSE_FILE, load_libre

DEFAULT_BANDS = (0, 6, 11, 15, 20)       # night, dawn, morning, afternoon, evening
BAND_NAMES = {(0, 6): "night 00-06", (6, 11): "dawn 06-11", (11, 15): "morning 11-15",
              (15, 20): "afternoon 15-20", (20, 24): "evening 20-24"}


def band_rows(hours, lo, hi):
    return (hours >= lo) & (hours < hi) if lo < hi else (hours >= lo) | (hours < hi)


def half_split_noise(rows, cgm, carb_term, insulin_term, cr, isf):
    """The error of the method on this band: fit each half of its rows and compare."""
    if len(rows) < 2 * MIN_POINTS // HORIZON_STEPS or not np.isfinite(isf) or isf <= 0:
        return np.nan
    out = []
    for part in np.array_split(rows, 2):
        v, _, _ = fit_isf_one_day(part, cgm, carb_term, insulin_term, cr)
        if np.isfinite(v):
            out.append(v)
    return float(np.std(out, ddof=1) / isf) if len(out) == 2 else np.nan


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("libre_csv", nargs="?", default=GLUCOSE_FILE)
    p.add_argument("--events", default="data/events.csv")
    p.add_argument("--bands", default=",".join(str(h) for h in DEFAULT_BANDS),
                   help="band edges in hours, comma separated (the last band wraps to the first)")
    p.add_argument("--out", help="write the table to this CSV")
    args = p.parse_args()

    glucose, _ = load_libre(args.libre_csv)
    events = load_events(args.events)
    env = Gluco_env()
    table, complete = event_table(glucose, events)
    carb_term, insulin_term = physiology_terms(table, events, env)

    _, (cr, isf), n_points = fit_parameters(table, carb_term, insulin_term)
    print(f"Whole log: ISF {isf:.1f} mg/dL per U, CR {cr:.2f} mg/dL per g "
          f"({isf / cr:.0f} g per U), from {n_points} points and {len(complete)} complete days\n")

    cgm = table["cgm"].to_numpy(dtype=np.float32)
    last = len(table) - HORIZON_STEPS
    usable = table["usable"].to_numpy()[:last] & np.isfinite(cgm[:last])
    hours = (table.index.hour.to_numpy() + table.index.minute.to_numpy() / 60.0)[:last]
    edges = [int(x) for x in args.bands.split(",")]
    bands = list(zip(edges, edges[1:] + edges[:1]))

    # Carbohydrates still being absorbed at each step: the nearest thing to a full stomach
    cob = (carb_term[:, 0] > 0.05)[:last]

    out = []
    for lo, hi in bands:
        sel = band_rows(hours, lo, hi)
        rows = np.flatnonzero(usable & sel)
        value, n, strength = fit_isf_one_day(rows, cgm, carb_term, insulin_term, cr)
        noise = half_split_noise(rows, cgm, carb_term, insulin_term, cr, value)
        empty = np.flatnonzero(usable & sel & ~cob)
        full = np.flatnonzero(usable & sel & cob)
        isf_empty, n_empty, _ = fit_isf_one_day(empty, cgm, carb_term, insulin_term, cr)
        isf_full, n_full, _ = fit_isf_one_day(full, cgm, carb_term, insulin_term, cr)
        out.append({"band": BAND_NAMES.get((lo, hi), f"{lo:02d}-{hi:02d}"), "from_h": lo, "to_h": hi,
                    "ISF": value, "points": n, "insulin_strength": round(strength, 3),
                    "noise_pct": None if not np.isfinite(noise) else round(noise * 100, 1),
                    "ISF_empty_stomach": isf_empty, "points_empty": n_empty,
                    "ISF_with_food": isf_full, "points_with_food": n_full})

    t = pd.DataFrame(out)
    show = t.copy()
    for c in ("ISF", "ISF_empty_stomach", "ISF_with_food"):
        show[c] = show[c].round(1)
    print(show[["band", "ISF", "points", "insulin_strength", "noise_pct",
                "ISF_empty_stomach", "ISF_with_food"]].to_string(index=False))

    good = t["ISF"].dropna()
    if len(good) >= 2:
        spread = float(good.max() / good.min())
        noise = t["noise_pct"].dropna().mean()
        print(f"\nHighest band / lowest band: {spread:.2f}x "
              f"({good.min():.1f} to {good.max():.1f} mg/dL per U)")
        if np.isfinite(noise):
            print(f"Error of the method, from splitting each band in half: {noise:.1f}% on average, "
                  f"so about {good.mean() * noise / 100:.1f} mg/dL per U")
            if (spread - 1) * 100 < 2 * noise:
                print("VERDICT: the difference between the bands is within the noise of the fit. "
                      "These data cannot tell whether sensitivity changes with the time of day.")
            else:
                print("VERDICT: the difference between the bands is larger than the noise of the "
                      "fit. It is worth showing to the diabetologist, who decides the factors.")

    print("\nThe bands do not contain the same amount of insulin: a band where little insulin was "
          "\ngiven (low insulin_strength) says little about sensitivity, whatever number comes out."
          "\nAnd a correction given at breakfast is followed by breakfast, so what is fitted there "
          "\nis never sensitivity alone.")
    if args.out:
        t.to_csv(args.out, index=False)
        print(f"\nWritten {args.out}")


if __name__ == "__main__":
    main()
