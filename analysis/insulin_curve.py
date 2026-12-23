"""
How fast does the rapid insulin actually act, in these data?

    python insulin_curve.py
    python insulin_curve.py --peaks 60,75,90,105,120 --durations 300,360,420,480
    python insulin_curve.py --out data/insulin_curve.csv

`env.py` uses the curve of the open-source artificial pancreas systems with peak at 75 minutes and
effect over after 360, and every other number in the project rests on it: insulin on board, the
forecast of forecast.py, what the agent sees, and the dose the bolus calculator subtracts. If that
curve is faster than the real one, two hours after a correction the model believes the insulin is
nearly spent while it is still working, and every dose computed on top of it is too large.

The curve is not assumed here, it is fitted. For each pair (peak, duration) the physiology terms are
rebuilt and ISF and CR are fitted by least squares exactly as finetune_residual.py does; what is
compared between pairs is the residual, that is the part of the glucose change that the physiology
cannot explain. The pair with the smallest residual is the one that describes these data best.

Two honest limits, printed with the result:

    - The residual surface is usually flat. A pair that wins by half a percent has not won.
    - Insulin and meals almost always happen together in a hand-kept log, so part of what is
      attributed to a slower insulin could be a slower meal. The fit cannot separate them.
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
from training.finetune_residual import HORIZON_STEPS, fit_parameters, physiology_terms
from data_io.load_libre import GLUCOSE_FILE, load_libre

DEFAULT_PEAKS = (55, 65, 75, 90, 105, 120, 140)
DEFAULT_DURATIONS = (300, 360, 420, 480, 540)


def residual(df, carb_term, insulin_term):
    """Root mean square of what CR and ISF cannot explain, over every step and every horizon."""
    cgm = df["cgm"].to_numpy(dtype=np.float32)
    rows = np.arange(len(df) - HORIZON_STEPS)
    usable = df["usable"].to_numpy()[: len(rows)] & np.isfinite(cgm[: len(rows)])
    rows = rows[usable]
    _, (cr, isf), _ = fit_parameters(df, carb_term, insulin_term)
    errors = []
    for k in range(1, HORIZON_STEPS + 1):
        future = cgm[rows + k]
        ok = np.isfinite(future)
        if not ok.any():
            continue
        r = rows[ok]
        errors.append(future[ok] - cgm[r] - cr * carb_term[r, k - 1] + isf * insulin_term[r, k - 1])
    e = np.concatenate(errors)
    return float(np.sqrt(np.mean(e ** 2))), float(isf), float(cr), len(e)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("libre_csv", nargs="?", default=GLUCOSE_FILE)
    p.add_argument("--events", default="data/events.csv")
    p.add_argument("--peaks", default=",".join(str(x) for x in DEFAULT_PEAKS))
    p.add_argument("--durations", default=",".join(str(x) for x in DEFAULT_DURATIONS))
    p.add_argument("--out", help="write the whole grid to this CSV")
    args = p.parse_args()

    glucose, _ = load_libre(args.libre_csv)
    ev = load_events(args.events)
    df, complete = event_table(glucose, ev)
    print(f"{len(complete)} complete days\n")

    peaks = [float(x) for x in args.peaks.split(",")]
    durations = [float(x) for x in args.durations.split(",")]
    rows = []
    for duration in durations:
        for peak in peaks:
            if peak >= duration / 2:       # the curve is not defined when the peak is that late
                continue
            env = Gluco_env()
            env.insulin_peak = peak
            env.insulin_duration = duration
            carb_term, insulin_term = physiology_terms(df, ev, env)
            rms, isf, cr, n = residual(df, carb_term, insulin_term)
            rows.append({"peak_min": peak, "duration_min": duration, "rms_mgdl": rms,
                         "ISF": isf, "CR": cr, "points": n})
            print(f"  peak {peak:5.0f}  duration {duration:5.0f}   residual {rms:6.3f} mg/dL   "
                  f"ISF {isf:5.1f}   CR {cr:4.2f}")

    t = pd.DataFrame(rows).sort_values("rms_mgdl").reset_index(drop=True)
    best, default = t.iloc[0], t[(t.peak_min == 75) & (t.duration_min == 360)]
    print(f"\nBest: peak {best.peak_min:.0f} min, duration {best.duration_min:.0f} min "
          f"(residual {best.rms_mgdl:.3f}, ISF {best.ISF:.1f}, CR {best.CR:.2f})")
    if len(default):
        d = default.iloc[0]
        gain = (d.rms_mgdl - best.rms_mgdl) / d.rms_mgdl * 100
        print(f"env.py today: peak 75, duration 360 (residual {d.rms_mgdl:.3f})"
              f"  ->  the best pair explains {gain:.2f}% more")
        if gain < 1.0:
            print("VERDICT: under one per cent. The data do not choose between these curves: "
                  "whatever wins here, it wins by nothing.")
        else:
            print("VERDICT: the difference is worth looking at, but see the two limits below "
                  "before changing env.py.")
        for col, value in (("peak_min", 75.0), ("duration_min", 360.0)):
            other = "duration_min" if col == "peak_min" else "peak_min"
            line = t[t[other] == (360.0 if other == "duration_min" else 75.0)].sort_values(col)
            if len(line) > 2:
                print(f"\n  residual along {col} (other held at the default):")
                for _, r in line.iterrows():
                    print(f"    {r[col]:5.0f} -> {r.rms_mgdl:6.3f}")

    print("\nTwo limits: the residual surface is usually flat, so a pair that wins by half a per "
          "cent\nhas not won; and insulin and meals almost always happen together in this log, so "
          "part of\nwhat looks like slower insulin could be slower food. The fit cannot separate "
          "them.")
    if args.out:
        t.to_csv(args.out, index=False)
        print(f"\nWritten {args.out}")


if __name__ == "__main__":
    main()
