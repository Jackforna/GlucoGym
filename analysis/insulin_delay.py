"""
How often, and by how much, does the insulin already injected look late in these data?

    python insulin_delay.py
    python insulin_delay.py --after 60,90,120     (minutes after the bolus to look at)
    python insulin_delay.py --out data/insulin_delay.csv

forecast.estimate_insulin_delay() decides, at a given moment, whether the glucose that has not come
down means the insulin is MISSING or only LATE. That decision changes what the page suggests, so the
thresholds it uses (15 minutes to speak, 90 minutes at most) should come from the data rather than
from taste. This measures them.

For every bolus of at least one unit in the log, the state of the patient is rebuilt 60, 90 and 120
minutes later exactly as the monitor page rebuilds it live, and the estimator is run on it.

A number that comes out of an estimator is not yet a finding, so the script also checks whether the
estimate means anything, with the one test the data can answer: if a delay is real, the fall has
been postponed, not cancelled, so the glucose of the following two hours should drop MORE where the
estimated delay is large. If it drops the same, what the estimator is seeing is not insulin running
late but something else, most likely carbohydrates that were not written down or were underestimated,
and the thresholds should stay conservative.
"""

# On Windows torch must be imported before numpy and pandas (error WinError 1114 on c10.dll)
import torch  # noqa: F401  (imported for its side effect on Windows)

import argparse
import os

import numpy as np
import pandas as pd

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import glucogym.bolus as bolus
import glucogym.forecast as forecast
from analysis.agent_backtest import events_before, glucose_at, trend_at
from data_io.dataset import load_events
from glucogym.env import Gluco_env
from data_io.load_libre import GLUCOSE_FILE, load_libre

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_AFTER = (60, 90, 120)
MIN_DOSE = 1.0
LOOK_AHEAD_H = 2.0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("libre_csv", nargs="?", default=GLUCOSE_FILE)
    p.add_argument("--events", default=os.path.join(ROOT, "data", "events.csv"))
    p.add_argument("--after", default=",".join(str(x) for x in DEFAULT_AFTER))
    p.add_argument("--out")
    args = p.parse_args()

    settings = bolus.load_settings()
    if not all(k in settings for k in ("carb_ratio", "isf", "target")):
        raise SystemExit("Set carb ratio, ISF and target first (data/settings.json)")

    glucose, _ = load_libre(args.libre_csv)
    ev = load_events(args.events)
    env = Gluco_env()
    offsets = [float(x) for x in args.after.split(",")]

    rows = []
    for _, b in ev[(ev["type"] == "bolus") & (ev["insulin_U"] >= MIN_DOSE)].iterrows():
        for after in offsets:
            when = b["timestamp"] + pd.Timedelta(minutes=after)
            bg = glucose_at(glucose, when)
            if bg is None:
                continue
            past = events_before(ev, when)
            boluses, meals, iob = bolus.active_events(past, when.to_pydatetime(), env.insulin_peak)
            if iob < forecast.DELAY_MIN_IOB:
                continue
            history = [{"min": float((when - t).total_seconds() / 60), "mgdl": float(v)}
                       for t, v in glucose[(glucose.index <= when)
                                           & (glucose.index >= when - pd.Timedelta(minutes=90))].items()]
            state = forecast.build_state(bg, trend_at(glucose, when), boluses, meals, settings,
                                         False, env)
            delay, gain = forecast.estimate_insulin_delay(state, history)
            ahead = glucose[(glucose.index > when)
                            & (glucose.index <= when + pd.Timedelta(hours=LOOK_AHEAD_H))]
            rows.append({"bolus_time": b["timestamp"], "dose_U": float(b["insulin_U"]),
                         "name": b.get("name", ""), "after_min": after, "glucose": bg,
                         "iob_U": round(iob, 2), "delay_min": delay, "gain": round(gain, 1),
                         "change_next_2h": None if len(ahead) < 6 else float(ahead.iloc[-1] - bg),
                         "min_next_2h": None if len(ahead) < 6 else float(ahead.min())})

    t = pd.DataFrame(rows)
    if t.empty:
        raise SystemExit("No bolus with enough insulin on board and a sensor reading after it")

    print(f"{len(t)} moments measured, from {t['bolus_time'].min():%d/%m} to "
          f"{t['bolus_time'].max():%d/%m}\n")
    for after in offsets:
        sub = t[t["after_min"] == after]
        if sub.empty:
            continue
        late = sub["delay_min"] >= 15
        print(f"  {after:3.0f} min after the bolus, {len(sub):3d} moments: "
              f"delay 0 on {(sub['delay_min'] == 0).mean() * 100:4.1f}%, "
              f"15 min or more on {late.mean() * 100:4.1f}%, "
              f"median when it fires {sub.loc[late, 'delay_min'].median() if late.any() else float('nan'):5.1f} min")

    print(f"\n  all moments: delay 0 on {(t['delay_min'] == 0).mean() * 100:.1f}%, "
          f"mean {t['delay_min'].mean():.1f} min, "
          f"at the 90 min ceiling on {(t['delay_min'] >= 90).mean() * 100:.1f}%")

    # Does the estimate mean anything? A real delay postpones the fall, it does not cancel it.
    ok = t["change_next_2h"].notna()
    if ok.sum() >= 10:
        print("\n  Glucose over the next two hours, by the delay estimated at that moment:")
        bands = [(0, 1, "on time (0)"), (15, 45, "15-45 min"), (45, 90, "45-90 min"),
                 (90, 1e9, "at the ceiling (90)")]
        for lo, hi, label in bands:
            sub = t[ok & (t["delay_min"] >= lo) & (t["delay_min"] < hi)]
            if len(sub) < 5:
                print(f"    {label:22s} {len(sub):3d} moments: too few to say anything")
                continue
            print(f"    {label:22s} {len(sub):3d} moments: change {sub['change_next_2h'].mean():+6.1f} mg/dL, "
                  f"minimum reached {sub['min_next_2h'].mean():5.1f}")
        # Comparing those averages directly would be wrong, and the first version of this script
        # did exactly that. A high glucose falls more than a low one whatever the insulin is doing,
        # and the estimated delay is correlated with the glucose of the moment, so the bands above
        # differ mostly because they start from different places. The question has to be asked with
        # the starting glucose held fixed.
        sub = t[ok]
        print(f"\n  Delay against the glucose it was estimated at: correlation "
              f"{sub['delay_min'].corr(sub['glucose']):+.2f}")
        print("\n  Same comparison INSIDE each band of starting glucose:")
        for lo, hi in ((0, 140), (140, 180), (180, 250), (250, 400)):
            band = sub[(sub["glucose"] >= lo) & (sub["glucose"] < hi)]
            a = band[band["delay_min"] == 0]["change_next_2h"]
            b = band[band["delay_min"] >= 45]["change_next_2h"]
            if len(a) >= 5 and len(b) >= 5:
                print(f"    {lo:3d}-{hi:3d} mg/dL: on time {a.mean():+6.1f} (n{len(a)}), "
                      f"late {b.mean():+6.1f} (n{len(b)}), difference {b.mean() - a.mean():+6.1f}")
            else:
                print(f"    {lo:3d}-{hi:3d} mg/dL: too few moments (on time {len(a)}, late {len(b)})")

        # change over two hours = a + b * starting glucose + c * estimated delay
        X = np.column_stack([np.ones(len(sub)), sub["glucose"].to_numpy(),
                             sub["delay_min"].to_numpy()])
        y = sub["change_next_2h"].to_numpy()
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        se = np.sqrt(np.diag(np.linalg.pinv(X.T @ X) * resid.var(ddof=3)))
        print(f"\n  With the starting glucose held fixed, each minute of estimated delay is worth "
              f"{beta[2]:+.3f} mg/dL\n  over the next two hours (standard error {se[2]:.3f}), that "
              f"is {beta[2] * 60:+.1f} mg/dL per hour of delay.")
        if abs(beta[2]) <= 2 * se[2]:
            print("  VERDICT: not distinguishable from zero. Once the starting glucose is accounted "
                  "for, the\n  estimate does not predict what glucose does next, so it must NOT be "
                  "used to hold a\n  correction back. Report it, do not act on it.")
        elif beta[2] < 0:
            print("  VERDICT: where the estimator says late, glucose really does fall more, with the "
                  "starting\n  glucose accounted for. The estimate carries information.")
        else:
            print("  VERDICT: where the estimator says late, glucose falls LESS. It is seeing missing "
                  "carbohydrates,\n  not slow insulin, and holding the correction back would be the "
                  "wrong move.")

    print("\n  What this cannot separate: a glucose that does not come down because the insulin is "
          "slow,\n  and one that does not come down because the meal held more carbohydrates than "
          "the log says.\n  Both look the same from outside, and only the second gets worse if the "
          "correction is withheld.")
    if args.out:
        t.to_csv(args.out, index=False)
        print(f"\nWritten {args.out}")


if __name__ == "__main__":
    main()
