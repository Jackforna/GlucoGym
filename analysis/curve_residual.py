"""
Which Garmin variable explains where the predicted curve goes wrong.

    python -m analysis.curve_residual
    python -m analysis.curve_residual --hours 6 --grid 15 --permutations 500

The forecast is glucose(t+k) = glucose(t) + physiology(t,k) + LSTM correction(t,k), and the
physiology knows only carbohydrates and insulin. Exercise enters at one point, EXERCISE_BOOST in
forecast.py, as a 20% rise in ISF when a checkbox is ticked: a number chosen by hand that was never
measured on this log.

On 22 December the gap was visible. With the real doses the physiology predicted 262 at the peak
against a real 260, almost exact, but 246 at 17:20 against a real 229: the rise was right and the
DESCENT was far too slow. So the question is not "does exercise matter", it is which variable, if
any, explains the descent error -- and the answer has to survive the control that killed the
insulin-delay estimate, where a verdict from marginal means reversed once the starting glucose was
held constant.

WHAT IS MEASURED

For every logged meal the physiology is run forward with the dose actually taken, and compared with
what the sensor really recorded over the same hours. Two errors come out of each meal:

    descent_err = (real change over the second half) - (predicted change over the second half)
    end_err     = real glucose at the end - predicted glucose at the end

The second half runs from DESCENT_FROM_MIN to the end of the window, which is where the insulin
dominates and the fall happens. An earlier version anchored it on the PREDICTED PEAK instead, and
that was a mistake worth recording: on a well-dosed meal the physiology rightly predicts a flat or
falling curve with no peak to anchor to, so the filter threw away 47 meals out of 67 and kept the
10 worst-dosed ones. A fixed hour keeps 57 and asks the same question.

Negative means reality fell further than the model expected, which is the 22 December case.

Each error is then regressed on one Garmin variable at a time, always holding the starting glucose,
the dose and the carbohydrates constant, because all three move the descent on their own and all
three correlate with how active a day was. The coefficient is reported against two yardsticks: its
own standard error, and a permutation test that shuffles the Garmin variable across meals a few
hundred times and records how large a coefficient pure chance produces with this many meals. A
variable counts only if it beats both, and only if there are enough meals to fit on at all --
MIN_MEALS below, because a fit with a handful of degrees of freedom describes the sample and not
the body, however convincing its t ratio looks.

A warning stated in advance, so it is not mistaken for a finding afterwards: with twenty complete
days there is a real chance that every effect lands inside the noise, exactly as the insulin delay
did. If that happens this script says so.
"""

import argparse
import os

import numpy as np
import pandas as pd

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import glucogym.bolus as bolus
import glucogym.forecast as forecast
from analysis.agent_backtest import events_before, glucose_at, meal_parts, trend_at
from data_io.dataset import load_events
from data_io.load_garmin import GARMIN_FEATURES, garmin_features
from data_io.load_libre import GLUCOSE_FILE, load_libre
from glucogym.env import Gluco_env

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTROLS = ["glucose", "dose_U", "carbs_g"]
DESCENT_FROM_MIN = 120   # the second half of the window starts here, where insulin dominates
GRID_MIN = 15        # minutes between the instants a meal is scored on
MIN_MEALS = 30       # below this, with 4 predictors, a coefficient is overfitting and is not read


def residual_table(ev, glucose, settings, hours, grid_min=GRID_MIN):
    """
    One row per meal: the two descent errors, the controls, and that day's Garmin values.

    Scored every `grid_min` minutes, not every 5. The sensor writes a value every 5 minutes most of
    the time but not always, and on a 5-minute grid a single missing reading throws the whole meal
    away: that left 10 meals out of 67, too few to fit anything on. A descent that takes hours is
    measured just as well a quarter of an hour at a time, and that keeps 57.
    """
    horizon = hours * 60
    env_peak = Gluco_env().insulin_peak
    rows = []

    for _, m in ev[ev["type"] == "meal"].iterrows():
        when = m["timestamp"]
        bg = glucose_at(glucose, when)
        if bg is None:
            continue
        meal = {c: float(m[c]) if not pd.isna(m[c]) else 0.0
                for c in ("carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g")}
        dose = float(ev[(ev["type"] == "bolus") & (ev["meal_id"] == m["meal_id"])]["insulin_U"].sum())
        past = events_before(ev, when)
        boluses, meals, iob = bolus.active_events(past, when.to_pydatetime(), env_peak)
        trend = trend_at(glucose, when)

        state = forecast.build_state(bg, trend, boluses, meals, settings)
        points = forecast.curve(state, dose, 0.0, meal_parts(meal), horizon=horizon)
        keep = [p for p in points if p["min"] % grid_min == 0]
        pred = pd.Series([p["mgdl"] for p in keep],
                         index=[when + pd.Timedelta(minutes=p["min"]) for p in keep])

        # The real curve on the same instants. A meal is dropped if the sensor missed any of them,
        # so that an error is never computed against an interpolation of a gap.
        real = pd.Series({t: glucose_at(glucose, t, max_gap_min=grid_min) for t in pred.index})
        if real.isna().any():
            continue

        mid = when + pd.Timedelta(minutes=DESCENT_FROM_MIN)
        if mid not in pred.index:
            continue
        peak_at = pred.idxmax()

        rows.append({
            "date": when.strftime("%Y-%m-%d"), "time": when.strftime("%H:%M"), "meal": m["name"],
            "timestamp": when,
            "glucose": bg, "dose_U": dose, "carbs_g": meal["carbs_g"], "iob_U": round(iob, 2),
            "pred_peak": round(pred.max(), 1), "real_peak": round(real.max(), 1),
            "peak_err": round(real.loc[peak_at] - pred.loc[peak_at], 1),
            "descent_err": round((real.iloc[-1] - real.loc[mid])
                                 - (pred.iloc[-1] - pred.loc[mid]), 1),
            "end_err": round(real.iloc[-1] - pred.iloc[-1], 1),
        })

    t = pd.DataFrame(rows)
    if t.empty:
        return t
    g = garmin_features(pd.DatetimeIndex(t["timestamp"]))
    for c in GARMIN_FEATURES:
        t[c] = g[c].to_numpy()
    return t


def fit(y, X):
    """Least squares with an intercept. Returns the coefficients and their standard errors."""
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    dof = len(y) - A.shape[1]
    if dof <= 0:
        return beta, np.full(len(beta), np.nan)
    s2 = resid @ resid / dof
    cov = s2 * np.linalg.pinv(A.T @ A)
    return beta, np.sqrt(np.clip(np.diag(cov), 0, None))


def one_variable(t, target, name, permutations, rng):
    """The variable's coefficient with the controls held constant, against noise of the same size."""
    y = t[target].to_numpy(float)
    ctrl = t[CONTROLS].to_numpy(float)
    x = t[name].to_numpy(float)
    if np.allclose(x, x[0]):
        return None
    beta, se = fit(y, np.column_stack([ctrl, x]))
    coef, err = beta[-1], se[-1]

    # What a coefficient of this size looks like when the variable carries no information at all
    null = np.empty(permutations)
    for i in range(permutations):
        b, _ = fit(y, np.column_stack([ctrl, rng.permutation(x)]))
        null[i] = b[-1]
    cut = np.percentile(np.abs(null), 95)
    return {"variable": name, "coef": coef, "se": err, "t": coef / err if err else np.nan,
            "noise_95": cut, "beats_noise": abs(coef) > cut and abs(coef) > 2 * abs(err),
            # how much of the error the variable spans across its real range, in mg/dL
            "span_mgdl": coef * (np.percentile(x, 90) - np.percentile(x, 10))}


def report(t, target, permutations, seed):
    rng = np.random.default_rng(seed)
    y = t[target]
    print(f"\n=== {target} · {len(t)} meals ===")
    print(f"  mean {y.mean():+.1f} mg/dL   median {y.median():+.1f}   sd {y.std():.1f}"
          f"   range {y.min():+.0f} to {y.max():+.0f}")
    print(f"  reality fell further than predicted on {(y < 0).mean() * 100:.0f}% of the meals")

    base, base_se = fit(y.to_numpy(float), t[CONTROLS].to_numpy(float))
    print("  with the controls alone: " + "  ".join(
        f"{c} {base[i + 1]:+.3f}+-{base_se[i + 1]:.3f}" for i, c in enumerate(CONTROLS)))

    results = {v: one_variable(t, target, v, permutations, rng) for v in GARMIN_FEATURES}
    flat = [v for v, r in results.items() if r is None]
    if flat:
        print(f"  no variation across these meals, so nothing to fit: {', '.join(flat)}")
    out = [r for r in results.values() if r]
    out.sort(key=lambda r: -abs(r["t"]) if np.isfinite(r["t"]) else 0)
    print(f"\n  {'variable':<18} {'coefficient':>18}  {'t':>6}  {'noise 95%':>9}  {'spans':>9}")
    for r in out:
        mark = "  <-- beats the noise" if r["beats_noise"] else ""
        print(f"  {r['variable']:<18} {r['coef']:+9.3f} +- {r['se']:<6.3f} {r['t']:+6.2f}"
              f"  {r['noise_95']:9.3f}  {r['span_mgdl']:+8.1f}{mark}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--libre-csv", default=os.path.join(ROOT, GLUCOSE_FILE))
    p.add_argument("--events", default=os.path.join(ROOT, "data", "events.csv"))
    p.add_argument("--hours", type=float, default=6.0, help="how long after the meal to score")
    p.add_argument("--grid", type=int, default=GRID_MIN,
                   help="minutes between scored instants; 5 throws most meals away to sensor gaps")
    p.add_argument("--permutations", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="write the per-meal table to this CSV")
    args = p.parse_args()

    settings = bolus.load_settings()
    glucose, _ = load_libre(args.libre_csv)
    ev = load_events(args.events)
    print(f"Settings: CR {settings['carb_ratio']} g/U · ISF {settings['isf']} mg/dL per U")

    t = residual_table(ev, glucose, settings, args.hours, args.grid)
    if t.empty:
        raise SystemExit("No meal has an unbroken sensor trace over the whole window.")
    print(f"{len(t)} meals scored every {args.grid} min over {args.hours:g} h, "
          f"{t['date'].nunique()} days, {t['date'].min()} to {t['date'].max()}")
    print(f"Peak error: mean {t['peak_err'].mean():+.1f} mg/dL "
          "— the rise is the part the model gets right")

    found = []
    for target in ("descent_err", "end_err"):
        found += [r for r in report(t, target, args.permutations, args.seed) if r["beats_noise"]]

    print("\n--- verdict ---")
    if len(t) < MIN_MEALS:
        print(f"  {len(t)} meals against {len(CONTROLS) + 1} predictors is too few to read any")
        print(f"  coefficient: the fit has {len(t) - len(CONTROLS) - 2} degrees of freedom left, and")
        print("  whatever it reports describes the sample, not the body. Widen --grid or --hours to")
        print("  keep more meals before believing a number here.")
    elif not found:
        print("  No Garmin variable explains the descent error once the starting glucose, the dose")
        print("  and the carbohydrates are held constant: every coefficient sits inside what chance")
        print(f"  produces with {len(t)} meals. This is the same outcome as the insulin delay, and the")
        print("  honest reading is that the log is still too short, not that the body ignores exercise.")
    else:
        for r in sorted(found, key=lambda r: -abs(r["span_mgdl"])):
            print(f"  {r['variable']}: {r['coef']:+.3f} mg/dL per unit (t {r['t']:+.2f}), spanning"
                  f" {r['span_mgdl']:+.1f} mg/dL across its usual range, above the {r['noise_95']:.3f}"
                  " that chance gives.")
        print("  Worth building into the physiology. Confirm it holds on the next weeks of data.")

    if args.out:
        t.drop(columns=["timestamp"]).to_csv(args.out, index=False)
        print(f"\nPer-meal table written to {args.out}")


if __name__ == "__main__":
    main()
