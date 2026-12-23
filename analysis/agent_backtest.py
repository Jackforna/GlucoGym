"""
What the PPO agent would have injected on the meals that are actually in the log.

    python agent_backtest.py                       (every agent found in the folder)
    python agent_backtest.py --agent ppo_sim_rand  (just one)
    python agent_backtest.py --csv out.csv         (one row per meal, to look at in a spreadsheet)

For every meal in data/events.csv the state of the patient at that moment is rebuilt exactly as the
monitor page rebuilds it live (bolus.agent_advice): sensor glucose and trend from the LibreView
export, insulin still active and carbohydrates still being absorbed from the previous events, the
meal about to be eaten. The agent is then asked what it would inject, and three numbers are put side
by side:

    taken       the units actually injected (what really happened)
    calculator  the standard bolus calculator with the settings in data/settings.json
    agent       the PPO agent, after the safety shield of env.py

A real counterfactual is impossible: nobody can know what glucose would have done with a different
dose. What can be measured, and is measured here, is

    1. how far the agent is from the doses actually taken, in units (agreement, not accuracy),
    2. whether the agent's own dose passes the forecast check of forecast.py, that is whether the
       physiology predicts it would have gone below 70 mg/dL or over 250 mg/dL,
    3. what actually happened after each meal (peak and minimum of the following four hours), which
       says whether the dose taken was itself a good reference to be compared against.

Point 3 matters: on the meals where the real dose was followed by a low, being far from it is not a
mistake. The summary therefore splits the meals into the ones that ended in range and the ones that
did not.
"""

import argparse
import os

import torch        # before numpy/pandas: on Windows c10.dll must be loaded first
import numpy as np
import pandas as pd

if __package__ in (None, ""):      # launched as a file path instead of with -m
    import os as _os, sys as _sys       # the repository root is not on sys.path then, so add it
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import glucogym.bolus as bolus
import glucogym.forecast as forecast
from data_io.dataset import load_events
from glucogym.env import DT, Gluco_env
from data_io.load_libre import GLUCOSE_FILE, load_libre

# The agents and data/ are at the repository root, one folder above analysis/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINDOW_H = 4.0          # hours looked at after each meal
TIR = (70.0, 180.0)


def meal_parts(meal, env=None):
    # The meal split into sugars, complex carbohydrates and fat-protein units, as forecast.py does
    env = env or Gluco_env()
    return [{"grams": g, "theta": th} for _, g, th, _ in env.meal_components(
        *(float(meal.get(k) or 0) for k in ("carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g")))]


SCORE_MIN = 360.0            # a dose is judged over the whole action of the insulin, not 3 hours


def ideal_dose(state, parts, hi=25.0):
    """The dose the physiology says would have been the best one, searched in half units.

    Agreement with the dose actually injected is a weak target: on 18 of the 60 meals in the log the
    forecast says the real dose would have ended below 70 mg/dL, so being far from it is sometimes
    the right answer. This gives a reference that does not depend on what was done: for each dose in
    0, 0.5 ... 25 U the forecast of the next three hours is scored with

        cost = minutes above 180  +  3 x minutes below 70  +  |value at the end - target| / 10

    Hypoglycaemia weighs three times as much as the same time spent high, which is the usual clinical
    trade-off. It is still a model, not the truth: the whole thing is only as good as env.py.

    The score runs over SCORE_MIN minutes, not over the three hours the page forecasts. Rapid insulin
    goes on acting for six, and a dose large enough to clear a high glucose puts its low at the
    fourth or fifth hour. Scored over three hours that low is invisible, so the search used to pick
    doses that look perfect and are not: from 232 mg/dL with the usual lunch it chose 17 U, which
    over six hours reaches 31 mg/dL and spends 175 minutes below 70. Anything that scores a dose has
    to look as far ahead as the insulin acts.
    """
    best, best_cost = 0.0, float("inf")
    dose = 0.0
    while dose <= hi:
        points = forecast.curve(state, dose, 0.0, parts, horizon=SCORE_MIN)
        high = sum(5 for p in points if p["mgdl"] > 180)
        low = sum(5 for p in points if p["mgdl"] < 70)
        end = abs(points[-1]["mgdl"] - 110.0) / 10.0
        cost = high + 3 * low + end
        if cost < best_cost:
            best, best_cost = dose, cost
        dose += 0.5
    return best


def agent_names():
    return sorted(f[:-4] for f in os.listdir(ROOT) if f.startswith("ppo") and f.endswith(".zip"))


def trend_at(glucose, when):
    # mg/dL per hour over the last 20 minutes, the same window the monitor page uses
    past = glucose[(glucose.index <= when) & (glucose.index >= when - pd.Timedelta(minutes=20))]
    if len(past) < 2:
        return 0.0
    minutes = (past.index[-1] - past.index[0]).total_seconds() / 60
    return float(past.iloc[-1] - past.iloc[0]) / max(minutes, 5.0) * 60.0


def glucose_at(glucose, when, max_gap_min=15):
    past = glucose[glucose.index <= when]
    if past.empty or (when - past.index[-1]).total_seconds() / 60 > max_gap_min:
        return None
    return float(past.iloc[-1])


def outcome(glucose, when, hours=WINDOW_H):
    after = glucose[(glucose.index > when) & (glucose.index <= when + pd.Timedelta(hours=hours))]
    if len(after) < 6:
        return {}
    return {"peak": float(after.max()), "min": float(after.min()),
            "in_range_pct": float(((after >= TIR[0]) & (after <= TIR[1])).mean() * 100)}


def events_before(ev, when, hours=12):
    # The log in the shape bolus.active_events expects, with only what happened before `when`
    past = ev[(ev["timestamp"] < when) & (ev["timestamp"] >= when - pd.Timedelta(hours=hours))]
    out = []
    for _, e in past.iterrows():
        row = {"t": e["timestamp"].isoformat(), "type": e["type"], "name": e.get("name") or ""}
        for c in ("carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g", "insulin_U"):
            row[c] = None if pd.isna(e.get(c)) else float(e[c])
        out.append(row)
    return out


def replay(ev, glucose, settings, name):
    """One row per meal: what was taken, what the calculator says, what the agent says."""
    bolus.MODEL = os.path.join(ROOT, name)
    bolus._agent = None                      # the module caches one agent: drop it when switching
    env_peak = Gluco_env().insulin_peak
    rows = []

    for _, m in ev[ev["type"] == "meal"].iterrows():
        when = m["timestamp"]
        bg = glucose_at(glucose, when)
        if bg is None:                       # no sensor reading at that moment: the meal is skipped
            continue
        meal = {c: float(m[c]) if not pd.isna(m[c]) else 0.0
                for c in ("carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g")}
        linked = ev[(ev["type"] == "bolus") & (ev["meal_id"] == m["meal_id"])]
        taken = float(linked["insulin_U"].sum())
        past = events_before(ev, when)
        boluses, meals, iob = bolus.active_events(past, when.to_pydatetime(), env_peak)
        trend = trend_at(glucose, when)

        std = bolus.standard_calculator(meal, bg, iob, settings)
        try:
            ag = bolus.agent_advice(meal, bg, trend, boluses, meals, when.to_pydatetime(), settings)
            # The agent doses in instalments: its total over the next hours is the fair comparison
            # with a pen bolus. The rollout happens inside the simulator, so it is an estimate.
            plan = bolus.agent_plan(meal, bg, trend, boluses, meals, when.to_pydatetime(), settings)
        except Exception as e:               # a missing or unreadable agent must not hide the rest
            raise SystemExit(f"{name}: {e}")

        # Where each dose would land, according to the physiology in forecast.py
        state = forecast.build_state(bg, trend, boluses, meals, settings)
        parts = meal_parts(meal)
        look = {"ideal_U": ideal_dose(state, parts)}
        for label, dose in (("taken", taken), ("calculator", std["dose_U"]), ("agent", ag["dose_U"]),
                            ("plan", plan["total_U"]), ("ideal", look["ideal_U"])):
            s = forecast.summarize(forecast.curve(state, dose, 0.0, parts))
            look[f"{label}_min"], look[f"{label}_peak"] = round(s["min"], 1), round(s["max"], 1)

        rows.append({"date": when.strftime("%Y-%m-%d"), "time": when.strftime("%H:%M"),
                     "meal": m["name"], "carbs_g": meal["carbs_g"], "glucose": round(bg),
                     "trend_mgdl_h": round(trend), "iob_U": round(iob, 2),
                     "taken_U": taken, "calculator_U": std["dose_U"], "agent_U": ag["dose_U"],
                     "agent_raw_U": round(ag["requested_U"], 2), "agent_sugar_g": ag["sugar_g"],
                     "ideal_U": look["ideal_U"],
                     "plan_U": plan["total_U"], "plan_injections": len(plan["schedule"]),
                     "plan_first_min": plan["schedule"][0]["in_min"] if plan["schedule"] else None,
                     "shield_changed": ag["shield_changed"], "outside_training": ag["outside_training"],
                     **look, **{f"real_{k}": round(v, 1) for k, v in outcome(glucose, when).items()}})
    return pd.DataFrame(rows)


def summarize(t, name):
    d_ag = t["agent_U"] - t["taken_U"]
    d_std = t["calculator_U"] - t["taken_U"]
    ok = t["real_min"].ge(TIR[0]) & t["real_peak"].le(250)      # meals that really ended well
    print(f"\n=== {name} · {len(t)} meals ===")
    print(f"  mean dose      taken {t['taken_U'].mean():5.2f} U   "
          f"calculator {t['calculator_U'].mean():5.2f} U   agent {t['agent_U'].mean():5.2f} U")
    print(f"  vs taken       calculator {d_std.abs().mean():4.2f} U mean error ({d_std.mean():+.2f} bias)   "
          f"agent {d_ag.abs().mean():4.2f} U ({d_ag.mean():+.2f})")
    if ok.sum():
        print(f"  on the {ok.sum()} meals that really ended in range: "
              f"calculator {(t['calculator_U'] - t['taken_U'])[ok].abs().mean():4.2f} U   "
              f"agent {(t['agent_U'] - t['taken_U'])[ok].abs().mean():4.2f} U")
    print("  against the dose the forecast calls best (ideal_U), the reference that does not depend "
          "on what was done:")
    for label in ("taken", "calculator", "agent", "plan"):
        d = t[f"{label}_U" if label != "agent" else "agent_U"] - t["ideal_U"]
        print(f"    {label:11s} {d.abs().mean():4.2f} U mean error ({d.mean():+5.2f} bias)   "
              f"within 1 U on {(d.abs() <= 1).mean() * 100:4.1f}% of the meals")
    print(f"    ideal dose itself: mean {t['ideal_U'].mean():4.2f} U, "
          f"from {t['ideal_U'].min():.1f} to {t['ideal_U'].max():.1f} U")
    print(f"    doses the agent actually uses: {sorted(set(t['agent_U'].round(1)))}")

    d_plan = t["plan_U"] - t["taken_U"]
    print(f"  agent plan     {t['plan_U'].mean():5.2f} U over 4 h in {t['plan_injections'].mean():.1f} injections   "
          f"vs taken {d_plan.abs().mean():4.2f} U mean error ({d_plan.mean():+.2f} bias)")
    for label in ("taken", "calculator", "agent", "plan"):
        low = (t[f"{label}_min"] < 70).sum()
        high = (t[f"{label}_peak"] > 250).sum()
        print(f"  forecast of the {label:10s} dose: {low} meals predicted below 70, {high} over 250, "
              f"predicted peak {t[f'{label}_peak'].mean():5.1f} mg/dL")
    if t["outside_training"].any():
        print(f"  WARNING {t['outside_training'].sum()} meals with ISF or CR outside the range the agent "
              f"was trained on: there its dose is an extrapolation")
    if t["shield_changed"].any():
        print(f"  the safety shield of env.py changed the dose on {t['shield_changed'].sum()} meals")
    print(f"  sugar suggested by the agent on {(t['agent_sugar_g'] > 0).sum()} meals")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agent", action="append", help="agent to test, without .zip (default: all of them)")
    p.add_argument("--events", default=os.path.join(ROOT, "data", "events.csv"))
    p.add_argument("--csv", help="write one row per meal to this file")
    args = p.parse_args()

    settings = bolus.load_settings()
    if not all(k in settings for k in ("carb_ratio", "isf", "target")):
        raise SystemExit("Set carb ratio, ISF and target on the monitor page first (data/settings.json)")
    print(f"Settings: CR {settings['carb_ratio']} g/U · ISF {settings['isf']} mg/dL per U · "
          f"target {settings['target']} mg/dL")

    glucose, _ = load_libre(os.path.join(ROOT, GLUCOSE_FILE))
    ev = load_events(args.events)
    print(f"{len(ev)} events, {len(glucose)} sensor readings "
          f"from {glucose.index.min():%d/%m} to {glucose.index.max():%d/%m}")

    tables = {}
    for name in args.agent or agent_names():
        t = replay(ev, glucose, settings, name)
        if t.empty:
            print(f"\n{name}: no meal with a sensor reading at that moment")
            continue
        tables[name] = t
        summarize(t, name)

    if args.csv and tables:
        out = pd.concat([t.assign(agent=k) for k, t in tables.items()])
        out.to_csv(args.csv, index=False)
        print(f"\nWritten {args.csv}")
    print("\nNo counterfactual here: a different dose would have given a different glucose curve, "
          "which nobody can measure after the fact.\nThese numbers say how far the agent is from the "
          "doses actually taken and whether its own doses pass the forecast check,\nnot that it would "
          "have done better.")


if __name__ == "__main__":
    main()
