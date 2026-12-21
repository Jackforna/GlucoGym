"""
Bolus advice for a meal, used by the monitor page.

Two independent suggestions, shown side by side:
    1. Standard bolus calculator (the method used by clinical bolus calculators):
           meal insulin = carbs / carb ratio
           correction   = (glucose - target) / ISF
           dose         = meal insulin + correction - insulin on board, rounded down to 0.5 U
    2. GlucoGym PPO agent (experimental): the trained agent receives the same observation it sees in
       env.py (sensor, trend, insulin on board, carbs on board, announced meal...) and its dose goes
       through the safety shield of the environment.

A third block comes from forecast.py: three dosing scenarios, each one searched for with the
forecast rather than obtained by multiplying the standard dose.

Research tool only. The agent was trained on simulated patients and has never been validated on real
data: its suggestion is shown for comparison, not as a treatment decision.
"""

import json
import os
from datetime import datetime

import numpy as np

from env import DT, Gluco_env, absorbed_fraction, insulin_on_board

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = os.path.join(HERE, "data", "settings.json")
MODEL = os.path.join(HERE, "ppo_model")
DOSE_STEP = 0.5            # pens: half units
LOW_BG = 70.0              # mg/dL: below this, no insulin
CAUTION_BG = 90.0          # mg/dL: below this, the shield blocks insulin in the simulator too

_agent = None


def load_settings():
    if os.path.exists(SETTINGS):
        with open(SETTINGS, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_settings(s):
    clean = {}
    for key, lo, hi in (("carb_ratio", 2, 50), ("isf", 5, 200), ("target", 80, 160)):
        v = float(s[key])
        if not lo <= v <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}")
        clean[key] = v
    os.makedirs(os.path.dirname(SETTINGS), exist_ok=True)
    with open(SETTINGS, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2)
    return clean


def minutes_ago(t, now):
    return (now - t).total_seconds() / 60


def active_events(events, now, insulin_peak, hours=12):
    # Boluses and meals of the last hours from the event log, with their age in minutes
    boluses, meals = [], []
    for e in events:
        t = datetime.fromisoformat(e["t"])
        age = minutes_ago(t, now)
        if age < 0 or age > hours * 60:
            continue
        if e["type"] == "bolus" and e.get("insulin_U"):
            boluses.append({"dose": float(e["insulin_U"]), "age": age})
        elif e["type"] in ("meal", "sugar") and e.get("carbs_g"):
            meals.append({**e, "age": age})
    iob = sum(b["dose"] * float(insulin_on_board(b["age"], insulin_peak)) for b in boluses)
    return boluses, meals, iob


def standard_calculator(meal, bg, iob, s):
    meal_u = meal["carbs_g"] / s["carb_ratio"]
    correction = (bg - s["target"]) / s["isf"]
    raw = meal_u + correction - iob
    dose = max(0.0, np.floor(raw / DOSE_STEP) * DOSE_STEP)
    # Warsaw method: fat and protein give a delayed rise, usually covered 2-5 hours later
    fpu = (4 * meal["protein_g"] + 9 * meal["fat_g"]) / 100
    return {
        "meal_U": round(meal_u, 2), "correction_U": round(correction, 2), "iob_U": round(iob, 2),
        "dose_U": float(dose), "raw_U": round(raw, 2),
        "fpu": round(fpu, 1), "fpu_carb_equiv_g": round(fpu * 10, 0),
    }


def get_agent():
    global _agent
    if _agent is None:
        from env import load_agent        # needs stable_baselines3: only loaded when used
        _agent = load_agent(MODEL, Gluco_env())
    return _agent


def agent_advice(meal, bg, trend, boluses, meals, now, s, minutes_to_meal=0):
    # Rebuild the environment state from the real data, then ask the agent what it would inject now
    env = Gluco_env(randomize_patient=False)
    env.reset(seed=0)
    env.ISF = s["isf"]
    env.CR_factor = s["isf"] / s["carb_ratio"]          # mg/dL per gram, as in the simulator
    env.t = 0
    env.start_minute = (now.hour * 60 + now.minute) // DT * DT
    env.cgm = env.gluco_level = bg
    env.cgm_history = [bg - trend / 4, bg - trend / 6, bg - trend / 12, bg]   # last 15 minutes
    env.active_boluses = [{"dose": b["dose"], "age": b["age"]} for b in boluses if b["age"] < 360]
    env.minutes_since_bolus = min([b["age"] for b in boluses], default=240.0)
    env.injection_times = [-b["age"] for b in boluses if b["age"] < 24 * 60]
    env.active_carbs, env.recent_fat = [], []
    for m in meals:
        f = lambda k: float(m.get(k) or 0)
        parts = ([("sugar", f("carbs_g"), env.theta_rescue, "carbs")] if m["type"] == "sugar" else
                 env.meal_components(f("carbs_g"), f("sugars_g"), f("protein_g"), f("fat_g"), f("fiber_g")))
        for _, grams, theta, kind in parts:
            if absorbed_fraction(m["age"], theta) < 0.995:
                env.active_carbs.append(dict(grams=grams, est_grams=grams, theta=theta, age=m["age"], kind=kind))
        env.recent_fat.append(dict(grams=f("fat_g"), age=m["age"]))
    fpu = (4 * meal["protein_g"] + 9 * meal["fat_g"]) / 100
    env.meals = [dict(name="meal", time=env.start_minute + minutes_to_meal, announce=env.start_minute,
                      carbs=meal["carbs_g"], est_carbs=meal["carbs_g"], sugars=meal["sugars_g"],
                      protein=meal["protein_g"], fat=meal["fat_g"], fiber=meal["fiber_g"],
                      fpu=fpu, est_fpu=fpu, started=False)]
    env.next_meal_idx = 0
    env.next_interval = 30

    obs = env.observe()
    action = get_agent().predict(obs, deterministic=True)[0]
    dose, sugar = float(action[0]) * env.dose_step, float(action[1]) * 15.0
    shielded, sugar_s, _ = env._shield(dose, sugar)
    # The agent only saw patients inside these ranges: outside them its dose is an extrapolation
    trained = (env.ISF_range[0] <= env.ISF <= env.ISF_range[1]) and (env.CR_range[0] <= env.CR_factor <= env.CR_range[1])
    return {"dose_U": float(shielded), "requested_U": dose, "sugar_g": float(sugar_s),
            "shield_changed": bool(shielded != dose or sugar_s != sugar),
            "injections_left": int(env._injections_left()),
            "outside_training": not trained,
            "patient": {"isf": env.ISF, "cr_mgdl_per_g": round(env.CR_factor, 2),
                        "isf_range": env.ISF_range, "cr_range": env.CR_range}}


def advice(meal, current, points, events, minutes_to_meal=0, exercise_soon=False):
    s = load_settings()
    if not all(k in s for k in ("carb_ratio", "isf", "target")):
        return {"error": "Set carb ratio, ISF and target first (Settings)."}
    meal = {k: max(0.0, float(meal.get(k) or 0)) for k in ("carbs_g", "sugars_g", "protein_g", "fat_g", "fiber_g")}
    meal["sugars_g"] = min(meal["sugars_g"], meal["carbs_g"])
    if current is None:
        return {"error": "No glucose reading available."}

    now = datetime.now().astimezone()
    bg = float(current["mgdl"])
    age = minutes_ago(datetime.fromisoformat(current["t"]), now)
    recent = [p for p in points if 0 <= minutes_ago(datetime.fromisoformat(p["t"]), now) <= 20]
    trend = (bg - recent[0]["mgdl"]) / max(minutes_ago(datetime.fromisoformat(recent[0]["t"]), now) - age, 5) * 60 \
        if len(recent) >= 2 else 0.0

    env = Gluco_env()
    boluses, meals, iob = active_events(events, now, env.insulin_peak)
    warnings = []
    if age > 15:
        warnings.append(f"The last reading is {age:.0f} minutes old: check your glucose before dosing.")
    if bg < LOW_BG:
        warnings.append("Glucose is below 70 mg/dL: treat the low first, no insulin now.")
    elif bg < CAUTION_BG:
        warnings.append("Glucose is below 90 mg/dL: consider injecting after the meal.")
    if trend < -60:
        warnings.append("Glucose is falling fast.")
    if not events:
        warnings.append("No events in data/events.csv: insulin on board is counted as 0.")

    std = standard_calculator(meal, bg, iob, s)
    if bg < LOW_BG:
        std["dose_U"] = 0.0
    out = {"glucose": bg, "trend_mgdl_h": round(trend), "reading_age_min": round(age),
           "standard": std, "warnings": warnings, "settings": s}

    # Three dosing scenarios with the forecast each one leads to (forecast.py)
    try:
        import forecast
        state = forecast.build_state(bg, trend, boluses, meals, s, exercise_soon, env)
        out["scenarios"] = forecast.scenarios(state, meal, s, env)
        out["no_action"] = forecast.curve(state)
    except Exception as e:
        out["scenarios"] = {"error": f"Forecast not available: {e}"}
    try:
        out["agent"] = agent_advice(meal, bg, trend, boluses, meals, now, s, minutes_to_meal)
    except Exception as e:                                   # e.g. stable_baselines3 not installed
        out["agent"] = {"error": f"Agent not available: {e}"}
    return out
